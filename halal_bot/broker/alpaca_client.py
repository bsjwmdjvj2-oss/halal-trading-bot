"""Alpaca paper-trading client wrapper (SPEC.md Section 2, 10).

STATUS: skeleton only — not yet exercised against a live account. Backtest
(halal_bot.backtest) validates the signal/risk logic first; this module is
the landing spot for wiring that same logic to real Alpaca orders once
thresholds are validated (SPEC.md Section 9/13).

`reconcile_state` is an available utility that compares expected local
positions against what Alpaca actually reports. It is NOT currently called
anywhere: halal_bot.live.daily_runner's recovery model instead rebuilds
PortfolioState fresh from Alpaca on every run and never trusts any
locally-cached position state, which makes reconciliation unnecessary today.
Wire it in on startup if a future design ever introduces cached/trusted
local position state between runs.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from functools import partial

from halal_bot.config import CONFIG
from halal_bot.logging_utils import log_event


REQUEST_TIMEOUT_SECONDS = 30


def is_refusal(error: Exception) -> bool:
    """Alpaca answered "no" (4xx), as opposed to no answer or a server error."""
    return 400 <= (getattr(error, "status_code", None) or 0) < 500


class OrderOutcomeUnknown(RuntimeError):
    """An order was sent, but neither the reply nor a lookup says if it was placed."""


class AlpacaNotConfiguredError(RuntimeError):
    pass


@dataclass
class AccountSnapshot:
    equity: float
    cash: float
    positions: dict[str, dict]  # ticker -> {"qty": float, "avg_entry_price": float, "market_value": float}


class AlpacaClient:
    def __init__(self):
        if not CONFIG.alpaca.api_key or not CONFIG.alpaca.secret_key:
            raise AlpacaNotConfiguredError(
                "ALPACA_API_KEY / ALPACA_SECRET_KEY not set — fill in .env before using AlpacaClient"
            )
        # Deferred import: keeps `alpaca-py` optional for anyone only running backtests.
        from alpaca.trading.client import TradingClient

        self._client = TradingClient(
            CONFIG.alpaca.api_key,
            CONFIG.alpaca.secret_key,
            paper="paper-api" in CONFIG.alpaca.base_url,
        )
        # alpaca-py sets no timeout; a stalled connection would hold the run lock forever.
        session = self._client._session
        session.request = partial(session.request, timeout=REQUEST_TIMEOUT_SECONDS)

    def get_account_snapshot(self) -> AccountSnapshot:
        account = self._client.get_account()
        positions = self._client.get_all_positions()
        return AccountSnapshot(
            equity=float(account.equity),
            cash=float(account.cash),
            positions={
                p.symbol: {
                    "qty": float(p.qty),
                    "avg_entry_price": float(p.avg_entry_price),
                    "market_value": float(p.market_value or 0),  # None when Alpaca has no price (halted)
                }
                for p in positions
            },
        )

    def get_open_orders(self) -> list[dict]:
        """Currently open (unfilled) orders: id, ticker, side, type, and what is still to
        fill -- `qty` shares, or `notional` dollars for a dollar-sized order.

        A market order shows up here immediately on submission — well before
        it fills and appears in get_account_snapshot().positions. Checking
        this in addition to positions is what actually prevents a double-buy
        if the daily job is ever invoked twice in quick succession (manual
        re-run, overlapping scheduled runs): positions alone can't detect an
        order that's still in flight.
        """
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self._client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500))
        return [
            {
                "id": str(o.id),
                "ticker": o.symbol,
                "side": o.side.value,
                "type": o.type.value if o.type else None,
                "qty": float(o.qty) - float(o.filled_qty or 0) if o.qty else None,
                "notional": float(o.notional) if o.notional else None,
                "limit_price": float(o.limit_price) if o.limit_price else None,
            }
            for o in orders
        ]

    def get_filled_orders(self, after: str) -> list[dict]:
        """Real filled-order history straight from Alpaca (not this bot's own
        logs/trades_*.jsonl) -- the authoritative record of what actually
        happened on the account, including orders placed manually outside
        the bot (e.g. via the Alpaca app), which never call log_trade() and
        so are otherwise invisible to anything reading only the local log.

        `after` is an ISO date ("YYYY-MM-DD"); only orders filled on/after
        that date are returned, oldest first.
        """
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self._client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=500, after=after)
        )
        filled = [o for o in orders if o.filled_at is not None]
        return [
            {
                "ticker": o.symbol,
                "date": o.filled_at.date().isoformat(),
                "action": "buy" if o.side.value == "buy" else "sell",
                "shares": float(o.filled_qty),
                "price": float(o.filled_avg_price),
                "timestamp": o.filled_at.isoformat(),
            }
            for o in sorted(filled, key=lambda o: o.filled_at)
        ]

    def submit_market_order(self, ticker: str, qty: float, side: str) -> str:
        """side: 'buy' | 'sell'. qty may be fractional -- Alpaca accepts a
        fractional qty directly on market orders (time_in_force=DAY, already
        the case here; fractional orders can't use GTC or extended hours,
        neither of which this bot uses). Returns the Alpaca order id.

        If the reply is lost, the order is looked up by the id we gave it. Raises
        OrderOutcomeUnknown if that fails too, else the original error when the
        order was not placed."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        request = MarketOrderRequest(
            symbol=ticker,
            qty=qty,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            client_order_id=str(uuid.uuid4()),
        )
        # alpaca-py re-sends after a 504, but that order may already be placed.
        # Only 429 (turned away unread) is safe to repeat.
        retry_codes, self._client._retry_codes = self._client._retry_codes, [429]
        try:
            order = self._client.submit_order(request)
        except Exception as e:
            self._client._retry_codes = retry_codes
            if is_refusal(e):
                raise
            order = self._find_order(request.client_order_id)
            if order is None:
                raise
        finally:
            self._client._retry_codes = retry_codes
        log_event("order_submitted", f"{side} {qty} {ticker}", order_id=str(order.id))
        return str(order.id)

    def cancel_order(self, order_id: str) -> str:
        """Cancels an order, waits until it is over, so its shares are free, and
        returns its final status. It may have filled instead: re-read the
        position afterwards. Raises if the order is still alive."""
        refused = None
        try:
            self._client.cancel_order_by_id(order_id)
        except Exception as e:  # e.g. it just filled -- its status decides
            refused = e
        for _ in range(10):
            status = self._client.get_order_by_id(order_id).status.value
            if status in ("canceled", "filled", "expired", "rejected"):
                return status
            time.sleep(1)
        raise RuntimeError(f"order is still {status}" + (f" ({refused})" if refused else ""))

    def _find_order(self, client_order_id: str):
        """The order if Alpaca has it and it is live or (partly) filled, else None."""
        time.sleep(2)  # let an order still on its way arrive
        try:
            order = self._client.get_order_by_client_id(client_order_id)
        except Exception as e:
            if getattr(e, "status_code", None) == 404:
                return None
            raise OrderOutcomeUnknown(f"no reply, and looking the order up failed: {e}") from e
        dead = order.status.value in ("rejected", "canceled", "expired")
        return None if dead and not float(order.filled_qty or 0) else order

    def reconcile_state(self, expected_positions: dict[str, float]) -> list[str]:
        """Compares expected {ticker: shares} against Alpaca's actual positions.

        Returns a list of human-readable discrepancy messages. NOT currently
        called anywhere — see the module docstring. Available for a future
        design that caches local position state between runs.
        """
        actual = self.get_account_snapshot().positions
        discrepancies = []
        for ticker, expected_qty in expected_positions.items():
            actual_qty = actual.get(ticker, {}).get("qty", 0.0)
            if abs(actual_qty - expected_qty) > 1e-6:
                discrepancies.append(
                    f"{ticker}: expected {expected_qty} shares, Alpaca reports {actual_qty}"
                )
        for ticker in actual:
            if ticker not in expected_positions:
                discrepancies.append(f"{ticker}: unexpected position on Alpaca, not in local state")

        if discrepancies:
            log_event("reconciliation_mismatch", "State mismatch on reconcile", details=discrepancies)
        else:
            log_event("reconciliation_ok", "Local state matches Alpaca")
        return discrepancies
