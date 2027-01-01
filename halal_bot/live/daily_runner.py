"""Daily live trading job (SPEC.md Sections 3-6, 10, 12).

Meant to run once per trading day via PythonAnywhere's Scheduled Task,
after US market close. Applies the exact same signal/risk logic the
backtester validated (halal_bot.signals, halal_bot.risk) against live
Alpaca account state.

SAFETY: defaults to DRY RUN. No order is submitted, no Telegram alert is
sent, and no state is persisted unless `live=True` is passed explicitly —
set via the LIVE_TRADING_ENABLED=true env var, read by scripts/run_daily.py.
This is deliberate: the first several runs should be inspected in the logs
before the bot is trusted to touch even a paper account unattended.
"""
from __future__ import annotations

import asyncio
import contextlib
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from halal_bot.broker.alpaca_client import AccountSnapshot, AlpacaClient, OrderOutcomeUnknown, is_refusal
from halal_bot.config import CONFIG
from halal_bot.dashboard.data import load_all_trades, total_pnl_line
from halal_bot.data.prices import fetch_history
from halal_bot.live.state_store import LiveState, exclusive_run, load_state, save_run_state
from halal_bot.logging_utils import (
    log_equity_snapshot,
    log_event,
    log_screening,
    log_signal,
    log_trade,
)
from halal_bot.portfolio import Position, PortfolioState
from halal_bot.risk.rules import (
    bucket_has_room,
    can_open_new_position,
    check_drawdown_pause,
    check_exit_risk,
    effective_position_cap,
    max_position_dollars,
    position_size_shares,
)
from halal_bot.screening.rules import screen_universe
from halal_bot.screening.watchlist import load_watchlist
from halal_bot.signals.strategy import generate_signals


MIN_ORDER_DOLLARS = 1.0  # Alpaca rejects fractional orders below $1 notional
RUN_LOCK_WAIT_SECONDS = 900  # a run takes minutes; the second one waits its turn
# generate_signals needs a full slow SMA and a full MACD (slow EMA + signal
# line); with fewer rows the indicator library returns None instead of a frame.
MIN_HISTORY_ROWS = max(CONFIG.signal.sma_slow, CONFIG.signal.macd_slow + CONFIG.signal.macd_signal) + 1


def _days_since(date_str: str | None, today: date) -> int:
    if date_str is None:
        return 10**6  # never run before -> always due
    return (today - date.fromisoformat(date_str)).days


def _recently_sold(today: date, category: str) -> set[str]:
    """Tickers with a real sell of this category inside the cooldown, from the
    trade log. Without this the TipRanks bucket, which ignores price, buys a
    stopped or signal-exited stock straight back."""
    since = today - timedelta(days=CONFIG.risk.stop_loss_cooldown_days)
    trades = load_all_trades(strict_since=since)  # a damaged recent line raises: it may be a stop-loss
    if trades.empty:
        return set()
    cutoff = pd.Timestamp(since)
    recent = trades[(trades["category"] == category) & (trades["date"] >= cutoff)]
    if "dry_run" in recent.columns:
        recent = recent[~recent["dry_run"].fillna(False).astype(bool)]
    return set(recent["ticker"])


def _pending_buy_cost(open_orders: list[dict], prices: dict[str, float]) -> float:
    """Dollars already promised to buys that haven't filled. Alpaca's cash
    figure still includes them. Infinite if one can't be priced: then nothing
    more may be bought."""
    total = 0.0
    for o in open_orders:
        if o["side"] != "buy":
            continue
        price = prices.get(o["ticker"]) or o["limit_price"]
        if o["notional"]:
            total += o["notional"]
        elif o["qty"] and price:
            total += o["qty"] * price
        else:
            return float("inf")
    return total


def _build_portfolio_state(account: AccountSnapshot, state: LiveState) -> PortfolioState:
    positions = {
        ticker: Position(
            ticker=ticker,
            sector=state.sector_map.get(ticker, "Unknown"),
            shares=p["qty"],
            entry_price=p["avg_entry_price"],
            entry_date="",
            scaled_out=ticker in state.scaled_out_tickers,
        )
        for ticker, p in account.positions.items()
    }
    return PortfolioState(cash=account.cash, positions=positions, equity_peak=state.equity_peak)


class DailyRunner:
    def __init__(self, live: bool = False):
        self.live = live
        self.messages: list[str] = []  # collected for the Telegram summary
        self.trade_records: list[dict] = []  # structured, for the AI summary agent
        self._paused_mid_run = False
        self._order_outcome_unknown = False

    def _note(self, msg: str) -> None:
        self.messages.append(msg)
        print(msg)

    def run_once(self) -> str:
        with exclusive_run(RUN_LOCK_WAIT_SECONDS) if self.live else contextlib.nullcontext(True) as alone:
            report = self._run(alone)
        if self.live:  # after the lock: a slow AI or Telegram reply must not hold up the other run
            asyncio.run(self._send_telegram_summary(*report))
        return "\n".join(self.messages)

    def _run(self, alone: bool) -> tuple[AccountSnapshot, PortfolioState, float]:
        """Everything that reads or changes the account. Returns what the summary needs."""
        today = datetime.now(timezone.utc).date()
        state = load_state()

        # Recovery model (Section 10): Alpaca's own account/positions are the
        # single source of truth, rebuilt fresh every run — the local state
        # store never claims to know what we hold, so there's nothing that
        # can drift into a "missed or duplicated trade" on restart. The only
        # local state is bookkeeping Alpaca doesn't track (equity peak,
        # manual pause, scale-out flags, screening/rebalance cadence dates).
        client = AlpacaClient()  # raises AlpacaNotConfiguredError if .env is missing

        # Guards against double-buying if this job is ever invoked twice in
        # quick succession (manual re-run, overlapping scheduled runs) before
        # the first run's order has filled — positions alone can't catch
        # that, since a just-submitted market order doesn't appear as a
        # position until it fills, but it does appear here immediately.
        # Read before the account: an order that fills in between is then seen
        # twice, never missed.
        open_orders = client.get_open_orders() if self.live else []
        open_order_symbols = {o["ticker"] for o in open_orders}
        account = client.get_account_snapshot()

        # Drop scale-out bookkeeping for anything we no longer actually hold
        # (e.g. a crash after order submit but before save_state last run).
        state.scaled_out_tickers = [t for t in state.scaled_out_tickers if t in account.positions]
        # A buy that hasn't filled yet (weekends, after-hours) is an open order,
        # not a position -- forgetting it here would free its bucket slot and
        # relabel it "tipranks" once it fills.
        state.entry_strategy = {t: v for t, v in state.entry_strategy.items()
                                if t in account.positions or t in open_order_symbols}

        # Backfill: any currently-held non-anchor position with no recorded
        # entry_strategy predates this bucket split (bought back when
        # TipRanks was the only live entry gate) -- without this, the
        # 3-way split below would count it as occupying NEITHER bucket and
        # let the bot buy on top of an already-full account.
        anchor_tickers = set(CONFIG.portfolio.anchor_etf_tickers[:CONFIG.portfolio.anchor_etf_slots])
        for ticker in account.positions:
            if ticker not in anchor_tickers and ticker not in state.entry_strategy:
                state.entry_strategy[ticker] = "tipranks"

        period_return_pct = (
            (account.equity - state.previous_equity) / state.previous_equity * 100
            if state.previous_equity > 0 else 0.0
        )

        state.equity_peak = max(state.equity_peak, account.equity)

        auto_paused = check_drawdown_pause(account.equity, state.equity_peak)
        manually_paused = state.trading_paused
        if auto_paused:
            self._note(
                f"🛑 Drawdown pause active: equity ${account.equity:,.0f} vs peak "
                f"${state.equity_peak:,.0f} — no new positions will be opened."
            )
            log_event("drawdown_pause", "Auto drawdown pause active",
                       equity=account.equity, peak=state.equity_peak)

        if not alone:
            self._note("⚠️ Another run may still be in progress — no new buys; held positions are still checked.")

        # Only stocks listed right now may be bought. The saved list keeps a
        # removed one until the next re-screen, which flags it if it is held.
        try:
            instruments = load_watchlist()
        except Exception as e:
            instruments = []
            log_event("watchlist_unreadable", str(e))
        if not instruments:
            self._note("⚠️ Could not read the watchlist — no new buys or re-screen; held positions are still checked.")
        buyable = {i.ticker for i in instruments}

        # --- Monthly re-screen ---
        # An empty list is always re-screened, whatever the date says.
        verdict_age = _days_since(state.last_screen_date, today)
        if instruments and (not state.compliant_universe
                            or verdict_age >= CONFIG.screening.rescreen_interval_days):
            self._note("Running monthly halal re-screen...")
            results = screen_universe(instruments)
            for r in results:
                log_screening(r.ticker, r.compliant, r.reasons, r.data_gaps)

            # Every verdict we did get is applied. A ticker with no data keeps
            # its previous one -- it can never be ADDED without a screen -- but
            # only up to max_verdict_age_days. last_screen_date moves only once
            # every previously approved ticker got data, so it bounds the age of
            # every old verdict, and one just dropped for age is retried next run.
            previously_compliant = set(state.compliant_universe)
            unscreened = [r.ticker for r in results if not r.screened]
            outage = len(unscreened) > len(results) * CONFIG.screening.max_unscreened_share
            expired = verdict_age > CONFIG.screening.max_verdict_age_days
            # In an outage the list is kept for when data returns, just not bought from.
            kept = previously_compliant & set(unscreened) if outage or not expired else set()
            if expired:
                buyable -= kept
            new_universe = [
                r.ticker for r in results
                if (r.compliant if r.screened else r.ticker in kept)
            ]

            held_and_dropped = (previously_compliant - set(new_universe)) & set(account.positions)
            if held_and_dropped:
                self._note(
                    f"⚠️ COMPLIANCE REVIEW NEEDED: currently-held position(s) "
                    f"{', '.join(sorted(held_and_dropped))} failed re-screening or could not be verified. "
                    f"Not auto-selling — review manually and decide whether to exit."
                )
                log_event("compliance_review_needed", "Held position(s) failed re-screen",
                           tickers=sorted(held_and_dropped))

            state.compliant_universe = new_universe
            state.sector_map = {i.ticker: i.sector for i in instruments}

            not_checked = ", ".join(unscreened[:10]) + (" ..." if len(unscreened) > 10 else "")
            if outage:
                # last_screen_date stays old, so the next run tries again.
                self._note(
                    f"⚠️ RE-SCREEN INCOMPLETE: no fundamentals data for {len(unscreened)}/{len(results)} "
                    f"tickers (data provider down or rate-limiting): {not_checked}. They keep their "
                    f"previous verdict; {len(new_universe)} compliant. Will retry next run."
                    + (" Those verdicts are too old to buy on." if expired and kept else "")
                )
                log_event("rescreen_incomplete", f"{len(unscreened)}/{len(results)} unscreened")
            else:
                self._note(f"Re-screen complete: {len(new_universe)}/{len(instruments)} compliant.")
                if previously_compliant & set(unscreened):
                    what = "previous verdict kept" if kept else "approval too old, removed"
                    self._note(f"ℹ️ No data, {what}, will retry next run: {not_checked}")
                else:
                    state.last_screen_date = today.isoformat()
                    if unscreened:
                        self._note(f"ℹ️ No data, not approved: {not_checked}")

        if not state.compliant_universe:
            # No early return: held positions still need stop-loss / profit-take.
            self._note("No compliant universe available — no new buys; held positions are still checked.")

        portfolio = _build_portfolio_state(account, state)
        portfolio.trading_paused = manually_paused or auto_paused or not alone

        # Fixed anchor / TipRanks / signal shape (CONFIG.portfolio, default
        # 2/2/2), per explicit instruction -- see the "Entries" section
        # below for the full rationale. Computed here (not just where the
        # entry buckets are gated) so the anchor buy loop's
        # can_open_new_position call also respects the same floor.
        anchor_slots = CONFIG.portfolio.anchor_etf_slots
        tipranks_slots = CONFIG.portfolio.tipranks_entry_slots
        old_strategy_slots = CONFIG.portfolio.signal_entry_slots
        min_total_positions = anchor_slots + tipranks_slots + old_strategy_slots

        # --- Fetch latest data + signals per ticker ---
        latest_price: dict[str, float] = {}
        entry_signal: dict[str, bool] = {}
        exit_signal: dict[str, bool] = {}
        signal_reason: dict[str, str] = {}

        unusable_data: list[str] = []
        for ticker in state.compliant_universe:
            try:
                df = fetch_history(ticker, period_years=1, use_cache=False)
                if df.empty:
                    continue
                if len(df) < MIN_HISTORY_ROWS:
                    raise ValueError(f"only {len(df)} rows of history, need {MIN_HISTORY_ROWS}")
                sig = generate_signals(df)
            except Exception as e:
                # A download error (rate limit) or too-short history must not
                # take down the run: no exits, stop-losses or entries for anyone.
                log_event("signal_data_unusable", f"{ticker}: {e}")
                unusable_data.append(ticker)
                continue
            last = sig.iloc[-1]
            latest_price[ticker] = float(last["Close"])
            entry_signal[ticker] = bool(last["entry_signal"])
            exit_signal[ticker] = bool(last["exit_signal"])
            signal_reason[ticker] = str(last["signal_reason"])
            log_signal(ticker, str(sig.index[-1].date()), entry_signal[ticker],
                       exit_signal[ticker], signal_reason[ticker],
                       {"close": latest_price[ticker], "rsi": float(last["rsi"])})

        if unusable_data:
            shown = ", ".join(sorted(unusable_data)[:10])
            more = f" (+{len(unusable_data) - 10} more)" if len(unusable_data) > 10 else ""
            self._note(f"⚠️ Skipped {len(unusable_data)} ticker(s) with unusable price data today: {shown}{more}")

        # Anything held without a Yahoo price (dropped from the universe, bad or
        # missing data) uses Alpaca's own mark, so stop-loss/profit-take still run.
        for ticker, p in account.positions.items():
            if ticker not in latest_price and p["qty"] and p["market_value"]:
                latest_price[ticker] = p["market_value"] / p["qty"]

        unprotected = sorted(t for t, p in account.positions.items()
                             if t not in latest_price or p["avg_entry_price"] <= 0)
        if unprotected:
            self._note(f"⚠️ NO STOP-LOSS for {', '.join(unprotected)}: Alpaca has no price or no "
                       f"purchase cost. Check by hand.")

        # --- Exits: stop-loss / profit-take / signal exit ---
        closed_this_run: set[str] = set()
        for ticker in list(portfolio.positions):
            if ticker not in latest_price:
                continue
            price = latest_price[ticker]
            pos = portfolio.positions[ticker]
            decision = check_exit_risk(pos, price)
            shares = pos.shares
            if ticker in open_order_symbols:
                if decision.action != "stop_loss":
                    continue  # only a stop-loss may override an open order
                shares = self._free_for_stop_loss(
                    client, ticker, shares, price, [o for o in open_orders if o["ticker"] == ticker])
                if shares <= 0:
                    continue

            if decision.action == "stop_loss":
                pnl = (price - pos.entry_price) * shares
                if self._submit_and_log(client, ticker, "sell", shares, price, decision.reason,
                                         account.equity, category="stop_loss", pnl=pnl):
                    portfolio.apply_sell(ticker, shares, price)
                    state.scaled_out_tickers = [t for t in state.scaled_out_tickers if t != ticker]
                    closed_this_run.add(ticker)
                continue

            if decision.action == "scale_out":
                pnl = (price - pos.entry_price) * decision.shares
                if self._submit_and_log(client, ticker, "sell", decision.shares, price,
                                         decision.reason, account.equity, category="scale_out",
                                         pnl=pnl):
                    portfolio.apply_sell(ticker, decision.shares, price)
                    if ticker not in state.scaled_out_tickers:
                        state.scaled_out_tickers.append(ticker)

            # Anchor ETFs don't get sold on a death cross — held independent
            # of the technical signal by design (see anchor allocation block
            # below). Without this, a death cross sells it and the anchor
            # block immediately rebuys it same-run, churning for no purpose.
            is_anchor = ticker in anchor_tickers
            if not is_anchor and exit_signal.get(ticker) and pos.shares > 0:
                remaining = pos.shares
                pnl = (price - pos.entry_price) * remaining
                if self._submit_and_log(client, ticker, "sell", remaining, price,
                                         signal_reason[ticker], account.equity,
                                         category="signal_exit", pnl=pnl):
                    portfolio.apply_sell(ticker, remaining, price)
                    state.scaled_out_tickers = [t for t in state.scaled_out_tickers if t != ticker]
                    closed_this_run.add(ticker)

        # --- Monthly rebalance: trim oversized positions ---
        if _days_since(state.last_rebalance_date, today) >= CONFIG.portfolio.rebalance_interval_days:
            cap_dollars = max_position_dollars(account.equity)
            for ticker, pos in list(portfolio.positions.items()):
                if ticker not in latest_price:
                    continue
                if ticker in open_order_symbols:
                    continue
                price = latest_price[ticker]
                value = pos.market_value(price)
                if value > cap_dollars:
                    excess_shares = round((value - cap_dollars) / price, 6)
                    if excess_shares > 0:
                        pnl = (price - pos.entry_price) * excess_shares
                        if self._submit_and_log(client, ticker, "sell", excess_shares, price,
                                                 "Monthly rebalance: trimmed to max position size cap",
                                                 account.equity, category="rebalance_trim", pnl=pnl):
                            portfolio.apply_sell(ticker, excess_shares, price)
            state.last_rebalance_date = today.isoformat()

        # Cash that must not be spent again: pending buys, and this run's sales,
        # which have not filled yet. Kept apart from portfolio.cash, which also
        # feeds the equity behind the drawdown pause and the sector cap.
        reserved = _pending_buy_cost(open_orders, latest_price) + max(0.0, portfolio.cash - account.cash)
        if reserved == float("inf"):
            self._note("⚠️ An open buy order has no known price — no new buys until it fills or is cancelled.")

        # --- Anchor allocation (SPEC.md Section 3): force-hold configured
        # anchor ETFs at the standard position size, independent of the
        # technical signal — mirrors halal_bot.backtest.engine exactly.
        # Re-buys automatically if ever stopped out, since "not currently
        # held" is the only gate (plus the open-order check below, which is
        # what actually prevents a double-buy on a same-day re-run).
        for ticker in CONFIG.portfolio.anchor_etf_tickers[:CONFIG.portfolio.anchor_etf_slots]:
            if (ticker not in state.compliant_universe or ticker not in buyable or ticker in portfolio.positions
                    or ticker in open_order_symbols or ticker not in latest_price):
                continue
            price = latest_price[ticker]
            sector = state.sector_map.get(ticker, "Unknown")
            spendable = portfolio.cash - reserved
            dollars = min(max_position_dollars(account.equity), spendable)
            pending_positions = len(open_order_symbols - portfolio.positions.keys())
            allowed, reason = can_open_new_position(
                portfolio, sector, dollars, latest_price,
                pending_positions=pending_positions, min_total_positions=min_total_positions)
            if not allowed:
                continue
            shares = position_size_shares(account.equity, price)
            if shares * price < MIN_ORDER_DOLLARS or shares * price > spendable:
                continue
            if self._submit_and_log(client, ticker, "buy", shares, price,
                                     "Anchor allocation (forced, independent of signal)",
                                     account.equity, category="anchor_buy"):
                portfolio.apply_buy(ticker, sector, shares, price)

        # --- Entries: fixed 2 anchor / 2 TipRanks / 2 signal shape ---
        # anchor_slots/tipranks_slots/old_strategy_slots/min_total_positions
        # computed above (right after portfolio is built) -- this is now a
        # FIXED target, not derived from max_positions_for_equity's
        # equity-scaled table (that table is untouched for the backtester
        # and halal_bot.research.dca_calculator -- this override is
        # live-trading-only). min_total_positions raises the live
        # position-count floor to 6 so can_open_new_position doesn't block
        # filling all three buckets even at equity where the table alone
        # would allow fewer (e.g. today's ~$300-500 equity only tables out
        # to 4). Above the equity where the table itself exceeds 6 (roughly
        # $750+), it still governs and additional slots beyond this fixed
        # 2/2/2 become available -- see can_open_new_position.

        held_tipranks = [t for t in portfolio.positions if state.entry_strategy.get(t) == "tipranks"]
        held_old_strategy = [t for t in portfolio.positions if state.entry_strategy.get(t) == "old_strategy"]
        pending_tipranks = len([t for t in open_order_symbols if t not in portfolio.positions
                                and state.entry_strategy.get(t) == "tipranks"])
        pending_old_strategy = len([t for t in open_order_symbols if t not in portfolio.positions
                                    and state.entry_strategy.get(t) == "old_strategy"])

        # --- TipRanks-driven bucket ---
        # A ticker needs halal compliance (already filtered into
        # compliant_universe) AND Smart Score 10 membership AND analyst
        # Buy-or-better consensus. Both TipRanks conditions fail closed --
        # see tipranks_context -- so a missing/stale snapshot blocks this
        # whole bucket, not the other one.
        #
        # IMPORTANT, stated plainly: this cannot be backtested. TipRanks
        # only exposes the *current* Smart Score/consensus, never a
        # historical point-in-time value, so there is no historical
        # evidence this entry rule performs well -- unlike the technical
        # signal in the bucket below, which was validated across multiple
        # train/test splits (Sharpe 1.5-2.0+). This is a live, unvalidated
        # experiment, not a backtested strategy. halal_bot.backtest.engine
        # is deliberately NOT changed to match -- doing so would just
        # reproduce the same look-ahead bias documented throughout
        # tipranks_context, not produce real validation.
        #
        # Collision priority within the Smart-Score-10 pool: descending AI
        # Stock Analysis score, then descending analyst price-target
        # upside, alphabetical last as a tiebreak.
        from halal_bot.research.tipranks_context import (
            ai_score_map, analyst_buy_tickers, load_snapshot,
            price_target_upside_map, smart_score_10_tickers,
        )
        tipranks_snapshot = load_snapshot()
        smart_score_10 = smart_score_10_tickers(tipranks_snapshot)
        ai_scores = ai_score_map(tipranks_snapshot)
        upside = price_target_upside_map(tipranks_snapshot)
        buy_rated = analyst_buy_tickers(tipranks_snapshot)
        if not buy_rated or not smart_score_10:
            self._note(
                "⚠️ No TipRanks Smart Score / analyst-rating data available (snapshot "
                "missing, stale, or empty) -- the TipRanks entry bucket is blocked until it's refreshed."
            )

        # Anchors are exempt (handled above): they are meant to be re-bought.
        try:
            no_rebuy = closed_this_run | _recently_sold(today, "stop_loss")
            # A new golden cross may re-enter after a signal exit (the tested
            # strategy); a TipRanks score alone may not.
            no_tipranks_rebuy = no_rebuy | _recently_sold(today, "signal_exit")
        except Exception as e:
            log_event("cooldown_check_failed", str(e))
            self._note(f"⚠️ Could not read the trade log ({e}) -- no TipRanks or signal buys this run.")
            no_rebuy = no_tipranks_rebuy = closed_this_run
            tipranks_slots = old_strategy_slots = 0  # fail closed

        def _entry_priority(t: str) -> tuple:
            return (-ai_scores.get(t, -1.0), -upside.get(t, -1.0), t)

        for ticker in sorted(state.compliant_universe, key=_entry_priority):
            if not bucket_has_room(len(held_tipranks), pending_tipranks, tipranks_slots):
                break
            if (ticker in portfolio.positions or ticker in open_order_symbols
                    or ticker not in latest_price or ticker not in buyable or ticker in no_tipranks_rebuy):
                continue
            if ticker not in smart_score_10:
                continue
            if ticker not in buy_rated:
                continue
            price = latest_price[ticker]
            sector = state.sector_map.get(ticker, "Unknown")
            spendable = portfolio.cash - reserved
            dollars = min(max_position_dollars(account.equity), spendable)
            pending_positions = len(open_order_symbols - portfolio.positions.keys())
            allowed, reason = can_open_new_position(
                portfolio, sector, dollars, latest_price,
                pending_positions=pending_positions, min_total_positions=min_total_positions)
            if not allowed:
                continue
            shares = position_size_shares(account.equity, price)
            if shares * price < MIN_ORDER_DOLLARS or shares * price > spendable:
                continue
            if self._submit_and_log(client, ticker, "buy", shares, price, signal_reason[ticker],
                                     account.equity, category="tipranks_buy"):
                portfolio.apply_buy(ticker, sector, shares, price)  # keeps local view consistent for subsequent iterations
                state.entry_strategy[ticker] = "tipranks"
                held_tipranks.append(ticker)

        # --- Old-strategy bucket ---
        # The rules-based entry this bot backtested and validated before
        # TipRanks was introduced -- entry_signal is computed above every
        # run regardless of which buckets are open, so re-enabling it here
        # is just re-gating on it. No live prioritization scheme among
        # simultaneous signals (rank_entries/rank_entries_by_macd were
        # tried in backtesting and rejected -- see halal_bot.signals.strategy
        # and BacktestEngine) -- natural compliant_universe order.
        for ticker in state.compliant_universe:
            if not bucket_has_room(len(held_old_strategy), pending_old_strategy, old_strategy_slots):
                break
            if (ticker in portfolio.positions or ticker in open_order_symbols
                    or ticker not in latest_price or ticker not in buyable or ticker in no_rebuy):
                continue
            if not entry_signal.get(ticker):
                continue
            price = latest_price[ticker]
            sector = state.sector_map.get(ticker, "Unknown")
            spendable = portfolio.cash - reserved
            dollars = min(max_position_dollars(account.equity), spendable)
            pending_positions = len(open_order_symbols - portfolio.positions.keys())
            allowed, reason = can_open_new_position(
                portfolio, sector, dollars, latest_price,
                pending_positions=pending_positions, min_total_positions=min_total_positions)
            if not allowed:
                continue
            shares = position_size_shares(account.equity, price)
            if shares * price < MIN_ORDER_DOLLARS or shares * price > spendable:
                continue
            if self._submit_and_log(client, ticker, "buy", shares, price, signal_reason[ticker],
                                     account.equity, category="buy"):
                portfolio.apply_buy(ticker, sector, shares, price)
                state.entry_strategy[ticker] = "old_strategy"
                held_old_strategy.append(ticker)

        self._note(self._daily_summary(account, portfolio))

        if self.live:
            log_equity_snapshot(today.isoformat(), account.equity, account.cash)
            state.previous_equity = account.equity
            save_run_state(state)

        return account, portfolio, period_return_pct

    _CATEGORY_LABELS = {
        "buy": ("🔵", "SIGNAL BUY"),
        "tipranks_buy": ("🟢", "TIPRANKS BUY"),
        "anchor_buy": ("⚓", "ANCHOR BUY"),
        "stop_loss": ("🛑", "STOP-LOSS SELL"),
        "scale_out": ("💰", "PROFIT-TAKE SELL"),
        "signal_exit": ("🔵", "SIGNAL EXIT SELL"),
        "rebalance_trim": ("⚖️", "REBALANCE TRIM"),
    }

    def _free_for_stop_loss(self, client: AlpacaClient, ticker: str, held: float, price: float,
                             orders: list[dict]) -> float:
        """Shares a stop-loss can sell although `ticker` has open orders. Market
        sells (this bot's own, waiting for the open) already do its job and are
        left alone; any other order ties up the shares or gets the sale refused,
        so it is cancelled."""
        selling, blocking = 0.0, []
        for o in orders:
            if o["side"] == "sell" and o["type"] == "market":
                selling += o["qty"] or (o["notional"] or 0.0) / price
            else:
                blocking.append(o)
        free = round(held - selling, 9)  # Alpaca's share precision
        if free <= 0 or not blocking:
            return free
        try:
            for o in blocking:
                filled = client.cancel_order(o["id"]) == "filled"
                size = f"{o['qty']:g} shares" if o["qty"] else f"${o['notional'] or 0:,.2f}"
                limit = f", limit ${o['limit_price']:,.2f}" if o["limit_price"] else ""
                order = f"open {o['type']} {o['side']} order on {ticker} ({size}{limit})"
                self._note(f"ℹ️ The {order} filled before it could be cancelled." if filled
                           else f"🚫 Cancelled the {order}: it blocked the stop-loss.")
                log_event("blocking_order_cleared", ticker, order=o, filled=filled)
            # It may have filled, wholly or partly, before the cancel took effect.
            position = client.get_account_snapshot().positions.get(ticker)
        except Exception as e:  # must not stop the other stop-losses
            log_event("stop_loss_blocked", f"{ticker}: {e}")
            self._note(f"🛑 STOP-LOSS BLOCKED for {ticker}: could not finish clearing its open orders ({e}). "
                       f"Nothing was sold, and an order may already be cancelled. Will retry next run. "
                       f"Check Alpaca now.")
            return 0.0
        return round(position["qty"] - selling, 9) if position else 0.0

    def _submit_and_log(self, client: AlpacaClient, ticker: str, side: str, shares: float,
                         price: float, reason: str, equity: float, category: str,
                         pnl: float | None = None) -> bool:
        """Returns True if the trade actually happened (or this is a dry run, or
        a sale that can't be confirmed either way -- see below) so callers only update local cash/position bookkeeping for trades
        that really executed. A submission failure is caught here rather
        than left to crash run_once — that would lose state bookkeeping for
        every earlier trade that already executed this same run."""
        if self.live and side == "buy" and load_state().trading_paused:
            if not self._paused_mid_run:  # say it once, not once per candidate
                self._note("⏸️ Paused during this run — no further buys.")
                self._paused_mid_run = True
            return False
        if side == "buy" and self._order_outcome_unknown:
            return False
        if self.live:
            try:
                client.submit_market_order(ticker, shares, side)
            except Exception as e:
                log_event("order_submit_failed", f"{side} {shares} {ticker}: {e}",
                           category=category)
                self._note(f"⚠️ ORDER FAILED: {side} {shares:g} {ticker} @ ~${price:.2f} — {e}")
                if not is_refusal(e):
                    # Not a refusal (timeout, server error): it may have gone through,
                    # so another buy could repeat it or overspend.
                    self._order_outcome_unknown = True
                    self._note("⚠️ That order may still have gone through — no further buys this run. Check Alpaca.")
                if side == "buy" or not isinstance(e, OrderOutcomeUnknown):
                    return False
                # Recorded as sold: forgetting it would allow a re-buy or a second
                # profit-take. If it was not sold it is still held next run, and
                # its stop-loss is tried again.
                reason += " (UNCONFIRMED: no reply from Alpaca)"
        emoji, label = self._CATEGORY_LABELS.get(category, ("⚪", side.upper()))
        prefix = "" if self.live else "🧪 [DRY RUN] "
        pnl_text = f" (P&L {pnl:+,.2f})" if pnl is not None else ""
        self._note(f"{prefix}{emoji} {label}: {shares:g} {ticker} @ ~${price:.2f}{pnl_text}\n   {reason}")
        trade_date = datetime.now(timezone.utc).date().isoformat()
        log_trade(ticker, trade_date, side, shares, price, reason, equity,
                   category=category, pnl=pnl, dry_run=not self.live)
        self.trade_records.append({
            "date": trade_date, "action": category, "ticker": ticker,
            "shares": shares, "price": price,
        })
        return True

    def _daily_summary(self, account: AccountSnapshot, portfolio: PortfolioState) -> str:
        lines = [
            "📅 DAILY SUMMARY",
            f"💰 Equity: ${account.equity:,.2f}  |  💵 Cash: ${account.cash:,.2f}",
        ]
        pnl_line = total_pnl_line(account.equity)
        if pnl_line:
            lines.append(pnl_line)
        lines.append(f"📈 Open positions: {len(portfolio.positions)}/{effective_position_cap(account.equity)}")
        if portfolio.trading_paused:
            lines.append("⏸️ Status: PAUSED")
        return "\n".join(lines)

    def _ai_narrate(self, account: AccountSnapshot, portfolio: PortfolioState,
                     period_return_pct: float) -> str | None:
        """Section 8: low-frequency (once/day, this call site only) plain-English
        narration of state the rules engine already decided — never a trade decision.
        Degrades silently to None (deterministic summary still sends) if no
        ANTHROPIC_API_KEY is set or the API call fails for any reason."""
        import os
        if not os.getenv("ANTHROPIC_API_KEY"):
            return None
        from halal_bot.ai_summary.summarizer import generate_portfolio_summary

        try:
            return generate_portfolio_summary(
                equity=account.equity,
                cash=account.cash,
                positions=account.positions,
                recent_trades=self.trade_records,
                period_return_pct=period_return_pct,
            )
        except Exception as e:
            log_event("ai_summary_failed", str(e))
            return None

    async def _send_telegram_summary(self, account: AccountSnapshot, portfolio: PortfolioState,
                                       period_return_pct: float) -> None:
        from halal_bot.telegram.bot import send_alert

        narration = self._ai_narrate(account, portfolio, period_return_pct)
        parts = ([f"🤖 {narration}", ""] if narration else []) + self.messages
        text = "\n".join(parts)
        for i in range(0, len(text), 4000):  # Telegram rejects messages over 4096
            for attempt in (1, 2):
                try:
                    await send_alert(text[i:i + 4000])
                    break
                except Exception as e:  # trades are already done -- this is not a crashed run
                    if attempt == 2:
                        log_event("telegram_send_failed", str(e))
                        print(f"(part of the Telegram summary was not sent: {e})")


def run_once(live: bool = False) -> str:
    return DailyRunner(live=live).run_once()
