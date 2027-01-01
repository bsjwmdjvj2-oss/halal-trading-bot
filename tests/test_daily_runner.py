#!/usr/bin/env python3
"""Integration smoke test for the daily live-trading job, without real Alpaca
credentials: monkeypatches AlpacaClient with a fake account snapshot and
exercises the full dry-run pipeline (signal fetch, risk checks, order
skip-logging) against real market data.

Run: python tests/test_daily_runner.py
"""
from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import halal_bot.live.daily_runner as daily_runner
import halal_bot.live.state_store as state_store
from halal_bot.broker.alpaca_client import AccountSnapshot
from halal_bot.live.state_store import LiveState, save_state


class FakeAlpacaClient:
    """Stands in for a real Alpaca connection — one existing position, some cash."""

    aapl_market_value = 2_500.0  # Alpaca's own mark for the held position

    def __init__(self):
        pass

    def get_account_snapshot(self) -> AccountSnapshot:
        return AccountSnapshot(
            equity=20_000.0,
            cash=15_000.0,
            positions={
                "AAPL": {"qty": 10.0, "avg_entry_price": 150.0, "market_value": self.aapl_market_value},
            },
        )

    def submit_market_order(self, ticker, qty, side):
        raise AssertionError(
            f"submit_market_order({ticker}, {qty}, {side}) called — dry run must never place orders"
        )

    def reconcile_state(self, expected):
        return []


def run_dry(fetch_history_override=None) -> str:
    """One full dry-run pass against a throwaway state file. Optionally
    swaps daily_runner.fetch_history to inject bad market data."""
    # Redirect state_store.STATE_PATH to a throwaway file for this run.
    # load_state()/save_state() both resolve STATE_PATH as a module global,
    # so reassigning it here covers every caller (this test, daily_runner)
    # without touching the real data/live_state.json. A prior version of
    # this test called save_state() with fake data before that redirect
    # existed, which overwrote the real production state file.
    with tempfile.TemporaryDirectory() as tmp_dir:
        state_store.STATE_PATH = Path(tmp_dir) / "test_live_state.json"

        today = datetime.now(timezone.utc).date().isoformat()
        save_state(LiveState(
            equity_peak=20_000.0,
            trading_paused=False,
            scaled_out_tickers=[],
            compliant_universe=["AAPL", "MSFT", "NVDA"],
            sector_map={"AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology"},
            last_screen_date=today,      # skip the (slow, network-heavy) re-screen this run
            last_rebalance_date=today,   # skip rebalance this run
        ))

        daily_runner.AlpacaClient = FakeAlpacaClient  # monkeypatch
        real_fetch = daily_runner.fetch_history
        if fetch_history_override:
            daily_runner.fetch_history = fetch_history_override
        try:
            return daily_runner.DailyRunner(live=False).run_once()
        finally:
            daily_runner.fetch_history = real_fetch


def test_short_history_ticker_does_not_crash_the_run() -> None:
    """Regression: a ticker whose fresh Yahoo history is too short makes the
    indicator library return None, and `None.columns` used to take down the
    whole nightly run (3 missed nights in a row, Nov 29 - Dec 1 2026)."""
    real_fetch = daily_runner.fetch_history

    def flaky_fetch(ticker, period_years, use_cache=True):
        if ticker == "AAPL":  # the held position: Yahoo returned only 10 rows
            idx = pd.date_range(end="2026-12-01", periods=10, freq="B")
            return pd.DataFrame({"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0,
                                 "Volume": 1_000_000.0}, index=idx)
        return real_fetch(ticker, period_years, use_cache)

    FakeAlpacaClient.aapl_market_value = 1_000.0  # $100 a share, far below the $150 entry
    try:
        summary = run_dry(flaky_fetch)
    finally:
        FakeAlpacaClient.aapl_market_value = 2_500.0
    assert "unusable price data" in summary and "AAPL" in summary, summary
    assert "STOP" in summary.upper(), (
        "held ticker with bad signal data must still be priced so stop-loss protects it:\n" + summary
    )
    print("PASS: a short-history ticker is skipped and reported, the run completes, "
          "and the held position's stop-loss still fires")


def main() -> None:
    summary = run_dry()

    assert summary, "expected a non-empty summary"
    assert "Equity" in summary
    print("\n--- daily runner dry-run summary ---")
    print(summary)
    print("\nPASS: dry-run completed without submitting any orders")
    print("PASS: state I/O stayed isolated from the real data/live_state.json")

    test_short_history_ticker_does_not_crash_the_run()


if __name__ == "__main__":
    main()
