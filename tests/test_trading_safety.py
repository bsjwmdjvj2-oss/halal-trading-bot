#!/usr/bin/env python3
"""Fault-injection tests for the live daily run: data outages, stop-loss
re-buys, /pause during a run, unfilled orders, snapshot publishing and
Telegram failures. Fully offline -- fake broker, synthetic prices, temp state
file, no log files, no Telegram.

Run: python tests/test_trading_safety.py
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import halal_bot.live.daily_runner as dr
import halal_bot.live.state_store as ss
import halal_bot.research.tipranks_context as tr
import halal_bot.screening.rules as screening
import halal_bot.telegram.bot as bot
from halal_bot.broker.alpaca_client import AccountSnapshot
from halal_bot.data.fundamentals import Fundamentals
from halal_bot.live.state_store import LiveState, load_state, save_state
from halal_bot.screening.watchlist import Instrument

TODAY = datetime.now(timezone.utc).date()
REAL_WATCHLIST = dr.load_watchlist
REAL_TIPRANKS = {name: getattr(tr, name) for name in (
    "load_snapshot", "smart_score_10_tickers", "analyst_buy_tickers", "ai_score_map", "price_target_upside_map")}


def _stub_side_effects():
    for name in ("log_event", "log_signal", "log_trade", "log_equity_snapshot", "log_screening"):
        setattr(dr, name, lambda *a, **k: None)
    dr.total_pnl_line = lambda equity: None


def pos(entry, price, qty=0.5):
    return {"qty": qty, "avg_entry_price": entry, "market_value": qty * price}


def trade(ticker, days_ago, category="stop_loss", dry_run=False):
    return {"date": pd.Timestamp(TODAY - timedelta(days=days_ago)), "ticker": ticker,
            "action": "sell", "category": category, "dry_run": dry_run}


def pending(ticker, side="buy", qty=None, notional=None, limit_price=None, type="market", id="o1"):
    return {"id": id, "ticker": ticker, "side": side, "type": type, "qty": qty, "notional": notional,
            "limit_price": limit_price}


QUANTITIES = {}  # ticker -> shares in the last run()'s order


def state_with(universe, **kw):
    kw.setdefault("last_screen_date", TODAY.isoformat())
    kw.setdefault("last_rebalance_date", TODAY.isoformat())
    return LiveState(equity_peak=300.0, compliant_universe=list(universe),
                     sector_map={t: f"S{i}" for i, t in enumerate(universe)}, **kw)


def run(state, positions=None, *, open_orders=(), entry=(), exit_=(), buy_rated=(),
        fetch_raises=(), trades=(), during_fetch=None, watchlist=None, on_cancel=None, snapshot=None):
    """One live-mode run_once() with everything external faked. Returns
    (orders, telegram_messages, saved_state). `snapshot`: read this TipRanks
    file with the real code instead of using buy_rated."""
    _stub_side_effects()
    positions = positions or {}
    orders, sent = [], []
    QUANTITIES.clear()

    class FakeAlpaca:
        def get_account_snapshot(self):
            held = sum(p["market_value"] for p in positions.values())
            return AccountSnapshot(equity=300.0, cash=300.0 - held, positions=positions)

        def get_open_orders(self):  # a bare ticker means a pending buy of 0.1 shares
            return [o if isinstance(o, dict) else pending(o, qty=0.1) for o in open_orders]

        def submit_market_order(self, ticker, qty, side):
            orders.append((side, ticker))
            QUANTITIES[ticker] = qty

        def cancel_order(self, order_id):
            orders.append(("cancel", order_id))
            return on_cancel(positions) if on_cancel else "canceled"

    def price_of(ticker):
        p = positions.get(ticker)
        return p["market_value"] / p["qty"] if p else 100.0

    def fetch(ticker, period_years, use_cache=True):
        if during_fetch:
            during_fetch()
        if ticker in fetch_raises:
            raise RuntimeError("Too Many Requests. Rate limited.")
        px = price_of(ticker)
        df = pd.DataFrame({c: [px] * 60 for c in ("Open", "High", "Low", "Close", "Volume")},
                          index=pd.date_range(end=TODAY, periods=60))
        df.attrs["t"] = ticker
        return df

    def signals(df):
        out = df.copy()
        out["entry_signal"] = df.attrs["t"] in entry
        out["exit_signal"] = df.attrs["t"] in exit_
        out["signal_reason"] = "test signal"
        out["rsi"] = 50.0
        return out

    dr.AlpacaClient, dr.fetch_history, dr.generate_signals = FakeAlpaca, fetch, signals
    frame = pd.DataFrame(list(trades), columns=["date", "ticker", "action", "category", "dry_run"])
    dr.load_all_trades = lambda **_: frame
    tr.load_snapshot = lambda: {}
    tr.smart_score_10_tickers = tr.analyst_buy_tickers = lambda s: set(buy_rated)
    tr.ai_score_map = tr.price_target_upside_map = lambda s: {}
    if snapshot:
        for name, real in REAL_TIPRANKS.items():
            setattr(tr, name, real)
        tr.load_snapshot = lambda: REAL_TIPRANKS["load_snapshot"](snapshot)

    save_state(state)
    runner = dr.DailyRunner(live=True)

    async def capture(*a):
        sent.append("\n".join(runner.messages))

    runner._send_telegram_summary = capture
    real_watchlist = dr.load_watchlist
    if watchlist or real_watchlist is REAL_WATCHLIST:  # else screening_data() set it
        dr.load_watchlist = watchlist or _watchlist(*state.compliant_universe)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            runner.run_once()
    finally:
        dr.load_watchlist = real_watchlist
    return orders, sent, load_state()


def _outage(ticker):
    raise RuntimeError("Too Many Requests. Rate limited.")


def _good(ticker):
    return Fundamentals(ticker, market_cap=1e9, total_debt=1e7, total_cash=1e7,
                        total_revenue=1e8, interest_income=0.0, sector="Technology", industry="Software")


def _watchlist(*tickers):
    return lambda: [Instrument(ticker=t, name=t, sector="Technology", is_etf=False) for t in tickers]


@contextlib.contextmanager
def screening_data(watchlist, fetch_fundamentals):
    real = dr.load_watchlist, screening.fetch_fundamentals
    dr.load_watchlist, screening.fetch_fundamentals = watchlist, fetch_fundamentals
    try:
        yield
    finally:
        dr.load_watchlist, screening.fetch_fundamentals = real


def test_failed_rescreen_keeps_last_list_and_still_stops_losses():
    old = (TODAY - timedelta(days=40)).isoformat()
    with screening_data(_watchlist("AAA", "BBB"), _outage):
        orders, sent, st = run(state_with(["AAA", "BBB"], last_screen_date=old), {"AAA": pos(100, 60)})
    assert st.compliant_universe == ["AAA", "BBB"], f"last verified list lost: {st.compliant_universe}"
    assert st.last_screen_date == old, "a failed screen must be retried next run"
    assert ("sell", "AAA") in orders, f"stop-loss skipped: {orders}"
    assert sent and "RE-SCREEN INCOMPLETE" in sent[0], f"failure not reported: {sent}"


def test_no_universe_at_all_still_protects_held_positions():
    with screening_data(_watchlist("AAA", "BBB"), _outage):
        orders, sent, st = run(state_with([], last_screen_date=None), {"AAA": pos(100, 60)})
    assert orders == [("sell", "AAA")], orders
    assert sent, "run must still report to Telegram"
    assert st.last_screen_date is None


def test_screen_with_a_few_missing_tickers_is_accepted():
    names = [f"T{i:02d}" for i in range(20)]

    def mostly_good(t):
        return _outage(t) if t == "T00" else _good(t)

    with screening_data(_watchlist(*names), mostly_good):
        _, _, st = run(state_with(["OLD"], last_screen_date="2000-01-01"))
    assert st.compliant_universe == names[1:], st.compliant_universe
    assert st.last_screen_date == TODAY.isoformat()


def test_partly_failed_screen_still_applies_the_verdicts_it_got():
    """Halal fails closed: a stock just judged non-compliant must not be bought
    just because many OTHER tickers could not be screened."""
    names = [f"T{i:02d}" for i in range(10)]

    def data(t):
        if t in ("T07", "T08", "T09"):
            return _outage(t)
        if t == "T00":  # fully screened: far too much debt
            return Fundamentals(t, market_cap=1e9, total_debt=9e8, total_cash=1e7, total_revenue=1e8,
                                interest_income=0.0, sector="Technology", industry="Software")
        return _good(t)

    with screening_data(_watchlist(*names), data):
        old = (TODAY - timedelta(days=40)).isoformat()
        orders, sent, st = run(state_with(names, last_screen_date=old),
                               {"T01": pos(100, 100)}, buy_rated=("T00",))
    assert "T00" not in st.compliant_universe, "kept a stock just judged non-compliant"
    assert ("buy", "T00") not in orders, f"bought a non-compliant stock: {orders}"
    assert set(st.compliant_universe) == set(names[1:]), st.compliant_universe
    assert st.last_screen_date == old, "incomplete screen must be retried"


def test_ticker_without_data_keeps_its_old_verdict_only():
    names = [f"T{i:02d}" for i in range(20)]

    def data(t):
        return _outage(t) if t in ("T00", "T01") else _good(t)

    with screening_data(_watchlist(*names), data):
        old = (TODAY - timedelta(days=40)).isoformat()
        _, sent, st = run(state_with(["T01"], last_screen_date=old), {"T01": pos(100, 100)})
    assert "T01" in st.compliant_universe, "a download error removed a verified stock for a month"
    assert "T00" not in st.compliant_universe, "a never-screened stock must not be added"
    assert "COMPLIANCE REVIEW" not in sent[0], "false alarm for a held stock"
    assert "T00" in sent[0] and "T01" in sent[0], "say which tickers were not checked"
    assert st.last_screen_date == old, "a kept verdict must be re-checked next run, not in a month"


def test_empty_saved_list_is_rescreened_at_once():
    with screening_data(_watchlist("AAA"), _good):
        _, _, st = run(state_with([], last_screen_date=TODAY.isoformat()))
    assert st.compliant_universe == ["AAA"], "an empty list left by the old bug never heals"


def test_unreadable_trade_log_blocks_new_buys():
    def broken():
        raise ValueError("corrupt log")

    _stub_side_effects()
    real = dr._recently_sold
    dr._recently_sold = lambda today, category: broken()
    try:
        orders, sent, _ = run(state_with(["AAA"]), buy_rated=("AAA",))
    finally:
        dr._recently_sold = real
    assert orders == [], f"bought without knowing the cooldown: {orders}"


def test_one_bad_log_line_is_skipped():
    import dataclasses
    import halal_bot.dashboard.data as data

    real = data.CONFIG
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "trades_2026-01-01.jsonl"
        log.write_text('{"date": "2026-01-01", "ticker": "AAA", "category": "stop_loss"}\n{"date": "20')
        data.CONFIG = dataclasses.replace(real, log_dir=Path(tmp))
        data.log_event = lambda *a, **k: None
        try:
            assert list(data.load_all_trades()["ticker"]) == ["AAA"]
        finally:
            data.CONFIG = real


def test_pause_and_run_save_cannot_interleave():
    """The bot and the nightly job are separate processes: both hold one file
    lock while they read-modify-write the state."""
    import fcntl
    import threading

    save_state(LiveState())
    with open(ss.STATE_PATH.with_suffix(".lock"), "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        workers = [threading.Thread(target=ss.set_paused, args=(True,)),
                   threading.Thread(target=ss.save_run_state, args=(LiveState(),))]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=0.3)
        assert all(w.is_alive() for w in workers), "a state write ignored the lock"
        fcntl.flock(held, fcntl.LOCK_UN)
    for w in workers:
        w.join(timeout=5)
    assert load_state().trading_paused is True


def test_rate_limited_income_statement_is_not_a_pass():
    import halal_bot.data.fundamentals as fundamentals

    class Ticker:
        info = {"marketCap": 1e9, "totalDebt": 1e7, "totalCash": 1e7, "totalRevenue": 1e8}

        def __init__(self, t):
            pass

        @property
        def income_stmt(self):
            raise RuntimeError("Too Many Requests. Rate limited.")

    real = fundamentals.yf.Ticker
    fundamentals.yf.Ticker = Ticker
    try:
        fundamentals.fetch_fundamentals("AAA")
    except RuntimeError:
        pass
    else:
        raise AssertionError("rate limit swallowed: the impure-income check would be skipped")
    finally:
        fundamentals.yf.Ticker = real


def test_empty_income_statement_is_not_a_pass():
    """What yfinance really does on a rate limit: no error, just an empty table."""
    import halal_bot.data.fundamentals as fundamentals

    class Ticker:
        info = {"marketCap": 1e9, "totalDebt": 1e7, "totalCash": 1e7, "totalRevenue": 1e8}
        income_stmt = pd.DataFrame()

        def __init__(self, t):
            pass

    real = fundamentals.yf.Ticker
    fundamentals.yf.Ticker = Ticker
    try:
        got = fundamentals.fetch_fundamentals("AAA")
    finally:
        fundamentals.yf.Ticker = real
    stock = Instrument(ticker="AAA", name="AAA", sector="Technology", is_etf=False)
    assert screening.screen_instrument(stock, got).screened is False, "impure-income check silently skipped"

    got.total_debt = 9e8  # a check that did run already fails: that verdict stands
    result = screening.screen_instrument(stock, got)
    assert result.screened and not result.compliant

    etf = Instrument(ticker="SPUS", name="SPUS", sector="Broad Market ETF", is_etf=True)
    got.total_debt = None
    assert screening.screen_instrument(etf, got).compliant, "ETFs have no income statement"


def test_half_written_equity_line_does_not_crash_the_run():
    import dataclasses
    import halal_bot.dashboard.data as data

    real = data.CONFIG
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "equity_history.jsonl").write_text(
            '{"timestamp": "2026-01-01T21:30", "date": "2026-01-01", "equity": 300.0}\n{"timesta')
        data.CONFIG = dataclasses.replace(real, log_dir=Path(tmp))
        data.log_event = lambda *a, **k: None
        try:
            assert list(data.load_equity_history()) == [300.0]
        finally:
            data.CONFIG = real


def test_pause_still_works_if_the_file_lock_does_not():
    import fcntl

    def unsupported(*a):
        raise OSError("locks not supported here")

    real, fcntl.flock = fcntl.flock, unsupported
    real_log, ss.log_event = getattr(ss, "log_event", None), lambda *a, **k: None
    try:
        save_state(LiveState())
        ss.set_paused(True)
        assert load_state().trading_paused is True
    finally:
        fcntl.flock = real
        ss.log_event = real_log


def test_half_written_trade_line_blocks_buys_instead_of_forgetting_a_stop():
    """The torn line may BE the stop-loss, so the cooldown must not guess."""
    import dataclasses
    import halal_bot.dashboard.data as data

    real = data.CONFIG
    with tempfile.TemporaryDirectory() as tmp:
        data.CONFIG = dataclasses.replace(real, log_dir=Path(tmp))
        data.log_event = lambda *a, **k: None
        dr.load_all_trades = data.load_all_trades
        try:
            old = Path(tmp) / f"trades_{TODAY - timedelta(days=90)}.jsonl"
            old.write_text('{"date": "20')
            assert dr._recently_sold(TODAY, "stop_loss") == set(), "an old torn line must not block for ever"
            (Path(tmp) / f"trades_{TODAY}.jsonl").write_text('{"date": "' + str(TODAY) + '", "tick')
            try:
                dr._recently_sold(TODAY, "stop_loss")
            except ValueError:
                pass
            else:
                raise AssertionError("a torn trade line inside the cooldown was silently skipped")
        finally:
            data.CONFIG = real


def test_next_log_record_does_not_glue_onto_a_torn_line():
    import dataclasses
    import halal_bot.logging_utils as logs

    real = logs.CONFIG
    with tempfile.TemporaryDirectory() as tmp:
        logs.CONFIG = dataclasses.replace(real, log_dir=Path(tmp))
        try:
            torn = logs._log_path("trades")
            torn.write_text('{"half')
            logs.log_trade("AAA", str(TODAY), "sell", 1.0, 10.0, "stop", 300.0, category="stop_loss")
            assert '"ticker": "AAA"' in torn.read_text().splitlines()[-1]
            assert torn.read_text().splitlines()[0] == '{"half'
        finally:
            logs.CONFIG = real


def test_daily_summary_ends_at_open_positions():
    _, sent, _ = run(state_with(["AAA"]), {"AAA": pos(100, 100)})
    last = sent[0].splitlines()[-1]
    assert last.startswith("📈 Open positions"), f"message continues after open positions: {last!r}"


def test_telegram_timeout_is_retried():
    _stub_side_effects()
    runner = dr.DailyRunner(live=True)
    runner._ai_narrate = lambda *a: None
    runner.messages = ["y" * 100] * 90
    got, calls = [], []

    async def flaky(text):
        from telegram.error import TimedOut
        calls.append(1)
        if len(calls) == 1:
            raise TimedOut()
        got.append(text)

    real = bot.send_alert
    bot.send_alert = flaky
    try:
        asyncio.run(runner._send_telegram_summary(None, None, 0.0))
    finally:
        bot.send_alert = real
    assert "".join(got) == "\n".join(runner.messages), "a single timeout lost part of the report"


def test_stopped_out_stock_is_not_bought_back():
    state = state_with(["AAA"], entry_strategy={"AAA": "tipranks"})
    orders, _, _ = run(state, {"AAA": pos(100, 60)}, buy_rated=("AAA",))
    assert orders == [("sell", "AAA")], f"sold and immediately re-bought: {orders}"


def test_stop_loss_cooldown_lasts_30_days():
    orders, _, _ = run(state_with(["AAA"]), buy_rated=("AAA",), trades=[trade("AAA", 10)])
    assert orders == [], f"bought inside the cooldown: {orders}"
    orders, _, _ = run(state_with(["AAA"]), entry=("AAA",), trades=[trade("AAA", 10)])
    assert orders == [], f"signal bucket ignored the cooldown: {orders}"
    orders, _, _ = run(state_with(["AAA"]), buy_rated=("AAA",), trades=[trade("AAA", 31)])
    assert orders == [("buy", "AAA")], f"cooldown never expired: {orders}"
    orders, _, _ = run(state_with(["AAA"]), buy_rated=("AAA",), trades=[trade("AAA", 10, dry_run=True)])
    assert orders == [("buy", "AAA")], "a dry-run stop-loss must not block a real buy"


def test_signal_exit_is_not_rebought_in_the_same_run():
    state = state_with(["AAA"], entry_strategy={"AAA": "tipranks"})
    orders, _, _ = run(state, {"AAA": pos(100, 100)}, exit_=("AAA",), buy_rated=("AAA",))
    assert orders == [("sell", "AAA")], orders


def test_anchor_etf_is_still_rebought_after_a_stop():
    orders, _, _ = run(state_with(["SPUS"]), {"SPUS": pos(100, 60)})
    assert orders == [("sell", "SPUS"), ("buy", "SPUS")], f"anchor design changed: {orders}"


def test_price_download_errors_do_not_kill_the_run():
    orders, sent, _ = run(state_with(["AAA", "BBB", "CCC"]), {"AAA": pos(100, 60)},
                          fetch_raises=("AAA", "BBB"))
    assert ("sell", "AAA") in orders, f"held stock lost its stop-loss when Yahoo failed: {orders}"
    assert "unusable price data" in sent[0] and "BBB" in sent[0], sent[0]


def test_pause_sent_during_a_run_is_kept_and_stops_buying():
    orders, sent, st = run(state_with(["AAA", "BBB"]), {"BBB": pos(100, 60)}, buy_rated=("AAA",),
                           during_fetch=lambda: ss.set_paused(True))
    assert st.trading_paused is True, "the run overwrote /pause"
    assert ("buy", "AAA") not in orders, f"bought after /pause: {orders}"
    assert ("sell", "BBB") in orders, "pausing must not disable stop-losses"


def test_unfilled_buy_orders_still_occupy_their_bucket():
    state = state_with(["SIG1", "SIG2", "SIG3"],
                       entry_strategy={"SIG1": "old_strategy", "SIG2": "old_strategy"})
    orders, _, st = run(state, open_orders=("SIG1", "SIG2"), entry=("SIG1", "SIG2", "SIG3"))
    assert orders == [], f"bought a third signal stock with both slots pending: {orders}"
    assert st.entry_strategy == {"SIG1": "old_strategy", "SIG2": "old_strategy"}, st.entry_strategy


def test_telegram_failures_and_long_messages():
    _stub_side_effects()
    runner = dr.DailyRunner(live=True)
    runner._ai_narrate = lambda *a: None
    got = []

    async def record(text):
        assert len(text) <= 4096, f"message of {len(text)} chars would be rejected"
        got.append(text)

    async def time_out(text):
        from telegram.error import TimedOut
        raise TimedOut()

    real = bot.send_alert
    try:
        runner.messages = ["x" * 100] * 90
        bot.send_alert = record
        asyncio.run(runner._send_telegram_summary(None, None, 0.0))
        assert "".join(got) == "\n".join(runner.messages), "content lost when splitting"
        bot.send_alert = time_out
        with contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(runner._send_telegram_summary(None, None, 0.0))  # must not raise
    finally:
        bot.send_alert = real


def test_snapshot_publish_survives_a_newer_remote():
    """A code push lands on GitHub before the server has pulled it: the nightly
    publish must still succeed, without moving the server's checkout."""
    from scripts.update_dashboard_snapshot import publish_snapshot

    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")

    def git(cwd, *args):
        done = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True)
        assert done.returncode == 0, f"git {' '.join(args)}: {done.stderr}"
        return done.stdout.strip()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        git(tmp, "init", "-q", "--bare", "-b", "master", "remote.git")
        git(tmp, "clone", "-q", "remote.git", "server")
        server, laptop = tmp / "server", tmp / "laptop"
        (server / "snap.json").write_text("1")
        git(server, "checkout", "-q", "-B", "master")
        git(server, "add", ".")
        git(server, "commit", "-qm", "init")
        git(server, "push", "-q", "origin", "master")
        git(tmp, "clone", "-q", "remote.git", "laptop")
        (laptop / "code.py").write_text("new code")
        git(laptop, "add", ".")
        git(laptop, "commit", "-qm", "code push")
        git(laptop, "push", "-q")

        before = git(server, "rev-parse", "HEAD")
        (server / "snap.json").write_text("2")
        saved = dict(os.environ)
        os.environ.update(env)
        try:
            assert publish_snapshot(server, server / "snap.json", "nightly") == "pushed"
        finally:
            os.environ.clear()
            os.environ.update(saved)

        assert git(tmp / "remote.git", "show", "master:snap.json") == "2"
        assert git(tmp / "remote.git", "show", "master:code.py") == "new code", "code push overwritten"
        assert git(server, "rev-parse", "HEAD") == before, "nightly job must not deploy code"
        assert git(server, "status", "--porcelain") == "", "checkout left dirty"
        git(server, "pull", "--ff-only", "-q")  # what /update runs


def test_secret_copies_are_ignored_by_git():
    for name in (".env", ".env.save", ".env.bak", "graphify-out/graph.json"):
        done = subprocess.run(["git", "check-ignore", "-q", name], cwd=ROOT)
        assert done.returncode == 0, f"{name} could be committed to the public repo"
    done = subprocess.run(["git", "check-ignore", "-q", ".env.example"], cwd=ROOT)
    assert done.returncode != 0, ".env.example should stay tracked"


def test_overlapping_runs_do_not_buy_twice():
    """/invest (bot process) and the nightly job start together."""
    import threading

    run(state_with(["AAA"]), buy_rated=("AAA",))  # installs the fakes
    book = []

    class Shared:
        def get_account_snapshot(self):
            return AccountSnapshot(equity=300.0, cash=300.0, positions={})

        def get_open_orders(self):
            return [pending(t, qty=q) for t, q in book]

        def submit_market_order(self, ticker, qty, side):
            book.append((ticker, qty))

    fetch, both_in = dr.fetch_history, threading.Barrier(2)

    def slow_fetch(*a, **k):  # without a run lock both runs meet here, past their order check
        with contextlib.suppress(threading.BrokenBarrierError):
            both_in.wait(timeout=0.5)
        return fetch(*a, **k)

    async def quiet(*a):
        pass

    def go():
        runner = dr.DailyRunner(live=True)
        runner._send_telegram_summary = quiet
        runner.run_once()

    dr.AlpacaClient, dr.fetch_history = Shared, slow_fetch
    real, dr.load_watchlist = dr.load_watchlist, _watchlist("AAA")
    save_state(state_with(["AAA"]))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            workers = [threading.Thread(target=go) for _ in range(2)]
            for w in workers:
                w.start()
            for w in workers:
                w.join(timeout=20)
    finally:
        dr.load_watchlist = real
    assert not any(w.is_alive() for w in workers), "a run never finished"
    assert [t for t, _ in book] == ["AAA"], f"bought twice: {book}"


def test_run_that_cannot_get_the_lock_still_stops_losses_but_buys_nothing():
    import fcntl

    real_wait, dr.RUN_LOCK_WAIT_SECONDS = dr.RUN_LOCK_WAIT_SECONDS, 0.2
    real_log, ss.log_event = ss.log_event, lambda *a, **k: None
    try:
        with open(ss.STATE_PATH.with_suffix(".run.lock"), "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            orders, sent, st = run(state_with(["AAA", "BBB", "SPUS"]), {"BBB": pos(100, 60)}, buy_rated=("AAA",))
    finally:
        dr.RUN_LOCK_WAIT_SECONDS, ss.log_event = real_wait, real_log
    assert orders == [("sell", "BBB")], orders
    assert "no new buys" in sent[0].lower(), sent[0]
    assert st.trading_paused is False, "a lock problem must not leave the bot paused"


def test_order_filling_while_the_run_starts_is_not_missed():
    """Orders are read before positions, so a fill in between shows up in both, never in neither."""
    run(state_with(["AAA"]), buy_rated=("AAA",))
    calls = []
    real = dr.AlpacaClient

    class Ordered(real):
        def get_account_snapshot(self):
            calls.append("account")
            return super().get_account_snapshot()

        def get_open_orders(self):
            calls.append("orders")
            return super().get_open_orders()

    dr.AlpacaClient = Ordered
    runner = dr.DailyRunner(live=True)

    async def quiet(*a):
        pass

    runner._send_telegram_summary = quiet
    with contextlib.redirect_stdout(io.StringIO()):
        runner.run_once()
    assert calls == ["orders", "account"], calls


def test_stock_removed_from_the_watchlist_is_not_bought():
    orders, _, st = run(state_with(["AAA", "SPUS"]), buy_rated=("AAA",), entry=("AAA",),
                        watchlist=_watchlist("OTHER"))
    assert orders == [], f"bought a stock no longer on the watchlist: {orders}"
    assert "AAA" in st.compliant_universe, "the next re-screen must still see it, to flag it if held"


def test_unreadable_watchlist_blocks_buys_but_not_stop_losses():
    def broken():
        raise ValueError("bad yaml")

    for screened in (TODAY.isoformat(), "2000-01-01"):  # with and without a re-screen due
        orders, sent, st = run(state_with(["AAA", "BBB"], last_screen_date=screened), {"BBB": pos(100, 60)},
                               buy_rated=("AAA",), watchlist=broken)
        assert orders == [("sell", "BBB")], orders
        assert "watchlist" in sent[0].lower(), sent[0]
        assert st.compliant_universe == ["AAA", "BBB"], "a file error erased the verified list"


def test_pending_buys_are_reserved_from_cash():
    names = ["SPUS", "HLAL", "T1", "T2", "S1", "S2"]
    waiting = [pending(t, qty=0.6) for t in names[:4]]  # $240 of the $300 cash
    kw = {"entry_strategy": {"T1": "tipranks", "T2": "tipranks"}}
    orders, _, _ = run(state_with(names, **kw), open_orders=waiting, entry=("S1", "S2"))
    assert orders == [("buy", "S1")], f"only one more $60 buy fits: {orders}"


def test_pending_buy_cost_sources():
    def buys(*orders_waiting):
        return run(state_with(["S1"]), open_orders=orders_waiting, entry=("S1",))[0]

    assert buys(pending("XXX", notional=250.0)) == [], "dollar-sized order ignored"
    assert buys(pending("XXX", qty=5.0, limit_price=50.0)) == [], "limit order ignored"
    orders, sent, _ = run(state_with(["S1"]), open_orders=[pending("XXX", qty=5.0)], entry=("S1",))
    assert orders == [], "unknown cost must block buys"
    assert "no known price" in sent[0], "buys blocked without saying why"
    assert buys(pending("XXX", side="sell", qty=5.0)) == [("buy", "S1")], "a sell costs nothing"


def test_unfilled_sale_proceeds_are_not_spent():
    held = {t: pos(100, 100, qty=0.9) for t in ("H1", "H2")}
    held["H3"] = pos(100, 60, qty=1.5)  # $90, stopped out; leaves $30 cash
    orders, _, _ = run(state_with(["H1", "H2", "H3", "S1"]), held, entry=("S1",))
    assert orders == [("sell", "H3")], f"spent money from a sale that has not filled: {orders}"


def test_signal_exit_blocks_tipranks_rebuy_but_not_a_new_signal():
    sold = [trade("AAA", 1, category="signal_exit")]
    orders, _, _ = run(state_with(["AAA"]), buy_rated=("AAA",), trades=sold)
    assert orders == [], f"bought back the night after a sell signal: {orders}"
    orders, _, _ = run(state_with(["AAA"]), entry=("AAA",), trades=sold)
    assert orders == [("buy", "AAA")], "a fresh buy signal is the tested strategy and stays allowed"
    orders, _, _ = run(state_with(["AAA"]), buy_rated=("AAA",), trades=[trade("AAA", 31, category="signal_exit")])
    assert orders == [("buy", "AAA")], "cooldown never expired"


def test_old_halal_verdict_expires():
    names = [f"T{i:02d}" for i in range(20)]
    too_old = (TODAY - timedelta(days=46)).isoformat()

    def data(t):
        return _outage(t) if t == "T01" else _good(t)

    with screening_data(_watchlist(*names), data):
        orders, sent, st = run(state_with(names, last_screen_date=too_old), {"T01": pos(100, 100)},
                               buy_rated=("T01",))
    assert "T01" not in st.compliant_universe, "approval older than the limit was kept"
    assert ("buy", "T01") not in orders
    assert st.last_screen_date == too_old, "dropped for a month after one failed download"
    with screening_data(_watchlist(*names), _good):  # Yahoo is back the next night
        _, _, st = run(st)
    assert st.compliant_universe == names and st.last_screen_date == TODAY.isoformat(), st
    with screening_data(_watchlist(*names), data):  # never comes back: the retries must end
        _, _, st = run(state_with([n for n in names if n != "T01"], last_screen_date=too_old))
    assert st.last_screen_date == TODAY.isoformat(), "re-screens every night forever"
    assert "COMPLIANCE REVIEW" in sent[0] and "T01" in sent[0], "held stock lost approval silently"


def test_long_outage_blocks_buys_without_erasing_the_list():
    too_old = (TODAY - timedelta(days=46)).isoformat()
    with screening_data(_watchlist("AAA", "BBB", "SPUS"), _outage):
        orders, sent, st = run(state_with(["AAA", "BBB", "SPUS"], last_screen_date=too_old),
                               {"BBB": pos(100, 60)}, buy_rated=("AAA",), entry=("AAA",))
    assert orders == [("sell", "BBB")], f"bought on an expired approval: {orders}"
    assert st.compliant_universe == ["AAA", "BBB", "SPUS"] and st.last_screen_date == too_old
    assert "too old" in sent[0], sent[0]


def test_open_orders_come_from_alpaca_with_their_unfilled_part():
    from types import SimpleNamespace as NS
    from halal_bot.broker.alpaca_client import AlpacaClient

    def order(symbol, side, qty, filled, notional=None, limit=None):
        return NS(id="o1", type=NS(value="limit" if limit else "market"), symbol=symbol, side=NS(value=side),
                  qty=qty, filled_qty=filled, notional=notional, limit_price=limit)

    client = AlpacaClient.__new__(AlpacaClient)  # no keys, no network
    client._client = NS(get_orders=lambda filter: [order("AAA", "buy", "2", "0.5", limit="10"),
                                                   order("BBB", "buy", None, "0", notional="25")])
    assert client.get_open_orders() == [pending("AAA", qty=1.5, limit_price=10.0, type="limit"), pending("BBB", notional=25.0)]


def _run_with_failing_orders(error):
    """Every submit raises `error`; returns what was attempted and the messages."""
    run(state_with(["AAA", "BBB"]), buy_rated=("AAA",), entry=("AAA", "BBB"))  # installs the fakes
    tried = []

    class Failing(dr.AlpacaClient):
        def submit_market_order(self, ticker, qty, side):
            tried.append((side, ticker))
            raise error

    dr.AlpacaClient = Failing
    real, dr.load_watchlist = dr.load_watchlist, _watchlist("AAA", "BBB")
    save_state(state_with(["AAA", "BBB"]))
    runner = dr.DailyRunner(live=True)

    async def quiet(*a):
        pass

    runner._send_telegram_summary = quiet
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return tried, runner.run_once()
    finally:
        dr.load_watchlist = real


def test_order_with_unknown_outcome_stops_further_buys():
    tried, text = _run_with_failing_orders(TimeoutError("read timed out"))
    assert tried == [("buy", "AAA")], f"re-sent an order that may have gone through: {tried}"
    assert "may still have gone through" in text, text


def test_plain_order_refusal_does_not_stop_other_buys():
    refused = RuntimeError("asset not tradable")
    refused.status_code = 422
    tried, _ = _run_with_failing_orders(refused)
    assert ("buy", "BBB") in tried, tried


def test_summary_is_sent_after_the_run_lock_is_released():
    run(state_with(["AAA"]))
    runner, free = dr.DailyRunner(live=True), []

    async def check(*a):
        with ss.exclusive_run(0) as got:
            free.append(got)

    runner._send_telegram_summary = check
    with contextlib.redirect_stdout(io.StringIO()):
        runner.run_once()
    assert free == [True], "a stuck Telegram or AI call would block the next run"


def test_lock_file_that_cannot_be_opened_does_not_stop_the_run():
    ss.STATE_PATH.with_suffix(".run.lock").mkdir()  # open() fails with an OSError
    real_log, ss.log_event = ss.log_event, lambda *a, **k: None
    try:
        orders, _, _ = run(state_with(["AAA", "BBB"]), {"BBB": pos(100, 60)}, buy_rated=("AAA",))
    finally:
        ss.log_event = real_log
    assert orders == [("sell", "BBB")], orders


def test_alpaca_requests_have_a_timeout():
    import dataclasses
    import requests
    import halal_bot.broker.alpaca_client as ac

    seen = []

    def fake_request(self, method, url, **kw):
        seen.append(kw.get("timeout"))
        raise requests.ConnectionError("offline test")

    real, real_config = requests.Session.request, ac.CONFIG
    requests.Session.request = fake_request
    ac.CONFIG = dataclasses.replace(real_config, alpaca=dataclasses.replace(
        real_config.alpaca, api_key="test", secret_key="test", base_url="https://paper-api.alpaca.markets"))
    try:
        with contextlib.suppress(requests.ConnectionError):
            ac.AlpacaClient().get_account_snapshot()
    finally:
        requests.Session.request, ac.CONFIG = real, real_config
    assert seen == [ac.REQUEST_TIMEOUT_SECONDS], seen


def test_one_odd_holding_does_not_stop_the_other_stop_losses():
    """Halted stock without a price, spin-off with zero cost: neither may crash
    the run or be sold on a made-up loss, and the report must name them."""
    from types import SimpleNamespace as NS
    from halal_bot.broker.alpaca_client import AlpacaClient

    def holding(symbol, entry, value):
        return NS(symbol=symbol, qty="0.5", avg_entry_price=entry, market_value=value)

    client = AlpacaClient.__new__(AlpacaClient)  # no keys, no network
    client._client = NS(get_account=lambda: NS(equity="300", cash="200"), get_all_positions=lambda: [
        holding("HALT", "100", None), holding("SPIN", "0", "20"), holding("BBB", "100", "30")])
    held = client.get_account_snapshot().positions

    # HALT also has no Yahoo price: it left the saved list, or the download failed.
    orders, sent, _ = run(state_with(["SPIN", "BBB"]), held)
    assert orders == [("sell", "BBB")], orders
    warning = next((line for line in sent[0].splitlines() if "NO STOP-LOSS" in line), "")
    assert "HALT" in warning and "SPIN" in warning and "BBB" not in warning, sent[0]


def test_zero_cost_holding_still_follows_a_sell_signal():
    orders, _, _ = run(state_with(["SPIN"]), {"SPIN": pos(0, 40)}, exit_=("SPIN",))
    assert orders == [("sell", "SPIN")], orders


class _Http:
    """Stands in for requests: answers POST /orders and the lookup by order id."""

    def __init__(self, post, lookup):
        self.post, self.lookup, self.sent = post, lookup, []

    def client(self):
        import halal_bot.broker.alpaca_client as ac
        from alpaca.trading.client import TradingClient

        wrapped = ac.AlpacaClient.__new__(ac.AlpacaClient)
        wrapped._client = TradingClient("test", "test", paper=True)
        wrapped._client._retry_wait = 0
        wrapped._client._session.request = self.request
        return wrapped

    def request(self, method, url, **kw):
        import json
        import requests

        answer = self.post if method == "POST" else self.lookup
        self.sent.append((method, kw.get("json") or kw.get("params")))
        if isinstance(answer, Exception):
            raise answer
        code, body = answer
        r = requests.Response()
        r.status_code, r._content = code, json.dumps(body).encode()
        return r


def _order_json(status="accepted", filled="0"):
    now = "2026-12-31T21:30:00Z"
    return {"id": "11111111-1111-1111-1111-111111111111", "client_order_id": "x", "created_at": now,
            "updated_at": now, "submitted_at": now, "symbol": "AAA", "qty": "1", "filled_qty": filled,
            "order_class": "simple", "time_in_force": "day", "status": status, "extended_hours": False}


@contextlib.contextmanager
def _quiet_broker():
    import halal_bot.broker.alpaca_client as ac

    real = ac.log_event, ac.time.sleep
    ac.log_event, ac.time.sleep = lambda *a, **k: None, lambda s: None
    try:
        yield ac
    finally:
        ac.log_event, ac.time.sleep = real


def test_order_is_never_resent_after_a_gateway_timeout():
    with _quiet_broker():
        http = _Http(post=(504, {}), lookup=(200, _order_json()))
        assert http.client().submit_market_order("AAA", 1.0, "buy"), "an order that arrived counts as placed"
    posts = [body for method, body in http.sent if method == "POST"]
    lookups = [params for method, params in http.sent if method == "GET"]
    assert len(posts) == 1, f"sent {len(posts)} orders instead of one"
    assert lookups[0]["client_order_id"] == posts[0]["client_order_id"], "looked up a different order"


def test_other_alpaca_requests_still_retry_after_a_gateway_timeout():
    with _quiet_broker():
        http = _Http(post=(504, {}), lookup=(504, {}))
        client = http.client()
        with contextlib.suppress(Exception):
            client.submit_market_order("AAA", 1.0, "buy")
        http.sent.clear()
        with contextlib.suppress(Exception):
            client.get_account_snapshot()
    assert len(http.sent) > 1, "one hiccup reading the account would end the whole run"


def test_lost_order_reply_is_settled_by_looking_the_order_up():
    import requests

    lost = requests.ReadTimeout("read timed out")
    with _quiet_broker() as ac:
        def outcome(post, lookup):
            http = _Http(post, lookup)
            try:
                return http.client().submit_market_order("AAA", 1.0, "sell") and "placed", http
            except ac.OrderOutcomeUnknown:
                return "unknown", http
            except Exception:
                return "failed", http

        assert outcome(lost, (200, _order_json()))[0] == "placed"
        assert outcome(lost, (200, _order_json("rejected")))[0] == "failed"
        assert outcome(lost, (200, _order_json("canceled", filled="0.5")))[0] == "placed", "part of it was sold"
        assert outcome(lost, (404, {"message": "order not found"}))[0] == "failed"
        assert outcome(lost, lost)[0] == "unknown"
        result, http = outcome((403, {"message": "refused"}), (200, _order_json()))
        assert result == "failed" and len(http.sent) == 1, "a clear refusal needs no lookup"


def _run_with_unknown_orders(state, held, **kw):
    """One run in which no order can be confirmed. Returns orders tried, trades logged, message, state."""
    from halal_bot.broker.alpaca_client import OrderOutcomeUnknown

    run(state, held, **kw)  # installs the fakes
    tried, logged = [], []

    class Unknown(dr.AlpacaClient):
        def submit_market_order(self, ticker, qty, side):
            tried.append((side, ticker))
            raise OrderOutcomeUnknown("no reply, and the lookup failed")

    dr.AlpacaClient = Unknown
    dr.log_trade = lambda ticker, *a, **k: logged.append((ticker, k["category"]))
    real, dr.load_watchlist = dr.load_watchlist, _watchlist(*state.compliant_universe)
    save_state(state)
    runner = dr.DailyRunner(live=True)

    async def quiet(*a):
        pass

    runner._send_telegram_summary = quiet
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            text = runner.run_once()
    finally:
        dr.load_watchlist = real
    return tried, logged, text, load_state()


def test_unconfirmed_stop_loss_is_remembered():
    tried, logged, text, _ = _run_with_unknown_orders(
        state_with(["AAA", "BBB", "CCC"]), {"AAA": pos(100, 60), "CCC": pos(100, 60)}, buy_rated=("AAA", "BBB"))
    assert tried == [("sell", "AAA"), ("sell", "CCC")], f"other stop-losses must run, buys must not: {tried}"
    assert logged == [("AAA", "stop_loss"), ("CCC", "stop_loss")], f"no record means no cooldown: {logged}"
    assert "unconfirmed" in text.lower() and "Check Alpaca" in text, text


def test_unconfirmed_profit_take_is_not_repeated():
    tried, logged, _, st = _run_with_unknown_orders(state_with(["AAA"]), {"AAA": pos(100, 140)})
    assert tried == [("sell", "AAA")] and logged == [("AAA", "scale_out")], (tried, logged)
    assert st.scaled_out_tickers == ["AAA"], "the next run would sell another 25%"


def test_unconfirmed_buy_is_not_recorded_as_bought():
    tried, logged, _, _ = _run_with_unknown_orders(state_with(["AAA"]), {}, buy_rated=("AAA",), entry=("AAA",))
    assert tried == [("buy", "AAA")] and logged == [], (tried, logged)


def _limit(ticker, side, qty=0.5, **kw):
    return pending(ticker, side=side, qty=qty, limit_price=200.0, type="limit", **kw)


def test_stop_loss_cancels_an_order_in_its_way_and_sells():
    for side in ("sell", "buy"):  # a take-profit holds the shares; an opposite buy gets the sale refused
        orders, sent, _ = run(state_with(["AAA"]), {"AAA": pos(100, 60)}, open_orders=[_limit("AAA", side)])
        assert orders == [("cancel", "o1"), ("sell", "AAA")], f"open {side} order: {orders}"
        assert QUANTITIES["AAA"] == 0.5
        assert "Cancelled" in sent[0] and "AAA" in sent[0], sent[0]


def test_open_order_is_left_alone_without_a_stop_loss():
    for price in (90, 140):  # small loss; profit-take
        orders, _, _ = run(state_with(["AAA"]), {"AAA": pos(100, price)}, open_orders=[_limit("AAA", "sell")])
        assert orders == [], f"touched an order at ${price}: {orders}"


def test_stop_loss_does_not_repeat_its_own_waiting_sale():
    """Weekend run: Friday's stop-loss sale is still waiting for the market to open."""
    waiting = pending("AAA", side="sell", qty=0.5)
    orders, _, _ = run(state_with(["AAA"]), {"AAA": pos(100, 60)}, open_orders=[waiting])
    assert orders == [], f"sold twice: {orders}"
    orders, _, _ = run(state_with(["AAA"]), {"AAA": pos(100, 60)}, open_orders=[waiting, _limit("AAA", "buy", id="o2")])
    assert orders == [], f"everything is already being sold: {orders}"


def test_stop_loss_sells_only_what_is_not_already_being_sold():
    trim = pending("AAA", side="sell", qty=0.2)
    orders, _, _ = run(state_with(["AAA"]), {"AAA": pos(100, 60)}, open_orders=[trim])
    assert orders == [("sell", "AAA")] and QUANTITIES["AAA"] == 0.3, (orders, QUANTITIES)
    dollars = pending("AAA", side="sell", notional=12.0)  # $12 at $60 a share
    run(state_with(["AAA"]), {"AAA": pos(100, 60)}, open_orders=[dollars])
    assert QUANTITIES["AAA"] == 0.3, QUANTITIES


def test_order_that_fills_while_being_cancelled_is_not_sold_again():
    orders, sent, _ = run(state_with(["AAA", "BBB"]), {"AAA": pos(100, 60), "BBB": pos(100, 60)},
                          open_orders=[_limit("AAA", "sell")], on_cancel=lambda held: held.pop("AAA") and "filled")
    assert orders == [("cancel", "o1"), ("sell", "BBB")], f"sold shares no longer held: {orders}"
    assert "filled before" in sent[0] and "Cancelled" not in sent[0], f"untrue report: {sent[0]}"

    def part_sold(held):
        held["AAA"] = pos(100, 60, qty=0.1)
        return "canceled"

    run(state_with(["AAA"]), {"AAA": pos(100, 60)}, open_orders=[_limit("AAA", "sell")], on_cancel=part_sold)
    assert QUANTITIES["AAA"] == 0.1, QUANTITIES


def test_failed_cancel_is_reported_and_other_stop_losses_still_run():
    def refuse(held):
        raise RuntimeError("order is still open")

    orders, sent, _ = run(state_with(["AAA", "BBB"]), {"AAA": pos(100, 60), "BBB": pos(100, 60)},
                          open_orders=[_limit("AAA", "sell")], on_cancel=refuse)
    assert orders == [("cancel", "o1"), ("sell", "BBB")], orders
    assert "STOP-LOSS BLOCKED" in sent[0] and "AAA" in sent[0], sent[0]
    assert "may already be cancelled" in sent[0], "the order may be gone, leaving no protection"


def test_cancel_waits_until_alpaca_confirms_it():
    from types import SimpleNamespace as NS

    with _quiet_broker() as ac:
        def cancel(*statuses, error=None):
            seen, asked = iter(statuses), []
            last = [None]

            def status(order_id):
                last[0] = next(seen, last[0])
                asked.append(order_id)
                return NS(status=NS(value=last[0]))

            def request(order_id):
                if error:
                    raise error

            client = ac.AlpacaClient.__new__(ac.AlpacaClient)
            client._client = NS(cancel_order_by_id=request, get_order_by_id=status)
            return client.cancel_order("o1"), len(asked)

        assert cancel("pending_cancel", "canceled") == ("canceled", 2), "returned before the cancel was final"
        assert cancel("filled", error=RuntimeError("422 already filled")) == ("filled", 1)
        for stuck in ("pending_cancel", "replaced"):  # a replaced order lives on as a new one
            try:
                cancel(stuck)
            except RuntimeError:
                continue
            raise AssertionError(f"treated a {stuck} order as gone")


def test_half_written_tipranks_snapshot_only_blocks_tipranks_buys():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tipranks_snapshot.json"
        tr.save_snapshot([tr.TipRanksList("top_smart_score", [{"ticker": "AAA", "smartScore": 10}])],
                         path=path, consensus_ratings={"AAA": {"consensus": "Buy"}})
        whole = path.read_text()

        def night():
            return run(state_with(["AAA", "BBB"]), {"BBB": pos(100, 140)}, snapshot=path)

        assert night()[0] == [("sell", "BBB"), ("buy", "AAA")], "the intact file must lead to a buy"
        real_log, tr.log_event = getattr(tr, "log_event", None), lambda *a, **k: None
        try:
            for torn in (whole[:len(whole) // 2], ""):
                path.write_text(torn)
                try:
                    got = REAL_TIPRANKS["load_snapshot"](path)
                except ValueError as e:
                    raise AssertionError(f"load_snapshot raised on a torn file: {e}")
                assert got is None, got
                orders, sent, st = night()
                assert orders == [("sell", "BBB")], orders
                assert st.scaled_out_tickers == ["BBB"], "state not saved: the next run sells another 25%"
                assert sent and "TipRanks" in sent[0], f"blocked bucket not reported: {sent}"
        finally:
            tr.log_event = real_log


def _screen(**figures):
    import dataclasses

    stock = Instrument(ticker="AAA", name="AAA", sector="Technology", is_etf=False)
    return screening.screen_instrument(stock, dataclasses.replace(_good("AAA"), **figures))


def test_debt_or_cash_check_that_could_not_run_is_not_a_pass():
    wrong = []
    for missing in ("market_cap", "total_debt", "total_cash"):
        r = _screen(**{missing: None})
        if r.compliant or r.screened:
            wrong.append(f"no {missing}: compliant={r.compliant} screened={r.screened}")
    assert not wrong, "; ".join(wrong)


def test_missing_figure_does_not_change_the_clear_verdicts():
    r = _screen()
    assert r.compliant and r.screened, r
    for figures in ({"total_debt": 9e8, "total_cash": None}, {"total_cash": 9e8, "total_debt": None},
                    {"interest_income": 5e7, "market_cap": None}):
        r = _screen(**figures)
        assert r.screened and not r.compliant, f"a failed ratio is a verdict, {figures}: {r}"


class _Chat:
    """The real bot application and its real update queue. Telegram's HTTP,
    run_once, PythonAnywhere and git pull are fakes that only record."""

    def __init__(self):
        import threading

        self.said, self.restarts, self.pulls = [], [], []
        self.runs = self.finished = 0
        self.crash = False
        self.release = threading.Event()  # /invest keeps running until this is set

    def run_once(self, live=False):
        self.runs += 1
        self.release.wait(timeout=20)
        self.finished += 1
        if self.crash:
            raise RuntimeError("run crashed")
        return "run summary"

    async def telegram(self, url, method, request_data=None, **kw):
        import json

        params = request_data.parameters if request_data else {}
        if params.get("text"):
            self.said.append(params["text"])
        result = True
        if url.endswith("/getMe"):
            result = {"id": 1, "is_bot": True, "first_name": "bot", "username": "testbot"}
        elif url.endswith("/sendMessage"):
            result = self.message(params["text"])
        return 200, json.dumps({"ok": True, "result": result}).encode()

    @staticmethod
    def message(text):
        return {"message_id": 1, "date": 0, "chat": {"id": 1, "type": "private"}, "text": text,
                "entities": [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]}

    def send(self, *texts):
        """Queue messages without giving the bot a turn in between; "button" presses Restart."""
        from telegram import Update

        for text in texts:
            user = {"id": 1, "is_bot": False, "first_name": "me"}
            body = {"message": {**self.message(text), "from": user}}
            if text == "button":
                body = {"callback_query": {"id": "1", "from": user, "chat_instance": "1", "data": "restart",
                                           "message": self.message("Pulled")}}
            self.app.update_queue.put_nowait(Update.de_json({"update_id": 1, **body}, self.app.bot))

    async def until(self, happened, seconds=1.0):
        for _ in range(int(seconds / 0.01)):
            if happened():
                return True
            await asyncio.sleep(0.01)
        return happened()


def chat(scenario):
    """Runs `await scenario(chat)` against the started bot, fully offline."""
    import dataclasses
    from types import SimpleNamespace as NS
    from unittest import mock
    from telegram.request import HTTPXRequest
    import halal_bot.telegram.pythonanywhere_client as pa

    c = _Chat()

    class FakePythonAnywhere:
        def restart_task_matching(self, name):
            c.restarts.append(name)
            return NS(description="bot task", command=name)

    async def pull(cwd=None):
        c.pulls.append(1)
        return True, "Already up to date."

    async def http(self, **kw):
        return await c.telegram(**kw)

    async def session():
        c.app = bot.build_application()
        await c.app.initialize()
        await c.app.start()
        try:
            await scenario(c)
        finally:
            c.release.set()
            await c.app.stop()
            await c.app.shutdown()

    config = dataclasses.replace(bot.CONFIG, telegram=dataclasses.replace(
        bot.CONFIG.telegram, bot_token="1:test", chat_id="1"))
    with mock.patch.object(HTTPXRequest, "do_request", http), mock.patch.object(bot, "CONFIG", config), \
            mock.patch.object(bot, "log_event", lambda *a, **k: None), mock.patch.object(bot, "run_git_pull", pull), \
            mock.patch.object(pa, "PythonAnywhereClient", FakePythonAnywhere), \
            mock.patch.object(dr, "run_once", c.run_once), \
            mock.patch.dict(os.environ, {"LIVE_TRADING_ENABLED": "false"}), \
            contextlib.redirect_stdout(io.StringIO()):
        asyncio.run(session())
    return c


def test_pause_is_handled_while_invest_is_still_running():
    save_state(LiveState())

    async def scenario(c):
        c.send("/invest")
        assert await c.until(lambda: c.runs == 1), "the run never started"
        c.send("/pause")
        assert await c.until(lambda: load_state().trading_paused), "/pause waited for /invest to finish"
        assert await c.until(lambda: any("paused" in t for t in c.said)), c.said
        assert c.finished == 0
        c.release.set()
        assert await c.until(lambda: "run summary" in c.said), f"the run's result was lost: {c.said}"

    chat(scenario)


def _refused_during_a_run(command):
    async def scenario(c):
        c.send("/invest")
        assert await c.until(lambda: c.runs == 1 and c.said), "the run never started"
        before = len(c.said)
        c.send(command)
        assert await c.until(lambda: len(c.said) > before), f"{command}: no answer while /invest was running"
        assert c.finished == 0
        c.release.set()
        assert await c.until(lambda: "run summary" in c.said), c.said

    c = chat(scenario)  # the bot has now handled everything it was sent
    assert c.restarts == [] and c.pulls == [], f"{command} went ahead: restarts={c.restarts} pulls={c.pulls}"


def test_restart_is_refused_while_invest_is_running():
    _refused_during_a_run("/restart")


def test_restart_button_is_refused_while_invest_is_running():
    _refused_during_a_run("button")


def test_update_is_refused_while_invest_is_running():
    _refused_during_a_run("/update")


def test_restart_sent_right_behind_invest_is_refused_too():
    """Both arrive in one batch: /restart must not slip in before the run is marked as started."""
    async def scenario(c):
        c.send("/invest", "/restart", "/update")
        assert await c.until(lambda: c.runs == 1), "the run never started"
        await c.until(lambda: len(c.said) >= 3)  # run started + two refusals

    c = chat(scenario)
    assert c.restarts == [] and c.pulls == [], f"went ahead: restarts={c.restarts} pulls={c.pulls}"


def test_second_invest_during_a_run_is_refused():
    async def scenario(c):
        c.send("/invest")
        assert await c.until(lambda: c.runs == 1), "the run never started"
        c.send("/invest")
        assert await c.until(lambda: any("Already running" in t for t in c.said)), \
            "second /invest not answered during the run"

    assert chat(scenario).runs == 1


def test_restart_and_update_work_when_no_run_is_in_progress():
    async def scenario(c):
        async def all_work():
            c.restarts.clear()
            c.pulls.clear()
            c.send("/restart", "button", "/update")
            assert await c.until(lambda: len(c.restarts) == 2 and c.pulls), (c.restarts, c.pulls, c.said)

        await all_work()
        c.release.set()
        for c.crash, answer in ((False, "run summary"), (True, "run crashed")):  # a crash must not block them for ever
            c.send("/invest")
            assert await c.until(lambda: any(answer in t for t in c.said)), c.said
            await asyncio.sleep(0.05)  # let the handler return
            await all_work()

    from unittest import mock
    with mock.patch.object(bot, "RESTART_GRACE_SECONDS", 0, create=True):  # the fake restart kills nothing
        chat(scenario)


def test_pause_is_not_held_up_by_other_slow_commands():
    import threading
    from types import SimpleNamespace as NS
    from unittest import mock
    import halal_bot.broker.alpaca_client as ac
    import halal_bot.research.dca_calculator as dca
    import halal_bot.research.holdings_news as news
    import halal_bot.screening.report as report

    for command, module, name, result in (("/dca 500", dca, "pick_candidates", ([], 0)),
                                          ("/screening", report, "load_latest_screening", None),
                                          ("/holdings_news", news, "holdings_news_text", "news")):
        save_state(LiveState(compliant_universe=["AAA"]))
        release, done = threading.Event(), threading.Event()

        def slow(*a, **k):
            release.wait(timeout=1.5)
            done.set()
            return result

        async def scenario(c):
            c.send(command, "/pause")
            assert await c.until(lambda: load_state().trading_paused, 3), f"{command}: /pause never handled"
            assert not done.is_set(), f"/pause waited for {command}"
            release.set()

        broker = NS(get_account_snapshot=lambda: NS(positions={}))
        with mock.patch.object(module, name, slow), mock.patch.object(tr, "load_snapshot", lambda: None), \
                mock.patch.object(ac, "AlpacaClient", lambda: broker):
            chat(scenario)


def test_invest_is_refused_right_after_a_restart_request():
    """The restart takes a moment to kill the bot; a run started now would die mid-order."""
    async def scenario(c):
        c.send("/restart", "/invest")
        assert await c.until(lambda: any("just requested" in t for t in c.said)), c.said

    c = chat(scenario)
    assert c.restarts and c.runs == 0, (c.restarts, c.runs)


def test_snapshot_is_still_built_when_the_spy_download_fails():
    import dataclasses
    from unittest import mock
    import halal_bot.data.prices as prices
    import halal_bot.live.dashboard_data as dd

    class Client:
        def get_account_snapshot(self):
            return AccountSnapshot(equity=300.0, cash=100.0, positions={})

    def rate_limited(*a, **k):
        raise RuntimeError("Too Many Requests")

    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(dd, "AlpacaClient", Client), \
            mock.patch.object(dd, "CONFIG", dataclasses.replace(dd.CONFIG, log_dir=Path(tmp))), \
            mock.patch.object(dd, "log_event", lambda *a, **k: None, create=True), \
            mock.patch.object(prices, "fetch_history", rate_limited):
        data = dd.build_dashboard_snapshot()
    assert data["equity"] == 300.0 and data["spy_history"] == [], data


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    real_state_path = ss.STATE_PATH
    with tempfile.TemporaryDirectory() as tmp:
        for test in tests:
            # Never the real data/live_state.json.
            ss.STATE_PATH = Path(tmp) / f"{test.__name__}.json"
            try:
                test()
                print(f"PASS: {test.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL: {test.__name__}: {type(e).__name__}: {str(e)[:150]}")
    ss.STATE_PATH = real_state_path
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
