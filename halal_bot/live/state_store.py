"""Persistent state shared between the daily runner and the always-on Telegram
bot process (SPEC.md Section 10 — graceful recovery).

Alpaca itself is the source of truth for cash/positions/qty/avg_entry_price,
so this store only holds the handful of things Alpaca doesn't track:
equity high-water mark (for the drawdown pause), the manual pause flag (set
via /pause, needs to survive across two separate OS processes), which
positions have already fired their scale-out, and bookkeeping for the
monthly re-screen/rebalance cadence.

A plain JSON file is enough here — single bot, single account, low write
frequency (a few times a day at most), and PythonAnywhere gives a normal
persistent filesystem.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from halal_bot.config import ROOT_DIR
from halal_bot.logging_utils import log_event

STATE_PATH = ROOT_DIR / "data" / "live_state.json"

_lock = threading.Lock()


@dataclass
class LiveState:
    equity_peak: float = 0.0
    previous_equity: float = 0.0  # last run's ending equity, for period-over-period % in the AI summary
    trading_paused: bool = False
    scaled_out_tickers: list[str] = field(default_factory=list)
    compliant_universe: list[str] = field(default_factory=list)
    sector_map: dict[str, str] = field(default_factory=dict)
    last_screen_date: str | None = None
    last_rebalance_date: str | None = None
    entry_strategy: dict[str, str] = field(default_factory=dict)  # ticker -> "tipranks" | "old_strategy", for the 3-way position-bucket split (Alpaca has no concept of "why we bought")


def load_state() -> LiveState:
    with _lock:
        if not STATE_PATH.exists():
            return LiveState()
        with open(STATE_PATH) as f:
            raw = json.load(f)
        return LiveState(**raw)


def save_state(state: LiveState) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        tmp_path = STATE_PATH.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(asdict(state), f, indent=2)
        tmp_path.replace(STATE_PATH)  # atomic on POSIX — avoids a torn read mid-write


@contextlib.contextmanager
def _file_lock(suffix: str, wait_seconds: float):
    """The nightly job and the Telegram bot are separate processes, so _lock
    (threads only) can't keep them apart. Yields whether the lock was obtained;
    it is released when the file closes, also if the process dies."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = open(STATE_PATH.with_suffix(suffix), "w")
    except OSError as e:  # must not stop a run before its stop-losses
        log_event("state_lock_unavailable", f"{suffix}: {e}")
        yield False
        return
    with handle:
        deadline = time.monotonic() + wait_seconds
        locked = False
        while not locked:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as e:
                # Only "someone else holds it" is worth waiting for.
                if not isinstance(e, BlockingIOError) or time.monotonic() >= deadline:
                    log_event("state_lock_unavailable", f"{suffix}: {e}")
                    break
                time.sleep(0.1)
        yield locked


def _between_processes():
    """Guards one read-modify-write of the state. Callers go ahead without the
    lock if they must: /pause and the run's save matter more."""
    return _file_lock(".lock", 5)


def exclusive_run(wait_seconds: float):
    """Held for a whole live run, so /invest and the nightly job take turns and
    the second one sees the first one's orders."""
    return _file_lock(".run.lock", wait_seconds)


def save_run_state(state: LiveState) -> None:
    """The daily run's save. The pause flag belongs to /pause and /resume, which
    can arrive while the run is working, so keep whatever is on disk now."""
    with _between_processes():
        state.trading_paused = load_state().trading_paused
        save_state(state)


def set_paused(paused: bool) -> None:
    with _between_processes():
        state = load_state()
        state.trading_paused = paused
        save_state(state)
