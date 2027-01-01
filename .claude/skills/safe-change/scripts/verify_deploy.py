#!/usr/bin/env python3
"""Is what we changed actually live? Read-only: fetches origin, then reports
unpushed work and which recent nights have no completed live run.

A night is recorded in data/dashboard_snapshot.json's equity history only
when a LIVE daily run reaches its end, so a gap means the bot did not run.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN_HOUR_UTC = 22  # the job starts 21:30 UTC; allow it to finish
NIGHTS = 7


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    git("fetch", "-q", "origin")
    dirty = [line for line in git("status", "--porcelain").splitlines() if not line.startswith("??")]
    ahead = int(git("rev-list", "--count", "origin/master..HEAD"))
    print(f"uncommitted changes: {len(dirty)} file(s); commits not pushed: {ahead}")

    snapshot = json.loads(git("show", "origin/master:data/dashboard_snapshot.json"))
    ran = {point["date"] for point in snapshot["equity_history"]}
    now = datetime.now(timezone.utc)
    last = now.date() if now.hour >= RUN_HOUR_UTC else now.date() - timedelta(days=1)
    expected = [(last - timedelta(days=i)).isoformat() for i in range(NIGHTS)]
    missing = sorted(d for d in expected if d not in ran)
    print(f"last completed live run: {max(ran)}")
    print(f"missing in the last {NIGHTS} nights: {', '.join(missing) if missing else 'none'}")
    return 1 if missing or ahead or dirty else 0


if __name__ == "__main__":
    sys.exit(main())
