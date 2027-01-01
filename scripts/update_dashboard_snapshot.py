#!/usr/bin/env python3
"""Writes data/dashboard_snapshot.json (equity/cash/holdings/history/SPY --
see halal_bot.live.dashboard_data.build_dashboard_snapshot) and publishes
ONLY that one file to the repo, without moving this checkout (see
publish_snapshot).

Why a committed file instead of a live endpoint: the scheduled cloud
routine that refreshes the TradeVant Snapshot dashboard artifact runs in a
sandbox whose network egress is restricted by an organization policy --
verified by a real failed run, arbitrary custom domains (including this
project's own PythonAnywhere Web App) get rejected. GitHub access through
that same sandbox works fine (it already clones this repo), so committing
the data here instead lets the routine just read it from its own already-
cloned checkout, no network call needed.

Called from scripts/run_daily.py after a live run, best-effort (a snapshot/
push failure must never be treated as a trading-logic failure -- see that
script's try/except around this call).

Requires push-capable git credentials in this checkout (PythonAnywhere's
existing clone typically only has pull/fetch access, since it's only ever
needed `git pull` before now) -- see this script's own error message if
push fails for exactly what to set up.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halal_bot.config import ROOT_DIR
from halal_bot.live.dashboard_data import build_dashboard_snapshot

SNAPSHOT_PATH = ROOT_DIR / "data" / "dashboard_snapshot.json"


def publish_snapshot(root: Path, path: Path, message: str) -> str:
    """Commits only `path` on top of origin's current branch and pushes that
    commit. Never moves HEAD, the index or any code file, so a code push that
    this checkout hasn't pulled can't make the push fail (which left the
    checkout diverged and /update stuck) and the nightly job never deploys code.

    Returns "pushed" or "unchanged"; raises RuntimeError with git's message."""
    rel = path.relative_to(root).as_posix()

    def git(*args: str, env: dict | None = None) -> str:
        done = subprocess.run(["git", *args], cwd=root, env=env, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"git {args[0]}: {done.stderr.strip()}")
        return done.stdout.strip()

    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    blob = git("hash-object", "-w", rel)
    try:
        for attempt in (1, 2):  # once more if origin moves between fetch and push
            git("fetch", "-q", "origin", branch)
            base = git("rev-parse", "FETCH_HEAD")
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
                git("read-tree", base, env=env)
                git("update-index", "--add", "--cacheinfo", f"100644,{blob},{rel}", env=env)
                tree = git("write-tree", env=env)
            if tree == git("rev-parse", f"{base}^{{tree}}"):
                return "unchanged"
            commit = git("commit-tree", tree, "-p", base, "-m", message)
            try:
                git("push", "-q", "origin", f"{commit}:refs/heads/{branch}")
                return "pushed"
            except RuntimeError:
                if attempt == 2:
                    raise
    finally:
        # Back to HEAD's copy, so the next `git pull --ff-only` isn't blocked.
        subprocess.run(["git", "checkout", "-q", "HEAD", "--", rel], cwd=root, capture_output=True)


def main() -> int:
    snapshot = build_dashboard_snapshot()
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SNAPSHOT_PATH, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)
    print(f"Wrote {SNAPSHOT_PATH} "
          f"(equity=${snapshot['equity']:,.2f}, {len(snapshot['holdings'])} holdings, "
          f"{len(snapshot['equity_history'])} equity points, {len(snapshot['trades'])} trades)")

    try:
        result = publish_snapshot(ROOT_DIR, SNAPSHOT_PATH, "Update dashboard snapshot [automated]")
    except RuntimeError as e:
        print(
            f"Publishing the snapshot failed: {e}\n"
            "If this is an authentication error, this checkout needs a push-capable credential:\n"
            "a fine-grained GitHub token scoped to this repo (Contents: read and write), then\n"
            "  git remote set-url origin https://<github-username>:<token>@github.com/<owner>/<repo>.git",
            file=sys.stderr,
        )
        return 1

    print("Pushed dashboard snapshot." if result == "pushed" else "No change since last snapshot.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
