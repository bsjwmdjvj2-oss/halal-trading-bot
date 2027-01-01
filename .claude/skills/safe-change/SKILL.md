---
name: safe-change
description: "Safe workflow for changing the live halal trading bot: test, adversarial review, ship, confirm it ran. Use when asked to fix or add anything in trading logic, orders, stop-losses, /pause, screening, the nightly run, Telegram commands or deploy scripts, or when the bot crashed, went quiet or a deploy did not take. Do not use for status or P/L questions, dashboard cosmetics or documentation-only edits."
---

# Safe change

Mode: one-shot subagents, called in order. Results come back as return values; no team, no run folders.

A status or explanation question gets an answer only: no edits, no agents.

## Steps

0. **State.** `git status`; `python .claude/skills/safe-change/scripts/verify_deploy.py`. If nights are missing, that is the first problem.
1. **Reproduce.** For a bug, call `failure-tester` for a failing test (skip only for text-only changes).
2. **Change** the code in the main session. Smallest change that passes.
3. **Test everything:**
   ```
   for t in tests/test_*.py; do .venv/bin/python "$t" || echo "FAILED $t"; done
   ```
4. **Review.** Call `trading-risk-reviewer` with the diff and the changed files. Fix CONFIRMED findings, rerun step 3. Two review rounds at most, then list what is still open.
5. **Report** the diff, test results and open findings. **Commit and push only when the user says so.** Add files by name; never `git add -A` (public repo, `.env` copies hold live keys).
6. **Deploy.** The user sends `/update` in Telegram, then taps Restart (the bot process keeps old code until restarted; the nightly job does not need it). Aim to do this before the 21:30 UTC run.
7. **Confirm.** After that run, rerun `verify_deploy.py`. Pushed is not the same as running.

## Errors

- An agent is unavailable: do its job in the main session and say the independent check is missing.
- Retry only a transient error, once. Report permission denials and usage limits.
- Tests need the network (`test_daily_runner.py` uses Yahoo): a rate-limit failure is not a pass; rerun or report it untested.

## Test scenarios

- Normal: "the stop-loss should also email me" → failing test, change, all tests pass, review says safe, user approves push, `/update`, next night appears in `verify_deploy.py`.
- Failure: the reviewer finds a path where an exception skips exits → not shipped; fix, retest, review again.
- Should not trigger: "what is my P/L today?", "make the dashboard chart blue".
