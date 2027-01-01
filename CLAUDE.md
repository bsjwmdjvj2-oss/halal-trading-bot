## Harness: live trading bot changes

**Goal:** no change to the live bot ships untested, unreviewed or unconfirmed.

**When to use:** for any fix or feature in trading logic, orders, stop-losses, `/pause`, screening, the nightly run, Telegram commands or deploy scripts, and when the bot crashed or went quiet, use the `safe-change` skill. Answer status questions and unrelated edits directly.

**Change history:**

| Date | Change | Target | Reason |
| --- | --- | --- | --- |
| 2026-12-30 | First setup (harness v2) | all | repeated live failures: five-week outage, unpushed fix, untested failure paths |
