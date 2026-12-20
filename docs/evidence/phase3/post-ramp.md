# Silent A10 after the event ramp

## First interim panel

The scheduled v30528 EMA contained 25.90% weight from the full-coefficient period. Greedy tied v30208 at 96/192 with 28 wins gained and 28 lost (paired interval −7.81 to +7.81 points). First-boss arrivals fell from 160 to 155, deaths there fell from 18 to 10 and second-boss deaths rose from 46 to 49. Of those 49, 41 followed at least 25 HP of net cost against boss one. Sampled wins rose from 58 to 63. This observation precedes the planned endpoint. No extra evaluation was scheduled.

## Planned milestone

This read-only follow-up to the [progress audit](progress.md) uses the **first scheduled 192-seed EMA result at or beyond v31166**. The first 256 updates after v30096 ramped the shared event features. At 98,304 decisions per update and a 40M-decision EMA half-life, v31166 is the first published-version threshold with two half-lives after v30352. At least three quarters of the moving average will then come from the full-coefficient period. Collection lags by one version. A different training contract or restart branch invalidates this timing calculation.

- Compare greedy complete wins with v30208 on the 192 recurring Silent A10 v0.114.0 games as the primary measure. Count gains, losses and the paired 95% interval. Keep the two v30208 caps as non-wins. Show all intervening scheduled results without picking a peak. Use v28836 for the longer context and v28288 for continuity with the [earlier review](review.md).
- Also check sampled wins, first and second boss arrivals and deaths, conversion of shared arrivals, HP cost, potions, opponent and previously flagged reward choices. Inspect the change in eligible event menus separately from the whole-game result. No training effect can be assigned to any individual change from one trajectory.
- Compare the 512 retained updates ending just before v30096 against the last 512 before the selected checkpoint. Use only fresh endings, including step limits. Report 32-update block intervals with 16 and 64 as sensitivity checks. Keep practice outcomes and seed replays out of these totals.
- Look for a consistent direction across the paired result and fresh-game trend. Use the paired interval to distinguish a clear change on this panel from an unresolved one. These games remain development diagnostics. Do not select or deploy an intervention on the strength of the recurring panel.

This check reads reports already produced by the normal scheduler. It starts no simulator, evaluation or training job and requires no new GPU time.
