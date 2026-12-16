# DOC-01 · Does the navigation guide save context?

On 13 December 2026 two fresh GPT-6.2 Sol Medium agents reviewed commit
`296f8fb`. A skipped the [guide](../../token-efficient.md). B read it within
the same six-call limit. Both had the shared instructions. This measures
explicit use, leaving discovery by a new agent untested.

## Task and decision

> Can a drop in macro_normalized_entropy reliably trigger a policy regression alarm? Audit the new telemetry against implementation and tests. Explain what it measures, one failure mode and the smallest useful follow-up. Cite file:line evidence.

Each agent had 220 English words and read-only Git searches and extracts.
No tests, network or live data. Stop for unsafe activity or missing usage.
Screen for at least 20% lower cumulative input without losing coverage of
raw policy and timing, replay and forced decisions, normalization, missing
data or a defensible follow-up. A single pair can screen the method only.
Do not expand an inconclusive trial automatically.

Check against the [learner](../../../experiments/silent_online/public_ppo/ppo_learner.py),
[fixtures](../../../experiments/silent_online/public_ppo/test_schema13.py) and
[metric definitions](../../policy-diagnostics.md) at the pinned revision.
Use the final cumulative token counters from each child session once.
Cached input is included in input. Exclude orchestration and reporting.
Keep local session files private.

## Result

| Counter | A · ordinary search | B · guide |
| --- | ---: | ---: |
| First input | 26,415 | 26,417 |
| Cumulative input | 229,413 | 231,411 |
| Cached portion | 197,504 | 193,664 |
| Uncached portion | 31,909 | 37,747 |
| Output including reasoning | 1,354 | 1,168 |
| Total | 230,767 | 232,579 |
| Shell output characters | 13,913 | 15,722 |

Both used six searches, one interim report and one final answer. B used
0.87% more input and 0.79% more total tokens. Its first read included
2,602 characters of guidance. The guide cost more characters than the
1,809-character gap. Repeated context and cache hits make these counters
unsuitable for estimating a percentage of a subscription. Cache allocation
was uncontrolled. The call limit may have constrained both searches.

Both covered all five checks in an unblinded review. They identified
post-update raw weights, replay and exclusion of forced rows, per-row
entropy divided by log legal count, null for forced-only menus and a
matched comparison. A also cited the two-epoch accounting test. B
suggested checking preferred actions alongside entropy. Neither ran tests.

**Use a drop for triage only.** A shift toward familiar positions can
lower the average with fixed weights. Score both raw checkpoints on the
same macro positions, then compare paired outcomes before declaring a
regression. The fixtures check arithmetic, not predictive accuracy.

The saving criterion failed. Keep the guide available and pause the trial.
One narrow review cannot establish equivalence or justify a mandatory read.
