# SIGNAL-04 · Which decisions should the player sample?

The user extended the overnight window on 24 December 2026. This is a separate full-game diagnostic. The [first three screens](README.md) keep their original order, inputs and budgets. Their runner fixed SIGNAL-01 at 8M decisions before scoring. The overnight experiment yields to that queue and may also use time when an otherwise ready step is waiting for RAM.

## Question

[KICK-02](../kick02/README.md) improved sampled play without a clear paired greedy gain. How much does sampling combat cost when the strategic policy still explores? Does that cost depend on how the player makes strategic choices? SIGNAL-02 isolates one rest decision. This test changes the action selection rule from the beginning of each game.

Use the same frozen raw KICK-02 v128 BF16 policy on Silent A10, v0.114.0. On each fresh development seed run all four combinations of sampled and greedy combat with sampled and greedy macro play. Use the existing public projection, role flag, legal support, first maximum and production sampler at temperature 0.5. Advance the same per-seed action stream in all arms at each decision, including greedy ones. After trajectories diverge, paired decisions can describe different positions. No seed, private state, future outcome or other arm reaches the actor.

## Endpoint and stopping rule

The sole primary estimate is the paired difference in full-run victory between greedy and sampled combat with macro sampling fixed. Use the first 4,096 complete seed groups in ordinal order, with a two-sided 95% paired interval. A 3,000-decision cap counts as a loss. If interrupted earlier, report descriptive results only. Also report both conditional effects by role, their interaction, wins gained and lost, lengths, cap hits and wins per million decisions. Use the seed as the unit of uncertainty. Preserve the fixed result when extending precision on more seeds. All later results and secondary intervals are descriptive. No selection, early termination or choice of checkpoint based on effect signs.

Collect independent blocks of 128 seeds from the domain `STS2ML_SIGNALS_20261224_MODES`, excluding evaluation panels. Log every full game, deterministic check, replay and failure. Count one fresh seed and three matched plays per complete group. No practice. Charge partial groups and retries even when excluded from paired estimates. Record decisions and CPU and wall time separately, including setup and interruptions where measurable. No production training, promotion or claim about the effect of training on these trajectories.

## Window

User stop applies to both queues. For this extension only, stop admitting games by the end of 24 December Stockholm time. The additional ceiling is 144M charged decisions including retries and a maximum of 49,152 seed groups. At the observed collection rate the time window should bind first. These are safety limits, not targets. One CPU job at a time, under the same lock, independent recovery and resource checks. Keep receipts, code, seeds, costs and results under `artifacts/signal-overnight-20261224`. Use the [evaluation contract](../../evaluation.md) for any separate future strength claim.
