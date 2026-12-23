# DISTILL-02 · Paired greedy gameplay

The primary comparison was [pass 10 against pass 6](README.md) after four more offline passes. Both students used the native BF16 actor. The frozen Schema 14 ARCH-16 EMA at v32096 used FP32. Every game used greedy selection on the same Block 1 seed list. No PPO updates, fresh training games, practice, Block 2 or final games were used. This is a reused diagnostic panel.

| Model | Wins out of 192 | Win rate |
|---|---:|---:|
| Schema 14 EMA v32096 | 117 | 60.94% |
| Schema 15 pass 6 | 104 | 54.17% |
| Schema 15 pass 10 | 100 | 52.08% |

| First vs second | First only | Second only | Difference in percentage points | Paired 95% bootstrap interval | Exact two-sided p |
|---|---:|---:|---:|---:|---:|
| Pass 10 vs pass 6 | 18 | 22 | −2.08 | −8.33 to +4.17 | 0.636 |
| Pass 10 vs teacher | 19 | 36 | −8.85 | −16.15 to −1.56 | 0.030 |
| Pass 6 vs teacher | 21 | 34 | −6.77 | −14.06 to +0.52 | 0.105 |

The students both won 82 games and both lost 70. Lower validation KL and value errors did not translate into an observed win gain. The primary interval allows both improvement and deterioration. Keep pass 6 as a reference. This comparison does not establish which initialization would respond better to PPO.

The [seed outcomes](block1.json) use 1 for a win and 0 for a loss in panel order. The [milestone statistics](../../../scripts/schema15_eval_milestone.py) resample 192 paired outcomes 20,000 times with RNG seed 17664 and use an exact binomial test on discordant pairs. Intervals and p-values are per comparison, with no adjustment for multiple comparisons or panel reuse. The [original diagnostic screen](../../../experiments/silent_online/public_ppo/schema15/distill_eval.py) separately returned stop for pass 10. Its more conservative simultaneous discordance interval against the teacher spans −20.28 to +2.95 points. Both students missed the offline gates.

## Verification

The original pass 6 screen under `artifacts/s15-phase3/student-4x256x768-v2/screen` supplied 192 stored pairs. The private CPU run under `artifacts/s15-distill-eval10-20261223` replayed 192 teacher and 192 pass 10 games using the same evaluator, DLL, seeds and bundle. All 192 teacher outcomes matched individually. Each selection and rollback file was verified before use. The original source revision was `1869d8f022021455e41da0dcdef604cad1475863`. The private comparison receipt SHA-256 is `a0acd475765d57f466573b3b66fcafd4c618e579d90cf81495a2425f75e0069e`.
