# Silent A10 Phase 3 review · 19 December 2026

**First priority is to play both Act 3 bosses from the same opening.** The final pair accounted for 60 of 95 greedy losses at v28836. Start the comparison before boss one so a proposed resource-saving policy pays for every extra death it causes there. Compare an intervention on boss one alone and on boss two alone against ordinary greedy. Report full wins gained and lost on matched seeds and replicate on fresh seeds.

| Offline work | Finding | Decision |
|---|---|---|
| [Losses and resources](solver-losses.md) | 35 of 40 deaths at boss two started with an empty belt. In 25 of 28 outcome flips between v28288 and v28836 the winner entered healthier. | Compare all six boss orders. Test Subject second is a priority. |
| [Reward choices](cards.md) | After earlier discard picks, greedy took Tactician 0/24 times. After poison skills it took Burst 0/34 times. | Verify the actual deck and compare the first eligible skip to taking one card. Include wins in the baseline. |
| [Solver targets](distill.md) | Two draws disagreed on the first action for 57 of 100 historical search roots. | Keep soft votes and losses. Use new training-only roots for any subsequent learner trial. |

## EMA on 192 matched development seeds

| Policy | v28288 wins | v28836 wins | Gained / lost | Change, paired 95% interval |
|---|---:|---:|---:|---:|
| Greedy | 92 | 97 | 35 / 30 | +2.60 pp [−5.73, +10.94] |
| Sampled | 58 | 65 | 32 / 25 | +3.65 pp [−4.17, +11.46] |

The paired percentile bootstrap resamples 192 seed pairs 10,000 times. Both intervals include zero. Neither panel had host faults or step limits. The v28836 EMA retained 99.32% of the weight of the moving average at v28832. The 40M-decision half-life is about 407 updates. The [follow-up](progress.md) checks v29696 and v30208 after two half-lives. Batch size, EMA and curriculum changed together, so these observations cannot isolate individual effects.

## Public macro critic at v28836

| Policy and first measured decision | Runs | Win AUC | Rank-biserial | Win % from lowest to highest value quartile |
|---|---:|---:|---:|---|
| Greedy, Act 1 floor ≥9 | 188 | .648 | .296 | 31.9, 53.2, 53.2, 68.1 |
| Greedy, Act 2 start | 179 | .686 | .371 | 40.0, 44.4, 53.3, 79.5 |
| Sampled, Act 1 floor ≥9 | 188 | .534 | .067 | 34.0, 38.3, 25.5, 40.4 |
| Sampled, Act 2 start | 173 | .626 | .252 | 27.3, 30.2, 39.5, 53.5 |

The public critic ranks runs more clearly by Act 2 in this panel. Early sampled outcomes show weak separation and a reversal between quartiles two and three. These values estimate reward. Win AUC evaluates ordering and quartiles describe empirical wins, without testing the numeric calibration of private bootstrap returns. Only v28836 reported these win metrics among the recent panels reviewed.

## Actual exposure and transfer

The read-only [audit](../../../scripts/schema14_phase3_audit.py) reconciled all 192 published updates with their fresh episode journals. Each window contains 9,437,184 decisions, including 2,359,296 on six reserved lanes. Each reserved lane contributes 4,096 decisions per update. The old 12,288 total applied to Phase 2.

| Observation | v28736–28831, gap-v3 | v28832–28927, gap-v4 |
|---|---:|---:|
| Fresh run wins | 2,960/10,802 (27.40%) | 3,120/10,654 (29.28%) |
| Fresh runs clearing boss one | 47.77% | 50.71% |
| Wins given boss one cleared | 57.36% | 57.75% |
| Practice wins | 30,964/38,887 | 30,868/39,021 |
| Full seed replay wins | 240/671 | 225/672 |
| Target / elite / replay / human / exploration % | 30.02 / 10.03 / 20.53 / 19.36 / 20.06 | 30.03 / 9.82 / 20.64 / 19.45 / 20.05 |
| Targeted decisions credited to Test Subject openings | 219,044 | 254,634 |
| Targeted decisions credited to Aeonglass openings | 224,501 | 205,068 |
| Targeted decisions credited to Queen openings | 82,647 | 84,663 |
| First boss human requests, matched | 62/408 | 39/337 |
| Human inventory chain decisions / all Act 3 boss practice decisions | 5,855/710,361 | 3,708/717,755 |
| Median combat start KL | .00482 | .01686 |
| Median combat policy clip fraction | 5.41% | 13.21% |
| Gradient steps clipped | 108/4,608 | 50/2,304 |
| Out-of-support decision / continuation rows | 0 / 0 | 0 / 0 |

Opening counts include subsequent decisions in a chain credited to its first opponent. Seed replay source and reached counters refer to different events. A replay can reach multiple eligible encounters. In gap-v4, 292 human requests had no matching inventory and six lacked maps. Inspect eligibility at floor 47 and per-lane roster supply before increasing volume. The 19.45% human budget across rooms translates to just 0.52% of final boss practice decisions from human inventories.

The fresh win rate increased by 1.88 points, mostly through reaching the second boss. Six successive 16-update blocks ran at 30.1, 26.3, 28.0, 25.9, 26.8, 27.4% before and 27.9, 27.4, 28.4, 31.1, 31.1, 29.8% after. Training games share evolving weights. Episodes can straddle the switch. Treat this as a short trend. The latter window included 29 reduced evaluation updates. The median combat start KL rose in the second block, before the evaluation window, and eased to .00836 in the last block. Recheck that trend with fresh wins before changing the optimizer.

The original command was `python -B scripts/schema14_phase3_audit.py --size 96` on the pre-sequencing manifest. The [aggregate data](phase3.json) contain the audited windows and intervals. Other inputs remain private. For the later manifests use the [progress audit](progress.md), which retains the same pre-switch reference and checks the event restart.
