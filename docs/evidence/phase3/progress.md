# Silent A10 progress through EMA v30208

**Hold the training recipe steady and test both final bosses from the same opening.** The policy reaches the last pair more often. The recurring evaluation has yet to show a reliable increase in complete wins over the last seven checkpoints. Fresh training games show a modest gain. This is enough to prioritize the endgame, but too little to declare a permanent ceiling or select another learning algorithm.

## What changed on the same 192 games

All 37 full panels with the same v2 menu rules through 1,511,522,304 Schema 14 decisions used the same seeded v0.114.0 Silent A10 development games. Greedy plays the highest-scoring action without search. Selected panels appear below. A boss entry requires a playable fight. Two v30208 games reached 3,000 decisions in Act 3 elite rooms. Both count as non-wins. The table credits their earlier clears as recorded in the receipts, so Act 2 clears total 166. The terminal-only strength report shows 164. No panel had host errors.

| Greedy EMA | Cleared Act 2 | Reached boss 1 | Reached boss 2 | Won both | Win rate |
|---|---:|---:|---:|---:|---:|
| v13056 | 126 | 99 | 43 | 7 | 3.6% |
| v21888 | 147 | 136 | 105 | 58 | 30.2% |
| v28288 | 151 | 140 | 123 | 92 | 47.9% |
| v28544 | 160 | 150 | 124 | 91 | 47.4% |
| v28836 | 161 | 157 | 137 | 97 | 50.5% |
| v29184 | 161 | 153 | 134 | 91 | 47.4% |
| v29440 | 164 | 162 | 140 | 97 | 50.5% |
| v29696 | 164 | 163 | 142 | 90 | 46.9% |
| v30208 | 166 | 160 | 142 | 96 | 50.0% |

| Matched comparison | Wins gained | Wins lost | Net change in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| v21888 → v30208 | 51 | 13 | +19.79 | +11.98 to +27.60 |
| v28288 → v29696 | 30 | 32 | −1.04 | −8.85 to +7.29 |
| v28288 → v30208 | 35 | 31 | +2.08 | −6.25 to +10.42 |
| v28836 → v30208 | 26 | 27 | −0.52 | −7.81 to +6.77 |

The [previous review](review.md) chose v28288 as the reference and called for two panels past v29646. Those are v29696 and v30208. On all seven panels from v28288, a linear fit per 100M decisions gives **+5.27 points** for reaching the first boss (95% interval +2.54 to +8.17) and **+0.66 points** for winning (−2.73 to +4.14). The first and last of the five panels from v28836 are separated by 134,873,088 decisions. They differ by one win.

The model won on 27 seeds every time over the last seven panels and on 39 seeds it never won. Outcomes changed on the other 126 seeds. Earlier versions won 57 of the latest 96 non-wins at least once. Pooling each seed's best result would overstate what any one policy can do. Of the 39 seeds with no wins, 25 reached the final pair on at least four of seven attempts and 12 reached the second boss that often. Six never reached either fight.

As a sensitivity check, mean greedy wins rose from 45.44% over the four panels before v28832 to 48.70% over the four after v28836 (+3.26 points, −0.91 to +7.55). Sampled wins rose from 29.30% to 32.16% (+2.86, −1.30 to +7.03). The v28836 EMA still carried 99.32% of the pre-switch average. At v30208 that share was 9.59%. All intervals resample complete seed histories 10,000 times, preserving the pairing. They describe variation across these development seeds, with one training history. They cannot establish equivalence or validate strength on unseen games.

## What the learner is rewarded for

The [fresh-game reward](../../../experiments/silent_online/public_ppo/schema14_env.py) pays 0.1 for clearing Act 1, 0.5 for Act 2, 1.5 for the first final boss and a further 4 for winning. Applying these milestones to the same 192 greedy games illustrates how the objectives can diverge. Between v28288 and v29696 the first three bonuses rose by 35.5 points, including 28.5 from the first boss alone. Victory bonuses **fell by eight points**. Between v28836 and v30208 the corresponding changes were +9.7 and −4. This calculation omits floor rewards, step-limit penalties and separate practice rewards. It neither measures the PPO loss nor establishes that removing a bonus would improve wins.

The public macro critic still ranks likely winners. Its Act 2 entry win AUC was 0.686 at v28836 and 0.689 at v30208 for greedy. Those scores measure ordering among runs that reached the measurement point. They cannot establish that the policy picks the right card or that the critic accurately estimates a win probability.

## Where progress is lost

From v28288 to v30208, 20 more games reached the final pair and 16 more died there. On the 129 seeds reaching the pair both times, wins fell from 85 to 82. The 31 new arrivals produced 14 wins and the 11 lost arrivals had produced seven. The net change is −3 + 14 − 7 = **four extra wins**. The different mix of arrivals matters when interpreting conversion rates.

At v30208 there were 30 earlier deaths, two capped games, 18 deaths at boss one and 46 at boss two. The last pair accounts for **64 of 96 non-wins**. Test Subject caused 36 deaths in 111 fights (13/58 first and 23/53 second), Aeonglass 17/96 and Queen 11/95. The count identifies a costly encounter. It does not show that Test Subject caused a regression.

| First fight net HP cost among boss-two entrants | Won at v28836 | Won at v30208 |
|---|---:|---:|
| Under 25 | 65/75 | 60/68 |
| At least 25 | 32/62 | 36/74 |

The [existing 25-HP threshold](solver-losses.md) includes healing. At v30208 the lower-cost group won more often within each of the six boss orders. Of 46 second-boss deaths, 38 followed a costly first fight. On 114 seeds where both v28836 and v30208 reached boss two, more entries had potions (53 → 65) while wins fell (84 → 82). Of the 26 outcomes that flipped, the winner entered boss two healthier 25 times and paid less HP in fight one 21 times. Even with first-fight starting HP within five, both counts were 11 of 12. These small subgroups can differ in deck, relics, route and enemy behavior. An inventory count cannot establish how best to spend a potion.

The [reward screen](cards.md) also persists. On the 190 completed v30208 runs, greedy took Tactician 0/22 and Reflex 0/17 after earlier discard cards, and Burst 0/25 after poison skills. Of 29 distinct runs skipping an entire qualifying menu, 13 won and 16 lost, 15 of those at the last pair. Earlier reward picks are proxies for deck contents. These counts motivate a comparison without assuming the skipped cards were good.

## What changed in fresh training games

The [retained history](progress.json) covers **325,717 fresh games** in 2,944 updates from input v27408 through v30351. Each ending counts once, including 60 step limits. This excludes every practice and seed-replay episode. The first 256 Phase 3 updates won 25.10% and the last 256 before the v28832 change won 26.89%.

The two comparison windows below contain 50,331,648 decisions each. Training samples actions from a changing policy. The 192-game evaluation uses frozen EMA weights and greedy decisions. Compare changes within each measure.

| Fresh training metric | v28832–29343 | v29840–30351 | Change in points, 95% block interval |
|---|---:|---:|---:|
| Whole games won | 16,817/55,940 (30.06%) | 17,404/55,061 (31.61%) | +1.55 [+0.90, +2.22] |
| Reached the last pair | 64.07% | 65.73% | +1.66 [+1.14, +2.18] |
| Cleared boss one among arrivals | 80.27% | 80.66% | +0.38 [−0.20, +0.95] |
| Won among boss-two entrants | 58.45% | 59.62% | +1.17 [+0.29, +2.07] |
| Won among arrivals at the pair | 46.92% | 48.09% | +1.17 [+0.26, +2.08] |

Arrival in training means Act 3 floor 15 or later. This proxy agreed with the observed boss flag on all 14,208 evaluation receipts. No fresh game capped at the pair. Both opening acts improved, Overgrowth from 29.72% to 31.19% and Underdocks from 30.41% to 32.02%. Restricting fresh games to the 18 unreserved lanes gives 30.04% and 31.61%. The later window excludes 204,087 practice endings and 3,514 seed replays.

Each interval resamples 32-update blocks 10,000 times within each window, weighting by the relevant game totals. Block lengths of 16 and 64 gave whole-game intervals of +0.92 to +2.15 and +0.82 to +2.25 points. This assesses local variation within one evolving run. Episodes can straddle updates and the windows differ in policy, features and start states.

Median combat start KL eased from 0.00671 to 0.00540 and the median combat clip fraction from 7.82% to 6.37%. Clipped optimizer steps fell from 173 to 69 of 12,288. Neither window logged value or continuation targets outside support. There is no comparable increase in instability to explain the flat greedy results.

## What goes into endgame practice

Over the 256 event updates, 1,935,844 of 6,291,456 reserved decisions (30.77%) were boss practice. The objective predicting the outcome of both fights covered 921,270 of 1,008,039 first-boss practice decisions (91.39%). Its median gradient cosine with PPO was +0.031. Supervision is reaching the learner. Whether it helps the final policy remains untested.

Human inventories accounted for 19.44% of the reserved budget across rooms, yet only 17,344 of the boss practice decisions (0.90%). Of 911 first-boss substitution requests, 168 matched, 728 lacked a matching inventory and 15 lacked a valid map.

The [pinned roster loader](../../../experiments/silent_online/public_ppo/schema14_human_pool.py) found 56 eligible games across 24 lane and generation combinations for Act 3 boss one. Three combinations had none. The floor must be exactly 47. Floor 48 contains already depleted second-fight inventories. A source used for another encounter in the same generation is also unavailable. A failed substitution retains the planned practice opening. The aggregate logs cannot identify the cause of each individual miss. Check competing draws before adding human requests.

## What the restart can tell us

The [v28832 change](review.md) combined larger batches, a longer EMA half-life and gap-v4. [Sequencing](../../archive/schema14/schema14-sequencing.md) and [auxiliary forecasts](../../archive/schema14/schema14-aux234.md) arrived together at v29488, followed by curse features at v29600 and [event choices](../../archive/schema14/event-projection.md) at v30096. These overlapping changes prevent attribution to any one component.

The latest evaluation is only 112 updates into the 256-update event ramp. Its item coefficient is 43.75%. With a 40M-decision half-life, just **17.37%** of EMA weight comes from updates after v30096. For a later check, the first regular panel at or beyond v31166 would have two half-lives after the nominal full-transfer boundary at v30352 if the current schedule continues. The collection policy lags the learner by one update. That timing helps assess combined progress. Isolating an individual effect would require a control.

The ramp completed with mean macro behavior KL 0.00225 and zero large-drift rows. Over inputs v30320–30351, mean KL was 0.00228 on the active branch versus 0.40979 on the retired branch, which had 147 large-drift rows. Earlier missing drift counts on the retired branch remain unknown. This supports the stability of ordinary sampling. Fresh wins rose from 8,714/27,864 (31.27%) in the preceding 256 updates to 8,690/27,197 (31.95%) during the ramp, a change of +0.68 points with a 16-update block interval of −0.02 to +1.38. The last 500 fresh games ranged from 26.0% to 36.2% at update boundaries within the ramp.

Two branches reuse version numbers. The [audit](../../../scripts/schema14_progress_audit.py) requires the active start segment at v30096 and checks the panel timestamp against retained updates. The archived EMA v30208 checksum and evaluation timestamp matched its metadata. A separate CPU check found 68 of 69 actor tensors differed from the retired v30208 EMA. The retained journal has a 2 h 08 min gap between inputs v30095 and v30096, including work on the retired branch. This elapsed time includes work that did not carry over.

In the two 512-update windows, the median learner update took 19.81 and 20.91 seconds. Retained throughput fell from **14.73M to 8.81M decisions per hour** including interruptions, computed between the first and last metric in each window. The restart gap and a 15 min 52 s gap around the later memory stop account for much of the difference. The audit discarded 115 superseded updates across four resumed segments, separately from the retired branch.

## What the dashboard was measuring

The local dashboard had two display issues on 19 December. At 22:40:11 UTC its API showed generation 30364. The five-interval speed of about 4,476 decisions/s was consistent with the training logs. The reported average of 231,752 decisions/s since Schema 14 began used the creation time of the replacement segment journal (19 December 20:50:07 UTC). The first retained metric dates to 14 December 00:21:42 UTC. The difference in decisions and time from that metric to the latest observation gives about 2,980 decisions/s including interruptions.

At that same snapshot the 500-game window showed 28.6% and mean floor 40.134, exactly matching the previous update. Its preview waited for 111 receipts after removing practice, while the journal correctly contained 104 fresh endings after excluding seven seed replays. The newest window was 29.2% and mean floor 40.342. Neither display issue affects the learner or paired results.

On 20 December, STS2 Notes commit `94475f6` corrected both calculations. Average speed uses the difference in retained decisions and wall time between the first and latest metrics. The preview subtracts practice and seed replays from the expected receipt count. At v30536 a separate journal reader found 116 fresh endings in the latest update, six seed replays, 2,985.25 retained decisions/s and 30.60%, 32.05% and 33.71% wins over the latest 500, 2,000 and 10,000 fresh games. The live API and all nine coordinates of the latest chart point for each window agreed with the reader.

The [v30367 guard stop](../../changelog.md) occurred after this snapshot. Compare the two segments starting at v30272 and v30336 on inputs v30336–30366. All 209 fresh receipts in the first two updates matched after the restart. The first update's logged learner loss differed by about 0.000009 and subsequent game histories diverged from input v30338. The original 31 updates recorded 980 wins in 3,281 fresh games. The retry recorded 1,011 in 3,292. The comparison illustrates why to exclude superseded records. It cannot isolate a source of numerical variation. Only the retained history contributes to the audit, with an exclusive boundary at v30352.

## How to decide what to change

1. Freeze a public policy. From identical pre-boss-one states, compare ordinary greedy with the same bounded tactical alternative used in fight one only and fight two only. Include baseline wins and deaths in fight one. Score both-boss wins gained and lost, with HP, potions, cost and all six boss orders as diagnostics. A fixed seed alone does not reproduce an opening. The [older Schema 13 crossover](../../archive/schema13/schema13-boss-crossover.md) traced an apparent endgame gap to earlier play. That is a reason to run the control here.
2. If the tactical comparison fails to rescue enough games, test one earlier deck decision at a time. Verify the enabling card is still present and compare taking a card against the first eligible skip under matched continuations. Count displaced wins.
3. Before changing training, confirm a promising result on untouched, paired full games under the [evaluation protocol](../../evaluation.md). Choose a useful effect and budget in advance. With 53/192 outcomes differing, an approximate three-point 95% half-width would take about 1,180 independent seed pairs at similar disagreement. This illustrates precision only. A power calculation would also need a target effect and desired detection probability.

## Reproduce the audit

Run from the repository root with the private Helmer artifacts. The command reads published records and emits [aggregates](progress.json). No host, model load, training change or GPU is required.

```powershell
py -3.14 -B scripts/schema14_progress_audit.py --stop 30352 --retired artifacts/s14-event06-exploration-retired --catalog artifacts/human-synergy-analysis/cards.json --rosters artifacts/human-decks
py -3.14 -B -m pytest scripts/test_schema14_progress_audit.py scripts/test_schema14_phase3_audit.py scripts/solver_loss_audit_test.py scripts/silent_card_audit_test.py -q
```

The [segment reader](../../../scripts/perf08_report.py) follows resume boundaries and the published pointer. The audit verifies the manifest at each migration, decision counts, practice allocations, EMA decay, actor configuration, fresh receipt counts and increasing trajectories by lane. It checks both policies against full receipt files and report totals. The [chain reader](../../../scripts/solver_loss_audit.py) checks route receipts and uses combat entry HP and the belt at the transition. [Reward telemetry](../../../scripts/silent_card_audit.py) excludes capped runs and reconciles every offered and chosen card. The branch comparison requires identical migration receipts and different segment IDs. The one-time tensor check used the checksum-verified [EMA loader](../../../experiments/silent_online/public_ppo/schema14_ema_archive.py) and the pinned retired checkpoint. EMA archives rotate.
