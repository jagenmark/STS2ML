# Does the win gap follow the player into the last two fights?

[REG-01](schema13-win-trend.md) found that 1.37 points of a 1.80 percentage point decline in fresh training wins occurred at the two final transitions. A player can lose there because of earlier play, its choices in the fights, or both. This experiment separates those effects for two specific EMA policies.

## Protocol fixed before the new panel

Use the sampled v19903 EMA as A and the sampled v21618 EMA as B. The former predates the decline. The latter is the [paused checkpoint](../../windows-workstation.md#run-settings). They are selected endpoints. The comparison cannot identify the average effect across training updates, the benefit of EMA, or which change in training produced the policies.

Run all eight combinations on each of **2,048 new TIME1129_EVAL indices 130000–132047**. Use the same frozen fast17 host, native tokens7 DLL, two game lanes, legal actions, original priors, binding Smith rule, no search and unit temperature in both domains. Preserve one policy draw per decision including forced choices. The two policies may start making different choices at different times. Use complete paired games as the statistical units.

| Letter | Decisions assigned to that policy |
|---|---|
| First | Every decision outside the two Act 3 boss fights, including all earlier combat and menus between the fights |
| Second | Combat decisions on Act 3 floor 15, including prompts marked as combat |
| Third | Combat decisions on Act 3 floor 16, including prompts marked as combat |

The [runner](../../../experiments/silent_online/public_ppo/boss_switch.py) replays each game from the beginning with a different policy assigned to one boss. If there was no decision for that policy, the new result is exactly the parent's result. This includes death on entering the room. When the game reaches a decision, require matching commands up to the intervention, public model inputs with ordered actions and priors, policy RNG state, enemy, decision phase, HP, deck, relics and potions. This checks observed identity. It does not expose hidden game state to the policy.

Every reported game must terminate normally or hit the 3,000-decision cap. Count a cap as a loss. Reject missing seeds, changed events before an intervention, unpaired cohorts and invalid game receipts. After a host failure, rerun the affected block with the original manifest. Keep a single result per seed and condition. Do not rank speed from this experiment.

### Outcomes and interpretation

The primary result is the paired difference in full wins, BBB minus AAA. Also report disagreements and the exact two-sided paired sign test. Use a fixed sample size irrespective of early results. The two main explanatory contrasts use all seeds, including those that never saw the bosses.

- Earlier play contributes half of `(BAA − AAA) + (BBB − ABB)`.
- The two boss fights together contribute half of `(ABB − AAA) + (BBB − BAA)`.

These two contributions sum to the primary difference. The [report](../../../experiments/silent_online/public_ppo/boss_report.py) also splits the three roles by averaging each marginal effect across all six substitution orders. This can assign interactions differently from the two-role decomposition. Report conditional effects on identical entries to each playable fight. For the first boss, show both reaching the last room and winning. Compare resources at natural arrivals and when both endpoints faced the same enemy. These resource comparisons condition on survival and are descriptive.

Resample complete eight-outcome vectors 20,000 times with seed 21618. Report pointwise percentile intervals, including for contrasts near zero. The separate paired sign-test summaries use the project's two-arm bootstrap seed 17664. The stage strings encode each seed's last milestone from 0 to 5 in increasing index order. Milestones are start, clear Act 1, clear Act 2, reach the first Act 3 boss, reach the second and win. They allow independent reconstruction of the fixed-denominator estimates. Treat all splits as diagnostic.

### Additional diagnostic comparisons

The direct difference between earlier-play and late-combat effects is `BAA − ABB`. Resample it on paired seeds to avoid inferring that the two effects differ just because one interval excludes zero. For each boss switch, also count changed action paths and paired outcomes by opening enemy. For the first switch the enemy table counts arrivals in the last room. For the second it counts wins.

After switching the first boss, compare HP and potion counts for the subset where both players get a turn against the same second enemy. Resample those within-seed differences together for each resource. This describes the surviving subset. The primary outcome still counts every initial game.

### Identical campfires and card offers

The interim raw comparisons showed a higher share of healing relative to Smith. That can mean a stronger preference for healing or a change in which campfires are reached. Before collecting the new EMA panel, add an observational check on the unswapped AAA and BBB games. Score both EMA policies on the identical public input after the actual choice. Do not draw again, regenerate the offer or alter the selected action. Check the original identity and substitution seeds with the additional readout.

Count a rest menu only if both HEAL and SMITH are legal. Group by act and by the lower, middle and upper thirds of current HP divided by max HP. Assign boundary values to the higher group. Card offers must include both a skip and at least one other action. Record both models' probabilities for each designated action and how often the top choice changes. The two origin cohorts are separate populations of offers. Estimate the mean difference per offer and its approximate pointwise 95% normal interval from the clustered sums of deviations by game, with a finite cluster correction. Omit the interval below 30 distinct games. Treat the results as exploratory. The original eight assignments and win contrasts stay fixed.

### Rest preferences at high HP

The additional analysis was requested after reviewing the first 512 paired seeds. It subdivides the upper third at 90% and at exactly full health and crosses all five health bands with act. Read the already recorded rest menus for each origin separately. Score HEAL and SMITH separately because other legal actions can also have positive probability. Use the same seed-clustered uncertainty calculation as for the original comparisons. Distinct seed counts within cells are not additive. A single run can present more than one campfire and enter multiple bands. The interval for each cell is descriptive and unadjusted for looking at other groups.

Recomputing the first 512 seeds after this change reproduced every previously reported field exactly, including all eight outcomes per seed. No new game or model call was needed. The input rows do not identify which relic or alternative reward could make resting at full HP worthwhile. Do not infer mistakes or a causal change in wins from the difference alone.

### Exploratory split of expected actions

After inspecting the first 512 seeds, add a descriptive split using the existing menu records. For each of Smith, Heal and skipping a card reward, define `pXY` as the mean probability that policy Y assigns to the option on offers reached by player X. Preserve both sources and weight each eligible menu equally within its source. Use both substitution orders to split the change in expected action rates on each player's own offers.

- Probability change at fixed offers is `((pAB − pAA) + (pBB − pBA)) / 2`.
- Change in the mix of offers at fixed policy is `((pBA − pAA) + (pBB − pAB)) / 2`.

These terms sum to `pBB − pAA`, which can differ from the change in realized draws. Include the covariance between sources by pairing games on their original seed. These comparisons concern how the players distribute probability over choices. They cannot establish whether a player should have made a different choice.

## Controls

On indices 0–15, assigning v19903 to both roles reproduced every recorded path and outcome across all eight modes. The implementation played 66 games to establish all 128 results. Both endpoints also matched all 16 earlier fast17 receipts, including decisions and floors. Indices 16–31 exercised real substitutions and matched the before-fight checks. Neither control contributes to the new panel.

Repeating both controls with paired menu scoring reproduced all 256 original records exactly after excluding the newly recorded menu fields. The two control runs played 66 and 52 games. All identity-control menu differences were zero. The [checkpoint comparison](schema13-checkpoint-comparison.md) reuses the two complete EMA players on the main panel and checks their first 16 seeds with the ordinary evaluation runner.

## Results on 2,048 paired seeds

**The difference in full wins followed the player outside the two boss fights.** The [eight-way report](../../evidence/boss-crossover-v21618.json) contains 16,384 outcomes reconstructed from 7,358 played games. The remaining assignments inherited an identical game because there was no decision for the substituted player. Both players won 34 of the same seeds. A alone won 115 and B alone won 83. Full wins fell from 149 (7.28%) to 117 (5.71%), a change of −1.56 percentage points with a paired 95% interval of [−2.93, −0.20] and exact two-sided p = 0.0273. The [wider checkpoint comparison](schema13-checkpoint-comparison.md) includes this same pair.

| Policies | Cleared Act 1 | Cleared Act 2 | Reached boss 1 | Reached boss 2 | Won | Caps |
|---|---:|---:|---:|---:|---:|---:|
| AAA | 1,498 | 952 | 748 | 470 | 149 | 2 |
| AAB | 1,498 | 952 | 748 | 470 | 151 | 2 |
| ABA | 1,498 | 952 | 748 | 481 | 162 | 2 |
| ABB | 1,498 | 952 | 748 | 481 | 155 | 2 |
| BAA | 1,633 | 988 | 733 | 424 | 123 | 0 |
| BAB | 1,633 | 988 | 733 | 424 | 114 | 0 |
| BBA | 1,633 | 988 | 733 | 422 | 119 | 0 |
| BBB | 1,633 | 988 | 733 | 422 | 117 | 0 |

B advanced 1.20 floors further on average and cleared Act 1 on 135 more seeds. Its lead narrowed to 36 after Act 2, then became a deficit of 15 at the first Act 3 boss and 48 at the second. Progress in the early game can therefore mask a loss of full wins. The two caps on A's path count once per relevant assignment.

### Swapping combat policies

With A managing the rest of the game, substituting B for both bosses gained six wins (149 to 155). With B managing the rest it lost six (123 to 117). Comparing the two outside players with the **same** boss player gave 149 versus 123 under A and 155 versus 117 under B. All estimates below use the joint resampling of eight assignments. Its primary interval differs slightly from the two-arm calculation above because the random draws differ.

| Change from A to B | Win change in points | Pointwise 95% interval |
|---|---:|---:|
| Complete player | −1.56 | [−2.93, −0.24] |
| Outside the two fights | −1.56 | [−2.78, −0.37] |
| Two fights jointly | 0.00 | [−0.63, +0.63] |
| Outside contribution minus joint fight contribution | −1.56 | [−2.93, −0.20] |
| Outside, averaging six substitution orders | −1.69 | [−2.86, −0.55] |
| First boss, averaging six orders | +0.26 | [−0.28, +0.80] |
| Second boss, averaging six orders | −0.13 | [−0.48, +0.22] |

The policies often took different actions. Switching the first fight changed 744 of 748 paths from A and 731 of 733 from B. Switching the final fight changed 443 of 469 playable entries from AAA and 398 of 415 from BBA. One AAA and seven BBB arrivals at boss 2 had no decision. The report retains each conditional comparison and its paired disagreements. This sample allows small combat effects in either direction. A hybrid chosen for the highest observed count would need independent validation.

### What the players brought to the fights

Means at the first playable decision use each endpoint's own surviving games. Each cell gives AAA then BBB. The last two rows restrict the sample to seeds where both policies had a decision against the same enemy.

| Fight | Playable entries | HP | Max HP | Potions | Cards | Upgrades |
|---|---:|---:|---:|---:|---:|---:|
| Boss 1 | 748 / 733 | 65.41 / 66.63 | 77.63 / 78.79 | 2.02 / 2.13 | 30.34 / 29.46 | 10.29 / 9.49 |
| Boss 2 | 469 / 415 | 36.38 / 36.05 | 78.68 / 80.34 | 0.91 / 0.82 | 30.39 / 29.15 | 10.47 / 9.65 |
| Boss 1, same enemy | 420 / 420 | 67.70 / 68.12 | 78.74 / 78.97 | 2.03 / 2.14 | 30.15 / 28.91 | 10.60 / 9.51 |
| Boss 2, same enemy | 201 / 201 | 38.96 / 37.88 | 80.00 / 81.17 | 0.97 / 0.89 | 29.69 / 28.40 | 10.60 / 9.61 |

B entered the first fight with more HP and potions on average and fewer upgrades. These are associations in selected groups. The outside role includes routes, other fights, card choices, campfires and decisions between bosses. The swap cannot identify which of those decisions caused the gap.

### Changes in expected choices

| Action | Own offers [95%] | Same offers [95%] | Offer mix [95%] |
|---|---:|---:|---:|
| Smith | −10.09 [−10.91, −9.27] | −12.34 [−12.69, −12.00] | +2.26 [+1.47, +3.04] |
| Heal | +10.14 [+9.33, +10.95] | +12.49 [+12.15, +12.84] | −2.35 [−3.14, −1.57] |
| Skip a card | +2.00 [+1.49, +2.50] | +1.69 [+1.48, +1.89] | +0.31 [−0.15, +0.77] |

Values are percentage points with clustered intervals. Both players reached eligible campfires on 1,997 common seeds. The change in offers offset part of B's increased preference for healing. At ⅔ to below 90% HP, the decline in Smith probability reached 21.3 points on A's offers and 19.5 on B's. At full HP these differences were 4.1 and 2.9 points. All 2,048 seeds contributed card offers in each cohort (28,267 and 29,593 menus).

A predates the binding Smith rule at v19926. Both evaluations used that rule. The observations support testing campfire choices separately. They do not measure the effect of introducing the rule, the win value of a Smith action or the benefit of overriding any choice. A future test could change just the first rest-site decision policy, leave card selection and every other decision under one player and compare full wins on new seeds. Record other rest effects and relics before classifying a full-health rest.

## Identical legal menus by act and arrival health

Both policies scored each offer without a new draw. Columns show the mean probability in percent, v19903 → v21618. Changes are v21618 minus v19903 in percentage points with pointwise 95% intervals clustered by seed. An em dash in brackets indicates fewer than 30 contributing seeds. A menu is eligible only when both actions are legal. Other options can also be available. A seed can contribute to multiple cells.

### Offers from v19903 games

| Act | HP / max HP | Seeds | Menus | Smith (%) | Change [95%] | Heal (%) | Change [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| All | All | 2,020 | 14,242 | 50.2 → 37.0 | -13.2 [-13.7, -12.7] | 49.6 → 62.9 | +13.3 [12.9, 13.8] |
| All | < ⅓ | 1,156 | 1,911 | 0.6 → 0.4 | -0.2 [-0.2, -0.1] | 99.4 → 99.6 | +0.2 [0.1, 0.3] |
| All | ⅓ to < ⅔ | 1,843 | 5,687 | 26.8 → 13.6 | -13.3 [-13.9, -12.6] | 73.0 → 86.4 | +13.4 [12.7, 14.0] |
| All | ⅔ to < 90% | 1,642 | 4,852 | 80.9 → 59.6 | -21.3 [-22.1, -20.5] | 18.8 → 40.3 | +21.4 [20.6, 22.3] |
| All | 90% to < 100% | 625 | 1,022 | 93.9 → 88.2 | -5.7 [-6.8, -4.6] | 5.5 → 11.5 | +6.0 [4.9, 7.0] |
| All | 100% | 467 | 770 | 94.3 → 90.2 | -4.1 [-5.3, -3.0] | 5.4 → 9.7 | +4.3 [3.1, 5.5] |
| 1 | All | 2,020 | 7,076 | 55.5 → 45.3 | -10.2 [-10.7, -9.7] | 44.5 → 54.7 | +10.2 [9.7, 10.7] |
| 1 | < ⅓ | 660 | 854 | 0.8 → 0.5 | -0.3 [-0.4, -0.1] | 99.2 → 99.5 | +0.3 [0.1, 0.4] |
| 1 | ⅓ to < ⅔ | 1,711 | 3,199 | 36.6 → 22.0 | -14.6 [-15.5, -13.8] | 63.4 → 78.0 | +14.6 [13.8, 15.5] |
| 1 | ⅔ to < 90% | 1,358 | 2,375 | 88.9 → 78.4 | -10.4 [-11.2, -9.7] | 11.1 → 21.6 | +10.4 [9.7, 11.2] |
| 1 | 90% to < 100% | 289 | 422 | 98.7 → 97.8 | -0.9 [-1.2, -0.6] | 1.3 → 2.2 | +0.9 [0.6, 1.2] |
| 1 | 100% | 173 | 226 | 99.4 → 99.2 | -0.3 [-0.4, -0.1] | 0.6 → 0.8 | +0.3 [0.1, 0.4] |
| 2 | All | 1,427 | 4,527 | 45.5 → 27.1 | -18.4 [-19.2, -17.5] | 54.3 → 72.8 | +18.5 [17.7, 19.4] |
| 2 | < ⅓ | 540 | 714 | 0.3 → 0.3 | 0.0 [-0.1, 0.1] | 99.7 → 99.7 | 0.0 [-0.1, 0.1] |
| 2 | ⅓ to < ⅔ | 1,048 | 1,689 | 15.8 → 2.7 | -13.1 [-14.2, -12.0] | 84.0 → 97.3 | +13.3 [12.2, 14.4] |
| 2 | ⅔ to < 90% | 950 | 1,598 | 79.9 → 44.2 | -35.7 [-37.1, -34.2] | 19.8 → 55.6 | +35.8 [34.4, 37.3] |
| 2 | 90% to < 100% | 249 | 320 | 97.4 → 87.6 | -9.8 [-11.7, -7.9] | 2.2 → 12.1 | +9.9 [8.0, 11.8] |
| 2 | 100% | 146 | 206 | 98.6 → 94.1 | -4.5 [-5.9, -3.2] | 1.3 → 5.8 | +4.5 [3.2, 5.9] |
| 3 | All | 906 | 2,639 | 43.9 → 31.5 | -12.4 [-13.4, -11.3] | 55.5 → 68.2 | +12.7 [11.7, 13.8] |
| 3 | < ⅓ | 272 | 343 | 0.6 → 0.4 | -0.2 [-0.5, 0.0] | 99.3 → 99.6 | +0.3 [0.0, 0.5] |
| 3 | ⅓ to < ⅔ | 558 | 799 | 11.1 → 3.0 | -8.1 [-9.8, -6.5] | 88.5 → 97.0 | +8.4 [6.8, 10.1] |
| 3 | ⅔ to < 90% | 552 | 879 | 61.2 → 36.7 | -24.5 [-26.5, -22.4] | 38.0 → 63.0 | +24.9 [22.9, 27.0] |
| 3 | 90% to < 100% | 201 | 280 | 82.6 → 74.3 | -8.3 [-11.2, -5.4] | 15.8 → 24.8 | +9.0 [6.1, 11.8] |
| 3 | 100% | 234 | 338 | 88.3 → 81.8 | -6.5 [-8.8, -4.3] | 11.0 → 17.9 | +6.8 [4.6, 9.1] |

### Offers from v21618 games

| Act | HP / max HP | Seeds | Menus | Smith (%) | Change [95%] | Heal (%) | Change [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| All | All | 2,016 | 14,736 | 51.6 → 40.1 | -11.5 [-11.9, -11.1] | 48.1 → 59.8 | +11.7 [11.3, 12.1] |
| All | < ⅓ | 1,191 | 1,927 | 0.7 → 0.4 | -0.3 [-0.4, -0.1] | 99.3 → 99.6 | +0.3 [0.1, 0.4] |
| All | ⅓ to < ⅔ | 1,835 | 5,552 | 24.8 → 13.6 | -11.2 [-11.8, -10.6] | 75.0 → 86.3 | +11.3 [10.8, 11.9] |
| All | ⅔ to < 90% | 1,713 | 4,956 | 80.9 → 61.4 | -19.5 [-20.2, -18.8] | 18.5 → 38.3 | +19.8 [19.1, 20.5] |
| All | 90% to < 100% | 767 | 1,212 | 94.9 → 89.2 | -5.7 [-6.6, -4.7] | 4.6 → 10.5 | +5.9 [5.0, 6.8] |
| All | 100% | 635 | 1,089 | 96.7 → 93.8 | -2.9 [-3.5, -2.3] | 3.1 → 6.0 | +3.0 [2.4, 3.5] |
| 1 | All | 2,016 | 7,121 | 57.0 → 48.1 | -8.9 [-9.4, -8.5] | 43.0 → 51.9 | +8.9 [8.5, 9.4] |
| 1 | < ⅓ | 625 | 799 | 1.0 → 0.5 | -0.6 [-0.9, -0.3] | 99.0 → 99.5 | +0.6 [0.3, 0.9] |
| 1 | ⅓ to < ⅔ | 1,664 | 3,041 | 34.9 → 22.6 | -12.3 [-13.1, -11.5] | 65.1 → 77.4 | +12.3 [11.5, 13.1] |
| 1 | ⅔ to < 90% | 1,458 | 2,502 | 88.6 → 78.6 | -10.0 [-10.7, -9.4] | 11.4 → 21.4 | +10.0 [9.4, 10.7] |
| 1 | 90% to < 100% | 364 | 487 | 98.8 → 97.7 | -1.1 [-1.4, -0.8] | 1.2 → 2.3 | +1.1 [0.8, 1.4] |
| 1 | 100% | 218 | 292 | 99.5 → 99.1 | -0.4 [-0.6, -0.2] | 0.5 → 0.9 | +0.4 [0.2, 0.6] |
| 2 | All | 1,549 | 4,964 | 47.4 → 31.7 | -15.7 [-16.4, -15.0] | 51.9 → 68.1 | +16.1 [15.4, 16.8] |
| 2 | < ⅓ | 567 | 759 | 0.4 → 0.3 | -0.1 [-0.1, 0.0] | 99.6 → 99.7 | +0.1 [0.0, 0.2] |
| 2 | ⅓ to < ⅔ | 1,108 | 1,731 | 13.8 → 2.5 | -11.3 [-12.3, -10.2] | 85.7 → 97.4 | +11.7 [10.6, 12.7] |
| 2 | ⅔ to < 90% | 1,032 | 1,652 | 79.1 → 46.6 | -32.5 [-33.8, -31.1] | 19.8 → 52.9 | +33.1 [31.8, 34.4] |
| 2 | 90% to < 100% | 335 | 422 | 97.6 → 89.0 | -8.6 [-10.2, -7.0] | 1.9 → 10.8 | +8.8 [7.3, 10.4] |
| 2 | 100% | 299 | 400 | 98.9 → 95.6 | -3.2 [-4.0, -2.5] | 0.7 → 4.1 | +3.4 [2.7, 4.1] |
| 3 | All | 921 | 2,651 | 44.8 → 34.4 | -10.4 [-11.3, -9.4] | 54.5 → 65.2 | +10.7 [9.7, 11.7] |
| 3 | < ⅓ | 296 | 369 | 0.5 → 0.5 | 0.0 [-0.1, 0.1] | 99.4 → 99.4 | +0.1 [-0.1, 0.2] |
| 3 | ⅓ to < ⅔ | 565 | 780 | 9.8 → 3.0 | -6.7 [-8.1, -5.4] | 89.9 → 96.8 | +7.0 [5.6, 8.3] |
| 3 | ⅔ to < 90% | 554 | 802 | 60.5 → 38.2 | -22.2 [-24.3, -20.1] | 38.2 → 61.0 | +22.8 [20.7, 24.9] |
| 3 | 90% to < 100% | 238 | 303 | 84.9 → 76.0 | -8.9 [-11.5, -6.3] | 13.8 → 23.2 | +9.5 [7.0, 12.0] |
| 3 | 100% | 279 | 397 | 92.6 → 88.2 | -4.4 [-5.8, -3.0] | 7.3 → 11.7 | +4.4 [3.1, 5.8] |

### Policy and offer differences

This exploratory split compares expected action rates on each player's own offers. Its two components are the average policy difference on the same menus and the average difference in offers at a fixed policy. Each source first receives its own per-offer mean. Then the two possible substitution orders receive equal weight. For uncertainty, pair all starting seeds across sources, aggregate each source's centered sums within a seed, divide by the source's offer count and apply the same linear contrasts. Use a finite-sample correction over all paired seeds. These estimates have no direct interpretation in wins.

| Option | Menus, A / B | Seeds, A / B | Seeds with both | Own difference [95%] | Same menus [95%] | Offer mix [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Smith | 14,242 / 14,736 | 2,020 / 2,016 | 1,997 | -10.1 [-10.9, -9.3] | -12.3 [-12.7, -12.0] | +2.3 [1.5, 3.0] |
| Heal | 14,242 / 14,736 | 2,020 / 2,016 | 1,997 | +10.1 [9.3, 11.0] | +12.5 [12.1, 12.8] | -2.4 [-3.1, -1.6] |
| Skip card | 28,267 / 29,593 | 2,048 / 2,048 | 2,048 | +2.0 [1.5, 2.5] | +1.7 [1.5, 1.9] | +0.3 [-0.2, 0.8] |

A denotes v19903 and B denotes v21618. Every game uses the same binding Smith rule. v19903 was trained before that rule changed. The older player could have learned a different meaning of opening the upgrade menu. Neither the identity of the menus nor the HP split isolates that training-history difference.

## Reproduction on the training workstation

Use the environment through `DOTNET_TieredCompilation` in the second block of [historical reproduction](schema13-win-trend.md#historical-reproduction). It relies on the private frozen source tree and binary hashes. Use a fresh private destination. The historical commands below require the recorded v21618 user pause and an existing v19903 snapshot. They never remove a stop file. The study also respects a private `STOP` in its output parent at arm boundaries. Hold the CPU workload during exclusive benchmarks. Worker counts can change between disjoint blocks.

```powershell
$main = 'artifacts/public-ppo-schema13-v114-main'
$bf = "$lab/boss-program-menus"
$st = "$lab/boss-study"
New-Item -ItemType Directory -Path $bf,$st | Out-Null
foreach ($name in 'boss_switch.py','draft_trial.py') {
    Copy-Item -LiteralPath "$p/$name" -Destination "$bf/$name"
}
$old = "$lab/checkpoints/v19903.npz"
$new = "$main/train/v21618.npz"
$flags = @('--weights','ema','--runtime',$rt,'--dll',$dll,'--lanes','2','--paused-at','21618','--min-gib','5.5','--compare-menus')
py -3.14 -B "$bf/boss_switch.py" "$st/identity-menus" $old $old --first 0 --seeds 16 --block 8 @flags
py -3.14 -B "$p/boss_report.py" "$st/identity-menus" --first 0 --seeds 16 --identical --out "$st/identity-menus.json"
py -3.14 -B "$bf/boss_switch.py" "$st/pilot-menus" $old $new --first 16 --seeds 16 --block 8 @flags
py -3.14 -B "$p/boss_report.py" "$st/pilot-menus" --first 16 --seeds 16 --out "$st/pilot-menus.json"
$folders = @()
foreach ($i in 0..15) {
    $id = 130000 + 128*$i
    $folder = "$st/panel-$id"
    $folders += $folder
    py -3.14 -B "$bf/boss_switch.py" $folder $old $new --first $id --seeds 128 --block 16 @flags
    if ($LASTEXITCODE -ne 0 -or @(Get-ChildItem "$folder/???-*.json").Count -ne 64) { throw "Inspect $folder before resuming" }
}
py -3.14 -B "$p/boss_report.py" $folders --first 130000 --seeds 2048 --out "$st/final.json"
py -3.14 -B -m pytest "$p/test_boss_switch.py" -q
```
