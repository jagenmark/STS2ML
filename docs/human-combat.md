# Human combat studies

## Late decks and decision audit, 15 December 2026

HUM-01. Read v0.114.0.joint.jsonl in export order, skip the seven run IDs in the matching report's quarantine array and retain the first act 3 elite or boss record per run. Of 97 distinct runs, 37 contained Blade Dance, 37 Accuracy, 33 Calculated Gamble, 29 Acrobatics, 25 Tools of the Trade, 18 Well-Laid Plans, 18 Reflex and 14 Tactician. Count each card ID once per deck. These are surviving human decks, without player strength labels or exact late replay validation. They preserve synergies. Do not equate prevalence with pick rate.

HUM-02. In v11264 greedy, card rewards included 0/40 Well-Laid Plans, 1/35 Tools of the Trade, 0/75 Acrobatics, 0/88 Accuracy and 6/228 Blade Dance. In the 192 route receipts join each visit step to menus by menu index. Restrict to a remove selection immediately after buying remove_card. Of 31 purchases, 14 included a removable curse ID from the evaluation's curse list. Nine of these removed Strike, two Outbreak, one each Defend, Snakebite and Mighty Weapon. None removed a curse. Raw menu counts also include event subdecisions and are not a shop denominator. No transfer or training claim.

HUM-03. Notes commit 06c4162 marks search at the first differing decision. Among six completed attempts, five had a v10176 1x trace. Four of those diverged without recorded search at the differing step. This sample cannot identify the cause of the final HP gap. Only completed attempts expose privileged lines. Use the private campaign-v1/solver-v104/verified-{world}-00.json receipt after external host verification. Check integrity, world index, opening and shared prefix. The UI presents private lines separately across EMA versions. Synthetic receipt tests passed, live solver parity is pending.


## Continuation heads, 15 December 2026

Omarchy saved both public v9728 heads at 2,000 starts from 1,733 games. Recovered validation scores matched exactly. Linear ranked 66/129 pairs correctly (Brier 0.07940) and MLP 69/129 (0.07965). The 309 validation games contributed 6,982 of 39,754 examples. The composition changed between milestones. The small MLP ranked more pairs correctly but had slightly higher Brier error. Neither result establishes a search benefit.

The Omarchy laptop branch (22f8bb0, 39256f1) contains the private release workflow and paired queue. It preserves the actor, normalization and best epoch of each head. Only public continuation inputs enter the predictors. Development metrics must reproduce after reload. The six-game pilot feeds a 100-game, 200-world comparison against greedy and terminal search at 160 and 400 steps. A separate training-only sample compares uncertainty with a random eligible decision. Continue ordinary collection after the report. The main learner is unchanged.

The lab shows direction during Surrounded, mirrors the character, and identifies rear attacks. Intent numbers already include the modifier. The two crab fights are covered in offline control tests. In a verified replay at 70 starting HP, a human reached turn seven while both v10176 baseline runs ended on turn five. Before the final action the human faced 133 and 21 remaining HP on the two enemies. Greedy faced 135 and 66, sampled 154 and 75. These observations describe one attempt, not a population or a forced win.

## Versioned references, 2026-12-15

The lab now groups results by played EMA. All 16 index-zero starts have greedy and sampled v10176 references. Decimillipede also has paired 1x and 4x search receipts.

The latest imported release is the default for each opening. Switching versions keeps the human attempt fixed. Do not mix in older search outcomes or infer general performance from one world. The paired full-run evaluation is a separate dataset.

The v10176 transfer to Omarchy included 391 checksum-verified files. Its 389,283,840-decision EMA has 74 additional public vocabulary entries. All earlier indexes match. The route and rest projection returns immediately on combat decisions. Load the complete expanded public actor with its original embedding dimensions, retain the combat encoder and check native scores against Torch at every opening. This compatibility result is restricted to combat. Keep the v9728 value study pinned.

Run [the v10176 receipt script](../scripts/omarchy_lab_v10176.py) from the Omarchy project root with its CPU Python environment, the local public snapshot and campaign modules. It uses the exclusive worker lock and existing power and thermal checks. Completed arms are resumable. Copy validated index-zero receipts and inputs as a separate private arms directory. Transfers are manual. The lab checks the input pin, bundle, world, opening and receipt digest before comparison.

2026-12-15 · At 1,000 starts from 733 games, grouped development validation gave Brier 0.0769 for linear and 0.0720 for MLP, with 35 and 37 correct rankings respectively among 65 informative pairs. These are validation metrics, not search outcomes or deployed weights. The lab supports card-to-enemy targeting, image galleries and relic counters. Hover or tap for details.

Update, 2026-12-15. The [full export](human-decks.md) supersedes the initial prefix counts below. The lab now supports touch and private folder uploads on Helmer. Away collection on Omarchy reached 711 starts from 444 games in the first 1,000-start stage, with later stages conditional on resource and validation checks. No human rows have been used for policy updates.

Offline only. No changes to main, live selection, seed replay or evaluation. Helmer uses lightweight CPU checks. Omarchy uses the GUI Away profile for heavy work, one batch at a time with pause and stop controls. Run the value learning curve before the search pilot. Stop on resource conflict, replay divergence or information leakage.

- HUM-01. Use Silent A10 histories including losses. Select players by previous results, split by player or game, keep patches separate and preserve card combinations. Reproduce the baseline by filtering data/v0.111.0/silent-a10/sts2-fun-runs.jsonl.gz on win and checking players[0].deck IDs for CARD.WELL_LAID_PLANS and CARD.TOOLS_OF_THE_TRADE. Final decks are descriptive only. Group the [prefix exports](human-decks.md) by act and room, filtering elite and boss. Acts 2 and 3 include 28 such rows from 16 runs on v0.114 and 58 from 23 runs on v0.115. None are proven simulator starts.
- HUM-02. Exchange human-deck-v1 JSONL with pseudonymous run_id, patch, act, floor, deck (id and upgrades per copy), relics, potions, hp, max_hp, verified and issues. Keep uncertain reconstructions out of training. A snapshot alone is not a simulator save. Require legal compatible starts and replay parity. Compare ordinary training with intact decks without mutations or extra weighting. Require improvement on held-out fights and check natural picks per offer, fresh macro volume and full-game outcomes before adoption.
- HUM-03. Record first attempts separately from retries. Expose only player-visible information. Hide model suggestions until completion. Compare actions only at matched states. Keep demonstrations separate from RL.
- HUM-04. Separate human and policy cohorts. Measure paired survival, HP and potions on joint survival and simulated steps. Track sampled, greedy and search outcomes. A rescue suggests tactical headroom. Failure may reflect shared policy bias. Investigate earlier preparation separately before proposing seed replay. Defer Bayesian tuning of breadth, depth, timing and budget until a useful search signal survives held-out testing.

Omarchy v9728 handoff, 2026-12-15. The 59,762 states came from 500 starts in 233 games. On 64 calibration games the head ranked 20 of 30 decisive pairs correctly versus 22 for linear scoring. The separate 200-world panel gave one extra survival versus terminal search at 15.6% more elapsed time. Compare nested fractions of training games on fixed calibration data before extending collection. Keep the final test panel out of tuning and use new games for confirmation.
