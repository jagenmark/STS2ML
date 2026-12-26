# Investigating the decline in fresh wins

**Result at the first full 1,024-update follow-up.** The [two periods around v20570](../../evidence/decision-win-trend-v21594.json) produced 3,893 wins in 44,343 fresh games (8.78%) before the boundary and 3,256 in 46,642 (6.98%) after it. The change was −1.80 percentage points (95% interval −2.46 to −1.14, resampling blocks of 32 updates). Each side used 25,165,824 decisions including replays. The [manual pause](../../windows-workstation.md#run-settings) came 24 updates after this fixed endpoint. Preserve that endpoint for the original comparison.

**At the paused endpoint.** The [eight-way EMA comparison](schema13-boss-crossover.md#results-on-2048-paired-seeds) on a separate panel found 149 versus 117 wins for v19903 and v21618. Swapping the two boss players while holding all other decisions under one policy gained six wins on one background and lost six on the other. The gap followed the player responsible for everything outside those fights. The [same-menu comparison](schema13-boss-crossover.md#changes-in-expected-choices) found a stronger preference for resting even at matched HP. An intervention is required to measure its contribution to wins.

**Earlier benchmark.** The [seven-policy comparison](schema13-checkpoint-comparison.md#results-at-the-pause) reused both full EMA players from that panel. v18583 beat v21618 by 75 EMA wins and 60 raw wins. The v21618 advantage after Act 1 had reversed by the end of Act 2 for both weight types. Both final raw publications trailed v18583 after accounting for the 14 specified comparisons.

The first study ended at v20569 and excluded seed replay and practice. Adjacent windows overlap across window sizes. The independent next 256 generations through v20825 fell a further 0.72 percentage points (32-generation blocks, 95% interval −1.10 to −0.32). The decline was already present before v20787. Distinguish reaching a room from surviving long enough to act.

The v19903 EMA produced the same outcomes, floors and decision counts in all 192 games on fast14 and fast17. One probability sum differed. With the binding Smith rule fixed, [two raw checkpoint pairs](#frozen-checkpoints) also lost wins on disjoint seed ranges under one host.

The two EMA policies differed in their first choice on 80 of 774 offers. Replacing only the newer player's card-reward choices changed skips from 1,024/2,576 to 788/2,575. Six losses became wins and five wins became losses. The net gain was 0.52 points (paired 95% interval −2.60 to +4.17). This is insufficient to attribute the decline to drafting. Historical commands below show the first 128-seed block. Alternate model order across eight blocks per pair.

## Window sensitivity

The [additional check through the manual pause](schema13-critic-timeline.md) shifted both windows forward 24 updates. The 1,024-update difference remained negative at −1.74 percentage points. Even and odd reporting updates both showed fewer wins in the original comparison.

| Generations per period | Earlier | Later | Change (pp) | 95% interval, blocks of 32 |
|---:|---:|---:|---:|---:|
| 256 | 9.10 % | 7.37 % | −1.74 | −2.85 to −0.60 |
| 512 | 9.38 % | 8.21 % | −1.17 | −2.15 to −0.09 |
| 1 024 | 9.47 % | 8.78 % | −0.69 | −1.29 to −0.09 |

## Fresh runs only

| Updates | Fresh wins / runs | Rate | Floors per fresh run | Decisions per fresh run | Reward per update |
|---|---:|---:|---:|---:|---:|
| v20058–20313 | 1 000 / 10 985 | 9.10 % | 35.13 | 530.6 | 83.61 |
| v20314–20569 | 859 / 11 663 | 7.37 % | 34.02 | 501.0 | 80.06 |
| v20570–20825 | 777 / 11 695 | 6.64 % | 33.36 | 496.1 | 77.30 |
| v20826–21081 | 779 / 11 370 | 6.85 % | 34.07 | 511.7 | 77.35 |
| v21082–21337 | 946 / 11 576 | 8.17 % | 33.87 | 504.1 | 81.82 |
| v21338–21593 | 754 / 12 001 | 6.28 % | 33.46 | 483.5 | 78.51 |

The first 512 updates after the original cutoff produced 1,556 wins in 23,065 fresh games (6.75%). The preceding 512 produced 1,859 wins in 22,648 games (8.21%). The difference was −1.46 percentage points with a 95% interval of −2.27 to −0.74 when resampling 32-update blocks. The last two 256-update periods differed by +0.21 points (−0.44 to +0.87). This is consistent with a lower plateau.

The [next 256 updates](../../evidence/decision-win-trend-v21338.json) recovered 1.32 points (+0.61 to +2.02). About 1.04 points arose in the final transition to victory. The 512-update comparison at this newer cutoff showed +0.51 points (−0.04 to +1.04). It overlaps earlier comparisons. This is evidence against an uninterrupted decline. It is too early to establish a sustained recovery. All intervals here are pointwise.

That recovery did not hold. The following 256 updates lost 1.89 points (−2.61 to −1.20). The last 512 versus the preceding 512 differed by +0.46 points (−0.21 to +1.11). That shorter comparison covers two relatively weak periods after the original cutoff.

Each update includes 24,576 decisions. The last column also includes replay rewards. Component totals plus cap penalties reconciled on every update. Fresh caps numbered 8, 2, 4, 9, 5 and 7. Mean combat entropy was 0.608, 0.632, 0.633, 0.635, 0.625 and 0.628.

## What changed across the full follow-up?

| Transition | v19546–20569 | v20570–21593 | Contribution to change in wins (pp) |
|---|---:|---:|---:|
| Clear Act 1 | 33,554 / 44,343 | 34,573 / 46,642 | −0.16 |
| Clear Act 2 | 22,063 / 33,554 | 22,316 / 34,573 | −0.15 |
| Reach first Act 3 boss | 17,431 / 22,063 | 17,363 / 22,316 | −0.12 |
| Reach second Act 3 boss | 10,661 / 17,431 | 10,167 / 17,363 | −0.34 |
| Win after reaching the final boss | 3,893 / 10,661 | 3,256 / 10,167 | −1.03 |

Equalizing the opening map mix yielded −1.799 points. Fresh step limits were 26 versus 25. Neither explains the fall. The last two transitions account for about 76% of the difference by the decomposition below. A decision made before combat can change the quality of the deck, health or potions available at either boss. Test those paths separately before attributing the decline to combat.

The table below uses the original periods through v20569. Both starting maps also declined in the 512-update follow-up.

## Starting map

| Map | v20058–20313 | v20314–20569 |
|---|---:|---:|
| Overgrowth | 514 / 5 423 | 441 / 5 844 |
| Underdocks | 486 / 5 562 | 418 / 5 819 |

## Stage contributions through v20569

| Stage | Previous 256 | Latest 256 | Win contribution (pp) |
|---|---:|---:|---:|
| Clear Act 1 | 8 468 / 10 985 | 8 813 / 11 663 | −0.16 |
| Clear Act 2 | 5 687 / 8 468 | 5 645 / 8 813 | −0.39 |
| Reach first Act 3 boss | 4 568 / 5 687 | 4 295 / 5 645 | −0.44 |
| Reach second boss | 2 861 / 4 568 | 2 574 / 4 295 | −0.36 |
| Win from there | 1 000 / 2 861 | 859 / 2 574 | −0.38 |

The five conditional rates multiply to the win rate. Contributions average the effect of replacing each rate across all 120 substitution orders. For the 512-update comparison across v20570, −0.43 points show up in reaching the second boss from the first and −0.69 points in winning from there. These are descriptive. A weak deck or depleted resources from earlier acts can affect both transitions.

## Frozen checkpoints

**The later raw policies won 66 fewer games on the same 2,048 seeds.** Both comparisons used frozen code, fast17, tokens7, the same binding Smith rule, unit-temperature sampling and no search. Each checkpoint pair shared seed indices, opening maps and a per-game policy RNG stream. All four policies came from even updates before v20570. These [paired results](../../evidence/decision-matched-raw-v20570.json) show a decline within those snapshots. They cannot establish the strength of the paused EMA or the effect of any training change.

| Raw checkpoints | TIME1129_EVAL indices | Wins, earlier → later | Change (pp) | Paired 95% interval (pp) |
|---|---|---:|---:|---:|
| v20096 → v20352 | 91000–92023 | 111 → 69 | −4.10 | −6.15 to −2.05 |
| v20224 → v20480 | 92024–93047 | 81 → 57 | −2.34 | −4.30 to −0.39 |
| Both pairs | 91000–93047 | 192 → 126 | −3.22 | −4.64 to −1.81 |

Wins fell from 9.38% to 6.15%. Both players won 46 games. Only the earlier player won 146 and only the later player won 80. The paired two-sided exact test gives p = 0.0000134. The difference between the two changes was −1.76 points (−4.59 to +1.17). Each side recorded 2,047 terminal games and one 3,000-decision loss in elite combat. These were v20096 at index 91928 and v20480 at 92561. No host errors entered the comparison.

### How far did the two players get?

| Milestone out of 2,048 | Earlier | Later | Change (pp) | Simultaneous 95% interval (pp) |
|---|---:|---:|---:|---:|
| Clear Act 1 | 1,598 | 1,491 | −5.22 | −8.06 to −2.39 |
| Clear Act 2 | 1,079 | 897 | −8.89 | −11.72 to −6.05 |
| Reach first Act 3 boss | 853 | 695 | −7.71 | −10.55 to −4.88 |
| Reach second Act 3 boss | 538 | 413 | −6.10 | −8.94 to −3.27 |
| Win | 192 | 126 | −3.22 | −6.05 to −0.39 |

The later policy reached a lower milestone on 772 seeds, the same milestone on 764 and a higher one on 512. Among the 146 earlier-only wins, the later player fell short of the double boss 66 times and lost at it 80 times. In the 80 reverse cases the earlier player did so 33 and 47 times. That leaves a net loss of 33 wins in each group. This counts where a game ended. Decisions that caused a loss may have occurred much earlier.

On the 235 seeds where both players could act against the same final enemy, mean opening HP fell from 41.43 to 36.20 and potion count rose from 0.91 to 1.04. Wins fell from 95 to 79. This is a selected subset with different decks and resources. Across all games, HEAL as a share of HEAL and SMITH rose from 7,293/14,728 (49.52%) to 7,599/13,545 (56.10%). The [separate Act 3 experiment](schema13-boss-crossover.md) assigns each late fight independently to EMA v19903 or v21618 and scores both policies on identical menus. It uses fresh seeds outside these raw comparisons.

The [milestone analysis](../../../experiments/silent_online/public_ppo/paired_progress.py) checks the two recorded seed vectors against all six count margins. It [resamples complete paired trajectories](../../evidence/raw-milestones-v20570.json) 20,000 times within checkpoint pairs. The simultaneous intervals use the 95th percentile of the largest absolute centered bootstrap error across the five milestones. All intervals condition on the selected models.

## Matched card offers

| Matched offers | Menus | EMA v19903 skips | EMA v20630 skips |
|---|---:|---:|---:|
| Act 1 | 261 | 23.0 % | 32.9 % |
| Act 2 | 261 | 36.5 % | 42.4 % |
| Act 3 | 252 | 38.7 % | 47.6 % |
| Total | 774 | 32.7 % | 40.9 % |

## Sampled EMA intervention on 192 seeds

| Player | Act 1 clear | Act 2 clear | Reach boss 1 | Reach boss 2 | Wins |
|---|---:|---:|---:|---:|---:|
| EMA v19903 | 145 | 88 | 74 | 51 | 23 |
| EMA v20630 | 140 | 86 | 62 | 38 | 15 |
| EMA v20630 with card choices by v19903 | 140 | 89 | 58 | 36 | 16 |
| EMA v19903 in combat, v20630 outside combat | 145 | 105 | 83 | 48 | 14 |
| EMA v20630 in combat, v19903 outside combat | 147 | 98 | 73 | 47 | 19 |

### What changed when the two players split the game?

The two hybrids made 198,398 decisions. The policy assigned to combat also handled selections during combat. Every menu outside combat with a real choice used the other policy (10,815 and 10,830 decisions). Both players used the same route through the engine, uniform random draw per decision number and binding Smith rule. Their paths through the game could diverge. In a separate four-seed control with identical weights, both hybrids reproduced the control outcomes, decision counts and probability sums.

With the earlier combat policy, replacing the rest of the player increased Act 2 clears from 88 to 105 and reduced wins from 23 to 14. With the later combat policy the same substitution reduced wins from 19 to 15. Averaging the two changes estimates a difference of −3.39 percentage points for decisions outside combat, versus −0.78 points for replacing combat. The direct comparison of these two effects remains uncertain.

| Change from older to newer policy | Difference in wins (pp) | Paired 95% interval |
|---|---:|---:|
| Combat averaged over both non-combat policies | −0.78 | −4.43 to +2.60 |
| Outside combat averaged over both combat policies | −3.39 | −6.51 to −0.52 |
| Outside-combat effect minus combat effect | −2.60 | −7.29 to +2.08 |
| Interaction between policies | +2.60 | −4.17 to +9.38 |

The bootstrap resamples the four results for a seed together. This exploratory comparison reuses the 192 development seeds and two selected EMA checkpoints. It cannot rank the two domains with confidence. The smaller card-reward-only change does not isolate routing, rest, shopping or their interactions with combat. A policy which clears early acts more often can still have trouble at the end.

## Next scheduled evaluation

The [v21293 EMA](../../evidence/decision-smith-menus-v21293.json) won 18/192 games on the same development seeds as [v20630](../../evidence/decision-smith-menus-v20630.json), which won 15. Eleven losses turned into wins and eight wins turned into losses. The paired change was +1.56 percentage points (95% interval −3.12 to +6.25). Both cleared Act 1 in 140 games. The later model cleared Act 2 in 93 games versus 86, reached the first Act 3 boss in 76 versus 62 and reached the last boss in 57 versus 38.

The host changed from fast17 to fast18b. The actor DLL and evaluation settings matched, including committed upgrades. Both evaluations had zero caps. This panel alone cannot establish a recovery or separate weights from host changes.

## Evidence and related work

- [decision-win-trend-v20570.json](../../evidence/decision-win-trend-v20570.json)
- [decision-win-trend-v20826.json](../../evidence/decision-win-trend-v20826.json)
- [decision-win-trend-v21082.json](../../evidence/decision-win-trend-v21082.json)
- [ppo_learner.py](../../../experiments/silent_online/public_ppo/ppo_learner.py)
- [frozen_win_audit.py](../../../experiments/silent_online/public_ppo/frozen_win_audit.py)
- [draft_shift.py](../../../experiments/silent_online/public_ppo/draft_shift.py)
- [draft_trial.py](../../../experiments/silent_online/public_ppo/draft_trial.py)
- [decision-draft-shift-v20630.json](../../evidence/decision-draft-shift-v20630.json)
- [decision-matched-ema-v20630.json](../../evidence/decision-matched-ema-v20630.json)
- [win_trend.py](../../../experiments/silent_online/public_ppo/win_trend.py)
- [decision_panel.py](../../../experiments/silent_online/public_ppo/decision_panel.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/run-trend-v205xx'
$env:OPENBLAS_NUM_THREADS = '1'
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v20570.json" --stop 20570 --dashboard "$lab/screen.json"
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v20826.json" --start 19926 --stop 20826 --widths 256
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v21082.json" --start 19926 --stop 21082 --widths 256 512
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v21338.json" --start 19926 --stop 21338 --widths 256 512
py -3.14 -B "$p/win_trend.py" "$lab/recheck-v21594.json" --stop 21594
py -3.14 -B -m pytest "$p/test_win_trend.py" -q
```

```powershell
$p = 'experiments/silent_online/public_ppo'
$lab = 'artifacts/schema13-pilots/run-trend-v205xx'
$src = 'artifacts/schema13-pilots/matched-v20570-src'
$rt = 'artifacts/public-ppo-schema13-v114-fast17'
$dll = 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll'
$env:OPENBLAS_NUM_THREADS = '1'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_ACTOR_LANES = '2'
$env:PUBLIC_SCHEMA13_FASTWIRE = '1'
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path $rt).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path $dll).Path
$env:PYTHONPATH = (Resolve-Path $src).Path
$env:DOTNET_TieredCompilation = '0'
foreach ($name in 'draft_shift.py','draft_trial.py') {
    if (-not (Test-Path "$lab/$name")) {
        Copy-Item -LiteralPath "$p/$name" -Destination "$lab/$name"
    }
}
py -3.14 -B "$lab/draft_shift.py" "$lab/recheck-draft.json" "$lab/checkpoints"
py -3.14 -B "$lab/draft_trial.py" "$lab/draft-20630" "$lab/checkpoints/v20630.npz" "$lab/checkpoints/v19903.npz" --runtime $rt --dll $dll
if (-not (Test-Path -LiteralPath "$lab/split-program")) {
    New-Item -ItemType Directory -Path "$lab/split-program" | Out-Null
    Copy-Item -LiteralPath "$p/draft_trial.py" -Destination "$lab/split-program/draft_trial.py"
}
py -3.14 -B "$lab/split-program/draft_trial.py" "$lab/mix-20630" "$lab/checkpoints/v19903.npz" "$lab/checkpoints/v20630.npz" --runtime $rt --dll $dll --mix-macro
```

```powershell
py -3.14 -B "$src/decision_panel.py" "$lab/motor-v19903" "$lab/checkpoints/v19903.npz" --runtime $rt --dll $dll --weights ema --first 0 --seeds 192 --block 8 --modes sample
py -3.14 -B "$src/decision_panel.py" "$lab/pair-20096-91000" "$lab/checkpoints/v20096.npz" --runtime $rt --dll $dll --weights raw --first 91000 --seeds 128 --block 16 --modes sample
py -3.14 -B "$p/frozen_win_audit.py" "$lab/recheck-ema.json" "$lab" --per-pair 0 --mixed
py -3.14 -B "$p/frozen_win_audit.py" "$lab/recheck-matched.json" "$lab" --per-pair 1024 --mixed
py -3.14 -B "$p/paired_progress.py" docs/evidence/decision-matched-raw-v20570.json --out "$lab/recheck-milestones.json"
py -3.14 -B -m pytest "$p/test_frozen_win_audit.py" "$p/test_paired_progress.py" -q
```

The original draft-only trial used the copy of `draft_trial.py` from commit `4c0961e`. Its manifest is preserved. The two hybrids used the updated copy with `--mix-macro`. The audits also require the original v19903 reference at `artifacts/schema13-pilots/migration-19926/smith`. The full audit requires all eight blocks per raw checkpoint. Its `stages`, `weights` and `raw` fields form the published raw report. The remaining fields match the existing EMA report. The milestone command uses only committed data. For the full original lab notes, use `git show 27c805f1e846:docs/schema13-win-trend.md`.
