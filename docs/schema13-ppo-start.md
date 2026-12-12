# REG-04 · Did the paused EMA recover in an hour?

This follow-up was chosen after seeing the [REG-02 results](schema13-ppo-strength.md). The [earlier estimate](schema13-checkpoint-comparison.md) used 117 wins in 2,048 games on indices 130000–132047 with fast17 and tokens7. Subtracting that estimate from either hour endpoint would mix the training change with changes in evaluation.

## Result

Both frozen hour endpoints improved substantially on the paused EMA. The ordinary continuation gained 354 wins and lost 158 on the same seeds. The alternative gained 360 and lost 145. The [compact evidence](evidence/ppo-start-v21618.json) stores stage strings in seed order, from 0 for an Act 1 loss through 5 for a win.

| EMA | Act 1 cleared | Act 2 cleared | Act 3 boss 1 reached | Boss 2 reached | Wins | Win rate | Change from start in percentage points (95%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start v21618 | 3,185 | 2,024 | 1,520 | 851 | 250 | 6.10% | — |
| A v22293 | 3,074 | 2,152 | 1,789 | 1,133 | 446 | 10.89% | +4.79 [+3.71, +5.86] |
| B v22290 | 3,189 | 2,271 | 1,904 | 1,219 | 465 | 11.35% | +5.25 [+4.17, +6.32] |

A cleared Act 1 on 111 fewer seeds yet reached the second Act 3 boss on 282 more. Its advantage appeared later in the run. The population reaching each boss also changed, so these counts cannot isolate boss combat skill. The observed recovery does not explain the earlier decline or establish how long the improvement lasts. B minus A remained +0.46 points [−0.68, +1.64]. Retain ordinary PPO.

## Five capped games

Only B hit the decision limit. Replaying all five original 16-game blocks reproduced all 80 game receipts exactly. Each final floor began with Flail Knight, Magi Knight and Spectral Knight. Only Spectral Knight remained at the cap.

| Index | Final elite decisions | Final enemy HP | Player HP across last 200 decisions |
|---|---:|---:|---:|
| 8347056 | 2,445 | 3 | 23 |
| 8347379 | 2,360 | 37 | 45 |
| 8348222 | 2,295 | 2 | 46 |
| 8350483 | 2,382 | 39 | 5 |
| 8350721 | 2,351 | 3 | 57 |

The last 200 decisions in each game offered no attack card. Enemy HP stayed constant in four games and fell from 4 to 3 in the fifth. The menus still offered potions in three games. An earlier choice or passive effect could matter. These traces cannot prove the fights were unwinnable or attribute the stalls to the clipping change. Even converting all five losses into wins would add only 0.12 percentage points to B. The [follow-up branches](schema13-combat-stall.md#losing-the-last-attack-against-spectral-knight) verified three missed combat wins.

For each cap, load the original group configuration and play its complete block with the frozen evaluator. After the ordinary Trace.observe call and before stepping, record the [menu and public state](../experiments/silent_online/public_ppo/clip_cap_report.py) for the target seed in Act 3 elite combat. Preserve all original RNG draws. Save seed index, arm, source block SHA-256, replayed rows and trace in the local cap-replay directory. Add `--with-caps` to the command below to check exact row equality and produce the compact summaries.

## Matched comparison

Run the saved v21618 EMA on all 4,096 TIME1129_EVAL indices 8347000–8351095 with the original REG-02 evaluator, fast18b and trial8. Keep binding Smith, unit-temperature sampling in both domains, two lanes, 16 games per block and no search. Use up to eight CPU workers, no learner, no GPU and the existing 10 GiB disk reserve. Stop on changed inputs, a pause guard failure or insufficient resources. Use only a complete panel with matching opening acts. Treat a 3,000-decision cap as a loss.

Compare A against the start to assess ordinary continuation. Use B against the start as a second descriptive contrast. Count a gain only when the paired interval lies above zero. Otherwise leave recovery unresolved unless the interval is wholly negative. The two comparisons share the same starting games. Intervals are pointwise percentile estimates from 20,000 paired seed draws with RNG seed 17664. They measure evaluation uncertainty conditional on these players. There is only one training trajectory per objective.

The original A versus B decision stands. Neither contrast authorizes adoption or a restart.

## Verification

The [reader](../experiments/silent_online/public_ppo/clip_start_report.py) verifies the start against the pinned source checkpoint, matches the evaluator and binary hashes, checks all manifests and blocks, and recomputes the original comparison. The private lab keeps the initial weights under `selected-start` and the new receipts under `start-eval/start-{first}` with the same grouping as the existing `eval` directory. From the repository root with the local lab present, run

```powershell
py -3.14 -B experiments/silent_online/public_ppo/clip_start_report.py artifacts/clip-reference-v21618/strength1 docs/evidence/ppo-strength-v21618.json
```

## Offline timing protocol

This retrospective follow-up was specified after seeing the frozen endpoints and the earlier decline. Can ordinary continuation recover for long enough to make it the first strategy to check again? Use the last 256 main updates as baseline, five consecutive 128-update windows in each arm and a separate short remainder through the fixed time limit. Exclude both replay types and drain publications. Count fresh caps as losses. Report by update of completion. Resample whole 32-update blocks for pointwise 95% intervals. Use the first full window with a positive lower bound that holds through the last full window to locate a rise at this resolution. Require at least the last two such windows in each arm to favor checking ordinary continuation first. Otherwise leave persistence open and prioritize checkpoint selection. The remainder is descriptive. These comparisons cannot date an EMA change or promote a player.

Check earlier main history, seed overlap, changed starting conditions, transitions, policy lag and raw versus EMA choices on saved menus. Use one low-priority CPU thread and small summaries only. Stop the affected comparison on missing, inconsistent or mismatched receipts. No games, training, GPU work or changes to main. The [original comparison](schema13-ppo-strength.md) stands regardless of the result.
