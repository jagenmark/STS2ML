# REG-04 · Did the paused EMA recover in an hour?

This follow-up was chosen after seeing the [REG-02 results](schema13-ppo-strength.md). The [earlier estimate](schema13-checkpoint-comparison.md) used 117 wins in 2,048 games on indices 130000–132047 with fast17 and tokens7. Subtracting that estimate from either hour endpoint would mix the training change with changes in evaluation.

## Result

[Timing and persistence](#timing-and-persistence) · [Ranked explanations](#ranked-explanations) · [Next decision](#next-decision-and-reproduction)

Both frozen hour endpoints improved substantially on the paused EMA. The ordinary continuation gained 354 wins and lost 158 on the same seeds. The alternative gained 360 and lost 145. The [compact evidence](../../evidence/ppo-start-v21618.json) stores stage strings in seed order, from 0 for an Act 1 loss through 5 for a win.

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

For each cap, load the original group configuration and play its complete block with the frozen evaluator. After the ordinary Trace.observe call and before stepping, record the [menu and public state](../../../experiments/silent_online/public_ppo/clip_cap_report.py) for the target seed in Act 3 elite combat. Preserve all original RNG draws. Save seed index, arm, source block SHA-256, replayed rows and trace in the local cap-replay directory. Add `--with-caps` to the command below to check exact row equality and produce the compact summaries.

## Matched comparison

Run the saved v21618 EMA on all 4,096 TIME1129_EVAL indices 8347000–8351095 with the original REG-02 evaluator, fast18b and trial8. Keep binding Smith, unit-temperature sampling in both domains, two lanes, 16 games per block and no search. Use up to eight CPU workers, no learner, no GPU and the existing 10 GiB disk reserve. Stop on changed inputs, a pause guard failure or insufficient resources. Use only a complete panel with matching opening acts. Treat a 3,000-decision cap as a loss.

Compare A against the start to assess ordinary continuation. Use B against the start as a second descriptive contrast. Count a gain only when the paired interval lies above zero. Otherwise leave recovery unresolved unless the interval is wholly negative. The two comparisons share the same starting games. Intervals are pointwise percentile estimates from 20,000 paired seed draws with RNG seed 17664. They measure evaluation uncertainty conditional on these players. There is only one training trajectory per objective.

The original A versus B decision stands. Neither contrast authorizes adoption or a restart.

## Verification

The [reader](../../../experiments/silent_online/public_ppo/clip_start_report.py) verifies the start against the pinned source checkpoint, matches the evaluator and binary hashes, checks all manifests and blocks, and recomputes the original comparison. The private lab keeps the initial weights under `selected-start` and the new receipts under `start-eval/start-{first}` with the same grouping as the existing `eval` directory. From the repository root with the local lab present, run

```powershell
py -3.14 -B experiments/silent_online/public_ppo/clip_start_report.py artifacts/clip-reference-v21618/strength1 docs/evidence/ppo-strength-v21618.json
```

## Offline timing protocol

This retrospective follow-up was specified after seeing the frozen endpoints and the earlier decline. Can ordinary continuation recover for long enough to make it the first strategy to check again? Use the last 256 main updates as baseline, five consecutive 128-update windows in each arm and a separate short remainder through the fixed time limit. Exclude both replay types and drain publications. Count fresh caps as losses. Report by update of completion. Resample whole 32-update blocks for pointwise 95% intervals. Use the first full window with a positive lower bound that holds through the last full window to locate a rise at this resolution. Require at least the last two such windows in each arm to favor checking ordinary continuation first. Otherwise leave persistence open and prioritize checkpoint selection. The remainder is descriptive. These comparisons cannot date an EMA change or promote a player.

Check earlier main history, seed overlap, changed starting conditions, transitions, policy lag and raw versus EMA choices on saved menus. Use one low-priority CPU thread and small summaries only. Stop the affected comparison on missing, inconsistent or mismatched receipts. No games, training, GPU work or changes to main. The [original comparison](schema13-ppo-strength.md) stands regardless of the result.

## Timing and persistence

**Keep ordinary PPO as the recovery control.** The offline criterion passed in both arms. Improvement over the weak pre-pause period was visible in the first 128 updates (about 12 minutes). Against the longer 1,024-update baseline, both intervals first excluded zero in the **second** window (about 23 minutes). The two arms then spent three complete windows near 10–11%. The short tails were weaker, especially in A. We have no evidence past the hour.

These are completions under **changing raw actors**. A game can span updates. [REG-05](schema13-ema-v22016.md) subsequently measured 472 wins on the same panel for the frozen A v22016 EMA. The gain was visible by update 398. Its exact onset and persistence after the hour remain unknown.

| Completion updates, inclusive | Minute at end, A / B | Fresh wins / games A | A rate | A change, 95% interval (pp) | Fresh wins / games B | B rate | B change, 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Main 21362–21617 | 0 | 733 / 11,952 | 6.13% | Reference | Same | 6.13% | Reference |
| 21618–21745 | 11.7 / 11.7 | 411 / 5,783 | 7.11% | +0.97 [0.26, 1.71] | 427 / 5,591 | 7.64% | +1.50 [0.41, 2.56] |
| 21746–21873 | 23.0 / 23.0 | 456 / 5,548 | 8.22% | +2.09 [1.39, 2.87] | 567 / 5,530 | 10.25% | +4.12 [3.24, 4.93] |
| 21874–22001 | 34.3 / 34.4 | 600 / 5,612 | 10.69% | +4.56 [3.51, 5.66] | 601 / 5,498 | 10.93% | +4.80 [3.94, 5.74] |
| 22002–22129 | 45.6 / 45.8 | 595 / 5,577 | 10.67% | +4.54 [3.21, 5.72] | 560 / 5,417 | 10.34% | +4.20 [3.52, 4.92] |
| 22130–22257 | 56.9 / 57.2 | 561 / 5,606 | 10.01% | +3.87 [3.03, 4.76] | 552 / 5,519 | 10.00% | +3.87 [2.97, 4.77] |
| 22258–22292 A, through 22289 B | 60.0 / 60.0 | 139 / 1,569 | 8.86% | Short tail | 132 / 1,344 | 9.82% | Short tail |

The [timing rule](#offline-timing-protocol) preceded this log analysis. The [compact results](../../evidence/ppo-recovery-v21618.json) include every 32-update block used for the primary intervals. Resample blocks independently within each period, keeping game counts, with 20,000 draws and seed 20570. Only four blocks inform each private interval. Using 16 or 64 updates per block also gave a positive lower bound in all five windows. The estimates share a baseline, serial dependence can exceed a block, and scanning windows gives no simultaneous guarantee or exact change point.

**Selection matters.** The reference was the weakest of eight successive 256-update main windows aligned to the pause. Their rates were 10.04%, 8.64%, 8.89%, 7.31%, 6.68%, 6.99%, 8.01% and 6.13%. The last 32 updates alone gave 70/1,462 (4.79%). The [previous rebound](schema13-win-trend.md#fresh-runs-only) faded. This alignment differs by 24 updates from the original REG-01 comparison.

As sensitivity checks, compare the first window with the final 1,024 main updates (3,240/46,623, 6.95%). The differences were +0.16 points [−0.40, +0.73] and +0.69 [−0.31, +1.64]. The next window gave +1.27 [0.73, 1.91] and +3.30 [2.54, 3.95]. Pooling windows three through five gives **1,756/16,795 (10.46%) in A and 1,713/16,434 (10.42%) in B**. Even against the preceding, stronger 1,024 main updates (8.69%), those late differences were +1.77 [0.95, 2.56] and +1.73 [1.01, 2.45]. This last comparison spans historical protocol changes. It cannot establish superiority over a frozen older benchmark.

## What changed in play

### Ranked explanations

1. **Earlier preparation and survival, with more upgrading as the clearest common behavior.** Both players reached the final floor more often and arrived with more HP on shared seeds. They chose SMITH more often even when scored on identical inputs. The change could reflect a broader shift in strategy. No isolated action was tested for win impact.
2. **Better conversion among survivors.** Both gained additional wins on seeds where both reached the final boss. Starting resources changed even within that group. The gains do not isolate final-boss combat skill. The [older boss swap](schema13-boss-crossover.md#swapping-combat-policies) studied different weights.
3. **Rebound from a weak checkpoint and common training conditions.** Baseline selection makes the early rise look larger. Shared training seeds, a restart and private actor implementation could contribute. No uninterrupted control separates them. The longer baselines and fixed evaluation seeds make a purely selected endpoint or opening-map explanation less plausible.
4. **Little evidence for a necessary clipping change, replay quota change or common reduction in card skips.** A recovered under the original objective. The clipping comparison remains inconclusive, replay shares stayed close and skip preferences diverged.

### Rest sites and card offers

| Policy | Mean SMITH probability, raw / EMA | Act 2 at ⅔ to <90% HP, EMA | Below ⅓ HP, EMA | Mean skip on early offers, EMA |
|---|---:|---:|---:|---:|
| v18583 | 65.7 / 64.9% | 93.8% | 3.4% | 35.0% |
| v19903 | 61.3 / 59.5% | 89.8% | 1.4% | 35.7% |
| v21293 | 63.3 / 63.4% | 89.7% | 2.0% | 42.8% |
| v21618 | 45.3 / 47.8% | 59.3% | 0.5% | 40.5% |
| A v22016 | 64.2 / 64.7% | 93.9% | 3.1% | 42.8% |
| B v22016 | 62.2 / 61.1% | 89.0% | 2.8% | 42.7% |
| A v22293 | 70.9 / 67.3% | 93.9% | 2.8% | 38.1% |
| B v22290 | 67.9 / 66.0% | 91.3% | 3.9% | 45.8% |

At the only intermediate private checkpoint, v22016 (+398 updates, about 35½ minutes), the preference shift was already visible. Relative to the paused EMA, SMITH rose **16.91 points in A and 13.26 in B** there. The final differences were +19.50 [17.43, 21.57] and +18.18 [16.11, 20.24]. They were positive for 92 and 91 of 93 seeds and for each of the five source checkpoints. Resample whole seeds 20,000 times with seed 21618, weighting each menu once. These intervals describe the selected positions only. The earlier high preference at v21293 followed by another fall is a reason to check persistence.

The [menu reader](../../../experiments/silent_online/public_ppo/clip_recovery_menus.py) uses the first buffered macro decision per floor of fresh games still open at main v20630, v21293, v21376, v21504 and v21618. This overrepresents longer games. The [buffer](../../../experiments/silent_online/public_ppo/schema12_aux.py) keeps the encoded board and first action. Require byte-identical ordered options for enabled HEAL and SMITH and the same first action. Reconstruct the two candidates and position offsets from the pinned public archive. All ten full rest inputs reproduced both action documents, priors, act and HP fraction. Ten nonmatching menus were excluded. The resulting probabilities measure preference on fixed inputs. The buffer does not identify which action the actor sampled.

The fixed panel has 454 menus (303, 120 and 31 by act). The [Act 2 band](schema13-boss-crossover.md#identical-legal-menus-by-act-and-arrival-health) has only 39 menus from 22 seeds. The low-HP control across acts has 49 from 31. The last column uses [49 separate ARCH-08 offers](schema13-strategy-history.md) in Acts 1–2. The two oldest policies predate binding Smith. The private pair shared the same binding rule as the pause.

The actual share of SMITH among HEAL and SMITH selections was 11,588/29,154 (39.75%) at the start, 15,665/29,499 (53.10%) in A and 15,814/30,190 (52.38%) in B. Even on the selected seeds ending at the same milestone the shares rose from 41.5% to 54.5% and 40.7% to 53.1%. These action counts include changing offers and are distinct from the fixed-menu probabilities.

### Where the extra wins came from

| Transition | Frozen A vs start (pp) | Frozen B vs start (pp) | Late raw A vs main (pp) | Late raw B vs main (pp) |
|---|---:|---:|---:|---:|
| Clear Act 1 | −0.30 | +0.01 | +0.19 | +0.32 |
| Clear Act 2 | +0.80 | +0.97 | +0.73 | +0.74 |
| Reach Act 3 boss 1 | +0.84 | +0.93 | +0.53 | +0.52 |
| Reach boss 2 | +1.02 | +1.14 | +0.57 | +0.67 |
| Win given boss 2 reached | +2.41 | +2.20 | +2.30 | +2.03 |

Average the change in the product of the five conversion rates over all 120 substitution orders, as in [REG-01](../../../experiments/silent_online/public_ppo/win_trend.py). Late means the three full windows starting at v21874. The last two transitions account for roughly two thirds of the frozen gain. Conditional conversion rose from 29.4% to 39.4% and 38.1%. These are aggregate contributions with changing survivor populations.

**Pairing by seed answers a different question.** A gained 238 wins where only A reached the final floor and lost 103 where only the start did. That gives +135 of +196 net wins. On 461 shared arrivals it gained 116 and lost 55 (+61). For B the corresponding counts were 236−83 (+153 of +215) and 124−62 (+62 on 500 shared arrivals). The majority of the net gain came from different sets of seeds reaching that floor.

Resource receipts require an observed combat choice. Final-floor reach exceeded such observations by 9, 6 and 3 games respectively. Among pairs with a choice, enemies matched on every shared arrival. Mean HP changes at the Act 1 boss, Act 2 boss, Act 3 first boss and last boss were −8.5, −5.8, +1.1 and +3.6 in A and −8.2, −4.2, +2.0 and +6.9 in B. There were 455 and 497 paired final observations. Potions there moved in opposite directions (+0.25 and −0.13). Equal seeds and enemies do not fix deck, relics or prior damage.

## Checks on the starting conditions

- **Eligibility and lag.** Rechecked the [fixed clock, training and evaluation receipts](../../../experiments/silent_online/public_ppo/clip_strength_report.py). Both arms copied the same learner, optimizer, RNG and open games. Rollout v used raw v−1 and published v+1. The first two rollouts used v21617 and v21618. The first private weights could affect play at update 21620. Only the private runs used the shared trial8 actor panels during training. EMA decay 0.999 applies per optimizer step, 48 per update (about 14.4 updates per half-life). Mean SMITH at v21617 was 53.7% raw versus 45.3% one publication later. The corresponding EMA values were 47.7% and 47.8%. Both adjacent raw publications at each private endpoint exceeded 65%. The EMA values at each endpoint and its predecessor differed by less than 0.2 points. No private raw policy had a frozen win panel.
- **Carryover and truncation.** Rebuilt each lane clock from saved ordinals, open episode lengths and every subsequent receipt. Decision totals by source matched every update of the final main segment and both private segments. Main carried 23 fresh games and one seed replay. Assigning games by start gives 730/11,928 completed plus 23 pending at the pause (6.11–6.30% over all possible outcomes). Restricting the first private window to games started from update 21620 gives 408/5,692 and 425/5,499. The primary full hours include 11 and 19 fresh cap losses. The two excluded drain updates per arm contained another 88 and 87 fresh completions.
- **Training seeds.** All 28,899 fresh B seeds appeared in A. A alone had 796 more, with 66 wins. No fresh overlap with the audited main history from v19374. Common seeds finished a median seven updates apart, up to 30. Even restricting each window to seeds completed there by both arms gives 564/5,236 versus 572/5,236 in window three and 510/5,033 versus 497/5,033 in window five. This subset itself depends on game length. The two paths are dependent.
- **Replay.** The private copies kept the 8,192-entry seed history. This qualifies the [original plan](schema13-ppo-strength.md#training) to copy replay pools. The [segment code](../../../experiments/silent_online/public_ppo/ppo_timed.py) creates a new shared encounter pool on each start. In-flight lane candidates can still feed it. No private replay draw fell back to fresh. One such fallback began at v21359 on main, before the baseline, consistent with the [logged rejection](ppo-closeout-v21618.md). Of 4,205 common encounter replay slots just 20 shared a source seed. For seed replay it was 5 of 1,786. Even a matching source need not give the same encounter. Encounter and seed replay took 1.18% and 6.75% of decisions before the pause, 1.15% and 6.44% in A, 1.12% and 6.36% in B. Both were excluded from fresh wins.
- **Restarts and selection.** Across six earlier segment starts with 128 updates available on either side under binding Smith, fresh rates changed by −1.40 to +0.29 points. Windows overlap and runtime conditions differ. Both arms used fast18b, as did the last main segment with tokens7. First rollout combat counts already differed (20,629 and 20,678) under identical actor weights. There is no estimate of what uninterrupted main would have done. Late gains survived even and odd reporting updates and equal map weighting (+4.32 and +4.29 points). The matched frozen gains were positive on both opening maps and every quarter of the separate evaluation panel.

## Next decision and reproduction

**Prioritize an independent ordinary-PPO replication.** The [original follow-up rule](schema13-ema-v22016.md#decision-before-evaluation) favored replication over checkpoint selection if the paired lower bound for A v22016 versus the start exceeded zero. [REG-05](schema13-ema-v22016.md) found +5.42 points [+4.32, +6.49] on all 4,096 seeds. Use a new training seed and fixed intermediate and final evaluations on fresh matched seeds if separately approved. Keep v18583 as the historical benchmark. [REG-06](schema13-campfire-swap.md#result) subsequently measured +1.05 points when the paused player used A v22293's rest-site menus on these seeds. Check the transfer on fresh seeds and use [paired continuations](counterfactual.md) to isolate individual choices before considering any reward or policy intervention. No run, promotion or alert change is authorized.

From the repository root on the original workstation, use CPython 3.14 and NumPy with the [ARCH-08 prerequisites](schema13-strategy.md#reproduce), the pinned v16916 public trajectory fixture, main logs and [saved checkpoints](../../evidence/resume-audit-v21618.json), and the original private lab. The [reader](../../../experiments/silent_online/public_ppo/clip_recovery.py) sets low priority and one numerical thread. It prints JSON or accepts a new file via `--out`. No host or learner is needed.

```powershell
$p = 'experiments/silent_online/public_ppo'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
py -3.14 -B "$p/clip_recovery.py"
py -3.14 -B -m pytest "$p/test_clip_recovery.py" -q -p no:cacheprovider
```

The [tests](../../../experiments/silent_online/public_ppo/test_clip_recovery.py) reproduce the primary intervals and check the paired accounting using only committed summaries. In the JSON, stage vectors include all starts first. Block and map pairs are games then wins. Final entry triples are seeds, gains and losses. SMITH pairs are selections and the combined HEAL plus SMITH count. The menu columns give probabilities. Values are rounded to six decimal places.
