# AUX-01 · How many decisions receive outcome labels?

**Keep the live loss unchanged.** On three frozen fresh panels, 24.7–27.1% of decisions in completed games still lacked a win and remaining-floor target after delayed labeling. The gap was largest early in winning games. The samples are small and later than the [decline in fresh wins](schema13-win-trend.md). They identify a selection effect worth checking, without establishing a change in play or a cause of the decline.

[Counts by act, domain and outcome](../../evidence/aux-coverage-v21292.json) · [Reconstruction](../../../experiments/silent_online/public_ppo/aux_coverage.py) · [Frozen diagnostics](../../../experiments/silent_online/public_ppo/aux_gradients.py) · [Operating settings and pause](../../windows-workstation.md#run-settings)

## What was observed

The private [REG-02 captures](schema13-critic-stability.md#what-survives-into-a-training-target) contain two continuous fresh lanes, twelve 1,024-decision blocks per lane, with one additional block used to obtain returns. Each panel stores 24,576 decisions. The first two share 47 seeds. The third uses a different seed prefix. There are 104 distinct seeds across 151 trajectories. Report panels separately. Rows within one game and outcomes on shared seeds are dependent. These captures omit practice and seed replay and use a fixed behavior policy across blocks.

The arrays contain terminal flags, cuts, episode steps, combat flags, rewards and undiscounted inclusive returns. They omit the auxiliary masks, room context and raw floor counters. Every panel passed the published manifest and archive hashes, seed continuity, horizon cuts, combat successors and return recursion. No stored step hit the limit. The only terminal rewards were zero, a single floor increment or a win.

Reproducing the [previous v21292 actor sample](../../evidence/critic-step-v21293.json) matched the hashes of actions, combat flags and old log probabilities on 1,024 decisions. Observed and reconstructed direct counts both gave 742 floor labels, 935 next-boss labels and 742 win labels.

### Actor validation at v21292

The [REG-02 actor export](../../evidence/aux-counts-v21292.json) matched the frozen reconstruction in **all 12 blocks**, including each domain's row count, each of the three known-label counts, positive win labels, delayed rows and caps. The export observes the same trajectories during replay. It adds no independent games. Aggregate agreement cannot establish individual row identity or directly validate the act and outcome splits.

| Emitted rows | Rows | Floors known | Next boss known | Win known | Positive win labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combat | 20,869 | 14,681 | 18,922 | 14,681 | 742 |
| Macro | 3,707 | 2,508 | 3,260 | 2,508 | 129 |
| Delayed macro | 487 | 487 | 167 | 487 | 42 |

Across all 24,576 original decisions, 17,189 had direct win and floor labels (69.94%). The 487 delayed labels raised coverage to **17,676/24,576 (71.92%)** by block 12. They refer to earlier decisions, so the denominator stays fixed. Of those labels, 913 were positive. Next-boss coverage reached 22,349/24,576 (90.94%). Only 167 delayed rows needed a next-boss label.

The two open trajectories were at steps 251 and 89. Excluding their 340 rows gives the completed-game estimate below, 17,676/24,236 (72.93%). The 21 projected later labels for these trajectories remain outside the observed counts. The [REG-02 optimizer test](schema13-critic-update.md) excluded the delayed rows from fitting.

## Reconstructed eligibility

The unit is the original decision, counted once per target. A direct hit means the target was knowable inside that decision's block. A delayed hit counts only an earlier decision whose missing target was supplied later. A decision may have an immediate boss label and a delayed win label. The [actor logic](../../../experiments/silent_online/public_ppo/schema12_aux.py) still uses the row for PPO when a particular auxiliary target is unknown.

| Behavior | Games ended in panel (wins) | Decisions in those games | Direct win and floor | Added later | Covered | Missing | Next boss covered, proxy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v21119 | 49 (7) | 24,145 | 17,722 | 448 | 75.25% | 5,975 | 89.87% |
| v21160 | 45 (6) | 24,392 | 17,696 | 474 | 74.49% | 6,222 | 89.45% |
| v21292 | 51 (2) | 24,236 | 17,189 | 487 | 72.93% | 6,560 | 92.21% |

Each panel ends with two unfinished trajectories. They account for 431, 184 and 340 additional decisions respectively. We excluded them from the table. [The collector](../../../experiments/silent_online/public_ppo/critic_targets.py) followed each game through an end by block 13. The longest unfinished prefix was 363 steps, so no such game could reach the 3,000-step limit within that block. All six full returns imply losses under the checked reward schedule. No stored decision in these tails had a direct win label. There were 34, 16 and 21 pending macro decisions eligible for later backfill. Counting those **projected** additions gives 74.07%, 74.00% and 72.01% coverage of all 24,576 decisions per panel. No block 13 decision enters a denominator.

### Where losses of supervision occur

The percentages below include delayed labels for completed games. Combat has no delayed path. Macro gains 12.0–13.3 percentage points from the buffer. A winning decision here means a decision in a game that eventually won.

| Behavior | Combat | Macro | Winning decisions | Losing decisions | Act 1 wins / losses | Act 2 overall | Act 3 overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v21119 | 73.55% | 84.52% | 63.60% | 78.24% | 28.86% / 69.18% | 76.66% | 97.73% |
| v21160 | 73.08% | 82.34% | 79.18% | 73.42% | 53.91% / 67.87% | 74.74% | 88.97% |
| v21292 | 71.33% | 81.94% | 64.43% | 73.46% | 54.09% / 65.82% | 74.48% | 87.88% |

For example, 1,646 of 11,187 Act 1 decisions at v21119 came from winning games (14.71%). Among the labeled Act 1 decisions, only 475 of 7,075 did (6.71%). This is a difference in the population receiving supervision. It does not measure calibration conditional on identical states or the effect on the policy.

**Sensitivity to the boundary.** For a completed trajectory with `d` subsequent decisions before and including its terminal action, the current row has direct coverage probability `max(0, 1 - d/1024)` under a uniformly shifted block grid. The terminal row has `d = 0`. The first macro decision per floor has coverage one after backfill under every shift. We checked the buffer limit and that the reconstructed first-per-floor rule matches the production buffer at actual cuts. Linearity gives exact expected counts for fixed complete trajectories, without resampling or changing any action.

| Behavior | Winning / losing coverage averaged over grid positions | Act 1 winning / losing coverage averaged over grid positions |
| --- | ---: | ---: |
| v21119 | 67.87% / 74.16% | 46.76% / 67.70% |
| v21160 | 64.85% / 72.25% | 41.35% / 63.21% |
| v21292 | 68.17% / 72.29% | 45.56% / 64.77% |

The overall direction reverses at the actual v21160 cuts. This limits conclusions from a single batch. With shifted boundaries, winning Act 1 decisions have roughly 19–22 percentage points less coverage on all three sets of paths. These are conditional calculations, not additional observations or confidence intervals.

### How the reconstruction works

- Start every lane at episode step one. Mark a win only from a terminal victory payout in complete games. Validate the payout order and 16, 16, 15 and 1 intervening floor increments on paths reaching those milestones. Counts use the act and cumulative progress **before** the command. Absolute starting floor is immaterial for grouping.
- Infer the first two boss exits from the combat row immediately before the act transition payment. Both Act 3 payments occur on combat rows. Check these alignments explicitly. Room type, round and final-boss context were omitted, so the boss mask remains a proxy. The win and floor masks are independent of these exit estimates.
- Apply `targets_for_lane` and `EpisodeBackfill.collect` to minimal transitions in lane order, preserving buffers across cuts and tracking original row IDs. Independently check direct win and floor masks against the next terminal within the same block. Reject repeated labels, inconsistent successors, repeated seeds within a panel, unexpected cuts, caps or unknown payouts. The method is restricted to these pinned fresh captures.
- The evidence groups coverage by original decision and separately lists counts by label emission block for comparison with REG-02. Never add those two representations. Short-range HP and damage targets are outside this reconstruction.

## Pre-fight weighting in historical updates

Two complete, hash-verified [training segments](../../evidence/decision-win-trend-v21594.json) give recorded backfill, pre-fight and death counts for 508 updates. We split them at two existing reporting boundaries, without treating either boundary as a known onset. Each split stays within a segment. This data source is separate from the fresh panels.

| Updates | Recorded backfill rows | Recorded pre-fight rows | Mean active batches per epoch, reconstructed | Mean risk coefficient | Updates with a one-row group |
| --- | ---: | ---: | ---: | ---: | ---: |
| v20122–20313 | 100,721 | 94,823 | 12.23 | 0.00510 | 8 |
| v20314–20491 | 90,360 | 87,859 | 12.45 | 0.00519 | 4 |
| v20492–20569 | 40,962 | 38,477 | 12.24 | 0.00510 | 4 |
| v20570–20629 | 29,303 | 29,463 | 12.62 | 0.00526 | 1 |

[The learner](../../../experiments/silent_online/public_ppo/ppo_learner.py) divides the concatenated extras into 24 contiguous parts with backfill first. The same layout repeats in both epochs. In a minibatch with `f` fights and `s` survivors, each risk example has coefficient `0.01/f` and each survivor has `0.01/s` for HP. Empty terms contribute zero. Death order is absent from the logs, so historical survivor denominators cannot be recovered. The six ordinary outputs each share a masked denominator between direct and delayed examples. A delayed example never gets a separate head weight.

The risk term was active in **6,277 of 12,192** reconstructed minibatches counting each epoch layout once, including all 508 final minibatches. Thus the last-step gradient diagnostic always sampled an active batch. Its magnitude relative to an epoch mean is unknown. At v20326, 581 backfill rows preceded 485 fights. One fight shared a batch with delayed examples, followed by eleven groups of 44 fights. Its coefficient was 44 times the coefficient in a full group and 40.42 times the mean per fight. This comparison is before gradient clipping and Adam. The modest change in mean risk coefficient across the periods offers little support for a sudden change in this mechanism.

## Frozen diagnostic and next decision

[aux_gradients.py](../../../experiments/silent_online/public_ppo/aux_gradients.py) is an opt-in Python API around the unchanged learner. It has no collector, publication path or dependency on the [REG-02 update runner](schema13-critic-update.md). Run a full measurement only in a separately coordinated CPU window with sufficient memory. It retains a full minibatch graph and performs extra gradient passes. It is unsuitable for throughput measurements.

Use a separate process, one CPU thread and disposable copies of a matched lagged Schema 13 input bundle. Set the saved configuration before importing the learner. Supply materialized actor futures keyed by actor ID, including original compact or dense rows, masks, targets, delayed rows and ordered pre-fight payloads. Supply the pre-update network, both restored Adam states including the pre-fight module, EMA, episode tracker, saved NumPy generator and rollout identity from the same boundary. The call consumes the update in memory and advances those copies. No such complete input bundle is present in the three shadow arrays.

```python
from aux_gradients import trace_frozen_update

trace = trace_frozen_update(prefetched, gen, net, opt, seen, rng, ema=ema, rollout=rollout)
```

The trace contains 48 ordered steps and two epoch summaries. Each step separates direct, delayed and pre-fight gradients on the main model, including norms excluding the auxiliary output matrix and bias. The observer retains the original per-output denominator, records the separate head gradient, total norm before and after clipping, and actual Adam displacement on the shared `ctx_skip` tensor. The dot product with its auxiliary gradient is a local first-order projection. It is not a causal decomposition of the Adam step. The observer verifies permutation hash, row counts, peak norm, average auxiliary loss and final auxiliary norm against the learner receipt. Hooks are scoped to one call.

A two-feature synthetic fixture exercised all 48 steps of the learner loop. Parameters, EMA and both Adam states matched the uninstrumented control exactly. AUX-01 has yet to measure full-size model gradients. Next measure a frozen full-input update before considering different label sampling or pre-fight batching. Preserve rewards, policy inputs and PPO loss. A change to training requires independent play evidence.

## Reproduction

Run at repository root with the private arrays, the two archived metrics segments and the original [REG-02 counts](schema13-critic-update.md). Choose a new JSON path. Omitting `--train` skips the historical comparison. The raw actor export hash in the evidence identifies the Windows file with CRLF line endings. The committed copy uses LF and gives the same block comparisons. The coverage script reads NumPy arrays with pickling disabled and starts no host.

```powershell
$p = "experiments/silent_online/public_ppo"
$lab = "artifacts/schema13-pilots/run-trend-v205xx"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
py -3.14 -B "$p/aux_coverage.py" $lab "$lab/aux-recheck.json" --train artifacts/public-ppo-schema13-v114-main/train --actor-counts "$lab/aux-counts-21292.json"
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_GAMMA = "1.0"
.venv/cpu/Scripts/python.exe -B -m pytest "$p/test_aux_coverage.py" "$p/test_aux_gradients.py" -q -p no:cacheprovider
```
