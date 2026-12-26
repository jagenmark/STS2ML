# REG-02 · Equal-time PPO strength experiment

## Protocol locked before training

On 12 December 2026 the user delegated this experiment decision to the coordinator. Approval covers exactly one private pair and its evaluation after the performance measurement releases the machine. Preserve the [manual pause](../../windows-workstation.md#run-settings), active binaries and monitor settings. No main training, additional treatment or automatic replication is authorized.

**Question.** Does changing the clipping reference produce a stronger final EMA player after the same training time? The [cost trial](schema13-ppo-cost.md#decision-rule) showed less reversal at a throughput cost. The [checkpoint comparison](schema13-checkpoint-comparison.md#decision) selected v21618 for this comparison because it preserves the original one-generation lag. v18583 remains a separate frozen benchmark.

### Training

- Run A, then B, once each in new private folders. Copy the v21618 published boundary with its v21617 behavior player, optimizer, RNG states, EMA, game states and replay pools. Keep the same seed stream. Different actions and episode lengths can change subsequent training data.
- Use the exact two frozen code trees and launcher settings of the four timing blocks. The SHA-256 of their source manifest is `40a13cb646a60db8d8f6de12e4bf80fafc6c272aaa54a5d4f2f8a0015f2a522a`. Training uses trial8 shared panels, fast18b text replies, 8 × 3 lanes, packed FP32, 24,576 decisions and 48 optimizer steps per update. A centers the clip on the behavior player. B centers it on the frozen starting learner with the [behavior correction](schema13-ppo-reference.md). Only the learner file differs. Neither arm changes the critic targets.
- [Count 3,600 seconds](../../../experiments/silent_online/public_ppo/clip_strength.py) per arm from the first rollout dispatch. Include the first rollout, warm-up after dispatch, ordinary snapshot work and all subsequent stalls. Exclude loading before dispatch and shutdown. Choose the largest completed publication whose recorded learner end, after publishing its weights, is at most 3,600 seconds from dispatch. Preserve the eligible pair of consecutive model files and record their hashes. A graceful stop may finish additional in-flight work. Record every such update and exclude it from the endpoint. Require evidence that the full time horizon elapsed. No choices depend on observed wins.
- Keep the ordinary private rotation with permanent pins at the initial, scheduled and final boundaries. Save a separate pair at the evaluation cutoff if needed. These evaluation weights alone do not constitute an optimizer boundary. Use a single segment per arm, no restarts, a checkpoint every 512 updates and a supervisor time fuse beyond the measurement. Check the source, launcher, settings, pinned weights and learner chain. Reject any invalid run.

### Limits

Reserve 10 GiB of free disk, with 2.25 GiB additional peak budget for both arms including possible disk shards. Check the remaining budget before each arm. Request a graceful private stop with margin before 10.72 GiB. Keep the 16 GiB private and 3 GiB available memory guards and the cost trial's preflight checks. No concurrent GPU job. Reject a host error, failed restoration, altered main pause or source, broken hash chain, non-finite result or invalid importance weights. A validated disk shard is eligible and counted.

For B, use each update's pre-step relative effective sample size, `mean(w)^2 / mean(w^2)`, on the 24,576 live rows. Stop below 0.60 once or below 0.80 three updates in succession. A value of 0.80 resets the streak. Check all published updates including drain. A failed trial produces no strength recommendation.

### Primary outcome

- Freeze both eligible endpoints before evaluation. Use the same frozen CPU evaluator from A for both, fast18b and the same trial8 DLL, two game lanes per worker, original action priors, binding Smith, unit temperature in both domains, seeded acts and no search. Sample a fresh game on each **TIME1129_EVAL index 8,347,000–8,351,095** for each arm. This range is disjoint from the historical panels. Do not select or replace seeds based on outcomes.
- The endpoint is a full win per started game. Count a 3,000-decision cap as a loss. Check the complete 4,096 pairs, common opening acts, hashes, source, sampling protocol and receipts. Reject host failures or missing results. Keep only complete blocks of 16 games and group 128 indices per worker assignment. Do not use partial win totals for decisions.
- Report B minus A in percentage points, reverse outcomes, two-sided exact sign test and the paired 95% percentile interval from 20,000 resampled vectors of win differences (seed 17664). **Only a strictly positive lower bound justifies recommending a separate replication.** A negative upper bound rejects B here. An interval touching zero is inconclusive. Keep the original objective in either case. One training pair measures game-seed uncertainty conditional on the two players. It cannot measure training-seed variation or justify changing main.

The preflight, private rotation and sampling wrappers are workstation-local. The repository holds the decision rules and [receipt-only tests](../../../experiments/silent_online/public_ppo/test_clip_strength.py). The starting and ending settings of main remain those in the agent guide.

See the subsequent [matched starting EMA analysis](schema13-ppo-start.md) for the change from v21618. It preserves the original decision rule.

## Result after one hour per arm

**The result is inconclusive.** A won 446/4,096 and B won 465/4,096. B minus A was +0.46 percentage points (paired 95% interval [−0.68, +1.64]). The [audit report](../../evidence/ppo-strength-v21618.json) preserves one digit per seed and arm. Digits 0 through 5 count how many of the five milestones below were reached. The exact paired two-sided p-value was 0.4598. B won 306 games lost by A and lost 287 won by A. They both won 159 and both lost 3,344. The interval includes zero. Retain the original objective. Reopen only if independent evidence or a more precise design justifies another training comparison.

| Arm | Cleared Act 1 | Cleared Act 2 | Reached boss 1 | Reached boss 2 | Full wins | Win rate | Caps |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 3,074 | 2,152 | 1,789 | 1,133 | 446 | 10.89% | 0 |
| B | 3,189 | 2,271 | 1,904 | 1,219 | 465 | 11.35% | 5 |

Boss counts refer to Act 3 local floors 15 and 16. All counts use all starting seeds. The earlier-stage results are descriptive. The [v18583 historical benchmark](schema13-checkpoint-comparison.md) played a different set of seeds under a different host. This experiment provides no paired estimate against v18583, the starting v21618 player or a separately trained replication.

B reached the second boss 86 more times and won 19 more games. The sets reaching that fight differ, so this does not isolate a change in boss play. All five B caps ended in Act 3 elite combat. The indices were 8347056, 8347379, 8348222, 8350483 and 8350721. Each had 2,867–2,890 combat decisions across the full run. The final actions were one card play and four turn endings. These receipts identify where play ended but cannot identify which fight consumed most of the decisions. All five counted as losses.

### Training and endpoint checks

| Metric | A, original | B, learner reference |
|---|---:|---:|
| Last eligible EMA | v22293 | v22290 |
| Last eligible publication, seconds | 3,598.389 | 3,598.823 |
| First excluded publication, seconds | 3,603.595 | 3,604.044 |
| Updates within the cutoff | 675 | 672 |
| Decisions | 16,588,800 | 16,515,072 |
| Decisions per second, full budget | 4,608.00 | 4,587.52 |
| Additional updates while stopping | 2 | 2 |
| Final saved boundary | v22295 | v22292 |
| Peak private GiB | 9.53 | 11.06 |
| Minimum free disk GiB | 11.48 | 12.25 |
| Minimum available RAM GiB, outer monitor | 2.96 | 5.91 |
| Minimum free commit GiB, outer monitor | 5.95 | 6.97 |

Both private supervisors stopped normally. The outer monitor briefly sampled less than 3 GiB of available RAM in A. The supervisors sampled at different times and recorded minima of 3.44 GiB in A and 5.90 GiB in B. Neither triggered a memory stop. The qualifying endpoints and their preceding weights are pinned separately from the later recovery checkpoints. All 672 common minibatch orders matched. One-step lag, copied initial state, Adam, EMA, seeded settings, both critics, shared panels and training protocol were verified. Neither arm had a host error, failed replay restoration or disk shard. B's minimum relative ESS was 88.67%, its median was 99.31% and its peak importance weight was 18.25. No ESS stop fired. The maximum pre-clip gradient norms were 32.21 and 26.75. No change was made to main.

**B collected 73,728 fewer decisions (−0.44%)** in these two hours. The [short cost test](schema13-ppo-cost.md#timing-results-at-v21618) estimated −4.63% across two warm pairs. The table below describes the eligible updates after the first in each long arm. Timing compartments overlap or include synchronization, so individual rows cannot be added.

| Mean time per update in seconds | A | B |
|---|---:|---:|
| Learner, including publication | 5.282 | 5.303 |
| Before the epochs, including any pre-pass | 0.101 | 0.587 |
| Reference pre-pass | 0.000 | 0.486 |
| Epochs | 4.543 | 4.076 |
| Gradient clipping and wait within epochs | 2.857 | 2.466 |

The epoch timer was 0.467 s shorter in B. Much of the difference was recorded inside the clipping and waiting interval. B synchronizes when validating the pre-pass. A released caches 30 times after the first update and B once. Different work, memory conditions and where waits occur may all contribute. A single fixed order cannot identify the cause or establish a general throughput cost.

### Conditions and interruptions

The 24 temporary engine logs were missing from the original disk estimate. During A they occupied 1.84 GiB after 647 updates. During B they occupied 1.78 GiB after 624 updates. All 24 log paths and their temporary folders disappeared at normal shutdown in each arm. Before B, 14.585 GiB were available against a revised 13.995 GiB requirement. This included 10 GiB of reserve, 1.895 GiB of the original 2.25 GiB remaining after A, and 2.10 GiB for B's temporary logs. Budget for these logs in future hour-long runs.

During A, another worker compressed 36 cold JSON files from completed performance experiments at idle priority from 18:18:07.396 to 18:18:22.519 local time. Their hashes matched and 1,421,314,069 bytes were saved. The four publication intervals that overlapped the operation averaged 5.289 seconds, compared with 5.277 in the preceding 20 and 5.356 in the following 20. The user also freed disk space remotely around 18:21. All time counted. The difference in background activity leaves uncertainty about how much of the three-update gap was due to the objective.

The CPU evaluation started after training. A T3 restart interrupted the evaluator after three groups of 1,024 games. The original process had exited. Both endpoint hashes, the frozen evaluation design and all 192 completed 16-game blocks were verified before resuming the same runner. It skipped complete groups. The final audit checked 512 blocks, 8,192 game receipts, both directions of disagreement and the complete fixed seed set in each arm. Training was never resumed.

### Recheck the evidence

On the original workstation with the private receipts, run the [read-only report](../../../experiments/silent_online/public_ppo/clip_strength_report.py) from the repository root. Omit the output option to avoid writing a file. The report uses the private source manifest and the recorded storage and timing conditions.

```powershell
$p = 'experiments/silent_online/public_ppo'
$env:OPENBLAS_NUM_THREADS = '1'
py -3.14 -B "$p/clip_strength_report.py" artifacts/clip-reference-v21618/strength1
py -3.14 -B -m pytest "$p/test_clip_strength.py" "$p/test_clip_reference_cost.py" -q
```
