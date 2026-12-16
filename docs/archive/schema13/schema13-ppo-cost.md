# Cost and stability of a fixed PPO clipping reference

[REG-02](schema13-ppo-reference.md#results-of-the-matched-reference-trial) found a large reduction in policy reversal in two matched CPU updates. The next comparison asks how much an extra forward pass costs when collection overlaps training, and whether the effect persists across short, independently collected trajectories. The manual pause remains in effect.

## Frozen design

- Four private copies in order **A1, B1, B2, A2**, each starting at v21618 with v21617 as actor. A uses the original PPO objective. B freezes the raw learner's selected-action probabilities before each update and applies the [separate reference with sampling correction](schema13-ppo-reference.md#private-implementation-and-cost-protocol). Both arms retain the original value targets, learning rate, entropy, auxiliary losses, rewards and replay rules.
- Each copy starts from identical weights, Adam, EMA, game saves, replay state and RNG checkpoint. Use the same host, shared trial8 actor panels, text reader, ordinary packed FP32 GPU path, 24 game lanes and 48 optimizer steps per update. Verify one-generation overlap, model hashes, order hashes, FP32 settings, panel status, memory, process and game checks. No extra learner, simultaneous evaluation or interactive game in a measured block.
- The frozen runner uses the private performance test's source snapshot with its reader instrumentation. Both private trees contain the same helper file. Only the learner source differs. The private command starts with an empty output path, a read-only resume source, a fixed last generation and zero retries. The active runtime, optimizer and main pause marker are outside all outputs. Every block checks the pause marker, protocol, boundary, both source models, optimizer, runtime manifest, host and actor binary against their original hashes.
- Each block performs 18 updates, or 442,368 collected decisions. The second and last learner starts delimit a [16-interval warm window](../../../experiments/silent_online/public_ppo/ppo_throughput.py). Match learner update `t` with actor collection `t+1`. Every interval accounts for 24,576 new decisions. Time runs from one learner start to the next. All 18 updates count toward whole-block rates. Diagnostics within a warm interval stay in the measurement.
- [The timing audit](../../../experiments/silent_online/public_ppo/clip_reference_cost.py) pools actual elapsed time within each arm and checks both orders separately. Report the mean extra pre-pass time, learner time, actor time and change in the full interval. GPU execution and collection overlap. Adding their durations would double count concurrent work. The difference between pre-pass time and the change in wall time includes changes to the rest of the update and trajectory mix.
- Bootstrap the 16 version positions jointly across the quartet with 20,000 draws and seed 21618. Report changes as B relative to A and show the two run orders separately. The interval quantifies sensitivity to positions in these short runs. Consecutive updates can be dependent and the repetitions share initial conditions. Check sensitivity to excluding all positions where any measured rollout hits the cap. Also report the pairs with at most two background CPU cores, at most 0.75 core difference and more than 90% monitoring coverage in each arm.
- An identical actor hash and permutation do not guarantee identical game decisions under asynchronous rollout and replay. Check the first combat counts, the combat-specific rate and the change in time for each part of the pipeline. Evaluate the live cost as incurred, with the original PPO objective as the control.

## Stability measurements

When disk space permits, the outside resource monitor keeps temporary hard links to the newly published, immutable **private** model files for v21619 through v21634. It uses its existing one-second cadence and reads no model data during the timing loop. Reserve an additional 1.54 GiB for these versions and maintain more than 10 GiB of free disk space. The initial and final pairs already remain in every trial. If any intermediate checkpoint is missing, use only those two pairs in all arms. Verify hashes and temporary file identities before scoring. Preserve the compressed predictions and validate them by re-reading before releasing any temporary links.

[The CPU analysis](../../../experiments/silent_online/public_ppo/clip_reference_path.py) uses the [same historical fixture](schema13-critic-stability.md) with 128 combat and 128 macro positions. Compute values on every position and policy movement on the 118 combat and 102 macro menus with at least two actions. The primary check uses raw weights. The separately tracked EMA is an evaluation policy. No new game is played to compute these measurements.

For three consecutive action distributions on a fixed menu, let `a` denote the actor, `b` the starting learner and `c` its replacement. The probability mass retraced is

```
(TV(a, b) + TV(b, c) − TV(a, c)) / 2
```

This is the sum of the smaller absolute change for actions that moved in opposite directions, divided by two. Compute the share retraced by dividing summed retraced mass by summed initial distance over all menus and updates. A zero denominator has no defined share. Also inspect the last six updates, total movement per step, movement remaining after subtracting the shared mass, distance over two steps and net distance from v21618. For the value head project each step onto the difference from learner to actor, pooling dot products before division. A projection near one corresponds to a near-complete reversal along that direction.

A reduction in oscillation is more encouraging if both orders also retain movement over two steps and net displacement. Movement alone is not evidence that action choices improve. Check the importance-weight tails, effective sample size, finite losses and gradients. An increase in distance from the actor can coexist with a smaller distance from the learner. Report the two separately.

## Timing results at v21618

**The separate reference reduced warm throughput by 4.63%, from 4,666.5 to 4,450.6 decisions per second.** Both orders were slower with the new reference. The sizes of the two differences varied. The [four timing records](../../evidence/ppo-cost-v21618.json) cover 1,769,472 collected decisions. The warm comparison uses 786,432 decisions per arm.

| Block | Clip center | Warm decisions/s | Whole segment decisions/s | Median actor s | Median learner s | Learner last / 16 | Background CPU cores |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | Actor | 4,693.7 | 3,114.6 | 4.88 | 5.04 | 10 | 1.19 |
| B1 | Learner | 4,354.1 | 2,919.7 | 5.01 | 5.51 | 16 | 1.35 |
| B2 | Learner | 4,551.5 | 3,045.3 | 4.93 | 5.31 | 16 | 0.91 |
| A2 | Actor | 4,639.5 | 3,098.7 | 4.94 | 5.16 | 12 | 1.26 |

The first pair lost 7.23% and the reverse order lost 1.90%. The pooled bootstrap interval was −5.51% to −3.64%. This interval resamples positions within the two observed pairs and does not include uncertainty about repeating the experiment under other conditions. Every pair passed the background screen. Excluding the two positions with a step limit gave −4.58%. Combat decisions per second fell by 4.14%. Whole-segment throughput including start and finish was 3,106.7 versus 2,981.2 decisions/s. These short intervals use the experimental shared actor panels in both arms. They do not measure throughput of the paused production setup.

| Mean per warm interval | A | B | Difference |
|---|---:|---:|---:|
| Actor time | 4.977 s | 4.971 s | −0.006 s |
| Learner time | 5.170 s | 5.518 s | +0.348 s |
| Reference scoring and validation | 0 s | 0.486 s | +0.486 s |
| Two optimization epochs | 4.411 s | 4.223 s | −0.188 s |
| Time between learner starts | 5.267 s | 5.522 s | +0.255 s |

The extra scoring pass was similar in both orders at 0.487 and 0.484 s. The two optimization epochs were 0.054 and 0.322 s shorter respectively. The experiment cannot distinguish caching, scheduling and trajectory differences in that change. Assigning the whole difference between scoring time and elapsed cost to parallel collection would overstate what overlap saved. At the observed rates the learner needs **4.85% more improvement per decision** to break even in elapsed time under a local linear approximation.

### Integrity and numerical checks

Each arm completed 18 updates, all 48 steps per update, eight verified native actor DLL loads and 24 text readers. Actor SHA-256 values followed the one-step lag. The first combat counts were 20,628, 20,625, 20,643 and 20,622 of 24,576. The starting models and index permutations matched. We do not assume the same trajectories. No host errors, replay capture or restore failures, or reset lanes were observed. One cap occurred in each arm. Both arms trained with backfill and pre-fight labels. The minimum free disk space was 12.96 GiB and minimum available RAM was 6.02 GiB. Maximum private memory was 8.68 GiB in A and 8.62 GiB in B.

The pre-pass scored all live actions, including forced moves. Relative effective sample size was 88.78% and 88.70% at the first update, then at least 98.47% across the remaining 34 updates. The fraction outside the original ratio range fell from about 22.5% to 3.4–6.3%. These fractions use the actor as denominator before the new update. The largest initial weights reached 12.92 and one later weight reached 12.19 despite the improved average. Peak pre-clip gradient norms were 3.97, 9.93, 6.20 and 11.55 in execution order. These tails justify monitoring even if typical weights stabilize.

## Stability results

**The raw combat policy retraced less of its previous step in both orders.** It also traveled at least as far from v21618 after 18 steps in each pair. The [archived measurements](../../evidence/ppo-cost-stability-v21618.json) cover 20 publications per block, including the two shared starting models. There were 74 distinct weight files by hash. All 64 intermediate files were available. The score archive was re-read and independently checked against the signed changes for every action in 288 combinations of update, domain, block and raw or EMA weights. Only the temporary private snapshot links were then removed.

TV is total variation in action probabilities. All columns except the last show percentages. The final column is the value projection onto the direction of the previous actor.

| Domain | Block | Retraced | Last six retraced | Step TV | Two-step TV | Remaining motion | Net TV from v21618 | Net EMA TV | Value projection |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Combat | A1 | 87.96 | 85.64 | 9.62 | 2.25 | 1.09 | 5.42 | 2.55 | 0.951 |
| Combat | B1 | 51.18 | 55.12 | 2.76 | 2.69 | 1.15 | 5.45 | 3.99 | 0.981 |
| Combat | B2 | 52.89 | 55.90 | 2.80 | 2.61 | 1.10 | 6.46 | 3.99 | 0.995 |
| Combat | A2 | 84.66 | 82.49 | 7.96 | 2.31 | 1.06 | 5.35 | 2.58 | 0.980 |
| Macro | A1 | 64.18 | 67.49 | 2.62 | 1.88 | 0.95 | 5.03 | 2.38 | 0.830 |
| Macro | B1 | 45.42 | 48.21 | 2.11 | 2.30 | 1.16 | 9.07 | 3.65 | 0.935 |
| Macro | B2 | 49.92 | 50.41 | 2.14 | 2.14 | 1.07 | 7.62 | 2.47 | 0.944 |
| Macro | A2 | 64.96 | 66.13 | 2.50 | 1.76 | 0.89 | 5.59 | 1.61 | 0.944 |

The first B update retraced only about 20% in each pair. That first step began with the large actor gap inherited from the original run. The effect diminished but persisted over the last six updates. Combat two-step TV in those six updates was mixed, 2.18% → 2.34% in the first pair and 2.11% → 2.00% in the second. Treating the first update alone as a steady effect would overstate the improvement.

The mean raw combat value reversed direction on **18 of 18** possible occasions in every block. The near-unit projections in B show that the underlying value problem remains. Keep a critic intervention separate. The larger displacement in macro probabilities could reflect useful adaptation or a loss of good choices. Score the final player on fresh seeds before drawing a conclusion about skill.

## Sizing a possible strength test

The [earlier paired raw comparison](schema13-win-trend.md#frozen-checkpoints) had 226 different outcomes in 2,048 pairs. Use that discordance rate only as a planning assumption. A difference of 1.8 percentage points is the size of the historical fresh-game drop, chosen as a useful example. It is not a prediction of the benefit of changing the objective.

| Paired seeds | Power for 1.0 point | Power for 1.8 points | Power for 2.0 points |
|---:|---:|---:|---:|
| 2,048 | 25% | 67% | 76% |
| 3,072 | 37% | 84% | 91% |
| 4,096 | 47% | 93% | 97% |
| 9,216 | 82% | >99% | >99% |

For discordance probability `q` and win difference `d`, sum over the binomial probabilities of `m` discordant pairs among `n` seeds. Given `m`, candidate-only wins follow a binomial distribution with success probability `(1 + d/q) / 2`. Sum the probability of counts rejected by the two-sided exact sign test at 0.05. This assumes independent game seeds and fixed players. If discordance were 16%, the power for a 1.8-point difference with 4,096 seeds would fall to about 81%.

A fixed 4,096-seed comparison can screen for a difference on the scale of the original drop. It is weak for one point. Use a single preselected endpoint, the final EMA at equal training time, and report a paired interval and both disagreement counts. Use a common starting state and training seed stream within each pair, with a separate untouched range for evaluation. Separate repetitions of training are required to test the method across different optimization histories.

## Decision rule

**Propose a separate strength comparison.** Both orders reduced policy reversal without suppressing net movement. The additional cost is small enough to test. These measurements do not authorize a longer trial or a main restart.

The subsequent approval covers the [fixed one-hour pair](schema13-ppo-strength.md) and its paired EMA evaluation. The original decision rule below still applies. See the [paired result](schema13-ppo-strength.md#result-after-one-hour-per-arm).

The [checkpoint comparison](schema13-checkpoint-comparison.md#decision) favors v18583 for current playing strength. v21618 preserves the original one-step lag and the seed pool, which makes the effect of the new clipping reference easier to isolate. Any later test from v18583 needs its own matched migration control.

- After approval, the proposed experiment would run two private copies sequentially for 60 minutes each from the common v21618 boundary. Hold all choices fixed except the clip reference. Compare the final EMA from each at unit temperature with no search on 4,096 new paired seeds. Fix the time cutoff in advance and include only the final eligible publication at each cutoff. No interim selection by wins.
- Keep the existing process and resource guards. Reject either comparison on a broken hash chain, changed protocol, host or restore failure, non-finite updates, or a nonpositive or non-finite importance weight. Proposed early stop for B is relative effective sample size below 0.60 once or below 0.80 for three consecutive updates, computed over all 24,576 live rows before the first step of each update. Stop safely at a private checkpoint and report any incomplete comparison.
- A positive lower bound of the paired 95% interval for the EMA win difference would justify an independent training repetition. A result spanning zero is inconclusive. Keep the current main run paused pending a separate decision.

**Capacity estimate.** At the measured rates a one-hour block is roughly 650–680 updates before overhead. With snapshots every 512 updates and intervals bounded by those estimates, each arm would keep its initial boundary, v22016 and its final boundary. Reserve space for both model pins, optimizer and game state at every retained boundary. Six boundaries of about 125 MiB each, logs and in-progress writes suggest 1 GiB of new space with normal rotation, or about 2.25 GiB if two recent 555 MiB batches fall back to disk. Keep the 10 GiB working reserve and the earlier 10.72 GiB disk stop. Recheck actual space before any training. Do not retain all intermediate weights for a longer trial.

The first 254 already recorded two-lane evaluation blocks of 16 games took a mean of 18.0 seconds per process per block under mixed load. For 8,192 games this projects to 154 process-minutes or about 26 minutes under ideal six-way parallelism. Allow 30–40 minutes for evaluation, subject to contention and retries. This is a planning estimate.

## Rechecking the measurements

On the original workstation, use the historical CPU environment with native tokens7, the public Schema 13 encoder, the binding Smith rule and the [same menu archives](schema13-critic-stability.md). The four local timing folders and compressed scores are required. The commands below only read them. Capture originally used `--capture` once before the temporary files were released. Recreating the complete trajectory from the two final pairs alone is impossible.

```powershell
$p = 'experiments/silent_online/public_ppo'
$run = 'artifacts/clip-reference-v21618/clipcost16'
$env:OPENBLAS_NUM_THREADS = '1'
py -3.14 -B "$p/clip_reference_cost.py" $run
py -3.14 -B "$p/clip_reference_path.py" "$run/cost.json" "$run/policy-paths.json.gz"
py -3.14 -B -m pytest "$p/test_clip_reference_cost.py" "$p/test_clip_reference_path.py" "$p/test_critic_stability.py" -q
```
