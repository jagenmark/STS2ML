# Cost and stability of a fixed PPO clipping reference

[REG-02](schema13-ppo-reference.md#results-of-the-matched-reference-trial) found a large reduction in policy reversal in two matched CPU updates. The next comparison asks how much an extra forward pass costs when collection overlaps training, and whether the effect persists across short, independently collected trajectories. The manual pause remains in effect.

## Frozen design

- Four private copies in order **A1, B1, B2, A2**, each starting at v21618 with v21617 as actor. A uses the original PPO objective. B freezes the raw learner's selected-action probabilities before each update and applies the [separate reference with sampling correction](schema13-ppo-reference.md#private-implementation-and-cost-protocol). Both arms retain the original value targets, learning rate, entropy, auxiliary losses, rewards and replay rules.
- Each copy starts from identical weights, Adam, EMA, game saves, replay state and RNG checkpoint. Use the same host, shared trial8 actor panels, text reader, ordinary packed FP32 GPU path, 24 game lanes and 48 optimizer steps per update. Verify one-generation overlap, model hashes, order hashes, FP32 settings, panel status, memory, process and game checks. No extra learner, simultaneous evaluation or interactive game in a measured block.
- The frozen runner uses the private performance test's source snapshot with its reader instrumentation. Both private trees contain the same helper file. Only the learner source differs. The private command starts with an empty output path, a read-only resume source, a fixed last generation and zero retries. The active runtime, optimizer and main pause marker are outside all outputs. Every block checks the pause marker, protocol, boundary, both source models, optimizer, runtime manifest, host and actor binary against their original hashes.
- Each block performs 18 updates, or 442,368 collected decisions. The second and last learner starts delimit a [16-interval warm window](../experiments/silent_online/public_ppo/ppo_throughput.py). Match learner update `t` with actor collection `t+1`. Every interval accounts for 24,576 new decisions. Time runs from one learner start to the next. All 18 updates count toward whole-block rates. Diagnostics within a warm interval stay in the measurement.
- [The timing audit](../experiments/silent_online/public_ppo/clip_reference_cost.py) pools actual elapsed time within each arm and checks both orders separately. Report the mean extra pre-pass time, learner time, actor time and change in the full interval. GPU execution and collection overlap. Adding their durations would double count concurrent work. The difference between pre-pass time and the change in wall time includes changes to the rest of the update and trajectory mix.
- Bootstrap the 16 version positions jointly across the quartet with 20,000 draws and seed 21618. Report changes as B relative to A and show the two run orders separately. The interval quantifies sensitivity to positions in these short runs. Consecutive updates can be dependent and the repetitions share initial conditions. Check sensitivity to excluding all positions where any measured rollout hits the cap. Also report the pairs with at most two background CPU cores, at most 0.75 core difference and more than 90% monitoring coverage in each arm.
- An identical actor hash and permutation do not guarantee identical game decisions under asynchronous rollout and replay. Check the first combat counts, the combat-specific rate and the change in time for each part of the pipeline. Evaluate the live cost as incurred, with the original PPO objective as the control.

## Stability measurements

When disk space permits, the outside resource monitor keeps temporary hard links to the newly published, immutable **private** model files for v21619 through v21634. It uses its existing one-second cadence and reads no model data during the timing loop. Reserve an additional 1.54 GiB for these versions and maintain more than 10 GiB of free disk space. The initial and final pairs already remain in every trial. If any intermediate checkpoint is missing, use only those two pairs in all arms. Verify hashes and temporary file identities before scoring. Preserve the compressed predictions and validate them by re-reading before releasing any temporary links.

[The CPU analysis](../experiments/silent_online/public_ppo/clip_reference_path.py) uses the [same historical fixture](schema13-critic-stability.md) with 128 combat and 128 macro positions. Compute values on every position and policy movement on the 118 combat and 102 macro menus with at least two actions. The primary check uses raw weights. The separately tracked EMA is an evaluation policy. No new game is played to compute these measurements.

For three consecutive action distributions on a fixed menu, let `a` denote the actor, `b` the starting learner and `c` its replacement. The probability mass retraced is

```
(TV(a, b) + TV(b, c) − TV(a, c)) / 2
```

This is the sum of the smaller absolute change for actions that moved in opposite directions, divided by two. Compute the share retraced by dividing summed retraced mass by summed initial distance over all menus and updates. A zero denominator has no defined share. Also inspect the last six updates, total movement per step, movement remaining after subtracting the shared mass, distance over two steps and net distance from v21618. For the value head project each step onto the difference from learner to actor, pooling dot products before division. A projection near one corresponds to a near-complete reversal along that direction.

A reduction in oscillation is more encouraging if both orders also retain movement over two steps and net displacement. Movement alone is not evidence that action choices improve. Check the importance-weight tails, effective sample size, finite losses and gradients. An increase in distance from the actor can coexist with a smaller distance from the learner. Report the two separately.

## Decision rule

Use the result to decide whether a **separate** test of learning per hour is worth proposing. Do not rank players, estimate a win effect or promote a checkpoint from these short trajectories. A slowdown of fraction `s` requires about `1/(1-s) − 1` more improvement per collected decision to break even over equal elapsed time, assuming local linear improvement. A future test would need its own held-out evaluation and its own authorization.
