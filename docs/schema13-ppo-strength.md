# REG-02 · Equal-time PPO strength experiment

## Protocol locked before training

On 12 December 2026 the user delegated this experiment decision to the coordinator. Approval covers exactly one private pair and its evaluation after the performance measurement releases the machine. Preserve the [manual pause](../AGENTS.md#active-main-run), active binaries and monitor settings. No main training, additional treatment or automatic replication is authorized.

**Question.** Does changing the clipping reference produce a stronger final EMA player after the same training time? The [cost trial](schema13-ppo-cost.md#decision-rule) showed less reversal at a throughput cost. The [checkpoint comparison](schema13-checkpoint-comparison.md#decision) selected v21618 for this comparison because it preserves the original one-generation lag. v18583 remains a separate frozen benchmark.

### Training

- Run A, then B, once each in new private folders. Copy the v21618 published boundary with its v21617 behavior player, optimizer, RNG states, EMA, game states and replay pools. Keep the same seed stream. Different actions and episode lengths can change subsequent training data.
- Use the exact two frozen code trees and launcher settings of the four timing blocks. The SHA-256 of their source manifest is `40a13cb646a60db8d8f6de12e4bf80fafc6c272aaa54a5d4f2f8a0015f2a522a`. Training uses trial8 shared panels, fast18b text replies, 8 × 3 lanes, packed FP32, 24,576 decisions and 48 optimizer steps per update. A centers the clip on the behavior player. B centers it on the frozen starting learner with the [behavior correction](schema13-ppo-reference.md). Only the learner file differs. Neither arm changes the critic targets.
- [Count 3,600 seconds](../experiments/silent_online/public_ppo/clip_strength.py) per arm from the first rollout dispatch. Include the first rollout, warm-up after dispatch, ordinary snapshot work and all subsequent stalls. Exclude loading before dispatch and shutdown. Choose the largest completed publication whose recorded learner end, after publishing its weights, is at most 3,600 seconds from dispatch. Preserve the eligible pair of consecutive model files and record their hashes. A graceful stop may finish additional in-flight work. Record every such update and exclude it from the endpoint. Require evidence that the full time horizon elapsed. No choices depend on observed wins.
- Keep the ordinary private rotation with permanent pins at the initial, scheduled and final boundaries. Save a separate pair at the evaluation cutoff if needed. These evaluation weights alone do not constitute an optimizer boundary. Use a single segment per arm, no restarts, a checkpoint every 512 updates and a supervisor time fuse beyond the measurement. Check the source, launcher, settings, pinned weights and learner chain. Reject any invalid run.

### Limits

Reserve 10 GiB of free disk, with 2.25 GiB additional peak budget for both arms including possible disk shards. Check the remaining budget before each arm. Request a graceful private stop with margin before 10.72 GiB. Keep the 16 GiB private and 3 GiB available memory guards and the cost trial's preflight checks. No concurrent GPU job. Reject a host error, failed restoration, altered main pause or source, broken hash chain, non-finite result or invalid importance weights. A validated disk shard is eligible and counted.

For B, use each update's pre-step relative effective sample size, `mean(w)^2 / mean(w^2)`, on the 24,576 live rows. Stop below 0.60 once or below 0.80 three updates in succession. A value of 0.80 resets the streak. Check all published updates including drain. A failed trial produces no strength recommendation.

### Primary outcome

- Freeze both eligible endpoints before evaluation. Use the same frozen CPU evaluator from A for both, fast18b and the same trial8 DLL, two game lanes per worker, original action priors, binding Smith, unit temperature in both domains, seeded acts and no search. Sample a fresh game on each **TIME1129_EVAL index 8,347,000–8,351,095** for each arm. This range is disjoint from the historical panels. Do not select or replace seeds based on outcomes.
- The endpoint is a full win per started game. Count a 3,000-decision cap as a loss. Check the complete 4,096 pairs, common opening acts, hashes, source, sampling protocol and receipts. Reject host failures or missing results. Keep only complete blocks of 16 games and group 128 indices per worker assignment. Do not use partial win totals for decisions.
- Report B minus A in percentage points, reverse outcomes, two-sided exact sign test and the paired 95% percentile interval from 20,000 resampled vectors of win differences (seed 17664). **Only a strictly positive lower bound justifies recommending a separate replication.** A negative upper bound rejects B here. An interval touching zero is inconclusive. Keep the original objective in either case. One training pair measures game-seed uncertainty conditional on the two players. It cannot measure training-seed variation or justify changing main.

The preflight, private rotation and sampling wrappers are workstation-local. The repository holds the decision rules and [receipt-only tests](../experiments/silent_online/public_ppo/test_clip_strength.py). The starting and ending settings of main remain those in the agent guide.
