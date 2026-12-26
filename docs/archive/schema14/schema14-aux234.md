# AUX-02 · Adaptive combat forecasts for Silent A10

The main entry enables objectives 2, 3 and 4 for the ARCH-15 manifest. The ordinary watcher command needs no additional flag. Other contracts retain their existing settings. The public actor and its native ABI, action space, PPO rewards, GAE and critic inputs are unchanged. During training the auxiliary gradients update shared features, so the resulting policy can change. No forecast is added directly to a logit.

## Use and restore

Pass `aux234=True` to an isolated `fast18b_pipeline` or `Pipeline`. A sorted tuple such as `aux234=(3, 4)` selects objectives for a new trial. All three heads are allocated, but disabled losses have zero scale and their heads have no optimizer steps. The default is off. Loading an existing auxiliary run requires the exact same selection. For a different selection start from the preserved original checkpoint.

An explicit upgrade restores a legacy checkpoint before appending the new modules to the learner and existing Adam group. Old parameters, moments, EMA, RNGs, streams, queues and lagged behavior are preserved. Save to a separate destination. The public contract continues to describe the same actor. Training metadata adds a versioned auxiliary section, controller state, raw and EMA weights and Adam moments. The inference archive excludes the extra parameters. An uninformed resume of an auxiliary checkpoint fails. The original boundary remains the rollback point.

## What the heads see

| Objective | Public input | Supervision |
|---|---|---|
| 2 | Shared state context | Combat survival and remaining net HP loss conditional on survival |
| 3 | Chosen candidate | Fight ongoing, won or lost at decision 12 or earlier end, plus player HP change and enemy HP change where comparable |
| 4 | Chosen candidate during the first Act 3 boss | Death to the first boss, death to the second boss or final victory |

Three independent 64-unit MLPs use existing shared features. The sampler sees no privileged targets. The candidate representation includes the state, action and referenced items. Only the action taken is supervised. Each valid decision has equal weight within its loss component. A forecast reflects the continuation policy, so it cannot establish a counterfactual for an unchosen move.

[Trace](../../../experiments/silent_online/public_ppo/schema14_aux_labels.py) samples before dispatch, on the raw reply and after the practice bridge. A boss-one win can coexist with a boss-two loss even on an automatic transition. Single-fight practice cannot supply a run result. HP losses are signed differences of fractions of max HP, so healing is negative. At a won fight boundary only the observed end-of-combat HP fraction is accepted. A changed enemy roster or phase invalidates enemy deltas. Unknown outcomes, timeouts and unobserved completions are masked. The last 11 positions in each lane are excluded uniformly from objective 3, including early finishes. For 2 and 4, ignore the last 128 and 256 decisions respectively before a rollout cut or the episode step limit, even if a quick outcome is already known. At 4,096 decisions per lane these rollout guards exclude 3.125% and 6.25% of possible starting positions. The fraction of lost labels can be higher if boss decisions cluster there. Longer fights and chains can still be underrepresented.

The pinned host exposes no settled enemy board. Enemy HP is supervised only on comparable ongoing windows. The field `schema12_enemy_hp_loss` measures damage inflicted by enemies on the player. A kill or phase change can therefore supply a status and player HP label while the enemy delta stays unknown.

[Transport](../../../experiments/silent_online/public_ppo/schema14_aux_wire.py) checks behavior version, lane, trajectory, step, terminal flag, decision mode and action index against the sampled rows. Cut successors have no label. Temporary targets are removed before checkpoint publication. The six mask/value pairs are survival, survivor HP loss, short status, short player HP loss, short enemy HP loss and chain outcome. Counts are reported separately for full mode (including seed replay) and active practice. Standard fresh, seed-replay and practice accounting remains separate.

## Gradient control

Normalize each loss component by its valid count across the entire Adam batch, including uneven microbatches. A head with no valid labels has its gradients cleared to None before Adam. Compute the weighted sum and retain the existing joint clipping threshold of 0.5. The update reports the total loss, separate PPO and task losses, coverage, weights, norms, cosines, valid sample counts and next weights. Gradient norms for the new heads are reported separately from the trunk.

The [controller](../../../experiments/silent_online/public_ppo/schema14_aux_weights.py) samples one uniformly selected position per 32 consecutive microbatches. A counter keyed by the training seed keeps this independent of shuffling and action sampling. At the full 384-microbatch configuration this gives 12 probes. A probe computes separate gradients for the combined PPO objective and each task on the final shared LayerNorm scale and bias. The optimizer's accumulated gradients stay unchanged. Sampled summaries move to the CPU once per update. Each norm estimate is the sum of the probe gradient norms divided by all sampled decisions, including probes with no labels. This avoids counting a rare boss target as if every microbatch contained it. Only nonzero pairs contribute to the cosine. If an entire update has no measured signal for a task or PPO, keep the old weight and history for that task.

The initial coefficients are 0.01. Exponential averages of the measured norms and cosine retain 90% of the previous estimates. For the next update, each objective targets 1/30 of the PPO norm, multiplied by one plus the negative part of its cosine, with a minimum factor of 0.1. Increases are capped at 25% per update and coefficients at 0.1. The combined 10% target estimates relative strength on one layer. It cannot bound the full gradient or Adam step, or determine which objective improves win rate.

## Verification and release limits

- Windows on Helmer, isolated CPU environment with pinned native libraries. All 79 auxiliary tests passed. The BF16 actor produced byte-identical logits and identical sampled actions for the 16-decision fixture before and after attaching heads. The FP32 worker test covers overlap and resume.
- Linux CPU regression checks passed 364 tests and skipped 36 requiring optional fixtures or dependencies. The isolated v29312 upgrade and second resume preserved raw weights, Adam state, EMA, RNGs, lagged behavior and all 24 streams. A separate 2,048-decision combat-v2 capture from training seeds produced 1,693 survival, 1,520 survivor HP, 1,796 short status, 1,796 short player HP, 976 short enemy HP and 71 boss-chain labels. This small capture checks wiring only. An earlier revision also completed a reduced CPU update.
- Independent review found a missed loss on entry to boss two, biased sparse-gradient estimates and sensitivity to collection cuts. Regression tests cover the corrected cases. The guards are a practical compromise and do not reconstruct missing future outcomes.

Run `python -m pytest -q -k schema14_aux experiments/silent_online/public_ppo/test_schema14_aux_*.py` in a shell with glob expansion. Native checks need the pinned libraries and `S14_TEST_DLL` for the FP32 worker.

## Exclusive Helmer window on 2026-12-19

Helmer measured 4,411 decisions/s with the three objectives versus 4,740 after the normal restart (-6.9%). Both runs used the same original v29392 checkpoint. The private run used the RX 9070 XT, the pinned native BF16 actors, 24 lanes, eight groups, full overlap, gap-v4, 98,304 decisions per update and two passes with 8,192 rows per Adam step. The compiled collector dependencies and training inputs came from main at 4a7608fa. Only the isolated run loaded AUX-02. See the [per-update results and hashes](../../evidence/aux02-helmer.json).

Six private updates completed, then the main watcher resumed the original version with the same checksum. For throughput, compare the four middle updates of each run, using wall time between learner completions. Exclude the first update for startup costs and the last because the trial drained collection. The learner and collector run concurrently, so their times cannot be added. The first two rollouts matched in behavior version, terminal count and mode counts. Subsequent trajectories can diverge. Run order and short-term load may affect the difference. For context, the preceding unmodified segment from v29376 completed the equivalent four intervals in 86.76 seconds (4,532 decisions/s). Use the same-checkpoint comparison as a short operational estimate.

| Four middle updates | Main | AUX-02 | Change |
|---|---:|---:|---:|
| Decisions/s | 4,740 | 4,411 | -6.9% |
| Mean learner seconds | 19.95 | 22.21 | +11.4% |
| Mean collection seconds | 21.21 | 21.84 | +3.0% |

Across 589,824 decisions, all six updates used 12 random gradient probes each. The first-boss outcome had 46,176 labels and 43 nonzero gradient pairs in 72 probes. The three coefficients went from 0.01 to 0.01113, 0.01462 and 0.01983. Only one of 144 private optimizer steps required clipping. The smallest measured free RAM and commit were 8.06 and 14.60 GiB. ROCm peak allocated and reserved memory reached 4.68 and 8.41 GiB.

The isolated v29398 file reloaded on the GPU with the expected controller state, 2,304 microbatches, optimizer state for the extra heads and 24 serialized streams. No further simulation was run from that file. All 24 simulators resumed the original v29392 under the production watcher. The trial measures cost and functionality only. Greedy win rate and long-run stability remain unknown. This measurement predates the joint deployment with ARCH-15.

## Joint deployment and rollback

On 19 December 2026 Helmer switched at v29488 from `4a7608fa` to `9e4fcbc`. The joint conversion preserved 687,744 Adam steps, all 86 existing moment entries and 24 streams. The vocabulary grew by 32 entries for 16 fields. The original checkpoint SHA256 is `aab097ffa1fcb5c744cf4de68ca7967e5795225580e0a0e801da4e333153089b`. The converted v29488 SHA256 is `b9e9c884fd6559f71f8d5b888d3661ad4f7a84b9b099aa5ed422294259b7f050`. The live receipt is `train/sequence-start.json`.

The first four updates processed 393,216 decisions in full native BF16. Each used 12 gradient probes in 384 microbatches. All six target types had data in every update, including 32,231 labeled first-boss decisions in total. The next coefficients for objectives 2, 3 and 4 moved from 0.01 each to 0.01209, 0.01502 and 0.02441. No optimizer step required clipping. These data check the deployment only. Greedy performance still requires evaluation.

The v29492 archive passed the CRC check for all 566 entries. A CPU reload with `schema14_sequence_aux.restore` and an exact `schema14_mode_migrate.verify` round trip preserved all 24 streams, 98 Adam entries, 687,840 optimizer steps and 1,536 controller microbatches. All 12 new forecast tensors changed and 30 of the 32 new embedding rows were nonzero. The next full publication is due at v29504.

Use the [joint converter](../../../experiments/silent_online/public_ppo/schema14_sequence_aux.py) only on an isolated copy of the pre-switch checkpoint. It extends the public vocabulary first, appends the three forecast heads, validates the old optimizer and stream state, then checks the exact combined CPU reload. Production resumes this already converted version. Check `sequencing`, the `perf06-sequence-v1` bundle, `aux234.enabled`, nonzero target counts, finite PPO and task statistics, and 12 probes at 512 micro rows. The pre-update version in metrics is one less than the completed update number.

The private rollback folder `artifacts/s14-rollback-arch14-v29488` holds the original publication. The pinned live file at v29488 is the converted checkpoint. For an approved rollback, drain and stop the watcher and training, finish any pending evaluation and preserve the new branch of training outside the active run. Verify SHA256SUMS.txt against all three original files and use the recorded compatible code revision and old adapter. Move the transition receipt, superseded publications and overlapping evaluation and metric outputs to an archive so reused version numbers cannot mix histories. Restore the original `v29488.pt`, protocol.json and latest.json together. Check the original manifest and streams before resuming under the full native BF16 watcher. Keep evaluation seeds out of training throughout.
