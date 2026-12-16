# Silent online PPO code map

[PERF-08 receipts](../../../docs/perf08.md#reproduction) use scripts/perf08_report.py on published intervals and scripts/perf08_packer.py for isolated CPU-only menu parity. With an observer journal, `--phases` matches the reported learner intervals to the [observed memory peaks](../../../docs/perf08.md#where-the-peaks-occur) and requires each publication to be observed. schema14_workers.py records resource minima during collection. schema14_pipeline.py snapshots the [collection counters](../../../docs/perf08.md#counters) with each returned batch. Use `--groups` on receipts with [native group timings](../../../docs/perf08.md#native-group-timings). Ready sets come from the parent. They do not prove worker completion order.

[schema14_residency.py](schema14_residency.py) measures and optionally trims the calling learner between updates. Follow the [PERF-08](../../../docs/perf08.md#learner-maintenance) guard and measurement rules.

[PERF-08](../../../docs/perf08.md) uses scripts/schema14_memory.py for read-only Windows private working set, private commit and system samples. Its optional [GPU counters](../../../docs/perf08.md#windows-gpu-memory-and-host-release) are read from Windows without a device context. From v12224 schema14_actions.py is compiled into opt4. schema14_shard.py separates short-lived lane features from metadata. schema14_practice.py validates the saved contract before active replay.

2026-12-15 · [schema14_human_pool.py](schema14_human_pool.py) replaces planned mix slots from the pinned private roster built by scripts/human_roster.py. scripts/human_worker_check.py verifies one-lane resume. scripts/human_late.py compares late supply and cross-lane assignment offline. Use scripts/human_roster.py --reset for v2 fresh counters and static enchantments. scripts/human_pool_check.py checks queue dispatch, simulator and private replay. scripts/human_pool_measure.py measures offline bounded dispatch and source reuse. See [HUM-02](../../../docs/human-practice.md).

2026-12-15 · schema14_human.py rejects unsupported card fields. scripts/human_decks_verify.py runs isolated first-encounter matching from the repository root.

[schema14_mode_migrate.py](schema14_mode_migrate.py) stages the offline [ARCH-14](../../../docs/schema14-mode.md) migration. The collector supplies the episode mode. The public trunk adds it to normalized CLS in reference, native and desktop inference.

[schema14_macro.py](schema14_macro.py) projects public routes, rest choices and room odds after the compiled encoder. [schema14_macro_migrate.py](schema14_macro_migrate.py) stages a new checkpoint for [ARCH-13](../../../docs/schema14-macro.md).

[schema14_curriculum.py](schema14_curriculum.py) extends the shared bank with act and room sampling, generated save recipes from [the pinned pool](schema14_practice_pools.json), paired boss replay and migration. See [RL-01](../../../docs/combat_practice.md#silent-mix-at-v6528).

[CKPT-02](../../../docs/schema14_interfaces.md#resume-checkpoint-retention) uses schema14_retention.py from schema14_main.py after publishing the pointer.

Desktop memory policy lives in schema14_main.py. schema14_training.py sets the target batch size passed to schema14_learner.py. See [PERF-07](../../../docs/perf07.md#desktop-memory-recovery).

schema14_bank.py owns stratified replay planning, private ticket payloads and migration. schema14_workers.py merges worker reports and trims idle Windows desktop groups. See [RL-01](../../../docs/combat_practice.md).

schema14_main.recycle_due controls [supervised process rotation](../../../docs/schema14_interfaces.md#recovery-watch) after publication. schema14_training manages inactive device cache release.

SavedPractice.start in schema14_save.py retries a mismatched map shortcut once through Practice.request with the original prefix. See [PERF-06 recovery](../../../docs/perf06.md#live-at-v4592).

[PERF-06 at v4592](../../../docs/perf06.md#live-at-v4592) pins both worker bundles in schema14_main.configure_practice. schema14_heads.configure_heads sets mixed precision on learner MLPs only. schema14_precision now compares head projections with trunk BF16 held fixed.

[PERF-06](../../../docs/perf06.md) uses schema14_practice.py for first combat choices and boss proof, schema14_save.py and schema14_save_bundle.py for a private worker cache and pinned clone adapter, schema14_profile.py for opt-in timing and schema14_cpu.py plus schema14_cpu.pyx for the optional packer. The adapter exposes Perf06Audit.cs only in isolated audit mode. See scripts/perf06_workers.py for receipt reconciliation.

schema14_main.configure_practice pins first-choice-v1 in new main processes and in schema14_precision. From v4592 it also sets the approved STS2_S14_SAVE directory. See the [opening checks](../../../docs/schema14-migration-audit.md#practice-correctness).

[Migration audit](../../../docs/schema14-migration-audit.md) covers schema14_main.check_publication, the step-limit status in schema14_env.Lane.terminal_report and practice recovery.

[Phase 2](../../../docs/schema14_interfaces.md#phase-2) is selected by schema14_main.configure_stage on the approved boundary. schema14_training owns the schedule and resumes stored Adam and EMA state.

[RL-01](../../../docs/combat_practice.md#schema-14-selection) uses schema14_selection.py for fresh-only outcome history and deterministic practice selection.

[ARCH-11](../../../docs/schema14_interfaces.md#precision-and-collection) uses schema14_precision.py for private paired GPU validation and schema14_report.py to adapt public EMA episodes to the STS2 Notes reporting format.

[RL-01](../../../docs/combat_practice.md#schema-14-live-practice) uses schema14_practice.py for worker-local verified openings and single-fight rewards. schema14_eval.py evaluates the public EMA actor on held-out paired full games. schema14_pipeline.py serializes desktop rollout and training with the same lagged behavior snapshot. schema14_ema_archive.py verifies and retains [paired weights](../../../docs/schema14_interfaces.md#ema-archive). schema14_headroom.py coordinates temporary low-memory dispatch and the evaluator handshake, covered by test_schema14_headroom.py. The [paired launcher](../../../scripts/schema14_eval.ps1) retries resource yields using authenticated per-game traces. See [recovery tests](test_schema14_eval.py). [Inventory contrasts](schema14_valuation.py) score public macro states for the paired report and verified archive backfills. Fully journaled scoring uses no game host.

[Combat host v2](../../../docs/schema14-enemies.md#combat-host-v2) uses schema14_combat_migrate.py for offline conversion only. schema14_main.py validates the published host contract on restart.

[Enemy audit](../../../docs/schema14-enemies.md) uses `schema14_enemy_audit.py` to check frozen combat menus, target binding and source coverage offline.

[Continuous Schema 14 training](../../../docs/schema14_interfaces.md#continuous-main) uses `schema14_main.py` for publication and restart. `schema14_workers.py` groups three lane payloads per mapping. `schema14_matrix.pyx` packs reusable encoded features. The frozen encoder in `schema14_tensor.py` handles upgraded event names and Dagger tiers. Event names use the pinned title lookups in `schema14_vocab.py`. Use the [recovery watch](../../../docs/schema14_interfaces.md#recovery-watch) for supervised restarts. Terminal receipts originate in `schema14_env.py`, pass through the lane shard and are removed from the stream before checkpointing.

`schema14_rows.py` defines the Torch-free observation and decision types. `schema14_native.py` checks the public panel layout. `schema14_workers.py` limits concurrent groups for [desktop mode](../../../docs/perf07.md#desktop-collection). `schema14_pipeline.py` reports wall times only to the monitoring callback so replay results remain deterministic.

For [lane overlap](../../../docs/schema14_interfaces.md#lane-overlap-and-learner-cost), `schema14_workers.py` drives pending collections in round-robin order. `schema14_env.py` splits host requests from replies. `schema14_rowcache.py` caches public rows and canonical pile keys. `schema14_overlap.pyx` runs the same checked FP32 DLL call as `schema14_native.py` while the worker decodes the next response.

For the [optional desktop GPU actor](../../../docs/perf07.md#device-parity-and-throughput), `schema14_gfx_queue.py` owns the bounded worker channels. `schema14_gfx_pack.pyx` encodes public rows and submits launches. `schema14_gfx.py` manages the separate stream in the learner process and `schema14_gfx.hip` evaluates the public trunk. `schema14_gfx_build.py` checks the tested pair. `schema14_pipeline.py` snapshots device counters before prefetch. Use the [supervised switches](../../../docs/schema14_interfaces.md#recovery-watch) for resume.

Only a new practice draw in schema14_collect.py permits a missing Shiv rejection. A fresh training dispatch may call schema14_env.Lane.replay_shiv once with full verification. See [PERF-07](../../../docs/perf07.md#recovery-at-v4736).

For [history compression and actor throughput](../../../docs/schema14_interfaces.md#history-and-actor-throughput), `schema14_tensor.py` remaps references and plans the two history groups. `schema14_model.py` and `schema14_native.c` implement the learned summaries. `schema14_env.py` owns the direct pipe.

The parallel path uses schema14_shard.py for framed numeric lane transfers, schema14_packed.GpuGeneration for device buffer reuse, _schema14_slice.pyx for batch indices and schema14_model.py for packed projections. schema14_wire_build.py builds the private CPython 3.11 canonical writer, projection, slice builder and overlap module. schema14_training.py accumulates each private encoder gradient across microbatches. See [PERF-07](../../../docs/perf07.md#learner-and-transport).

The private [parallel Schema 14 benchmark](../../../docs/schema14_interfaces.md#parallel-rollout) uses `schema14_speed.py` for bounded timing, `schema14_workers.py` for persistent groups, `schema14_packed.py` for numerical batches and `schema14_vector.h` for the optional AVX-512 build. The serial pipeline remains the CPU comparison path.

The [staging contract](../../../docs/schema14_interfaces.md#staged-scratch-rollout) permits a single verified CPU rollout at version zero.

[Private scratch pilot](schema14_pilot.py) requires a verified exclusive GPU window and an external recovery owner. See the [pilot protocol](../../../docs/schema14_interfaces.md#first-gpu-and-overnight-pilot).

[Opt-in simulator checks](test_schema14_host.py) require a free CPU window and a private host. See [reproduction](../../../docs/schema14_interfaces.md#first-fast18b-check).

[Schema 14 private pipeline](schema14_pipeline.py) joins [pinned public terms](schema14_vocab.py), [initial private records](schema14_private.py), [simulator lanes](schema14_env.py), [native collection](schema14_collect.py), [shared memory](schema14_transport.py) and [scratch updates](schema14_training.py). [Pipeline tests](test_schema14_pipeline.py) exercise overlap, interruption and disk recovery. [Device probe](schema14_device.py) is synthetic. Read the [release checks](../../../docs/schema14_interfaces.md#private-pipeline) before using any host or GPU.

[ARCH-11 integration](test_schema14_integration.py) combines schema14_public and schema14_actions with schema14_tensor, schema14_model and schema14_native. The update test exercises schema14_learner, schema14_training and schema14_value with synthetic private inputs. See [CPU reproduction](../../../docs/schema14_interfaces.md#cpu-handoff-on-13-december-2026).

[Schema 14 interfaces](../../../docs/schema14_interfaces.md) list planned modules and the first CPU integration fixtures.

LearnerForward in [Schema 14 heads](schema14_heads.py) separates target scoring from live PPO forwards. [Version contract](../../../docs/schema14_design.md#learner-version-and-gradient-contract).

[Schema 14 credit](schema14_credit.py) exposes independent GAE decays. [Tests](test_schema14_credit.py) check default parity and isolation. Offline reference only.

[Schema 14 heads](schema14_heads.py) exposes a public candidate scorer and a separate training-only scalar value reader after the transformer. [CPU tests](test_schema14_heads.py) exercise isolation and optimizer routing. Offline reference only.

[ARCH-11 reward reference](schema14_reward.py) separates public choices from commands and scores them with a CPU deck query. [Tests](test_schema14_reward.py) include an optional local archive panel. This module has no production caller.

[combat_strength.py](../../../scripts/combat_strength.py) stages the ordinary actor for paired evaluation. Only private training uses the practice actor.

[critic_local.py](critic_local.py) computes detached critic labels for [ppo_learner.py](ppo_learner.py). [ppo_timed.py](ppo_timed.py) checks the saved mode before resuming. See [combined verification](../../../docs/perf04.md) for private pilot switches.

[Project overview](../../../README.md) · [Architecture](../../../docs/architecture.md) · [Windows setup](../../../docs/windows-workstation.md) · [Active Main Run](../../../AGENTS.md#active-main-run)

This directory contains the whole-run Silent A10 training loop, the host adapter, several generations of models, and tools for evaluating frozen policies. Start with the process that owns the behavior you want to inspect. Several files named for earlier schemas still run on the Schema 13 path.

## Follow one generation

| Question | Read first | What to trace |
| --- | --- | --- |
| Who starts and stops training? | [ppo_long.py](ppo_long.py) | Windows job control, [paced target](../../../docs/windows-workstation.md#paced-training-speed), memory limits, segment journal, continuation and checkpoint validation |
| What must survive for a restart? | [Offline retention](../../../scripts/checkpoint_retention_prune.py), [preview](../../../scripts/checkpoint_retention_preview.py), [checkpoint_files.py](checkpoint_files.py), [checkpoint_inventory.py](checkpoint_inventory.py) | Published dependencies, optimizer digest, protocol snapshot and [read-only archive audit](../../../docs/schema13-checkpoint-retention.md) |
| What blocks unattended recovery? | [monitor_preflight.py](monitor_preflight.py), [fixture matrix](test_monitor_preflight.py) | Offline review of STOP ownership, monitor exclusion, evaluation receipts and [restart requirements](../../../docs/schema13-checkpoint-retention.md#offline-restart-review). Neither scheduled task calls it. |
| How are fixed action offsets withdrawn? | [prior_withdrawal.py](prior_withdrawal.py), [rollout.py](rollout.py) | Checkpoint scales, actor and search binding, [activation and rollback](../../../docs/action-priors.md) |
| Which policy collected this batch? | [ppo_timed.py](ppo_timed.py), [pipeline_state.py](pipeline_state.py) | Dispatch, behavior version and digest, learner prefetch, overlap, lane snapshots and boundary publication |
| What did the actor do? | [ppo_actor.py](ppo_actor.py), [rollout.py](rollout.py) | Per-lane episodes, inference batches, action binding, host dispatch and reward components |
| Why was this game repeated? | [encounter_replay.py](encounter_replay.py) | Save-backed encounter pool, seed eligibility, sampling weights and reuse limits |
| How did bytes cross process boundaries? | [behavior_weights.py](behavior_weights.py), [rollout_shard.py](rollout_shard.py), [sparse_wire.py](sparse_wire.py) | Memory-mapped weights, CRC-checked shards and lossless board packing |
| How did a decision get credit? | [schema10_credit.py](schema10_credit.py), [ppo_learner.py](ppo_learner.py) | Combat and macro advantages, clipping, critic targets, behavior parity, optimizer and EMA |
| What does entropy mean here? | [Post-update diagnostics](ppo_learner.py), [definitions](../../../docs/policy-diagnostics.md) | Legal choices, forced decisions, normalized entropy and top probability |
| Where did later labels come from? | [schema12_aux.py](schema12_aux.py), [online_prefight.py](online_prefight.py) | Auxiliary outcomes and separate training-only encounter labels |

For a trace, match `rollout_id`, `behavior_version` and `behavior_sha` across the dispatch, the actor shard header and the learner metrics. With overlap, the model being optimized can already be one version ahead of the model that selected the actions.

## Trace a model change

1. **Check the inputs.** [settings.py](settings.py) resolves the runtime. [certified.py](certified.py) verifies the archived bridge used by [rollout.py](rollout.py). [root_signals.py](root_signals.py), [root_roles.py](root_roles.py) and [public_odds.py](public_odds.py) derive features from visible information. The host patches are in [patch-v0114](patch-v0114/).
2. **Locate the schema boundary.** [schema10_features.py](schema10_features.py) defines the shared ID and record machinery. [Schema 11](schema11_features.py) extends card prompts and previews. [Schema 12](schema12_features.py) adds combat fields and second-boss context. [Schema 13](schema13_features.py) builds the candidate-to-deck attention plan. Review [base effects](schema10_effects.py) and [Schema 12 effects](schema12_effects.py) when changing a local prediction.
3. **Compare all inference paths.** [schema13_model.py](schema13_model.py) contains the NumPy reference and weight shapes. [schema13_torch.py](schema13_torch.py) extends [Net12](schema12_torch.py) and uses [packed operations](schema13_packed.py). [schema13_native.py](schema13_native.py) loads the [C actor](schema13_actor.c). Shared transformer and EMA code lives in [schema10_torch.py](schema10_torch.py). The native implementation also builds on [schema10_actor.c](schema10_actor.c) and [schema12_actor.c](schema12_actor.c).
4. **Check compatibility.** [convert_s12_to_s13.py](convert_s12_to_s13.py) handles the historical checkpoint transition. [policy_options.py](policy_options.py) defines optional changes whose state matters when reproducing an evaluation. Check the recorded protocol before comparing results.

## Builds and tests

The [private pair runner](../../../scripts/learning_pair.py) runs either RL-01 or REG-07 in isolated trees. The [builder](../../../scripts/reg07.py) pins learner and supervisor sources. [Optimizer groups](../../../scripts/reg07_group.py) average losses and adjust EMA cadence. The same module samples all lanes and reports value gaps for private builds. The [rate screen](../../../scripts/reg07_lr_screen.py) compares private CPU updates on reconstructed menus. The [local refresh screen](../../../scripts/reg07_local.py) reuses the saved v18583 shards without hosts. Its [report](../../../scripts/reg07_local_report.py) verifies the movement gates and earlier rate results. The [REG-07 reader](../../../scripts/reg07_report.py) reconstructs the 4x screening decision. See [commands and limits](../../../docs/private-learning.md). None is imported by live training.

[REG-08](../../../docs/reg08-refresh.md) uses a [private pair adapter](../../../scripts/reg08.py) and [detached labels](../../../scripts/reg08_refresh.py) to compare the original learner with local or full refresh. Only the full arm exports observations at nonterminal cuts. The [screen reader](../../../scripts/reg08_report.py) verifies the archived pair and applies the three decision gates.

[REG-09](../../../docs/reg09-vtrace.md) uses a [private builder](../../../scripts/reg09.py) for GAE, unit-weight refresh and V-trace. The [estimator](../../../scripts/reg09_vtrace.py) changes only the two critic labels. The [offline report](../../../scripts/reg09_report.py) compares pinned fresh captures without starting actors.

The [strength controller](../../../scripts/combat_strength.py) selects time and decision endpoints and evaluates paired EMA games. For [RL-01](../../../docs/combat_practice.md), [learning_pair.py](../../../scripts/learning_pair.py) checks fresh or preserved inputs and the fast execution receipt. [combat_practice_run.py](combat_practice_run.py) builds the private plan and injects the actor. [combat_practice.py](combat_practice.py) checks source seeds and map prefixes, reserves lanes and samples save-backed encounters. [combat_practice_report.py](combat_practice_report.py) reconciles learner exposure, critic corrections, macro loss and enemy outcomes. [The fixtures](test_combat_practice.py) check rewards and termination offline and isolate the native test of both constructed and saved boss starts.

For [ARCH-10](../../../docs/mechanic_audit.md), [mechanic_audit.py](mechanic_audit.py) checks public IDs, field responses and candidate addresses. [Paired inputs](mechanic_audit_fixtures.py) and [regressions](test_mechanic_audit.py) verify the [compact report](mechanic_audit_report.json). [mechanic_audit_intents.py](mechanic_audit_intents.py) supplies an optional offline array aligned with live intent rows.

Use `perf04.py --quick` for the actor gate, B pilot and private restart without timed blocks. For the [private PERF-04 crossover](../../../docs/perf04.md), [perf04.py](perf04.py) verifies the saved pause, plans and supervises the jobs, [perf04_probe.py](perf04_probe.py) instruments private copies and [perf04_protocol.py](perf04_protocol.py) checks receipts and matched intervals. [Fixture tests](test_perf04.py) cover the pre-fight Adam state count and require only the standard library.

Use [the environment and test commands](../../../AGENTS.md#verification--test-commands) from the repository root. Several modules select a schema and read manifests at import time. Use a fresh process for each configuration. The [rollout storage test](test_rollout_shard.py) can run independently with NumPy and pytest.

| Change | Build or implementation | Useful checks |
| --- | --- | --- |
| Host timing or public observation | [Base host](patch-v0114/build.ps1), [staged runtime](patch-v0114/stage-throughput.ps1) | [Host transport](patch-v0114/test_host_transport.py), [late acts](patch-v0114/test_late_acts.py), [public cache](test_public_cache.py) |
| Compiled encoding or response digest | [build-schema12-wire.ps1](build-schema12-wire.ps1) | [Wire parity](test_schema12_wire.py), [response digest](test_response_wire.py), [root signals](test_root_signals.py) |
| Private simulator replies | [Response transport](response_wire.py), [per-simulator decoder](_response_canonical_v2.pyx), [Windows direct reader](response_pipe.py), [replay helper](pimc_eval.py) | [Transport comparison](../../../docs/row-transport-v21161.md), [reader gates](test_response_pipe.py) |
| Optional packed gradient transfer | [Transfer plan](schema13_packed.py), [minibatch staging](ppo_learner.py), [Schema 13 learner](schema13_torch.py) | [Matched private trials](../../../docs/paired-throughput-v21618.md), [full PPO comparison](../../../docs/learner-overlap-v21618.md), [training review](../../../docs/ppo-closeout-v21618.md), [gradient tests](test_schema13_packed.py) |
| Paced desktop throughput | [Dispatcher](ppo_timed.py), [segment report](perf05.py) | [Private protocol](../../../docs/perf05.md), [CPU tests](test_perf05.py) |
| Earlier loading at full speed | [Receipt handling](ppo_overlap.py), [coordinator and learner](ppo_timed.py) | [Eligibility, memory cost and counters](../../../docs/ppo-closeout-v21618.md#decision-and-reproduction), [protocol tests](test_ppo_overlap.py) |
| Optional shared actor weights | [Panel publication](schema13_shared_panels.h), [build flags](build-schema10-actor.ps1), [frozen actor benchmark](bench_schema13_actors.py) | [Measurements and reproduction](../../../docs/shared-panels-v21618.md), [parity and rebind tests](test_schema13.py) |
| Native CPU policy | [build-schema10-actor.ps1](build-schema10-actor.ps1) with `-Schema 13` and an explicit new output path | [Schema 13 parity](test_schema13.py), [behavior diagnostics](test_behavior_parity.py) |
| Board packing and minibatch assembly | [build-schema13-sparse.ps1](build-schema13-sparse.ps1), [sparse_gather.py](sparse_gather.py) | [Sparse wire](test_sparse_wire.py), [epoch indices](test_epoch_indices.py) |
| Replay or recovery | [Supervisor](ppo_long.py), [timed loop](ppo_timed.py) | [Encounter replay](test_encounter_replay.py), [pipeline](test_pipeline.py), [checkpoint integrity](test_checkpoint_inventory.py) |
| Training-only signals | [Pre-fight labels](online_prefight.py) | [Online pre-fight](test_online_prefight.py) |

Never rebuild a loaded binary. The training and search hosts have separate staging requirements. Follow the [workstation guide](../../../docs/windows-workstation.md) before touching either.

## Evaluation and research

- [cli.py](cli.py) exposes frozen evaluation. [evaluation_protocol.py](evaluation_protocol.py) describes checkpoint identity, weights, seed panel, options and action selection. See the [evaluation guide](../../../docs/evaluation.md) for reporting rules.
- [win_trend.py](win_trend.py) reconciles fresh games and dashboard windows. [frozen_win_audit.py](frozen_win_audit.py) checks paired CPU evaluations. [critic_stability.py](critic_stability.py) scores older positions on consecutive published checkpoints without a game host.
- [regression_watch.py](regression_watch.py) replays completed fresh-game summaries and estimates false alarms. [regression_watch_panels.py](regression_watch_panels.py) keeps historical policy, critic, resource and menu diagnostics outside the rule. [regression_watch_archive.py](regression_watch_archive.py) extracts counts from three closed, local archives. [regression_watch_validation.py](regression_watch_validation.py) replays the committed counts against a simple baseline and separate EMA labels. See [RL-04 usage and calibration](../../../docs/regression_watch.md).
- [paired_progress.py](paired_progress.py) checks paired stage transitions and computes uncertainty for raw checkpoint comparisons.
- [boss_switch.py](boss_switch.py) changes players at matched Act 3 boss openings and can score both policies on identical campfires and card offers. [boss_report.py](boss_report.py) verifies the eight combinations for each seed, compares the effects of earlier and later play and checks resources on reaching the last fight. It also groups both campfire action probabilities by act and HP with uncertainty clustered by game. It separates scoring changes on the same offers from changes in the mix of offers, pairing both sources by seed.
- [checkpoint_comparison.py](checkpoint_comparison.py) verifies that two evaluation runners agree before comparing raw and EMA checkpoints on shared seeds. It gives simultaneous intervals for the 14 specified differences.
- [resume_audit.py](resume_audit.py) checks historical model pins, optimizer state and lane positions. [resume_lanes.py](resume_lanes.py) verifies frozen game restoration and public menus on the recorded and target hosts. [resume_probe.py](resume_probe.py) initializes CPU learners on disposable copies and exits before any rollout or update.
- [draft_trial.py](draft_trial.py) swaps either the card-reward policy or all decisions outside combat. [critic_outcomes.py](critic_outcomes.py) checks archived estimates against remaining rewards. [critic_targets.py](critic_targets.py) recomputes GAE on private CPU trajectories with different bootstrap values.
- [critic_signal.py](critic_signal.py) decomposes bootstrap changes and measures their effect on the PPO surrogate before fitting either batch.
- [critic_refresh.py](critic_refresh.py) compares a local correction with a fit from a separate lane on the same archived decisions.
- [critic_step.py](critic_step.py) holds PPO inputs fixed while changing critic labels for one CPU optimizer step. It only writes measurements.
- [critic_update.py](critic_update.py) replays two epochs on private fresh batches with verified training permutations. Its optional mask report records actor counts independently.
- [credit_trial.py](credit_trial.py) separates critic refresh, macro trace length and observed returns with frozen PPO inputs. [credit_trial_compare.py](credit_trial_compare.py) compares synthetic lanes or a verified capture. Its [REG-03 archive screen](../../../docs/credit_trial.md) checks seed overlap and block isolation across four pinned panels and scores each reserved direction separately.
- [counterfactual_run.py](counterfactual_run.py) captures and replays private [RL-05 campfire decisions](../../../docs/counterfactual.md). [counterfactual.py](counterfactual.py) checks restored inputs and pairs frozen continuations. [counterfactual_report.py](counterfactual_report.py) groups win differences and preference targets by seed.
- [policy_lag.py](policy_lag.py) checks sampling error in the first minibatch and counts how often PPO clips the selected action's gradient during private updates.
- [policy_retrace.py](policy_retrace.py) measures shared changes in action probabilities and the clipped objective along a mixture of two frozen policies.
- [critic_reference.py](critic_reference.py) checks a separate clipping reference against the complete private two-epoch control. Neither file runs in production.
- [clip_reference_trial.py](clip_reference_trial.py) builds a separate learner from reviewed source text and scores the live prefix for a frozen PPO reference. The active learner has no connection to this prototype.
- [clip_reference_cost.py](clip_reference_cost.py) audits the four private measurement blocks. [clip_reference_path.py](clip_reference_path.py) verifies their model sequence and compares raw and EMA predictions on historical menus.
- [clip_start_report.py](clip_start_report.py) compares the saved starting EMA with both hour endpoints. [clip_cap_report.py](clip_cap_report.py) records sampled menus without changing actions and checks replay blocks against the [original results](../../../docs/schema13-ppo-start.md).
- [clip_recovery.py](clip_recovery.py) reconciles training lanes, replay, time windows and matched boss entries for [REG-04](../../../docs/schema13-ppo-start.md#timing-and-persistence). [clip_recovery_menus.py](clip_recovery_menus.py) scores fixed rest and draft menus using saved raw and EMA weights with NumPy. Both are offline readers.
- [clip_strength.py](clip_strength.py) tracks the fixed training cutoff and ESS limits, then compares complete paired EMA receipts for the [equal-time trial](../../../docs/schema13-ppo-strength.md). [clip_strength_report.py](clip_strength_report.py) verifies both published pairs and audits the 512 evaluation blocks against their manifests.
- [critic_timeline.py](critic_timeline.py) checks historical training diagnostics, policy differences between retained checkpoint pairs and the sensitivity of the win comparison to its endpoint.
- [aux_coverage.py](aux_coverage.py) reconstructs long-term label masks from pinned fresh captures and pre-fight weights from recorded counts. [aux_gradients.py](aux_gradients.py) observes every minibatch of a separate, disposable CPU update. See [AUX-01](../../../docs/schema13-aux-coverage.md) for the frozen input contract.
- [pimc_v2.py](pimc_v2.py) evaluates combat search over sampled hidden worlds. [pimc_process_lanes.py](pimc_process_lanes.py) and [pimc_paired_budget.py](pimc_paired_budget.py) handle process lanes and paired budgets. See the [search design and Windows reader default](../../../docs/pimc_v2_design.md).
- [pimc_bodies.py](pimc_bodies.py) rebuilds command history on a matching public frame. [schema13_token_memo.h](schema13_token_memo.h) reuses the normalized transformer result for identical pooled inputs. See [opt-in controls and measurements](../../../docs/search-reuse-v21618.md), [search review](../../../docs/pimc-closeout-v21618.md) and [frame tests](test_pimc_bodies.py).
- [expert_service.py](expert_service.py), [expert_stream.py](expert_stream.py) and [expert_update.py](expert_update.py) support experiments that feed search decisions back into learning. Check the [experiment register](../../../docs/experiments/README.md) for decisions and evidence before repeating a study.
- [expert_bridge.py](expert_bridge.py) selects and queues public decisions for [private rechecks](expert_bridge_teacher.py) against the current student. Its optional shadow priority displaces only waiting offers. [expert_queue_replay.py](expert_queue_replay.py) compares it with FIFO on [archived timings and checkpoint pairs](../../../docs/expert_bridge.md#ei-01-queue-results) without an engine. [expert_bridge_shadow.py](expert_bridge_shadow.py) runs the [EI-02 synthetic replay and CPU probe](../../../docs/expert_bridge.md) independently of the training loop.

- [strategy_cases.py](strategy_cases.py) builds the public ARCH-08 cases from pinned archive slices. [strategy_probe.py](strategy_probe.py) compares raw and EMA preferences, index sensitivity and value shifts [offline](../../../docs/schema13-strategy.md).
- [strategy_history.py](strategy_history.py) verifies historical weight identities and scores the ARCH-08 panel and unmodified pre-boss menus for the [eight-checkpoint comparison](../../../docs/schema13-strategy-history.md).
- [schema14_deck.py](schema14_deck.py) imports Schema 13 raw or EMA weights into an isolated Torch model and NumPy reference. [schema14_offers.py](schema14_offers.py) checks six displays and HP contrasts offline. [schema14_pairing.py](schema14_pairing.py) checks historical actor scores offline and pairs outcomes. Only its explicit prefix command starts one host. Follow the [ARCH-09 protocol](../../../docs/schema14_deck.md).

## Why the older files remain

Schema 7 encoded public documents, command history and bound actions. Early audits checked visible status ownership, physical potion slots and large card selections. The historical v92 search supplied a verified bridge and public projections. Its simulated futures and action rankings stayed outside the policy observation.

Schema 8 replaced long byte documents with [hashed entity records](entity.py) and ordered changes to public history. Schema 9 added [attention across the board](attention.py) and explicit card and target references. Schema 10 introduced versioned IDs, typed fields, a bounded command history, separate decision clocks and paired raw and EMA weights. Later schemas retain those shared modules.

Historical workstation measurements included a Schema 7 compact-transfer comparison (343 to 554 decisions/s over two alternating pairs) and a Schema 9 history-sharing and minibatch-index comparison (538 to 687 decisions/s including checkpoints). The latter reproduced 192 frozen receipts through a restart. These were short, within-schema engineering checks. They do not measure playing strength or predict current throughput. Local evidence directories were `artifacts/public-ppo-perf-v7/` and `artifacts/public-ppo-schema9-speed-v5118/`.

- [Frozen offsets](frozen_offsets.py) measures fixed action biases. [EMA horizons](ema_horizons.py) builds evaluation-only shadows from contiguous snapshots. See the [evaluation guide](../../../docs/evaluation.md).
