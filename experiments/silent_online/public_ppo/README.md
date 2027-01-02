# Silent online PPO code map

[Schema 15 architecture](../../../docs/architecture.md) · [Operations](../../../docs/windows-workstation.md) · [Test commands](../../../AGENTS.md#verification--test-commands)

## Schema 16 (Active Live Run)

| Concern | Entry points |
| --- | --- |
| Live supervision & watchdog | [s16_supervisor.py](../../../scripts/s16_supervisor.py) runs continuous training + 512-update CPU milestone evals. [s16_watchdog.py](../../../scripts/s16_watchdog.py) monitors health and wakes recovery only on real errors/stalls. |
| Live runtime & win head | [s16_live/trainer.py](s16_live/trainer.py), [s16_live/win_head.py](s16_live/win_head.py), [s16_live/workers.py](s16_live/workers.py), [s16_live/journal.py](s16_live/journal.py), [s16_live/config.py](s16_live/config.py) |
| Milestone evaluation | [s16_live/evaluator.py](s16_live/evaluator.py) + `s16_live/eval_kit/` (Block 1 192-seed × 3-arm panel + Karta route export + `notes-index.json`) |
| Core Schema 16 model & checkpoint | [schema16/](schema16/) (`model.py`, `learner.py`, `checkpoint.py`, `collector.py`, `migration.py`, `native.py`, [qualification](schema16/QUALIFICATION.md)) |
| Learner benchmarks | [Learner performance lab](learner_perf_lab/README.md) describes isolated CPU and ROCm benchmarks. |
| CPU tests | [s16_live/test_s16_live.py](s16_live/test_s16_live.py) |

## Schema 15 (Stopped Origin)

| Concern | Entry points |
| --- | --- |
| Supervision and admission | [Supervisor](../../../scripts/schema15_live_supervisor.py) selects the segment and milestone. [s15_main](schema15/s15_main.py) checks the selected mode and acquires the lock. |
| Collection | [overlap_collect](schema15/overlap_collect.py) drives actors. [mix](schema15/mix.py) shuffles short sequences across microbatches. |
| Public inputs | [manifest](schema15/manifest.py), [projection](schema15/projection.py), [contract tests](schema15/tests/test_contract.py) |
| Policy and native inference | [model](schema15/model.py), [packed_model](schema15/packed_model.py), [native_actor](schema15/native_actor.py), [native kernel](schema15/schema15_native.cpp) |
| Updates and restore | [overlap_runner](schema15/overlap_runner.py), [packed_learner](schema15/packed_learner.py), [normuon](schema15/normuon.py), [scratch tests](schema15/tests/test_scratch_promotion.py) |
| Journals and panels | [live](schema15/live.py), [dashboard test](schema15/tests/test_live.py), [evaluation tools](../../../scripts/README.md) |

Keep new schema-specific modules and tests together under [schema15/](schema15/). The execution fingerprint includes files declared in [manifest](schema15/manifest.py) and [package initialization](schema15/__init__.py). Checkpoint compatibility depends on those sources. The manifest still reads Schema 10 IDs and the learner imports earlier credit functions.

## Schema 14 reference

| Subsystem | Key modules | Responsibility |
| --- | --- | --- |
| **Supervision & lifecycle** | `schema14_main.py`, `schema14_retention.py`, `schema14_headroom.py`, `schema14_residency.py` | Publication, supervised recycle, CKPT-02 retention, eval/pressure relief handshake, and learner memory trimming ([schema14_interfaces.md](../../../docs/archive/schema14/schema14_interfaces.md), [perf08.md](../../../docs/archive/schema14/perf08.md)) |
| **Pipeline & workers** | `schema14_pipeline.py`, `schema14_workers.py`, `schema14_env.py`, `schema14_collect.py`, `schema14_transport.py`, `schema14_shard.py` | 24-lane actor groups, native overlap, shared-memory framed shards, host pipes, and verified clean-host replay |
| **Combat forecasts** | `schema14_aux_*.py`, `schema14_sequence_aux.py` | [AUX-02](../../../docs/archive/schema14/schema14-aux234.md) labels, adaptive gradient weighting, migration and restart |
| **Silent sequencing** | `schema14_sequencing.py`, `schema14_sequence_lane.py`, `patch-v0114/OfflineSequencing.cs`, `schema14_sequence_{bundle,migrate,replay,check}.py` | [ARCH-15](../../../docs/archive/schema14/schema14-sequencing.md) public previews with selective hand copying, private checkpoint conversion, lane rehearsal and actor parity |
| **Encoding & features** | `schema14_public.py`, `schema14_actions.py`, `schema14_rows.py`, `schema14_rowcache.py`, `schema14_tensor.py`, `schema14_vocab.py`, `schema14_macro.py`, `schema14_cpu.pyx`, `schema14_matrix.pyx` | Public state/action encoding, pinned vocabularies, ARCH-13 map/route features, compiled opt4 packer, and history compression |
| **Model & native/GPU actors** | `schema14_model.py`, `schema14_heads.py`, `schema14_native.py`, `schema14_native.c`, `schema14_overlap.pyx`, `schema14_gfx.py`, `schema14_gfx.hip`, `schema14_gfx_queue.py` | Entity transformer (ARCH-14 mode context), policy/value heads, FP32 native DLL actor, and optional GPU desktop actor |
| **Learner & credit** | `schema14_learner.py`, `schema14_training.py`, `schema14_packed.py`, `schema14_credit.py`, `schema14_value.py`, `schema14_precision.py` | ROCm PPO updates, microbatch accumulation, GAE credit, EMA shadow weights, and precision checks |
| **Practice & curriculum** | `schema14_practice.py`, `schema14_bank.py`, `schema14_curriculum.py`, `schema14_selection.py`, `schema14_save.py`, `schema14_save_bundle.py`, `schema14_human.py`, `schema14_human_pool.py` | `gap16080-v2` solver curriculum, `silent-mix-v2` bank, `human-mix-v3` rosters & boss chains, and manifest-specific save adapters |
| **Evaluation & reporting** | `schema14_eval.py`, `schema14_ema_archive.py`, `schema14_report.py`, `schema14_valuation.py`, `schema14_enemy_audit.py` | Paired sampled/greedy EMA evaluation (`scripts/schema14_eval.ps1`), EMA weight archiving, STS2 Notes reporting, and offline audits |
| **Offline migrations & tools** | `schema14_hl_migrate.py`, `schema14_mode_migrate.py`, `schema14_macro_migrate.py`, `schema14_combat_migrate.py`, `schema14_wire_build.py`, `schema14_speed.py`, `schema14_pilot.py` | One-time checkpoint migrations (REG-10 HL-Gauss, ARCH-12/13/14), Cython/native extension builds, and isolated throughput benchmarks |

## Legacy Schema 10–13 & PIMC modules

These modules remain in this directory for historical reproduction, offline tests, and Omarchy/PIMC tooling. Check cross-schema imports before relocating any module.

- **Schema 13 loop:** `ppo_long.py` → `ppo_timed.py` → `ppo_actor.py` + `ppo_learner.py`, with `pipeline_state.py`, `rollout.py`, `rollout_shard.py`, `behavior_weights.py`, `encounter_replay.py`, `checkpoint_files.py`, `checkpoint_inventory.py`, `monitor_preflight.py`, and `critic_local.py`.
- **Shared Schema 10–13 models:** `schema10_features.py`, `schema10_effects.py`, `schema10_torch.py`, `schema10_credit.py`, `schema10_actor.c` (extended by `schema11_*`, `schema12_*`, `schema13_*`), plus `settings.py`, `certified.py`, `root_signals.py`, `root_roles.py`, `public_odds.py`, `policy_options.py`, `prior_withdrawal.py`.
- **PIMC & host patches:** `pimc_*.py` and `patch-v0114/`.
- **Historical design notes in this directory:** [check_hand_damage_host.md](check_hand_damage_host.md), [direct_smith.md](direct_smith.md), [end_turn_projection.md](end_turn_projection.md), [hand_damage.md](hand_damage.md), [map_context.md](map_context.md), [pimc_search_yield.md](pimc_search_yield.md), [potion_choices.md](potion_choices.md).

See [docs/archive/README.md](../../../docs/archive/README.md) for archived Schema 13 and PIMC experiment reports.
