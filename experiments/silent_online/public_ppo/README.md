# Silent online PPO code map

[Project overview](../../../README.md) · [Documentation index](../../../docs/README.md) · [Run settings](../../../docs/windows-workstation.md#run-settings) · [Windows setup](../../../docs/windows-workstation.md)

This directory contains the active **Schema 14** online PPO training loop, evaluation tools, C# host patches (`patch-v0114/`), and legacy Schema 10–13 / PIMC modules. Start with the subsystem that owns the behavior you are inspecting.

> **Maintenance rule:** Update the tables below in place when module ownership changes. Do not prepend chronological micro-updates at the top of this file.

## Active Schema 14 stack

| Subsystem | Key modules | Responsibility |
| --- | --- | --- |
| **Supervision & lifecycle** | `schema14_main.py`, `schema14_retention.py`, `schema14_headroom.py`, `schema14_residency.py` | Publication, supervised recycle, CKPT-02 retention, eval/pressure relief handshake, and learner memory trimming ([schema14_interfaces.md](../../../docs/schema14_interfaces.md), [perf08.md](../../../docs/perf08.md)) |
| **Pipeline & workers** | `schema14_pipeline.py`, `schema14_workers.py`, `schema14_env.py`, `schema14_collect.py`, `schema14_transport.py`, `schema14_shard.py` | 24-lane actor groups, native overlap, shared-memory framed shards, host pipes, and verified clean-host replay |
| **Combat forecasts** | `schema14_aux_*.py`, `schema14_sequence_aux.py` | [AUX-02](../../../docs/schema14-aux234.md) labels, adaptive gradient weighting, migration and restart |
| **Silent sequencing** | `schema14_sequencing.py`, `schema14_sequence_lane.py`, `patch-v0114/OfflineSequencing.cs`, `schema14_sequence_{bundle,migrate,replay,check}.py` | [ARCH-15](../../../docs/schema14-sequencing.md) public previews with selective hand copying, private checkpoint conversion, lane rehearsal and actor parity |
| **Encoding & features** | `schema14_public.py`, `schema14_actions.py`, `schema14_rows.py`, `schema14_rowcache.py`, `schema14_tensor.py`, `schema14_vocab.py`, `schema14_macro.py`, `schema14_cpu.pyx`, `schema14_matrix.pyx` | Public state/action encoding, pinned vocabularies, ARCH-13 map/route features, compiled opt4 packer, and history compression |
| **Model & native/GPU actors** | `schema14_model.py`, `schema14_heads.py`, `schema14_native.py`, `schema14_native.c`, `schema14_overlap.pyx`, `schema14_gfx.py`, `schema14_gfx.hip`, `schema14_gfx_queue.py` | Entity transformer (ARCH-14 mode context), policy/value heads, FP32 native DLL actor, and optional GPU desktop actor |
| **Learner & credit** | `schema14_learner.py`, `schema14_training.py`, `schema14_packed.py`, `schema14_credit.py`, `schema14_value.py`, `schema14_precision.py` | ROCm PPO updates, microbatch accumulation, GAE credit, EMA shadow weights, and precision checks |
| **Practice & curriculum** | `schema14_practice.py`, `schema14_bank.py`, `schema14_curriculum.py`, `schema14_selection.py`, `schema14_save.py`, `schema14_save_bundle.py`, `schema14_human.py`, `schema14_human_pool.py` | `gap16080-v2` solver curriculum, `silent-mix-v2` bank, `human-mix-v3` rosters & boss chains, and manifest-specific save adapters |
| **Evaluation & reporting** | `schema14_eval.py`, `schema14_ema_archive.py`, `schema14_report.py`, `schema14_valuation.py`, `schema14_enemy_audit.py` | Paired sampled/greedy EMA evaluation (`scripts/schema14_eval.ps1`), EMA weight archiving, STS2 Notes reporting, and offline audits |
| **Offline migrations & tools** | `schema14_hl_migrate.py`, `schema14_mode_migrate.py`, `schema14_macro_migrate.py`, `schema14_combat_migrate.py`, `schema14_wire_build.py`, `schema14_speed.py`, `schema14_pilot.py` | One-time checkpoint migrations (REG-10 HL-Gauss, ARCH-12/13/14), Cython/native extension builds, and isolated throughput benchmarks |

## Legacy Schema 10–13 & PIMC modules

These modules remain in this directory for historical reproduction, offline tests, and Omarchy/PIMC tooling. Live Schema 14 training does not import them.

- **Schema 13 loop:** `ppo_long.py` → `ppo_timed.py` → `ppo_actor.py` + `ppo_learner.py`, with `pipeline_state.py`, `rollout.py`, `rollout_shard.py`, `behavior_weights.py`, `encounter_replay.py`, `checkpoint_files.py`, `checkpoint_inventory.py`, `monitor_preflight.py`, and `critic_local.py`.
- **Shared Schema 10–13 models:** `schema10_features.py`, `schema10_effects.py`, `schema10_torch.py`, `schema10_credit.py`, `schema10_actor.c` (extended by `schema11_*`, `schema12_*`, `schema13_*`), plus `settings.py`, `certified.py`, `root_signals.py`, `root_roles.py`, `public_odds.py`, `policy_options.py`, `prior_withdrawal.py`.
- **PIMC & host patches:** `pimc_*.py` and `patch-v0114/`.
- **Historical design notes in this directory:** [check_hand_damage_host.md](check_hand_damage_host.md), [direct_smith.md](direct_smith.md), [end_turn_projection.md](end_turn_projection.md), [hand_damage.md](hand_damage.md), [map_context.md](map_context.md), [pimc_search_yield.md](pimc_search_yield.md), [potion_choices.md](potion_choices.md).

See [docs/archive/README.md](../../../docs/archive/README.md) for archived Schema 13 and PIMC experiment reports.
