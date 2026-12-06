# Architecture

This document describes the active **Schema 11 online PPO** architecture for **Slay the Spire 2 (Silent A10, v0.114.0)** in [`experiments/silent_online/public_ppo/`](../experiments/silent_online/public_ppo/), along with its runtime boundaries, verification invariants, live monitoring integration, and earlier legacy tracks.

## End-to-end overview

```text
+-----------------------------------------------------------------------------+
| ppo_long.py (Windows supervisor: Job Object kill-on-close, RAM guard,       |
|              segment restarts, --half-speed BelowNormal + 675 dec/s pacing) |
+--------------------------------------+--------------------------------------+
                                       | spawns _segment -> ppo_timed.py
         +-----------------------------+-----------------------------+
         |                                                           |
         v                                                           v
+----------------------------------------+    +------------------------------------+
| 6 x Actor processes (ppo_actor.py /    |    | 1 x ROCm Learner process           |
| TimedActor, Python 3.14)               |    | (ppo_timed.py learner ->           |
|  - 4 lanes/actor = 24 lanes total      |    |  ppo_learner.py, .venv/rocm Py3.11)|
|  - Each lane owns 1 C# Sts2Headless    |    |  - Net11 (4x256x8 FP32, ~3.05M)    |
|    (.NET 9 Release/FullOpts, v0.114)   |    |  - Packed ROCm SDPA                |
|  - Dynamic micro-batching (1..4 lanes) |    |  - 2 PPO epochs, minibatch 256     |
|    into schema11_actor.dll (OpenBLAS   |    |  - Adam + EMA shadow (decay 0.999) |
|    AVX-512 + prepacked SGEMM)          |    |  - Strict behavior parity check    |
|  - Writes g<gen>-actor<id>.npz shards  |    |  - Publishes aligned mmap v<N>.npz |
+--------------------+-------------------+    +------------------+-----------------+
                     |                                           |
                     +---- 1-step overlap (rollout g uses W[g-1] while GPU --------+
                           updates W[g-1] -> W[g] on rollout g-1 shards)
```

Read-only telemetry flows out-of-band:
- `segments.jsonl`, `metrics-*.jsonl`, `episodes-*.jsonl`, and `ema-eval-*.json` under `artifacts/public-ppo-schema11-v114-main/` are tailed incrementally by `../sts2notes/live_training.py` and served via `../sts2notes/server.py` (port `8845`).
- Frozen **192-seed EMA evaluations** (`artifacts/public-ppo-schema10-v114-main/ema-eval/evaluate.py`) load `ema__*` weights from published `v<N>.npz` checkpoints in a separate offline process and write `ema-eval-v<N>.json` / `ema-eval-latest.json`.

---

## 1. Headless C# host (`kd-staging` / `EngineProbe`)

The simulator is a patched checkout of `sts2-cli` (`Sts2Headless`) built by [`experiments/silent_online/public_ppo/patch-v0114/build.ps1`](../experiments/silent_online/public_ppo/patch-v0114/build.ps1) against the locally installed Steam **v0.114.0** assembly (`commit a7b9a9c0`, verified by SHA-256).

- **Active runtime:** `artifacts/public-ppo-schema11-v114-kd-staging`.
- **Build configuration:** Built in **`Release` (`FullOpts`)** for Schema 11 (`-Schema11` flag in `build.ps1`, resolved by `settings.runtime_host`), applying the base headless patches plus the v0.114 patch series (`headless.patch`, `headless-a10.patch`, `headless-lifetime.patch`, `headless-upgrade-preview.patch`, `headless-amalgamator.patch`, `headless-speed.patch`, `headless-late-acts.patch`, `headless-shop-entry.patch`, `headless-schema11.patch`, `headless-knowledge-demon.patch`, and `Schema11Selection.cs`).
- **Integrity verification:** Before any segment starts, `ppo_timed.verify_runtime` validates `runtime.json` (`observation_schema == 11`, `patch == "v0.114.0"`, patched `lib/sts2.dll` digest against `schema10_ids_v0114.json`, junction identity, and every listed file's SHA-256).
- **Qualification (`EngineProbe`):** `tests/EngineProbe/Program.cs` inside the runtime (and Python tests in `patch-v0114/test_knowledge_demon.py`, `test_amalgamator.py`, `test_late_acts.py`, `test_skip_select.py`, `test_host_transport.py`) qualifies tricky engine interactions—including Knowledge Demon combat card-selection prompts, Amalgamator, Parasol resets, and late-act transitions—in the Release host before promoting a runtime to training.
- **Public-information boundary:** The host exports only public player-visible state (`PowerModel.IsVisible`, `DisplayAmount`, physical potion slots, upgrade previews, unordered combat piles, selection kinds/sources). Hidden draw order, RNG seeds, and future enemy rolls are never exposed to the policy or value heads.
- **Act progression (`act_list=seeded`):** Under `PUBLIC_ACT_LIST=seeded`, Act 1 deterministically branches between **Overgrowth** and **Underdocks** based on the run seed, followed by Hive (Act 2) and Glory (Act 3, with the A10 double boss).

---

## 2. Observation encoding, Schema 11 model, and naming inheritance

Schema 11 reuses and extends Schema 10 modules rather than duplicating them:

- **Shared Schema 10 base:** `schema10_features.py` (versioned frozen ID catalog `schema10_ids.json` + `schema10_ids_v0114.json`, `id_version=3`, typed numeric fields, 16-command public history), `schema10_effects.py` (local combat/discard/preview heuristics and reliability flags), `schema10_credit.py` (split combat/macro GAE), `schema10_torch.py` (`Net10`, `PackedAttention`, `EMA`), and `schema10_actor.c` (packed transformer core and inference ABI).
- **Schema 11 extensions (`schema11_features.py`, `schema11_model.py`, `schema11_torch.py`, `schema11_actor.c`):**
  - Adds card-selection context (`smith`, `remove`, `discard`, `retain`, `transform`, `duplicate`, `enchant`), 24 v0.114 enchantment flags, upgrade-preview deltas (`delta_*`), added/removed keyword flags, and `delta_cards` (total **225** dense fields, **197** roles, **1,736** model IDs in v0.114).
  - Replaces uniform child mean-pooling on `deck`, `draw_pile`, `discard_pile`, and `player` with learned query-gated **attention pooling** (`pool_query`) and splits composite pools (`enemy` intents vs powers, `equipment` relics vs potions, `macro` odds vs other children).
  - Active configuration: **4 pre-norm transformer layers**, width **256**, **8 attention heads** (`32` channels/head), **3,049,732 parameters** in strict **FP32** (`Net11.forward` rejects BF16).
  - **Dual combat/macro heads:** Separate policy heads (`policy_in`, `policy_bias`, `policy_out`, `policy_offset`) and value heads (`value`, `value_bias`) for combat vs macro decisions. Policy logits combine candidate embeddings, bound card and target board tokens, global board+history context, and action priors.

---

## 3. Supervisor, 6×4 actors, and native AVX-512 DLL

- **Supervisor (`ppo_long.py`):**
  - Places the entire subprocess tree (`_segment`, actors, `.NET` hosts, ROCm learner) in a Windows Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so no orphan processes survive a crash or stop.
  - Monitors system available physical RAM and commit charge every 2 s and triggers clean boundary restarts on memory pressure, scheduled intervals, or a `STOP` file.
  - Supports `--half-speed`, which sets `BELOW_NORMAL_PRIORITY_CLASS` on the job object and paces cycles at `675` decisions/s without accumulating burst credit.
  - Records every segment span in `segments.jsonl` and validates checkpoint boundaries (`boundary-<gen>.json`, `v<gen>.npz`, `v<gen-1>.npz`, `opt-<gen>.pt`) on resume.
- **Actor topology (`ppo_timed.py` + `ppo_actor.py`):**
  - Runs **6 actor processes × 4 lanes = 24 lanes** (`PUBLIC_ACTOR_LANES=4`, horizon `128` → **3,072 unique decisions/generation**). Each lane runs in its own worker thread inside the actor process and drives one persistent `Sts2Headless` process via the digest-pinned `sts2rl.native` bridge (`rollout.py` / `certified.py`).
  - Ready lane inference requests are dynamically coalesced into micro-batches of size `1..4` (`MAX_BATCH = 4`) on the actor's inference thread.
  - Isolated host errors during rollout or segment restore (`b8d85cd`) cut the trajectory cleanly at the last valid inference state, emit a `host_error` receipt, and recycle the lane without aborting the segment (bounded by `GENERATION_FAULT_LIMIT = 12` per generation and `MAX_SEGMENT_RESTORE_FAILURES = 2` on restore).
- **Native CPU actor (`schema11_actor.c` + `schema10_actor.c`, `schema11_native.py`):**
  - Built by `build-schema10-actor.ps1 -Schema 11 -Target SKYLAKEX/COOPERLAKE -Prepack` against static single-threaded OpenBLAS 0.3.29.
  - Uses AVX-512 kernels and **prepacked SGEMM** (`schema11_pack_weights` via `sgemm_itcopy` / `sgemm_oncopy` / `sgemm_kernel`) plus a 2,048-slot record embedding cache.
  - Behavior weights are published by the learner via `behavior_weights.py` as 64-byte-aligned uncompressed `.npz` archives and read directly through `mmap` (`open_shared` with Windows `FILE_SHARE_READ | FILE_SHARE_DELETE`), avoiding redundant deserialization copies across all 6 actors.

---

## 4. ROCm PPO learner, 1-step overlap, and parity checks

The learner runs in a dedicated `.venv/rocm` Python 3.11 subprocess (`ppo_timed.py learner` → `ppo_learner.py`) on the AMD RX 9070 XT (`cuda:0`, FP32).

- **1-step overlap (`PUBLIC_ROLLOUT_MODE=overlap`):**
  - Rollout `g` is collected with behavior weights `W[g-1]` concurrently while the GPU learner updates `W[g-1] → W[g]` from rollout `g-1` shards.
  - Every actor shard (`g<gen>-actor<id>.npz`) carries a signed `Rollout(rollout_id, behavior_version, behavior_sha)` header validated on prefetch (`ThreadPoolExecutor(4)`) and update.
  - On checkpoint boundaries, `boundary-<gen>.json` pins SHA-256 digests of both `v<gen>.npz` (`current`) and `v<gen-1>.npz` (`previous`) so restarts preserve exact 1-step lag semantics.
- **Reward shaping (`fc49d4e`) and split credit assignment (`schema10_credit.py`):**
  - Per-step reward components `(floor_delta, boss_units, win, death)` are dotted with `REWARD_WEIGHTS = (0.05, 0.25, 5.0, -1.0)`: `+0.05` floor, `+0.50` Act 1 clear, `+1.25` Act 2 clear, `+2.00` Act 3 boss #1 clear (`af430ae` + `fc49d4e`), `+5.00` win, `-1.00` death.
  - `split_advantages` runs separate GAE chains (`γ = 0.995`, `λ = 0.95`) on the combat and macro decision clocks, standardizes advantages separately per domain, and uses separate entropy bonuses (`0.01` combat, `0.05` macro) plus an auxiliary macro continuation value target on combat steps.
- **Packed attention & FP32 updates:**
  - `Net10` / `Net11` uses `PackedAttention` (`torch.ops.aten._efficient_attention_forward` / `_backward`) over unpadded variable-length boards in FP32, performing 2 PPO epochs with minibatch size `256` (24 Adam steps/generation). Learning rate overrides (`--lr`, `7b5ec97`) apply cleanly on top of restored Adam state (`opt-<gen>.pt`).
  - Before stepping Adam, loss and gradient norm are checked for finiteness.
- **Strict behavior parity + borderline NumPy cross-check (`f11ef81`):**
  - On diagnostic generations (start, stop, checkpoint boundaries, and every 16 generations), the learner evaluates the exact behavior policy (`W[g-1]` in overlap mode) on the collected batch and compares `logp`, `value`, and `macro_v` against the actor's recorded outputs.
  - Any non-finite error (`a531566`) or error `≥ 1e-4` (for `value` / `macro_v`) or `> 1e-3` (for Schema 11 `logp`) raises immediately and aborts the update.
  - For Schema 11 borderline `logp` discrepancies in `[1e-4, 1e-3]` (from FP32 rounding differences between ROCm SDPA and OpenBLAS AVX-512), `behavior_parity` re-runs the exact row through the independent FP32 NumPy reference (`schema11_model.infer_numpy`), logs a warning, and requires finite deltas `< (5e-4, 1e-4, 1e-4)` against the actor before accepting the batch.
- **EMA weights:**
  - `EMA` (`decay = 0.999`) updates via `torch._foreach_lerp_` after every Adam step (`ema_steps == generation × 24`) and exports `ema__*` tensors in one host transfer (`export_pair`) alongside raw weights into `v<N>.npz`.

---

## 5. Mortality-weighted seed replay (`4287007`)

To give the policy denser late-game practice without corrupting macro decision trajectories:

- **Seed replay (`encounter_replay.py`, `SeedReplayPool`):**
  - Tracks a sliding window (`--seed-replay-window 8192`) of combat encounters across all actors via a multiprocessing manager.
  - When a fresh run dies in combat at `act >= --seed-replay-min-act` (currently `2`), its verified seed is eligible for replay up to `--seed-replay-max-uses` times (currently `1`).
  - Sampling weight per `(act, room, encounter)` key with at least `--seed-replay-min-visits` (`8`) visits is proportional to `((deaths + 1) / (visits + 10))²` — focusing replay budget on high-mortality Act 2/3 encounters while replaying from Floor 1 (`origin="seed"`) so macro drafting and routing remain consistent.
  - Currently active at `--seed-replay-fraction 0.10`, while mid-run encounter-fork replay is disabled (`--replay-fraction 0.0`).
  - Pool state is snapshotted at the idle actor barrier alongside lane snapshots so segment restarts preserve exact replay state.

---

## 6. Frozen 192-seed EMA evaluation & `sts2notes` integration

- **Frozen EMA evaluation (`artifacts/public-ppo-schema10-v114-main/ema-eval/evaluate.py`):**
  - Evaluates a checkpoint's `ema__*` weights on the fixed 192-seed panel `TIME1129_EVAL_0000000`–`0000191` using the same `TimedActor` / `Sts2Headless` stack.
  - Reports progression metrics (mean/median floor, Act 1 / Act 2 / Act 3 boss #1 clears (`cfd1583`), full wins, Overgrowth vs Underdocks splits), encounter mortality, shop/card/potion counterfactual valuations, paired event telemetry (`4287007`), and fixed-checkpoint macro value calibration (`d816588`).
  - Writes `ema-eval-v<N>.json` and updates `ema-eval-latest.json` inside the run directory.
- **`sts2notes` live dashboard (`../sts2notes`):**
  - `server.py` (loopback HTTP on port **8845**) starts a background `LiveTraining` thread (`live_training.py`) that incrementally tails `STS2ML/artifacts/public-ppo-schema11-v114-main` (every 10 s) and caches historical milestones (`public-ppo-schema9-*`, `public-ppo-schema10-128-2h`, `public-ppo-schema10-v114-10h`, `public-ppo-schema10-v114-main`).
  - `GET /api/live` returns the compact live dashboard payload (training liveness, throughput, RAM/dotnet usage, rolling episode window, PPO health, latest EMA eval summary, and a lightweight `ema_evals` metadata index).
  - `GET /api/ema-eval?id=<id>` lazily serves the full JSON for any indexed historical or current EMA evaluation (e.g. `s11-v97012-seeded`), keeping `/api/live` small and fast.

---

## 7. Historical / legacy tracks

Two earlier architectural tracks remain in the repository for provenance and reference:

1. **Offline replay imitation & Act 1 micro-distillation (`src/sts2rl/`):**
   - A ~0.9M-parameter set-attention model (`src/sts2rl/model.py`, `encoding.py`, `training.py`) trained by behavioral cloning on Spire Codex v0.111.0 card-reward replays (`adapters/spire_codex.py`), plus an experimental Act 1 Monte Carlo rollout teacher and DAgger student pipeline (`micro.py`, `act1.py`, `aggregation.py`, `teacher.py`, `search.py`).
   - Kept intact with its unit tests (`tests/`) and documentation (`docs/data.md`, `docs/micro-training.md`, `docs/act1-training.md`), but not used by the active PPO trainer.
2. **Certified v92 tactical combat search & turn planning (`combat_search_v2` / `turn_planning`):**
   - Preceded end-to-end neural PPO by combining a Cython-accelerated tactical combat search (`combat_search_v2`, beam/tree search with determinized draw sampling) and turn planner (`turn_planning`) against the v0.111.0 headless host.
   - Its frozen source and compiled kernels live in `artifacts/csv44dev-v92-certification/` (commit `9fa35b1986a8e689bbd4b1040bb30c621738a9be`). The active PPO stack does **not** run search or consult teacher rollouts during training or inference, but `experiments/silent_online/public_ppo/certified.py` still unpacks that certified archive to provide the digest-pinned `sts2rl.native` IPC bridge and static public-rule projections (`root_signals.py`, `macro.py`).
