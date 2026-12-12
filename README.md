# STS2ML

Online reinforcement learning for **Slay the Spire 2** (**Silent, Ascension 10**, patch **v0.114.0**), trained directly against a patched headless C# game host on a Windows ROCm workstation (AMD RX 9070 XT).

## Current active system

The active pipeline trains a **Schema 13** (`4` layers × `256` width × `8` heads, ~`3.19M` parameters, FP32) entity-transformer policy/value model with **59-bin HL-Gauss critics** (`[-2, 14]`) and **5 GPU-only auxiliary heads**, using online PPO over whole Silent A10 runs on `act_list=seeded` (**Overgrowth** + **Underdocks**). Schema 13 adds option-conditioned deck attention for card rewards, shops, and rest sites, plus a normalized context residual.

| Component | Active location / setting |
| --- | --- |
| Active PPO codebase | [`experiments/silent_online/public_ppo/`](experiments/silent_online/public_ppo/) |
| Supervisor & training loop | `ppo_long.py` (Windows job-object supervisor & segment recovery) → `ppo_timed.py` → `ppo_actor.py` + `ppo_learner.py` |
| Active C# headless runtime | [Active Main Run](AGENTS.md#active-main-run) (`Sts2Headless.dll`, v0.114.0 `parity4` host using the shared Schema 12/13 observation format) |
| Native CPU actor DLL | `artifacts/public-ppo-schema13-fp32/schema13_actor.dll` with static OpenBLAS AVX-512 and prepacked SGEMM (`PUBLIC_SCHEMA13_INFERENCE=native`, `PUBLIC_SCHEMA13_DLL` set to the absolute DLL path) |
| Topology & rollout mode | **6 actor processes × 4 lanes** (`PUBLIC_ACTOR_LANES=4`, `PUBLIC_HORIZON=512`, **12,288 decisions/generation**) with **1-step overlap** (`PUBLIC_ROLLOUT_MODE=overlap`) between CPU rollouts and the PyTorch ROCm GPU learner |
| Active training run | `artifacts/public-ppo-schema13-v114-main` (EMA warm-start from clean Schema 12 `v9345`) |
| Frozen 192-seed EMA eval | `artifacts/public-ppo-schema10-v114-main/ema-eval/evaluate.py` (`TIME1129_EVAL_0000000`–`0000191`, evaluated on EMA weights) |
| Live dashboard | Sibling repo `../sts2notes` (`server.py` on loopback port **8845**, `/live`, `/api/live`, and lazy `/api/ema-eval?id=...`) |

### Active training configuration & reward weights

For the live single source of truth on current main-run flags, active runtime, DLL, and reward weights, see [`AGENTS.md`](AGENTS.md) (and [`docs/windows-workstation.md`](docs/windows-workstation.md) for resuming and `--half-speed` pacing):

- **Optimizer & schedule** — FP32 Adam (`PUBLIC_LEARNER_BF16=0`, `PUBLIC_LINEAR_BF16=0`), `--lr 0.00005`, 2 PPO epochs, `PUBLIC_MINIBATCH=512` (48 Adam steps/generation), and EMA decay `0.999`. The live supervisor runs at full speed with Normal Windows priority. The code defaults to horizon `128` and minibatch `256`.
- **Critics, auxiliary heads & entropy** — Both critics use 59 HL-Gauss bins over `[-2, 14]` (`critic_weight = 3 * VALUE_SIGMA**2 ≈ 0.183`). The GPU learner trains auxiliary heads for end-of-combat HP (`0.06`), incoming damage over the next two turns (`0.03`), floors remaining (`0.015`), clearing the next boss (`0.03`), and winning the run (`0.03`). Clean wins and deaths label sampled macro states from prior shards for the last three targets. Entropy bonuses are `0.01` for combat and `0.02` for macro decisions, including map selection.
- **Act & replay mix** — `--act-list seeded` with 10% save-backed Act 3 boss replay and 5% mortality-weighted F1 seed replay. A Boss 1 save carries post-fight HP, potions and deck through Boss 2.
- **Reward weights** in `pipeline_state.py` and `ppo_actor.py` use `REWARD_WEIGHTS = (0.02, 0.05, 4.0, 0.0)`.
  - `+0.02` per floor advance
  - `+0.10` Act 1 clear
  - `+0.50` Act 2 clear
  - `+1.50` first Act 3 boss clear
  - `+4.00` full A10 win
  - `0.00` death
  - `-1.00` penalty at the 3,000-decision `step_limit`, with zero bootstrap. Ordinary replay truncations retain their bootstrap.

### Naming inheritance (Schema 10 → Schema 11 → Schema 12 → Schema 13)

Schemas 11–13 share the Schema 10 base modules.

- `schema10_features.py` defines the base versioned ID table (`schema10_ids.json` + `schema10_ids_v0114.json`), typed fields, and command history encoder imported and extended by `schema11_features.py` and `schema12_features.py` (which adds A10 second-boss context, intent status counts, and extra combat/enemy/hand features).
- `schema10_effects.py` computes local combat/discard/preview effects extended by `schema12_effects.py` (multi-hit Thorns, Envenom, Knife Trap, Retain hand-cap, revive/poison/status lethality, and v0.114 public odds).
- `schema10_actor.c` contains the core packed transformer and inference ABI; `schema12_actor.c` builds on it with Schema 12's input projection, attention-pooled board tokens, 59-bin HL-Gauss critic expectation, and prepacked OpenBLAS SGEMM path (`MAX_BATCH = 4`).
- `schema10_torch.py` (`Net10`, `PackedAttention`, `EMA`) and `schema10_credit.py` (split combat/macro GAE) are shared directly by `schema11_torch.py` (`Net11`), `schema12_torch.py` (`Net12`), `schema12_aux.py`, and `ppo_learner.py`.
- `schema13_features.py`, `schema13_torch.py`, and `schema13_actor.c` extend the Schema 12 stack with deck attention and the context residual. The migration folds the Schema 12 preview gate into the input fields.

## Running tests

The repository uses two Python environments: system **Python 3.14** (`py -3.14`) for the actor/pipeline/EMA-telemetry suite (and Cython v92 kernels), and **`.venv/cpu`** (Python 3.11 with CPU PyTorch) for learner unit tests and the legacy `sts2rl` suite (no GPU required).

```powershell
# Active public_ppo actor/replay/pipeline tests & frozen EMA telemetry (Python 3.14)
$env:PYTHONPATH = "experiments/silent_online/public_ppo"
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "artifacts/public-ppo-schema11-v114-parity4-staging").Path
$env:PUBLIC_MODEL_SCHEMA = "11"
py -3.14 -m pytest experiments/silent_online/public_ppo/test_encounter_replay.py experiments/silent_online/public_ppo/test_pipeline.py tests/test_ema_telemetry.py -q

# PyTorch learner behavior-parity, Schema 12 & learning-rate tests (CPU PyTorch, no GPU)
$env:PUBLIC_MODEL_SCHEMA = "12"
$env:PUBLIC_SCHEMA12_DLL = (Resolve-Path "artifacts/public-ppo-schema12-fp32/schema12_actor.dll").Path
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_behavior_parity.py experiments/silent_online/public_ppo/test_learning_rate.py experiments/silent_online/public_ppo/test_schema12.py -q

# Schema 13 CPU release gates
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path "artifacts/public-ppo-schema13-fp32/schema13_actor.dll").Path
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_schema13.py -q

# Legacy sts2rl package test suite under tests/
.venv/cpu/Scripts/python.exe -m pytest tests --ignore=tests/test_ema_telemetry.py -q
```

Schema 11 integration regressions (`experiments/silent_online/public_ppo/test_schema11_regressions.py`) and runtime-specific C# host tests under [`experiments/silent_online/public_ppo/patch-v0114/`](experiments/silent_online/public_ppo/patch-v0114/) (`test_knowledge_demon.py`, `test_amalgamator.py`, `test_late_acts.py`, `test_skip_select.py`, `test_host_transport.py`) run with `PUBLIC_MODEL_SCHEMA=11` and `PUBLIC_PATCH_RUNTIME` pointing to a built v0.114 runtime directory (and the certified v92 source path unpacked by `certified.py`).

## Live dashboard (`../sts2notes`)

Training telemetry is monitored by the sibling loopback web server in `../sts2notes` (`server.py`, default port **8845**):

```powershell
# Start or stop from ../sts2notes
../sts2notes/start_server.ps1
../sts2notes/stop_server.ps1
```

`sts2notes/live_training.py` tails `segments.jsonl`, `metrics-*.jsonl`, and `episodes-*.jsonl` from `artifacts/public-ppo-schema13-v114-main` in read-only mode. The dashboard includes Schema 9/10/11/12 history and retains Schema 12 decisions, wins, and EMA evaluations. Live state is available at `http://127.0.0.1:8845/sts2notes/api/live`, the dashboard at `/sts2notes/live`, and full frozen EMA evaluations at `/sts2notes/api/ema-eval?id=<eval_id>`.

## Documentation map

- [`AGENTS.md`](AGENTS.md) — Live single source of truth for the active main run (flags, runtime, DLL, reward weights, test commands, and safety/maintenance rules).
- [`docs/architecture.md`](docs/architecture.md) — End-to-end architecture of the online PPO stack, C# host, native actor, ROCm learner, parity checks, seed replay, EMA eval, and `sts2notes` integration.
- [`docs/pimc_v2_design.md`](docs/pimc_v2_design.md) — Design specification for the zero-cheat PIMC v2 combat search evaluator (batched native DLL, Sequential Halving, world sampler, and paired A/B evaluation).
- [`docs/schema13-experiments.md`](docs/schema13-experiments.md) — Silent A10 experiments, including how to test asynchronous search feedback in an isolated PPO run and measure the resulting policy without search.
- [`docs/windows-workstation.md`](docs/windows-workstation.md) — Windows RX 9070 XT environment setup, ROCm profile, `--half-speed` supervision, and workstation history.
- [`docs/ideas.md`](docs/ideas.md) — Future ideas & backlog (PIMC, auxiliary heads, larger models, HL-Gauss, and previously ruled-out optimizations).
- [`experiments/silent_online/public_ppo/README.md`](experiments/silent_online/public_ppo/README.md) — Detailed historical notes on the Schema 7 → 8 → 9 → 10 public observation evolution and throughput benchmarks.

## Earlier tracks & legacy code

Before moving to whole-run online PPO in `experiments/silent_online/public_ppo/`, STS2ML went through two earlier research tracks that remain in the repository for reference and reproducibility:

1. **Offline card-reward imitation & Act 1 micro distillation (`src/sts2rl/`, `scripts/legacy/`, `docs/archive/`):**
   - Spire Codex replay importer, offline behavioral cloning (`sts2rl` CLI), and early Act 1 Monte Carlo / DAgger micro-training (`src/sts2rl/micro.py`, `act1.py`, `act1_evaluation.py`, `aggregation.py`, `teacher.py`, `search.py`, `adapters/divine.py`, `adapters/spire_codex.py`). Active C# host patches (`scripts/headless/*`, `scripts/headless-*.patch`) and `scripts/estimate-silent-causal.py` remain at the top level of `scripts/`.
   - Historical write-ups live in [`docs/archive/`](docs/archive/): [`data.md`](docs/archive/data.md), [`micro-training.md`](docs/archive/micro-training.md), [`act1-training.md`](docs/archive/act1-training.md), [`headless-options.md`](docs/archive/headless-options.md), [`game-integration.md`](docs/archive/game-integration.md), [`divine-beta-assessment.md`](docs/archive/divine-beta-assessment.md), [`public-data-audit.md`](docs/archive/public-data-audit.md), and [`verification.md`](docs/archive/verification.md).
2. **Certified v92 tactical combat search & turn planning (`combat_search_v2` / `turn_planning`):**
   - An earlier search-based tactical solver and turn planner (tagged `archive/combat-search-v2-v92` at `9fa35b1`, preserved in `artifacts/csv44dev-v92-certification/`, and unpacked on demand by `experiments/silent_online/public_ppo/certified.py`, which still supplies the digest-pinned `sts2rl.native` bridge and `MacroMemory` / `root_signals` projections).
   - Early exploratory Schema 7–9 / BC / HL-Gauss scripts formerly in `experiments/silent_online/` have been archived outside the repository under `../STS2ML-archive/silent_online_early/`.

## License & notice

Project code is licensed under MIT (`LICENSE`). No game binaries, artwork, decompiled game code, or raw player datasets are committed to Git. Independent research software, unaffiliated with Mega Crit.
