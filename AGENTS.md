# AGENTS.md — STS2ML Agent Guide & Live Run Truth

> **Maintenance Rule (MANDATORY):** This file is the **single source of truth** for the active main training run. Whenever you change main-run flags, learning rate, replay mix, active C# runtime, native actor DLL, or reward weights, you **MUST** update the `Active Main Run` section below (and any active scheduled monitoring jobs) in the same step.

## Active Main Run

- **Git branch:** `main`
- **Training directory:** `artifacts/public-ppo-schema12-v114-main` (supervised by `experiments/silent_online/public_ppo/ppo_long.py` → `ppo_timed.py` → `ppo_actor.py` + `ppo_learner.py`)
- **Active C# headless runtime:** `artifacts/public-ppo-schema11-v114-parity4-staging` (`Release` / `FullOpts` with `DOTNET_TieredCompilation=0`, `v0.114.0`, parity4 host with Schema 12 observation support)
- **Active native CPU actor DLL:** `artifacts/public-ppo-schema12-fp32/schema12_actor.dll` (`PUBLIC_SCHEMA12_INFERENCE=native`, `PUBLIC_SCHEMA12_DLL` set to the absolute DLL path)
- **Topology & precision:** 6 actors × 4 lanes (`PUBLIC_ACTOR_LANES=4`), `PUBLIC_HORIZON=512` (12,288 decisions/gen), 1-step overlap (`PUBLIC_ROLLOUT_MODE=overlap`), FP32 Adam (`PUBLIC_LEARNER_BF16=0`, `PUBLIC_LINEAR_BF16=0`), 2 PPO epochs, `PUBLIC_MINIBATCH=512` (48 updates/gen), EMA decay `0.999`.
- **Current key flags:** `--continue --generations 200000 --seconds 86400 --schema 12 --layers 4 --width 256 --heads 8 --act-list seeded --lr 0.00005 --replay-fraction 0.10 --replay-save-backed --replay-boss-only --replay-min-act 3 --seed-replay-fraction 0.05 --seed-replay-min-act 3 --seed-replay-max-uses 1 --seed-replay-window 8192 --seed-replay-min-visits 8` (full speed, Normal Windows priority). Save-backed Act 3 Boss 1 replay continues through Boss 2 on the same host state.
- **Recovery checkpoint:** Restored the pre-migration `v9345` backup and refit its raw and EMA HL-Gauss critics with the original preview gates (`0.033485` raw, `0.032488` EMA). Reset Adam for `value` and `value_bias`. The first rollout uses `v9345` behavior because the pruned `v9344` pin is unavailable. Degraded checkpoints and the `v10792` EMA evaluation are archived under `failed-v9345-unblock/`.
- **PPO objective and diagnostics:** The value and macro continuation critics each use 59 HL-Gauss bins over `[-2, 14]` (`critic_weight = 3 * VALUE_SIGMA**2 ≈ 0.183`). The GPU learner trains five auxiliary heads for end-of-combat HP (`0.06`), incoming damage over the next two rounds (`0.03`), floors remaining (`0.015`), clearing the next boss (`0.03`) and winning the run (`0.03`). Clean episode outcomes supply the last three targets for sampled macro states from earlier shards. Entropy is `0.01` for combat and `0.02` for macro decisions, including map selection. Generation metrics include `hl_gauss_loss`, `aux_backfill_rows` and pre-clip gradient norms. Macro clip fraction uses decisions with at least two legal actions.
- **Reward weights:** `REWARD_WEIGHTS = (0.02, 0.05, 4.0, -1.0)` in `pipeline_state.py` / `ppo_actor.py` (`+0.02`/floor, `+0.10` Act 1 clear, `+0.50` Act 2 clear, `+1.50` first Act 3 boss clear, `+4.00` full A10 win, `-1.00` death).
- **Naming inheritance:** `schema10_features.py`, `schema10_effects.py`, `schema10_actor.c`, `schema10_torch.py`, and `schema10_credit.py` are shared base modules in the Schema 11 and 12 implementation. Keep these names stable while training runs.
- **Live dashboard:** Sibling repo `../sts2notes` (`server.py`, port `8845`, `http://127.0.0.1:8845/sts2notes/api/live` & `/live`). Do not remove the historical runs it reads (`public-ppo-schema9-curve320`, `public-ppo-schema9-night1201`, `public-ppo-schema10-128-2h`, `public-ppo-schema10-v114-10h`, `public-ppo-schema10-v114-main`, `public-ppo-schema11-v114-main`) or `data/v0.111.0/sts2.fun/` + `data/v0.111.0/silent-a10/sts2-fun-*.json`.

## Verification & Test Commands

Run CPU-only tests without touching the GPU learner:

```powershell
# Actor / replay / pipeline / frozen EMA telemetry (Python 3.14, including native save replay)
$env:PYTHONPATH = "experiments/silent_online/public_ppo"
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "artifacts/public-ppo-schema11-v114-parity4-staging").Path
$env:PUBLIC_MODEL_SCHEMA = "11"
py -3.14 -m pytest experiments/silent_online/public_ppo/test_encounter_replay.py experiments/silent_online/public_ppo/test_pipeline.py tests/test_ema_telemetry.py -q

# PyTorch learner parity, learning rate and Schema 12 tests (CPU PyTorch, no GPU)
$env:PUBLIC_MODEL_SCHEMA = "12"
$env:PUBLIC_SCHEMA12_DLL = (Resolve-Path "artifacts/public-ppo-schema12-fp32/schema12_actor.dll").Path
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_behavior_parity.py experiments/silent_online/public_ppo/test_learning_rate.py experiments/silent_online/public_ppo/test_schema12.py -q

# Staged Schema 13 only. Rebuild the isolated DLL, then verify both archived policies.
& ./experiments/silent_online/public_ppo/build-schema10-actor.ps1 -Schema 13 -Target SKYLAKEX -Prepack -ReuseOpenBLAS
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path "artifacts/public-ppo-schema13-fp32/schema13_actor.dll").Path
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_schema13.py -q

# Legacy sts2rl suite
.venv/cpu/Scripts/python.exe -m pytest tests --ignore=tests/test_ema_telemetry.py -q
```

## Safety Rules

1. **Single GPU job:** Never run two GPU training or GPU evaluation jobs simultaneously (the RX 9070 XT runs the live learner).
2. **Graceful stops only:** Always pause or stop training by creating the `STOP` file in the run directory (`artifacts/public-ppo-schema12-v114-main/STOP`), never by hard-killing the supervisor unless hung.
3. **No unrequested pushes:** Commit locally on `main`; never run `git push` unless explicitly asked by the user.
4. **Windows NTFS junctions:** Runtime directories under `artifacts/` contain junctions pointing into `artifacts/tools/` and `artifacts/upstreams/sts2-cli/`. Never recursively delete directories with tools that follow junctions; remove reparse points without descending into them.
