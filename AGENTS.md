# AGENTS.md — STS2ML Agent Guide & Live Run Truth

> **Maintenance Rule (MANDATORY):** This file is the **single source of truth** for the active main training run. Whenever you change main-run flags, learning rate, replay mix, active C# runtime, native actor DLL, or reward weights, you **MUST** update the `Active Main Run` section below (and any active scheduled monitoring jobs) in the same step.

## Active Main Run

- **Git branch:** `main`
- **Training directory:** `artifacts/public-ppo-schema12-v114-main` (supervised by `experiments/silent_online/public_ppo/ppo_long.py` → `ppo_timed.py` → `ppo_actor.py` + `ppo_learner.py`)
- **Active C# headless runtime:** `artifacts/public-ppo-schema11-v114-parity4-staging` (`Release` / `FullOpts` with `DOTNET_TieredCompilation=0`, `v0.114.0`, parity4 host with Schema 12 observation support)
- **Active native CPU actor DLL:** `artifacts/public-ppo-schema12-fp32/schema12_actor.dll` (`PUBLIC_SCHEMA12_INFERENCE=native`, `PUBLIC_SCHEMA12_DLL` set to the absolute DLL path)
- **Topology & precision:** 6 actors × 4 lanes (`PUBLIC_ACTOR_LANES=4`, 24 lanes × horizon 128 = 3,072 decisions/gen), 1-step overlap (`PUBLIC_ROLLOUT_MODE=overlap`), FP32 Adam (`PUBLIC_LEARNER_BF16=0`, `PUBLIC_LINEAR_BF16=0`, 2 PPO epochs, minibatch 256, EMA decay `0.999`)
- **Current key flags:** `--continue --generations 200000 --seconds 86400 --schema 12 --layers 4 --width 256 --heads 8 --act-list seeded --lr 0.00005 --replay-fraction 0.0 --seed-replay-fraction 0.10 --seed-replay-min-act 3 --seed-replay-max-uses 1 --seed-replay-window 8192 --seed-replay-min-visits 8` (full speed, Normal Windows priority). Started at `v0` from Schema 11 EMA checkpoint `v167769`. Migrated `v9345` to enable combat previews and distill both critics into a trainable head for the raw and EMA weights.
- **PPO objective and diagnostics:** The value and macro continuation critics each use 59 HL-Gauss bins over `[-2, 14]` (`critic_weight = 3 * VALUE_SIGMA**2 ≈ 0.183`). The GPU learner trains five auxiliary heads for end-of-combat HP (`0.06`), incoming damage over the next two rounds (`0.03`), floors remaining (`0.015`), clearing the next boss (`0.03`) and winning the run (`0.03`). Entropy coefficients are `0.01` for combat and `0.04` for all macro decisions (including map selection). Generation metrics include `hl_gauss_loss` and the final minibatch's pre-clip L2 norms for the policy, value and auxiliary gradients. Macro clip fraction uses decisions with at least two legal actions. The migration restart uses `PUBLIC_FULL_DIAGNOSTICS_THROUGH=9360` to log both clip fractions for its first 15 updates.
- **Reward weights (`fc49d4e`):** `REWARD_WEIGHTS = (0.05, 0.25, 5.0, -1.0)` in `pipeline_state.py` / `ppo_actor.py` (`+0.05`/floor, `+0.50` Act 1 clear, `+1.25` Act 2 clear, `+2.00` 1st Act 3 boss clear, `+5.00` full A10 win, `-1.00` death)
- **Naming inheritance:** `schema10_features.py`, `schema10_effects.py`, `schema10_actor.c`, `schema10_torch.py`, and `schema10_credit.py` are shared base modules in the Schema 11 and 12 implementation. Keep these names stable while training runs.
- **Live dashboard:** Sibling repo `../sts2notes` (`server.py`, port `8845`, `http://127.0.0.1:8845/sts2notes/api/live` & `/live`). Do not remove the historical runs it reads (`public-ppo-schema9-curve320`, `public-ppo-schema9-night1201`, `public-ppo-schema10-128-2h`, `public-ppo-schema10-v114-10h`, `public-ppo-schema10-v114-main`, `public-ppo-schema11-v114-main`) or `data/v0.111.0/sts2.fun/` + `data/v0.111.0/silent-a10/sts2-fun-*.json`.

## Verification & Test Commands

Run CPU-only tests without touching the GPU learner:

```powershell
# Actor / replay / pipeline / frozen EMA telemetry (Python 3.14)
$env:PYTHONPATH = "experiments/silent_online/public_ppo"
py -3.14 -m pytest experiments/silent_online/public_ppo/test_encounter_replay.py experiments/silent_online/public_ppo/test_pipeline.py tests/test_ema_telemetry.py -q

# PyTorch learner parity & learning-rate tests (CPU PyTorch, no GPU)
$env:PYTHONPATH = "experiments/silent_online/public_ppo"
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_behavior_parity.py experiments/silent_online/public_ppo/test_learning_rate.py -q

# Legacy sts2rl suite
.venv/cpu/Scripts/python.exe -m pytest tests --ignore=tests/test_ema_telemetry.py -q
```

## Safety Rules

1. **Single GPU job:** Never run two GPU training or GPU evaluation jobs simultaneously (the RX 9070 XT runs the live learner).
2. **Graceful stops only:** Always pause or stop training by creating the `STOP` file in the run directory (`artifacts/public-ppo-schema12-v114-main/STOP`), never by hard-killing the supervisor unless hung.
3. **No unrequested pushes:** Commit locally on `main`; never run `git push` unless explicitly asked by the user.
4. **Windows NTFS junctions:** Runtime directories under `artifacts/` contain junctions pointing into `artifacts/tools/` and `artifacts/upstreams/sts2-cli/`. Never recursively delete directories with tools that follow junctions; remove reparse points without descending into them.
