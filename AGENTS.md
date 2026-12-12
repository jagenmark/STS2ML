# AGENTS.md — STS2ML Agent Guide & Live Run Truth

> **Maintenance Rule (MANDATORY):** This file is the **single source of truth** for the active main training run. Whenever you change main-run flags, learning rate, replay mix, active C# runtime, native actor DLL, or reward weights, you **MUST** update the `Active Main Run` section below (and any active scheduled monitoring jobs) in the same step.

## Active Main Run

- **Git branch:** `main`
- **Discount factor:** Main training continues from v11801 with `--gamma 1.0` for both combat and macro decisions. Earlier generations used 0.995. GAE lambda is 0.95 for both. Restarts inherit gamma from `train/protocol.json`, and the learner logs `gamma` and `gae_lambda` per update.
- **Completed elite-bonus A/B from v10941:** The +0.02 and 0.00 arms ran to v11197. Main continued with +0.02 until checkpoint v17111.
- **Completed wall-time batch A/B from v12754:** Main continued from the 512/512 control endpoint v13659 at full speed with 16 GiB private RAM and 3 GiB available. The 1024/1024 endpoint v13191 won 52/576 paired eval runs versus 40/576 for control. Its advantage of 2.08 percentage points had a paired 95% bootstrap interval of [-0.52, 4.86], so the prespecified rule retained control. Results are in `artifacts/batch-walltime-ab/20261210-234317/report.json`.
- **Training directory:** `artifacts/public-ppo-schema13-v114-main` (supervised by `experiments/silent_online/public_ppo/ppo_long.py` → `ppo_timed.py` → `ppo_actor.py` + `ppo_learner.py`)
- **Active C# headless runtime:** `artifacts/public-ppo-schema13-v114-fast10` (Release / FullOpts with `DOTNET_TieredCompilation=0`, v0.114.0 parity4). Staged by `patch-v0114/stage-throughput.ps1 -Mode Training -Name public-ppo-schema13-v114-fast10 -ThroughputV5 -FirstTurnSetup -SettleMapEntry`. Migrated at v18884 from `artifacts/public-ppo-schema13-v114-fast9` with `--previous-runtime` once. Future starts use this runtime and `--continue`. Waits for the map entry task before exporting first-turn choices. Includes guarded empty turn callbacks, first-turn setup waits through automatic card play, cached observation export, reusable listener buffers, wakeups on enemy-turn card choices and victories, and waits for Fairy, Lizard Tail and final HP before reporting a loss. The pre-fight labels and save-backed encounter replay use the same host.
- **Active native CPU actor DLL:** `artifacts/public-ppo-schema13-fp32/schema13_tokens5.dll` (`PUBLIC_SCHEMA13_INFERENCE=native`, `PUBLIC_SCHEMA13_DLL` set to the absolute DLL path). FP32 AVX-512 build with `-Schema 13 -Target SKYLAKEX -Prepack -TokenPanels -ReuseOpenBLAS`. The first transformer layer caches exact normalized projections until a weight change. From v17941, the token panel build uses sparse AVX-512 field projections and a 32-wide attention value kernel. From v18354, large action menus select OpenBLAS reduction order per observation. From v18702, softmax uses a bit-checked scalar exponential with a CRT fallback.
- **Topology & precision:** From v18063, both speeds use 6 actors × 4 lanes (`PUBLIC_ACTOR_LANES=4`). Full speed used 8 × 3 from v17941 through v18062. Both run the CPython 3.14 observation encoder (`PUBLIC_SCHEMA13_FASTWIRE=1`, from v18702 build `_schema12_wire_v3` with `build-schema12-wire.ps1`). From v18884 the same script also builds the source-checked role encoder `_root_roles_v1`. Set `PUBLIC_SCHEMA13_GPU_FAST=1` for packed FP32 pooling and 32-part weight gradients on gfx1201. Check `learner_fast_packed` in the metrics. Keep the v15808 batch settings with `PUBLIC_HORIZON=1024` (24,576 decisions/gen), 1-step overlap (`PUBLIC_ROLLOUT_MODE=overlap`), FP32 Adam (`PUBLIC_LEARNER_BF16=0`, `PUBLIC_LINEAR_BF16=0`), 2 PPO epochs, `PUBLIC_MINIBATCH=1024` (48 updates/gen), EMA decay `0.999`.
- **Schema 13 system RAM:** Shared memory was enabled at v17535. From v17719, build `build-schema13-sparse.ps1` for `artifacts/public-ppo-schema13-wire-deps/schema13_sparse2.dll`. With `PUBLIC_SCHEMA13_FASTWIRE=1`, both speeds keep FP32 boards losslessly packed and publish CRC-checked NPZ shards in local Windows shared memory. The learner gathers board, history and action fields into pinned minibatches. Inspect `shared_shards` (normally 6), `shard_bytes` and `shard_raw_bytes`. Disk fallback remains available. Half speed waits until the pacing delay ends before prefetch. With less than the uncompressed batch size plus 5 GiB available, overlap defers the next rollout until after the update with the same one-generation policy lag. Check `memory_deferred_rollout`. A half-speed supervisor waits for stable headroom after memory stops and backs off after repeated stops without progress. Full speed keeps immediate prefetch and overlap.
- **Current key flags:** `--continue --private-gib 16 --available-gib 3 --generations 200000 --seconds 86400 --restart-seconds 7200 --schema 13 --layers 4 --width 256 --heads 8 --act-list seeded --lr 0.00005 --gamma 1.0 --replay-fraction 0.12 --replay-save-backed --no-replay-boss-only --replay-min-act 1 --seed-replay-fraction 0.05 --seed-replay-min-act 3 --seed-replay-max-uses 1 --seed-replay-window 8192 --seed-replay-min-visits 8 --act1-elite-bonus 0.0` (full speed from v16974 with normal supervisor priority after half speed at v16915–16973, PUBLIC_PREFIGHT_HEAD=1 since v16538). Use `--continue` for subsequent restarts. From v17719, full-speed segment recycling is every 2 hours instead of 45 minutes. Keep both memory guards enabled. From v11849, save-backed encounter replay admits fights in Acts 1–3 ending in death or ≥35 HP loss. Act 3 boss replays continue through Boss 2 on the same host state. The pre-change weights and protocol are in `artifacts/schema13-act1-replay`.
- **Warm-start checkpoint:** The Schema 13 restart starts at `v0` from clean Schema 12 `artifacts/public-ppo-schema12-v114-main/train/v9345.npz`, converted to `artifacts/public-ppo-schema13-fp32/warm-start-s13-from-s12.npz`. The raw and EMA policies matched exactly before and after conversion in NumPy, CPU Torch, and the native DLL on 512 frozen observations. The `--warm-start-ema` launch seeds the learner and its EMA shadow from the converted EMA weights and starts with fresh Adam state. The original Schema 13 run is archived at `artifacts/public-ppo-schema13-v114-rewardhack-bak`.
- **PPO objective and diagnostics:** The value and macro continuation critics each use 59 HL-Gauss bins over `[-2, 14]` (`critic_weight = 3 * VALUE_SIGMA**2 ≈ 0.183`). The GPU learner trains five auxiliary heads for end-of-combat HP (`0.06`), incoming damage over the next two rounds (`0.03`), floors remaining (`0.015`), clearing the next boss (`0.03`) and winning the run (`0.03`). The online pre-fight head uses exact post-entry encounter labels on fresh map choices, with auxiliary weights 0.01 for death and 0.01 for survivor HP fraction. Its weights and Adam state are saved in the optimizer checkpoint. Keep PUBLIC_PREFIGHT_HEAD=1 on restarts and verify prefight_rows in new metrics. Clean episode outcomes supply the last three targets for sampled macro states from earlier shards. Entropy is `0.01` for combat and `0.02` for macro decisions, including map selection. Generation metrics include `hl_gauss_loss`, `aux_backfill_rows` and pre-clip gradient norms. Macro clip fraction uses decisions with at least two legal actions.
- **Reward weights:** `REWARD_WEIGHTS = (0.02, 0.05, 4.0, 0.0)` in `pipeline_state.py` / `ppo_actor.py` (`+0.02`/floor, `+0.10` Act 1 clear, `+0.50` Act 2 clear, `+1.50` first Act 3 boss clear, `+4.00` full A10 win, `0.00` death). From checkpoint v17111, main disables the Act 1 elite reward with `--act1-elite-bonus 0.0`. Keep it disabled at both speeds. `--continue` inherits the value from `train/protocol.json`. Earlier generations awarded +0.02 per defeated Act 1 elite in fresh live episodes. A live episode that reaches the 3,000-decision `step_limit` incurs `-1.00` and zero bootstrap in both critics. Ordinary replay truncations retain their bootstrap.
- **Naming inheritance:** `schema10_features.py`, `schema10_effects.py`, `schema10_actor.c`, `schema10_torch.py`, and `schema10_credit.py` are shared base modules for Schemas 11–13. Keep these names stable while training runs.
- **Live dashboard:** Sibling repo `../sts2notes` (`server.py`, port `8845`, `http://127.0.0.1:8845/sts2notes/api/live` & `/live`). Do not remove the historical runs it reads (`public-ppo-schema9-curve320`, `public-ppo-schema9-night1201`, `public-ppo-schema10-128-2h`, `public-ppo-schema10-v114-10h`, `public-ppo-schema10-v114-main`, `public-ppo-schema11-v114-main`, `public-ppo-schema12-v114-main`) or `data/v0.111.0/sts2.fun/` + `data/v0.111.0/silent-a10/sts2-fun-*.json`.

- **Data transfer from v17331:** Both speeds keep the same flags and binaries. Actors with `PUBLIC_SCHEMA13_FASTWIRE=1` use the local optional msgspec 0.23.0 wheel for engine replies, falling back to standard JSON for incompatible encodings. The learner assembles board fields directly in pinned memory and reuses each diagnostic input for both pre-update models. No changes to training order, diagnostics frequency, PPO or precision.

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

# Schema 13 CPU release gates with the active host and native DLL.
# On a new machine build the extension once with build-schema12-wire.ps1
py -3.14 -m pip install --no-deps --only-binary=:all: --target artifacts/public-ppo-schema13-wire-deps msgspec==0.23.0
# (Cython on CPython 3.14 and Rtools45). Do not rebuild a loaded extension.
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "artifacts/public-ppo-schema13-v114-fast").Path
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path "artifacts/public-ppo-schema13-fp32/schema13_tokens.dll").Path
$env:PUBLIC_SCHEMA13_FASTWIRE = "1"
py -3.14 -m pytest experiments/silent_online/public_ppo/test_schema12_wire.py experiments/silent_online/public_ppo/test_public_cache.py experiments/silent_online/public_ppo/test_response_wire.py -q
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_schema13.py experiments/silent_online/public_ppo/test_epoch_indices.py experiments/silent_online/public_ppo/test_online_prefight.py -q

# Legacy sts2rl suite
.venv/cpu/Scripts/python.exe -m pytest tests --ignore=tests/test_ema_telemetry.py -q
```

## Safety Rules

1. **Single GPU job:** Never run two GPU training or GPU evaluation jobs simultaneously (the RX 9070 XT runs the live learner).
2. **Graceful stops only:** Always pause or stop training by creating the `STOP` file in the run directory (`artifacts/public-ppo-schema13-v114-main/STOP`), never by hard-killing the supervisor unless hung.
3. **No unrequested pushes:** Commit locally on `main`; never run `git push` unless explicitly asked by the user.
4. **Windows NTFS junctions:** Runtime directories under `artifacts/` contain junctions pointing into `artifacts/tools/` and `artifacts/upstreams/sts2-cli/`. Never recursively delete directories with tools that follow junctions; remove reparse points without descending into them.
