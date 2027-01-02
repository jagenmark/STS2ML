# Windows workstation guide

Use PowerShell 7 from the repository root. Start with [project status](../PROJECT_STATUS.md) and [safety rules](../AGENTS.md#safety-rules). The [archived procedures](archive/windows-workstation-2026-12-26.md) describe older runs and storage inventories.

## Run settings

Schema 15 main runs under `artifacts/public-ppo-schema15-v114-main`. The [supervisor](../scripts/schema15_live_supervisor.py) supports two incompatible modes. The current run uses **scratch**. Verify the [learner settings](../experiments/silent_online/public_ppo/schema15/s15_main.py) and [curriculum selection](../experiments/silent_online/public_ppo/schema15/overlap_runner.py) against the active process. Omitting `--mode` selects legacy and omitting the scratch lane count requests zero practice lanes. Never infer the approved settings from defaults.

| Question | Check |
| --- | --- |
| Which run was initialized? | `train/protocol.json` records schema, shape, initialization, optimizer, effective rows and original practice allocation. |
| What is running now? | Match `supervisor_state.json` config and mode to the actual command lines, current segment and metrics. The protocol can still show zero practice lanes after practice starts. Check the [six-lane environment](../experiments/silent_online/public_ppo/schema15/kickstart.py) for the selected banks. |
| What can be resumed? | `train/latest.json` identifies the published version and receipt hash. [Restore checks](../experiments/silent_online/public_ppo/schema15/overlap_runner.py) verify `vN.json`, `vN.pt`, source compatibility and the training contract. |
| What was evaluated? | Match the milestone and `eval-vN.json` to the checkpoint digest. Check all 192 distinct Block 1 seeds for raw, 5M EMA and 40M EMA separately. |

Keep standalone EMA archives every 64 updates and retain EMA in every full checkpoint, including off-grid saves. Preserve milestone pins, best checkpoints and rollback sets. Keep Schema 13 and 14 stopped, including their `STOP` files and Schema 14 v32096. Keep private runs separate.

## Inspect an existing run

These checks only read state. A stale PID or a missing marker cannot prove progress.

```powershell
$run = (Resolve-Path -LiteralPath 'artifacts/public-ppo-schema15-v114-main').Path
$train = Join-Path $run 'train'
Test-Path -LiteralPath "$run/STOP"
Get-Content -Raw "$train/protocol.json","$train/latest.json"
$state = Get-Content -Raw "$run/supervisor_state.json" | ConvertFrom-Json
$state | Select-Object status, pid, started_at
$state.config
Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -match 'schema15_live_supervisor\.py|schema15\.s15_main|schema15_.*eval.*\.py' } |
    Select-Object ProcessId, ParentProcessId, CommandLine
Get-Content "$run/segments.jsonl" -Tail 2
$metrics = Get-ChildItem $train -File -Filter 'metrics-*.jsonl' |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
if ($metrics) {
    $metrics.Name
    Get-Content -LiteralPath $metrics.FullName -Tail 3 |
        ForEach-Object { $_ | ConvertFrom-Json } |
        Select-Object version, unique, learner_end
}
```

Recheck after a flush. During training, confirm advancing versions in the current segment. A published checkpoint can lag the metrics. During evaluation, check completed games and the eventual milestone receipt. Check `ram.jsonl` for pressure and `train/episodes-*.jsonl` for outcomes. Report discrepancies to Astra before changing anything.

## Stop and continue the main run

1. Confirm authority, owner, run path and compute window. For an approved pause, create `STOP` in that run root only if absent. Let in-flight work drain. Verify the segment end, publication and process exits. Preserve the marker and evidence.
2. **Escalate** on intentional STOP, nonfinite losses or weights, or three failures without progress at one checkpoint. Check prior attempts across supervisor restarts. A new process resets its in-memory retry counter. Never clear a user pause without explicit release.
3. For recoverable incidents, diagnose, fix and test the fault. Preserve the verified checkpoint and compare the bundle, native hashes and contract with the selected run. Resolve any discrepancy before restart. Never select a loose weight file or bypass validation.
4. Verify the GPU is free, the prior supervisor and workers have exited, and all watchers agree on the selected mode. Verify an independent watchdog can wake a recovery agent and monitors both training and evaluation. The [launch rules](../AGENTS.md#safety-rules) apply on every resume.
5. Check headroom on the actual volume, including temporary logs, checkpoints and pending evaluations. The [learner](../experiments/silent_online/public_ppo/schema15/overlap_runner.py) requires four consecutive restart samples of at least 15 / 26 / 15 GiB available RAM / free commit / free disk. Operating floors are 4 / 7.5 / 15 GiB. Keep learner private memory below 7.5 GiB. The scratch supervisor requires 15.25 GiB free disk before a pending panel.
6. Only after authorization and all checks, use the CPU environment to run the supervisor with `--mode scratch --practice-lanes N`, substituting the verified allocation. It launches the ROCm learner and handles pending milestones. Verify progress again, confirm watchdog coverage, and report the outcome. Whoever paused owns the verified restart.

## Dashboard restart

Preserve the live dashboard inputs under `artifacts/` from `public-ppo-schema9-curve320` through `public-ppo-schema12-v114-main`, both Schema 14 and 15 main directories, `data/v0.111.0/` and the [registry](experiments/registry.json).

After archiving or moving and recreating either live main directory, restart [STS2 Notes](http://127.0.0.1:8845/live) to clear stale directory handles. Stop only the existing sibling `sts2notes` Python server on port 8845. In a separate command run `Start-ScheduledTask -TaskName STS2Notes-Server`. Verify `Get-ScheduledTask -TaskName STS2Notes-Server` reports `Running` and [the live API](http://127.0.0.1:8845/sts2notes/api/live) returns HTTP 200. Allow about a minute for initial 503 responses during history loading.

## Codex Cloud evaluator

Helmer serves pinned Schema 15 `review` ZIPs and Schema 16 `solver_review` ZIPs from `%LOCALAPPDATA%\STS2Evaluator` (`bridge.py` on `http://100.100.200.57:8847/v1/latest`). Do not use browser automation or ask the user to edit/trigger Codex Cloud manually when launching or patching a cloud evaluation — `codex exec --cloud` works directly from the workstation CLI with zero Cloudflare or browser prompts.

For Schema 16 milestones, use [s16_cloud_curriculum.py](../scripts/s16_cloud_curriculum.py) (`capture --version N` -> `launch` -> `report --version N`), which runs policy trials locally with the native S16 ABI2 actor and sends only a compact `openings.json` + `job.json` ZIP (no `ema.pt`) to Codex Cloud for isolated clean-host `CombatSolver` verification.

1. Run from the trusted repository root (`cwd = STS2ML`) with `OPENAI_*`, `AZURE_OPENAI_*` and `CODEX_*` environment variables stripped (otherwise `codex exec --cloud` rejects untrusted directories such as `System32` under WMI).
2. Target the `sts2-evaluator` cloud environment directly:

```powershell
codex exec --cloud `
  --env 55101e52-0b5e-4172-96da-286ca431ade0~asenvcfg_0f7086cdd7dc81918249ec6ac8047beb `
  -m gpt-6.3-astra `
  'Run python3 "$(git rev-parse --show-toplevel)/scripts/patch_cloud_evaluator.py" then run /workspace/target-eval/bridge/poll.py against http://100.100.200.57:8847 for the pending job.'
```

3. Always instruct the cloud turn to run [patch_cloud_evaluator.py](../scripts/patch_cloud_evaluator.py) before `poll.py` so cached cloud containers receive chunked 16-row retries, per-row clean-host fallback and resumable Helmer `/v1/progress/<job_id>` sync. Even if the local CLI stream disconnects mid-run, the cloud container continues and PUTs progress and final results directly to Helmer.
4. Keep `%LOCALAPPDATA%\STS2Evaluator\inbox_watch.py` running (with `TARGET_VERSION` matching the queued milestone) so the coordinator thread wakes automatically when the report lands in `inbox/` or `quarantine/`. To re-queue a failed unpatched attempt without losing evidence, move `quarantine/<job_id>.json` into `quarantine-archive/` first so `bridge.pending()` exposes the job again.

## Experiment storage

Reserve at least 10 GiB even while idle. Budget additional space for active guards and concurrent writers. Use [experiment_storage.py](../scripts/experiment_storage.py) to estimate peak allocations and monitor growth. A post-exit reading misses transient files. See [worked examples](archive/windows-workstation-2026-12-26.md#plan-a-private-job) and the [pinned inventory](archive/schema13/schema13-checkpoint-retention.md#reproduce-the-inventory).

## Experiment closeout

1. Before starting a private run, separate disposable intermediates from result files. Declare required replay inputs, model endpoints, report commands, expected peak space and the retention decision in the run plan.
2. Keep manifests, metrics, episode records, evaluation weights, summaries, seeds, raw evidence, research pins, and the complete dependency sets for required restarts. Look for dynamically constructed paths in analysis scripts. Keep both versions for a lagged restart and preserve optimizer state and boundary metadata together.
3. After the run closes, preview an exact list of disposable files. Check current file identities, links, reservations and paths, and hash retained inputs. Archive a superseded boundary marker outside train before retiring its optimizer. Do not remove the only copy of a referenced model. For timing-only checkpoints, record the hash and archive validation before retirement. Without prior authorization, report the candidates for review.
4. Recompute reports, compare outputs, verify retained hashes and measure free space. Record any lost restart options. Never apply this manual process to a live run. [CKPT-02](archive/schema14/schema14_interfaces.md#resume-checkpoint-retention) describes historical Schema 14 retention.

Never recurse through NTFS junctions. Skip shared files, linked paths and active outputs. Verify identities, link counts and content hashes before and after any approved archival work. Preserve dashboard inputs and the immutable archive pairs in the [storage record](archive/windows-workstation-2026-12-26.md#detect-growth-and-reconcile-the-result).

## Preparing a workstation

The online system depends on local artifacts beyond the tracked Python package. Check these layers before attempting integration tests or a restart.

| Layer | Required on this workstation |
| --- | --- |
| CPU orchestration | 64-bit CPython 3.14 via `py -3.14` with NumPy, psutil and pytest. The local compiled bridge and encoders are Python-version specific. |
| CPU learner tests | `.venv/cpu/Scripts/python.exe` with CPU PyTorch, NumPy and test dependencies |
| Training learner | Separate native Windows `.venv/rocm/Scripts/python.exe` with the workstation's AMD PyTorch build for gfx1201. The learner uses PyTorch's `cuda` device interface. |
| Certified bridge | `artifacts/csv44dev-v92-certification/` including the frozen manifest, source archive and compiled kernels. [certified.py](../experiments/silent_online/public_ppo/certified.py) verifies their hashes. |
| Game host | Locally obtained Windows v0.114.0 game files, .NET 9 tools, pinned upstream and patcher, and the staged headless runtime with its `runtime.json` and library links |
| Native actor and encoders | Compatible AVX-512 CPU, Rtools45, OpenBLAS, Cython and the versioned binaries in the run record |

For a **new CPU environment**, this installs the earlier package and its test tools alongside the CPU learner dependencies. Keep existing workstation environments intact.

```powershell
py -3.11 -m venv .venv/cpu
$cpu = ".venv/cpu/Scripts/python.exe"
& $cpu -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $cpu -m pip install -e ".[dev]"
& $cpu -m pip check
```

The [base host builder](../experiments/silent_online/public_ppo/patch-v0114/build.ps1) checks the Steam version, commit and assembly hash. [Runtime staging](../experiments/silent_online/public_ppo/patch-v0114/stage-throughput.ps1) additionally requires the pinned, clean parity host checkout for the selected mode. Training and search use separate source trees. Always stage under a fresh name. Runtime directories contain NTFS junctions into shared tools and upstream files. Never recursively delete through them.

See the [build and test map](../experiments/silent_online/public_ppo/README.md) and [verification commands](../AGENTS.md#verification--test-commands) for the corresponding CPU checks. Avoid rebuilding a loaded DLL or Python extension. Copying a virtual environment or pointing the bridge at an arbitrary Steam update will not recreate this setup.
