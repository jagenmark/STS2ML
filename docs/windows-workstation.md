# Windows workstation guide

[Documentation](README.md) · [Architecture](architecture.md) · [Active Main Run](../AGENTS.md#active-main-run) · [Safety rules](../AGENTS.md#safety-rules)

Use PowerShell 7 from the repository root. Start with the read-only checks below if you are taking over the training workstation. A fresh checkout can run the [CPU storage test](../README.md) independently.

## Experiment storage

The scheduled EMA job must preserve every checkpoint. Use the [read-only inventory](schema13-checkpoint-retention.md#reproduce-the-inventory) on a stopped run and budget for [growth between checks](schema13-checkpoint-retention.md#disk-budget). The latest check covers one handoff. Never infer permission to delete older files from a successful check. Preserve both pinned weights for every lagged boundary, including historical EMA versions.

Check the free space on the actual output volume before allocating a new experiment. For the local C drive use `(Get-PSDrive C).Free / 1GB` in PowerShell. Follow the [reserve and timing rule](../AGENTS.md#safety-rules). Budget for temporary copies, checkpoint pairs, optimizer state and recovery snapshots. This planning rule does not change the supervisor's emergency checks.

Keep the protocol, code version, seeds, results, evidence and any checkpoints needed for reproduction or rollback. Preserve dashboard paths. For closed runs, prefer transparent NTFS compression of cold text files outside timing windows. Check the content hash before and after, skip reparse points, shared files and active outputs, and report physical savings separately from changes in drive free space. A matching name and length alone do not prove duplicate content.

## Inspect an existing run

Set `$run` to the **training directory** specified in [Active Main Run](../AGENTS.md#active-main-run). The directory contains the supervisor journal and a `train` subdirectory. This example reads the latest files without starting or stopping anything.

```powershell
$run = (Resolve-Path -LiteralPath (Read-Host "Training directory")).Path
$train = Join-Path $run "train"
$protocol = Get-Content -Raw -LiteralPath "$train/protocol.json" | ConvertFrom-Json
$protocol | Select-Object schema, layers, width, heads, act_list, commit_smith,
    gamma, learning_rate, horizon, minibatch, runtime_sha256
Get-Content -LiteralPath "$run/segments.jsonl" -Tail 4
Test-Path -LiteralPath "$run/STOP"
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match 'ppo_(long|timed)\.py' } |
    Select-Object ProcessId, ParentProcessId, CommandLine
```

Look for a supervisor record followed by a segment start. An end record can precede an automatic restart. A missing stop marker alone tells you nothing about process liveness. Cross-check the segment ID against its metrics file and look for advancing update versions.

```powershell
$latest = Get-ChildItem -LiteralPath $train -Filter "metrics-*.jsonl" -File |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
if ($latest) {
    $latest.Name
    Get-Content -LiteralPath $latest.FullName -Tail 3 |
        ForEach-Object { $_ | ConvertFrom-Json } |
        Select-Object version, rollout_id, behavior_version, unique, learner_end,
            gamma, learning_rate, shared_shards, learner_fast_packed, prefight_rows
}
```

If the writer is between records, retry after the next flush. Compare values with the run record. For throughput within one warmed-up segment, sum `unique` **after** a reference row and divide by the elapsed `learner_end` time since that row. This counts trained decisions once across PPO epochs.

| Local file | What to check |
| --- | --- |
| `segments.jsonl` | Supervisor arguments, actor library, segment IDs, stop reasons and published generations |
| `ram.jsonl` | Process-tree private bytes, available physical memory and free commit |
| `train/protocol.json` | Model and runtime identity, action rules and saved training parameters |
| `train/metrics-*.jsonl` | Policy lag, optimizer steps, collection, learning and transfer diagnostics |
| `train/episodes-*.jsonl` | Episode outcomes, practice runs and interrupted games |

The optional sibling project `../sts2notes` reads these files and historical runs. Its [live dashboard](http://127.0.0.1:8845/sts2notes/live) requires the local server. Preserve the historical inputs listed in the [run record](../AGENTS.md#active-main-run).

## Stop and continue the main run

**Only one GPU training or evaluation job may run at a time.** Use the following command only when you intend to pause training. The marker belongs in the run root.

```powershell
if (!(Test-Path -LiteralPath "$run/STOP")) {
    New-Item -ItemType File -Path "$run/STOP"
}
```

1. Wait for in-flight work to finish. Check `segments.jsonl` for the end record, the reason, `emergency`, return code and `end_generation`. Confirm that the supervisor and child processes have exited. Keep the marker in place while investigating any failure.
2. Check for `train/boundary-<g>.json`, `train/opt-<g>.pt`, and the current and previous `v<version>.npz` files in `train`. Weight numbers have at least three digits. [Supervisor checks](../experiments/silent_online/public_ppo/ppo_long.py) validate the latest published boundary and its weight hashes on continuation. Preserve the entire run directory. A newer loose weight file does not establish a recoverable boundary.
3. In a fresh PowerShell session, configure the environment for the desired speed from [Active Main Run](../AGENTS.md#active-main-run). Check the runtime directory, absolute native DLL path, actor lanes, precision, rollout, pre-fight and campfire options. Use the specified memory guards. Omit one-time migration flags and variables. Old launch files may contain stale paths or switches.
4. Prepare the supervisor command using the structure below. Replace every placeholder with the corresponding entry in the run record. Its **Current key flags** already include `--continue`. Set the generation target above the saved generation. Add `--half-speed` only for paced operation.
5. Immediately before launching, confirm the GPU is free and the previous supervisor is gone. Remove only the intended marker with `Remove-Item -LiteralPath "$run/STOP"` if present. Start one supervisor. Verify the new supervisor and start records, protocol and first metrics rows against the requested mode.

```text
py -3.14 experiments/silent_online/public_ppo/ppo_long.py <training-directory> --runtime <runtime-directory> <current-key-flags> [--half-speed]
```

Full speed overlaps collection and GPU learning. Half speed lowers Windows priority, limits simultaneous collection, releases acknowledged mappings before waiting and can delay overlap when memory is tight. The learner can still produce short GPU bursts. Changing speed also changes the environment and lane grouping. Follow the complete mode-specific settings each time.

Use `--continue` for in-place recovery. A controlled fork uses `--resume-from` pointing to the source **train** directory, `--resume-generation` and a separate output directory. A warm start initializes a new run from weights with fresh optimizer state. Keep experimental outputs separate from the main run.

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
& $cpu -m pip install -e ".[dev]" numpy
& $cpu -m pip check
```

The [base host builder](../experiments/silent_online/public_ppo/patch-v0114/build.ps1) checks the Steam version, commit and assembly hash. [Runtime staging](../experiments/silent_online/public_ppo/patch-v0114/stage-throughput.ps1) additionally requires the pinned, clean parity host checkout for the selected mode. Training and search use separate source trees. Always stage under a fresh name. Runtime directories contain NTFS junctions into shared tools and upstream files. Never recursively delete through them.

See the [build and test map](../experiments/silent_online/public_ppo/README.md) and [verification commands](../AGENTS.md#verification--test-commands) for the corresponding CPU checks. Avoid rebuilding a loaded DLL or Python extension. Copying a virtual environment or pointing the bridge at an arbitrary Steam update will not recreate this setup.

## Earlier offline work

The October 2026 Windows tests used v0.111.0 replay data. The [saved report](evidence/replay-training-windows-2026-10-30.json) covers a card-reward imitation task with 345 held-out choices from 37 runs. Its accuracy measures agreement with player choices. For dataset provenance and the early host setup, see [archived data notes](archive/data.md) and [headless options](archive/headless-options.md).
