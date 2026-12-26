# Windows workstation guide

[Documentation](README.md) · [Architecture](architecture.md) · [Run settings](#run-settings) · [Safety rules](../AGENTS.md#safety-rules)

Use PowerShell 7 from the repository root. Start with the read-only checks below if you are taking over the training workstation. A fresh checkout can run the [CPU storage test](../README.md) independently.

## Schema 14 temporary log storage

On Helmer the main run directory itself has NTFS compression enabled since the v31488 recovery. Newly created temporary lane directories and their [engine logs](../experiments/silent_online/public_ppo/schema14_env.py) inherit it, as do other new files directly under the run root. Existing subdirectories including `train` keep their own attributes. This is a local filesystem setting outside Git. To reproduce it on an existing uncompressed run root on NTFS, use `compact.exe /C artifacts\public-ppo-schema14-v114-main` without recursion. To turn off inheritance for future children use `/U` on that same directory alone. Neither operation changes the disk guard or replaces checkpoint retention.

Monitor allocated bytes in the open temporary directory, free space through publication and the number of pinned checkpoints. A process exit releases temporary files, so post-exit headroom alone can overstate the space available for another full rotation. Preserve incident pins until their release is explicitly authorized.

## Experiment closeout

1. Before starting a private run, separate disposable intermediates from result files. Declare required replay inputs, model endpoints, report commands, expected peak space and the retention decision in the run plan.
2. Keep manifests, metrics, episode records, evaluation weights, summaries, seeds, raw evidence, research pins, and the complete dependency sets for required restarts. Look for dynamically constructed paths in analysis scripts. Keep both versions for a lagged restart and preserve optimizer state and boundary metadata together.
3. After the run closes, preview an exact list of disposable files. Check current file identities, links, reservations and paths, and hash retained inputs. Archive a superseded boundary marker outside train before retiring its optimizer. Do not remove the only copy of a referenced model. For timing-only checkpoints, record the hash and archive validation before retirement. Without prior authorization, report the candidates for review.
4. Recompute reports, compare outputs, verify retained hashes and measure free space. Record any lost restart options. Never apply this manual process to a live run. [CKPT-02](schema14_interfaces.md#resume-checkpoint-retention) manages active Schema 14 resume files separately.

### DISK-01 closeout on 15 December 2026

The approved cold pass retired 192 files totaling 6.166 GiB logical and moved 79 boundary markers into each corresponding run's retired-boundaries directory. The local inventory is in artifacts/cold-review-20261215/preview.json. The retired.jsonl journal records processed paths. The net free-space change during execution also includes unrelated concurrent disk activity.

| Scope | GiB removed | Retained |
|---|---:|---|
| Schema 11 | 1.116 | All 54 train weight files, all EMA reports and full restart sets at v167700 and v167769 |
| Schema 13 pilots | 1.046 | Endpoints, original logs, all 16 control weights needed by EI shadow and REG-07 input batches |
| Batch comparison | 1.356 | Original start, both one-hour and two-hour pairs and reports |
| Combat practice | 0.787 | Completed arm endpoints, baseline copies, selected decision and time weights, and result records |
| Schema 14 timings | 1.861 | [Verified receipts](evidence/arch11-retired-timings.json) for speed7–15, logs, metrics, pre5 inputs and the speed16 model |

The 79 retired optimizer states cannot be resumed. The archived markers are historical evidence only. The three ARCH-11 timing report invocations reproduced byte-for-byte, 272 retained file hashes matched and 14,659 result file identities were unchanged. The earlier Schema 13 main cleanup was separate. Its offline inventory retained 73 intact and 32 previously incomplete sets after retiring 28 unpinned boundaries. Its manual retirement STOP remained unchanged.

## Experiment storage

On 13 December 2026 the authorized one-time removal of 16 retired PERF lab directories increased C: free space from 15.333 to 23.452 GiB. Keep lab26a and teacher references in throughput-v21293, the v21618 rollback, clip-reference-v21618 and the retained inputs in the pilot and batch directories. See [experiment closeout](#experiment-closeout) for the later scoped cleanup. Raw outputs from the removed labs are no longer available. On Windows, use a fresh path-based stat for link counts. Cached directory entries can report zero, so a zero count cannot establish that a file has one link. Use measured volume deltas. See the [retention preview](archive/schema13/schema13-checkpoint-retention.md#eight-hour-preview-on-13-december-2026).

The scheduled EMA job must preserve every checkpoint. Use the [read-only inventory](archive/schema13/schema13-checkpoint-retention.md#reproduce-the-inventory) on a stopped run and budget for [growth between checks](archive/schema13/schema13-checkpoint-retention.md#disk-budget). The latest check covers one handoff. Never infer permission to delete older files from a successful check. Preserve both pinned weights for every lagged boundary, including historical EMA versions.

Check the free space on the actual output volume before allocating a new experiment. For the local C drive use `(Get-PSDrive C).Free / 1GB` in PowerShell. Follow the [reserve and timing rule](../AGENTS.md#safety-rules). Budget for temporary copies, checkpoint pairs, optimizer state and recovery snapshots. This planning rule does not change the supervisor's emergency checks.

Keep the protocol, code version, seeds, results, evidence and any checkpoints needed for reproduction or rollback. Preserve dashboard paths. For closed runs, prefer transparent NTFS compression of cold text files outside timing windows. Check the content hash before and after, skip reparse points, shared files and active outputs, and report physical savings separately from changes in drive free space. A matching name and length alone do not prove duplicate content.

### Plan a private job

Use the [DISK-01 tool](../scripts/experiment_storage.py) with Python 3.14 on local NTFS. It prints JSON to stdout and never launches, modifies or stops a job. It has no role in [checkpoint recovery](archive/schema13/schema13-checkpoint-retention.md). Use a dedicated output tree and a dedicated temporary tree. Both may be absent at planning time. The tool checks their nearest existing ancestors. For an authorized launch, make sure the job itself has an existing writable temporary directory and sets `TMPDIR`, `TEMP` and `TMP` to it before the workers start. Check that the actor logs actually appear there. Python may fall back to another directory.

This example sizes a private pair with one hour per arm, sequential execution, the observed checkpoint cadence and no restarts. Adjust every component for the planned job. On one volume the example requires **21.50 GiB free before any output**, including the reserve. It assumes earlier temporary files are gone before the second arm. Recheck between arms.

```powershell
$storage = "scripts/experiment_storage.py"
$job = "artifacts/planned-disk-01"
$limits = @($job, "--temp", "$job/tmp", "--output-gib", "1.75", "--temp-gib", "0.25",
    "--engine-gib", "2.25", "--fallback-gib", "6.50", "--margin-gib", "0.75")
py -3.14 -B $storage budget @limits
if ($LASTEXITCODE -ne 0) { throw "Review storage before proceeding" }
```

| Allowance | What to include |
| --- | --- |
| Output | Both arms, inputs, checkpoint pairs, optimizer state, snapshots, staged publications, logs and evaluation results. The historical pair and follow-ups retained 0.87 GiB. |
| Temp | Host builds and other temporary files outside the engine logs. Include concurrent helpers and leftovers. |
| Engine | All `engine.log` files under the temporary root. A historical sample reached 1.84 GiB before one hour. Re-estimate for longer segments, different lane counts or verbosity. |
| Fallback | Published and in-progress `g*-actor*.npz` files under output, including `.tmp.npz`. Two overlapping batches at the observed maxima would require 1.19 GiB packed or about 5.85 GiB raw. Allow for the dense path unless sparse availability is assured in every actor. |
| Margin | Additional room for growth between samples, unrelated writers and a graceful stop. Increase it for simultaneous commitments. |

The allowances are estimates. The tool charges files already present against each allowance. On each volume it requires the [reserve](../AGENTS.md#safety-rules) once, plus the margin and each positive remaining allowance. Output and temporary paths on the same volume share that check. A nested temporary tree counts once. Separate volumes must each pass. Free space can change after the check.

### Detect growth and reconcile the result

Run the following in a separate low-priority terminal with the variables above. Start before an authorized private job and sample through shutdown. Adjust duration to the job. The example covers about 66 minutes for one arm. A single check has no wait.

```powershell
py -3.14 -B $storage budget @limits --interval 10 --samples 400
```

Each line gives current allocation, change since the first sample, sampled peaks, per-volume headroom and warnings in bytes. Watch the output as it arrives. A warning at 80% of any allowance prompts a review. Negative headroom or an overrun calls for deferring the next step or using the job's approved graceful stop. The observer keeps sampling and exits 1 if any sample warned, even if logs subsequently disappeared. Exit 2 indicates invalid input or an incomplete check. Treat missing output as inconclusive. The samples are lower bounds on peak use. They can miss renames, transient files and short bursts.

For the saved local example, inspect the retained tree and the completed actor metrics separately. The optional temporary scan selects only `tmp????????/game-<lane>-<generation>/engine.log` and `sts2-encounter-host-????????` trees under the supplied directory. The eight characters follow Python's temporary name pattern. These matches alone cannot identify a job.

```powershell
$pair = "artifacts/clip-reference-v21618/strength1"
py -3.14 -B $storage inventory $pair
$metrics = (Get-ChildItem "$pair/A/train","$pair/B/train" -File -Filter "metrics-*.jsonl").FullName
py -3.14 -B $storage shards @metrics
py -3.14 -B $storage actor-temp $env:TEMP
py -3.14 -B -m pytest -p no:cacheprovider tests/test_experiment_storage.py -q
```

- `inventory` accepts disjoint existing files and folders. It reads metadata only. `logical` counts all names. `unique_logical` and `allocated` count a file once by volume and file ID, assigning it to the first observed name. Windows reports allocation for the unnamed stream, including NTFS compression. Directory overhead, other streams and unrelated volume activity are outside this measure. `outside_link_bytes` covers files with names outside the scan. These totals never authorize cleanup.
- The tool rejects linked roots and ancestors and skips nested reparse points, including junctions. A budget with skipped paths or allocation shared outside the job warns. Inspect access errors and repeat on stable directories. A walk is not an atomic snapshot. Preserve the immutable archive pairs listed by `artifacts/storage-safe-20261212-204828.txt` and its journal. Any future edits require independent copies under fresh names.
- `shards` reads only the supplied metrics. The [actor](../experiments/silent_online/public_ppo/ppo_actor.py) can publish dense files without sparse support. The [shared publisher](../experiments/silent_online/public_ppo/rollout_shard.py) can fall back to packed disk files on a mapping error. The [training loop](../experiments/silent_online/public_ppo/ppo_timed.py) removes consumed files. Subtract shared shards from actor count for each completed update. For a mixed update, only total payload is available, so disk traffic is bounded between zero and that total. The cumulative traffic bounds exclude interrupted writes. Twice the largest batch is a planning scenario for overlap.

### DISK-01 observations on 12 December 2026

[Before and after measurements](evidence/experiment-storage-v21618.json) cover five selected scopes and new top-level JSON files. The check used one low-priority CPU thread, file metadata and small existing receipts. The baseline was logical size summed by name. Require agreement with both NTFS journals, distinguish temporary from retained bytes and reject a one-byte reserve shortfall. On any mismatch, defer the estimate and inspect the affected scope. No engine, file transformation or new performance trial was needed.

- From 21:26 to 21:33 local time the same 36,899 paths represented 21.34 GiB by name and 15.22 GiB allocated. Both scans agreed across 25 throughput trees, the clip-reference tree, the pilots tree, 3,304 matching temporary logs and 124 helper trees. Two new top-level reports added 40 KiB while volume free space rose by 4.41 MiB. Other paths and writes between samples are unmeasured.
- All 114 verified archive destinations shared their source file ID. Counting those names again would add 2.72 GiB. All 416 compressed files matched the journal's final allocation of 315,879,424 bytes. Its earlier values match logical lengths. Current metadata cannot establish earlier physical allocation or verify content.
- In the [one-hour arms](archive/schema13/schema13-ppo-strength.md#conditions-and-interruptions), A and B including their selected weights retained 0.40 and 0.42 GiB respectively. The 24 engine logs reached 1.84 and 1.78 GiB at the last reported samples, then disappeared. Using logical size as a proxy, A's sample at update 647 crossed the example's 80% warning line. The precise crossing and peak are unknown. All 10,808 shards used shared memory. The older `throughput-v17331/sparse-cpu/raw` CPU control deliberately disabled sparse support and recorded four disk shards totaling 20,615,142 bytes. No such files remained in that control.

Use the tool for manual planning. Check actual peaks and temporary directory placement on the next independently authorized job before considering automation. The [tests](../tests/test_experiment_storage.py) simulate multi-volume shortages and disappearing files. Only a single physical volume was checked here.

## Run settings

See [project status](../PROJECT_STATUS.md) for holds and ownership. Verify the publication in `train/latest.json` under `artifacts/public-ppo-schema15-v114-main`. Keep private experiments in their own directories. Update this section and monitors when settings change. Record transitions in the [changelog](changelog.md).

- [Main supervisor](../scripts/schema15_live_supervisor.py) uses native actors, NorMuon and Adam at `5e-5`, temperature `0.5`, microbatch `512`, combat/macro λ `0.95/0.95` and entropy `0.01/0.05`. Keep `gap-v4`, `silent-mix-v2` and `human-mix-v3`. Verify native and bundle hashes against the run’s `run.json`.
- On resume, update EMA every step, archive standalone EMA every 64 updates and retain EMA in every full checkpoint, including off-grid saves.
- [Guards](../experiments/silent_online/public_ppo/schema15/overlap_runner.py) in GiB for available RAM / free commit / free disk are **4 / 7.5 / 15** during training and **15 / 26 / 15** for four consecutive restart samples. Keep learner private memory below 7.5 GiB.
- Leave Schema 13 and 14 stopped. Preserve both `STOP` files, Schema 14 v32096, earlier pins, receipts, bundles and rollback sets.

**[KICK-03](evidence/kick03/README.md) only.** For the private v128 to v256 continuation, the user approved **14 / 26 / 15 GiB** for four consecutive restart samples. Keep the private disk budget, operating floors and learner limit unchanged. Other runs retain their own settings.

## Before sharing a compute window

For a Schema 15 run with a published checkpoint, use the CPU environment for a [read-only snapshot](../scripts/schema15_compute_audit.py). It samples visible Python, pwsh, dotnet and Sts2Headless processes for one second without recording command lines. Match parent PIDs to the supervisor and check waiting evaluations and watchdogs with the owner. A quiet sample can miss a short job, a scheduled launch or a different executable. It cannot grant a compute slot or replace the restart guards.

```powershell
.venv/cpu/Scripts/python.exe scripts/schema15_compute_audit.py artifacts/public-ppo-schema15-v114-main
```

- Before a timed run, agree on the owner, end time, pending jobs and release signal. Recheck before launch. Keep other heavy CPU evaluations out of the measurement window. [PERF-03](experiments/README.md) measured two concurrent probes consuming 8.13% of CPU capacity together. [PERF-16](evidence/perf16.md) needed another run after a competing GPU probe.
- If a competing job appears, notify the owner and separate affected intervals from timing evidence. Do not pause another owner's run. At handoff, confirm the prior job and its pending launches have finished before using the slot.
- Review `error_tails` before planning more throughput work. Each record counts only logged updates in a closed error segment beyond the very next restart version. `fresh`, `practice` and `seed_replay` count decision rows. `learner_s` overlaps collection and is neither elapsed downtime nor GPU busy time. Investigate recurring errors before assuming faster kernels would save more time. Missing end records and the final segment without a subsequent start are outside this count.

## Inspect an existing run

Set `$run` to the **training directory** specified in [Run settings](#run-settings). The directory contains the supervisor journal and a `train` subdirectory. This example reads the latest files without starting or stopping anything.

```powershell
$run = (Resolve-Path -LiteralPath (Read-Host "Training directory")).Path
$train = Join-Path $run "train"
$protocol = Get-Content -Raw -LiteralPath "$train/protocol.json" | ConvertFrom-Json
$protocol | Select-Object schema, layers, width, heads, act_list, commit_smith,
    gamma, learning_rate, horizon, minibatch, runtime_sha256
Get-Content -LiteralPath "$run/segments.jsonl" -Tail 4
Test-Path -LiteralPath "$run/STOP"
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match 'ppo_(long|timed)\.py|schema15[.]s15_main|schema15_.*[.]py' } |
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

The optional sibling project `../sts2notes` reads these files and historical runs. Its [live dashboard](http://127.0.0.1:8845/sts2notes/live) requires the local server. Preserve the historical inputs listed in the [dashboard instructions](#dashboard-restart).

## Stop and continue the main run

**Only one GPU training or evaluation job may run at a time.** Use the following command only when you intend to pause training. The marker belongs in the run root.

```powershell
if (!(Test-Path -LiteralPath "$run/STOP")) {
    New-Item -ItemType File -Path "$run/STOP"
}
```

1. Wait for in-flight work to finish. Check `segments.jsonl` for the end record, the reason, `emergency`, return code and `end_generation`. Confirm that the supervisor and child processes have exited. Keep the marker in place while investigating any failure.
2. Check for `train/boundary-<g>.json`, `train/opt-<g>.pt`, and the current and previous `v<version>.npz` files in `train`. Weight numbers have at least three digits. [Supervisor checks](../experiments/silent_online/public_ppo/ppo_long.py) validate the latest published boundary and its weight hashes on continuation. Preserve the entire run directory. A newer loose weight file does not establish a recoverable boundary.
3. In a fresh PowerShell session, configure the environment for the desired speed from [Run settings](#run-settings). Check the runtime directory, absolute native DLL path, actor lanes, precision, rollout, pre-fight and campfire options. Use the specified memory guards. Omit one-time migration flags and variables. Old launch files may contain stale paths or switches.
4. Prepare the supervisor command using the structure below. Replace every placeholder with the corresponding entry in the run record. Its **Current key flags** already include `--continue`. Set the generation target above the saved generation. Add `--half-speed` only for paced operation.
5. Immediately before launching, confirm the GPU is free and the previous supervisor is gone. Remove only the intended marker with `Remove-Item -LiteralPath "$run/STOP"` if present. Start one supervisor. Verify the new supervisor and start records, protocol and first metrics rows against the requested mode.

```text
py -3.14 experiments/silent_online/public_ppo/ppo_long.py <training-directory> --runtime <runtime-directory> <current-key-flags> [--half-speed]
```

### Paced training speed

[PERF-05](archive/perf-legacy/perf05.md) measures complete warm intervals and documents an isolated concurrency trial. Keep its switch out of operational launches.

For supervised `--half-speed` training, set `PUBLIC_PACED_DPS` in the supervisor environment before starting the process. The optional integer ceiling accepts 675 through 2500 unique decisions per second and defaults to 675. Full speed ignores it. Keep the chosen operating value in the [run record](#run-settings) and both monitors. Clear it for unrelated jobs.

Check `target_unique_per_second` in the supervisor journal and new paced metrics. Measure the actual rate from completed version differences times decisions per generation divided by elapsed seconds within one segment. Inspect `pacing_wait_seconds`, `memory_deferred_rollout`, actor queues and the minimum available RAM. A zero wait means the ceiling is no longer limiting that cycle. Increasing it changes only the wait between batches. It leaves the memory thresholds, lane count, actor concurrency, update order and optimizer unchanged. To restore the original rate, omit the override on a verified paced restart.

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

## Dashboard restart

Preserve the live dashboard inputs under `artifacts/` from `public-ppo-schema9-curve320` through `public-ppo-schema12-v114-main`, both Schema 14 and 15 main directories, `data/v0.111.0/` and the [registry](experiments/registry.json).

After archiving or moving and recreating either live main directory, restart [STS2 Notes](http://127.0.0.1:8845/live) to clear stale directory handles. Stop only the existing sibling `sts2notes` Python server on port 8845. In a separate command run `Start-ScheduledTask -TaskName STS2Notes-Server`. Verify `Get-ScheduledTask -TaskName STS2Notes-Server` reports `Running` and [the live API](http://127.0.0.1:8845/sts2notes/api/live) returns HTTP 200. Allow about a minute for initial 503 responses during history loading.
