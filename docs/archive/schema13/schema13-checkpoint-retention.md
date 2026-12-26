# CKPT-01 · Schema 13 checkpoint retention

[Workstation](../../windows-workstation.md#experiment-storage) · [Run record](../../windows-workstation.md#run-settings) · [Experiment register](../../experiments/README.md)

## Operating decision

### Offline retention for an ordinary EMA pause

**Activated in the existing 2h EMA task on 13 December 2026.** After passing 150 tests, the independent copy-restore test and the read-only v25519 main dry run (`5fd6460e`), Neon updated only steps 2 and 4 of `scheduled-task:1f57be2c-e94b-4436-be5b-d172ba9dfb84` and verified the read-back prompt (`SHA-256` `a09d3444af932e3a482b217c07c652df2923ef4e37b0d0df79e650bbc29c9cc4`, schedule and safety guards unchanged). If step 3 EMA evaluation fails or is aborted, step 4 skips pruning and runs only the read-only latest inventory so mandatory restart is not blocked. The historical monitor proposals below describe the earlier audit. The [active run rules](../../windows-workstation.md#run-settings) govern pause ownership and restart.

Use Windows CPython 3.14 with psutil from the repository root. The [pruner](../../../scripts/archive/schema13/checkpoint_retention_prune.py) reads a new [full inventory](#reproduce-the-inventory) on every invocation. It accepts no previous plan. The default below takes no locks and makes no changes. During collection a newer transient weight can produce the sole warning `Unpublished files newer than the latest boundary`. A dry run still reports the published history. Execution refuses every global issue.

```powershell
py -3.14 -B scripts/checkpoint_retention_prune.py artifacts/public-ppo-schema13-v114-main/train --dry-run
```

The [reviewed pin register](../../checkpoint-pins.json) maps decimal generations to reasons under schema version 1. Add research pins before a study starts and preserve the reason in review. Main requires every listed boundary except zero, which identifies the initial weights. A private subset applies the entries present in that copy. Repeat `--pin N` for additional known boundaries on either command. The separate v21618 rollback copy in `perf04-runs/preserved-v21618` passed the latest inventory including v21617 and stays outside the tool.

The [preview rules](../../../scripts/archive/schema13/checkpoint_retention_preview.py) protect all history through v24704, off-grid saves, markers modified in the last eight hours including the cutoff, the two newest intact boundaries, root `ema-eval-v*.json` reports and `ema-eval/v*` directories even without a report. Only intact, optimizer-pinned publications at multiples of 128 qualify. Subtract the union of all retained dependency names, including each previous policy. Keep historical gaps unchanged. Always preserve protocol, v000, logs, metrics, episodes, evaluations and unrelated files.

The [publisher](../../../experiments/silent_online/public_ppo/ppo_timed.py) writes `checkpoint-time-N.json` with a single finite nonnegative duration in seconds. Main had 72 such receipts for 72 markers at v25395. Only that exact receipt may accompany a removed boundary. Alternate `timing-N.json` or `checkpoint-N.json` names protect their version. Unknown or orphan evidence blocks execution. A shared file protects its set or blocks execution. The tool uses `os.stat(..., follow_symlinks=False)` for Windows link counts and rejects reparse points.

#### Step 4 after a successful ordinary EMA

The owning job must have created STOP exclusively for this attempt with the exact ASCII bytes `scheduled EMA ` followed by 32 lowercase hexadecimal UUID digits, without a BOM or newline. Keep `$stopSha` as the SHA-256 hex digest of those original bytes. Never derive ownership from a marker found at entry. Use the clean end generation just evaluated for `$generation`. Run only at the separately approved step, with workers gone, before releasing STOP. The CLI itself takes both bytes of the existing empty `.train.lock`. A second monitor context holding byte 1 will block it.

```powershell
py -3.14 -B scripts/checkpoint_retention_prune.py artifacts/public-ppo-schema13-v114-main/train --execute --expect-latest $generation --stop-sha $stopSha
```

Main requires both arguments, a clean user-requested segment end and the [monitor checks](../../../experiments/silent_online/public_ppo/monitor_preflight.py) for fresh matching EMA reports and 192 receipts. Both the main handoff lock and batch reservation block execution. A private run needs its own empty lock and no targeted worker. Recheck the offline state after hashing. Withdraw each redundant marker first, then its eligible receipt, optimizer and unshared weights. Immediately before each unlink compare device, inode, size, nanosecond mtime and single link against the original snapshot. Full and latest inventories must agree before and after, with exactly the retained rows and protocol unchanged.

Capture stdout JSON and exit status. Require exit 0 and `status=ok`. An empty `deleted` array is normal. Candidate and deleted totals use logical lengths and Windows `GetCompressedFileSizeW`. The signed `free_delta_bytes` measures volume-wide free space across deletion, including unrelated disk activity. Each unlink is separate. A hold can follow partial deletion. Preserve the report and STOP, escalate to the pause owner and never replay a plan. The tool cannot release STOP or start training. Keep the normal storage and restart gates separate.

#### Verification on 13 December 2026

The acceptance criterion was exact removal of only the aged redundant set, unchanged surviving bytes and independent loading of both retained pairs. Any unsafe deletion or uncertain result blocks adoption. The [private tests](../../../scripts/archive/schema13/test_checkpoint_retention_prune.py) ran with the preview, inventory and monitor suites on idle-priority CPU with one BLAS thread. All 150 passed. No GPU or training pause was requested.

For the real-copy check, copy v000, protocol and the five files per version for v24832, v24960 and v25088 into a fresh private train directory. Create its empty sibling lock and age only the copied v24832 marker beyond eight hours. With `--execute --expect-latest 25088`, only v24832's marker, timing receipt, optimizer, v24832 and v24831 weights were removed. Both size sums were 121,928,722 bytes. Observed free space rose 121,925,632 bytes. All remaining file hashes matched. Full inventory found two intact rows. Independent `check_boundary` and `check_copy_protocol` passed, NumPy loaded all 112 arrays in each of four NPZs and both optimizer ZIPs passed CRC across 183 members each. This checks file restoration without unpickling or starting an engine.

Main dry runs retained all 72 rows at v25395 with the rolling-weight warning, then all 74 at v25519 with no issues (42 intact, 32 historical gaps). Both reported zero candidates, zero candidate bytes and no deletions.

### Eight-hour preview on 13 December 2026

At v25192 the disk guard stopped training cleanly. After the [private lab cleanup](../../windows-workstation.md#experiment-storage), the latest boundary passed the 24-checkpoint budget. One supervisor resumed at full speed. All 69 inventory rows matched on reinspection after restart, including 37 intact and 32 with pre-existing missing predecessors. The preview retained all 69. No main checkpoint was removed.

At an already quiet boundary, save the full [inventory](../../../experiments/silent_online/public_ppo/checkpoint_inventory.py) JSON without --latest. Review its exit status and historical exceptions. Run the [preview](../../../scripts/archive/schema13/checkpoint_retention_preview.py) against the same directory and fresh report. Pass every additional manual and research boundary with repeated --pin arguments. For example, from the repository root with a local history file:

```powershell
py -3.14 -B scripts/checkpoint_retention_preview.py artifacts/public-ppo-schema13-v114-main/train history.json --pin 25192
```

Only regular 128-update boundaries older than eight hours by marker modification time are considered. Keep the two newest intact boundaries, EMA versions, all history through v24704 for the policy studies, off-cadence saves, incomplete or unpinned sets and files with uncertain link counts. Subtract the union of retained dependencies, including lagged weights. The initial weights, protocol, logs and timing receipts are outside the review list. Logical bytes are not a free-space forecast.

This is a read-only review list. Manual and research pins are not discoverable automatically. The later [offline tool](#offline-retention-for-an-ordinary-ema-pause) applies the reviewed ledger and checks ownership separately. Do not feed the output to a deletion command.

### Historical policy

Preserve every published boundary and its dependencies. The scheduled EMA job has no permission to prune, replace, move or reconstruct any checkpoint. A successful preflight never authorizes cleanup. If space is tight, report it and plan additional capacity before a restart. Keep the user's pause in force.

**Pending decision on 12 December 2026.** Require both monitors to leave every pre-existing STOP in place. The [restart review](#offline-restart-review) passed the [fixture matrix](#test-matrix) and remains offline. Review the [proposed instructions](#proposed-monitor-edits) together before any unattended operation. Neither job was edited or triggered in this review.

## What survives at v21618

The [read-only inventory of 12 December 2026](../../evidence/checkpoint-inventory-v21618.json) covered 36 published boundaries, 36 optimizers and 41 weights in the main folder. All 36 current weights matched their pins. Exactly 32 predecessors were missing. The file names and SHA-256 values needed to identify them are in the report. The 33 saved EMA versions account for every boundary through v21293. The other three boundaries are newer.

| Versions | Count | Evidence and consequence |
| --- | ---: | --- |
| v21293, v21376, v21504, v21618 | 4 | Both pins, optimizer container, paired lanes, replay settings and runtime identity match the current run. REG-02 also loaded raw and EMA weights, both optimizers, pre-fight state, RNG and lane positions. These are candidates for an exact lagged continuation at the file and CPU state level. |
| v10941 | 1 | Incomplete in main. A complete historical copy survives under `artifacts/elite-bonus-ab-v10941/start`. Use the historical configuration for separate verification. Moving to the present runtime and training options requires migration. |
| v18583, v19903, v20630 | 3 | REG-02 could read the current model and optimizer state. v18582, v19902 and v20629 remain missing. The recorded runtimes differ (fast7, fast14 and fast17). The first two also precede the Smith transition. Any branch without the previous policy changes the continuation. |
| Other surviving boundaries through v17304 | 28 | Each lacks its previous policy and references an older runtime. No exact continuation established. See the per-version rows for differences in replay configuration. |

The seven CPU checks are from REG-02's local `artifacts/schema13-pilots/run-trend-v205xx/resume-audit.json`, with the same protocol SHA as the inventory. No new training or engine was run for CKPT-01. File integrity cannot by itself guarantee successful engine restoration or future bitwise equality.

### Historical archive check

The v10941 marker, optimizer and current policy in the start archive are byte-identical to their surviving main counterparts. Its v10940 SHA-256 is `13491e8550da2cd35acd58a1895479bb6a11456ccdaacc275fb948877aebc578`, exactly the previous pin. Both the runtime manifest and the headless host DLL under `artifacts/public-ppo-schema11-v114-parity4-staging` match the archived protocol. No full runtime verification or optimizer load was performed for this older architecture. Consult the [run history](../../windows-workstation.md#run-settings) for historical discounting and later replay and pre-fight changes.

Two other paths match all four boundary files, but have different protocols. The zero-bonus branch sets the elite bonus to 0 and the poison branch adds a half-episode mask. Preserve the start protocol separately. Multiple matching paths do not guarantee independent physical copies.

The candidate search covered 76 local experiment and run roots under `artifacts`, including the two v10941 experiments, batch trials, pilot, evaluation and throughput folders. It skipped links, build and runtime subtrees and stopped after five levels below each root. It checked the 32 exact missing filenames and 16 nonstandard NPZ names with EMA metadata and sizes between 20 and 33 million bytes by SHA-256. No other predecessor matched. Renamed or compressed files elsewhere, external backups and unrelated roots remain unsearched. The report lists the three matching locations explicitly for repeatable comparison.

## How a lagged restart loses a dependency

The learner at generation `g` resumes with the optimizer, RNG and episode positions from `opt-g.pt`, plus raw and EMA weights from `v{g:03d}.npz`. The first rollout after a lagged boundary still needs the exact behavior weights `v{g-1:03d}.npz`. The boundary JSON identifies both policies by version and SHA-256. It also carries paired actor snapshots and replay state. The protocol is a separate dependency. Timing receipts and evaluations are historical evidence. They cannot reconstruct a missing file.

The old EMA maintenance step retained zero, the two newest versions and each evaluated version. For example, with v20630 evaluated and v21293 newest, it retained v20630, v21292 and v21293 but omitted v20629 unless v20629 had an independent reason for retention. That policy can keep the EMA model and its optimizer while breaking the lagged continuation. A successful evaluation does not exercise the previous policy.

### Evidence from scheduled maintenance

These are local EMA task activity records on 12 December 2026. The counts cover all matching file types, including timing receipts. The commands ran before this audit.

| Published version | Activity position | Check immediately before cleanup | Files reported removed |
| --- | --- | --- | ---: |
| 18583 | 6195, 6200 | Newest version numbers included 18583 and 18582 | 85 |
| 19903 | 6303 | Both policy pins passed SHA verification, newest two weights were 19903 and 19902 | 81 |
| 20630 | 6360–6361 | The second newest weight matched the previous pin, 20629 | 46 |
| 21293 | 6432–6434 | 40 boundaries, 40 optimizers, 40 timing receipts and 50 weights. Newest pair 21293 and 21292 | 36 |

Each command selected by version and reported no cleanup errors. The last three executions successively excluded the earlier evaluation's predecessor from the protected pair. Their receipts give totals without a per-file deletion list. These records establish a destructive path and explain the pattern. They cannot establish who deleted every individual file or rule out an intervening operation.

The v21293 counts give an independent cross-check. The command saw 170 files across four groups and removed 36. Preserving 33 evaluated versions with four files each, plus v000 and v21292, leaves exactly 134. That accounts for all survivors without retaining any other previous weight. This is a reconstruction from the observed counts and the saved evaluation set.

### Scope of the code audit

- [Timed training](../../../experiments/silent_online/public_ppo/ppo_timed.py) removes consumed actor shards and obsolete transient policy files. Its lagged protection includes every marked generation and its predecessor at startup and publication. That protection already existed when overlap was introduced. The separate EMA cleanup did not consult it.
- [Checkpoint dependencies](../../../experiments/silent_online/public_ppo/checkpoint_files.py) and the [supervisor](../../../experiments/silent_online/public_ppo/ppo_long.py) cover continuation copies and prior-withdrawal archives. A copy uses a fresh staging directory, checks the boundary and compares every file before publishing the directory. Existing archives must match their source. A synchronous legacy copy has no previous pin.
- [Batch promotion](../../../experiments/silent_online/public_ppo/batch_walltime_ab.py) verifies the winner, links both weights and optimizer, installs the protocol and publishes the marker last. Its fallback history move concerns metrics and episode logs. [Feedback continuation](../../../experiments/silent_online/public_ppo/check_feedback_resume.py) uses the supervisor copy path. [Expert pilot](../../../experiments/silent_online/public_ppo/expert_pilot.py) and [teacher](../../../experiments/silent_online/public_ppo/expert_service.py) expiry concern private working files.
- The EMA job now uses only the read-only latest check below. The manual-pause test remains the first instruction. The watchdog has no checkpoint cleanup step. The schedule, enablement, other steps and other jobs were compared before and after the edit. The job was never invoked as a test.

Newly published boundaries include the effective `protocol_snapshot` as a JSON object and the lowercase SHA-256 of the entire optimizer file as `optimizer_sha256`. This preserves the settings at publication even when a later migration replaces the run's protocol. The older boundaries lack those fields. A runtime match alone cannot prove every historical option. The copying path rejects a mismatch between an embedded snapshot and the protocol being copied.

## Reproduce the inventory

Use Python 3.14 on the stopped local run, outside isolated benchmarks. Set `$train` as in the [workstation instructions](../../windows-workstation.md#inspect-an-existing-run). Full history streams all pinned weights and optimizer ZIP members. The latest check reads one dependency set. Neither command starts an engine, imports Torch, unpickles state, creates weights or changes the run.

```powershell
$audit = "experiments/silent_online/public_ppo/checkpoint_inventory.py"
py -3.14 -B $audit $train --archive artifacts/elite-bonus-ab-v10941/start `
    --archive artifacts/elite-bonus-ab-v10941/zero/train --archive artifacts/poison-ab-v10941/masked/train
# For a stopped EMA handoff, use the integer just evaluated as $generation.
py -3.14 -B $audit $train --latest $generation --budget-checkpoints 24
```

The [inventory](../../../experiments/silent_online/public_ppo/checkpoint_inventory.py) reports JSON on stdout. Exit 0 requires intact files throughout the requested scope and no reported issues. Exit 1 means missing, invalid or uncertain dependencies, migration or storage concerns. A malformed inventory or invocation can exit 2. Treat any error or missing output as a failed check. Full history includes every surviving marker, cross-checks optimizer, timing and EMA names and reports unresolved evidence. The latest check requires the requested generation to be newest. It makes no claim about historical rows.

Omit the repeatable `--archive` options to check main alone. Each supplied location must contain a protocol. The tool compares missing predecessor names nonrecursively against their pinned digests. It checks matching archives against their own protocols and compares the remaining three files to main. An external match leaves the main row missing. The history command therefore exited 1 as intended. The tests in [test_checkpoint_inventory.py](../../../experiments/silent_online/public_ppo/test_checkpoint_inventory.py) use temporary directories only.

Each `protect` list names a dependency set. Keep their union together with all run metadata, v000, logs and evaluation artifacts. No file omitted from a list is a deletion candidate. Never write another generation's data under a missing original name. If an independent copy turns up, verify its bytes against the original pin and test the complete state in isolation.

An `intact` result is a storage check. It includes both weight hashes, raw/EMA archive names, optimizer ZIP CRC, marker structure, paired lane counts, matching replay runtime and the publication snapshot and optimizer digest when available. `migration` flags a changed runtime or recorded protocol in an otherwise complete set. `review` includes missing runtime evidence or explicitly synchronous legacy input (`--sync`). A missing pin on a lagged run is invalid. The separate CPU checks for optimizer contents, RNG, lane positions and runtime compatibility are needed before selecting a continuation. A fresh synchronous rollout changes the training trajectory.

## Disk budget

The EMA preflight budgets 24 copies of the latest full dependency set above the [10 GiB reserve](../../../AGENTS.md#safety-rules). At an illustrative 4,200 decisions/s, 24,576 decisions per generation and a 128-generation interval, four hours imply about 19 regular checkpoints plus segment and evaluation boundaries. The multiplier allows for additional boundaries. This is a planning estimate. Account separately for logs, concurrent experiments, temporary files, changing save sizes and time until the next check. A successful check does not guarantee future headroom. The supervisor's emergency disk check has a different purpose and remains unchanged.

At v21618 the five files totaled 122,718,261 bytes (117.03 MiB). The 24-point estimate adds 2.743 GiB to the reserve. The latest check passed at 12.99 GiB free and later failed at 12.65 GiB free with the same intact files. Recheck space before any future start. The unchanged hourly watchdog recognizes the manual user pause and a running evaluation. It has no explicit low-space handoff rule for an EMA job that has already exited. Coordinate this before relying on an unattended storage stop.

A second full inventory reproduced all 36 rows and all archive comparisons. Only free space changed, to 16.80 GiB at that observation.

## Monitor review

Read both enabled T3 tasks and their activity on 12 December 2026. The hourly watchdog and the two-hour EMA task share a conversation. That arrangement offers no documented exclusion across the interval between a check and a launch. The EMA task also skips a night tick when the latest evaluation is less than 3.5 hours old. Its title still mentions cleanup. Step 4 explicitly forbids it.

| Current instruction | Failure path |
| --- | --- |
| Both start with the manual pause and batch reservation checks. | Both recognized the actual pause at v21618 (activity 6497–6501 and 6503–6507). The next hourly tick at 21:39 Swedish time also left it intact (6509–6513). Neither instruction covers every possible STOP. |
| Watchdog steps 3–4 exclude a live evaluation and a user pause from crash recovery. | An EMA process can finish before the storage check fails. The watchdog can then select its restart path with the EMA marker still present. The prompt does not explicitly require marker removal. The [supervisor](../../../experiments/silent_online/public_ppo/ppo_long.py) can exit immediately on STOP. Even a failed launch is an unwanted intervention. |
| EMA step 1 allows recovery of stalled training. Steps 4–5 require a successful inventory only after evaluation. | The next EMA tick has a separate path around the previous failure. Neither ordinary crash path requires the full space budget. Missed EMA ticks also extend the period that the estimate must cover. |
| EMA step 5 removes STOP after success. | A replacement user marker could arrive while the evaluation or hashes are running. Activity 6425 and 6428 showed exclusive creation and tag comparisons in one previous execution. The current prompt does not guarantee that sequence through removal. |

These are reachable instruction paths. No unintended restart after a storage failure was observed or induced. To repeat the audit, list the project's scheduled tasks read-only, fetch each enabled task by its scheduler ID and compare the instructions, enablement, intervals and recent activity. Prompt SHA-256 values at review, in UTF-8 with LF line endings, were `c715375390f63eebaffb72dcc953fc4ea0d97b5f0f2fe3cfec9ebf5c9153ee56` for the watchdog and `0f6dcdcb18d346a71f52b60ca3d84e03a900674f9b93352637c37f6eca2549b9` for EMA. Reconcile any subsequent differences before using the step numbers below.

## Offline restart review

[monitor_preflight.py](../../../experiments/silent_online/public_ppo/monitor_preflight.py) answers one question. Does a stopped run qualify for review under the proposed monitor rules? The baseline is the existing latest-only inventory and the two prompts above. The acceptance criterion was zero candidates on unsafe fixtures, with a candidate for each complete positive control. Use one low-priority CPU thread, small private publications and existing receipts. Stop on any unexpected candidate, input write or disagreement between competing owners. Leave unresolved cases paused. No job, model load, engine or GPU is needed.

1. Both roles refuse any pre-existing STOP, including empty, unrecognized and old EMA markers. A manual pause takes precedence over liveness, age and capacity. The batch reservation also blocks entry. Absence of a running evaluator never transfers ownership. A disabled or uncertain next EMA storage check blocks review even with no STOP.
2. The Windows context `monitor(run, role)` opens the existing empty `.train.lock` read-only. Byte 1 excludes a second monitor for the whole context. The supervisor uses byte 0. Review additionally takes byte 0 without waiting, only while checking the stopped run. A missing, changed or busy lock fails closed. Closing the handles releases the locks. Neither byte is written. The supervisor lock alone cannot serialize an EMA handoff.
3. The context yields `(tag, review)`. The watchdog has no tag. It needs a matching `start` and `end` in the journal, a nonzero return code, no requested reason and no emergency. A silent process disappearance, incomplete journal or requested stop requires investigation. EMA requires a `start` at entry. Its unique tag exists in memory. Only the same context can review that exact marker after a matching user boundary request and clean end. The caller must establish liveness and create the marker exclusively. A review is single use, including on failure. No CLI option adopts a marker.
4. EMA checks the versioned report, latest report, evaluation protocol and 192 unique TIME1129 receipts against the ordinary panel. It verifies capped outcomes, zero host errors, host and current weight digests and committed Smith. Older reports fail. Both roles check for known training, evaluation and simulator workers and reject changes to the marker, reservation, publication names and file identities around the inventory.
5. Require the exact newest generation, the [lagged inventory](#reproduce-the-inventory), a separately approved protocol digest, a matching publication snapshot and optimizer digest. The new review deliberately defers older publications to an operator. This includes v21618, which predates the last two fields. Its [independent restore evidence](schema13-resume-readiness.md) remains valid. Never fall back to an older generation, switch to synchronous collection or reconstruct a missing file.
6. Require the [reserve](#disk-budget) plus at least 24 complete sets and a positive, independently estimated peak for logs, shards, evaluation data, temporary files and concurrent writes. Increase the count if the actual interval requires it. Use the lower of two free-space readings. The monitor must verify the time to the next storage check, including night skips, delays and the generation threshold. If it cannot bound that time, hold.

### Test matrix

Windows CPython 3.14 on 12 December 2026 passed all 84 [monitor cases](../../../experiments/silent_online/public_ppo/test_monitor_preflight.py) and all 15 [inventory cases](../../../experiments/silent_online/public_ppo/test_checkpoint_inventory.py). Synthetic checks used private directories, mocked free space and process observations, and real Windows locks. A second Python process attempted both competing roles. There was no live handoff.

| Scenario | Expected and observed | Cases |
| --- | --- | ---: |
| Both roles with a manual, stale EMA, low-space, empty, malformed or unknown STOP | Hold before opening the lock or inspecting the checkpoint | 16 |
| Complete crash control, manual CLI exit, successful owned EMA and space failure followed by restored space | Only the two valid controls produced a candidate. The original owner could not retry and neither later tick inherited the marker. File bytes and write times survived. | 3 |
| Partial EMA, wrong policy, host or panel, stale output, mismatched end, missing or changed marker, duplicate seed or error receipt | Hold | 17 |
| Two competing processes, supervisor byte, missing or altered lock | Exclude the second monitor through context exit and reject review while the supervisor owns byte 0 | 4 |
| Inactive training at EMA entry, disappeared user marker or unconfirmed crash | Hold | 9 |
| Inactive or unknown EMA coverage, wrong budget or input, exact threshold and one byte short on recheck | Accept the exact threshold with complete evidence. Hold otherwise. | 8 |
| Missing or corrupt dependency, wrong lag, legacy, partial or newer publication | Hold with no fallback | 13 |
| Control or input changes during hashing, known workers or inaccessible process state | Hold on changes, busy workers and unresolved identity. A matching independent PID lookup can identify an unrelated system process. | 14 |

The CLI returned `hold` with `Manual pause` and exit 1 on main before opening any lock or checkpoint. The report checker accepted the archived v21293 reports, protocol and receipts using the current-weight pin from the [CPU audit](../../evidence/resume-audit-v21618.json). This verifies the actual report format independently of the synthetic controls. A separate read-only process check found that psutil returned an empty name for Windows Secure System. The probe now checks a missing name through the system `tasklist.exe` filtered by PID. The local probe then completed. A missing or mismatched PID still blocks review.

Reproduce on Windows outside timing windows. The last two checks require the local pause and the same latest EMA report respectively.

```powershell
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'Idle'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$p = 'experiments/silent_online/public_ppo'
$env:PYTHONPATH = $p
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
py -3.14 -B -m pytest "$p/test_monitor_preflight.py" "$p/test_checkpoint_inventory.py" -q -p no:cacheprovider
$run = 'artifacts/public-ppo-schema13-v114-main'
$audit = Get-Content docs/evidence/resume-audit-v21618.json -Raw | ConvertFrom-Json
# Negative control. No coverage assertion and no allowance for other writes.
py -3.14 -B "$p/monitor_preflight.py" $run --latest 21618 --protocol-sha256 $audit.protocol --other-bytes 0
$pin = ($audit.records | Where-Object version -eq 21293).weights.current.sha256
py -3.14 -B -c "import sys, monitor_preflight as m; m.check_evaluation(m.Path(sys.argv[1]), 21293, sys.argv[2])" $run $pin
```

The CLI models only the watchdog path. Exit 0 and `candidate` describe a snapshot. All exceptions, missing output and any other result require a hold. `--ema-coverage` is an assertion by the caller about the next check. `--other-bytes` and optional `--checkpoints` are estimates. The tool cannot verify scheduler health, unrelated GPU users, future consumption or external authorization. The standalone process has already released its lock by the time a caller can use its exit code. Never chain a launch or STOP removal to that code.

## Proposed monitor edits

**For a later decision only.** Apply both changes together if approved. Retain the cadence, night and progress thresholds, launch configuration references, no-cleanup rule, metric checks and Swedish reporting. Do not copy launch flags into a second source of truth. The text below intentionally leaves both jobs in reporting mode for any intervention lacking a separately approved coordinator.

**Both tasks.** Replace the first two paragraphs with the following text.

> First read the main STOP and check the batch reservation. If any STOP already exists, including an old EMA stop, or either check is uncertain, report a hold and exit. Leave every marker, process, checkpoint and job untouched. Also exit on a reservation or a recorded user pause, even if a marker is missing. Never infer permission from elapsed time, free space, an idle process list or a previous success. Never prune, move, replace or reconstruct checkpoint dependencies. Report zero cleaned files.
>
> No intervention is permitted without the approved single-process coordinator and explicit authorization for unattended operation in the active run record. Otherwise report only. The coordinator must hold the same CKPT-01 monitor context from before the first intervention through launch verification. Abort on contention, stale evidence, unknown activity, another GPU job, unavailable EMA coverage, insufficient storage or any error. Preserve STOP on every failed check. Never retry a failed handoff in another tick.

**Hourly watchdog.** Keep steps 1–2. Replace step 3 and the restart eligibility and direct launch instructions of step 4 with the following text. Keep the existing configuration and post-launch checks as requirements for the coordinator.

> A running or uncertain training, evaluation or host process rules out recovery. A quiet metrics file is insufficient evidence. Diagnose the last matching segment and report its cause. Only an unrequested, non-emergency failure with a nonzero exit and no STOP may go to the watchdog coordinator. Require one fresh successful review of that exact newest end generation under the shared lock. Never remove STOP. If eligible, the coordinator alone may start one continuation and verify the PID and three advancing generations. Otherwise report the blocker and exit.

**Two-hour EMA.** Replace the stalled-training sentence of step 1, the STOP handling of step 2 and the review and restart transition of steps 4–5 with the following text. Keep step 3's evaluation requirements and steps 6–7 after a verified restart.

> If training is inactive or its progress is uncertain, report and exit. Only the watchdog may consider an unexpected crash. When due and advancing, use the EMA coordinator to confirm the live supervisor and segment, storage for evaluation and absence of an existing marker. Under the shared lock create STOP exclusively with this attempt's exact tag. Wait for a clean matching end and all workers to exit. If ownership changes, immediately abort. Evaluate the newest published end generation once with the approved settings. Refuse an existing versioned output.
>
> After successful evaluation, require one fresh review in that same EMA context, including receipts, both lagged pins and the full storage budget. Report free and required bytes. Any failure ends the attempt with STOP retained, even if space subsequently returns. Only the original coordinator may conditionally release its unchanged marker and launch one continuation. Verify the new PID and five advancing generations. A later invocation cannot complete or repeat this handoff.

**Remaining adoption gate.** No such launch coordinator was installed or tested here. A future implementation must obtain fresh process, schedule, GPU and capacity evidence, call `review(latest=g, protocol_sha256=approved_digest, ema_coverage=confirmed, other_bytes=peak, checkpoints=count)` and keep byte 1 held. Revalidate ownership and reservations immediately before intervention. Test conditional removal by file identity against a replacing user marker, simultaneous ticks, owner death, lost coverage and failure between marker release and PID verification in a private harness. A read followed by a path deletion leaves a race. Require no lost user marker and at most one start. Keep a durable hold on uncertain launch outcomes. Until that is demonstrated and approved, use reporting only. Lifting the current user pause requires its own decision.
