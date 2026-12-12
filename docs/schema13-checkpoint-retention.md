# CKPT-01 · Schema 13 checkpoint retention

[Workstation](windows-workstation.md#experiment-storage) · [Run record](../AGENTS.md#active-main-run) · [Experiment register](experiments/README.md)

## Operating decision

Preserve every published boundary and its dependencies. The scheduled EMA job has no permission to prune, replace, move or reconstruct any checkpoint. A successful preflight never authorizes cleanup. If space is tight, report it and plan additional capacity before a restart. Keep the user's pause in force.

## What survives at v21618

The [read-only inventory of 12 December 2026](evidence/checkpoint-inventory-v21618.json) covered 36 published boundaries, 36 optimizers and 41 weights in the main folder. All 36 current weights matched their pins. Exactly 32 predecessors were missing. The file names and SHA-256 values needed to identify them are in the report. The 33 saved EMA versions account for every boundary through v21293. The other three boundaries are newer.

| Versions | Count | Evidence and consequence |
| --- | ---: | --- |
| v21293, v21376, v21504, v21618 | 4 | Both pins, optimizer container, paired lanes, replay settings and runtime identity match the current run. REG-02 also loaded raw and EMA weights, both optimizers, pre-fight state, RNG and lane positions. These are candidates for an exact lagged continuation at the file and CPU state level. |
| v10941 | 1 | Incomplete in main. A complete historical copy survives under `artifacts/elite-bonus-ab-v10941/start`. Use the historical configuration for separate verification. Moving to the present runtime and training options requires migration. |
| v18583, v19903, v20630 | 3 | REG-02 could read the current model and optimizer state. v18582, v19902 and v20629 remain missing. The recorded runtimes differ (fast7, fast14 and fast17). The first two also precede the Smith transition. Any branch without the previous policy changes the continuation. |
| Other surviving boundaries through v17304 | 28 | Each lacks its previous policy and references an older runtime. No exact continuation established. See the per-version rows for differences in replay configuration. |

The seven CPU checks are from REG-02's local `artifacts/schema13-pilots/run-trend-v205xx/resume-audit.json`, with the same protocol SHA as the inventory. No new training or engine was run for CKPT-01. File integrity cannot by itself guarantee successful engine restoration or future bitwise equality.

### Historical archive check

The v10941 marker, optimizer and current policy in the start archive are byte-identical to their surviving main counterparts. Its v10940 SHA-256 is `13491e8550da2cd35acd58a1895479bb6a11456ccdaacc275fb948877aebc578`, exactly the previous pin. Both the runtime manifest and the headless host DLL under `artifacts/public-ppo-schema11-v114-parity4-staging` match the archived protocol. No full runtime verification or optimizer load was performed for this older architecture. Consult the [run history](../AGENTS.md#active-main-run) for historical discounting and later replay and pre-fight changes.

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

- [Timed training](../experiments/silent_online/public_ppo/ppo_timed.py) removes consumed actor shards and obsolete transient policy files. Its lagged protection includes every marked generation and its predecessor at startup and publication. That protection already existed when overlap was introduced. The separate EMA cleanup did not consult it.
- [Checkpoint dependencies](../experiments/silent_online/public_ppo/checkpoint_files.py) and the [supervisor](../experiments/silent_online/public_ppo/ppo_long.py) cover continuation copies and prior-withdrawal archives. A copy uses a fresh staging directory, checks the boundary and compares every file before publishing the directory. Existing archives must match their source. A synchronous legacy copy has no previous pin.
- [Batch promotion](../experiments/silent_online/public_ppo/batch_walltime_ab.py) verifies the winner, links both weights and optimizer, installs the protocol and publishes the marker last. Its fallback history move concerns metrics and episode logs. [Feedback continuation](../experiments/silent_online/public_ppo/check_feedback_resume.py) uses the supervisor copy path. [Expert pilot](../experiments/silent_online/public_ppo/expert_pilot.py) and [teacher](../experiments/silent_online/public_ppo/expert_service.py) expiry concern private working files.
- The EMA job now uses only the read-only latest check below. The manual-pause test remains the first instruction. The watchdog has no checkpoint cleanup step. The schedule, enablement, other steps and other jobs were compared before and after the edit. The job was never invoked as a test.

Newly published boundaries include the effective `protocol_snapshot` as a JSON object and the lowercase SHA-256 of the entire optimizer file as `optimizer_sha256`. This preserves the settings at publication even when a later migration replaces the run's protocol. The older boundaries lack those fields. A runtime match alone cannot prove every historical option. The copying path rejects a mismatch between an embedded snapshot and the protocol being copied.

## Reproduce the inventory

Use Python 3.14 on the stopped local run, outside isolated benchmarks. Set `$train` as in the [workstation instructions](windows-workstation.md#inspect-an-existing-run). Full history streams all pinned weights and optimizer ZIP members. The latest check reads one dependency set. Neither command starts an engine, imports Torch, unpickles state, creates weights or changes the run.

```powershell
$audit = "experiments/silent_online/public_ppo/checkpoint_inventory.py"
py -3.14 -B $audit $train --archive artifacts/elite-bonus-ab-v10941/start `
    --archive artifacts/elite-bonus-ab-v10941/zero/train --archive artifacts/poison-ab-v10941/masked/train
# For a stopped EMA handoff, use the integer just evaluated as $generation.
py -3.14 -B $audit $train --latest $generation --budget-checkpoints 24
```

The [inventory](../experiments/silent_online/public_ppo/checkpoint_inventory.py) reports JSON on stdout. Exit 0 requires intact files throughout the requested scope and no reported issues. Exit 1 means missing, invalid or uncertain dependencies, migration or storage concerns. A malformed inventory or invocation can exit 2. Treat any error or missing output as a failed check. Full history includes every surviving marker, cross-checks optimizer, timing and EMA names and reports unresolved evidence. The latest check requires the requested generation to be newest. It makes no claim about historical rows.

Omit the repeatable `--archive` options to check main alone. Each supplied location must contain a protocol. The tool compares missing predecessor names nonrecursively against their pinned digests. It checks matching archives against their own protocols and compares the remaining three files to main. An external match leaves the main row missing. The history command therefore exited 1 as intended. The tests in [test_checkpoint_inventory.py](../experiments/silent_online/public_ppo/test_checkpoint_inventory.py) use temporary directories only.

Each `protect` list names a dependency set. Keep their union together with all run metadata, v000, logs and evaluation artifacts. No file omitted from a list is a deletion candidate. Never write another generation's data under a missing original name. If an independent copy turns up, verify its bytes against the original pin and test the complete state in isolation.

An `intact` result is a storage check. It includes both weight hashes, raw/EMA archive names, optimizer ZIP CRC, marker structure, paired lane counts, matching replay runtime and the publication snapshot and optimizer digest when available. `migration` flags a changed runtime or recorded protocol in an otherwise complete set. `review` includes missing runtime evidence or explicitly synchronous legacy input (`--sync`). A missing pin on a lagged run is invalid. The separate CPU checks for optimizer contents, RNG, lane positions and runtime compatibility are needed before selecting a continuation. A fresh synchronous rollout changes the training trajectory.

## Disk budget

The EMA preflight budgets 24 copies of the latest full dependency set above the [10 GiB reserve](../AGENTS.md#safety-rules). At an illustrative 4,200 decisions/s, 24,576 decisions per generation and a 128-generation interval, four hours imply about 19 regular checkpoints plus segment and evaluation boundaries. The multiplier allows for additional boundaries. This is a planning estimate. Account separately for logs, concurrent experiments, temporary files, changing save sizes and time until the next check. A successful check does not guarantee future headroom. The supervisor's emergency disk check has a different purpose and remains unchanged.

At v21618 the five files totaled 122,718,261 bytes (117.03 MiB). The 24-point estimate adds 2.743 GiB to the reserve. The latest check passed at 12.99 GiB free and later failed at 12.65 GiB free with the same intact files. Recheck space before any future start. The unchanged hourly watchdog recognizes the manual user pause and a running evaluation. It has no explicit low-space handoff rule for an EMA job that has already exited. Coordinate this before relying on an unattended storage stop.

A second full inventory reproduced all 36 rows and all archive comparisons. Only free space changed, to 16.80 GiB at that observation.
