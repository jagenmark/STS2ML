# A separate fast18b teacher and the private restore test

**PERF-02 · 12 December 2026.** Both requested checks are complete. Use the separate teacher for offline batches. Keep codec35 private and retain T. Keep existing services, the default search host and [main training](../../windows-workstation.md#run-settings) unchanged. The earlier [teacher panel](../schema13/search-reuse-v21618.md#current-teacher-on-earlier-questions) measured a 14.93% increase in steps per CPU-second relative to fast16 on 96 archived questions. This timing excludes concurrent training and does not measure playing strength.

## Decision rules

1. **Can the teacher run independently with the measured implementation?** Stage the original fast18b PIMC host with its own transformer reuse DLL. Pin the manifest, check the actual host, actor, row decoder, direct pipe and both caches, and require matching full output digests on the 96 original questions with v21618 EMA. A failure keeps the ordinary teacher as the only verified path.
2. **Does codec35 justify more work?** Follow the existing local `throughput-v21293/plan35.txt`. Compare T, the bounded teacher, with V, the private snapshot variant that supports the Overgrowth encounter iterator. Use all 280 earlier questions twice per arm. Rotate within questions and reverse both question and arm order on the second pass. Use one active lane, 4 × 2 proposals, the same horizon and a locked pair on four fresh confirmation worlds after a positive screen. Check every digest, request, owner, job count, step count, winner and gate against `teach33a`. The digest covers complete scores, worlds, results and targets. Stop on any discrepancy or invalid restore.

Divide all simulated steps by total Python and engine CPU seconds, including ineligible questions. Require a reproducible 5% gain over T on the complete workload. Inspect both orders, game-cluster uncertainty and the [same load screen](../schema13/search-reuse-v21618.md#decision-and-method). Report the 184 additional questions and long prefixes separately. They cannot rescue a failed primary comparison. Keep T on mixed evidence. Even a pass only justifies independent validation. The codec remains private.

The [original snapshot and pilot](pimc-closeout-v21618.md#when-to-resume) predate this test. The authorized budget was one isolated 15-minute CPU window with under 250 MiB of new storage and a 23.3 GiB disk floor. All engine work finished between 22:48 and 22:52 CET after early release. Free disk was 24.44 GiB before the paired test and 24.43 GiB after. No GPU or training ran.

## What passed

**Use fast18b as a separate offline teacher.** The [numerical record](../../evidence/pimc-teacher-fast18b.json) identifies the checked package, code and results. The 113-file copy occupies 26.5 MiB in file contents, excluding the existing .NET installation. Both launches verified the actual host and actor process mappings, direct replies, the row decoder, compiled encoders and cache bindings. The instrumented check advanced the row serial from 3 to 6,107, recorded 1,554 public frame hits and 1,667 native hits in 4,695 probes. These counters include initialization.

Each of the 96 complete results matched all eight of its saved references. The ordinary labeling command then produced byte-identical per-question results and all ten compressed targets. Each invocation performed 67 eligible searches, 642 restores and 6,104 simulated steps. The remaining 29 inputs were ineligible. This is a functional check of packaging. The [earlier matched timing](../schema13/search-reuse-v21618.md#current-teacher-on-earlier-questions) measured 622.6 → 715.5 steps/CPU-s (95% interval for the gain +11.28% to +18.97%). CPU use fell from 19.61 to 17.06 seconds for the same 192 requests. Sampled private memory rose from 215 to 265 MiB per worker. The frame limit is 16 MiB per lane plus Python overhead. Native storage can use 20 MiB per inference workspace.

## Private iterator decision

**Retain T. The extension did not deliver a repeatable 5% gain on the complete workload.** Keep codec35 private. The comparison used the original fast18b control and external reuse DLL from the prior experiment. Both arms used frozen code32. The packaged teacher above ran separately.

| Panel | Questions / games | Steps per CPU-second, change and 95% interval | Steps per wall second, change and 95% interval |
|---|---:|---:|---:|
| Full workload | 280 / 157 | +4.17% (+2.33% to +6.20%) | +2.77% (+1.53% to +4.20%) |
| Additional questions | 184 / 128 | +4.05% (+2.19% to +6.07%) | +2.67% (+1.47% to +4.03%) |
| Long eligible prefixes | 74 / 74 | +11.32% (+6.93% to +16.06%) | +10.21% (+7.03% to +13.85%) |

All 1,120 calls matched the original hashes and counts, including both orders. Each variant handled 560 requests, of which 396 were eligible, with 3,988 restores and 35,856 steps. There were 28 distinct confirmed recommendations. The repeats use the same questions. The intervals resample paired games 8,192 times on one workstation. The additional questions were outside the original 96-question screen and had already appeared in the prior 280-question test.

| Full workload | CPU s | Wall s | Steps/CPU-s | Steps/s | Requests/s | Median / p95 ms | Peak private MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| T, bounded reuse | 51.88 | 53.16 | 691.2 | 674.5 | 10.53 | 82 / 263 | 318 |
| V, private iterator | 49.80 | 51.72 | 720.0 | 693.2 | 10.83 | 78 / 270 | 331 |

For eligible searches alone, T → V gave 7.52 → 7.73 searches/s with median 108 → 101 ms and p95 284 → 289 ms. Peak memory is sampled per worker including its engine. Minimum free RAM was 16.31 GiB. Both workers stayed resident with only one active.

### Selective routing

Using V only on the 74 long eligible questions and T elsewhere would save an estimated 1.78125 CPU seconds of the 2.078125 saved by always using V (85.7%). Holding total steps fixed, 51.875 / (51.875 − 1.78125) implies +3.56% steps per CPU-second. Applying the same subtraction to elapsed times gives about +3.35% steps per wall second. This calculation combines observed subgroup times without measuring routing overhead or cache interactions. It still falls below the 5% CPU threshold on the original mix. Revisit if the workload shifts toward long prefixes.

### Validation

The two passes gave +3.12% and +5.33% per CPU-second. 56 of 70 paired eight-question blocks passed the load screen, giving +4.39% on that subset. Background use averaged 0.86 and 0.95 other cores. The timers cover the full teacher call, including eligibility and confirmations. Startup, reading the archive, model refresh and queue waiting are outside timing.

V recorded 774 successful restores (387 and 387 by pass), 498 fallbacks, 0 disabled captures and 0 invalid snapshots. Counts may overlap. The original implementation had only 104 hits, all on the first pass. Combined restore time changed from 8.04 to 6.44 seconds in this comparison. Matching these cases cannot establish equivalence for all hidden state.

The gain is concentrated in long prefixes. They consumed 17.52 of 51.88 CPU seconds for T and 15.73 for V. If their relative saving held and other requests cost the same in both variants, their share of baseline CPU would have to rise from 33.8% to about 47% to reach a 5% overall throughput gain. This is a workload estimate. The observed interval includes 5%, but the overall estimate and first pass missed the threshold.

Local inputs are in `artifacts/throughput-v21293`. The private runner, `teach35e.jsonl` and per-panel summaries are in `artifacts/perf02-evening-21618`. The runner preserves the original schedule and scoring, isolates new output, checks the frozen manifests and enforces the higher disk floor. The [original analysis](pimc-closeout-v21618.md#restoring-long-teacher-prefixes) and its 1.03% result describe the earlier build. No new concurrent timing or strength experiment ran. The two requested decisions are complete. Broader PERF-02 work is paused before its [ordinary exit criteria](../roadmap-2026-12-26.md#when-to-close-a-performance-track). Reopen only for a concrete CPU constraint or a decision about timely corrections per lost PPO hour.

## Using the separate teacher

[The later complete-game trial](pimc-budget-v22016.md#private-restore-correction-before-restarting-the-trial) found a lost public value on Wongo’s Mystery Ticket in this host family. The correction is confined to that private trial. A root mismatch still invalidates the affected teacher request. Verify the map variable and both restore passes before considering a teacher migration.

The [launcher](../../../scripts/archive/pimc/pimc_teacher_fast18b.py) labels archived combat questions. It calls [the existing teacher](../../../experiments/silent_online/public_ppo/expert_search.py) directly in a fresh process, uses its EMA and budget, and checks its pins against [the service protocol](../../../experiments/silent_online/public_ppo/expert_service.py). It has no connection to a learner or an offer queue. The regular service clears inherited `PUBLIC_*` settings when spawning a child. Pointing that service at the new host alone would omit the row and body options.

Use 64-bit Windows CPython 3.14 on the tested AVX-512 workstation with NumPy, psutil, the project’s pinned bridge, .NET tools, local msgspec and compiled v4 wire, v3 role and v2 response extensions. Staging requires the exact local `artifacts/pimc-restore-fast18b-cards` bundle and `artifacts/throughput-v21293/search-panels1.dll`. The latter was built with [transformer reuse](../schema13/search-reuse-v21618.md#implementation-and-reproduction). The audit also needs the original `teach32a.jsonl`, archived inputs and v21618 weights. These files are local. A rebuild with a different binary hash needs its own review.

From the repository root, use the staged copy if present. This workstation already has it. The audit used `check01` and `labels01`. The example uses fresh names. Choose new names on repeat calls.

```powershell
$tool = 'scripts/pimc_teacher_fast18b.py'
if (-not (Test-Path -LiteralPath 'artifacts/pimc-teacher-fast18b-reuse')) {
    py -3.14 -I -B $tool --reserve-gib 23.3 stage
    if ($LASTEXITCODE) { throw 'Teacher staging failed' }
}
py -3.14 -I -B $tool --reserve-gib 23.3 check check02
if ($LASTEXITCODE) { throw 'Teacher audit failed' }
$questions = 'artifacts/schema13-pilots/feedback-v17920/inputs2'
$weights = 'artifacts/public-ppo-schema13-v114-main/train/v21618.npz'
py -3.14 -I -B $tool --reserve-gib 23.3 run labels02 $questions $weights --limit 96
if ($LASTEXITCODE) { throw 'Teacher labeling failed' }
```

- **Stage.** Copy the manifest members into a new `artifacts/pimc-teacher-fast18b-reuse`. The new manifest includes the local actor. Verify all hashes, independent copies and both asset junctions. No compilation or shared DLL replacement occurs.
- **Check.** Verify the first 96 roots in SHA-256 order of file name. Compare every result, target, paired job, world, raw score, owner, gate, winner, step and restore count against all four historical variants and both passes. Require positive cache hits and advancing row serials. Instrument scores only during this check.
- **Run.** Supply a directory of compatible `root-*.z` slots and a numbered Schema 13 EMA checkpoint with gamma 1. Omit `--limit` to take all questions. The launcher selects committed upgrades, fast wire, the direct pipe, public row references and both caches. It uses one below-normal lane, batch one and the default 4 × 2 screen with four independent confirmation worlds. Snapshots stay off.
- **Read.** Use only `artifacts/pimc-teacher-run-<name>` directories with `complete.json`. Inspect the manifest, per-question `results.jsonl` and confirmed `target-*.z` files. [The slot decoder](../../../experiments/silent_online/public_ppo/expert_stream.py) checks each written target. Archived advice does not grant training eligibility. The launcher's local `STOP` in the output folder halts between questions. It checks for 6 GiB each of free RAM and commit, and for 0.10 GiB of disk margin above the selected floor.
- **Fallback.** A wrong manifest, binding, checksum or replay result stops the job. Discard incomplete outputs from consideration. In a clean process use the ordinary [rehearsal](../../../experiments/silent_online/public_ppo/expert_search.py) with the existing fast16 host, its own actor, current campfire settings, `--prune` and a fresh destination. Leave row references and the body cache unset. The standard service and search defaults need no rollback.

[Fixture tests](../../../scripts/archive/pimc/test_pimc_teacher_fast18b.py) run without a game process.

```powershell
py -3.14 -I -B -m unittest discover -s scripts -p test_pimc_teacher_fast18b.py -v
```
