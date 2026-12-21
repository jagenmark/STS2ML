# PERF-13 · Schema 15 collection on the Ryzen 7 9800X3D

## Measurement contract

Use the closed Phase 4 segment as the uninstrumented control. The local machine has eight physical cores, 16 logical processors and a Radeon RX 9070 XT. At the start of the audit PID 39532 had eight worker children with three simulator processes each. The process environment had no `S15_PROFILE_GROUPS`, `S15_PROFILE_STRIDE`, `S15_EARLY_SEND` or `S15_SCORE_PRIORITY` setting. Schema 14 stayed stopped. The production learner gets the GPU until it exits at the safety boundary.

Use the same pinned pass-6 student, native BF16 4×256×768 actor, NorMuon at 5e-5, start-reference PPO, critic warmups, GPU target pass, EMA journal, gap-v4 and six reserved lanes in an isolated 14-update diagnostic. Preserve every real action, panel, transition, auxiliary label, cut and checkpoint check. One update processes 24 × 4,096 decisions, two epochs and 24 steps with 512/1,024 micro/target slices. The diagnostic writes a new Phase 4 journal under the qualification root. Its results cannot feed back into training.

The [launcher](../../experiments/silent_online/public_ppo/schema15/collection_audit.py) uses the normal exclusive lock, four-sample restart gate and operating monitor. It rejects a pre-existing destination. The [worker probes](../../experiments/silent_online/public_ppo/schema15/collection_probe.py) use the existing [group profiler](../../experiments/silent_online/public_ppo/schema15/overlap_profile.py) entry point. Generation numbers below identify the batch being collected during an update. Learner update `g` consumes batch `g−1`.

| Generations | Purpose |
| --- | --- |
| 0–3 | Initial collection, warmups and first policy overlap, excluded |
| 4, 8, 12 | Internal controls with hot hooks and native queue clock disabled |
| 5, 7, 9, 11 | Exclusive clocks on eight workers plus learner transfer clocks |
| 6, 10 | Every 32nd projection under cProfile, offset by worker, separate pre- and post-projection profiles |
| 13 | Allocation probes only, with short tracemalloc windows |
| Update 14 | Drain and close, excluded |

For the baseline use consecutive learner start times from update 4 through the start of 51. Compare `next_collect_s` with that interval's synchronized `learner_s`. Verify exact agreement with the **following** record's `collect_s`. Keep publication and startup outside the steady-state estimate. The [model](../../experiments/silent_online/public_ppo/schema15/collection_model.py) recomputes the slower branch at each interval. For measured duration D, collector C, learner L and collector speedup F, the predicted duration is `D − max(C,L) + max(C/F,L)`. Fixed costs include actor publication to workers, journaling and other between-update work outside the two timers.

## Reproduction and retention

From the repository root, use a fresh name for any separately scheduled repeat. The report can be rebuilt without opening the GPU. Keep a copy of the closed production `run.json`, `train/protocol.json` and `train/v0.json` under `perf13_live` so later directory rotations do not affect the calculation.

```powershell
$env:PYTHONPATH = (Resolve-Path experiments/silent_online/public_ppo).Path
$root = 'artifacts/s15-phase2b-qual'
.venv/rocm/Scripts/python.exe -u -m schema15.collection_audit perf13
.venv/rocm/Scripts/python.exe -m schema15.collection_report "$root/perf13_live" "$root/perf13" docs/evidence/perf13.json
```

Budget 2 GiB for the new journal, timing-only checkpoints, EMA, log and profiling files, with 15 GiB of operating headroom. Keep the student, live checkpoints, diagnostic endpoints, manifests, simulator logs, raw profiles, coordinator receipts and both journals on the workstation. No optimizer retirement or cleanup is part of this audit. Preserve the existing student and native qualification files and every production pin.
