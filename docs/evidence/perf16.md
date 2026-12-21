# PERF-16 · Oversized S15 deck-pool staging

**Keep the implementation private.** On the 9800X3D and RX 9070 XT, the complete 24-update crossover measured **2,818 → 2,855 training decisions/s (+1.31%)**. Four uncontended pairs from an earlier interrupted attempt favored the control. Across all 14 usable pairs, the gain was **0.60%** and the paired interval included zero. Main-thread CPU cost fell in every pair. I would keep the bounded slot available for the next pipeline experiment and leave it out of the training bundle pending evidence of a repeatable wall-clock gain.

## Measured effect

The [ledger](perf16.json) includes raw intervals, all eight worker arrivals and CPU times, native counters, exclusion lists, proof, replay digest and checkpoint hashes. Throughput divides total decisions by total elapsed time. Positive savings favor the cache. Intervals below are descriptive 95% paired Student intervals in seconds saved per update.

| Comparison | Pairs won | Routes only, dec/s | With cache, dec/s | Change | Seconds saved [interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full crossover, all pairs passed the filter | 8/10 | 2,818 | 2,855 | +1.31% | 0.451 [0.006, 0.897] |
| Interrupted run, uncontended pairs | 0/4 | 2,796 | 2,765 | −1.11% | −0.393 [−0.777, −0.009] |
| Combined sensitivity check | 8/14 | 2,812 | 2,829 | +0.60% | 0.210 [−0.173, 0.593] |

The two final pairs supplied 65% of the full run's elapsed savings. The first eight pairs alone gave +0.58%. These are neighboring generations in one evolving learner per run. Workload and scheduling variation limit precision. Both runs started with the same seed stream, so the combined result serves only as a sensitivity check. Treat the [PERF-15](perf15.md) estimate of 1.51% as a model.

| Full crossover | Routes only | With cache |
| --- | ---: | ---: |
| Training interval | 34.887 s | 34.435 s |
| Collection | 34.761 s | 34.299 s |
| Learner including staging and targets | 28.338 s | 28.694 s |
| Collection beyond learner | 6.423 s | 5.605 s |
| Worker main-thread CPU per decision | 2,006.9 µs | 1,935.5 µs |
| Mean last-worker delay over average arrival | 496 ms | 493 ms |
| Board tokens per decision | 39.02 | 39.10 |

Collection finished last in every timed interval. The cache saved 71.4 µs of worker CPU per decision in the full run, or 0.877 CPU seconds per group on average. Per-group mean savings ranged from 0.708 to 1.023 CPU seconds. The final group arrived 0.455 s earlier on average. Another 0.007 s came from the collection tail. Other overhead grew 0.011 s. Only **0.451 s** reached the training interval. The learner took 0.356 s longer on average in cache windows, so the change in exposed collection alone overstates the speedup. Worker CPU omits asynchronous inference, simulator execution, descheduling and waits. The comparison cannot assign the residual to any one of these. Across the two runs, main-thread savings averaged 67.5 µs per decision [56.2, 78.8].

Both column and traversal caches saw 638,718 hits and 18,493 fills in the full run's ten timed candidate generations, a **97.19%** hit rate among eligible occurrences. The first-generation shadow timed 86,347 scored decisions in each run. Its full-run staging cost fell from 304.4 to 239.9 µs per score and scheduled thread cycles fell 21.8%. These dual-stage measurements include probe overhead and use matching independent caches. They cannot be added to the crossover gain.

## Correctness and isolation

- The [private tests](../../experiments/silent_online/public_ppo/schema15/tests/test_perf16_deck.py) exercise admission boundaries, replacement, independent episodes, rebasing, prior interning, repeated owners, invalid schema, target revalidation and the arm switch. The native actor gate passed 10,000 rows over 500 distinct inputs with zero mask errors. It checks actor precision independently of cache equivalence.
- Exact pinned replay reproduced `c6bd457b2c5b0a6fc08713a12a886a7a73817b140f2192394d96695220e98c10` on 405 decisions and 2,122 logits, including 26 hits and three fills. Checks included public observations, binding identity and order, staging bytes, logit bytes, sampled action, binary log probability and PCG64 state. Both full-batch shadows compared every scored decision before inference, with 58,158 hits and 1,817 fills apiece. Forced actions still bypass scoring. No new RNG calls.
- The candidate's first batch in both runs matched the prior control's 337,877,344 serialized bytes in length and 14,000 macro decisions. Separate ROCm training runs have slightly different loss values from update 1. Exact replay applies to matched inputs. No claim of identical independently trained weights.
- The temperature run ended at its own v51 safety gate. Its separate CPU evaluation finished before the first crossover. A new external GPU probe started while the first crossover was running. A graceful stop of **only** the private journal drained at v16. The external CPU filter removed pairs 8–9 and 14–15, including the GPU overlap. The sampler uses five-second observations. Short jobs can escape it, particularly in the interrupted run. After the probe exited, a fresh full run completed with a separate check for additional ROCm launches. Peak sampled competing Python demand across its timed intervals was 0.008 cores. No per-step timing probes ran during the crossover.
- The v16 and v24 receipts match their checkpoint hashes. Before and after the benchmark, the active temperature v51 checkpoint, receipt, native actor proof and execution fingerprint matched. The v51 checkpoint SHA-256 was `b92b11a3999b2ad00b53289852a3cb010eb3267e226a65b9dfcd5b91a44bebec`. No production code, resume state, deployment flags or lane assignments changed in this experiment.

## Design and measurement plan

[PERF-15](perf15.md) estimated 0.53 s of exposed savings per 98,304 decisions. The primary metric is elapsed time between consecutive learner starts. Use a single private extension with native public route odds in both arms. Restore the pre-temperature recipe from `94c81265` and check its route-only execution fingerprint before adding the cache. Use the same BF16 actor, learner, lane assignment and gap-v4 practice allocation. Leave the simultaneous temperature experiment untouched. Wait for its release of the machine before qualification.

The [private build](../../experiments/silent_online/public_ppo/schema15/perf16_build.py) adds [one entry](../../experiments/silent_online/public_ppo/schema15/deck_cache.h) to each episode's native cache. Only board roots with role `deck_pool` and 65–512 preorder records qualify. The upper bound is a memory policy. Larger trees still use the full cold path. The ordinary cache still handles trees through 64 records. No persistent process-wide owner, mutable simulator row, model output or private target enters the new slot.

The key pins the exact immutable public row and layout tuple. On a cold pack, save the checked CSR columns, relative ends and preorder traversal plan. On reuse, rebase the ends and emit tags, targets, weights and frozen priors using the current decision's order and prior table. Keep the existing local validation path and recheck all preview targets. The native actor DLL, learner forest, ordered actions and sampling code stay unchanged.

Run the [pinned replay](../../experiments/silent_online/public_ppo/schema15/route_replay.py) and differential tests. In the first live-shaped private generation, compare the two sets of actor buffers, bias and board width on every scored decision. Alternate which stager runs first, using separate caches with matching staging histories. The actor sees one result and the sampler draws once. Use that generation only to check parity and estimate staging cycles.

The [crossover](../../experiments/silent_online/public_ppo/schema15/perf16_benchmark.py) uses 24 updates. Skip generations 0–3 and the final drain. Assign the remaining 20 concurrent collections in ten adjacent pairs, five in each order. A uses native routes alone. B adds deck caching. Worker probes are off during these windows. Record generation-level cache counts, coordinator receipt times and worker main-thread CPU from job receipt to result preparation. Use the slower of collection and learner implicitly through measured start intervals. No summing hidden savings across lanes. The [reducer](../../experiments/silent_online/public_ppo/schema15/perf16_report.py) reports both all pairs and pairs with at most 0.10 sampled external Python CPU cores in both intervals. A paired Student interval is descriptive because adjacent updates share trajectories and learning history.

The initial budget was about 1 GiB per journal. The interrupted run plus the repeat took free space from 18.84 to 17.11 GiB, above the 15 GiB operating guard. Retain the pinned pass-6 student, four-seed public trace, native proof, replay, receipts, external samples, worker evidence, journals, episode data and private v0, v2, v16 and v24 publications. The source copies and test intermediates are disposable. No cleanup or restart was performed.

## Reproduction

Use fresh identifiers in place of the two names below. Run from the repository root in an exclusive window with the main jobs inactive. The private builder requires the PERF-15 commit in local history. It copies the existing actor DLLs and patches only the staged source, leaving the active proof intact.

```powershell
$py = ".venv/rocm/Scripts/python.exe"
$ppo = (Resolve-Path experiments/silent_online/public_ppo).Path
$q = (Resolve-Path artifacts/s15-phase2b-qual).Path
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONPATH = $ppo
& $py -m schema15.perf16_build perf16candidate
if ($LASTEXITCODE) { throw "Build staging failed" }
$b = "$q/perf16candidate"
$env:PYTHONPATH = "$b;$ppo"
$env:S15_PARITY_REPORT = "1"
& $py -m pytest "$b/schema15/tests/test_perf16_deck.py" "$b/schema15/tests/test_perf16_report.py" "$b/schema15/tests/test_accelerated.py" -q --basetemp="$b/test1"
if ($LASTEXITCODE) { throw "Differential tests failed" }
& $py -m schema15.perf16_benchmark | Set-Content -Encoding utf8 "$b/replay.json"
if ($LASTEXITCODE) { throw "Replay failed" }
& $py -m pytest "$b/schema15/tests/test_phase2b_native.py::test_native_gate[shape1]" -q --basetemp="$b/test2"
if ($LASTEXITCODE) { throw "Native gate failed" }
```

In another PowerShell 7 process start `pwsh -NoProfile -File scripts/perf15_external.ps1 -Name perf16quiet` immediately before launch. The sampler uses the private PID and exits with the learner. Preserve both the trace and the full run folder.

```powershell
& $py -u -m schema15.perf16_benchmark perf16quiet
if ($LASTEXITCODE) { throw "Crossover failed" }
$env:PYTHONPATH = $ppo
& $py -m schema15.perf16_report "$q/perf16quiet" $b | Set-Content -Encoding utf8 "$q/perf16-result.json"
if ($LASTEXITCODE) { throw "Reduction failed" }
```

For the retained evidence, add `--stopped "$q/perf16cross"` to the reducer before the pipe. This reads the separately verified v16 journal for the sensitivity check. No repeat of the interruption is required.
