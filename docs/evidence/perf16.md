# PERF-16 · Oversized S15 deck-pool staging

## Design and measurement plan

[PERF-15](perf15.md) estimated 0.53 s of exposed savings per 98,304 decisions. The primary metric is elapsed time between consecutive learner starts. Use a single private extension with native public route odds in both arms. Restore the pre-temperature recipe from `94c81265` and check its route-only execution fingerprint before adding the cache. Use the same BF16 actor, learner, lane assignment and gap-v4 practice allocation. Leave the simultaneous temperature experiment untouched. Wait for its release of the machine before qualification.

The [private build](../../experiments/silent_online/public_ppo/schema15/perf16_build.py) adds [one entry](../../experiments/silent_online/public_ppo/schema15/deck_cache.h) to each episode's native cache. Only board roots with role `deck_pool` and 65–512 preorder records qualify. The upper bound is a memory policy. Larger trees still use the full cold path. The ordinary cache still handles trees through 64 records. No persistent process-wide owner, mutable simulator row, model output or private target enters the new slot.

The key pins the exact immutable public row and layout tuple. On a cold pack, save the checked CSR columns, relative ends and preorder traversal plan. On reuse, rebase the ends and emit tags, targets, weights and frozen priors using the current decision's order and prior table. Keep the existing local validation path and recheck all preview targets. The native actor DLL, learner forest, ordered actions and sampling code stay unchanged.

Run the [pinned replay](../../experiments/silent_online/public_ppo/schema15/route_replay.py) and differential tests. In the first live-shaped private generation, compare the two sets of actor buffers, bias and board width on every scored decision. Alternate which stager runs first, using separate caches with matching staging histories. The actor sees one result and the sampler draws once. Use that generation only to check parity and estimate staging cycles.

The [crossover](../../experiments/silent_online/public_ppo/schema15/perf16_benchmark.py) uses 24 updates. Skip generations 0–3 and the final drain. Assign the remaining 20 concurrent collections in ten adjacent pairs, five in each order. A uses native routes alone. B adds deck caching. Worker probes are off during these windows. Record generation-level cache counts, coordinator receipt times and worker main-thread CPU from job receipt to result preparation. Use the slower of collection and learner implicitly through measured start intervals. No summing hidden savings across lanes. The [reducer](../../experiments/silent_online/public_ppo/schema15/perf16_report.py) reports both all pairs and pairs with at most 0.10 sampled external Python CPU cores in both intervals. A paired Student interval is descriptive because adjacent updates share trajectories and learning history.

Budget under 1 GiB for disposable source copies, build intermediates, test outputs and a new private journal. Retain the pinned pass-6 student, four-seed public trace, native proof, replay, receipts, external samples, worker evidence, journal, episode data and private v0, v2 and v24 publications. Preserve the 15 GiB operating disk guard. No deployment.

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

In another PowerShell 7 process start `pwsh -NoProfile -File scripts/perf15_external.ps1 -Name perf16cross` immediately before launch. The sampler uses the private PID and exits with the learner. Preserve both the trace and the full run folder.

```powershell
& $py -u -m schema15.perf16_benchmark perf16cross
if ($LASTEXITCODE) { throw "Crossover failed" }
$env:PYTHONPATH = $ppo
& $py -m schema15.perf16_report "$q/perf16cross" $b | Set-Content -Encoding utf8 "$q/perf16-result.json"
if ($LASTEXITCODE) { throw "Reduction failed" }
```
