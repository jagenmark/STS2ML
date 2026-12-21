# PERF-14 · Native route odds and combat projection on the 9800X3D

**Prioritize public route odds. Keep both candidates in the private build.** The 24-lane crossover with the real GPU learner measured **+10.0%** training throughput from native odds. All seven retained blocks improved. Combat fusion alone measured **+0.9%**. Adding it to routes saved a further 0.345 s/update on average, with a paired range from −0.194 to +0.885 s. The combined result was **+11.1%**. That does not establish a repeatable marginal combat gain.

The public replay and same-state differential checks passed. The first benchmark stopped after the comparison windows with an unresolved ROCm device assertion, and a separate attempt lost a simulator connection during warmup. No live change or checkpoint migration was made. Before deployment, investigate the device assertion using captured failing inputs if it recurs, and require a clean full-length run of the intended release build. Keep the current lane assignment. Forest construction, collector bookkeeping, transport and solver changes remain deferred.

## End-to-end results

The performance estimate uses seven complete four-way blocks with no known competing job, or 688,128 decisions per configuration and 2,752,512 total. Each measurement used the pinned pass-6 student workload. It did not advance the v51 training run.

| Concurrent collector | Training dec/s | Change | Collector dec/s | Elapsed s | Collect s | Learner s | Exposed collect s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 2,589 | — | 2,598 | 37.967 | 37.839 | 27.365 | 10.474 |
| Route odds | 2,848 | +10.01% | 2,859 | 34.513 | 34.384 | 28.049 | 6.335 |
| Combat | 2,612 | +0.87% | 2,621 | 37.641 | 37.513 | 27.725 | 9.787 |
| Both | 2,877 | +11.12% | 2,887 | 34.168 | 34.049 | 27.852 | 6.197 |

The collector rate uses collection time alone. Training uses consecutive update starts, including overhead. Exposed collection is the positive part of collection time minus the simultaneous learner time, averaged across windows. The learner finished last in 0 of 28 retained windows. Its input is one generation older, so differences between learner columns cannot be attributed to the simultaneous collector alone.

| Comparison | Elapsed s saved | Paired 95% range, s | Faster blocks | Collect s saved | Collector rate change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Routes over control | 3.454 | 2.803 to 4.105 | 7/7 | 3.455 | +10.05% |
| Combat over control | 0.326 | -0.555 to 1.207 | 6/7 | 0.327 | +0.87% |
| Both over control | 3.799 | 3.395 to 4.202 | 7/7 | 3.790 | +11.13% |
| Add combat to routes | 0.345 | -0.194 to 0.885 | 5/7 | 0.335 | +0.98% |
| Add routes to combat | 3.473 | 2.626 to 4.320 | 7/7 | 3.464 | +10.17% |

Mean board size across treatments ranged from 38.69 to 38.99 tokens per decision. Mean macro decisions per batch ranged from 10,634 to 10,960. Each batch retained 24,576 reserved rows. Menus and trajectories differ between windows. The paired ranges describe variation across blocks.

## Worker balance

[Before the port](perf14-balance.md), mixed workers received about 528 map results per timed batch and fresh-only workers received 716. The fresh-only pair spent 1.98 s more CPU on noncombat post-projection work. Other stages offset half of that gap. This made route odds a worker-balancing opportunity as well as a CPU optimization.

| Arm | Fresh last | Fresh Δ s | Last two s | Equalize all s | Within roles s | After last s | Last count by group 0–7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Control | 6/7 | +0.672 | 0.370 | 1.061 | 0.557 | 0.795 | 0 · 1 · 0 · 0 · 0 · 0 · 3 · 3 |
| Route odds | 0/7 | -0.188 | 0.139 | 0.666 | 0.455 | 0.638 | 2 · 3 · 0 · 0 · 2 · 0 · 0 · 0 |
| Combat | 2/7 | +0.799 | 0.334 | 1.054 | 0.404 | 0.732 | 0 · 0 · 1 · 1 · 2 · 1 · 0 · 2 |
| Both | 2/7 | +0.193 | 0.063 | 0.429 | 0.239 | 0.644 | 1 · 2 · 0 · 0 · 1 · 1 · 0 · 2 |

The coordinator timestamps each primary reply before opening its shard. Fresh Δ compares the mean arrival of groups 6 and 7 with groups 0–5, which each own one practice lane. Last two is the maximum gain possible from speeding up the last group alone while keeping the others fixed. After last includes panel work and bank completion.

Equalize all splits total arrival time perfectly across eight groups. Within roles holds the two role averages fixed. Both estimates hold all other work fixed and stop at the concurrent learner. For the combined path these optimistic scenarios imply +1.27% and +0.71% training throughput respectively. Real lanes are indivisible and share inference, host latency and caches. These estimates do not establish achievable scheduler gains.

### Lane exchanges and exclusive clocks

The four separate diagnostic generations also ran under CPU contention in D, A, A, D order. A is control and D enables both changes. The worker clock follows each lane only while the collector generator is executing. It assigns scheduled thread cycles to the innermost scope and normalizes by whole-window thread CPU time. Inference, suspended generators and other group work stay with the group. The route clock surrounds summaries, including dispatch. Combat stops at the checked early callback, before the calculator and simulator dispatch. Calls outside a resumed lane, including group-level cut handling, stay in group overhead. Wall is inclusive of descheduling within that scope. Only elapsed time saved on the slower branch improves throughput.

| Arm | Scope | Calls | CPU s/worker | Worker range s | Wall s/worker | CPU µs/call | CPU µs/decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | Map summaries | 9,154 | 4.347 | 3.184–6.281 | 4.697 | 7597.2 | 353.7 |
| Control | Combat before dispatch | 162,288 | 5.682 | 5.001–6.353 | 6.790 | 560.1 | 462.4 |
| Both | Map summaries | 9,256 | 0.110 | 0.097–0.137 | 0.129 | 189.4 | 8.9 |
| Both | Combat before dispatch | 161,262 | 5.255 | 4.718–5.623 | 6.622 | 521.4 | 427.7 |

Each line covers 16 worker-windows with 12,288 training decisions each. These probes include overhead and varying trajectories. They cannot isolate the two changes from each other.

| Generation | Arm | Best hindsight lane pair | Modeled s saved | Same pair on other window, s saved |
| ---: | --- | --- | ---: | ---: |
| 20 | D | 6 ↔ 8 | 0.049 | 0.000 |
| 21 | A | 6 ↔ 9 | 0.398 | -1.194 |
| 22 | A | 7 ↔ 10 | 0.446 | -1.279 |
| 23 | D | 6 ↔ 9 | 0.257 | 0.000 |

The exchange model enumerates all single swaps of unreserved lanes 6–23 between different groups and the option of no swap. It transfers only measured lane CPU seconds, keeps group overhead fixed, recomputes the latest arrival, and caps the saving at concurrent learner completion. Testing each chosen pair in the other same-arm window checks repeatability. A negative saving means a slower batch. Changing worker ownership for real could change inference batching, lane history, RNG and practice scheduling. No lane, draw or practice ticket moved.

Neither exchange chosen with both optimizations saved time on the other window. The two exchanges chosen under control lost 1.19 and 1.28 s on their other windows. With the original role gap gone in the route-only arm, the evidence gives no stable exchange to implement.

## What the learner ceiling means

The [archived comparison](perf14-learner.md) resolves the apparent factor of two. Phase 2a measured 6,077–7,395 decisions/s across three architectures. The matching shape delivered 7,054/s in a **single** clean 13.936 s update with prepacked, device-resident slices reused 96 times, 24.21 board tokens per decision, Adam and no concurrent collectors. The clock already included target inference. The live path processed 38.73 board tokens per decision, real trajectories, NorMuon, transfers, guards and concurrent CPU collection.

The [PERF-13 baseline](perf13.md) averaged 8.888 s staging and targets plus 19.405 s remaining learner work across 47 warm intervals. The quoted 8.83 s is close to 8.824 s across v3–51 including the drain. The fixed ceiling is 98,304 / (28.293 + 0.136) ≈ **3,458/s**, conditional on the learner maintaining that pace. Adding all staging to the Phase 2a time double counts target work. The single live drain took 24.134 s with 5.331 s through staging. One drain cannot separate contention from workload differences.

Additional confirmation host clocks, in seconds per update, partition the staging marker as follows.

| Window | Panel | Begin | Block pop | Pack and gaps | Target forward | Targets | Stats | Marker | Full learner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v20–23 mean | 0.978 | 0.007 | 0.424 | 10.114 | 0.839 | 0.100 | 0.014 | 12.475 | 32.581 |
| v24 drain | 1.012 | 0.002 | 0.344 | 4.415 | 0.626 | 0.078 | 0.004 | 6.481 | 26.323 |

Pack and gaps includes constructing target and training slices, transfers, bookkeeping between calls and any waits there, including the macro array readback. Target forward times the host call, which can return with GPU operations in flight. Targets includes the return of predictions to CPU, advantage calculation and transfer back. Pending GPU work can be charged to later calls. These host intervals cannot identify individual GPU kernel times. Block pop includes CRC, opening, copying and decoding. The extra CPU job remained active during these probes. Do not assign the 10.114 s figure directly to the historical 8.888 s marker. The large change on the drain justifies testing packing and transfer waits with a matched real batch if the learner becomes limiting.

The follow-up checked 6,960 batch transfers on the host. The last 290 also matched both offset tables on the device, with added synchronization on the drain. The second shadow generation included 16,630 practice and 7,094 seed-replay decisions. It matched 98,352 projections, fused 80,843 of 80,898 combat plays, and took the new odds path for all 4,512 known-odds calls. It reused the layout 3,959 times and reused all suffixes 3,931 times.

## What changed

### Native public route odds

The old dispatch in [FastRows](../../experiments/silent_online/public_ppo/schema15/accelerated.py) requires a known fire flag, absent odds and no event-only rule. Normal public memory starts at 10%, 2% and 3%. [PERF-13](perf13.md) sampled 273 calls, of which 252 entered the Python dynamic program (92.3%). That sample does not retain every rejection reason. The new full-generation check observed 5,515 known-odds calls and 355 missing-odds calls in 5,870 map menus. All had a known fire flag and the normal event rule. Thus the original guard alone excluded 94.0% there. These are different samples.

The recorded four-seed corpus has 23 unique map-and-root requests on just four layouts. The [candidate](../../experiments/silent_online/public_ppo/schema15/route_odds.py) keeps one immutable snapshot of public coordinates, room types and ordered edges per episode cache. The existing native structural kernel handles requested roots and fire state. The [new kernel](../../experiments/silent_online/public_ppo/schema15/route_odds.h) builds path counts, shop restrictions and sorted edges once. It memoizes expected counts at a node by the three odds, previous shop, monster suppression and event-only status. Fire history affects coverage only. Values at or above 100 give the same rolls until reset. This compression operates on a private copy and never mutates public history.

Later map choices can reuse the exact state reached inside an earlier branch. In the 24-lane shadow generation, 4,854 of 5,515 new calls reused the layout and 4,833 (87.6%) needed zero new conditional states. The kernel evaluated 1,763,397 new states and served 1,038,734 cache hits including within-call graph joins. On the recorded panel 19 of 23 queries needed zero new states. Caching entire menu answers would have yielded zero hits there.

The path weights use the same multiply, divide and accumulation order as [Python](../../experiments/silent_online/public_ppo/schema15/routes.py), with FP contraction disabled. All-shop detection considers dead ends, which otherwise carry no probability. Boss nodes terminate paths. Category field order follows original edges, floating point reductions follow sorted coordinates, and Python still computes log2. The old missing-odds path remains available. The new path falls back for unsupported inputs, more than 256 nodes, paths above 2⁵² or more than 65,536 retained suffix states. Invalid public edges still fail.

### Fused combat projection

[Private dispatch](../../experiments/silent_online/public_ppo/schema15/combat_projection.py) sends ordinary decoded single-board combat plays to [one extension entry](../../experiments/silent_online/public_ppo/schema15/combat_projection.h). It constructs the ordered board and address map, merges context fields in manifest order, binds enemies and inventory, groups piles, builds hand and history rows and assembles the checked action menu. It reuses the existing card, timeline and command kernels. Inventory reuse includes enemy addresses and absolute board offset because even an untargetable enemy shifts potion positions. The cache remains local to the episode.

Cold leaves, unusual contexts, player attributes, the checked host encoder and calculator stay on their original paths. Known draws, orbs, Osty, nested boards, custom hooks and noncombat decisions use the general projector. Validation still precedes early simulator dispatch. Forecast and calculation run afterwards with a second checked binding comparison. No simulator state, future labels or RNG are passed to either new kernel as additional features. The calculator, search algorithm, trajectory logic, transport, practice mix and policy are unchanged.

## Correctness and isolation

- The [differential route cases](../../experiments/silent_online/public_ppo/schema15/tests/test_route_odds.py) check exact float representations, typed values, root and field order on 60 generated DAGs and explicit suppression, saturation, missing history, modified edges, dead ends, overflow and rejection cases. The first prototype misplaced coverage fields before the min/max fields. The ordering test caught it before timing.
- The [combat cases](../../experiments/silent_online/public_ppo/schema15/tests/test_fused_projection.py) compare cold and warm caches, in-place changes, reversed menus, reference identity, hidden-field perturbations, invalid bindings, optional rows, nested callbacks and staged bytes.
- [Recorded replay](../../experiments/silent_online/public_ppo/schema15/route_replay.py) follows four pinned teacher trajectories, including 12 forced maps. It compares all 405 projected decisions and staged arrays, 1,290 summary fields including 152 odds, 2,122 BF16 logits, sampled choices, log probabilities and resulting PCG64 state. Teacher choices advance the trace, and independent matched streams test sampling. Route-only and combined builds reproduced the Python transcript SHA-256 `c6bd457b2c5b0a6fc08713a12a886a7a73817b140f2192394d96695220e98c10`.
- At generation zero of the primary run all 98,352 projection calls, including checks and cut observations, matched the existing production path in decision equality, action identity and staged bytes. All 78,832 combat plays reached fusion. Only the original result drove the simulator. The shadow has no extra policy draw. The generation supplied 98,304 training decisions.
- The actor proof is a separate numerical gate comparing the CPU actor against the framework on 500 distinct inputs over 20 passes. It had zero mask errors, FP32 max error 8.94e-8, BF16 mean KL 3.68e-8 and BF16 top-1 agreement 99.2%. Exact replay above compares the *same* BF16 actor across projection implementations.
- Exact public replay does not imply bit-identical independent GPU training runs. The primary run's first raw model hash, terminal count, shard bytes and expansion counts match both PERF-13 starts. Even the two earlier control runs differed slightly in first-update loss. All three used the control output during initial collection.
- [The builder](../../experiments/silent_online/public_ppo/schema15/perf14_build.py) materializes a private package, extends the existing CPython method table and adds the new sources to the execution fingerprint. The public manifest, simulator signature, actor DLLs and student's restore contract stay intact. The original package, actor proof, training directories and pins are untouched. Baseline workers use the original methods in the same private binary, with the same worker-level dispatch overhead. No live process was launched or paused.

## Timing design

The [runner](../../experiments/silent_online/public_ppo/schema15/perf14_benchmark.py) starts each disposable run using the pinned pass-6 student, 4 × 256 × 768, native BF16 actors and RX 9070 XT learner, NorMuon at the existing schedule, two PPO epochs, 512/1,024 slices, 24 steps and 98,304 decisions/update. Eight persistent workers own three lanes each. Six lanes retain their original gap-v4 practice responsibility. Each arm sees every group with the same ticket and RNG rules. The GPU runs only one training job, with no simultaneous evaluation.

The [reducer](../../experiments/silent_online/public_ppo/schema15/perf14_results.py) verifies build fingerprints, publication and workload clocks where available. Generation 0 is shadowed, generations 1–2 cover the second critic warmup and first policy input, and generation 3 is the first policy overlap. Generations 4–35 were assigned `ABDC BCAD CDBA DACB` twice, switching at generation boundaries. Each block contains one of each configuration. The learner consumes the previous batch. Treatment follows the **concurrent collector**, using update g’s next collection and the interval from start g to start g+1.

No worker hot-path probes run during comparison windows. The coordinator records primary and panel arrivals, lane counts and bytes. Those fixed costs remain in the measured interval. The rate divides total decisions by total elapsed time. The primary control rate of 2,589/s is within 0.1% of the earlier uninstrumented 2,590/s. This consistency check cannot isolate the cost of the coordinator hooks. Each private launch starts from the same student and uses a continuous learner across all arms. Switching can leave a cold cache on a partially completed episode.

### Interrupted primary run

The first timed implementation is pinned in `86eaa8bf`. The primary run recorded 35 successful updates. An unrelated CPU workload started at 20:31:37 CET, during interval 34. On update 36, after the next block of instrumentation had begun, ROCm reported a device assertion in `repeat_interleave` with expected size 84,945 and cumulative size 1,070,890,603. This was the first use of stream timing events and the learner was consuming the preceding route-only generation. The failed slice was in transient shared memory. The available evidence does not establish a cause. No update with a failed integrity check was accepted.

I wrote a private STOP and ended only the hung benchmark owner after a minute without a response to the stop and more than two minutes without a learner update. Its workers exited. The primary directory retains its STOP, stale PID record, partial journal and external log. It has no valid completion receipt for v36. The last entire four-way block (32–35) is excluded, even though its first windows preceded the competing job. The reducer checks the precise interruption, assignment, generation sequence and assertion log. All seven retained blocks (4–31) precede the competing process and failure. Their last interval ends at start 32. No incomplete diagnostic data contribute.

A separate, exclusive post-failure process matched CPU and GPU repeat outputs 192 times using three monotonically increasing synthetic offset arrays with the same output count. These were different inputs. The original assertion remains unresolved. Do not copy the candidate into the live runtime based on these timings alone.

### Independent confirmation

Review identified edge cases outside the standard decoded-host path. The follow-up preserves one-shot roots on a bounded-cache fallback, delegates malformed fire flags and generic player mappings to Python, and holds a strong reference to an enemy row across the Python address callback. The control projector, workload, compiler options and policy are unchanged.

The first confirmation attempt (`perf14confirm`) completed two shadow generations, then one worker lost its simulator pipe on a command flush during generation 3. The coordinator observed EOF. This was a separate failure before timed collection. The process exited, the log and journal were kept, and no trigger was identified. It contributes no timings or parity counts below.

A fresh run (`perf14cross`, source `b4b979cb`) starts from the same student, flips the combat factor at every position of the first 16-window square, checks projections on generations 0 and 2, and reverses the order of the four diagnostic windows. Its learner verifies monotone host offsets and exact final counts for sparse scatter and memory spans before each transfer. Only the final drain also checks the returned device offsets against the CPU. These checks are included in this run’s learner times. No extra GPU timing events are recorded.

Each four-window block gives one paired difference in elapsed seconds. The [ledger](perf14.json) shows separate results for seven primary and four confirmation blocks. Primary paired ranges use the block mean ± 2.447 standard errors with six degrees of freedom. These are descriptive intervals. Adjacent trajectories, shared learning state and variable host scheduling preclude independent-trial claims. No cold, shadow, probe or drain interval enters the throughput comparison.

### Timing under CPU contention

A separate CPU diagnostic started again during the restart and used four additional workers during the comparison. A sidecar sampled process CPU counters every five seconds, excluding the benchmark tree and existing background services. It bracketed each interval on both sides. A block enters the clean pool only if every interval is free of sampled outside Python processes. This conservative rule can exclude an idle process and miss activity shorter than the sample interval.

The observation log, clock alignment and raw journals are hashed in the ledger. The original run relied on contemporaneous process checks and creation times. No comparable five-second trace exists for that run. The two sets of timings remain separate. The follow-up provides a stress test of the hardened build under a different CPU load.

All 164 samples bracketing the follow-up timing windows contained an outside process. The sampled processes accounted for approximately 2,628 aggregate CPU seconds across the observed increments. Every follow-up block was excluded from the clean estimate. The follow-up completed all 24 updates, including publication and drain.

| Arm | Contended dec/s | Change | Windows |
| --- | ---: | ---: | ---: |
| Control | 1,885 | — | 4 |
| Route odds | 2,031 | +7.74% | 4 |
| Combat | 1,876 | −0.46% | 4 |
| Both | 1,975 | +4.80% | 4 |

Under contention the combined arm lost to routes alone in all four pairs, by 1.358 s/update on average. This further weakens the case for deploying the larger combat change. Its small measured CPU reduction did not predict a consistent throughput benefit. The follow-up also had extra offset checks and edge-case hardening. The two runs cannot isolate the effect of contention alone.

## Verification and retention

The hardened private package passed 73 focused CPU tests including the native actor gate. A further 56 checks ran against the original import path, including the final reducer and overlap contracts. These suites overlap. The live v51 checkpoint SHA-256 remained `876fd0274e9de36c22cf290287b48f8d5b00001f582d82686e2aafe21768459a`, the receipt remained `c645282145ef8b4adaf2217086e42c2426d710bae00c494af2cf71b474583471` and the live execution fingerprint remained `9f78e09d2bd3ef43b823139decbc0f8e4a5334f08d49c6d734e0b0557da2d411`. Schema 14 retained its STOP. Both private build fingerprints, replay and actor results, worker receipts and timing file hashes are in the ledger. The qualification directories, logs, episode journals, partial runs and timing checkpoints remain local. Free disk after the run was 22.11 GiB. No cleanup, publication to a live directory or push was performed.

All seven retained private checkpoint files matched their local receipts. The v24 follow-up journal ended with `reason=complete`. I reran both archived analyses and compared the regenerated ledger with the committed result. All three checks passed.

## Reproduction on Helmer

Keep both trainers inactive and reserve the GPU. Use a fresh name for every build and benchmark directory. The private launcher checks the worker lock, stop flags, startup memory gate and available disk, then uses the existing monitor. Keep the 15 GiB operating disk reserve. Reported times include the fixed coordinator timestamps. The machine-local qualification journals and timing-only checkpoints stay under `artifacts/s15-phase2b-qual`. Do not resume them as training.

The primary is archived at `86eaa8bf`. Use the current private build and host-clock confirmation for fresh measurements. Start from the repository root with the approved student, simulator and CPU actor DLLs available.

```powershell
$ppo = (Resolve-Path experiments/silent_online/public_ppo).Path
$q = (Resolve-Path artifacts/s15-phase2b-qual).Path
$py = ".venv/rocm/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONPATH = $ppo
$build = "fresh_perf14_build"
& $py -m schema15.perf14_build $build --combat
$b = Join-Path $q $build
$env:PYTHONPATH = "$b;$ppo"
$env:S15_PARITY_REPORT = "1"
$tmp = Join-Path $env:TEMP ("perf14-" + [guid]::NewGuid().ToString("N"))
& $py -m pytest "$b/schema15/tests/test_route_odds.py" "$b/schema15/tests/test_fused_projection.py" "$b/schema15/tests/test_phase2b_native.py::test_native_gate[shape1]" --basetemp=$tmp -q
if ($LASTEXITCODE) { throw "Parity gate failed" }
& $py -m schema15.route_replay | Set-Content -Encoding utf8 "$b/replay-routes.json"
if ($LASTEXITCODE) { throw "Routes replay mismatch" }
& $py -m schema15.route_replay --combat | Set-Content -Encoding utf8 "$b/replay.json"
if ($LASTEXITCODE) { throw "Replay mismatch" }
$left = Get-Content "$b/replay-routes.json" -Raw | ConvertFrom-Json
$right = Get-Content "$b/replay.json" -Raw | ConvertFrom-Json
if ($left.transcript_sha256 -ne $right.transcript_sha256) { throw "Transcript mismatch" }
# Once the machine is reserved, run this once with a unique output name.
& $py -u -m schema15.perf14_benchmark fresh_perf14_confirm --confirm
```

Recompute the original ledger without launching any training, using current source and the saved local directories.

```powershell
$env:PYTHONPATH = $ppo
& $py -m schema15.perf14_results "$q/perf14" "$q/perf14final" --confirm "$q/perf14cross" "$q/perf14verified"
```
