# PERF-13 · Schema 15 collection on the Ryzen 7 9800X3D

**Recommendation · Start with public map odds, then fused combat projection.** Under the assumptions below they save about 2.58 and 1.97 seconds per update individually. Together they model **2,962 decisions/s, up 14.3%**. At half those local gains the estimate falls to **2,768/s, up 6.9%**. Forest owner construction is a small, well-bounded third port. A change to the solver, sampling or rollout transport would have much less effect.

This is a measurement-only audit. The measured rates and the [supporting data](perf13.json) come from the production segment and an isolated diagnostic with the actual GPU learner. All implementation speedups and effort estimates are hypotheses. No training path, C++ implementation, schema, policy or curriculum was changed.

## Where collection limits training

The uninstrumented student completed **4,620,288 decisions in 1,783.63 s**, or **2,590 decisions/s**, over 47 consecutive warm intervals. Collection finished last in all 47. The mean learner-start interval was 37.950 s (median 37.777, p95 39.384). The average interval comprised **37.813 s of collection overlapping 28.293 s of learning**, plus 0.136 s elsewhere. Staging and target computation occupied 8.888 s of the learner branch.

The collector held up the learner by **9.520 s/update** on average (range 8.353–11.222). This is the total exposed budget for collector-only work at fixed learner speed. The mean learner time supports 3,474 decisions/s before external overhead, or **3,458 decisions/s** with it. The median crossover needs 1.333× collection speed and the slowest observed crossover needs 1.391×.

| Collector factor | Mean collection, s | Mean training interval, s | Decisions/s | Training speedup | Learner limits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1× observed | 37.813 | 37.950 | 2,590 | 1.000× | 0/47 |
| 1.25× | 30.251 | 30.387 | 3,235 | 1.249× | 0/47 |
| 1.5× | 25.209 | 28.430 | 3,458 | 1.335× | 47/47 |
| 2× | 18.907 | 28.430 | 3,458 | 1.335× | 47/47 |
| 3× | 12.604 | 28.430 | 3,458 | 1.335× | 47/47 |

These are steady-state projections. They do not price a stop, evaluation, cold start or full checkpoint rotation. Contention could change. The final unoverlapped learner update alone took 24.134 s, equivalent to 4,073 decisions/s. One drain is insufficient to predict sustained throughput. Measure overlap again as collection approaches 30 s.

## Priority by expected wall time saved per engineering day

The local column is the assumed reduction of the eligible time in that row. A 50% reduction means a 2× speedup of that work. Collector and training columns show the resulting **whole-branch and end-to-end factors**. Saved and cap are seconds per update. The cap removes the entire measured worker stage including any coincident GC and descheduling, while preserving other stages and the learner. The last column divides modeled seconds saved by the midpoint of the estimated engineering days including parity tests. Small differences are below the precision of the experiment.

| Rank | Candidate | Local | Collector | Training | Saved | Cap | Days | s/day |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Public route odds within non-play calculation | 50% | 1.0732× | 1.0729× | 2.578 | 4.634 | 2–4 | 0.859 |
| 2 | Fused combat projection | 50% | 1.0549× | 1.0547× | 1.969 | 4.908 | 5–9 | 0.281 |
| 3 | Forest owner indices and history | 67% | 1.0111× | 1.0110× | 0.414 | 0.608 | 1–3 | 0.207 |
| 4 | Reply processing and choice decode | 33% | 1.0244× | 1.0243× | 0.899 | 2.727 | 3–7 | 0.180 |
| 5 | Trajectory, observation and step bookkeeping | 33% | 1.0202× | 1.0201× | 0.748 | 2.775 | 4–8 | 0.125 |
| 6 | Combat setup, grouping and annotation | 50% | 1.0137× | 1.0136× | 0.510 | 1.333 | 3–7 | 0.102 |
| 7 | Score waits and polling | 15% | 1.0135× | 1.0135× | 0.505 | 3.451 | 3–7 | 0.101 |
| 8 | Existing native actor preparation | 20% | 1.0134× | 1.0133× | 0.499 | 3.122 | 4–8 | 0.083 |
| 9 | Frame publication | 33% | 1.0111× | 1.0110× | 0.413 | 1.625 | 3–7 | 0.083 |
| 10 | Other public projection | 33% | 1.0126× | 1.0126× | 0.472 | 1.638 | 4–8 | 0.079 |
| 11 | Enemy forecasts | 50% | 1.0055× | 1.0055× | 0.209 | 0.479 | 2–4 | 0.070 |
| 12 | Scheduling loop, readiness and submit | 33% | 1.0054× | 1.0054× | 0.204 | 0.881 | 2–4 | 0.068 |
| 13 | Actor wrapper and arrays | 50% | 1.0034× | 1.0034× | 0.129 | 0.339 | 1–3 | 0.064 |
| 14 | Action sampling | 50% | 1.0042× | 1.0042× | 0.158 | 0.457 | 2–4 | 0.053 |
| 15 | Public forest setup and conversion | 50% | 1.0035× | 1.0034× | 0.130 | 0.261 | 2–4 | 0.043 |
| 16 | More coupled-search cases in C++ | 50% | 1.0054× | 1.0054× | 0.204 | 0.400 | 4–8 | 0.034 |
| 17 | Auxiliary traces and labels | 50% | 1.0024× | 1.0024× | 0.089 | 0.235 | 3–5 | 0.022 |
| 18 | Direct action outcomes | 50% | 1.0017× | 1.0017× | 0.065 | 0.150 | 3–7 | 0.013 |
| 19 | Simulator read waits | 10% | 1.0017× | 1.0017× | 0.065 | 0.963 | 3–7 | 0.013 |
| 20 | Pickle, mapping and copies | 50% | 1.0005× | 1.0005× | 0.018 | 0.036 | 3–7 | 0.004 |
| 21 | Existing native solver | 50% | 1.0001× | 1.0001× | 0.002 | 0.007 | 2–4 | 0.001 |

The estimates favor compact, deterministic code with an existing native entry point. Forest indices can use a single pass and direct array writes. Projection spans public schema checks, caches and Python callbacks, which makes parity costlier. Reply and trajectory work crosses simulator, restore, label and checkpoint boundaries. Those broad buckets need a narrower profile before committing to a port. Polling, IPC and already-native work have less obvious ways to remove time. Treat nearby ranks as ties. The model discounts time likely hidden by scoring and recomputes the last worker, as described under [reading the clocks](#reading-the-clocks).

The model estimates 2.45–3.11 s saved across the four instrumented windows for routes before normalizing to production, versus 1.92–2.47 s for combat fusion. At the same local fractions with all stage wall time eligible, projected production savings rise to 2.69 and 2.50 s. A shift in the last worker can make combined gains larger or smaller than the sum of individual results.

| Combined native scope | Collector | Training | Interval | Decisions/s | At half local gains |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public route calculation and combat projection | 1.144× | 1.143× | 33.19 s | 2,962 | 2,768/s |
| Add forest owner construction | 1.164× | 1.163× | 32.63 s | 3,012 | 2,788/s |
| Also add combat setup, grouping and annotation | 1.185× | 1.184× | 32.05 s | 3,067 | 2,809/s |

Even the four changes leave collection last on all 47 control intervals. Reprofile after each measured gain. In particular, halving a broad stage is ambitious if its time includes native work, validation or GC that the new code still has to do.

## What to move into the extension

**Public map calculations came first.** Workers 6 and 7 have no practice lane and finished last in three of four timed collections. They spent 505–528 µs per decision after projection outside `combat_play`, compared with 328–395 for workers 0–5. On the last worker this section averaged **526 µs**, above combat projection's **433 µs**. Across all workers the order reverses. Optimizing by the average worker would miss the most promising first change.

The two samples captured 1,029 non-play calculator calls. Of 273 calls to [FastRows.summaries](../../experiments/silent_online/public_ppo/schema15/accelerated.py#L634), 252 entered Python and 21 called the [native route kernel](../../experiments/silent_online/public_ppo/schema15/route_kernel.h). The kernel currently requires known fire history, unavailable odds and no event-only constraint. Python [route summaries](../../experiments/silent_online/public_ppo/schema15/routes.py#L156) occupied 89.4% and 87.6% of sampled `calc_macro.calculate` cumulative time (88.6% pooled). The recursion ran 231,573 times and advanced immutable memory 321,556 times. These counts include branches and repeated states. The nested timings overlap.

Extend the existing route kernel to the common known-odds path first. A compact memoized state for room, odds and public flags would avoid repeated dictionaries and dataclass replacements. The timed bucket also includes non-route calculations and validation. cProfile can exaggerate call-heavy recursion, so the estimate below assumes a reduction of half of the **whole bucket**. Add a direct route timer to the first parity comparison. Do not equate 88.6% of sampled calculator time with 88.6% of the timed bucket.

**Fused combat projection has the largest average worker budget.** Across 5,115 sampled combat menus the pre-calculation path called `_s15` 98,393 times (19.24/menu) and JSON encode 129,830 times (25.38/menu). Per menu that includes 8.50 numeric calls, 5.54 fields reads, 2.20 card batches and one each for timeline, commands and validation. There were 7.24 `record` builds, 12.51 card/item `get` calls and 10.63 checks per menu. These are visible Python calls, including callbacks visible to cProfile. They omit some work initiated in C. The other 1,029 projections crossed into `_s15` 27,018 times in total.

Combat sample self shares were 12.3% JSON encoding, 10.8% `project`, 7.0% `record`, 3.4% `get`, 3.2% `check` and 15.3% in all visible `_s15` methods together. These shares reflect the profiler. Keep the existing compiled card, timeline, command and validation work. A fused public builder would have to eliminate repeated key encoding, Python field and reference dictionaries, temporary tuples and record construction to halve the whole stage. Reducing dispatches alone has no measured 2× justification. Keep the final decision available for panels, forest construction and cuts. Actor preparation is measured separately.

### Combat calculation

The 324,499 `combat_play` projections took 570 µs per such menu through first validation. [calculate_combat](../../experiments/silent_online/public_ppo/schema15/calc.py#L479) and its descendants took another 221 µs per such menu, or 173 µs CPU and 182 µs elapsed averaged over **all** decisions. Forecast and final validation are separate. The 68,907 other projections include selectors during combat. This split differs from the policy's macro flag.

The dominant movable pieces are 2,414,270 annotations, snapshot assembly and the residual menu loop. Of the 324,499 fast snapshots, 4,362 invoked full construction. There were 77,072 fast operation lookups and 99,357 generic operation builds including misses and non-simple cases. The group preparation clock includes class sorting, conversion and native eligibility checks. Building the per-card groups in the menu loop shares its 35.0 µs with eligibility, poison, masks, duplicate handling and the remaining Python logic. A number for dictionary insertion alone would require another probe.

Only 43,294 menus reached [search dispatch](../../experiments/silent_online/public_ppo/schema15/fast_search.py). There were 18,869 native hits and 24,425 Python fallbacks with 440,880 nested plays. A native solve averaged 11.4 µs per invocation versus 629 µs for a fallback. These are different cases. The native solver used 0.55 µs per overall decision. If porting more combat work, handle the snapshot, variant conversion and annotation together, and retain every unsupported-case check. The fallback handles different state and effect combinations and has a much smaller overall budget than its time per call suggests.

### Forest and trajectory construction

The [public forest](../../experiments/silent_online/public_ppo/schema15/packed_forest.py) and owner block took 194.4 µs CPU and 195.7 µs wall per decision. Native traversal already took 91.7 µs wall. Python public setup, root list conversion, tag and prior indexing took 16.4 µs plus 7.9 µs in public array construction. History preparation, owner loops and owner conversion together took 79.7 µs. A worker's mean ranged from 50.0 to 120.0 µs, while the last worker averaged only 66.3 µs. The timing includes any GC triggered inside these scopes.

Each decision created a positions dictionary and a route dictionary, indexed 36.32 live and 21.81 historical entries and mapped 6.27 actions on average. Across 384 blocks, 4,992 owner-array conversions produced 1,291 bytes of owner arrays per decision. Have the existing traversal deliver contiguous owner indices, references and pooled history directly. Preserve the two history roles and ordering. The owner loop includes both dictionary costs, bookkeeping and scale construction. Only 9.6 µs was in owner list-to-array conversion itself.

The inherited collector's 94.5 µs self wall time includes row creation, terminal and cut logic, counters and returning to the generators. Separately, observation and pending-step self took 55.6 and 72.5 µs. Including summary and private tail makes 235.8 µs wall and 216.8 µs CPU in the trajectory scenario. Inherited label processing was 22.7 µs wall, including 8.9 before, 6.0 raw, 2.4 after and 5.5 for finish, pack and take together. There was one sample per row, including 41,230 without multi-action actor packing. A native sampler would have to match the exact RNG and floating-point path for a projected 0.16 s/update.

## Exclusive worker ledger

Four timed collections comprised 393,216 decisions across 32 worker windows. All entries are **µs per collected decision**, including work on cuts and validation. Each self interval belongs to one row. The before-wait column is the subset potentially hidden by a blocking score wait. Last is elapsed time on the worker whose primary reply reached the coordinator last in each window. Range compares the eight workers' four-window elapsed means. The last-worker average can exceed that range. Multiply a column by 0.012288 to get seconds for one three-lane worker. For the learner divide seconds per update by 0.098304 to obtain µs per decision.

| Stage | CPU | Wall | Before wait | Last | Worker range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combat projection | 443.8 | 470.2 | 77.8 | 432.5 | 405.4–515.7 |
| Other projection | 138.3 | 145.4 | 12.2 | 142.6 | 121.6–176.9 |
| Forecast | 49.7 | 52.0 | 6.6 | 51.7 | 40.7–81.2 |
| Combat validation and postprocessing | 20.3 | 21.7 | 4.4 | 20.9 | 20.8–22.3 |
| Other postprocessing including routes | 381.8 | 394.8 | 5.8 | 525.7 | 327.7–528.3 |
| Combat snapshot and fallback construction | 30.6 | 32.3 | 6.7 | 31.6 | 30.8–34.1 |
| Operation variants and lookups | 9.8 | 10.1 | 0.5 | 6.9 | 5.3–22.1 |
| Group preparation and solver dispatch | 2.3 | 2.5 | 0.6 | 2.6 | 2.0–2.8 |
| Combat loop and grouping outside dispatch | 32.7 | 35.0 | 6.6 | 32.9 | 30.8–51.0 |
| Annotations | 48.8 | 51.1 | 8.1 | 41.3 | 41.1–60.8 |
| Direct outcomes, end turn, additive | 10.7 | 11.3 | 1.0 | 13.0 | 9.2–13.4 |
| Native solve | 0.5 | 0.5 | 0.2 | 0.6 | 0.4–0.7 |
| Coupled search fallback | 37.9 | 39.1 | 1.0 | 37.3 | 33.4–52.3 |
| Native actor packing | 274.5 | 288.1 | 46.0 | 270.0 | 262.5–301.6 |
| Staging wrapper | 27.4 | 29.6 | 5.4 | 29.3 | 29.2–30.1 |
| Public forest setup and conversion | 24.1 | 24.2 | 0.0 | 22.6 | 22.4–25.0 |
| Native forest traversal | 91.0 | 91.7 | 0.0 | 87.1 | 85.7–95.2 |
| History lookup construction | 38.6 | 38.9 | 0.0 | 31.7 | 15.5–82.6 |
| Owner loop, positions, refs and routes | 31.1 | 31.3 | 0.0 | 25.5 | 25.5–45.4 |
| Owner arrays | 9.5 | 9.6 | 0.0 | 9.1 | 8.9–9.8 |
| Pending collection self | 85.2 | 94.5 | 18.7 | 91.1 | 90.2–97.0 |
| Observe self | 52.7 | 55.6 | 4.7 | 51.6 | 50.8–57.7 |
| Pending step self | 65.6 | 72.5 | 12.2 | 94.9 | 60.7–96.4 |
| Practice transitions and tickets | 68.1 | 72.4 | 1.9 | 62.7 | 61.6–100.8 |
| Action sampling | 36.4 | 39.9 | 9.8 | 39.5 | 39.2–40.3 |
| Auxiliary traces and labels | 21.2 | 22.7 | 4.0 | 20.3 | 20.5–23.8 |
| Reset, checkpoint, summary and private tail | 14.7 | 14.8 | 0.0 | 9.6 | 11.7–16.3 |
| Frame publication | 142.0 | 153.4 | 24.6 | 140.5 | 136.5–183.7 |
| Simulator sends | 17.3 | 39.3 | 5.6 | 38.0 | 37.8–40.6 |
| Simulator reads | 28.1 | 74.3 | 5.9 | 84.4 | 68.7–87.9 |
| Receive outside read and choice decode | 151.7 | 163.2 | 23.5 | 201.0 | 136.2–185.4 |
| Choice decode | 72.3 | 78.3 | 9.2 | 108.2 | 67.0–111.7 |
| Readiness checks | 19.4 | 21.7 | 5.4 | 21.6 | 21.3–22.4 |
| Polling sleep | 0.3 | 13.9 | 0.0 | 14.9 | 10.7–17.8 |
| Score submit | 16.7 | 21.2 | 0.4 | 20.7 | 20.8–21.8 |
| Score wait | 7.7 | 279.8 | 0.0 | 284.2 | 264.2–300.7 |
| Panel offer | 8.9 | 9.8 | 2.3 | 9.7 | 9.7–10.0 |
| Residual pipeline loop | 28.8 | 33.8 | 7.6 | 33.8 | 33.3–34.6 |
| Pickle dumps | 1.9 | 1.9 | 0.0 | 1.9 | 1.9–2.0 |
| Shared mapping creation | 0.1 | 0.1 | 0.0 | 0.1 | 0.1–0.1 |
| Copy, descriptors and mapping bookkeeping | 1.1 | 1.1 | 0.0 | 1.1 | 1.1–1.2 |
| Worker shard CRC | 1.2 | 1.2 | 0.0 | 1.1 | 1.1–1.3 |
| Primary IPC send | 1.6 | 1.8 | 0.0 | 1.4 | 1.5–2.0 |
| Worker setup | 1.2 | 1.2 | 0.0 | 1.3 | 1.0–1.4 |
| **Total** | 2547.7 | 3047.9 | 318.7 | 3148.7 | 3001.8–3116.8 |

### Scheduling, simulator waiting and the last worker

| Group | Last of 4 | Primary s | Main CPU s | Three hosts CPU s | Async scoring s | Panel wait s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 37.79 | 31.66 | 10.51 | 13.84 | 0.92 |
| 1 | 0 | 36.89 | 30.27 | 10.93 | 14.21 | 1.82 |
| 2 | 0 | 37.02 | 31.18 | 10.90 | 14.21 | 1.68 |
| 3 | 0 | 37.20 | 31.19 | 10.93 | 13.94 | 1.50 |
| 4 | 0 | 37.19 | 31.05 | 10.93 | 14.28 | 1.51 |
| 5 | 0 | 37.17 | 31.00 | 10.82 | 14.25 | 1.52 |
| 6 | 1 | 38.06 | 31.88 | 10.25 | 13.34 | 0.63 |
| 7 | 2 | 38.30 | 32.22 | 10.26 | 13.44 | 0.39 |

The timed coordinator spent 40.19 s per collection. Last groups were 6, 0, 7 and 7. For the last worker, about 0.659 s elapsed before worker timing began, 38.69 s during its primary work, then the coordinator received its reply at 39.356 s and took another 0.835 s through panel collection and bank completion. That last span includes replies and processing. The last worker had already finished its previous cleanup by the time the corresponding collection started. The mean gap from median arrival to last was 1.242 s (0.641–1.852 s). The final menu spread across the three lanes in one worker was 0.367 s on average, p95 0.533 s. The workers' 1.247 s average panel-request wait largely reflects the same straggler time. Counting both would inflate potential gains.

The typical worker used 31.31 main-thread CPU seconds, plus 12.83 CPU seconds on its other threads and 10.69 across its simulator children. The BF16 queue reported 13.94 elapsed seconds of scoring (1,134 µs/decision). The worker spent **3.44 s** in score waits, with 114,259 of 351,986 waits taking at least 50 µs. Roughly 10.5 s of scoring appears covered by other work. Scheduling delay and wake-up time make that an approximation. Saving a millisecond of scoring need not save a millisecond of training. Native actor packing is synchronous and separate from the queue.

The receive and choice-decode path takes 241.6 µs wall before adding actual simulator reads. Reads include pipe transfer and self CPU. Their 74.3 µs wall minus 28.1 µs CPU leaves about 46.2 µs of off-CPU time, which also includes scheduling. Continue saves and map fetches used 40.1 µs wall together, play-card reads 18.0 µs, and both restore commands 5.4 µs. Polling slept 13.9 µs. After extracting all these stages, generator work, readiness checks, submit and panel handling, **loop_other is 33.8 µs**, about 0.42 s per worker including instrumentation. Preserve lane progress, practice ticket order, restore deadlines and panel priorities in any later scheduler test.

### Rollout transfer

Production wrote 329.2 MiB of shard payload per batch on average. Each timed worker dumped twelve protocol-5 blocks, allocated twelve mappings, copied each payload and computed its CRC. That path averaged 4.37 µs per decision including CRC, about 54 ms per worker. Opening the 96 mappings took 2.54 ms per batch in the coordinator. The copy measurement includes descriptor construction and cleanup registration. The separate primary IPC send also carries stream, label and panel metadata.

| Learner operation | CPU ms/update | Wall ms/update | Wall µs/decision |
| --- | ---: | ---: | ---: |
| Verify CRC | 225.1 | 229.7 | 2.34 |
| Copy out of Windows mapping | 41.6 | 42.1 | 0.43 |
| Pickle loads | 46.1 | 46.7 | 0.48 |
| Pop, release, close and remaining work | 62.8 | 67.2 | 0.68 |
| Total | 375.6 | 385.8 | 3.92 |

Halving copy and loads would save about 44 ms on the learner branch. It finished first in every baseline interval, so this part has no modeled effect on current training throughput. Even complete removal of worker dumps, mapping and copy would free only about 36 ms on the training path. Keep the existing CRC and Windows lifetime checks.

## Profiling overhead and representativeness

| Window | n | Collection s | Learner s | Interval s | Collection vs off | Interval vs off | Same generations in production, collection s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Production, uninstrumented | 47 | 37.813 | 28.293 | 37.950 | — | — | 37.813 |
| Diagnostic, hot hooks off | 3 | 38.379 | 29.145 | 38.512 | reference | reference | 37.928 |
| Exclusive timers | 4 | 40.190 | 29.390 | 40.304 | +4.72% | +4.65% | 37.892 |
| Sampled cProfile | 2 | 38.859 | 29.877 | 38.989 | +1.25% | +1.24% | 38.629 |
| Allocation sampling | 1 | 39.092 | 29.148 | 39.219 | +1.86% | +1.84% | 37.648 |

Production used 386.0 µs of elapsed training time per decision at the machine level. The concurrent branches averaged 384.7 µs collection and 287.8 µs learning, with 96.8 µs exposed collection. A worker's per-decision elapsed time in the ledger is larger because eight workers run concurrently.

The internal controls retained the coordinator log, worker boundary records and mode selection. Their mean collection time was 1.50% above the full production mean. Exclusive timing added 1.81 s versus internal controls, or 6.06% over matching production generations. Control collections ranged from 37.68 to 38.93 s. Sampled and allocation differences are smaller than that spread. The sample sizes and changing trajectories preclude treating these deltas as exact overhead or the stage times as uninstrumented costs. The model transfers fractions to the production rate. Per-call timers can especially inflate frequently invoked short methods such as annotation and queue operations.

| Mean per collected batch | Production | Timed |
| --- | ---: | ---: |
| Fresh rows | 74,019 | 73,941 |
| Practice rows | 19,326 | 20,008 |
| Seed replay rows | 4,959 | 4,356 |
| Macro decisions | 10,891 | 10,860 |
| Packed records/decision | 18.10 | 18.27 |
| Board tokens/decision | 38.70 | 39.21 |
| Menu tokens/decision | 6.17 | 6.27 |

Every update retained 24,576 reserved rows. Real practice and replay usage varied, and unused reserved capacity could produce fresh rows. Initial model, optimizer, controller, EMA, protocol, native, simulator and execution fingerprints matched. The first four batches matched on audited workload fields, including shard size. Small GPU-run loss differences were already present during warmup (first loss difference −1.24×10⁻⁶). The first workload differences appeared at generation 4 with hot hooks off, before the first timed collection. These are comparable online workloads with independent trajectories. Exact action-by-action parity between separate training runs is unproven.

## Allocation pressure

A separate generation sampled short tracemalloc windows. Net and blocks refer to objects still present at return, including outputs and cache growth. Peak includes temporaries. Values are per sampled call in KiB except the last two rows, which are per 1,024 decisions in MiB. Subcalls, returned records and caches overlap. Do not sum the rows or read retained block counts as allocation rates.

| Operation | Samples | Mean net | Mean peak | p95 peak | Mean retained blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Projection including Calc, all domains | 776 | 60.70 | 70.84 | 144.63 | 833 |
| Combat through first validation | 642 | 30.21 | 33.10 | 68.02 | 299 |
| Combat calculation | 633 | 4.22 | 8.11 | 18.32 | 64 |
| Fast snapshot | 76 | 2.16 | 4.02 | 5.39 | 16 |
| One annotation | 1,177 | 0.37 | 0.81 | 2.30 | 8 |
| Actor staging | 692 | 86.22 | 86.77 | 138.63 | 32 |
| Frame publication | 774 | 5.84 | 39.04 | 55.94 | 86 |
| Sample one action | 768 | 0.16 | 1.02 | 1.17 | 3 |
| Auxiliary trace before | 768 | 0.16 | 0.22 | 0.23 | 2 |
| Forest block, MiB | 8 | 3.70 | 11.28 | 12.44 | 3,282 |
| Shard creation, MiB | 8 | 0.01 | 4.78 | 5.74 | 198 |

The forest peak is equivalent to 11.28 KiB per decision in the sampled block and falls to 3.70 KiB at return. It is the clearest opportunity to remove temporary lists without disturbing game logic. Actor staging retains most of its measured bytes in a few buffers. Combat projection retains hundreds of small objects. Sampling misses native allocations outside Python's tracked allocators, mapped pages and prior objects released during the call. Nested probes skipped tracing when a parent was already active. The eight forest and shard samples each cover one fixed block per worker.

GC callbacks observed 2.74 s per worker window including post-panel cleanup. They do not isolate reclaimable overhead or identify the allocating function. The largest timed worker private-memory sample after collection was 364 MiB. During the diagnostic, minimum available RAM, commit headroom and free disk were 7.22, 18.97 and 24.84 GiB. Maximum GPU allocated and reserved were 2.92 and 3.50 GiB. The production v51 checkpoint, receipt, pin and journal were rechecked after diagnostic v14 closed. Both runs ended at their own boundaries.

## Measurement contract

The uninstrumented control is the production Phase 4 segment on 21 December 2026. The machine has eight physical cores, 16 logical processors and a Radeon RX 9070 XT. PID 39532 had eight worker children with three simulator processes each. Its environment had no `S15_PROFILE_GROUPS`, `S15_PROFILE_STRIDE`, `S15_EARLY_SEND` or `S15_SCORE_PRIORITY` setting. The segment reached its own safety boundary at v51. The diagnostic started after production released the GPU. Schema 14 stayed stopped.

Both segments used the pinned pass-6 student, native BF16 4×256×768 actor, NorMuon at 5e-5, start-reference PPO, two critic warmups, GPU target pass, EMA journal, gap-v4 and six reserved lanes. One update processes 24 × 4,096 decisions, two epochs and 24 steps with 512/1,024 micro/target slices. The 14-update diagnostic ran the real GPU learner, transitions, auxiliary labels, panels, cuts and checkpoint checks in a new Phase 4 journal under the qualification root. Its state stays separate from production.

The [launcher](../../experiments/silent_online/public_ppo/schema15/collection_audit.py) uses the normal exclusive lock, four-sample restart gate and operating monitor. It rejects a pre-existing destination. The [worker probes](../../experiments/silent_online/public_ppo/schema15/collection_probe.py) use the existing [group profiler](../../experiments/silent_online/public_ppo/schema15/overlap_profile.py) entry point. Generation numbers below identify the batch being collected during an update. Learner update `g` consumes batch `g−1`.

| Generations | Purpose |
| --- | --- |
| 0–3 | Initial collection, warmups and first policy overlap, excluded |
| 4, 8, 12 | Internal controls with hot hooks and native queue clock disabled |
| 5, 7, 9, 11 | Exclusive clocks on eight workers plus learner transfer clocks |
| 6, 10 | Every 32nd projection under cProfile, offset by worker, separate pre- and post-projection profiles |
| 13 | Allocation probes only, with short tracemalloc windows |
| Update 14 | Drain and close, excluded |

For the baseline use consecutive learner start times from update 4 through the start of 51. Compare `next_collect_s` with that interval's synchronized `learner_s`. Verify exact agreement with the **following** record's `collect_s`. Keep publication and startup outside the steady-state estimate. The [model](../../experiments/silent_online/public_ppo/schema15/collection_model.py) recomputes the slower branch at each interval. For measured duration D, collector C, learner L and collector speedup F, the predicted duration is `D − max(C,L) + max(C/F,L)`. Fixed costs include the actor snapshot, journaling and other between-update work outside the two timers.

### Reading the clocks

The [report generator](../../experiments/silent_online/public_ppo/schema15/collection_report.py) checks matching protocols and initial hashes, closed segments, the runtime fingerprint, continuity, finite training, lag and workload. Every timed worker accounts for exactly its start through the first send. Nested methods pause the parent, and suspended generators own no time. Each worker supplies 12,288 decisions and twelve 1,024-row shards. The learner checks all 96 incoming shards and byte counts against generation `g−1`.

Windows thread CPU time is coarse for short calls. The probe splits the measured whole-window thread time in proportion to exclusive `QueryThreadCycleTime` deltas. Stage CPU is an estimate subject to clock-rate variation, scheduling and probe cost. The main thread includes native calls on that thread. Child simulator CPU, the worker's other threads and the GPU run concurrently. Elapsed stage time includes descheduling. GC callbacks are a cross-check spanning the entire generation including cleanup after the panel, so summing them into the ledger would double count time.

The candidate model uses Amdahl's law twice. For CPU work, cap a worker's stage CPU at elapsed time and discount the share of stage wall time between a score submission and a wait lasting at least 50 µs. A faster producer could expose the same wait. For waiting, use elapsed time less estimated CPU. Subtract the assumed local savings from each of the eight primary arrival times, take a **new maximum** in every timed window and keep the panel tail fixed. Divide summed savings by summed timed collection to obtain the removable fraction `p`. Apply `F = 1/(1−p)` to the 47 control intervals above. For serialization only, reduce learner copy and loads separately. This credits learner savings only if the learner limits that interval.

The overlap discount is a proxy. It can miss waits hidden behind other simulator activity or over-discount work when a wait is short. Hook overhead, changed memory pressure, scheduling, GPU contention and worker order prevent a unique causal attribution. The [data](perf13.json) include sensitivity to using all worker wall time at the same local reduction, complete stage removal, and gains at half the assumed rates for combined changes. Per-candidate seconds are alternatives. A combined estimate must re-evaluate the eight arrivals before applying the learner floor.

### Parity gates for any later implementation

- Check [public projection](../../experiments/silent_online/public_ppo/schema15/projection.py) and [FastRows](../../experiments/silent_online/public_ppo/schema15/accelerated.py) against both cold and warm caches. Keep field rejection, sparse zeros, duplicate cards, public history, unordered piles, explicit known draws, per-episode target addresses, binding identity and order, references, event bias, forecast boundary and validation. Keep private labels outside the actor.
- For [routes](../../experiments/silent_online/public_ppo/schema15/routes.py), preserve public prefix reconstruction, odds and missingness, blocked shops, modifiers, dead ends, path counts, sorted children, outcome order and double-precision accumulation. Keep the existing overflow and unsupported-state fallback. For [combat](../../experiments/silent_online/public_ppo/schema15/calc.py), require identical masks, reasons, duplicates, variant ordering, cap, witnesses, marginal values and fallback behavior.
- Compare [forest](../../experiments/silent_online/public_ppo/schema15/overlap_collect.py) owner slices, tag and prior equality, original ages for history then past enemies, one FP32 rounding of `(age * count) ** -0.5`, −1 references, first-equivalent routes, packed actor bytes, legal commands and logits.
- Keep [one PCG64 draw](../../experiments/silent_online/public_ppo/schema14_collect.py) even for a forced menu, FP64 shifted CDF, right insertion, returned log probability and independent lane panel draws. Check trace order from before to raw to practice transition to after, terminal censoring, cuts, private targets, tickets, fresh and replay counters, save receipts and CRCs.
- Replay the same recorded inputs through reference and candidate, including malformed inputs and restore boundaries. Require unchanged actions, RNG states, labels and replay checks before comparing repeated uninstrumented 24-lane intervals with the same learner. A timing estimate alone does not establish parity or authorize a cutover.

## Reproduction and retention

From the repository root the report can be rebuilt on CPU. The local copy under `perf13_live` retains production `run.json`, `segments.jsonl`, `train/protocol.json`, `train/v0.json` and `train/v51.json` across later directory rotations. Null call counts denote timed sections without a separate callable. The diagnostic command below records the original invocation. A separately scheduled repeat needs a new, unused destination.

```powershell
$env:PYTHONPATH = (Resolve-Path experiments/silent_online/public_ppo).Path
$root = 'artifacts/s15-phase2b-qual'
# Original GPU measurement, already complete
# .venv/rocm/Scripts/python.exe -u -m schema15.collection_audit perf13
.venv/rocm/Scripts/python.exe -m schema15.collection_report "$root/perf13_live" "$root/perf13" docs/evidence/perf13.json
```

The audit budget was 2 GiB for the new journal, timing-only checkpoints, EMA, log and profiling files, with 15 GiB of operating headroom. The student, live checkpoints, diagnostic endpoints, manifests, simulator logs, raw profiles, coordinator receipts and both journals remain on the workstation. The production v51 checkpoint SHA-256 remained `876fd0274e9de36c22cf290287b48f8d5b00001f582d82686e2aafe21768459a`. No optimization or production restart was performed.
