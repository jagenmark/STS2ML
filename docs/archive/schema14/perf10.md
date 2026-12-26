# PERF-10 · Exclusive learner profile on Helmer

## Measurement

On 2026-12-19, the private pipeline loaded the pinned v29728 curse checkpoint (SHA-256 `f687d7281a9410a9b4751d2a5041b59305c013538847a8ca071cf1830befe61a`). The learner code matched 782a94f7. Private copies isolated the profile from concurrent event development. The RX 9070 XT ran Torch 2.14.0+rocm10.1.0, HIP 7.16.26385. No private weights or rollouts entered main. The pointer and hash matched on exit.

For reproduction in a separately authorized exclusive window, install the [timing hooks](../../../scripts/schema14_perf10_timing.py) once on the restored scratch run before a four-update block. Use the main full native BF16 configuration, 24 lanes, eight groups, gap-v4, 98,304 decisions, 512/1024 slices, two epochs, 24 Adam steps and 12 probes per update. Keep resource checks and discard the process afterward. The [four records](../../evidence/perf10.json) contain seconds for update and collection, and count and total milliseconds per instrumented phase. The keys hip_profile and events refer to synchronized wall time. GPU event timers stalled twice in HIP synchronization and were abandoned. The successful run used perf_counter with device synchronization at both ends.

The cold control took 31.296 s. Instrumented updates took 24.469 and 24.719 s. The last control took 18.766 s without concurrent next collection. Neither control isolates profiler overhead. Measured updates were about 19% slower than the historical warm overlapping mean of 20.660 s (62 updates). Timings include host work, fences and launch gaps. They cannot establish kernel occupancy or an optimization gain. Minimum available RAM and commit were 7.77 and 14.60 GiB across the successful block. Learner private bytes reached 3.63 GiB at update boundaries. This short run cannot establish sustained memory use.

| Mean per measured update | Seconds |
|---|---:|
| Backward including private branch | 13.453 |
| Forward and losses including gradient probes | 6.563 |
| Targets including target slicing | 3.128 |
| Training slices | 0.762 |
| Upload | 0.154 |
| Adam and clipping | 0.089 |

Within forward, probe gradients averaged 0.239 s. Detailed hooks sampled one rotating microbatch per step, 48 of 768 total. Mean totals per 24 sampled microbatches were 428 ms for Addmm backward, 280 ms for linear forward, 238 ms for conversion backward, 234 ms for packed attention backward, 95 ms for parameter casts, 62 ms for auxiliary heads forward and 57 ms for embedding bag backward. These overlap larger phases. Frequent short calls incur disproportionately high fence costs. Conversion backward includes more than weight casts. No attribution of total auxiliary backward cost is available.

## Realistic limit

From the published [PERF-09](perf09.md) segment a54a986b689f487ba4a8cdabe23c3835, pair each learner input version v29633 through v29694 with the following collection. In 59 of 62 pairs the learner finished last. Mean learner-start spacing was 20.74377 s (4,739 decisions/s). To model a fractional learner time reduction r, subtract the mean of max(U,C) minus max((1-r)U,C) from this spacing, with U = update_seconds and C = next collection_seconds. Divide 98,304 by the result. Holding collection fixed gives 4,830/s at 2%, 4,930/s at 5% and 4,955/s at 10% or more. This conditional warm bound excludes saves, reloads, pressure and evaluation. Actual contention may change.

First compare the existing dense BF16 projection and backward path with a candidate reducing redundant conversions on fixed representative packed batches. Require matching outputs, gradients, clipping, controller and optimizer state. Avoid caches across optimizer steps and preserve accumulation order. Reject increased host memory or negligible end-to-end benefit. Use uninstrumented overlapping controls and report publication-to-publication wall time separately. For 5,000/s sustained, also address collection tails and lost work on memory trips.

## Recovery

The paired evaluator yielded before the private run. During the main drain, free commit fell to 7.477 GiB and the guard stopped training after input v29737. The ten unpublished updates (inputs v29728 through v29737) were excluded. Production rows log input versions while the private records log output versions. The private test used v29728 after memory recovery. Two hung private processes were terminated. A missing source in the isolated adapter failed verification before GPU work and was restored. The normal BF16 watcher resumed with memory checks from the same pinned checkpoint.
