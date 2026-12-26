# Matched private trials from the v21618 pause

This is an interim measurement for PERF-01 and PERF-02 on Windows, Ryzen 7 9800X3D, RX 9070 XT, 12 December 2026. All trials were private. The [saved run](../../windows-workstation.md#run-settings) remained stopped. See the [earlier measurements](shared-panels-v21618.md) for frozen collection, concurrent search and workload definitions. This [evidence file](../../evidence/paired-throughput-v21618.json) contains the launch, CPU and memory records.

## A full learner with changing weights

Using one shared read-only copy of each actor weight panel raised sustained throughput by **14.0%**. The increase was 13.8% in the first pair and 14.2% in the second. The earlier frozen-actor gain was 20.1%. Actor and learner readiness now contribute comparable delays.

| Warmed overlap | A, tokens7 | B, trial8 |
| --- | ---: | ---: |
| Unique decisions/s | 4,100.4 | 4,674.6 |
| Combat decisions/s | 3,484.5 | 3,969.2 |
| CPU seconds per 1,000 decisions | 3.19 | 2.70 |
| Median collector wall seconds | 5.916 | 5.031 |
| Median learner wall seconds | 4.839 | 4.955 |
| Intervals ending on actors | 30/32 | 16/32 |
| Learner waiting for actors, seconds | 32.34 | 7.10 |
| Actors waiting for learner, seconds | 1.99 | 6.87 |
| Fresh completions / step caps | 1,435 / 2 | 1,470 / 1 |
| Peak process-tree private GiB | 8.80 | 8.61 |
| Minimum available / commit margin, GiB | 6.43 / 6.34 | 6.35 / 7.15 |
| Entire short segment including start and stop, decisions/s | 2,827 | 3,082 |

The four launches ran from 15:11 to 15:22 local time in A1 B1 B2 A2 order. The source was frozen at 5debfb1, including the checkpoint writer. The subsequent checkpoint protection work in the shared checkout was outside these tests. Every launch used fast18b, row references, the existing text reader, eight actors × three lanes, horizon 1,024, the saved policy options, one-generation lag, two FP32 epochs and 48 optimizer steps per update. A and B changed only the native library. Each separate run resumed from the same boundary, previous and current policy, Adam checkpoint and protocol. The trial checkpoint interval was 512 to avoid a redundant intermediate copy at v21632. Each trial retained the scheduled diagnostic there and saved its final checkpoint.

Each launch completed 18 updates, 442,368 unique decisions. Starting with the second learner start, 16 complete start-to-start intervals per launch contribute 786,432 decisions per condition. In A the two rates were 4,068 and 4,133. In B they were 4,630 and 4,720. A paired bootstrap of the 16 version positions, keeping both orders together, gave an exploratory 95% interval of +11.8% to +16.3% for the overall rate and +11.7% to +16.2% for combat. Removing the three positions with any step cap gave +14.6%. Consecutive updates share state and there were only two launch pairs. Treat the interval as a sensitivity check. All four launches met the background rule, with 1.33–1.92 extra logical cores and 98.5–99.2% process sampling coverage. The B runs had slightly less background work. CPU time comes from the process tree within sampled intervals. Background work is system busy time less those processes.

All eight loaded DLL paths were checked at every launch. The 36 B updates showed 36 publishers and 252 readers. A showed 288 private packs. No host errors, replay capture or restore failures, or resets on resume occurred. The same seed schedules and initial minibatch indices do not force identical trajectories. The shared encounter pool appends and consumes snapshots as actors progress. Episode receipts show different replay sources already in the first update, including differences between two launches of the same library. Frozen tests establish exact inference parity. This experiment measures throughput under learning and does not compare win rates.

The separate first attempt with 16.63 GiB of commit headroom reached v21620 before the normal memory guard stopped it. Its minimum margin was 1.86 GiB. The child exited cleanly and the harness did not retry. The subsequent full launches required 20.5 GiB of commit headroom, 11 GiB of available physical RAM and enough space for every arm above the 10 GiB storage reserve. These are private test thresholds. The original memory guards and pause remained in place, and the five v21618 source files and STOP were checked by hash. At the end of the four successful trials, the next bottleneck was shared between collection and learning. No speedup is assumed for paced training.

## Integrated PIMC reader

S used fast16 with a file-backed root and the original text reader. D changed only the reader to the cancellable binary pipe. C used fast18b with inline saves, public row references and the text reader. O combined C with the pipe. The three runtime-local actor libraries were identical by SHA-256. These runs used the original v18063 EMA panel and menu policy, CPython 3.14 and the same default search budget as the earlier trial. They compare execution cost. Newer menu behavior and the expert teacher's smaller proposal and confirmation budgets require their own measurements.

Each row covers 96 roots from 75 games in forward and reverse order, 192 complete searches, 4,700 rollouts and 54,566 simulated steps. Methods rotated inside a root and reversed in the second pass. Every complete result, including sampled worlds and scores, matched its saved digest. The action, gate, restore and step counts were checked separately. A startup audit verified each host, DLL and reader, then stayed out of the hot path. The table excludes startup. CPU includes the controller, participating Python search processes and game engines. Peak private memory is measured per arm at search boundaries.

| Configuration | Steps/CPU-s | Steps/s | Searches/s | Median / p95 ms | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single lane S | 592.6 | 573.7 | 2.02 | 474 / 793 | 244 |
| Single lane D | 606.7 | 585.8 | 2.06 | 464 / 757 | 249 |
| Single lane O | 644.0 | 617.7 | 2.17 | 440 / 733 | 262 |
| Four processes S | 474.7 | 1,732.0 | 6.09 | 163 / 253 | 968 |
| Four processes D | 507.3 | 1,847.8 | 6.50 | 153 / 236 | 975 |
| Four processes C | 492.6 | 1,781.0 | 6.27 | 159 / 248 | 1,033 |
| Four processes O | 526.0 | 1,894.5 | 6.67 | 151 / 231 | 1,025 |

**Desktop load was present throughout the four-process panel.** No PPO or game session was running. Background CPU demand averaged 3.23–3.49 logical cores for the four-process arms and 2.59–2.66 for a single lane. Blocks of eight roots qualified as light only with at most two additional logical cores and an arm gap no greater than 0.75. None of the 24 four-process blocks and only the last four single-lane blocks met both requirements. The desktop load dropped near the end. On that small subset D trailed S on one lane. Do not pool these timings with the earlier reserved window or with live concurrent training.

Relative to S, O increased work per CPU-second by 10.8% with four processes and 8.7% on a single lane. Paired 95% resampling by game gave [9.1, 12.6]% and [7.1, 10.3]% respectively. D alone improved the four-process rate by 6.9% [5.1, 8.6]% and the single-lane rate by 2.4% [1.1, 3.8]%. On fast18b the isolated reader change C to O was +6.8% [5.2, 8.5]% with four processes. The combined improvement was positive in each full pass. These intervals describe variation among games under the observed load. They do not account for different desktop workloads.

## Four threaded lanes on fast16

A reserved retest changed only the reader in one Python process with four lanes and a maximum inference batch size of four. It used the same two passes and budget as above. All 384 results matched, including all 109,132 simulated steps and 9,400 restores. Twenty-two of 24 blocks met the light-load rule. Across the complete panel the two arms averaged 0.65 and 0.70 other logical cores.

| Reader | Steps/CPU-s | Steps/s | Searches/s | Median / p95 ms | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 507.6 | 1,027.1 | 3.61 | 268 / 440 | 600 |
| Direct | 554.2 | 1,113.1 | 3.92 | 248 / 399 | 598 |

The CPU rate rose 9.19% [6.29, 12.32]% by game, and the wall rate rose 8.37% [7.68, 9.02]%. Restricting to light blocks gave 510.1 to 556.3 steps per CPU-second and 1,028 to 1,116 steps/s. A separate fresh launch checked that the default selected the direct reader and reproduced three more root results on a single lane. The direct reader is now selected by [PIMC setup](../../../experiments/silent_online/public_ppo/pimc_v2.py) on supported Windows CPython 3.14 Schema 13 fast-wire sessions. Use `PUBLIC_SCHEMA13_DIRECT_PIPE=0` before startup to select the older reader. Explicit overrides still work. Host selection, the reference adapter and the saved PPO launch remain unchanged.

## Independent GPU experiments

Use one ROCm job on the RX 9070 XT. These tests replayed the same 1,536 captured decisions from a four-lane shard, tiled to 24,576, with fixed synthetic auxiliary labels. Each trial reset the v17408 weights, Adam state and RNG and made 48 FP32 steps with the same minibatch indices. This is a learner microbenchmark. It has no new gameplay, changing replay queue or concurrent actors. The first launch inherited three lanes, rejected the archived shard and produced no optimizer timing. The corrected harness sets four lanes for these data only. Compare the first forward pass exactly and check gradient, weight and EMA drift against repeated controls. The reported rate changes use ratios of total update times, with the CPU work of preparing the input included.

The early inverse-gradient screen had 2.67 to 6.02 logical cores of other activity. Its apparent 8–11% gain shrank with tighter controls. The repeat used eight balanced four-way blocks after warmup. Six blocks met the load criteria. The intervals below come from 8,192 paired resamples of blocks and are exploratory.

| Transfer and backward path | All blocks, s | Light blocks, s | Light-block rate change |
| --- | ---: | ---: | ---: |
| Existing packed implementation | 2.974 | 2.966 | Reference |
| Inverse map for children | 2.960 | 2.947 | +0.65% [−3.09, 3.34] |
| Inverse map for roots and children, PyTorch | 2.895 | 2.879 | +3.04% [0.55, 5.28] |
| Inverse map for both, HIP | 2.906 | 2.845 | +4.26% [2.39, 6.85] |

Each token or child has at most two incoming contributions, including a pile summary or the dummy child. The [optional packed path](../../../experiments/silent_online/public_ppo/schema13_packed.py) precomputes this relation and gathers the two contributions during backward. A zero row covers the unused second slot. The PyTorch implementation avoids maintaining a device-specific binary and preserved every first output. Across all blocks the largest relative first-gradient difference was 1.61e-6 for the joined PyTorch map and 1.54e-6 across repeated controls. The corresponding relative distances after 48 weight steps were 4.75% and 5.14% of the reference update norm. These are numerical checks. Long-run policy strength remains untested. The optional switch is `PUBLIC_SCHEMA13_GATHER_GRADIENT=1` alongside `PUBLIC_SCHEMA13_GPU_FAST=1`. The count of prepared inverse plans is `learner_gather_plans`. It stays zero on ordinary training and dense paths.

A separate experimental packed attention backward reached +3.34% [−0.84, 9.62]% on just three light pairs. All four full candidate updates dispatched 204 calls each. First-gradient drift rose to 4.80e-6 versus 1.21e-6 in those controls. Hold both custom HIP paths out of production.

On the same archived data, bit-exact deduplication reduced staged bytes from 4.876 to 1.107 GiB and peak allocated device memory from 1.727 to 1.564 GiB. CPU time spent preparing batches remained similar. With the device cache emptied before each arm, wall time increased from 3.023 to 3.069 seconds. Both orders were under desktop load. Reusing the actual embedding calculation changed 310,001 first-output elements with a maximum absolute error of 2.20e-5, so that variant failed the exact-forward gate. The original dataset has only four lanes and repeated rows. It cannot establish the transfer savings on diverse live rollouts.

## Reproduction and follow-up

Local inputs and logs are under `artifacts/throughput-v21293` and `artifacts/throughput-v18063`. The first directory contains `lab26b`, `plan26.txt`, `plan27.txt`, `plan27b.txt`, `plan28.txt` and the private GPU summaries. The second contains `p26s.jsonl`, `p26q.jsonl` and `p27t.jsonl`. The versioned evidence records hashes, timing blocks and workload definitions. Original game files, checkpoint data and work directories remain local. The [release gates](../../../AGENTS.md#verification--test-commands) cover native bindings and PIMC. The [packed tests](../../../experiments/silent_online/public_ppo/test_schema13_packed.py) also compare both backward paths.

The [follow-up comparison](learner-overlap-v21618.md) measured the direct reader and PyTorch gradient map with the learner and shared weights together. Compare search CPU cost for additional workloads without mixing measurements from simultaneous training and the manual pause. Neither track met its [closing rule](../roadmap-2026-12-26.md#when-to-close-a-performance-track) in these experiments.
