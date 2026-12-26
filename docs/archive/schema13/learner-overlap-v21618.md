# Collection and learning under changing weights

On 12 December 2026, two changes together raised warmed PPO throughput **4.57%** in private trials starting from v21618. Both orders favored the combination, by 7.03% and 2.11%. Keep the direct response reader and the PyTorch gather as **optional full-speed candidates**. The second order showed only a 0.29% gain from the gather on its own. The saved training run remains [paused](../../windows-workstation.md#run-settings). This measurement makes no change to the launch settings or the paced path.

## Six private full-speed launches

The comparison builds on the [shared-weight trial](paired-throughput-v21618.md#a-full-learner-with-changing-weights). B uses the shared native weight panels and the original text reader. C adds `PUBLIC_SCHEMA13_DIRECT_PIPE=1`. D adds `PUBLIC_SCHEMA13_GATHER_GRADIENT=1` to C. All use the packed FP32 learner with `PUBLIC_SCHEMA13_GPU_FAST=1`. The [reader](../../../experiments/silent_online/public_ppo/rollout.py) reads the engine reply as bytes. The [gather](../../../experiments/silent_online/public_ppo/schema13_packed.py) replaces scatter additions in one backward pass with a precomputed inverse map. See [measurements and interval data](../../evidence/learner-overlap-v21618.json).

| Metric | B, shared | C, plus reader | D, plus gather |
| --- | ---: | ---: | ---: |
| Warmed unique decisions/s | 4,595.4 | 4,691.5 | 4,805.3 |
| Combat decisions/s | 3,899.5 | 3,976.4 | 4,080.9 |
| Short segments with startup and shutdown, decisions/s | 3,046 | 3,094 | 3,174 |
| Process CPU seconds per 1,000 decisions | 2.71 | 2.67 | 2.67 |
| Collector / learner median seconds | 4.939 / 5.198 | 4.880 / 5.095 | 4.814 / 4.911 |
| Learner finished last | 29/32 | 26/32 | 22/32 |
| Actor wait / learner wait, seconds | 14.34 / 0.65 | 12.01 / 0.93 | 7.73 / 3.29 |
| Fresh completions / caps | 1,465 / 1 | 1,478 / 0 | 1,458 / 2 |
| Peak process-tree private GiB | 8.67 | 8.68 | 8.57 |
| Minimum available / commit margin, GiB | 6.27 / 6.34 | 6.42 / 6.32 | 6.45 / 5.77 |
| Peak device allocation / reservation, GiB | 2.73 / 5.34 | 2.76 / 5.56 | 2.72 / 6.06 |

The Windows machine had a Ryzen 7 9800X3D and an RX 9070 XT. Between 16:10 and 16:25 local time, B1 C1 D1 D2 C2 B2 each started from the same paused boundary, previous and current policy, optimizer state and protocol. A guard refused an early start before any training work. Each completed launch ran 18 updates of 24,576 unique decisions, one generation of lag and 48 FP32 optimizer steps per update. It used the same frozen source as the preceding trials with the two optional paths and reader and gather counters added. The host was fast18b with public row references. All 24 game lanes used the selected reader in every update. All eight actor processes loaded the intended library and every update reported one publisher and seven readers. Every D update built at least 48 gradient plans. The others built zero.

Each condition supplied 786,432 warmed decisions from 32 complete learner start-to-start intervals. Each launch contributed 16 intervals after warmup and a final checkpoint outside those intervals. Other CPU load averaged 0.95–1.30 logical cores across launches, with 98.4–99.3% process coverage. All pairs met the load rules of at most two other cores, a within-pair gap no greater than 0.75 and over 90% coverage. The per-launch rates were 4,493 and 4,703 for B, 4,599 and 4,788 for C and 4,809 and 4,802 for D. Compare within this series. The earlier B averaged 4,675 in a separate window.

Relative to B, D improved combat throughput by 4.65%, warmed throughput by 4.43% after excluding all four positions with a step cap, and throughput including startup and shutdown by 4.18%. Removing the scheduled inner diagnostic gave +4.39%. A paired bootstrap with 8,192 draws of the 16 version positions kept both orders together. It gave a 95% range of +3.43% to +5.72% for the overall comparison. The reader alone gave +2.09% [+1.01, +3.23] and adding the gather gave +2.42% [+1.27, +3.59]. These intervals describe variation across positions. They understate uncertainty about run order, machine load over hours and future trajectories. For the gather alone the individual order estimates were +4.56% and +0.29%.

All six launches passed source and checkpoint hash checks, used the same initial behavior SHA and minibatch permutation, and finished with zero host errors, replay capture failures, replay restore failures or resets on resume. The first update's combat count varied from 20,629 to 20,684 with the asynchronous replay pool. The maximum measured behavior log-probability error across runs was 0.000171 rounded up. The gather can change FP32 reduction order. The [separate numerical comparison](paired-throughput-v21618.md#independent-gpu-experiments) tested first-pass equivalence and update drift. These throughput trials establish neither identical learning nor a change in win rate.

## Where the time goes

The learner includes data preparation, training, diagnostics and weight publication. A late learner does not prove that the graphics processor was busy throughout the interval. Median preparation took 388 and 385 ms in D1 and D2. Median exposed waits for the staged minibatches were about 39 ms. Submission times overlap device execution, and the gradient check also waits for earlier kernels. Attributing the entire wait to gradient clipping would overstate the opportunity.

Holding each interval's scheduling overhead and the other side fixed, reducing collector duration by 10% would have raised D throughput by 1.80%. Reducing learner duration by 10% would have raised it by 3.45%. The corresponding ceilings for removing either duration entirely are 2.05% and 4.96%. Both sides 10% faster would give 11.10%. This calculation uses the maximum of the two measured durations in each interval. Actual contention, arrival order and memory can change those results. Test earlier reading of completed actor shards in an isolated copy. Require a gain in full throughput, identical data on deterministic tests and unchanged checkpoint behavior before retaining the extra coordination.

## Search preparation under desktop load

Two private, single-lane PIMC screens tested one family of encoder changes on the [same fixed panel](paired-throughput-v21618.md#integrated-pimc-reader). In each arm 96 v18063 roots from 75 games ran twice in opposite orders, with methods rotating inside each root. All 192 searches, 4,700 restores and 54,566 steps per arm matched the reference result hashes and counts. All used fast18b, row references, direct replies and the private tokens7 actor library. No training was running.

Compiling group creation and packing with Cython gave −0.83% steps per CPU-second. Reusing the public part of the groups before appending current history gave +2.29% alone or +2.34% combined. Moving this cache before signal generation gave 526.6 to 546.2 steps per CPU-second (+3.72%, game bootstrap interval +2.14% to +5.38%) and 511.2 to 530.0 steps/s. Median latency fell from 537 to 522 ms and p95 from 871 to 846 ms. Peak private memory rose from 260 to 283 MiB. Both series had zero qualifying light-load blocks out of 24, with 6.35–6.77 other logical cores. Keep these timing results separate from light-load tests and the [measured cost during PPO](shared-panels-v21618.md).

For reproduction, the local plans and outputs are `artifacts/throughput-v21293/plan28.txt`, `lab28a`, `plan29.txt`, `plan29m.txt`, `p29l-metrics26.json` and `p29m-metrics26.json` in that directory. The trial source and game artifacts remain local. The next comparison tests a bounded public representation and exact native token reuse under the same budget.
