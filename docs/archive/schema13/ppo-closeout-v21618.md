# Training throughput and system memory

**PERF-01 · Closed 12 December 2026.** The [saved run](../../windows-workstation.md#run-settings) is paused at v21618. Keep the later work optional. Shared actor weights yielded the largest private gain (+14%). Reading actor shards earlier added about 2–3% under comparable load at a cost of 0.47 GiB in peak system memory. [Data and checks](../../evidence/ppo-closeout-v21618.json).

## What reached main

The first 49 complete learner-start intervals in each segment covered 1,204,224 unique decisions. Each update trained twice on 24,576 new decisions in 48 FP32 steps. Policy, menu rules, replay and background load changed over time. This historical comparison includes all these effects.

| Full-speed main | v16974 | v21293 |
|---|---:|---:|
| Decisions/s over the same number of intervals | 1,615 | 3,806 |
| Combat decisions/s | 1,369 | 3,231 |
| Fresh completions per hour, excluding replays and caps | 10,420 | 25,737 |
| Fresh step caps within those intervals | 0 | 2 |
| Median collector duration | 15.00 s | 6.39 s |
| Median learner duration | 11.55 s | 4.92 s |
| Intervals with collector last | 45/49 | 46/49 |
| Updates in the complete segment | 51 | 325 |
| Decisions/s including segment startup and shutdown | 1,506 | 3,799 |
| End reason | Memory guard | User pause |

The last 325 updates included [concurrent search](shared-panels-v21618.md). Across 323 warm intervals PPO averaged **3,894 decisions/s** and 3,291 combat decisions/s. Actors finished last 300 times. There were 12 step caps, no host errors and one replay rejection at v21359. The public hash differed on a saved Act 2 encounter. The exact case was absent from adjacent checkpoints and remains unresolved.

The 30 advancing segments from v16974 to v21618 produced 114,130,944 new decisions at 2,402/s during supervised runs and 2,245/s including pauses and experiments before the user stop. Two stopped on memory guards. A failed launch at v20122 advanced no versions. Removing the consumed migration flag allowed a clean restart with committed upgrades still enabled.

## System RAM

Cleaning up old mock saves and skipping redundant progress work curbed growth. Medians use periods with all 24 C# hosts at seconds 60–120, seconds 720–780 and the last 30 qualifying samples. Tree peak includes the learner.

| Segment | Hosts at minute 2 | Hosts at minute 13 | Hosts near end | Tree peak | Minimum free commit |
|---|---:|---:|---:|---:|---:|
| v16974 | 2.74 GiB | 5.95 GiB | 6.32 GiB | 16.09 GiB | 10.19 GiB |
| v19374 | 2.62 GiB | 2.86 GiB | 2.91 GiB | 9.28 GiB | 4.34 GiB |
| v21293 | 2.69 GiB | 2.90 GiB | 2.97 GiB | 9.40 GiB | 5.61 GiB |

Commit pressure stopped v19374 despite free physical RAM. Keep both safeguards. The latest run covers about 35 minutes.

**Paced training.** In an [earlier controlled test](../../evidence/throughput-v19142.json), limiting simultaneous collection and releasing unused memory kept 675 decisions/s. Median private use fell from 6.13 to 4.43 GiB, peak private use from 7.05 to 6.09 GiB and median loss of free RAM from 7.21 to 5.23 GiB. Three updates per arm give limited evidence under desktop use. Two frozen tests spanning 491,520 decisions found no output difference.

## Controlled improvements

Each comparison has its own control. Avoid multiplying gains.

- [Topology and FP32 encoding](schema13-throughput-v19142.md) raised PPO from 3,701 to 4,100 decisions/s with 8 × 3 lanes and an embedding lookup against 6 × 4 with the previous lookup.
- [Public row references](row-transport-v21161.md) raised PPO from 3,888 to 4,011. An inference handoff had a small extra gain and a public-field mismatch. A previous host test had hard-coded fast5. Only verified builds support engine comparisons.
- [Shared transformer panels](paired-throughput-v21618.md) raised private PPO from 4,100 to 4,675 (+14.0%, exploratory 95% interval +11.8% to +16.3%). Private peak fell from 8.80 to 8.61 GiB. After a memory stop on an initial control, launches required 20.5 GiB free commit.
- [Direct replies and the PyTorch gradient gather](learner-overlap-v21618.md) raised another shared-panel test from 4,595 to 4,805 (+4.57%, +3.43% to +5.72%). Custom attention backward increased first-gradient drift and transfer deduplication saved bytes without saving time. Both were rejected.

## Final check of earlier shard reads

D uses shared panels, direct replies and the gradient gather. E sends completed shards to the learner during its current update. Both used fast18b, the original one-generation lag, 24 lanes and full diagnostics on the same schedule.

Before timing, a paired four-lane CPU fixture made five updates with a restart after three. All 112 model archive entries including EMA, all 166 optimizer entries and both policy pins matched byte for byte at both boundaries. Two initial harness attempts failed on source encoding before collection. The frozen copy was rewritten in UTF-8.

From 17:31 to 17:50 local time on a Ryzen 7 9800X3D and RX 9070 XT, each private copy resumed the same v21618 checkpoint for 18 updates. Each contributed 16 whole learner-start intervals and one internal diagnostic. A private checkpoint interval of 512 put the save outside timing. No PIMC ran. Free disk stayed above the 10 GiB reserve.

The plan required correct data, repeated end-to-end benefit in both orders and acceptable memory use. Reject an uncertain gain below 2%. For 2–5%, require comparable load. Pairs qualify at up to two other busy cores per launch, a within-pair gap of at most 0.75 and over 90% process coverage. The exploratory 95% intervals resample all 16 version positions 8,192 times, keeping launches paired.

| Full PPO | D, ordinary reads | E, early reads |
|---|---:|---:|
| Warmed decisions | 1,572,864 | 1,572,864 |
| Warmed decisions/s | 4,713.4 | 4,877.1 |
| Combat decisions/s | 3,994.5 | 4,143.5 |
| Including startup and shutdown, decisions/s | 3,124 | 3,195 |
| Process CPU seconds per 1,000 decisions | 2.675 | 2.664 |
| Median collection / learner seconds | 4.851 / 4.997 | 4.751 / 4.856 |
| Learner last | 43/64 | 48/64 |
| Mean preparation, ms | 354.5 | 162.8 |
| Collector wait / learner wait, seconds | 18.87 / 7.66 | 15.93 / 4.28 |
| Fresh completions / caps | 2,931 / 1 | 2,896 / 7 |
| Tree private peak, GiB | 8.62 | 9.09 |
| Minimum physical / commit headroom, GiB | 5.81 / 5.92 | 5.69 / 5.89 |
| Peak device allocation / reservation, GiB | 2.70 / 5.73 | 2.72 / 5.75 |

| Launch order | D decisions/s | E decisions/s | Rate change | Other cores, D / E | Load check |
|---|---:|---:|---:|---:|---|
| D1 → E1 | 4,807 | 4,927 | +2.49% | 0.98 / 0.89 | Pass |
| E2 → D2 | 4,650 | 4,914 | +5.69% | 2.07 / 0.97 | Exclude |
| E3 → D3 | 4,601 | 4,791 | +4.12% | 1.38 / 0.85 | Pass |
| D4 → E4 | 4,803 | 4,879 | +1.59% | 1.00 / 0.77 | Pass |

All four pairs gave **+3.47% (+2.38% to +4.60%)** overall and +3.73% in combat. The three qualifying pairs gave **+2.74% (+1.72% to +3.81%)**, from 4,735 to 4,865 decisions/s. Control first gave +2.04% and candidate first +4.90%. Leaving out one pair at a time gave +2.74% to +4.10%.

Dropping all seven positions with step caps gave +4.18%. Dropping the scheduled diagnostics instead gave +3.73%. CPU per decision changed by −0.42%. Sampling covered 97.9–99.2% of the warm windows.

At publication, 446 of 544 possible early reads had finished, 30 more were submitted and three were explicitly deferred. Another 65 receipts were uncounted when the learner sampled those counters. No entire rollout was deferred.

All launches matched source, checkpoint, first policy and minibatch hashes. Asynchronous replay gave 20,639–20,691 combat decisions on the first update. All eight actors mapped the intended DLL. Every update had eight shared shards, one panel publisher, seven readers, direct readers on all 24 lanes and at least 48 gradient plans. Lagged policy hashes passed. Sampled behavior log-probability error stayed below 0.000091. No host errors, replay capture or restore failures or resets on resume occurred.

**Load sensitivity.** D2 failed the load check. D3 passed overall, but a Git pack at 17:44:21–17:44:36 raised other activity from 1.03 to 2.50 cores. Excluding the four affected positions from both D3 and E3 gives +3.35% within that pair and +2.40% across qualifying pairs. Dropping pairs two and three leaves +2.04% with D first both times. E had less background load in every pair.

All 256 ordered resamples of four whole pairs with replacement produced a central 95% range of +2.04% to +4.90%. Neither interval accounts for systematic load bias. If the more conservative 2.04–2.74% holds, the saving is seven to nine minutes per 100 million decisions.

The extra 0.47 GiB private peak and lower minimum available RAM (−0.12 GiB) favor an opt-in for full speed. Keep paced training unchanged.

### What is on the critical path?

We shorten one measured duration in each interval, take the longer of collection and learning, and add the original residual time. This assumes unchanged contention. The last columns remove one duration entirely.

| Arm | Collection 10% shorter | Learning 10% shorter | Both 10% shorter | No collection time | No learner time |
|---|---:|---:|---:|---:|---:|
| D | +1.93% | +4.21% | +11.09% | +2.35% | +5.99% |
| E | +1.22% | +3.62% | +11.11% | +1.35% | +5.19% |

For another 5% in E, learner time alone would have to fall by **25.6%**. It includes preparation, publication and diagnostics as well as GPU work. Earlier [device experiments](paired-throughput-v21618.md#independent-gpu-experiments) gave much smaller gains even in isolation.

## Decision and reproduction

**Close under the [intermediate-results rule](../roadmap-2026-12-26.md#when-to-close-a-performance-track).** The latest gains were in the 2–5% range. The three-consecutive-misses rule has not been reached. No remaining measured mechanism supports another 5% at unchanged precision, lag and objective. These tests leave [playing strength](schema13-checkpoint-comparison.md#results-at-the-pause) and long-run memory stability open.

To reproduce the private variants in a separate environment, start from the [saved full-speed settings](../../windows-workstation.md#run-settings).

1. Use [the panel recipe](shared-panels-v21618.md#reproduction-and-limits) with `-SharePanels`. Check one publisher and seven readers. Shared pages also consume RAM.
2. D adds `PUBLIC_SCHEMA13_DIRECT_PIPE=1` and `PUBLIC_SCHEMA13_GATHER_GRADIENT=1` on the packed learner. The gather can change FP32 reduction order. See [numerical checks](paired-throughput-v21618.md#independent-gpu-experiments).
3. E adds `PUBLIC_EARLY_READ=1` for full-speed Windows Schema 13 overlap. [The coordinator](../../../experiments/silent_online/public_ppo/ppo_timed.py) forwards one receipt per actor. [The reader](../../../experiments/silent_online/public_ppo/ppo_overlap.py) checks version, behavior digest and actor index before normal CRC-checked loading. Below 5 GiB physical or 6.25 GiB free commit it defers that receipt. Check `next_prefetch_ready`, `next_prefetch_submitted` and `next_prefetch_deferred`. Unset the switch for D. Paced runs, expert feedback, synchronous or serial collection, checkpoint writes, recycling and stopping keep the ordinary path.

Timings apply to frozen code. The repository helper adds stricter malformed-message checks and safer progress sampling. [Unit tests](../../../experiments/silent_online/public_ppo/test_ppo_overlap.py) cover reordered receipts, memory thresholds, delayed read errors and the next command in the stream.

Local files in `artifacts/throughput-v21293` include `plan31.txt`, `gate31.py`, `gate31c.log`, `code31-manifest.json`, `lab31.py`, `lab31a`, `labstats31.py`, `lab27extra.py` and `check30.py`. The [evidence](../../evidence/ppo-closeout-v21618.json) preserves input hashes and interval data.

**Reopen** for a reproducible regression, a joint improvement worth 5% or a material shift in load. If the [separate PPO reference](schema13-ppo-cost.md) is selected, measure its extra forward pass on the chosen stack. Changing the saved run requires a separate user decision.
