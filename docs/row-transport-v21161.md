# Public row transport at v21161

This PERF-01 and PERF-02 study separates the cost of collecting PPO decisions from the cost of simulating many short, related branches. [Machine-readable results](evidence/row-transport-v21161.json) include unrounded trial measurements, timings, startup checks, memory samples, mismatch counts and paired intervals. The [operating record](../AGENTS.md#active-main-run) specifies how to resume.

## Decision

Use row references for full-speed training. Keep ordinary replies for paced operation and tree search. Leave the inference handoff prototype in the lab. Its incremental benefit was small and one observed state differed. The work kept the reward function, the action set, model precision, search schedule and sampling rules unchanged.

## Before the experiment

On the Ryzen 7 9800X3D and Radeon RX 9070 XT, the complete v20787–21160 segment processed 9,191,424 unique decisions in 2,512.48 seconds, including startup and shutdown. It achieved 3,658 decisions/s. The steady section reached 3,733 decisions/s including 3,169 in combat. Actors finished last in 351 of 372 steady intervals. The learner waited 558.6 seconds in total and actors waited 16.7 seconds. There were 12 step limits, zero host errors and zero failed save-backed replay restores. Peak private memory was 9.37 GiB and minimum available physical memory was 6.09 GiB.

## Frozen collector comparison

The main run stopped cleanly at v21161. The collector used the v20787 EMA, 24 global lanes, SMITH commitment, tokens7, wire v4, roles v3 and normal priority. Frozen windows restart the games. They omit the learner and replay sampling. For each configuration, exclude two warmup windows and combine the two orders by total elapsed time.

| Variant | 1,024 decisions per lane | 352 decisions per lane | Both panels | Change in combined process cycles per decision |
| --- | ---: | ---: | ---: | ---: |
| A · fast17, ordinary replies | 4,097/s | 4,236/s | 4,145/s | Reference |
| B · A with inference led by a collecting thread | 4,239/s | 4,453/s | 4,313/s | −1.49% |
| C · fast18b with public row references | 4,453/s | 4,368/s | 4,422/s | −3.73% |
| D · C with inference handoff | 4,523/s | 4,498/s | 4,514/s | −5.16% |

The long panel ran A B C D D C B A with five timed windows per visit from ordinal 41432. The short panel ran C A D B B D A C with eight from 41989. This gives 245,760 and 135,168 measured decisions per variant. A and C matched in all nine recorded fields, also during warmup. C improved pooled throughput by 6.69% with a paired 95% resampling interval of +4.46 to +8.89%. C reached an extra 0.047 GiB in peak sampled actor memory and 0.067 GiB in the hosts on the long panel.

D added 2.08% over C across both panels. In the second long D trial at ordinal 41435, lane 9, one response digest differed at zero-based index 443. The next log probability and both value predictions differed, along with the preceding bootstrap. Actions, rewards, episode steps and terminal flags still matched. This disqualifies D from the parity claim. It does not identify the cause. The unmodified control and C each reproduced the reference trace in both orders.

## Complete training comparison

Four isolated resumptions used A C C A from the same boundary, previous policy, optimizer state and game states. Only one GPU learner ran at a time. The native modules were checked in memory. All four runs used eight shared actor shards, 48 FP32 optimizer steps, one-generation lag and the pre-fight labels. All completed nine updates and yielded seven steady overlap intervals each. Every run had zero boundary resets, step limits and failed save-backed restores. The first behavior weights and minibatch permutation matched. Combat counts on the initial update ranged from 20,692 to 20,726, including variation between the controls. The online training streams are stochastic.

| Measure | A | C |
| --- | ---: | ---: |
| Unique decisions/s by run | 3,952 and 3,826 | 3,952 and 4,071 |
| Combined decisions/s | 3,888 | 4,011 |
| Combined combat decisions/s | 3,281 | 3,387 |
| Intervals ending on actors | 12 of 14 | 12 of 14 |
| Highest private memory | 8.22 GiB | 8.51 GiB |

C improved total throughput by 3.15% with an interval of +0.66 to +6.06% and combat throughput by 3.25% with an interval of +0.66 to +6.31%. The actor phase took 3.71% less time. The learner also took 3.37% less time even though its code did not change. Scheduling and contention matter here. All intervals use 8,192 paired draws by matched window or update position, combining repetitions first and keeping window lengths separate. Only seven distinct steady update positions were tested. These intervals describe the trial and cannot establish the long-run gain on a busy desktop.

## Equal-budget PIMC control

The isolated CPU trial used the historical v18063 EMA panel and its original action rules. Both variants used the same CPython 3.14 client, v2 writer, four search processes, four lanes and one observation per inference. The two hosts were fast17-cards with full responses and fast18b-cards with references. The 96 roots ran twice, reversing both root and variant order. All 192 pairs reproduced the reference decisions, gates and full search digests, with 4,700 rollouts and 54,566 simulated steps per arm.

| Isolated measure | Full responses | References |
| --- | ---: | ---: |
| Simulated steps per CPU-second | 501 | 434 |
| Simulated steps/s | 1,821 | 1,576 |
| Searches/s | 6.41 | 5.55 |
| Median latency | 152 ms | 178 ms |
| 95th percentile | 249 ms | 292 ms |
| Peak sampled private memory | 1,002 MiB | 1,031 MiB |

CPU time is summed user and kernel time from Windows process counters for Python and simulator processes during the search. Efficiency fell 13.32% with a paired 95% interval of −14.60 to −12.03% by root. The host communication and JSON timer rose from 375 to 648 microseconds per simulated step. The isolated test excludes training contention. Measure concurrent CPU cost and PPO impact separately before allocating resources to Expert Iteration.

## Reproduction and safeguards

- Build the C# host in a fresh directory with [stage-throughput.ps1](../experiments/silent_online/public_ppo/patch-v0114/stage-throughput.ps1) and the flags recorded in [AGENTS.md](../AGENTS.md#active-main-run). The new switch is `-PublicRowWire`. The PIMC and training binaries remain distinct.
- Build the CPython codec with [build-schema12-wire.ps1](../experiments/silent_online/public_ppo/build-schema12-wire.ps1). On supported private sessions, `PUBLIC_SCHEMA13_FASTWIRE=1` and `PUBLIC_SCHEMA13_ROW_REFS=1` opt into references. The benchmark’s `--row-refs NAME` requires observed traffic on every lane of that variant. A frozen client requires the corresponding compiled module in its own directory.
- The [host patch](../experiments/silent_online/public_ppo/patch-v0114/headless-public-row-wire.patch) only references immutable public rows. Each opted-in action response carries a sequence and initial table size. Tables hold at most 1,024 entries per simulator and reset between responses. Definitions and references follow JSON traversal order. The [decoder](../experiments/silent_online/public_ppo/_response_canonical_v2.pyx) reconstructs fresh nested values and the original sorted JSON for SHA-256. Invalid streams close the session. Save files and root verification keep their original representation.
- A prototype changed the signature of the private training writer. The replay helper failed at startup, before collecting data. The accepted implementation preserves the old entry point and adds an optional one. Both clients passed the three-lane smoke comparison. The Windows lab runner also needed a string instead of a Path for its disk-space guard. It failed before launching its first training trial.
- Local evidence is under `artifacts/throughput-v20787` in `grid22`, `grid22small`, `pair23`, `protocol22.txt`, `grid22pool.py`, `labstats23.py`, `arena22.py` and `pmetrics22.py`. The immutable search responses are summarized from `artifacts/throughput-v18063/wire22r.jsonl`. Historical checkpoints, game installations and compiled binaries are local prerequisites. Do not start simultaneous GPU jobs to repeat these tests.
