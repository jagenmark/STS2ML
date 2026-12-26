# PERF-05 · Desktop collection under memory pressure

13 December 2026. Private candidate only. One private screen approved for the 13:21 CET window. Astra owns the pause and verified restart. No live switch or schedule change. Use [Active Main Run](../../windows-workstation.md#run-settings) for operations.

## Private result at v25660

**Keep three collectors.** The [screen evidence](../../evidence/perf05-v25660.json) covers all 12 warm intervals in the approved private fork. The 294,912 decisions took 193.12 seconds, or 1,527.1/s. The preceding complete main segment averaged 1,522.0/s over 101 warm intervals. This sequential comparison under changing desktop load cannot resolve a small gain. The candidate missed the absolute 2,500/s requirement.

Six slots were admitted on three of 14 updates, including two of the 12 warm intervals. The other ten warm admissions fell below 5 GiB physical headroom. All 12 deferred overlap. Collection averaged 9.80 s with six slots and 12.38 s with three. With six slots, the slowest actor excluding queue time took 9.80 s versus 6.35 s with three. The original projection assumed unchanged service times. Mean actor forward time rose from 3.81 to 5.44 s and response time from 1.90 to 3.46 s. These overlapping counters cannot be added. Check shared inference and response handling costs on saved workloads before another live trial.

The private screen took 272 s including launch and shutdown. Sampled free RAM reached 3.60 GiB, commit headroom 9.01 GiB and free disk 20.07 GiB. No lag, restore or replay failures occurred. Firefox and LeagueClient were present at inspection. No subjective latency assessment was recorded.

The private continuation from v25674 with the switch unset completed three updates in 100 s including shutdown. The original paced supervisor resumed from its own v25660 at 13:27:45 CET. Private updates stayed isolated.

## Baseline and decision

In segment `73a25e32` the second collection ran inside the cold first update. Start the clock at the second completed metrics row. Count every subsequent unique decision through the last row and divide by elapsed logged seconds. This includes pacing, queueing, intervening snapshots and other stalls. Report startup, shutdown and restarts separately. Never join different segments or drop fallback intervals.

| Endpoints | Intervals | Actual decisions/s | Collection (s) | Update (s) |
| --- | ---: | ---: | ---: | ---: |
| v25558–25585 | 27 | 1,643.8 | 11.16 | 3.68 |
| v25558–25619 | 61 | 1,548.2 | 11.89 | 3.87 |

The first sample is a prefix. Across 968.332 s the learner occupied 3.94 s per interval including overhead. All 61 next rollouts were deferred. Subtracting 0.000177 s of reported pacing gives the same 1,548.2/s to one decimal. The 509 segment samples through 1,026.896 supervisor seconds include startup. Minimum free RAM was 3.13 GiB, minimum commit headroom 10.92 GiB and peak tree private memory 6.89 GiB. No supervisor retry, replay save/restore failure, segment reset or invalid local critic update was observed through this cut. The segment was open. Firefox and LeagueClient were present at inspection. The journals cannot establish continuous use or UI latency.

Reproduce from local journals with [perf05.py](../../../experiments/silent_online/public_ppo/perf05.py). Change the last version to 25585 for the prefix. RAM bounds are independent. Events include any later segment close.

```powershell
py -3.14 -B experiments/silent_online/public_ppo/perf05.py artifacts/public-ppo-schema13-v114-main 73a25e32 --last 25619 --through 1026.896
```

At unchanged collection speed even fully hiding the learner gives about 2,067/s. Starting one wave early still leaves the second wave and requires extra live heaps while the learner holds the batch. Keep the raw-batch overlap threshold intact. Four or five slots still need two waves. With six, replacing collection by the mean slowest actor time after subtracting its own queue gives 6.13 s and about 2,430/s overall. This scenario assumes no extra contention, no fallback and unchanged learner cost. It is not a measurement. The target needs 9.8304 s per interval. A further 0.28 s saving would be needed even in that scenario.

[Row transport](../schema13/row-transport-v21161.md) is a possible follow-up if collection dominates. The historical comparison also changed the host, so the isolated benefit on this host is unknown. Row caches cost memory. [Shared panels](../schema13/shared-panels-v21618.md) require a different DLL. Early reads add memory and depend on overlap. Direct reads and gradient gather were measured together in [paired work](../schema13/paired-throughput-v21618.md). Keep them separate from the first test to preserve the paced numerical path.

## Approved private screen

[Coordinator](../../../experiments/silent_online/public_ppo/ppo_timed.py) and [CPU tests](../../../experiments/silent_online/public_ppo/test_perf05.py). Six tests passed including existing pacing checks. The simulated worker used the same lagged weights and trim calls across three, six and three slots. Native parity, peak growth, restart and desktop performance remain unverified. Shared replay requests can arrive in a different order. Do not expect identical end weights.

1. Request one attended window of about eight minutes including recovery. The [project lead](../../../AGENTS.md#project-coordination) coordinates exclusivity. The approved pause owner must check reservations, stop gracefully, verify the latest boundary and both pins, retain the owned main STOP, and confirm no other learner or evaluation. Abort on any conflict. Keep Firefox and LeagueClient open under comparable load. Require at least 18 GiB free before copying, maintain the 13.75 GiB external disk watch throughout and preserve the 10 GiB reserve. The bare supervisor disk check alone is insufficient.
2. Use the same paced environment and supervisor arguments as the linked operating record in an isolated child process. Set only `PUBLIC_PERF05=1` there. Use a fresh output `artifacts/perf05-runs/<trial>`. Replace continuation with `--resume-from <main-train-directory> --resume-generation G` for the verified version G. Override budgets with `--generations G+14 --seconds 300 --max-restarts 0` using evaluated integers. Keep BelowNormal and all other guards. Use the supervisor's validated copy. Never publish private weights to main.
3. Cold starts and pre-dispatched overlaps keep three slots. After the learner finishes, a fresh sample must show at least 5 GiB physical and 7 GiB commit headroom for six. The additional 2 GiB over each floor is a trial allowance, not a proven bound. Log `perf05_admission`, `actor_concurrency` and queue times. Observe the existing two-second memory samples and disk watch. Request a graceful private STOP on pressure, errors, changed behavior, visible desktop stalls or loss of the watch. No retry.
4. Compare Firefox scrolling, tab switching and League client navigation before and during the screen. Record user feedback and any delayed input, freezes or audio glitches. Without attended feedback responsiveness remains unknown. Run the reader with the private root and segment ID. Require 12 consecutive warm intervals including all waits and fallbacks. Report actual rate separately from the estimate excluding pacing. The ceiling plus overhead can prevent 2,500 actual even with spare capacity. Keep it unchanged.
5. Check every behavior SHA against the preceding policy, 48 steps, local anchors, zero successors, six shared shards, host trims, replay failures and all segment events. If clean, verify a private restart from the published boundary with the trial switch **unset**, `--continue --generations G+17 --seconds 120 --max-restarts 0`. Verify three updates and compatibility. Count startup and restart costs separately. End early on a failed check or exhausted window.
6. Immediately restore main under the [restart contract](../../windows-workstation.md#run-settings), including after failure. Verify one supervisor and three new updates. Success requires at least 2,500 actual, intact guards, correct recovery and responsive use. A short pass warrants a longer matched check only. If slower, interrupted or inconclusive, retain current operation and review the limiting phase before requesting further work.
