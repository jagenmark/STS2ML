# EI-01 · Changing policies in an offline queue

## Decision on 12 December 2026

**Retain selective FIFO. Keep EI-02 disabled.** Priority reduced mean queue wait by 36.5% with one-second polling and 31.6% with disruptions. It cleared the wait threshold in both conditions but fell short of random selection on both measures of yield. The random arm merits a place in a future controlled trial. This archive cannot establish whether any scheduler delivers safe advice at an acceptable cost to training.

[Aggregate evidence](../../evidence/ei-shadow-v21618.json) · [Archive reader](../../../scripts/archive/schema13/ei_shadow.py) · [Scheduling and accounting](../../../scripts/archive/schema13/ei_shadow_queue.py) · [Tests](../../../scripts/archive/schema13/test_ei_shadow.py)

### What passed a second check

The unit is one simulated window of 280 questions. **First** counts confirmed suggestions worth reviewing at the first successful poll. **Locked** counts distinct questions still passing the [student gate](expert_bridge.md#data-flow-and-limits) at a later raw policy, with the original comparison move fixed. A changed favourite, excessive drift, an already chosen suggestion or a satisfied one-nat goal disqualifies it. A pass has no independent safety verdict.

| Polls | Selection and queue | Mean wait (s) | Proposal CPU (s) | First | Locked | Locked / CPU s | Review trees requested |
|---|---|---:|---:|---:|---:|---:|---:|
| Extra each second | Selective FIFO | 1.054 | 3.207 | 2.844 | 1.688 | 0.526 | 48.5 |
| | Selective priority | 0.670 | 3.211 | 2.969 | 1.813 | 0.564 | 51.0 |
| | Random FIFO | 0.828 | 3.215 | 2.594 | 1.969 | 0.612 | 42.5 |
| Disrupted | Selective FIFO | 1.103 | 3.216 | 2.438 | 1.500 | 0.466 | 42.0 |
| | Selective priority | 0.755 | 3.224 | 2.500 | 1.563 | 0.485 | 43.0 |
| | Random FIFO | 0.834 | 3.216 | 2.219 | 1.750 | 0.544 | 36.5 |
| Learner starts only | Selective FIFO | 1.518 | 3.225 | 2.875 | 1.500 | 0.465 | 49.3 |
| | Selective priority | 0.585 | 3.217 | 2.656 | 1.375 | 0.427 | 45.3 |
| | Random FIFO | 1.553 | 2.984 | 2.313 | 1.250 | 0.419 | 37.5 |

Mean wait weights each order equally, from admission to dispatch. Rates pool counts and CPU time across orders. The extra polls cut the mean delay from completed search to collection under priority from 3.66 to 0.59 seconds. Even then the mean time from admission to a locked pass was 6.79 seconds for priority and 6.93 for FIFO. Both had to wait for the next policy. A proposal requested 16 additional review trees, or 24 for a third comparison action. Their actual time and decisions are unknown.

- Against FIFO, priority yielded more locked passes in 5 of 32 orders, tied in 25 and lost in 2 with extra polling. Against random the split was 10/11/11. With disruption the splits were 4/23/5 and 8/14/10 respectively. The orders reuse 157 games. Only nine different roots passed across all orders for each selective arm with extra polling, compared with 18 for random. These are sensitivity checks, with too little independent evidence to rank safety or playing strength.
- Random selection reached questions excluded by the confidence filter. Of 63 locked passes counted across orders with extra polling, 35 were initially confident. Random also dispatched 9.28 requests per window that ended before search, compared with 1.09 for priority. Dispatch counts alone overstate the difference in work.
- As a secondary check, truncate each arm's service history at the lowest actual CPU spend of the three in each order. Count only whole searches within that common prefix, with no rescheduling. At a mean 3.166 CPU seconds, FIFO, priority and random yielded 1.688, 1.750 and 1.938 locked passes. Under disruption, at 3.165 seconds, they yielded 1.500, 1.500 and 1.719. Replacing the first service timings with the paired second timings under the original cap also left random ahead (1.813, 1.844 and 2.031).

### Which policy changes were real

- The saved raw weights changed the favourite on 38, 33 and 32 of 280 questions on successive steps from v21617 through v21620. Without queue losses, 20 of the 28 confirmed v21618 EMA suggestions passed at raw v21618. Holding that comparison action fixed, 18 passed at v21619 and 19 at v21620, checked separately. These are real frozen predictions on older questions. All original sources were already too old at v21618.
- The separate [small control](action-priors.md) supplied 16 consecutive snapshots. Route on its lagged raw policy and refresh the EMA at local versions 2, 6, 10 and 14 across two 15-generation blocks and a five-generation tail. The update size differs from the main run. Strip every winner and reuse time and costs only. With learner-start polls, FIFO retired 8.94 waiting requests per window at teacher changes and priority retired 1.16. Already dispatched work retained its old identity. With extra polls neither retired a request and mean waits were 0.441 and 0.439 seconds. No yield follows from this timing proxy.
- In the [historical panel](../pimc/pimc-feedback-v17920.md), five of 24 original targets were still version-eligible at v17941. Four passed at v17920 and three survived the locked raw-policy check at v17941. For those three the checked action matched an archived comparator. On 16 paired full fights per root with later EMA continuations, one proposal spent more potions and two showed no resource or survival veto. The separate four-turn reviews are missing. Historical audits cannot supply training targets here.

### What the simulation assumes

The rules below were recorded in `ae11ef3`. The time base uses the eight-actor offer lottery and learner events from v21583–21617. A prefetched offer waits for the preceding learner to finish, including the first offer after each queue reset. This adds 2.05 seconds on average before admission. An initial diagnostic omitted that delay at block boundaries. All reported results use the corrected clock, including the v21582 release. The simulated producer times approximate eligible arrivals. The same saved policy sequence repeats in each block. This differs from the [first replay](expert_bridge.md#ei-01-queue-results) in clock, resets, budget and recheck rules, so the change in effect size cannot be attributed to policy drift alone.

Each order uses the original `ei01/{order}/{index}` hashes. The 90 lowest `ei01-lottery/{order}/{slot}` hashes choose the random slots independently. The selector admitted 90 candidates on the original fixed panel and averaged 91.75 before capacity or cost limits with changing raw weights. The code names priority `fresh`. No arm consults future cost or search results. The 3.5-second allowance spans all blocks. It pays the recorded host plus Python CPU time at 1/64-second resolution. Reserved CPU is unavailable while a search is outstanding. The final poll starts no new work. Charge uncollected and lost calls, discard waiting work and record incomplete reviews at each boundary. Never count them as locked. Extra polls fall on whole seconds after block start and at learner starts.

### What still needs simultaneous runs

Only a separately authorized read-only trial alongside PPO can measure real arrivals, host and model refresh costs, review delays, contention, memory pressure and lost throughput. Pair against a teacher-off baseline. Hold polling and total worker CPU including independent four-turn and full-fight reviews equal across FIFO, priority and random admission. Track source and teacher versions separately through final collection, including comparator changes and third-action vetoes. Preserve seed splits and the [bridge safeguards](expert_bridge.md#data-flow-and-limits). Stop on identity, age or safety failures. Compare distinct verified corrections per lost training hour. Retain FIFO on uncertain evidence. A subsequent training decision still needs a separate paired unaided win test.

### Reproduce offline

Use the [original local archives and CPU dependencies](expert_bridge.md#reproduce-the-archive-check), the v21582 metric preceding that window, `artifacts/throughput-v21293/lab26a/A1/train`, `artifacts/schema13-pilots/v17664-followup/control` and `current-17941` under the feedback-v17920 archive. The command checks hashes, refuses an existing output or a path inside the checkout, and blocks subprocess launches and socket connections during replay. The recorded actor runs only on CPU. The output contains aggregate data only. Two runs produced byte-identical JSON. The tests below include the independent earlier simulator checks and omit the two worker fixtures.

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'Idle'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
py -3.14 -B -m pytest -q -p no:cacheprovider scripts/test_ei_shadow.py experiments/silent_online/public_ppo/test_expert_queue_replay.py -k 'not test_simulated_slots_match_real_bridge_including_safety_vetoes'
$out = Join-Path $env:TEMP ('ei-shadow-' + [guid]::NewGuid().ToString() + '.json')
py -3.14 -B scripts/ei_shadow.py $out
Get-FileHash $out, 'docs/evidence/ei-shadow-v21618.json'
```

## Decision before scoring

Choose which scheduling rule deserves a later concurrent comparison. Use the existing [bridge gates](expert_bridge.md#data-flow-and-limits), one low-priority CPU thread, no game host, no training and no connection to a learner. Keep FIFO as the default. EI-02 remains disabled.

- Reuse the 280 timed T requests and 32 paired SHA-256 orders from the [first replay](expert_bridge.md#ei-01-queue-results). Compare selective FIFO, selective priority and a lottery of 90 positions per order with FIFO service. The lottery matches the previous selector's count in expectation across policy changes and cannot see the policy, service times or winners. Never use teacher results to rank any arm.
- Use the same 35 logged eight-actor updates. Replay successive three-generation blocks and one two-generation tail with an empty queue at each boundary. Route on the lagged frozen raw policy, starting at v21617. Use the recorded v21618 EMA teacher and check the raw policy at each poll through v21620 from the private two-update run. Hold a passing proposal for a locked check after the next policy change. Charge unfinished searches and count incomplete checks. Keep original generations separate. Simulated ages cannot make an old target usable.
- Compare one poll per learner start with additional one-second polls. Stress the latter by missing every fourth poll and losing every fifth dispatched answer. Use a single busy slot within capacity four. Limit each order and arm to 3.5 recorded proposal CPU seconds. Reserve 0.375 seconds before dispatch, refund the unused part after service and record actual spend. Track proposal trees and additional requested review trees separately. No independent review costs or outcomes exist for these T answers.
- Separately exercise teacher refresh every four updates on a longer sequence of saved raw and EMA weights. Use the recorded service trace only as a timing proxy there. Never transfer an archived answer to a different teacher. Check older, originally version-eligible suggestions against real later actions and available paired fight records separately.
- To advance priority, require at least 25% less mean wait than selective FIFO, and no drop against either control in both distinct locked passes per window and passes per recorded proposal CPU second, with extra polling in normal and disrupted conditions. Stop on any unbound input, time reversal, capacity or cost overrun, duplicate credit or stale acceptance. Retain FIFO on mixed or inconclusive evidence. The 32 orders reuse games. They assess scheduling sensitivity and cannot establish verified yield, safety or lost training time.
