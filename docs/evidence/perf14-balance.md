# PERF-14 · Worker balance before native route odds

**Keep the eight existing groups for the first route benchmark.** The two workers collecting only fresh runs finished last in eight of ten warm PERF-13 batches. Their higher cost was concentrated in noncombat calculation. In the PERF-13 scenario that halves eligible time in that stage, the two groups lose their average disadvantage and a mixed group finishes last in every timed window. Remeasure after the port before assigning extra work to either group.

This is a read-only analysis of [PERF-13](perf13.md) on the 9800X3D, with the GPU learner running concurrently. It uses no timings from a native route implementation. All time columns are seconds. The 47 uninstrumented intervals in the [original evidence](perf13.json) provide the production rate of 2,590 decisions/s. They have no worker arrival clocks.

## Measured primary replies

The [coordinator](../../experiments/silent_online/public_ppo/schema15/collection_audit.py) records arrival after receiving the primary reply and before opening that worker's shard mappings. The first four generations cover startup and warmup. Of the ten remaining collections, three have hot hooks off, four have exclusive clocks, two sample Python calls, and one samples allocation. Timing modes and trajectories vary, so the pooled result is descriptive. All three hooks-off windows also ended on group 6 or 7.

For each generation, `max` is the latest of eight arrivals relative to collection start. The next four columns subtract the first, median, mean and penultimate arrival from that maximum. `Role Δ` is mean arrival of groups 6–7 minus mean arrival of groups 0–5. `Within` subtracts the slower of those two means from the maximum. All statistics are computed per window before averaging.

| Generation | Hooks | Last group | Collection | Max | Max−first | Max−median | Max−mean | Max−second | Role Δ | Within |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | off | 7 | 38.526 | 37.806 | 1.330 | 0.575 | 0.674 | 0.340 | 0.095 | 0.603 |
| 5 | time | 6 | 41.438 | 40.407 | 2.511 | 1.415 | 1.251 | 0.112 | 1.594 | 0.056 |
| 6 | sample | 7 | 40.174 | 39.337 | 3.414 | 1.740 | 1.519 | 0.051 | 1.991 | 0.025 |
| 7 | time | 0 | 39.800 | 39.017 | 3.089 | 1.852 | 1.756 | 0.835 | 0.826 | 1.136 |
| 8 | off | 7 | 37.681 | 36.850 | 1.958 | 0.754 | 0.781 | 0.194 | 0.348 | 0.520 |
| 9 | time | 7 | 39.476 | 38.715 | 1.560 | 0.641 | 0.683 | 0.193 | 0.470 | 0.331 |
| 10 | sample | 2 | 37.546 | 36.860 | 1.458 | 0.686 | 0.750 | 0.331 | 0.155 | 0.634 |
| 11 | time | 7 | 40.048 | 39.284 | 2.623 | 1.059 | 1.266 | 0.682 | 1.026 | 0.496 |
| 12 | off | 6 | 38.934 | 38.250 | 2.482 | 1.819 | 1.515 | 0.817 | 1.011 | 0.757 |
| 13 | alloc | 7 | 39.093 | 38.299 | 1.510 | 1.006 | 0.840 | 0.357 | 0.825 | 0.221 |
| 3 controls | off | | 38.380 | 37.636 | 1.923 | 1.050 | 0.990 | 0.450 | 0.485 | 0.627 |
| 4 timed | time | | 40.191 | 39.356 | 2.446 | 1.242 | 1.239 | 0.455 | 0.979 | 0.505 |
| All 10 | mixed | | 39.271 | 38.482 | 2.193 | 1.155 | 1.104 | 0.391 | 0.834 | 0.478 |

The largest spread, **3.414 s** at generation 6, left just **51 ms** between the last two groups. Accelerating the last one alone could recover at most that margin. Only one of nine adjacent pairs had the same last group. A rule that speeds up only the previous batch's last worker for free could save at most **21 ms per batch** on the next nine windows. Its one correct prediction was generation 9 with a 193 ms margin. The coordinator took another 0.789 s on average after the last arrival for panel selection, transfer and bank completion. The workers' waits for a panel request already reflect the primary arrival gaps.

## Why the groups diverged

In the four timed windows the last worker's 1.239 s average excess over the eight-worker mean comprised 0.002 s later start, 1.238 s longer through completion of the primary send, and −0.001 s difference from send completion to coordinator receipt. Of the 1.238 s, 1.170 s was main-thread CPU and 0.068 s was off CPU. As in PERF-13, stage CPU uses scheduled cycles scaled to whole-window thread time. The 32 observations each span 12,288 decisions.

| Per worker, timed means | Groups 0–5 | Groups 6–7 | Difference |
| --- | ---: | ---: | ---: |
| Main-thread CPU | 31.059 | 32.049 | +0.990 |
| Noncombat post-projection CPU, included above | 4.197 | 6.176 | +1.979 |
| Noncombat post-projection elapsed | 4.352 | 6.352 | +2.000 |
| Score wait elapsed | 3.429 | 3.463 | +0.034 |
| Map-selection pipe reads, count | 527.875 | 716.125 | +188.250 |

Other CPU work offsets about half the noncombat difference. The [sampled Python calls](perf13.md#what-to-move-into-the-extension) attribute most noncombat calculation time to route summaries. The exclusive `other_post` bucket also includes other calculations. To test sensitivity, subtract the specified share of each worker's eligible `other_post` time using PERF-13's CPU cap and discount for work before score stalls. Then find the latest worker again.

| Eligible time removed | Last groups in generations 5, 7, 9, 11 | Role Δ | Max−mean |
| ---: | --- | ---: | ---: |
| 0% observed | 6, 0, 7, 7 | +0.979 | 1.239 |
| 25% modeled | 6, 0, 0, 7 | +0.487 | 0.894 |
| 50% modeled | 4, 0, 1, 4 | −0.006 | 0.810 |
| 75% modeled | 4, 5, 1, 4 | −0.498 | 0.957 |

## Limits on scheduling gains

Every [worker](../../experiments/silent_online/public_ppo/schema15/overlap_collect.py) owns lanes `i, i+8, i+16`, each with 4,096 decisions. Only lanes 0–5 can draw practice tickets. With exactly six reserved lanes and three lanes per worker, at least two workers must have three fresh lanes. The existing layout achieves that minimum. If cost depends only on lane role, merely permuting lane IDs cannot improve the maximum. Dividing the 24,576 reserved rows among eight lanes or ending expensive streams early changes the workload.

The following independent ceilings keep the panel tail and learner fixed. For each row divide total diagnostic savings by total collection time in those windows to obtain `p`. Recompute the 47 [production intervals](../../experiments/silent_online/public_ppo/schema15/collection_model.py) as `fixed + max((1−p) × collection, learner)`. Each row assumes zero added overhead. They overlap with the route scenario and with one another.

| Hypothetical change | Windows | Saved per diagnostic batch | Saved per production update | Training gain |
| --- | ---: | ---: | ---: | ---: |
| Perfectly divide elapsed work across all eight workers at fixed sum | 10 | 1.104 | 1.063 | 2.88% |
| Perfectly divide work within each of the two role cohorts at fixed cohort sums | 10 | 0.478 | 0.460 | 1.23% |
| Accelerate only the actual last worker to the second-latest arrival | 10 | 0.391 | 0.377 | 1.00% |
| Remove all time between the first and last final menu on every worker | 4 | 0.195 | 0.183 | 0.49% |

The first two rows treat even waits as divisible and assume perfect foreknowledge. They bound the stated redistribution models only. The final row tests how much the existing readiness scheduler could gain from eliminating just its three-lane finish spread. The [probe](../../experiments/silent_online/public_ppo/schema15/collection_probe.py) observes the last menu offered for each lane. Mean spread was 0.367 s across all groups, but only 0.195 s on the limiting groups. Useful work continues in that interval. Closing the spread by delaying earlier lanes would save nothing.

**No positive scheduling gain is established.** PERF-13 lacks individual lane CPU clocks. A future test should measure exclusive CPU per lane while its generator runs, accounting for nested resumes, and check whether costs reliably predict the next interval. Preserve lane and logical group IDs, per-lane simulator, RNG, history, stream, cut and auxiliary state, the panel RNG keyed by generation/group/lane, ordered reports, restore offsets and ticket queue ownership. If residual imbalance persists after the route change, first test scheduling ready work inside the existing groups. Moving live streams across processes also entails [group validation and curriculum accounting](../../experiments/silent_online/public_ppo/schema15/overlap_runner.py), replay costs and new ordering risks.

## Reproduction

Run the following standard-library Python from the repository root with the archived PERF-13 diagnostic present. It checks the 32 timed arrivals against the published ledger. The principal inputs are the coordinator receipt clocks and eight worker journals.

```python
import json
from pathlib import Path
from statistics import mean, median

raw = Path("artifacts/s15-phase2b-qual/perf13")
ref = json.loads(Path("docs/evidence/perf13.json").read_bytes())

def rows(name):
    return [json.loads(v) for v in (raw / name).read_bytes().splitlines()]

logs = [rows(f"profile-{i}.jsonl") for i in range(8)]
clock = {r["generation"]: r for r in rows("coordinator.jsonl") if r["kind"] == "collect"}
warm, timed = range(4, 14), (5, 7, 9, 11)
arrival, duration, eligible, spread = {}, {}, {}, {}
for g in warm:
    r = clock[g]
    duration[g] = (r["end_ns"] - r["start_ns"]) / 1e9
    x = arrival[g] = [(r["receipts"][str(i)]["received_ns"] - r["start_ns"]) / 1e9
                      for i in range(8)]
    print(g, logs[0][g]["mode"], x.index(max(x)), duration[g], max(x),
          max(x)-min(x), max(x)-median(x), max(x)-mean(x), max(x)-sorted(x)[-2],
          mean(x[6:])-mean(x[:6]), max(x)-max(mean(x[:6]), mean(x[6:])))
    for i, log in enumerate(logs):
        w = log[g]
        assert (w["group"], w["generation"], w["rows"]) == (i, g, 12288)
        if g in timed:
            times = w["last_menu_ns"].values()
            spread[g, i] = (max(times)-min(times)) / 1e9
            k = "other_post"
            wall = w["self_ns"][k]
            eligible[g, i] = min(wall, w["self_cpu_ns"][k]) * (1-w["before_stall_ns"][k]/wall) / 1e9

assert all(arrival[r["generation"]] == r["arrival_s"] for r in ref["arrivals"])
latest = {g: x.index(max(x)) for g, x in arrival.items()}
print(mean(max(arrival[g])-max(v for i, v in enumerate(arrival[g]) if i != latest[g-1])
           for g in warm[1:]))

def worker_times(g, i):
    w, r = logs[i][g], clock[g]
    elapsed = w["end_ns"] - w["start_ns"]
    return ((w["start_ns"] - r["start_ns"]) / 1e9, elapsed / 1e9,
            (r["receipts"][str(i)]["received_ns"] - w["end_ns"]) / 1e9,
            w["cpu_ns"] / 1e9, (elapsed - w["cpu_ns"]) / 1e9,
            w["self_cpu_ns"]["other_post"] / 1e9, w["self_ns"]["other_post"] / 1e9,
            w["self_ns"]["score_wait"] / 1e9, w["calls"]["pipe_select_map_node"])

for column in range(9):
    data = [[worker_times(g, i)[column] for i in range(8)] for g in timed]
    print(column, mean(mean(row[:6]) for row in data), mean(mean(row[6:]) for row in data),
          mean(row[arrival[g].index(max(arrival[g]))]-mean(row) for g, row in zip(timed, data)))

def model(windows, gate):
    savings = [max(arrival[g])-gate(g, arrival[g]) for g in windows]
    p = sum(savings) / sum(duration[g] for g in windows)
    base = ref["baseline"]
    new = mean(r["fixed_s"] + max((1-p)*r["c"], r["l"]) for r in base["intervals"])
    print(mean(savings), base["interval_s"]-new, base["interval_s"]/new)

model(warm, lambda g, x: mean(x))
model(warm, lambda g, x: max(mean(x[:6]), mean(x[6:])))
model(warm, lambda g, x: sorted(x)[-2])
model(timed, lambda g, x: max(v-spread[g, i] for i, v in enumerate(x)))
for f in (0, .25, .50, .75):
    adjusted = [[v-f*eligible[g, i] for i, v in enumerate(arrival[g])] for g in timed]
    print(f, [x.index(max(x)) for x in adjusted], mean(mean(x[6:])-mean(x[:6]) for x in adjusted),
          mean(max(x)-mean(x) for x in adjusted))
```
