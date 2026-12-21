# PERF-14 · Which learner rate limits collection?

Use **3,458 decisions/s** as the conditional training ceiling for the [PERF-13 baseline](perf13.md). This assumes the same learner time and overhead while collection gets faster. The production shape reached **7,054/s** in a different experiment that reused a small, prepacked replay. The actual uninstrumented training rate was **2,590/s**. All three numbers count each decision once across two PPO epochs.

## What Phase 2a timed

The range in commit `6f8a3477` comes from `artifacts/s15-phase2a/rocm-benchmark-opt.json`, field `runs[].warm_decisions_per_second`. Each 512/1,024 configuration has **one** clean update after a separately profiled first update. The endpoints are different architectures.

| Layers × width × FFN | Warm seconds | Decisions/s |
| --- | ---: | ---: |
| 6 × 256 × 512 | 16.175 | 6,077 |
| **4 × 256 × 768** | **13.936** | **7,054** |
| 4 × 256 × 512 | 13.293 | 7,395 |

The corresponding historical invocation was equivalent to `.venv/rocm/Scripts/python.exe experiments/silent_online/public_ppo/schema15/gpu_benchmark.py --exclusive-rocm --warm-updates 1` at that revision. This note uses the saved results. The [benchmark](../../experiments/silent_online/public_ppo/schema15/gpu_benchmark.py) builds a 1,024-row template in `Workload.build`. In `benchmark`, preparation and device transfer of two training slices and one target slice happen before the update clock. In `update`, the target pass runs 96 times and the two training slices supply 384 microbatches in total. The 98,304 decision count, two epochs and 24 steps are real work. The panel, targets, auxiliary losses, backpropagation, Adam steps and final GPU synchronization are timed. Rewards, private inputs, trajectories and auxiliary labels include synthetic data. There are no concurrent collectors.

For the production shape, the separate first update took 16.304 s with synchronizing timing hooks. Its `timings.targets` was 1.802 s and template packing outside the update was 0.116 s. Neither field measures a component of the clean 13.936 s. Multiplying template packing by 96 or adding all live staging to the clean time would miscount work.

## What production timed

The [PERF-13 ledger](perf13.json) identifies the archived log `artifacts/s15-phase2b-qual/perf13_live/run.json` by SHA-256. It covers the pass-6 student, NorMuon at 5e-5, start-reference PPO and a 24-lane rollout. The workload averaged 38.73 board tokens per **learner input** decision across v4–50, 60% more than the template's 24.21. The ledger's 38.70 describes the concurrent **next** batches. Token counts alone cannot predict runtime.

| Wall time per update | v4–50 mean, 47 intervals | v51, one drain | Difference |
| --- | ---: | ---: | ---: |
| Start through `stage_and_target_s` | 8.888 s | 5.331 s | 3.557 s |
| Remaining learner work | 19.405 s | 18.803 s | 0.602 s |
| Full `learner_s` | 28.293 s | 24.134 s | 4.159 s |

In [overlap_runner.py](../../experiments/silent_online/public_ppo/schema15/overlap_runner.py), `update` starts before `freeze` and panel scoring. `student_batches` pops 96 rollout blocks, validates their ordering, constructs target and training tensors, transfers them and handles lane cuts. The first clock also includes model predictions, target construction and importance statistics. It accounts for 31.4% of learner time. The separate instrumented diagnostic measured just 0.386 s/update for block retrieval including CRC, copy and deserialization. The time after the marker includes both training epochs, panel rescoring, optimizer work, checks, EMA, synchronization and metrics. The marker is a host clock, so GPU work can cross it.

The quoted **8.83 s** is close to the v3–51 mean of 8.824 s, which includes the first policy update and the drain. Including only the drain with v4–50 gives 8.814 s. Neither reproduces 8.83 s exactly. Use **8.888 s** for the paired warm comparison.

The warm production learner took 14.357 s more than the same-shape replay. The drain still took 10.198 s more than replay. Of the 4.159 s difference between warm and drain, 3.557 s preceded the staging marker. A single drain changes both workload and concurrency. These observations cannot isolate the effects of contention, input size, optimizer, checks or GPU utilization. The drain's 4,073/s is a single-update equivalent. Establishing a sustained isolated production rate would require repeated, matched real rollouts through the full learner with collectors idle.

## Implication for route benchmarks

[The baseline model](../../experiments/silent_online/public_ppo/schema15/collection_model.py) pairs each `learner_s` with `next_collect_s` and measures consecutive `start_time` differences. The current row's `collect_s` produced its input earlier. Collection finished last on all 47 intervals. On average, 37.813 s of collection overlapped 28.293 s of learning, exposing 9.520 s of collection. Mean elapsed time was 37.950 s including 0.136 s outside the slower branch.

At fixed branch timings, the learner alone supports 98,304 / 28.293 = 3,474/s. Including the residual gives 98,304 / 28.430 = **3,458/s**, at most **1.335×** the observed training rate. Faster collection can also change the learner time. Use measured start-to-start throughput for the route comparison and recheck overlap as collection approaches 30 s.

## Reproduce from local artifacts

Run this read-only check from the repository root. It uses the two archived files and Python's standard library.

```powershell
@'
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

def read(name, digest):
    data = Path("artifacts", name).read_bytes()
    assert sha256(data).hexdigest() == digest
    return json.loads(data)

bench = read("s15-phase2a/rocm-benchmark-opt.json",
             "b59ace2c9e246285f85316c46cc8af2f8f92f25ea3792f13d32e0efe41d16c4a")
rows = read("s15-phase2b-qual/perf13_live/run.json",
            "520f9ac7e355a6b2c42fb102fe82b1620e82c74e435eaa7c0825d02a77415f23")["updates"]
for run in bench["runs"]:
    if run["micro"] == 512 and run["shape"] != "schema14":
        clean, = run["clean"]
        print(run["shape"], clean["seconds"], clean["rows"] / clean["seconds"])
warm = rows[3:-1]
assert [r["version"] for r in warm] == list(range(4, 51))
for window in (warm, rows[-1:], rows[2:], rows[3:]):
    stage = mean(r["stage_and_target_s"] for r in window)
    learner = mean(r["learner_s"] for r in window)
    print(window[0]["version"], window[-1]["version"], stage, learner - stage, learner)
print("board tokens", mean(r["per_decision"]["board_tokens"] for r in warm))
assert all(a["next_collect_s"] == b["collect_s"] > a["learner_s"]
           for a, b in zip(warm, rows[4:], strict=True))
elapsed = (rows[-1]["start_time"] - warm[0]["start_time"]) / len(warm)
residual = elapsed - mean(r["next_collect_s"] for r in warm)
print("observed, ceiling", 98304 / elapsed, 98304 / (residual + mean(r["learner_s"] for r in warm)))
'@ | py -3.14 -
```
