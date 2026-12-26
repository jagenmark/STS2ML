# Shared actor weights and PIMC costs at v21618

This is an interim measurement for PERF-01 and PERF-02 on 12 December 2026. Main reached a manual pause at v21618. All tests after the pause used separate processes and kept the [saved settings](../../windows-workstation.md#run-settings) intact. The results below distinguish full PPO, frozen collection, warm search and native inference. See the [machine-readable record](../../evidence/shared-panels-v21618.json) for all launches and uncertainty estimates.

## Full PPO with concurrent search

On the Ryzen 7 9800X3D and RX 9070 XT, the v21293 segment used fast18b, tokens7, eight actors with three games each and one-generation overlap. Each update trained on 24,576 unique decisions, two epochs and 48 FP32 optimizer steps. The experiment ran from v21375 to v21519. A kept two search pools resident but idle. B continuously ran one four-process search at a time at BelowNormal priority, alternating two host versions. The order was ABBA BAAB.

Each of the eight 18-update blocks contributes 16 intact learner-start intervals including one diagnostic. The first block shifts one interval to keep both endpoints inside the window. Each condition covers 1,572,864 unique decisions. Large counters are divided by total wall time. The actor barrier for the next rollout overlaps the current update.

| Condition | Decisions/s | Combat/s | Fresh completions/h | Caps | Actors last | Learner waiting | Actors waiting |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle pools | 4,220 | 3,563 | 28,843 | 1 | 58/64 | 38.57 s | 5.01 s |
| Active search | 3,703 | 3,122 | 25,450 | 2 | 60/64 | 100.57 s | 3.29 s |

The four adjacent pair differences in throughput were −11.30%, −13.68%, −10.79% and −13.26%. Pooled loss was 12.26%. A descriptive t interval on four pair means spans −14.53% to −9.99%. Another study reported intermittent low-priority CPU activity, including about 13:13–13:15 local time. Excluding the entire final pair leaves 4,229 and 3,725 decisions/s (−11.92%). Neither estimate isolates search perfectly. Both resident pools together peaked at 1.98 GiB of private memory in the samples. Physical headroom reached a minimum of 5.96 GiB and commit headroom 5.51 GiB.

The active blocks completed 918 verified searches, 22,532 rollouts and 262,180 engine steps in 478.39 s including dispatch. This gives 1.92 searches/s, 548 steps/s and approximately 270 displaced PPO decisions per completed search. The last ratio depends on this workload and includes the background interference. Expert Iteration uses a different proposal and confirmation budget. Its useful measure is accepted training examples per CPU-hour at an acceptable loss of PPO progress. This experiment provides a cost reference only.

## Shared read-only actor panels

The optional [native implementation](../../../experiments/silent_online/public_ppo/schema13_shared_panels.h) shares the packed FP32 transformer matrices across actors in a Windows session. Eight actors previously kept eight 8 MiB copies of these panels. Sharing can improve locality in the processor cache. Each actor still packs the complete panel for each new binding. A SHA-256 digest selects the mapping, a mutex protects publication and a full byte comparison gates each read-only attachment. Missing resources, a 250 ms lock timeout or a mismatch leave the private allocation in use. Activations and mutable caches stay private. The old view is released before repacking. Neither an address nor a version number identifies the data.

A preliminary file-backed prototype, with eight additional low-priority processes during PPO, tested 12 pairs of 512 inferences per process. The 49,152 decisions per variant and batch size cycled through 500 archived observations. At batch sizes 1 and 2, decisions per CPU-second rose 28.1% and 29.1%. Wall rates rose 25.4% and 18.0%, with the second wall interval crossing zero. Only the subsequent named mapping supports changing weights.

### Frozen collection during the pause

The 13:31–13:43 local reservation excluded main and the other coordinated CPU panels. The collector used the v20787 EMA, current committed SMITH, fast18b, row references, role projector v3, wire v4 and eight actors with three games each. It used the same ordinal 44847 and seven timed windows of 1,024 decisions per lane after two warmup windows in each of four fresh launches. The order was private, shared, shared, private. Replay sampling and GPU updates are absent.

| Build | Decisions/s by launch | Pooled decisions/s | Million cycles per decision | Inference thread CPU seconds per actor and window | Peak sampled private GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| tokens7 | 4,554 and 4,560 | 4,557 | 13.47 | 2.07 | 4.26 |
| trial8 | 5,442 and 5,503 | 5,473 | 11.00 | 1.44 | 4.21 |

The gain of 20.09% has a paired 95% resampling interval of +18.69% to +21.57%, resampling the seven window ordinals with both launch orders together. Combined actor and host cycles fell 18.33%. The interval is conditional on these launches and cannot capture between-session variation. All nine per-lane fields matched, including decision digests, actions, log probabilities, both values, rewards, bootstraps, terminal flags and episode steps. The checks cover 884,736 decisions including warmup, with 344,064 timed per variant.

The initial plan required one publisher and seven readers in every shared window. Both first bindings met that rule. The original analysis stopped when a later window had eight readers. Since each window rebinds the same weights, other open handles can keep the earlier mapping alive. The corrected analysis permits eight readers after the first window only. There were no private fallbacks. An independent test binds eight workspaces to three distinct panels and then returns to the first. Each transition requires one publisher and seven readers. It also checks repeated rebinds, a deliberately wrong mapping, cleanup and exact output bits against private inference. All batch sizes from one to four matched on the 500 archived rows.

For a separate reference, the 64 pre-pause idle intervals had median actor and learner times of 5.73 and 5.16 s. Holding every other timestamp gap constant and dividing just the actor duration by 1.200948 gives a hypothetical 4,672 decisions/s (+10.69%). Actors would finish last in 12 of 64 intervals. This projection ignores contention changes. It motivates measuring both sides together on independent training copies. No change to full-speed or paced settings follows from this estimate.

## Fixed-budget PIMC

Each timing starts with the root prepared and covers a complete warm search including restores, simulated play and the final choice. The historical v18063 EMA panel contains 96 roots from 75 games with the original menu rules, fixed worlds, stored budgets, no beam and one observation per inference. The separate search DLL has the same tokens7 bytes unless specified. Each run verifies the complete search digest, selected action, gate, number of jobs and simulated steps. Results must match the saved reference. CPU time sums Windows kernel and user time across the controller, participating Python workers and .NET hosts. Memory is process-private memory sampled at query boundaries, including the controller. Uncertainty uses 8,192 paired resamples, with a second calculation grouping all roots of each game.

The [withdrawn timing](row-transport-v21161.md) wrote a diagnostic per action in one arm. The new audit checks the actual host, DLL and row decoder at startup and verifies that the warmup files stay unchanged throughout measurement. The previously quoted 434 steps per CPU-second is excluded.

### While PPO was running

Only the four complete passes in the 918-query run enter this comparison. Each arm ran 384 queries, 9,400 simulations and 109,132 steps. The final partial pass counts toward total concurrent cost above. These times exclude dispatch between calls.

| Four processes, four lanes | Steps/CPU-s | Steps/s | Searches/s | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| fast17 with inline saves | 268.6 | 558 | 1.96 | 465 | 1,057 |
| fast18b with inline saves and row references | 283.0 | 587 | 2.07 | 453 | 939 |

The CPU rate rose 5.36% (game-clustered interval +3.59% to +7.21%) and wall rate rose 5.23% (+1.95% to +8.58%). The smaller gain under isolation below makes this load-dependent.

### After the pause, without PPO

During the reserved window the order rotated within each root and reversed on the second pass. Each arm ran 192 queries, 4,700 simulations and 54,566 steps. The first five arms therefore cover 960 exact searches. Timings for an individual arm include its own processes. Idle variants remain resident.

| Variant | Steps/CPU-s | Steps/s | Searches/s | Median ms | p95 ms | Peak sampled private MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U · fast17, one lane | 681.9 | 654 | 2.30 | 413 | 723 | 308 |
| S · fast16, file root, four processes | 506.6 | 1,859 | 6.54 | 150 | 237 | 1,111 |
| B · fast17, inline, four processes | 516.0 | 1,875 | 6.60 | 151 | 237 | 1,123 |
| C · fast18b, inline and row references | 525.3 | 1,922 | 6.76 | 143 | 235 | 1,151 |
| R · C with shared panels | 529.2 | 1,925 | 6.77 | 146 | 237 | 1,118 |

C increased CPU rate by 1.81% over B (+0.39% to +3.24%) and 3.69% over S (+1.89% to +5.46%). Shared panels added 0.74% over C (−0.54% to +2.11%). One lane is attractive for an offline teacher with a tight CPU budget. Four processes reduced median latency by about 64% on the same fast17 host but consumed more CPU per query.

### Changing only the reply reader

A second isolated panel kept C as a fresh control and compared two prototype readers. It covered another 576 exact queries, with the same per-arm workload. The caller reads the binary reply directly from an overlapped Windows pipe and uses one deadline for all fragments. A lane owns the reply until completion. Cancellation drains the pending read before closing the handle. The pinned bridge still performs the handshake, hashing, identity check, error handling and invalidation on a failed request.

| Reader | Steps/CPU-s | Steps/s | Searches/s | Median ms | p95 ms | Python CPU s | Host CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing text reader thread | 521.4 | 1,908 | 6.71 | 144 | 232 | 63.86 | 40.80 |
| Native direct reader | 550.5 | 2,002 | 7.04 | 137 | 217 | 59.11 | 40.02 |
| Python direct reader | 556.0 | 2,007 | 7.06 | 139 | 221 | 57.39 | 40.75 |

Python direct reading improved CPU rate by 6.64% (game-clustered interval +5.07% to +8.12%) and wall rate by 5.20% (+4.24% to +6.20%). The two direct methods overlap in both intervals. The [Python implementation](../../../experiments/silent_online/public_ppo/response_pipe.py) needs no additional DLL. Pipe setup failure before process creation retains the original reader. An in-flight error invalidates the session. There is no replay of a partially applied command.

## Reproduction and limits

Build an isolated DLL using [build-schema10-actor.ps1](../../../experiments/silent_online/public_ppo/build-schema10-actor.ps1) with `-Schema 13 -Target SKYLAKEX -Prepack -TokenPanels -SharePanels -ReuseOpenBLAS` and an unused explicit `-Output`. Pass its path as `PUBLIC_SCHEMA13_DLL` only in the private test environment. Check `actor_panel_status` on each update. The original DLL uses private allocations. Enable the direct reader separately using `PUBLIC_SCHEMA13_DIRECT_PIPE=1` with fast wire in the private Windows CPython 3.14 session. Leave it unset for the existing behavior. The public reference adapter stays unchanged.

The [actor benchmark](../../../experiments/silent_online/public_ppo/bench_schema13_actors.py) verifies the loaded modules. Run the [native gates](../../../experiments/silent_online/public_ppo/test_schema13.py) and [reader tests](../../../experiments/silent_online/public_ppo/test_response_pipe.py) before comparing. Local frozen inputs live under `artifacts/throughput-v18063/confirm` and `artifacts/throughput-v20787`. The control and comparison files are `co24-pairs.jsonl`, `iso25.jsonl` and `pipe25.jsonl` under the v18063 directory. The private collector run is `artifacts/throughput-v21293/panels25`. Only the compact summaries and checksums are versioned.

No test in this report changes the search budget, training objective, rewards or legal choices. Check the integrated reader again on the current code, separate mixed-load timing from the reserved window and test the learner including policy handoff before any decision on deployment.
