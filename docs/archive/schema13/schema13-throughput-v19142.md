# Training and PIMC performance record

Interim measurements on Ryzen 7 9800X3D and RX 9070 XT, Silent A10 v0.114.0. Use the [current configuration](../../../AGENTS.md) for restarts. The first table uses the first twelve full intervals after startup. Actor and update times are medians. Runs per hour exclude practice and caps. The segment column includes startup but excludes pauses between segments.

Keep frozen collection apart from end-to-end training. The topology trial included the learner. Eight actors improved full-speed throughput with higher peak RAM. Paced operation retains six actors. The PIMC latency panel used 192 comparisons per configuration. Lower latency consumed more CPU and memory. The final game-budget comparison covers 516 seeds at v18884 and can change moves.

## Historical cross-check

Intersect local `artifacts/throughput-v18063/stage8.jsonl` arm B with `queue21.jsonl` arm T by root index and repeat. Check identical digest, action, jobs and steps. For the 48 shared rows on 24 roots, divide 12,854 steps by 37.881 and 4.955 seconds respectively. The resulting 339 and 2,594 steps/s were measured at different times under different load. They do not isolate a code change or predict simultaneous PPO performance. Follow the [separate closeout rules](../roadmap-2026-12-26.md#when-to-close-a-performance-track).

## Concurrent load on 12 December

During training, two passive Windows process samples over 42 and 55 seconds attributed about 0.06% and 0.05% of total CPU capacity to the local dashboard server. Its private committed memory was about 348 MiB. The longer window included the server's child process. These figures exclude browser rendering and do not bound cold-start or peak request costs.

For the second window, group persistent processes by parent chain and measure changes in user plus kernel CPU seconds divided by elapsed time and 16 logical processors. The paired PIMC evaluation consumed 4.42% and the card-choice trial 3.71%. About 4.23% of capacity was idle. Short-lived workers may be missed. Do not equate CPU usage with lost training throughput.

For PERF-03 use naturally occurring evaluation boundaries or a coordinated trial. Compare similar full-speed windows after warmup, balance order across repeats, and record actor and learner times, completed evaluation games, CPU, commit headroom and throughput. Check visible, hidden and disconnected dashboard clients separately. Preserve evaluation progress and keep memory guards enabled.

## Training windows

| Start | Decisions/s | Combat/s | Runs/h | Actor s | Update s | Segment decisions/s |
|---|---:|---:|---:|---:|---:|---:|
| v17331 | 2 021 | 1 722 | 13 126 | 12.11 | 8.86 | 1 897 |
| v17535 | 2 280 | 1 926 | 15 200 | 10.78 | 9.07 | 2 192 |
| v17719 | 2 507 | 2 122 | 17 013 | 9.96 | 5.68 | 2 449 |
| v17941 | 2 828 | 2 395 | 18 881 | 8.72 | 4.96 | 2 764 |
| v18063 | 2 643 | 2 210 | 16 231 | 9.24 | 5.21 | 2 495 |
| v18354 | 2 668 | 2 191 | 16 154 | 9.13 | 5.09 | 2 571 |
| v18482 | 2 566 | 1 817 | 13 689 | 9.46 | 5.64 | 2 584 |
| v18583 | 2 755 | 2 098 | 14 829 | 8.85 | 5.78 | 2 554 |
| v18702 | 3 080 | 2 522 | 18 388 | 7.92 | 5.23 | 2 644 |
| v18884 | 3 092 | 2 605 | 18 496 | 7.87 | 5.01 | 2 617 |
| v19142 | 3 205 | 2 710 | 20 813 | 7.70 | 5.08 | 2 651 |
| v19374 | 3 178 | 2 658 | 19 943 | 7.72 | 5.17 | 2 751 |
| v19678 | 2 987 | 2 514 | 18 049 | 8.27 | 5.09 | 2 870 |
| v19771 | 3 164 | 2 694 | 19 273 | 7.69 | 4.90 | 2 845 |
| v19903 | 2 865 | 2 233 | 15 840 | 8.44 | 5.06 | 2 450 |
| v19926 | 2 852 | 2 437 | 18 276 | 8.60 | 5.01 | 2 886 |
| v20122 | 3 349 | 2 852 | 21 298 | 7.40 | 4.84 | 3 135 |
| v20492 | 3 761 | 3 195 | 24 793 | 6.47 | 5.23 | 3 463* |

\* The v20492 segment value covers only the first 32 updates through v20523.

## Frozen host comparison

| Variant | 352 per lane, 118 272 decisions | 1 024 per lane, 196 608 decisions |
|---|---:|---:|
| fast16, temp file | 3 577 decisions/s | 3 531 decisions/s |
| fast17, direct combat calls, temp file | 3 575 decisions/s | – |
| fast17, direct calls and inline save | 4 160 decisions/s | 4 032 decisions/s |
| fast17, plus compiled JSON | 4 218 decisions/s | 4 112 decisions/s |

## End-to-end topology trial

| Trial | Actors × lanes | GPU lookup | Decisions/s | Combat/s | Peak private RAM |
|---|---:|---|---:|---:|---:|
| A | 6 × 4 | index_select | 3 701 | 3 132 | 8.17 GiB |
| B | 6 × 4 | embedding | 3 833 | 3 244 | 8.02 GiB |
| C | 8 × 3 | embedding | 4 100 | 3 478 | 8.48 GiB |

## Isolated PIMC latency

| Lanes | Processes | Mean | p95 | Median private RAM | CPU cycles vs 4/4 |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 154 ms | 245 ms | 999 MiB | baseline |
| 8 | 4 | 119 ms | 194 ms | 1 510 MiB | +19.4 % |
| 8 | 8 | 110 ms | 177 ms | 1 794 MiB | +26.7 % |

## Whole-game budget comparison

| Variant | Wins | Caps | Searches | Switches | Win delta (pp) | Cost per search vs standard | Time per game vs standard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Policy | 52 | 1 | 0 | 0 | −1.36 | – | – |
| Standard | 59 | 2 | 748 | 244 | – | – | – |
| 12×1, 6×1, 3×1, 2×2 | 58 | 0 | 751 | 363 | −0.19 | −1.24 % | +1.77 % |
| 8×1, 4×1, 2×2 | 58 | 1 | 745 | 350 | −0.19 | −19.85 % | −6.90 % |

## Evidence and related work

- [throughput-v19142.json](../../evidence/throughput-v19142.json)
- [schema13-campfire.md](schema13-campfire.md)
- [bench_schema13_actors.py](../../../experiments/silent_online/public_ppo/bench_schema13_actors.py)
- [pimc_budget_probe.py](../../../experiments/silent_online/public_ppo/pimc_budget_probe.py)
- [pimc_paired_budget.py](../../../experiments/silent_online/public_ppo/pimc_paired_budget.py)

## Historical reproduction

These excerpts preserve the original order. They may require untracked local assets, historical builds and variables set in the original environment. Check the current operating rules before running any example. Never run a GPU experiment alongside the live learner.

```powershell
py -3.14 -B "$p/ppo_throughput.py" --episodes --intervals 12 $metrics
py -3.14 -B "$p/ppo_throughput.py" --episodes $metrics
```

```powershell
$src = "artifacts/throughput-v20122"
$dll = "artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll"
$env:PUBLIC_COMMIT_SMITH = "1"
Remove-Item -LiteralPath Env:PUBLIC_COMMIT_SMITH_FROM -ErrorAction SilentlyContinue
py -3.14 -B "$p/bench_schema13_actors.py" "$src/../throughput-v19926/v19926.npz" $output `
    --variant before artifacts/public-ppo-schema13-v114-fast16 $dll v4 --source before "$src/base20" `
    --variant inline artifacts/public-ppo-schema13-v114-fast17 $dll v4 --source inline "$src/base20" `
    --variant all artifacts/public-ppo-schema13-v114-fast17 $dll v4 --source all "$src/candidate20" `
    --no-ready-to-run before --no-ready-to-run inline --no-ready-to-run all `
    --order inline all before before all inline --commit-smith `
    --actors 6 --lanes 4 --steps 1024 --windows 4 --ordinal 34987 --trace --available-gib 6 `
    --paused-run artifacts/public-ppo-schema13-v114-main
```

```powershell
$env:PUBLIC_COMMIT_SMITH = "1"
py -3.14 -B "$p/pimc_budget_probe.py" $ema "$output/fights" --runtime $pimc `
    --nonfinal-stop-gain 0.001 --seeds 224 --worlds 8 --lanes 4 --available-gib 5
py -3.14 -B "$p/pimc_paired_budget.py" $ema "$output/games" --runtime $pimc `
    --schedule 12x1,6x1,3x1,2x2 --schedule 8x1,4x1,2x2 `
    --first 5200000 --seeds 516 --lanes 4 --available-gib 4.95
```

For the full original lab notes, use `git show 27c805f1e846:docs/schema13-throughput-v19142.md`.
