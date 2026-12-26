# Performance handoff at v21618

**12 December 2026.** [Training and memory](ppo-closeout-v21618.md) closed after a cost review. [Combat search](../pimc/pimc-closeout-v21618.md) initially paused before the second timed restore comparison. A [limited follow-up](../pimc/pimc-teacher-fast18b.md) completed that test and verified the offline teacher. The [saved main run](../../windows-workstation.md#run-settings) remains paused at v21618 with its manual STOP intact. No later benchmark configuration was applied to it.

## PERF-04 follow-up before activation

The [quick handoff](../perf-legacy/perf04.md#overnight-handoff) supersedes the sustained protocol below. Keep its numerical checks and private restart. Measure operational speed during ordinary training.

The user originally requested sustained verification after the PPO strength study. PERF-01 closed the optimization search. PERF-04 covers the remaining rollout decision. The 3,799 decisions/s historical rate includes startup, shutdown and concurrent search. The 4,865 decisions/s private rate covers selected warm intervals. Subtracting these rates cannot establish the gain. The strength study already uses some optimizations in both arms and isolates a different change.

1. Keep the [ordinary PPO objective](schema13-ppo-strength.md) in both private arms (`--objective actor`). Use the same complete checkpoint, actor lag, replay, seeds, precision, hardware load and guards. Compare the saved full-speed performance settings against shared panels, direct replies, gradient gather and early loading together. Leave paced training unchanged.
2. Before launch, budget both run orders, temporary engine logs, disk fallback and restart checks above the storage reserve. Predeclare equal durations long enough to exercise checkpoint rotation. Include a controlled private resume. Use no concurrent search. Report full elapsed throughput and matched warm intervals separately, plus peak RAM, commit and disk use.
3. Check actor outputs, action bindings, replay hashes, optimizer and EMA restoration and FP32 gradient drift against declared tolerances. Investigate any replay rejection, including possible recurrence of v21359. Stop on integrity or resource failures.
4. Propose adoption only for a repeatable net gain in both orders with all checks passing. If results disagree, retain the saved settings and isolate the failing component before reconsidering. Activation requires a separate user decision and coordinated updates to the operating guide and monitors.

## What to keep

| Test on this Windows machine | Control → candidate | Decision |
|---|---:|---|
| Full PPO, shared actor panels | 4,100 → 4,675 decisions/s | Largest private gain, +14.0%. Prefer for a future full-speed trial. |
| Full PPO, direct replies and gradient gather on shared panels | 4,595 → 4,805 decisions/s | +4.57%. Check FP32 reduction drift. |
| Full PPO, early loading on that stack, comparable load | 4,735 → 4,865 decisions/s | +2.74%. Extra 0.47 GiB peak private RAM across the full trial. Keep optional. |
| Paced PPO, median private RAM | 6.13 → 4.43 GiB | Same 675 decisions/s target. Keep the existing pacing and memory controls. |
| One-lane PIMC, bounded reuse on fast18b | 686 → 747 steps/CPU-s | +9.03%. All 1,152 searches matched across six variants. |
| Older teacher questions with v21618 EMA, fast16 → fast18b and both caches | 623 → 715 steps/CPU-s | +14.93%. All 768 outputs matched. About 50 MiB more per worker. |
| Earlier four-process search during PPO | 4,220 → 3,703 PPO decisions/s | −12.26%. Excluding the pair with unrelated CPU work gave −11.92%. |

Each row has its own control. The reports give wall time, CPU cost, uncertainty, sample sizes, sources and exclusions. These short trials cannot establish changes in win rate. Use the independent [checkpoint comparison](schema13-checkpoint-comparison.md#results-at-the-pause) for playing strength.

**Saved training.** Full speed uses fast18b, tokens7, eight actors × three lanes, public row references and the packed FP32 learner. Paced training uses six actors × four lanes. The last 325 main updates delivered 3,799 decisions/s including startup, shutdown and a concurrent search trial. Across 49 matched warm intervals near the start of each segment the historical change was 1,615 to 3,806 decisions/s. Models, menus and load differed. The 24 hosts used 5.95 versus 2.90 GiB at minute 13. The newer sample ended near 2.97 GiB.

**Private training.** In the final eight launches early reads raised the pooled rate from 4,713 to 4,877 decisions/s. After the load filter and removal of four positions affected by Git packing, the gain was 2.40%. The learner finished last in 48 of 64 candidate intervals, including CPU preparation and diagnostics. Another 5% would need about 25.6% shorter learner time if collection and contention stayed fixed. Reopen for a material objective or load change, a reproducible regression or credible 5% gain. One rejected replay at v21359 remains unexplained. A separate v20122 launch failed before progress and recovered at the same boundary. The five-update CPU restart comparison used the frozen prototype. Four lightweight tests passed on the repository helper. A further CPU restart check on this exact checkout was cancelled at handoff.

**Search.** The direct reader is selected automatically for compatible Windows Schema 13 fast-wire PIMC sessions. The board and transformer caches are opt-in. The service and search budget were left unchanged. Earlier estimates affected by asymmetric per-step logging or a hard-coded host were withdrawn or restricted in the linked reports. Two incomplete game panels at 651/1,536 and 35/80 games yield no strength estimate.

The original snapshot build gained 1.03% per CPU-second with an interval spanning zero. An encounter iterator disabled capture on repeated requests. The private extension matched 290 calls with 414 successful restores. The [paired follow-up](../pimc/pimc-teacher-fast18b.md#private-iterator-decision) measured +4.17% (+2.33% to +6.20%) per CPU-second. Retain T. The extension did not deliver a repeatable 5% gain on the complete workload. The cost of the new single-lane teacher during training is still unknown.

## Code and operating notes

- `85fa5a1` added public rows. `5debfb1` introduced shared panels. `1f36731` verified full PPO and enabled compatible direct PIMC replies. `17c99db` records the [reader and gradient comparison](learner-overlap-v21618.md).
- `73f9f1e` added [early reads](../../../experiments/silent_online/public_ppo/ppo_overlap.py). [Controls](ppo-closeout-v21618.md#decision-and-reproduction) include `-SharePanels`, `PUBLIC_SCHEMA13_DIRECT_PIPE=1`, `PUBLIC_SCHEMA13_GATHER_GRADIENT=1` and `PUBLIC_EARLY_READ=1`. No switch authorizes a restart.
- `72c2466` added [bounded search reuse](search-reuse-v21618.md#implementation-and-reproduction) with `PUBLIC_PIMC_BODY_CACHE=1` and a separate `-ReuseBoards` build.
- The profiling download was Microsoft dotnet-trace 9.0.661903 (10,919,853 bytes). NTFS compression was limited to private completed lab copies with verified contents. An earlier batch covered 38 files. A later batch of 36 freed 1.324 GiB from 18:18:07 to 18:18:23 local time, during a separate strength study. Its per-file journal is `artifacts/throughput-v21293/ntfs35c.jsonl`. That interval falls outside these performance comparisons.
