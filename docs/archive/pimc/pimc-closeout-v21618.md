# Combat search throughput and its training cost

**PERF-02 · Paused by request on 12 December 2026, before its normal exit criteria.** Keep bounded reuse optional for a one-lane teacher. More processes can reduce interactive latency at a substantial cost during PPO. A later [limited follow-up](pimc-teacher-fast18b.md) verified the standalone teacher and finished the paired iterator test.

## What changed

Supported Schema 13 Windows fast-wire sessions use direct replies by default. Faster public-frame preparation and matching transformer outputs are separate, bounded opt-ins. The [build and controls](../schema13/search-reuse-v21618.md#implementation-and-reproduction) leave the active training DLL, default search host and teacher service untouched. No proposal budget or policy was changed.

Each pair below used equal budgets, checked outcome digests and rotated order on a Ryzen 7 9800X3D. A row is comparable within itself. The first two panels used 96 v18063 EMA combat roots from 75 games, twice per variant. The third used v21618 EMA on older training questions, with the current campfire menu and a shorter teacher search. The final row ran during main training.

| Change and workload | Steps/CPU-s | Steps/s | Searches/s | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| [Direct reader](../schema13/paired-throughput-v21618.md#four-threaded-lanes-on-fast16), fast16, four threads | 508 → 554 | 1,027 → 1,113 | 3.61 → 3.92 | 268 → 248 | 440 → 399 |
| [Bounded reuse](../schema13/search-reuse-v21618.md#fixed-budget-combat-search), fast18b, one lane | 686 → 747 | 666 → 729 | 2.34 → 2.57 | 413 → 374 | 693 → 644 |
| [Teacher](../schema13/search-reuse-v21618.md#current-teacher-on-earlier-questions), 134 eligible searches, fast16 → fast18b with reuse | 626 → 722 | 623 → 708 | 6.84 → 7.77 | 118 → 105 | 275 → 261 |
| [During PPO](../schema13/shared-panels-v21618.md), four processes, fast17 → fast18b with public rows | 269 → 283 | 558 → 587 | 1.96 → 2.07 | 465 → 453 | 1,057 → 939 |

The first two CPU gains were 9.19% (95% game bootstrap interval 6.29% to 12.32%) and 9.03% (6.40% to 11.52%). Including ineligible requests, teacher throughput rose 14.93% per CPU-second (11.28% to 18.97%). This costs about 50 MiB extra private memory per teacher worker. All 768 outputs matched on the 96-question comparison, including the proposed correction, raw scores and independent confirmation outcomes. The ten distinct confirmed questions do not establish training benefit.

## Concurrent versus interactive use

During v21375–21519, four additional below-normal search processes reduced PPO from **4,220 to 3,703 decisions/s** over 64 enclosed intervals per condition. The four paired changes ranged from −13.68% to −10.79%. The pooled loss was 12.26% and the descriptive interval across four pairs was 9.99% to 14.53%. Unrelated CPU tests overlapped part of the final pair. Dropping that entire pair left an 11.92% loss. Both resident pools together peaked at 1.98 GiB sampled private memory. Minimum available RAM was 5.96 GiB.

The comparison in the final row above used the first 768 matched searches, before the new reader and caches. With dispatch included, the entire active sample delivered 918 verified searches at 1.92/s and displaced roughly 270 training decisions per search. A single-lane teacher has a different budget and duty cycle. Its true cost remains unmeasured. Use fresh, independently verified corrections per lost PPO hour to decide whether to run it. Do not extrapolate a CPU percentage directly to PPO.

In a separate [standalone trial](../schema13/schema13-throughput-v19142.md#isolated-pimc-latency), four lanes in four processes averaged 154 ms per search. Eight in eight averaged 110 ms. The 95th percentile dropped from 245 to 177 ms while median private memory rose from 999 to 1,794 MiB and CPU cycles rose 26.7%. A separate [64-game comparison](../../evidence/throughput-v19142.json) saved 17.19% of total wall time by sharing unchanged paired games. Use independent play when testing determinism.

## What did not transfer

[Smaller budgets](../schema13/schema13-throughput-v19142.md#whole-game-budget-comparison) changed actions. The cheaper 8×1 schedule saved 19.85% per search, with 58 wins in 516 games against 59 for standard search and 52 unaided. This was insufficient evidence for adoption. Two longer comparisons stopped under resource guards at 651/1,536 games and 35/80 games. They remain paused and contribute no strength result.

A timing claim of 434 steps per CPU-second from the v21161 work was withdrawn. One variant wrote an audit record on every action. Replacement runs audited once at warmup and checked for later writes. Earlier leaf batching, value caching, digest reuse and dual execution each changed CPU cost by under 1% in their individual trials. Later reader and cache improvements supersede that sequence. Sharing packed weights between search processes added only 0.74% in isolation. Keep private search weights.

## Restoring long teacher prefixes

The historical [turn snapshot trial](../../evidence/throughput-v19142.json) had 17 roots with at least ten preceding actions among 289. On those long roots, restoring game objects in place cut restore time by 36.4%. Complete search time changed by −5.45% with an interval from −13.70% to +3.02%. At v21618 the first teacher sample had 21 long prefixes among 67 eligible questions. Restoring those long roots alone consumed 1.731 of 17.408 seconds. A 47.9% reduction there would lift total throughput by 5% if other costs stayed fixed. That justified testing the existing implementation again.

The [new comparison](../../evidence/pimc-closeout-v21618.json) uses the first 280 questions in the [same file order](../schema13/search-reuse-v21618.md#current-teacher-on-earlier-questions), twice in opposite orders. We distinguish the 184 additional questions from the initial screen. T uses both bounded paths on fast18b. V adds the experimental `-TurnSnapshot` build and `STS2_PIMC_TURN_SNAPSHOT=1`. Each arm has one below-normal CPU worker with one lane and inference batch one. We warmed the workers separately, kept them resident and ran a single question at a time. We measured CPU and wall time around the full teacher call, including eligibility and confirmations, with startup, outer queues and model refresh excluded.

Capture requires at least ten commands and a stable turn. A full initial restore is mandatory. Restores that cannot reuse a stable snapshot fall back to replay. Keep the existing public, private and random-state checks. Any invalid snapshot or unmatched score, target or world disqualifies the candidate. Seek a repeatable gain of at least 5% in steps per CPU-second to pursue further validation given the maintenance and hidden-state risks. Preserve the baseline if the result is inconclusive.

| Questions | Games | Eligible per arm, both passes | Steps/CPU-s change on all requests | Steps/s change on all requests |
|---|---:|---:|---:|---:|
| All (280) | 157 | 396 | +1.03% (-0.57% to +2.77%) | +0.26% (-0.71% to +1.31%) |
| Additional (184) | 128 | 262 | +0.23% (-1.60% to +2.23%) | -0.22% (-1.15% to +0.80%) |
| Long eligible (74) | 74 | 148 | +1.88% (-0.79% to +4.63%) | +2.36% (+0.05% to +4.78%) |

Over all 1,120 calls, each arm ran 3,988 restores and 35,856 steps. All questions, sampled jobs, scores, gates and target digests matched across arms, passes and the previously recorded subset. Each interval resamples games 8,192 times, retaining pairs. The 184 additional questions may include other rooms from the same games. They are a check on workload selection.

| Metric | Baseline → snapshots |
|---|---:|
| CPU seconds including rejected requests | 51.91 → 51.38 |
| Wall seconds including rejected requests | 53.14 → 53.00 |
| Eligible simulated steps/CPU-s | 696 → 704 |
| Eligible simulated steps/s | 681 → 683 |
| Eligible searches/s | 7.52 → 7.54 |
| Median eligible latency, ms | 106 → 107 |
| Eligible p95 latency, ms | 285 → 287 |
| Sampled peak private MiB | 321 → 321 |

V recorded 104 successful in-place restores, 74 fallbacks, 128 disabled captures and 0 invalid snapshots. These counters can overlap. Restore time was 8.11 versus 7.79 seconds. 62 of 70 eight-question blocks passed the [load screen](../schema13/search-reuse-v21618.md#decision-and-method). In those blocks, steps/CPU-s changed by +0.99%. The two complete passes gave +2.30% and -0.31%.

### Why in-place restores disappeared

The 104 hits came from only 13 questions, all in the first pass. Captures were disabled on 54 of 74 long questions in pass one and all 74 in pass two. The same 20 questions changed capture support between passes. The unmodified trial therefore measures the behavior of a resident service with fallback. It gives little information about a service that can capture those histories.

Two isolated diagnostic builds on the same fixtures reported an unsupported LINQ iterator. The first reproduced 34 exceptions on 224 calls. The second traced the path from the run state through its acts to `Overgrowth._allBossEncounters`. One isolated candidate adds that concrete encounter iterator to the existing field traversal, including its backing data and predicate. It leaves unsupported types, active tasks, stability, random streams, private state and public output checks in place. The code depends on a .NET implementation type. We require the same whole-workload threshold before considering how to maintain such a path.

The private build `pimc-restore-fast18b-codec35` retained all checks. In a one-arm pilot on the first 145 questions, **290 of 290 calls** matched the earlier results. It produced 414 hits, zero disabled captures and zero invalid snapshots. Both experimental builds passed the randomized-world test in [test_pimc_prefix.py](../../../experiments/silent_online/public_ppo/test_pimc_prefix.py). An initial diagnostic command with a rejected label stopped before running any question.

**The 1.03% figure belongs to the original snapshot build.** The [subsequent iterator trial](pimc-teacher-fast18b.md#private-iterator-decision) measured +4.17% on all requests. Keep codec35 private and retain T. Agreement in this pilot cannot establish equivalent hidden state on all games.

## Which questions produced confirmations?

The teacher used the current upgrade rules and **four proposals, two sampled worlds, a two-turn horizon and four independent confirmation worlds** for a surviving locked pair. The two passes repeated the same cases. Count each question once for the incidence of a confirmed recommendation. The time column uses the original T process across both passes.

| Room | Eligible questions | Distinct games | Confirmed recommendations | Mean wall ms per eligible question |
|---|---:|---:|---:|---:|
| Ordinary encounter | 153 | 83 | 21 | 128 |
| Elite | 14 | 13 | 0 | 134 |
| Boss | 31 | 24 | 7 | 159 |

Of 280 distinct requests, 82 were ineligible. Of the 198 searches, 140 stopped after the screen, 20 reversed during confirmation, ten missed the gain requirement and 28 were confirmed. The 28 came from 27 games. The original T run took 51.91 CPU seconds across both passes, equivalent to **0.93 CPU seconds per confirmation** including rejections in this archive. Queueing, staleness and repeating inference after model changes cost extra.

A boss-heavy selection rule is a hypothesis worth checking against random selection on new games. These are selected historical questions. The 14 elite cases cannot establish a lack of opportunity, and confirmation by a short search gives no estimate of the value of training on it. Measure the effect on future play before reallocating replay.

## When to resume

The initial pause preceded the second paired test. The later [two approved checks](pimc-teacher-fast18b.md) are complete. The broader pilot remains paused. There have been useful gains since the earlier sequence of small results. The [normal stop criteria](../roadmap-2026-12-26.md#when-to-close-a-performance-track) have not been met.

Keep T. Reopen snapshot work only for a changed workload with enough restore cost to make a repeatable 5% gain plausible. The completed follow-up used the protocol from `artifacts/throughput-v21293/plan35.txt`. The original plan called for testing `codec35.py` against the original T control on all 280 questions twice in opposite orders, one active lane, paused training and adequate memory. The [follow-up](pimc-teacher-fast18b.md#private-iterator-decision) checked every digest against `teach33a.jsonl` and used `teacherstats33.py` for the whole panel, additional questions and long prefixes. The [record](../../evidence/pimc-closeout-v21618.json) has build hashes and pilot counts. Reject any invalid restore or changed job, score or decision. Require a reproducible 5% improvement in complete steps per CPU-second to pursue the extra state machinery. Validate on fresh cases before deployment.

For an online teacher, first specify what decision the additional CPU would change. Count distinct confirmed corrections still useful at training time per lost PPO hour. Changes to worlds, budgets, candidate selection or replay need separate strength tests.
