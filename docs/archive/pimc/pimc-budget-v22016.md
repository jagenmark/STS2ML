# PIMC-01 · Search cost and complete games at v22016

## Decision on 13 December 2026

**Keep the standard budget as the reference.** Both changes save time. Early stopping is the stronger candidate for another private test because the pooled cost fell by 22.65% and the conservative bound on wins cleared the margin. Review the first Act 3 boss before adoption. Keep the Act 2 schedule experimental. Neither change establishes stronger play. The comparison also gives no reliable win advantage for standard PIMC over the sampled policy on these games.

The [aggregate evidence](../../evidence/pimc-budget-v22016.json) covers two complete disjoint panels on the corrected build. See [the decision rule](#decision-before-collection) and [the restore correction](#private-restore-correction-before-restarting-the-trial). The original 64 incomplete-panel rows, 12 plumbing seeds and diagnostic replays contribute no results.

### Strength and cost

Each panel includes 1,536 matched seeds. Values in brackets are paired 95% bootstrap intervals over seeds. Positive savings mean lower costs. Win differences are in percentage points relative to standard search.

| Panel | Policy wins | Standard wins | Early wins | Act 2 wins |
|---|---:|---:|---:|---:|
| 6,710,000–6,711,535 | 173 | 172 | 170 | 170 |
| 6,720,000–6,721,535 | 175 | 170 | 169 | 174 |
| Both | 348 (11.33%) | 342 (11.13%) | 339 (11.04%) | 344 (11.20%) |

| Budget | Panel | Gained / lost wins | Win difference | Wall time saved per search | Wall time saved per paired episode |
|---|---|---:|---:|---:|---:|
| Early | 1 | 1 / 3 | −0.130 [−0.391, +0.130] | 23.28% [21.73, 24.78] | 12.87% [11.96, 13.77] |
| Early | 2 | 1 / 2 | −0.065 [−0.326, +0.130] | 22.02% [20.53, 23.54] | 12.33% [11.42, 13.25] |
| Early | Both | 2 / 5 | −0.098 [−0.293, +0.065] | 22.65% [21.59, 23.74] | 12.60% [11.96, 13.25] |
| Act 2 | 1 | 16 / 18 | −0.130 [−0.911, +0.601] | 15.03% [13.82, 16.21] | 7.41% [6.19, 8.61] |
| Act 2 | 2 | 21 / 17 | +0.260 [−0.521, +1.042] | 14.99% [13.78, 16.18] | 7.27% [6.04, 8.46] |
| Act 2 | Both | 37 / 35 | +0.065 [−0.488, +0.586] | 15.01% [14.18, 15.87] | 7.34% [6.47, 8.19] |

- **Early stopping.** The pooled screen passes, including a separate conservative win bound of [−0.410, +0.220] points. Panel 1 triggers review because four fewer games cleared the first Act 3 boss (−0.260 points [−0.521, −0.065]). Panel 2 passes. The pooled difference for that clear is −0.163 [−0.358, 0.000]. This stage check is a warning with multiple outcomes examined. Do not infer a certain loss. Of 1,531 early stops, 510 were at the first Act 3 boss. Only 86 games first differed in action from standard search, including 57 there. Those 57 produced one extra win and three losses.
- **Act 2.** The pooled point estimate passes both the 8% and 15% cost screens. The pooled win limit clears −0.5 by just 0.012 points. Both panels separately remain inconclusive, and the conservative pooled interval spans [−0.842, +0.972]. There were 652 games with a different action, first at an Act 2 elite in 568 and the Act 2 boss in 84. The schedule can change many more plays than early stopping.
- **Standard search against no search.** The paired difference is −0.195 points [−0.919, +0.521]. Search won 61 games that the policy lost and lost 67 that the policy won. The first override was at an Act 2 elite in 691 games (36 gained, 42 lost), the Act 2 boss in 110 (5, 3), an Act 3 elite in one (0, 0), the first Act 3 boss in 344 (17, 18) and the last in 111 (3, 4). This descriptive breakdown includes downstream decisions. It cannot identify the effect of replacing one action in isolation or the value of training on a particular encounter.

### Where time went

| Budget | Searches / switches | Simulated steps | Steps per search | Wall / CPU ms per search | Median / p95 wall ms | Steps per CPU-s | Steps/s | Searches/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard | 4,354 / 1,633 | 1,150,890 | 264.3 | 472.5 / 474.6 | 440 / 819 | 557 | 559 | 2.12 |
| Early | 4,347 / 1,548 | 891,777 | 205.1 | 365.5 / 367.1 | 334 / 776 | 559 | 561 | 2.74 |
| Act 2 | 4,366 / 1,954 | 985,670 | 225.8 | 401.6 / 403.2 | 353 / 787 | 560 | 562 | 2.49 |

The variants simulate fewer steps per search. Cost per step barely changed. Search CPU time fell by 22.65% [21.58, 23.74] and 15.04% [14.19, 15.90] respectively. Paired episode CPU time fell by 13.39% and 7.79%. CPU time sums Python and both host processes per worker. Search rates divide totals by summed search time across workers. An episode includes gameplay and searches after warming the hosts. Each search arm may reuse predictions from the checked policy prefix until an override. Comparing episode times between search arms is meaningful for this harness. Timing a standalone player or running alongside training would require a separate measurement.

All 12,288 games finished without a step limit, retry or clone failure on the corrected build. The only skip reason was remembered draw order, with 2,180 skipped opportunities for standard and early and 2,123 for Act 2. All three arms agreed on the first searched position and sampled baseline for the 2,197 seeds with a search. In games with identical choices, the final receipts matched. Each search arm occupied each slot 1,024 times. The policy always ran first.

### Reproduce and reopen

The two panels ran in 1,134.8 and 1,130.5 seconds on the same Ryzen 7 9800X3D, starting at 23:28:57 CET on 12 December. The lowest observed free disk, physical and commit space were 23.84, 12.73 and 27.76 GiB. The runner used eight below-normal workers, each with a game host and one search host, recycled every 12 seeds. No GPU or main-run change. All workers exited before the CPU release at 00:08:18 on 13 December.

The [evidence script](../../../scripts/archive/pimc/pimc_budget_evidence.py) validates receipt checksums, both designs, disjoint seeds and exact search order, then recomputes results. It checks first interventions separately from the registered screens. The tests use synthetic games. Recomputing the report requires the two local result folders.

```powershell
py -3.14 -I -B -m unittest discover -s scripts -p 'test_pimc_budget*.py'
$lab = 'artifacts/pimc-budget-v22016'
py -3.14 -I -B scripts/pimc_budget_evidence.py "$lab/firstticket" "$lab/secondticket"
```

Historical collection used the [teacher dependencies](pimc-teacher-fast18b.md#using-the-separate-teacher), its independent staged runtime, the local fast18b C# sources, the project .NET SDK and `artifacts/reg04-ema-v22016/selected-mid/v22016.npz`. The output package and binary hashes are workstation-specific. The one-time build and launch below document the completed reservation. The launcher refuses a released reservation or a different main pause. Do not change either to rerun this test.

```powershell
py -3.14 -I -B scripts/pimc_ticket_host.py
py -3.14 -I -B -u scripts/pimc_budget_panel.py both --workers 8 --suffix ticket --until 2026-12-13T01:11:00+01:00
```

Reopen the early-stop decision for a new independent panel if lower search cost matters. Retain the full budget on **both** Act 3 bosses in that comparison and measure the remaining savings and first-boss clear rate. For Act 2 require tighter paired win bounds before use. For playing strength, first test whether overriding a policy choice on a small estimated advantage adds value on unseen worlds. The trial does not change standard PIMC, the offline teacher, training rewards or the live runtime.

## Decision before collection

Compare independent changes to the ordinary sampled PIMC budget. A cheaper search may change actions. Protect playing strength and retain standard search on inconclusive results. Leave main, the default search and the [overnight check](../perf-legacy/perf04.md) untouched.

- **Control.** Freeze [ordinary PPO A v22016 EMA](../schema13/schema13-ema-v22016.md), the strongest intermediate snapshot in that study. Use seeded Silent A10, gamma 1, committed upgrades, one CPU search lane per worker and the private [fast18b copy](pimc-teacher-fast18b.md) with its own native cache, body cache and direct replies. Leave row references unset. Run a sampled policy game without search and three complete search games per seed. All use the same initial policy draws, checked common prefixes, root rules and world salts. Rotate all six search orders equally. Preserve the baseline 4 × 2, 2 × 4 schedule and close-result extensions unless specified.
- **Early.** Outside the final boss, stop when every remaining alternative is at most 0.001 above the policy action on each of at least two shared worlds. Keep the final boss unchanged. The earlier v19374 panel stopped after 651 of 1,536 matched triplets. Do not inspect partial differences or mix those games into this study.
- **Act 2.** On qualifying Act 2 elites and bosses alone use 8 × 1, 4 × 1, 2 × 2 and zero close gap. Keep both Act 3 bosses unchanged. The [516-game experiment](../schema13/schema13-throughput-v19142.md#whole-game-budget-comparison) also changed the first Act 3 boss. Its Act 2 searches accounted for a potential 9.65% saving in aggregate search time. The resulting hybrid has no prior complete-game result.

Use the first 1,536 fresh indices from 6,710,000. Run a second 1,536 from 6,720,000 if the time and space budget permits, independent of any outcome. Analyze only complete panels. Report each separately and pool when both finish. Exclude short plumbing checks on separate seeds. The limits are the isolated CPU reservation from 23:20 CET on 12 December to 01:15 on 13 December 2026, at most eight below-normal workers, no GPU, at least 23.3 GiB free disk, 6 GiB free physical and commit memory. Recycle hosts to bound temporary logs. Stop on changed pins, unmatched prefixes after bounded whole-seed retries, invalid results, clone failure or inadequate resources. Save complete seeds and require exact manifests for resume.

Compare wins on paired seeds including step limits as losses. Report switches, skips, retries, stage outcomes, actual search cost, CPU and wall time. Use 8,192 paired bootstrap resamples and show conservative win bounds separately. Require a paired lower 95% win endpoint above −0.5 percentage point, search time per search down at least 15% for early or 8% for Act 2 with a 95% interval excluding zero, and no significant full episode slowdown. The Act 2 rule applies to fewer searches, so its threshold is below the earlier 9.65% estimate. Show the common 15% screen too. Treat retries, extra caps, adverse stage intervals or disagreement between panels as reasons to review. These screens cannot authorize deployment.

## Private restore correction before restarting the trial

The initial panel stopped after 64 completed seeds at index 6,710,080. Two independent replays reproduced a player mismatch at the Act 2 elite on floor 11, step 379. The public counter on Wongo's Mystery Ticket showed two remaining combats. Loading the save preserved three completed combats but reset the separate public variable `RemainingCombats` from two to five. A plain load and the one map action isolated this single difference. The unmodified clone accepted the resulting reconstructed observation. No failing search contributed a game.

The [private host builder](../../../scripts/archive/pimc/pimc_ticket_host.py) copies the original map variable into the ordered relic metadata and restores that exact value before replay. The full public observation, memory and legal action checks remain enabled. The original root `1888b8fa5f079ea9af410a930898643a8ed0b14c86dbc8620e45107cff45c7fd` passed in all three search arms on the corrected host. This build is confined to this trial. Existing services and the earlier teacher retain their own binaries.

Restart the [collector](../../../scripts/archive/pimc/pimc_budget_panel.py) from scratch on the corrected host with identical arms and seeds. Preserve the stopped directory. Do not combine any pre-correction rows. The [seed runner](../../../scripts/archive/pimc/pimc_budget_seed.py) rotates all three [search budgets](../../../scripts/archive/pimc/pimc_budget_variants.py) and checks process identity. The [report](../../../scripts/archive/pimc/pimc_budget_report.py) verifies the panel and its receipts.
