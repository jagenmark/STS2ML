# CROSS-01 · Schema 15 greedy crossover at v512

[Results and encounter tables](results.md)

## Design

The [runner](../../../scripts/schema15_crossover.py) uses the 192 ordered S15 Block 1 seeds from the milestone evaluation, six CPU workers and the same BF16 native inference and greedy argmax. The first character selects macro and the second selects combat. 0 denotes the distilled v0 raw actor, R the v512 raw actor and E the v512 EMA. Every projected decision in every act is dispatched by its Schema 15 macro flag, including single-option decisions. The selected complete actor processes the public input through its own encoder and heads. History and route features follow the game actually played. No switches depend on act, outcome or encounter.

Controls run first. The original v0 screen stores only per-seed win flags. For RR and EE the runner requires exact equality on every field in the archived per-seed milestone rows. The two routing counts must sum to game length. The milestone rule scores a 3,000-step cap as a non-win. Caps are excluded from deaths and retained in all win comparisons. The [report](../../../scripts/schema15_crossover_report.py) checks parity again, verifies each surviving full checkpoint against its own SHA-256 metadata, and computes results from complete seed blocks. The v0 and v512 full checkpoint hashes are respectively 87a3df859ef514e68c3bd96fd22bf7032cfd48769d6ca94c0c6c5e0953c93651 and cf23a804c385736800f477c867f69af63ba56707824b6b33a6d5c04492f510a5.

## Reading the evidence

- [Seed outcomes](outcomes.csv) give all seven paired wins. [All 21 comparisons](paired.csv) use arm minus reference, gains for arm-only wins and losses for reference-only wins. The two-sided exact sign test conditions on discordances.
- [Factorial effects](effects.csv) use percentage points. For one version let B be 00, M the macro-only replacement, C the combat-only replacement and F the full replacement. Macro averages M − B and F − C. Combat averages C − B and F − M. Interaction is F − M − C + B. These are total policy effects including changes in future visited states. Main effects sum to F − B. Interaction is a difference of differences and is not added again.
- All 95% intervals are pointwise percentiles of 50,000 paired seed bootstraps using NumPy default_rng(15192). Raw and EMA share v0 and the same panel. Results are exploratory on reused seeds, with no multiple-comparison adjustment.
- [Summary](summary.csv) gives counts and percentages. Act conversions condition on entering each act. Entry means use the first observed state of each reached act, before subsequent decisions, including HP, mean HP percentage, max HP, gold, deck size, upgraded cards, relics and potions. Survivor populations differ by arm.
- Elite counts use actual first observed fights by act, floor and room, including forced routes. Smith and heal percentages use all multi-option rest decisions and explicit selected option IDs. Other options can occur. The summary also gives smith among smith and heal alone. Skip rates count explicit card reward skips over multi-option card reward decisions, including alternative choices in the denominator. The original milestone heuristics are retained separately for parity only.
- [Encounter table](encounters.csv) includes exposures and deaths by act and room. Act 3 boss positions are separate. Boss IDs use the first or second boss from context. Other fights use the opening public monster roster where opaque encounter IDs are unavailable. Different variants with identical rosters can pool. Death is assigned from the terminal action location and opening lineup, so summons and defeated enemies do not change the label. Encounter rates depend on routing and survival.

## Independent incident review

The local supervisor log and segment journal document three exits from publication v512 on 2026-12-22 CET. Free figures below are RAM, commit and disk in GiB.

| Attempt | Start–exit | Evidence |
|---|---|---|
| 1 | 08:39:45–09:12:38 | Preflight passed with 16.70 GiB disk. The operating monitor recorded 10.14 / 18.02 / 14.984 and 5.85 GiB private. Only disk breached its floor. Segment s1797925196933104000 logged 51 updates with zero nonfinite counts, ending at unpublished generation 563. |
| 2 | 09:13:38–09:23:39 | The 600-second preflight timed out at 17.44 / 34.84 / 14.613. No learner updates. |
| 3 | 09:24:39–09:34:40 | The same gate timed out at 17.44 / 34.87 / 14.610. No learner updates. The supervisor stopped after three exits without publication. |

The [monitor](../../../experiments/silent_online/public_ppo/schema15/overlap_runner.py) requires 4 / 7.5 / 15 in operation, private memory below 7.5 GiB and four consecutive 15 / 26 / 15 samples for restart. The [entry point](../../../experiments/silent_online/public_ppo/schema15/s15_main.py) calls the gate before running the learner. The [supervisor](../../../scripts/schema15_live_supervisor.py) retried even though launch disk readings were already below 15 GiB. Free-space sampling cannot attribute all disk use to specific writers. No recovery, checkpoint promotion, training or storage cleanup was performed by CROSS-01.

## Validation and sensitivity

All 576 control games matched. The seven arms produced 1,344 scored games. The evaluator's extra cap rejection interrupted collection at 0R seed S15_BLOCK1_0000118. After aligning that check with the milestone scoring rule, the same seed reproduced the cap at 3,000 decisions. Its last 32 actions were card plays on turn 7 against the Act 3 Knights on floor 12, with 93/102 HP remaining. No other seed capped. Even scoring it as a win would change 0R by only +0.52 pp, the raw macro estimate by −0.26 pp, raw combat by +0.26 pp and interaction by −0.52 pp. All actual deaths were attributed. The original smoke-test output was isolated before the scored run because its location fields did not use nested room context.
