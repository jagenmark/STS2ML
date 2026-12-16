# PIMC-02 to PIMC-04 · Which combat decisions survive independent play?

## Decision on 13 December 2026

**Keep the standard reference.** Independent confirmation rejected many interventions without improving the primary outcome. From Act 3 the two methods each won 1,497 of 4,096 continuations. The new rule gained 36 and lost 36, a difference of 0.000 percentage points [−0.317, +0.317]. It changed 33 of 128 decisions. The first and second panels differed by +0.146 and −0.146 points respectively. Act 2 survival moved +0.146 [−0.269, +0.586]. Neither result supports changing the teacher or player.

The [aggregate evidence](../../evidence/pimc-quality-v22016.json) covers all 256 positions. All 18,464 distinct plan continuations finished, totaling 856,748 game decisions. These are repeated conditional trials. The 8,192 bootstrap draws resample **game positions** within the eight stage and source strata. The table shows percentage point changes from standard search. The win metric includes both bosses when starting from the first one.

| Opening decision | Act 2 changes from sampled / 128 | Survival difference | Act 3 changes from sampled / 128 | Run win difference |
|---|---:|---:|---:|---:|
| Sampled | 0 | −0.854 [−1.855, −0.024] | 0 | −0.317 [−0.903, +0.171] |
| Policy favorite | 55 | −0.732 [−1.636, +0.049] | 45 | −0.537 [−1.074, −0.049] |
| Standard search | 45 | 0 | 48 | 0 |
| Confirm on separate worlds | 28 | +0.146 [−0.269, +0.586] | 22 | 0.000 [−0.317, +0.317] |
| Confirm at four turns | 19 | −0.049 [−0.659, +0.513] | 15 | −0.098 [−0.562, +0.293] |
| Deepen for double boss or potion | 27 | +0.171 [−0.244, +0.610] | 15 | −0.098 [−0.562, +0.293] |
| Win prediction at two turns | 16 | +0.098 [−0.342, +0.562] | 22 | −0.049 [−0.366, +0.244] |
| Separate terminal check in Act 3 | 28 | +0.146 [−0.269, +0.586] | 2 | −0.098 [−0.562, +0.293] |

The later [conditional sequence pilot](#conditional-plan-results) found 213 positions with a possible two-card plan. Only 10 confirmed on new worlds, below the required 13. The [independent replay](#what-the-independent-replay-established) did not reproduce the earlier routing discrepancy. That full-game comparison remains closed and incomplete.

### What limited the decisions

- **Noisy proposals.** Of 256 proposals, 102 passed the pilot, 27 of those reversed or tied on new worlds and 25 more missed the margin. For the 55 Act 3 proposals passing the pilot, the mean reward advantage fell from 0.1158 to 0.0391. In Act 2 it fell from 0.0810 to 0.0338. Standard halving can keep two challengers plus the baseline. Its final challenger differed from the pilot winner 27 times, including seven switches. The locked comparison changes both selection and the acceptance rule.
- **Win forecasts.** In 79 of 128 Act 3 positions the proposal and sampled action had equal win counts over 32 worlds. Among the 49 remaining pairs the direction agreed with the two-turn critic 28 times, four-turn critic 25 times with eight ties and win head 31 times. In the 40–60% win forecast bin, 22 plan averages predicted 50.4% versus 67.3% observed. Forecasts use greedy leaves and sampled evaluation uses a different continuation policy. Small correlated bins cannot establish calibration or a ranking advantage.
- **Outcome scarcity.** After a positive pilot, eight independent terminal pairs with a one-standard-error deduction confirmed only two Act 3 moves. This cost 53,003 simulated decisions in 880 additional continuations. A zero net outcome at that budget says little about small differences. The standard search used 6,324 rollouts. Testing every pilot and its fixed pair used 2,028 and 2,048 respectively, before auxiliary forecasts and independent evaluation. These are counts of work, with no speed comparison.
- **Sequences.** The private certificate only admitted two complete same-turn leaves at one position. Neither passed. Retaining the locked action everywhere says nothing about the potential of wider, observation-dependent sequences. Investigate which public effects could safely extend coverage before increasing beam width.
- **Action type.** Of 48 standard Act 3 overrides, 29 moved away from the policy favorite and six moved to it. The respective differences from sampling were +0.647 and −0.521 points with both intervals crossing zero. Only six immediately spent a potion in place of another action. No potion rule follows from these counts. On all Act 2 roots the new confirmation changed HP by +0.146 and explicit potion use by +0.006 per fight against standard. Death counts as zero HP. Automatic potion consumption is outside the explicit action count.
- **Where to spend a search.** Against sampling, standard gained 65 and lost 28 survivals at the Act 2 boss (+1.807 points [0.293, 3.564]), versus 17 and 19 at elites (−0.098 [−0.879, +0.635]). There were 64 positions in each stratum. The earlier encounter and reaching the later one depend on play. These subgroup estimates motivate a separate fresh-game comparison. They cannot establish that routing will improve wins.

### Reproduce the diagnostic

Use the local PIMC-01 inputs, including both complete audited panels, v22016 EMA and its private ticket build. The [collector](../../../scripts/archive/pimc/pimc_quality.py) checks the source, runtime, model, observation, memory, ordered actions and policy outputs. The [scorer](../../../scripts/archive/pimc/pimc_quality_eval.py) verifies the pilot and confirmation deltas against native search to 1e-6. Its win score uses auxiliary logit 5, with a maximum shared-critic reconstruction error of 0.00000573. Standard and diagnostic worlds have separate counters. The scorer pairs the public policy's sampling stream by decision ordinal. No further search runs during the scored continuations. Up to 48 decisions bound each short forecast. The win margin is 0.00125, the reward margin 0.005. The card line checks up to three nonbaseline starts and two certified continuations per start. Fallback is the independently confirmed choice.

The [report](../../../scripts/archive/pimc/pimc_quality_report.py) verifies both capture and score manifests and hashes against local files in `artifacts/pimc-quality-v22016`. The [cold check](../../../scripts/archive/pimc/pimc_quality_recheck.py) ran the first case per stage with alternating source panels in a fresh host each, verified every search round and repeated **352/352** outcomes exactly in reverse world and action order. Its initial validator compared sorted integer keys to sorted text keys. Parsing the integer-keyed object to JSON before comparison fixed ordering for actions with two digits, without changing any result.

```powershell
py -3.14 -I -B scripts/test_pimc_quality.py -q
py -3.14 -I -B scripts/pimc_quality_report.py
```

Historical collection used `py -3.14 -I -B scripts/pimc_quality.py capture --workers 1 --take 4`, followed by capture with three workers and score with three workers. The [cold check](../../../scripts/archive/pimc/pimc_quality_recheck.py) also requires the reserved slot. These launchers fail closed on a different pause or an expired reservation. No need to remove a release marker or restart training.

## PIMC-03 allocation check

**Decision before new games.** Test the Act 2 observation on two fresh panels of 896 games, indices 6,740,000–6,740,895 and 6,750,000–6,750,895. Freeze the same v22016 EMA, sampled policy, ordinary search and private ticket host. Change only eligible rooms from bosses and elites to bosses. Protect both Act 3 searches under the existing budget. Run the sampled policy without search as a second reference. Pair all arms by original seed, validate the prefix before a switch and alternate search order. Use full-game A10 wins against standard search as the primary endpoint. Record Act 2 clearance, first disagreements, search counts and comparison to the policy as secondary. No timing comparisons.

The candidate warrants independent replication if the pooled paired 95% interval on wins excludes zero in its favor, with no negative point effect in either panel and no clear Act 2 clearance regression. Use 8,192 paired bootstrap resamples stratified by panel and an exact paired sign test. Exclude no seed from a complete result. Abort on mismatched identity or a dropped search. Hold on step limits, incomplete panels or inconclusive evidence. Keep all defaults unchanged. This check uses the remainder of the same PIMC-02 reservation with GA finished, up to six below-normal CPU workers, the same resource guards and no extension.

**Collection check.** The initial validator treated the count of skipped elite opportunities as a game outcome. On seed 6,750,016 the standard arm skipped two elite opportunities because the order of upcoming draws was known. The candidate could only search bosses. Exact search records and terminal receipts matched. A private replay confirmed this was the only difference. The revised check still requires identical decisions and receipts without an elite search, allows extra remembered-order skips in the standard arm and rejects all other skip reasons. The first 33 completed triples and diagnostic replay are excluded. The [collector](../../../scripts/archive/pimc/pimc_boss_panel.py) restarted from the first planned seed in a fresh directory.

### Interrupted before intervention

**Hold the routing comparison.** The collector stopped at the first public prefix error after 1,374 of 1,792 complete triples. The sampled player and a search arm disagreed on seed `TIME1129_EVAL_6750664` at decision 482, before an override. The paired check rejects an exhausted reference prefix, a different observation digest or a different sampled action. The original exception cannot distinguish those causes. The seed was the tenth in its host block. No replacement game, hidden retry, or extra sequence experiment entered this run.

The [descriptive audit](../../evidence/pimc-boss-interrupted-v22016.json) checks the source hashes, seed identity and receipt integrity. For a balanced view of the interruption it takes full four-seed blocks before the first missing receipt, preserving both panels and both arm orders. That rule was defined after the failure. It yields 1,328 matched seeds, through 6,740,663 and 6,750,663. The partial evidence cannot pass the original screen. Game order, asynchronous completion and the stopping event can affect which seeds are available.

| Arm on the balanced prefix | Wins | Act 2 clears | Act 3 boss reached | First Act 3 boss cleared | Searches | Switches |
|---|---:|---:|---:|---:|---:|---:|
| Sampled without search | 153 | 702 | 582 | 365 | 0 | 0 |
| Standard PIMC | 161 | 693 | 581 | 371 | 1,863 | 667 |
| Bosses only | 156 | 707 | 580 | 361 | 1,728 | 627 |

Nominal differences are percentage points, first arm minus second. The paired intervals use 8,192 game resamples within each panel. Conservative intervals bound gained and lost outcomes separately. Neither interval accounts for the interruption. The exact two-sided sign test conditions on the discordant pairs.

| Partial contrast | Gained / lost | Difference [95%] | Conservative interval | Exact p |
|---|---:|---:|---:|---:|
| Bosses only vs standard, wins | 23 / 28 | −0.377 [−1.431, +0.678] | [−2.146, +1.397] | 0.576 |
| Bosses only vs standard, Act 2 clears | 28 / 14 | +1.054 [+0.075, +2.033] | [−0.551, +2.648] | 0.044 |
| Standard vs sampled, wins | 33 / 25 | +0.602 [−0.527, +1.732] | [−1.278, +2.477] | 0.358 |
| Bosses only vs sampled, wins | 28 / 25 | +0.226 [−0.828, +1.280] | [−1.580, +2.029] | 0.784 |

Restricting search to bosses moved the Act 2 boss search count from 151 to 804. In the balanced subset this produced 14 more Act 2 clears but five fewer wins, with no reliable win difference. The first different action was a standard elite override in 249 games and a new Act 2 boss override in 137. The remaining 942 games had the same interventions. These counts include later play. One bosses-only game reached the 3,000-decision cap at Act 3 floor 12, seed 6,740,558. It counts as a loss. Its last recorded search had switched the opening at step 434 in the Act 2 boss room. The receipt cannot identify the cause of the cap.

Across all 1,374 completed triples, switching from standard to bosses only gained 24 wins and lost 28. With 418 missing pairs the arithmetic bounds for the planned win difference are [−23.549, +23.103]. These worst-case bounds leave the direction unresolved. The completed 256-position PIMC-02 screen uses a different set of seeds and remains valid.

The [strict report](../../../scripts/archive/pimc/pimc_boss_report.py) refuses an interrupted panel. The separate [interruption report](../../../scripts/archive/pimc/pimc_boss_interrupted.py) reads only the original receipts in `artifacts/pimc-boss-v22016-b`, the excluded validation rows in `artifacts/pimc-boss-v22016` and the diagnostic record in `artifacts/pimc-boss-v22016-audit`. All 33 early triples and the diagnostic record matched their fresh replay exactly after excluding the manifest ID. The final audit counts each completed seed once. The historical collection used six below-normal CPU workers. All workers, engines and temporary directories were gone at 01:00:06 CET. The main pause, release marker, GPU and overnight handoff were untouched.

```powershell
py -3.14 -I -B scripts/test_pimc_boss_panel.py -q
py -3.14 -I -B scripts/test_pimc_boss_interrupted.py -q
py -3.14 -I -B scripts/pimc_boss_interrupted.py
```

### Reopen on a matching prefix

A [single-seed tracer](../../../scripts/archive/pimc/pimc_boss_repro.py) records the first mismatched signature, public fields, action probabilities, memory and recent commands around step 482 while preserving the original comparison. Synthetic tests cover digest and action differences, missing public fields, restoring the original hooks, and reconstructing the order of the preceding nine seeds. No native reproduction ran in that slot. After REG-08 the volume had 23.36 GiB free, below the 23.59 GiB launch guard. No search job was left pending.

In a newly coordinated private CPU window, use the same local game files, frozen model, verified sources and a manual main pause. With the new reservation end including its UTC offset in `$end`, run `py -3.14 -I -B scripts/pimc_boss_repro.py --until "$end" --warm`. The process checks an idle machine, reserves one minute for exit, uses one below-normal worker and writes separate timestamped records under `artifacts/pimc-boss-v22016-prefix`. The cold attempt runs first. The warm attempt reconstructs the nine preceding triples and requires each to match the original receipts before checking the target. An observation difference, a sampling difference and an exhausted prefix require different fixes. Preserve the original failure and diagnose before restarting a new complete comparison. Never splice a successful retry into this partial panel. Separately, retain the terminal action history when investigating the capped game.

## PIMC-04 conditional card sequence pilot

**Original deferral for REG-08.** The reserved CPU time after PIMC-03 was reassigned before this pilot ran. At that point there was no PIMC-04 engine result. The [conditional policy](../../../scripts/archive/pimc/pimc_public_sequence.py), [private runner](../../../scripts/archive/pimc/pimc_sequence_panel.py) and [report](../../../scripts/archive/pimc/pimc_sequence_report.py) are separate from the teacher and training sources. The initial eight [synthetic tests](../../../scripts/archive/pimc/test_pimc_public_sequence.py) checked public matching, fallback, fresh streams, freezing before confirmation, malformed records and admission. They do not establish native integration or playing strength.

**Earlier launch prerequisites, superseded by the follow-up below.** The runner refuses the original window. The original runner required a completed PIMC-03 panel and headroom for six workers. The new verifier accepts the audited interruption as a closed collection and checks the complete PIMC-02 inputs independently. The manual command is `py -3.14 -I -B scripts/pimc_sequence_panel.py --until "$end"` where `$end` is the agreed ISO 8601 end with UTC offset. It does not book time. The runner reserves three minutes for exit and applies the same admission thresholds relative to the work cutoff, requiring more than 390, 210 or 140 seconds respectively. It writes a new `artifacts/pimc-sequence-v22016` directory and never overwrites an earlier one. Audit completed output with `py -3.14 -I -B scripts/pimc_sequence_report.py`. Check the first real public match and fallback against independent replay before using the results.

### Separate follow-up on 13 December 2026

**Diagnostic goal.** Keep the interrupted PIMC-03 comparison closed to new rows. In a coordinated CPU window, replay seed 6750664 on a cold host and again after the original nine triples on one host. Every preceding triple must reproduce the archived record. Preserve the original pairing check, including the sampled action and terminal marker. Distinguish an exhausted reference, a different observation digest and a different action at a matching observation. Log the visible differences at the affected decision. Compare the full game receipt and log the last actions for the capped game 6740558 separately. A clean replay cannot erase a previous failure or by itself clear the routing change.

**Sequence goal.** The 256 PIMC-02 positions and the two earlier PIMC-01 panels are complete. No position from PIMC-03 is needed. The [input verifier](../../../scripts/archive/pimc/pimc_private_inputs.py) checks for the exact audited interruption, the closed collection and the missing original row. It requires the archived model, host, actor, policy settings, sources, action order, memory and input hashes. PIMC-01 also inventoried training-only modules. Refuse to import those in the private job, record both protocol digests and every excluded file difference, and reject any other change. A changed player, unexpected host, altered capture or failed replay check ends the test.

Keep the original proposal, confirmation, endpoints and decision thresholds below. Distinguish an applicable second action from one that actually changes the matched sample. At every unchanged second action require the same outcome as the opening-only control. For the first applied world of each accepted plan, independently replay both actions with the fixed-plan evaluator. Then change one bit of the expected public key and require exactly the sampled second action and the opening-only result. Keep these diagnostic steps out of the scored worlds. Treat a missing natural fallback separately from this forced mismatch.

**Permissions and limits.** A single read of the final six supervisor samples at the start of the 02:00–02:10 CET window decided eligibility for the prefix diagnostic on 13 December. No background watcher. Require six consecutive samples from the same 24-host segment, each with at least 8.25 GiB of physical and commit headroom. The latest sample must be under six seconds old. The [live guard](../../../scripts/archive/pimc/pimc_repro_guard.py) also checks the explicit supervisor, its identity and engine PIDs, startup lock and pause state. Stop the diagnostic if physical or commit headroom drops below 7.45 GiB, disk space below 17.8 GiB or its temporary host logs reach 64 MiB. Keep a minute for exit. Headroom and log checks are sampled. A failed gate defers the run. Only the single prefix reproduction was eligible, with one BelowNormal worker and two private hosts. Never alter main, its STOP or GPU work. An earlier slot confers no permission for another one.

**Verification.** Eleven diagnostic tests, ten sequence tests and six panel tests passed without an engine. They include rejection before model setup and stopping on resource or supervisor changes. Run `py -3.14 -I -B scripts/test_pimc_public_sequence.py -q` and the two test commands under the interrupted comparison above. Use `py -3.14 -I -B scripts/pimc_private_inputs.py` for the file inventory alone. The file inventory check matched both historical protocols for all 214 common player and support files outside the seven excluded training modules. The latter comprise six revised files and a new critic helper. The inventory SHA-256 was `30757e74b0d200d0740ed44f5973e9fc348d4558af6c96b7ae4c2441c4baf4a4`. This was a source check. A native launch must additionally verify the runtime, player, live bindings and replay.

**Window outcome.** At 02:00:07 CET on 13 December 2026 the single eligibility check returned `defer`. The six consecutive free physical samples were 6.391, 5.924, 6.315, 6.352, 6.348 and 6.213 GiB. Free commit ranged from 12.436 to 13.443 GiB. All six physical readings missed the 8.25 GiB requirement. The script returned before opening the player or starting an engine. No prefix, cap or sequence game ran. The failure at step 482 remains unexplained. No timing or strength result was collected. No retry, automation or memory watcher is running.

**Future paused runs.** Use a separately agreed manual pause, idle engines, 23.59 GiB free disk and 7.45 GiB available RAM and commit. Run the above prefix command with `--cap` to include the separate cap trace. For a sequence reservation, use `py -3.14 -I -B scripts/pimc_sequence_panel.py --until "$end" --workers 1` with the agreed end including UTC offset. One worker is the default. Increase only within the assigned CPU allocation, up to six. Keep the three-minute exit margin and original sample size rule. Audit a completed private run with `py -3.14 -I -B scripts/pimc_sequence_report.py`. The short prefix reservation excluded all sequence collection.

### Single worker beside training

On 13 December the user approved a narrower physical RAM margin for a single BelowNormal CPU worker with at most two private engines. The 02:20–02:43 CET reservation starts with the frozen prefix diagnostic. The hourly monitor has priority. Release before EMA evaluation. A later reservation through 03:20 requires a completed evaluation and six fresh healthy readings in the restarted full-speed segment. There is no automatic retry. Leave the live player, services, GPU and all training limits unchanged.

**Admission.** Require the last six consecutive readings of the current segment to have at least 5.5 GiB physical and 8.25 GiB commit headroom. Recheck at host startup. Stop the private worker under 4.5 GiB physical, 7.45 GiB commit or 17.8 GiB disk, at 64 MiB combined host logs, on main handoff, supervisor or host turnover, another engine job, game use or a stop request. These are separate resource measures. Record the sampled peak of summed private bytes for the Python worker and two child hosts, summed working sets (may double-count shared pages), log sizes and minimum headroom. These samples can miss brief peaks.

**Reproduction.** Use `py -3.14 -I -B -u scripts/pimc_boss_repro.py --live-pid $supervisor --until "$end" --warm` in a coordinated window of at most ten minutes, with a timezone-aware end and an extra minute reserved for shutdown. To investigate the separate capped seed replace `--warm` with `--cap-only` in a fresh slot after the prefix check. Preserve all earlier files. A clean cold and warm reproduction including the nine preceding triples permits checking the independent PIMC-02 positions within the assigned window. It does not repair the missing PIMC-03 comparison or establish a cause. Any actual disagreement must be isolated before proceeding. No throughput inference or default change.

### Matched prefix and independent pilot

The 02:20 prefix test passed the narrower admission check. The first attempt stopped while loading the worker at 5.3612 GiB free before opening any engine. A fresh admission passed. The second attempt matched cold and after all nine preceding triples. The public frame at decision 482 matched across all six plays. It was an Act 3 floor 4 shop card selection. The original unexplained interruption still bars a routing conclusion. A separate exact replay of 6740558 reproduced the step cap with Spectral Knight at one HP and no attack cards left. Neither replay supplies additional outcomes for PIMC-03.

The independent PIMC-04 pilot was authorized in blocks of eight with one BelowNormal worker and the same resource limits. Recheck all six supervisor readings before each block. Pin the completed diagnostic, check the timing window separately, retain the original sample-size rule and stop before the hourly monitor. No game from PIMC-03 enters the sample. With a verified supervisor and the previously agreed end time, use `py -3.14 -I -B -u scripts/pimc_sequence_panel.py --live-pid $supervisor --until "$end" --replay 20261213-022022-588367`. After a resource deferral, only a new admission with `--resume` and matching inputs can continue the exact same root order. Refuse a gap, changed source, partial file, explicit stop or active session. Failed checks are never scored. Keep the original thresholds, held-out worlds and adoption rule.

#### What the independent replay established

The [reproduction record](../../evidence/pimc-replay-v22016.json) includes the private directory IDs, source checks and public signatures. The three arms played without an intervention on 6750664 in both attempts. The full triple hashes matched cold and warm. In all six traces the same public frame appeared at step 482. The shop required a card selection with 36 legal actions. The player had Energy Potion and Cure All. A [historical shop entry](../schema13/row-transport-v21161.md#why-the-joint-run-diverged) varied in two potion discard fields. This is a plausible check if the mismatch returns. The interrupted run lacks the original frame, so this explanation is unproven. Continue to hash the entire observation and compare the return to the shop. Preserve the 1,374 original triples separately.

On 6740558 the new triple reproduced the archived checksum including the single 3,000-decision cap. All last 300 decisions occurred in combat on Act 3 floor 12. The player had 45 HP and Spectral Knight had one HP at both turns 486 and 566. Twenty cards were exhausted at the cap, leaving only Backflip and Dodge and Roll in the active piles. A potion action was legal. This supports a [combat stall](../schema13/schema13-combat-stall.md#losing-the-last-attack-against-spectral-knight), but does not prove that damage was impossible. This replay cannot attribute the cap to a particular choice within the fight. The last search switch in that arm was on the Act 2 boss at step 434.

The sampled peak private footprint was 375.06 MiB on the cold reproduction and 448.12 MiB across the cold and warm checks together. The capped replay peaked at 363.04 MiB. The smallest physical margin in the two invocations was 5.0202 GiB. Sampling covered the worker with two open engines. The 338 samples across cold and warm found a peak summed working set of 573.12 MiB. Private bytes and summed working sets describe different quantities. No measurement here estimates the impact on PPO throughput.

### Conditional plan results

**Keep standard PIMC.** The [frozen pilot](../../evidence/pimc-sequence-v22016.json) finished all 256 positions in 32 blocks. A pair could be compared at 213 positions (83.2%). Only 10 positions (3.91%) confirmed, short of the prespecified 5% minimum of 13. This closes PIMC-04 at the feasibility check. No full-game promotion or extension of the beam follows from this sample.

**Where proposals failed.** The two possible openings per position produced 667 candidate pairs. Of 512 openings, 64 were not card plays, 42 offered no usable alternative and 61 did not produce the same public continuation in both proposal worlds. The counts below refer to positions.

| Stage | Positions left | Exclusions at this step |
|---|---:|---|
| Frozen sample | 256 | None |
| At least one public two-card candidate | 213 | 43 without a candidate |
| Best two-world estimate at least 0.005 | 49 | 164 below threshold |
| Same follow-up available on four new worlds | 47 | 2 changed public responses |
| Four-world mean minus one standard error at least 0.005 | 10 | 24 nonpositive means, 1 small positive mean, 12 missed after the uncertainty deduction |

**Execution.** In all 320 held-out worlds the public response permitted the proposed follow-up. It changed 278 of the actual sampled second actions. The other 42 produced exactly the same outcome as the opening-only control. Four of the ten plans also changed the first action from standard. One fixed replay and one forced public-key mismatch passed for every plan. Each mismatch restored the sampled second action and the result of playing only the proposed opening. No natural execution mismatch occurred. These 20 diagnostic replays add no scored worlds. No scored continuation reached a cap.

**What did the second card add?** Each act contributed five confirmed positions with 32 paired worlds apiece. The middle column of outcomes uses only the proposed first card, then resumes sampled play. Standard also resumes sampled play after its opening. Each column includes the same 160 worlds per act. No search runs during the remaining play.

| Outcome on confirmed positions | Standard | Proposed opening only | Both cards | Gained / lost vs standard | Gained / lost vs opening only |
|---|---:|---:|---:|---:|---:|
| Act 2 fight survived | 159 | 156 | 157 | 1 / 3 | 1 / 0 |
| Act 3 game won | 85 | 87 | 88 | 9 / 6 | 8 / 7 |

The two-card plan added one net success in each act over the same opening. For the prespecified comparison, all 128 sampled positions in each act have equal weight. Each of the 123 unconfirmed positions per act contributes zero difference by construction, with no simulated baseline win imputed. The table shows percentage point differences and paired 95% bootstrap intervals over 8,192 resamples of positions within panel and encounter. These are sparse, conditional estimates on known positions. The 32 worlds per plan are repeated measurements. They cannot establish a full-game win rate on new seeds.

| Plan effect per sampled position | Versus standard | Versus same opening |
|---|---:|---:|
| Act 2 survival | −0.049 [−0.146, 0.000] | +0.024 [0.000, +0.073] |
| Act 3 game win | +0.073 [−0.049, +0.244] | +0.024 [−0.195, +0.244] |

**Sensitivity to individual decisions.** All three net Act 3 gains over standard disappear when omitting position 147 (Neutralize then Strike). Position 2 (Assassinate then Calculated Gamble) had the largest confirmed two-turn reward margin, +0.244 after the uncertainty deduction. It won 21 of 32 versus 24 with the same opening alone and 22 with standard. Position 208 (Blur then Precise Cut) accounts for the entire net Act 2 loss. Its 29 survivals beat the same opening alone by one, yet trailed standard by two. These examples were selected after scoring. They offer debugging cases only.

**Next decision.** A proposal can score well because of its opening. The confirmation forecast compares the whole plan to a greedy continuation of the standard opening. Actual play samples subsequent moves. Reopen only for a separately specified test that compares the proposed second card with sampled continuation after the **same first action**, on fresh paired worlds. Keep an independent comparison with standard to catch a bad opening. Check whether the ranking predicts incremental gains on untouched positions before expanding search. No threshold was tuned on the observed outcomes.

**Cost and audit.** The private worker made 1,045 opening probes, 2,136 short forecasts (22,723 steps), 768 distinct scored continuations (29,059 steps) and 811 additional verification steps. Equal first actions shared control trajectories. The 3,109 samples with both hosts present peaked at 346.40 MiB of summed private memory and 414.77 MiB of summed working sets. Minimum free disk, physical and commit headroom were 18.7359, 5.4417 and 8.9522 GiB respectively. The worker released both engines by 02:31 CET, before the hourly check. Training continued. No speed comparison was made.

The live command above used an end time of `2026-12-13T02:42:00+01:00` and reserved three minutes before that time. The completed directory is sealed. With the verified local inputs, run `py -3.14 -I -B scripts/pimc_sequence_report.py` to reproduce the evidence without starting an engine. The report checks all 256 receipts, the paired actions and the resource session. The source inventory still matched 214 files in both panels. Sixteen sequence tests, twelve diagnostic tests and six panel tests passed. The training code, teacher, service and production search settings are unchanged.

**Original plan before the slot was released**

PIMC-02 admitted a certified two-card line in only one position. The private host permits only unmodified Silent Strike and Defend with restricted combat listeners and nonlethal attacks. Test whether a conditional second move can increase coverage while preserving legal public play. This pilot uses the same v22016 positions with new world streams. It does not assess strength on unseen games.

After PIMC-03 releases all engines, use the same headroom, CPU and pre-handoff cutoff. Select the sample size once by the time remaining, without seeing any pilot outcome. If the reservation permits a start before 01:04:30 CET use all 256 positions. Otherwise take the first 128 before 01:07:30, the first 64 before 01:08:40, or defer. Each consecutive eight positions balance both panels and all four stages. Keep partial panels descriptive. No timing comparison, GPU, active code or scheduler change.

Compare the standard opening with a two-card plan. Consider the sampled opening and the original two-world challenger. For card openings with an identical public second decision across two fresh pilot worlds, test at most two high-probability card plays other than the normal greedy follow-up. Compare two-turn greedy rollouts on the same worlds. Freeze the best plan at or above 0.005, require the same public continuation and the paired mean improvement minus one standard error of at least 0.005 over four further worlds. No reselection. At execution commit to the first move only. Use the planned second move only if the public state, action order, policy input and memory still match. Otherwise resume sampled play immediately. Never look up a move by hidden world identity.

Evaluate each confirmed plan on 32 disjoint world pairs using sampled continuation, the same combat and double-boss endpoints and an additional control that plays the same opening without the prescribed second action. Equal plans share outcomes. Count an unchanged plan as zero difference without simulation. Record availability, confirmation, public matches on execution, explicit fallbacks and paired effects by stage. Shut down on mismatched inputs, incorrect application, or a guard violation.

Advance to independent validation only if at least 25% of positions permit a comparison, at least 5% confirm, at least 90% of prescribed follow-ups match, no clear adverse interval occurs on the two stage endpoints and all scored continuations finish. Otherwise retain the standard behavior. Even a pass establishes feasibility only.

## Decision before collection

Identify changes worth testing on complete, unseen A10 games. This is a private diagnostic with frozen weights. Keep the standard search, teacher, training and service configurations unchanged. The earlier [PIMC-01](pimc-budget-v22016.md) measured whole games and corrected Wongo's visible ticket variable on the private host.

**Sampling.** Use v22016 EMA and that same ticket build. In each of the two audited panels take 32 standard-search positions per stage, at most one per seed. Allocate Act 2 boss, Act 3 second boss, Act 3 first boss and Act 2 elite in that order. Order positions by a fixed digest within each stratum. Ignore outcomes and the chosen action when selecting. This deliberately balances four encounter types. It cannot estimate a population win rate. Check original menu order, policy sample, digest and standard search results during replay. Keep the first panel and second panel identifiable. Exclude debugging fixtures.

**Comparisons.** Recreate standard PIMC and its sampled baseline. Lock a challenger after the first two proposal worlds. Verify on four independent worlds with the teacher's 0.005 screen and a one-standard-error deduction. Compare this with an equally locked challenger using the auxiliary win output at two turns, a deeper four-turn check and a certified in-turn sequence where available. Also track the greedy action. Do not select contenders on the final evaluation worlds. Assess which stages, policy disagreements and resource decisions merit additional search. Record proposal and verification work independently of held-out play. This is a quality trial, with no speed comparison.

**Outcomes.** Pair all distinct chosen actions or plans on 32 fresh worlds per position. Share the sampled continuation stream within a world and never expose hidden state to the actor. Play to the end of the fight. In Act 3 follow through the second boss to the end of the run. Count survival, HP remaining with zero on death, potions spent and final wins. Report action changes and uncertainty by resampling original positions within each stratum. Worlds are repeated measurements of one position. Treat capped or unresolved continuations separately. Report partial panels as such and draw no adoption conclusion from them.

**Screen.** The primary comparison is separate confirmation versus standard search on Act 3 run wins. A positive paired 95% lower limit with no adverse survival interval in Act 2 merits a fresh complete-game trial. Examine the other variants as exploratory. For inconclusive evidence retain standard settings. Look for decision errors on independent worlds and distinguish disagreement with the sampled action from disagreement with the policy favorite.

**Resources.** Use one below-normal CPU worker initially, up to three during the independent GA screen and up to six after that job exits. Keep more than 23.5 GiB free disk and 7 GiB physical and commit headroom. Pause before consuming either margin. No GPU. Stop new work with time to exit by 01:14 CET on 13 December 2026. Preserve the existing release marker, frozen code and scheduled handoff. Fail closed on changed bindings or unmatched roots. Use atomic local files and matching manifests for resume.
