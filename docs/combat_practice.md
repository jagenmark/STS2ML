# RL-01 · Dedicated combat practice

This record covers earlier practice experiments and restore incidents. For Schema 15, [verify the current allocation](windows-workstation.md#inspect-an-existing-run) and check the [curriculum](../experiments/silent_online/public_ppo/schema15/kickstart.py).

2026-12-15 · At v12224, all six active practice lanes contained v1 snapshots. Loading under the new shop rules failed at the final comparison in lane 0. Active practice replays directly from a verified opening, bypassing Lane.restore. Both paths now validate the same snapshot structure and version. Practice restores the saved version before replaying any policy choice. Index, prefix, bridge, full snapshot and collector menu checks still apply. New fights use v2. Never edit a stored digest or convert the boundary during recovery.

2026-12-15 · After the v10587 failure, the second practice boss accepts a pending card reward only on the verified victory path (3c4c3af). Full-speed recovery from v10560 passed v10589.

## Silent mix at v6528

Schema 14 uses six practice lanes out of 24. A lane completes any active episode first. The target percentages below are probabilities per new practice draw. The decision share also depends on fight length. A paired fight counts as one start. Compare against the [Silent reference](alphadefect-comparison.md#silent-practice-sampling).

- Boss targets are 6%, 12% and 34% by act. A quarter of early boss draws request generated loadouts. When the requested boss pool runs out, generate a fresh loadout for that act if a suitable map survives. In Act 3 take a direct second boss 30% of the time when available. Otherwise start a pair, skip any card reward and cross the single boss edge. Keep resources, powers as resolved by the game and actual RNG. The first boss pays no intermediate reward. Victory pays 1.5, loss pays -1 plus 0.25 times completed bosses plus the same coefficient times damage fraction on the current boss. A step cap pays -1. Existing starts and direct second bosses keep single-fight scoring.
- Saved non-boss targets are 8%, 15% and 10% by act, with conditional elite probabilities 50%, 72.9% and 40%. Fall back to the other room in that act, then Act 2, then a generated loadout. Keep the existing uncertainty and HP weights within groups.
- Another 15% of draws request generated non-boss loadouts with 40/40/20 act weights and 40% elites. Map templates preserve enemy context, max HP, route and RNG. Replace deck, relics, potions and current HP. Use 50–100% HP, remove up to 1/2/3 basics and add 5–9/11–16/17–23 class cards. These are local approximations. Repeated maps can still correlate outcomes. No eligible template means no generated draw for that slot.

The pinned catalogue uses v0.114 Silent card and shared plus Silent potion and relic pools, filtered against the project IDs and rarity groups. Exclude multiplayer-only cards. There are 80 cards, 45 potions and 122 relics. Generated draws leave original ticket use counts unchanged. Keep one valid map per category beyond normal expiry. Preserve the private save recipe in active practice checkpoints. The original v1 bank can migrate forward. A v2 checkpoint requires v2. The independent pre-switch copy is listed in AGENTS.md.

Verification included 108 generated openings with public encoding and up to four actions each. An engineered high-HP deck crossed a real Act 3 pair, replayed across the transition and won with reward 1.5. The first main attempt exposed an illegal edge after replacing Winged Boots. Exclude these templates from generation while retaining ordinary replay. The first attempt produced no update. A previous temporary host overlapped the v6528 recycle, triggering a watcher conflict. Keep private engine tests clear of process turnover.

Read practice_selection for starts and rows by act and room, generated counts and chain_second. Track fresh macro choices and natural EMA performance separately. A quota match alone cannot establish stronger play.

### First publication

Compare the last 16 v1 updates (v6512–6527) with the first 16 v2 updates (v6528–6543) from the respective segment metrics. Act 3 boss draws rose from 1,366/6,288 to 1,980/5,812. The latter include 294 generated Act 3 boss draws. Overall 1,420 draws were generated. There were 742 Act 2 elite and 146 Act 3 elite draws and 123 transitions to the second boss. Five starts were rejected for reasons not distinguished by the counter. Practice accounted for 194,513/786,432 decisions. Macro choices averaged 4,398 versus 4,320 before. Time between update records implies 4,477 versus 4,624 decisions/s excluding startup and publication. This short comparison does not isolate cost. Practice victories changed from 3,562/6,289 to 2,524/5,806 across different tasks. All 24 v6544 stream digests and bank markers matched and the restored 724-entry bank reproduced its draw plan. No forced live restart.

## Shared boss bank at v5648

The v5568–5631 three-lane baseline used 11.83% of decisions for practice. Practices won 10,711 of 12,678 encounters and bosses accounted for about 19.4% of starts. The local queue consumed an opening once. Prioritizing within such a queue mostly changes order.

In shared-boss-v1, all eight groups contribute fresh fights. Lanes 0–5 finish active games and then draw from the previous collection. The other lanes play fresh games. A missing ticket starts a normal game. The six-lane ceiling is 25% of decisions. Draw targets by count are 48% ordinary or elite, 6% Act 1 boss, 12% Act 2 boss and 34% Act 3 boss. Missing categories redistribute proportionally. Within a category use the existing uncertainty times survivor HP cost weight with a 25% uniform floor and uniform fallback. The last 4,096 completed fresh fights inform estimates, excluding the same seed. No synthetic decks or reward changes.

The parent rotates reservation order and counts consumed draws only. The four categories allow 3/4/12/32 uses, at most one per worker per generation. Keep up to 384/128/192/256 openings for fewer than 128 generations and at most 48 MiB of compressed base64 payloads. Direct map saves accompany their exact prefixes and private records. Act 3 bosses and old queues may use prefix replay. Private saves are checkpointed in training.queues, never delivered as policy features. All 24 stream markers and the generation must match on recovery. Preserve the pre-switch checkpoint separately.

Inspect practice_selection draws, boss, act1/2/3, bank_distinct, bank_empty, quota_miss and bank_bytes alongside practice_rows and practice_rejected. Compare fresh macro volume and held-out EMA results before increasing exposure again. A lower practice win rate alone is not evidence of improvement.

[PERF-06](archive/perf-legacy/perf06.md#first-combat-decisions) documents how older active fights and queues load, when a stream requires the opening rule and why the separate map cache can be disabled. Use actual practice rows for exposure.

See the [Schema 14 migration audit](archive/schema14/schema14-migration-audit.md#practice-correctness) for first-choice eligibility, boss history, map save validation and the recovery path for a rejected prefix. The opening rule and save cache are independent. Changing the opening rule does not authorize a new practice share or reward.

## Schema 14 live practice

On 14 December the user approved combat practice with AlphaDefect rewards. [Active settings](windows-workstation.md#run-settings) govern the run. The first generation after v4032 had 2,369 practice decisions as inherited games finished. The next two had 3,072 each, zero rejected openings and 102 and 111 completed practice fights. These counts establish exposure only. The previous checkpoint is preserved locally in artifacts/s14-prepractice-4032.

[Practice](../experiments/silent_online/public_ppo/schema14_practice.py) uses the single-fight branch of the pinned [Silent configuration](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/tools/remote/silent/train_config.json) and [actor](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/game-v0.111.0/python/sts2rl/actor.py#L1322-L1331). Pay +1 for survival or −1 for death plus the HP change divided by opening maximum HP. A dedicated boss slot adds +0.5 on victory or 0.5 times the fraction of opening enemy HP removed on defeat. Use the last observable decision, cap counts by initial species multiplicity and include the remaining Test Subject forms at A10. No potion cost. Intermediate rewards are zero. A practice ending terminates both traces with zero bootstrap. The local step cap retains its penalty. Fresh rewards are unchanged.

Each of three worker groups has one reserved lane and a bounded queue of 24 opening tickets from fresh runs. Consume each at most once. Before v4224 the priority was bosses then FIFO. Regenerate the exact seed and host command prefix, match public state and legal menu, and carry the source private sidecar under the new trajectory identity. Empty or mismatched tickets fall back to fresh play. Checkpoints include pending tickets, ongoing fights and sampled decisions. The policy samples new actions on every visit. This uses individual fights, including individual Act 3 bosses. It does not implement paired-boss practice, random decks, the external 50% share or its uncertainty selector. The [real host test](../experiments/silent_online/public_ppo/test_schema14_practice.py) uses S14_CHECK_PRACTICE=1 in a private CPU window.

A private CPU reload of v4048 reproduced the three active practice checkpoints exactly, including queues of 23, 24 and 24 tickets. For 14 warm intervals per side (generation index modulo 16 from 2 through 15 in the last pre-change block and the first practice block), observed throughput moved from 3,187 to 2,422 decisions/s. Mean learner time was 7.64 and 7.40 seconds. This is a short operational observation with concurrent CPU evaluation during part of the second window. Prefix restoration and uneven worker load are candidates for profiling, not isolated causes.

From v4144 the reserved host dispatches a prefix restore before up to twelve further dispatches per fresh sibling. The worker verifies the returned opening before sampling. The earlier sibling actions can change which new tickets are available at a later draw. The ticket priorities, reward and lane budgets stay fixed.

### Schema 14 selection

From v4224, [selection](../experiments/silent_online/public_ppo/schema14_selection.py) replaces boss priority. During v4032 through v4193 inclusive, 15,178 of 17,402 practice fights were won (87.2%). Wins can still involve substantial damage.

Each practice worker keeps the latest 4,096 completed fresh fights, excluding caps and practice. Group by act, room, final boss position, enemy multiset and starting HP quartile. Exclude all outcomes from the candidate seed. Require eight observations, dropping the quartile if necessary. Estimate p = (wins + 1)/(games + 2). Weight by [p(1-p)]³ times (1 + mean nonnegative net HP loss divided by max HP among survivors). This bounded HP adjustment is a new heuristic. No survivor means zero bonus. Uniform draws use 25% of the probability mass and all draws without supported tickets. No evaluation data or policy RNG enters selection.

Checkpoint each fresh fight's pending calibration record and one shared history per worker after all siblings finish. Legacy queues remain playable without estimates. Check practice_selection weighted, uniform and fallback counts. Compare predicted_wins and pool_expected divided by known for supported draws only. Check actual survival separately. This changes neither the reward nor the number of lanes. Verify transfer on fresh games before increasing the share.

The first three updates after the v4224 restart each had 3,072 practice rows and no rejected restores. Weighted draws rose from 0/121 to 6/112 and 15/111 as support accumulated. These startup counts only verify activation.

### Paired full-game evaluation

At v4096 the [full reports](archive/schema14/schema14_interfaces.md#detailed-evaluation) returned with separate sampled and greedy selectors. Both had zero wins in 192 games, mean floors 23.34 and 26.63 respectively. Both route indexes contained 192 seeds. These original reports omitted inventory contrasts. For recovery and new panels see [public EMA inventory valuation](archive/schema14/schema14_interfaces.md#detailed-evaluation). The older v4032 summary has no detailed traces.

Windows task STS2ML-S14-PairedEMA runs [the launcher](../scripts/schema14_eval.ps1) every two hours under the logged-in user. One idle CPU worker reads a published immutable checkpoint, validates the host contract, weights and vocabulary, and uses only the public EMA actor. [Evaluation](../experiments/silent_online/public_ppo/schema14_eval.py) plays sampled and greedy on the same 192 recurring S14_EVAL seeds. Each sampled run has its own fixed RNG. Greedy takes the first maximum. No search, training pause or practice. Greedy is the default strength series. Use sampled on the same panel to track the cost or benefit of exploration. [Pause and recovery](archive/schema14/schema14_interfaces.md#detailed-evaluation) preserve completed games on resource pressure. A missing training lock or a manual pause suppresses launch. Only complete pairs appear in paired-evals/vN-192.json under the run. STS2 Notes reads the latest complete comparison. The first 32-pair smoke test at v3968 gave no wins and mean floors of 22.91 sampled and 28.63 greedy. Reused seeds are a trend panel. Use independent seeds before making a generalization claim.

Monitor practice_rows, practice_rejected, practice_episodes, practice_wins, macro_choices and decision rate. Compare full-game outcomes and macro choices per hour against the pre-change baseline before increasing practice. Keep practice terminals out of episodes files and full-game win counts. Earlier Schema 13 protocols below remain historical.

## Strength pair at v25781

### First boss crossover

On 13 December 2026 both v26450 EMA endpoints completed the [paired test and diagnostic](evidence/rl01-v26450-crossover.json). Ordinary training (A) won 518/4,096 and practice (B) 524/4,096. At update 384 the figures were 127/1,024 and 123/1,024. Ordinary training resumed from its separate v27268 checkpoint. No extension or promotion.

Across 1,219 shared first Act 3 boss seeds, A reached boss two 881 times and B 849. Average HP at the first playable combat menu was 68.88 vs 70.54. A combat selection prompt can occur earlier. Among all SMITH and HEAL actions across the complete 4,096 games per model, SMITH represented 54.37% vs 51.68%.

For an exploratory CPU crossover, group the shared seeds by identical first boss. Sort each by SHA-256 of UTF-8 `rl01-boss-v1-{index}` using the decimal evaluation index. Use the first 16 each for Aeonglass, Queen and Test Subject. The private pair-strength1312a/eval-code snapshot used ordinary two-lane sampled EMA. Use the first two [boss_switch](../experiments/silent_online/public_ppo/boss_switch.py) variants per prefix. The three letters specify original player, first boss player and second boss player. Replay each original game and verify outcome, steps, floor and first combat-play HP. Require equal boss entry including action history, actor inputs, sampling RNG, deck, relics, potions and HP before switching. Local scripts perf04-runs/rl01_boss_check.py and rl01_boss_report.py retained the earlier macro deck as a cross-check and logged both policies on pre-boss menus. All 96 direct decks were available.

| Entry source | A plays first boss | B plays first boss |
|---|---:|---:|
| A | 36/48 | 37/48 |
| B | 27/48 | 31/48 |

Both cleared 60, only A cleared 3, only B cleared 8, neither cleared 25. The small selected panel favors B in combat but cannot establish a general advantage. Entry differences include all earlier play, even earlier fights. Deck quality and smithing are not isolated.

Menu data record counts and average probabilities on identical inputs. B assigned 56.55% vs A's 58.78% to SMITH and 42.87% vs 40.09% to HEAL. Skip probabilities differed by 0.60 percentage points. For cards offered at least 35 times, card_deltas contains offer count and mean A and B probabilities. card_counts counts copies across 48 entry decks per model. The same offer can appear on both paths. These are descriptive signals. Next decision candidate is the ordinary macro and practice combat hybrid on fresh games.

### Head routing at v26450

Both archived arms in `combat_practice_runs/pair-strength1312a` used separate policy MLPs. [Net13](../experiments/silent_online/public_ppo/schema13_torch.py#L68) delegates to [the shared forward implementation](../experiments/silent_online/public_ppo/schema12_torch.py#L116). The leading dimension in policy_in [2,1024,128] selects independent macro (0) and combat (1) weights. The two 59-bin linear value projections share a context. [The continuation loss](../experiments/silent_online/public_ppo/ppo_learner.py#L583) trains the macro projection on combat rows as well.

Routing check, 13 December 2026. For raw and EMA arrays from both time.npz files, feed four synthetic 1024-wide candidates owned by one combat state through the archived policy equations. Backpropagate negative log probability of candidate zero. The macro policy input gradient norm was zero in all four cases and the combat norm was positive. Use a random 256-wide context and uniform 59-bin targets for both critic terms. Both value slices received gradients. This isolates direct paths before optimizer state. It cannot measure historical gradient conflict or changes through the shared encoder.

The 36 versus 27 clears hold the first boss player fixed at A and change the entire prefix. To separate macro from earlier combat, hold the combat player fixed throughout the game and switch only the macro player on fresh paired seeds. Such a comparison could localize behavior but would not identify its training cause.

### Current protocol — 669 updates per arm

The control reached v26450 after 669 updates in 3,595.2 seconds. Disk headroom blocked the second launch and a later idle check failed. On 13 December 2026 the user changed the primary comparison to **16,441,344 decisions per arm** before candidate training or paired evaluation. Compare sampled EMA wins at v26450 on the same 4,096 seeds. The secondary v26165 comparison uses 384 updates and 1,024 pairs. Keep the original paired tests, cap handling and replication criteria. This measures learning per decision, with no speed or equal-time claim. The endpoint was chosen from the completed control clock, not from evaluation outcomes.

**Evaluation recovery at 19:37 CET.** The third candidate finished 669 updates in 3,473.35 seconds. The first evaluation imported the injected practice actor and failed before the first block. The seven initialization logs and manifests are in failed-eval-init. Main resumed from v27072. The [controller](../scripts/archive/schema13/combat_strength.py) now checks that instrumenting the ordinary actor exactly reproduces the frozen training module, then verifies a separate eval-code copy with only that injection omitted. Both saved endpoint pairs passed hash checks. The local perf04-runs/evalrl.py wrapper owns the new evaluation pause and full-speed recovery from v27268. No additional learning steps were used.

**Third launch at 18:21 CET, 13 December 2026.** The user requested a fresh candidate from v25781. The second interrupted run is archived in interrupted-25857. The local wrapper perf04-runs/thirdrl.py verified the saved control and original inputs, recorded third669.json and started with 17.79 GiB available RAM, 31.70 GiB commit headroom and 28.79 GiB free disk. The same 669-update endpoint and guards apply. The wrapper owns full-speed main recovery from v27072 on exit, including failure.

**Paused at 17:58 CET, 13 December 2026.** The retry crossed the 5 GiB Windows commit guard at 575.5 seconds (3.70 GiB commit headroom, 4.67 GiB available RAM). The private segment drained cleanly to v25857. All 76 updates passed audit with 13.51% encounter decisions. See local candidate/segments.jsonl and candidate/ram.jsonl under the pair root. No strength estimate is available. Keep the completed control. Restart the candidate from v25781 with adequate memory because the v25857 boundary does not capture the live practice calibration history. Full-speed main resumed separately from v26881 with one supervisor and three verified updates through v26883.

**Retry at 17:48 CET.** The first candidate stopped on memory after 12 updates. Its logs and checkpoint are in `interrupted-25793` and excluded. Main advanced to v26881 during recovery before its startup hold. After explicit user approval and successful inventory, Astra verified the hold digest and archived the marker. The retry uses `perf04-runs/retryrl.py`, `retry669/learning_pair.py` and the private `retry669.json` receipt. It starts afresh at v25781 with identical training inputs and fixed decision endpoints. The wrapper sends a local Windows notification on failure and owns full-speed recovery from **v26881**. No thresholds changed.

**Earlier attempt.** The local recovery wrapper `perf04-runs/fixedrl.py` and private `fixed669/learning_pair.py` adapter verify the original five v25781 files, frozen code and control hashes independently of the newer main pause at **v26870**. The first preflight saw a lingering supervisor wrapper. It exited before the successful second preflight. See `fixed669.json` in the pair root for the exact command and pins. The candidate runs to v26450 with a 7,100-second safety timeout. League and desktop activity are allowed for this run only. Resource limits, competing training checks and replay checks remain in force. The legacy names `time.npz` and `time-result.json` now denote the 669-update primary endpoint. Incomplete runs cannot support adoption.

The earlier wrapper attempted full-speed recovery from v26870 after the memory stop. Never resume main from a private model. To cancel, create STOP in the private pair root and leave main's marker alone.

### Original equal-time plan (superseded)

Timing caveat for control only. At 14:34:37–14:34:57 CET, low-priority NTFS compression and hash checks on 23 closed private lab files outside the trial increased available disk by 0.61 GiB. See local perf04-runs/cold-1312rl.jsonl. Keep the original clock and report possible contention alongside the equal-decision diagnostic.

On 13 December 2026 Astra started the approved private comparison in `combat_practice_runs/pair-strength1312a`. Both arms start from the same paused checkpoint using full-speed B, local critic refresh and binding Smith. The control keeps ordinary replay. The candidate reserves lanes 0, 8 and 16 for uncertainty sampling with a 25% uniform floor. Main remains unchanged.

The [timed controller](../scripts/archive/schema13/combat_strength.py) supplies a clock to [learning_pair](../scripts/archive/schema13/learning_pair.py). Use `plan(name, start)`, verify the pause with `lp.verify`, run `lp.execute(spec, timed_factory=Clock)` and then `evaluate(spec)` only under an authorized restart owner. The local wrapper `perf04-runs/rl1312.py` owns the temporary STOP, verifies its hash and runs full-speed startup checks in a finally block. To cancel, create STOP in the private pair root and leave main's marker alone. Stop on changed inputs, invalid replay, memory pressure or insufficient disk. Incomplete pairs cannot support adoption.

Select the last update completed within 3,600 seconds of first dispatch per arm. Exclude pipeline drain updates from evaluation but preserve the final complete boundaries for possible continuation. Evaluate sampled EMA full games without search on 4,096 paired indices starting at 9,643,000. Check equal decisions at update 384 (9,437,184 decisions) on the first 1,024 pairs as a secondary diagnostic. Count caps as losses. Report paired bootstrap intervals and exact paired tests. Require a positive lower 95% bound for the primary win difference and supporting direction at equal decisions before recommending replication. Keep ordinary main training on ambiguity. A possible extra hour per arm would measure a different horizon and needs fresh evaluation seeds and validated replay continuity. Do not automatically extend or promote either private model.

**13 December 2026 — both volume (`volume-25395b`) and selection (`selection-25519`) screens passed.** Starting from cleanly paused main boundaries (`v25395` and `v25519`) under the active full-speed B and `PUBLIC_CRITIC_REFRESH=local` configuration, three reserved lanes (`0, 8, 16`) passed every exposure, macro-retention, selection-share and throughput gate ([volume evidence](evidence/combat-practice-volume-v25395.json), [selection evidence](evidence/combat-practice-selection-v25519.json)). Main training resumed immediately after each screen (`v25395–v25397` and `v25519–v25521`, `PID 48064`) with verified `critic_refresh.mode=local`. Playing strength and adoption remain separate decisions.

| Screen (6 measured updates, 147,456 decisions/arm) | Control | Candidate | Gate / change |
|---|---:|---:|---|
| **Volume (`volume-25395b`)**: 0 vs 3 uniform lanes | 0.63% enc, 4,627 dec/s, 26 fights | **13.27% enc**, 4,677 dec/s, **464 fights** | **+12.64 pp** (≥+5 pp), −11.09% fresh macro (≤15%), **101.1%** speed — **pass** |
| **Selection (`selection-25519`)**: 3 uniform vs `[p(1-p)]^3` | 13.51% enc, 4,624 dec/s, 466 fights | **13.43% enc**, 4,702 dec/s, **453 fights** | **−0.08 pp** (±1 pp), +1.63% fresh macro, **101.7%** speed, **72.4%** weighted draws (265/366) — **pass** |
| Act 3 Boss 1 / Boss 2 practice fights (`volume` → `selection`) | 1 / 10 (0 lanes) → 79 / 85 (3 uniform) | **129 / 141** (3 `[p(1-p)]^3`) | Act 3 boss share of practice fights **35.2% → 59.6%** |
| Calibration (`selection-25519`, candidate fresh forecasts) | 85 groups, 3,200 forecasts (Brier 0.0455) | **85 groups, 3,253 forecasts** | Weighted Brier **0.0450** (boss 0.1578, elite 0.0572, monster 0.0146) |
| Local critic refresh (`selection-25519` `anchors` / `cuts`) | 9,559 / 360 (`v_rms` 0.0661) | 9,552 / 273 (`v_rms` 0.0734) | Stable (`cont_rms` 0.0888 → 0.0911) |

Earlier pause instructions and historical v21618 examples below document the original restore preparation. The [native restore check](evidence/combat-practice-native-v21618.json) passed after the [verified dry run and 31 offline cases](evidence/combat-practice-v21618.json). Playing strength remains unmeasured.

[Historical accounting](archive/schema13/silent-training-v17941.md) found that encounter replay supplied 1.17% of decisions across updates v20275–20786. A probability at an episode boundary can produce far fewer decisions than the same fraction of lanes. The first question is how much practice three reserved lanes actually buy and how many strategic choices they displace.

## Restore decision

Use one logical CPU at idle priority, at most two one-lane actors in sequence and one helper build in a reserved window. Defer while a game or timing run is active. The first 2026-12-12 window at 21:23–21:45 CET was busy. The follow-up ran in the approved 22:00–22:06 CET window. Do not start a learner or copy a checkpoint. Preserve the 10 GiB reserve and the pause marker.

Use the stock fixture's original decisions as the baseline. Require both reserved starts to reproduce public inputs, commands and successor digests through victory. Count the first boss reward only from the first start. Require one terminal cut per suffix, zero terminal bootstrap, correct masks, no recursive sampling or calibration and agreement between the actor logs and shard macro counts. Also check the two distinct Act 3 boss candidates in the pinned boundary against their recorded starts. Report the two sources separately. A failure, skipped engine test or missing window keeps the volume pair on hold. Passing these checks grants no launch authorization.

The scripted Boss 1 win produced five decisions, including one forced map choice. Its nonzero rewards were +1.50, +0.02 and +4.00. The Boss 2 start produced two combat decisions and only +4.00. Both ended once with zero values for both critics. Three scripted losses covered death at Boss 1, death at Boss 2 after clearing Boss 1 and death from a Boss 2 start. The evaluation fixture left the queue and calibration unchanged. These scripted checks cover bookkeeping. The native results below cover the actual restores and transitions.

Two negative tests exposed gaps in the private checks. A training label on a save could conceal a different embedded seed. A report could accept more multi-option choices than macro rows or more inherited rows than decisions. Both conditions now stop the trial. The pinned inputs passed the stronger source checks.

## Native restore results

The [unchanged native test](../experiments/silent_online/public_ppo/test_combat_practice.py) passed at 22:00:21 CET. It built the helper once and used two one-lane actors in sequence on one idle-priority logical CPU. The [result record](evidence/combat-practice-native-v21618.json) includes the source hashes and separate evidence for the constructed game and the two saved games. All nine pinned inputs and the boundary inventory matched the earlier dry run before and after the check.

**Constructed game.** Each boss passed six ordinary restores. The reserved actor then repeated both winning paths with the original decisions. All public inputs, commands and successor digests matched.

| Start | Combat decisions | Forced map choices | Nonzero rewards | Terminal cuts | Final critic values |
|---|---:|---:|---|---:|---|
| Boss 1 | 44 + 33 | 1 | +1.50, +0.02, +4.00 | 1 | 0, 0 |
| Boss 2 | 33 | 0 | +4.00 | 1 | 0, 0 |

An independent read of the two private shards confirmed that the final 33 commands and successor digests matched across starts. The earlier boss bonus was paid only from Boss 1. The actor logs agreed with the shard counts and the single macro row offered no choice. Masks, terminal values and checks against recursive replay and calibration passed. The high-HP fixture and fixed actions cannot measure policy strength.

**Saved games.** The reserved actor reproduced the Boss 1 start on lane 23 and the Boss 2 start on lane 3. It matched 36 and 19 commands respectively and both recorded boundary digests. These are independent games in progress. Both checks stopped at the recorded position. No winner was inferred.

The restore prerequisite is complete. The [volume criteria](#read-the-result) still require measured exposure, macro retention and speed in a separately authorized pair. No learner ran.

## What changes in the private copy

[The launcher](../experiments/silent_online/public_ppo/combat_practice_run.py) defaults to a plan printed to stdout. Only explicit execution freezes private sources under `combat_practice_runs/pair-<name>/code` and inserts the [actor subclass and replay manager](../experiments/silent_online/public_ppo/combat_practice.py) before worker creation in that copy of `ppo_timed.py`. Both arms use that same code. The repository supervisor, learner, actor, saved protocol and scheduled jobs stay unchanged. Direct production starts have no RL-01 configuration path.

The supervisor copies the selected boundary into each new arm with its optimizer, previous and current weights, live lanes, ordinals, seed pool and actor RNG states. It inherits the [saved training settings](windows-workstation.md#run-settings). The launcher checks input hashes, the pause, room for the trial, competing processes and the original memory guards. Each arm has one segment, no restart and a separate output directory. As in the original supervisor, the shared encounter queue starts empty. Calibration also starts empty. Neither is checkpointed. Preserve the manifest beside private checkpoints. A stock continuation of a private checkpoint would lose the allocation.

- **Volume.** Compare zero reserved lanes with three of 24. Global lanes 0, 8 and 16 keep their identity across actor layouts. The count can range from zero to 23. Zero leaves the normal encounter and seed draws in place. A zero treatment gives an optional control versus control rehearsal.
- **Timing.** Finish inherited episodes first. At a reserved training reset request one save from the same bounded FIFO pool. Reuse the normal second draw from the episode's private selector RNG. Preserve the new episode ID and policy RNG. Unreserved resets follow the original distribution. Keep the saved admission threshold, death filter, maximum uses and rewards in both arms. Empty queues and failed restores start a fresh run without a second draw. A failed restore invalidates the comparison. Recovery resets explicitly marked fresh bypass the reservation.
- **Rollout semantics.** The existing [actor](../experiments/silent_online/public_ppo/ppo_actor.py) captures map saves, restores the command prefix, verifies the observation digest and computes rewards. An isolated survival cuts the trace with the actual successor values. Death zeroes the bootstrap. The step limit keeps its penalty and censors outcomes. [BUG-03](../experiments/silent_online/public_ppo/schema12_aux.py) masks run-win and floors-remaining labels on isolated rows and the next-boss label on isolated non-boss rows. The audit checks emitted masks and delegates delayed labels to the original backfill. Act 3 Boss 1 continues through Boss 2 on the same host. A Boss 2 start carries the earlier credit.
- **Separation.** Only fresh training games supply encounter saves and calibration observations. The pinned source namespace is `TIME1129_TRAIN_` followed by at least seven digits. Check each compressed save's `rng.seed` against its declared training source at queue admission and at the boundary, including pending map captures. Match a candidate's command prefix to its lane's latest map entry. An earlier act can reuse the same coordinates. Evaluation never requests a draw or contributes labels. Archived practice panels are rejected. Selection metadata stays outside features, learning targets and rewards. Reserve disjoint evaluation seeds for later strength tests.

### Second question, after the volume decision

At the same reservation compare uniform selection with an uncertainty sampler on dedicated draws only. Keep 25% of draws uniform over the entire eligible queue. For other draws sample proportionally to `[p(1-p)]³`, reverting to uniform if nothing qualifies. Ordinary encounter draws remain uniform. A save is still subject to the same eviction and shared use limit.

Here `p` estimates **survival of this fight**. Estimate empirical frequencies over the most recent 4,096 completed, identified fresh fights, including easy fights that never entered the pool. Exclude every observation from the queried source seed. Group by act, room, Act 3 boss position, public encounter ID or initial monster group and HP quartile. With fewer than eight prior observations, pool the HP bands for the same enemy and position. Require at least eight there too. Use one pseudo-win and one pseudo-loss. Unidentified or unsupported entries remain eligible for uniform draws. An inherited partial fight supplies no calibration label.

The report scores predictions before inserting each fresh outcome. Check counts, observed and predicted survival and Brier score per enemy. These are online training diagnostics. The estimator has no independent validation result yet. Enemy and health groups can miss decisive deck differences. Unknown cases, repeated saves and changing policies limit interpretation.

## Matched execution settings

Use the [private pair commands](archive/schema13/private-learning.md#plan-and-reproduce) with `--fast --start <generation>` for both volume and selection under [active settings](windows-workstation.md#run-settings). Each update must have positive local anchors, zero successor observations, 48 optimizer steps and at least 48 gather plans. Offline checks verified the worker injection, reconstructed the [approved B receipt](evidence/refresh03.json) and exercised both reports with synthetic data. The volume pair passed at v25395. The selection pair remains pending. The commands below document the historical tokens7 path at the initial v21618 pause only.

## Verification and later commands

Use Windows CPython 3.14 in a clean PowerShell session at the repository root with the pinned runtime and certified source export already present. The offline checks require NumPy, pytest and psutil. All 31 offline [tests](../experiments/silent_online/public_ppo/test_combat_practice.py) passed on one logical CPU with single-threaded BLAS at idle priority. They exercised the actor, auxiliary masks and advantages against a scripted host. Both planned commands passed the actual Windows argument parser with supervision intercepted and subprocesses blocked.

The verified dry run checks nine file hashes, the publication, source files, required interpreter and .NET paths, the destination and the saved lanes. It needs the local v21618 artifacts. It reads the saved optimizer as bytes and never loads it into a learner. It creates no trial directory, copies no checkpoint and starts no subprocess. Omit `--verify-inputs` for a plan alone. Resource checks for the future training pair still run at launch.

The boundary contains 23 fresh lanes and one seed replay. All 17 encounter candidates and one pending map capture passed the embedded seed checks. The 8,192 seed replay records included 542 training sources. Lane 23 supplies a Boss 1 candidate with 36 subsequent commands and lane 3 supplies Boss 2 with 19. These are separate games in progress. They establish neither a paired victory nor the number of eligible saves available after restart.

The local v21618 pause marker includes an explanatory note beyond the short phrase in the operating guide. The launcher checks its exact [recorded hash](evidence/ppo-cost-v21618.json). Preserve the entire marker. A different or missing marker stops the private trial.

```powershell
$ppo = "experiments/silent_online/public_ppo"
$env:PYTHONPATH = $ppo
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "artifacts/public-ppo-schema13-v114-fast18b").Path
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$low = "import psutil,sys; p=psutil.Process(); p.nice(psutil.IDLE_PRIORITY_CLASS); p.cpu_affinity(p.cpu_affinity()[-1:]); "
$tests = $low + "import pytest; raise SystemExit(pytest.main())"
py -3.14 -B -c $tests -q -p no:cacheprovider "$ppo/test_combat_practice.py" -k "not native_dedicated"
$run = $low + "import runpy; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
py -3.14 -B -c $run "$ppo/combat_practice_run.py" volume --lanes 3 --name volume01 --verify-inputs
```

**Only with a separate approved idle CPU window**, run the engine gate below. It uses the [existing double-boss fixture](../experiments/silent_online/public_ppo/test_encounter_replay.py) to construct a late map with high HP and a fixed deck. It checks ordinary restores, then passes both unmodified map saves through reserved resets. Fixed action logits drive the private actor to the original victory. The same dedicated host separately checks both real v21618 candidates, replaying their remaining commands up to the saved boundary. A pass requires the staged .NET toolchain, a successful helper build and matching digests. A skip leaves the gate open.

```powershell
$env:PUBLIC_COMMIT_SMITH = "1"
$env:COMBAT_PRACTICE_NATIVE_FIXTURE = "1"
$env:DOTNET_PROCESSOR_COUNT = "1"
try {
    py -3.14 -B -c $tests -q -s -p no:cacheprovider "$ppo/test_combat_practice.py::test_native_dedicated_boss_restore"
} finally {
    Remove-Item -LiteralPath Env:COMBAT_PRACTICE_NATIVE_FIXTURE, Env:DOTNET_PROCESSOR_COUNT
}
```

**Only after separate approval for an exclusive GPU window**, use the following volume command. Check [storage and timing](windows-workstation.md#experiment-storage) first. The launch requires 16.25 GiB free including the 10 GiB reserve. Allow eight updates per arm, 196,608 decisions each, a 360-second supervisor budget per arm and time for graceful publication. Run sequentially. Creating `combat_practice_runs/pair-volume01/STOP` requests a graceful stop of the current private arm and cancels the pair. Keep the main pause marker in place.

```powershell
py -3.14 -B "$ppo/combat_practice_run.py" volume --lanes 3 --name volume01 --execute
```

The later selection command requires its own approval and a passing volume report for that lane count.

```powershell
py -3.14 -B "$ppo/combat_practice_run.py" selection --lanes 3 --name selection01 --volume-run volume01 --execute
```

## Read the result

[The report](../experiments/silent_online/public_ppo/combat_practice_report.py) checks every rollout against learner totals and origin fractions. It rejects missing or repeated lanes, changed reservations, host errors, restoration failures and incomplete segments. Discard the first two updates of each arm for exposure and speed. Compare 147,456 decisions per arm over the final six updates. Keep the source hashes, commands and allocations in `manifest.json`, both arm reports and `report.json` under the new pair directory.

- Count fresh, seed and encounter decisions separately, including combat, macro and multi-option macro rows. Count inherited decisions separately within each origin. Dedicated utilization excludes inherited encounter decisions from its numerator. Compare all encounter shares, then inspect dedicated utilization, empty draws and fresh fallbacks.
- Compare each arm's `critic_refresh` over the six measured updates. Sum anchors and nonterminal cuts. Pool value RMS over all decisions and continuation RMS over combat decisions. Cuts include ordinary horizon boundaries, so the totals alone cannot identify encounter cuts.
- Positive macro loss means fewer candidate rows. Check raw loss, proportional loss and loss per second for all macro rows, full runs including seed replay, fresh runs alone and fresh choices with multiple legal actions. Report completed fights by origin, enemy and boss position. Count a death to Boss 2 separately from surviving Boss 1. Partial or ambiguous outcomes stay unscored. Open fights at the endpoint have no outcome. HP loss uses only observed HP pairs.
- **Proposed feasibility rule.** Require at least five percentage points more encounter decisions, at most 15% fewer fresh macro decisions and at least 90% of control speed. For selection, require shares within one percentage point and some weighted draws instead of the volume increase. Check calibration support and uncertainty before drawing conclusions. A short pair in one timing order can only screen feasibility.
- **Stop or defer** on any integrity failure, insufficient coverage or missed threshold. Investigate queue starvation and macro loss before changing admission or rewards. A pass supports proposing a longer experiment. Require full-run, search-free EMA wins on untouched paired seeds at matched time and matched decisions before considering adoption. Practice survival alone cannot establish that the policy improved.
