# Training decisions by checkpoint

2026-12-23 · [KICK-03](evidence/kick03/README.md#v256-closeout) stopped at v256. The private evaluator verified a repeated Escape Plan loop and counted the decision cap as a loss under the existing protocol. All 384 games were verified. No learner restart or extension.

2026-12-23 · The user lowered the available RAM restart requirement for [KICK-03](evidence/kick03/README.md) from 15 to 14 GiB after the first v128 admission timed out. Both private admission checks use four consecutive samples. No change to training, operating floors, disk checks or main runs.

2026-12-22 - [CROSS-01](evidence/cross01/README.md) completed 1,344 CPU games and traced the v512 stop to disk guards. No online updates or checkpoint changes.

2026-12-22 · Schema 15 standalone EMA archives now follow the absolute 64-update grid. Per-update averaging, metrics, full checkpoints and paired milestone evaluations are unchanged. Existing archives are retained.

2026-12-20 · User authorized one supervised full native BF16 attempt from pinned v31488. Watcher 32828 passed four resource checks and launched supervisor 37092 at 11:25:11 CET. All 24 hosts restored. First update v31489 recorded the independently verified perf06-events-void-v1 adapter, 98,304 rows and 24 optimizer steps. Both watcher and incident webhook suspend automatic retries until the next publication. No retrospective recovery of discarded updates.

2026-12-20 · Four interrupted segments from pinned v31488 (disk, card, commit, card) without publication. Both card failures followed Void Form with a same-round menu, then Ascender's Bane in place of the selected card. The [training host patch](../experiments/silent_online/public_ppo/schema14_void_bundle.py) waits for round advancement before exposing another play menu, preserving selection prompts, terminal states and bounded timeout. No synthetic actions. The event checkpoint contract stays fixed and the patched binary has an independent digest. [CPU tests](../experiments/silent_online/public_ppo/test_schema14_void_bundle.py) covered 24 real openings and a simulated 200 ms stale counter. The original host also passed 24 simple openings, so the exact production race remains unconfirmed. No publication or restart implied by these tests.

2026-12-20 · The 09:23 CET segment stopped at the disk guard after v31532. Exclude its 44 unpublished updates. Verified the pinned v31488 (566 ZIP entries, matching CALC manifest) and resumed full native BF16 at 10:11 CET. NTFS compression of older reports, logs and project build tools recovered about 1.09 GiB with matching file hashes. The [run root now passes compression to new temporary logs](archive/windows-workstation-2026-12-26.md#schema-14-temporary-log-storage). An early sample across all 24 logs measured 34.10 MiB logical and 12.24 MiB allocated. This does not establish a full rotation budget. Seven pinned checkpoints from v30848 through v31488 total 1.68 GiB. Retained all pins and guards.

2026-12-20 · After the ARCH-16 cutover at v30608, two interrupted background launches ended without publication or recorded engine errors. The independent watcher then stopped after v30610 at 14.92 GiB of free disk. Kept the v30608 pin and rollback set, checked all 566 ZIP entries and matched the CALC manifest. Transparent NTFS compression of 7,460 older logs and result files recovered about 1 GiB with matching SHA-256 contents. The existing Windows task resumed full native BF16 at 02:41 CET from v30608 with unchanged guards. Exclude all three superseded segments from training totals.

2026-12-20 · STS2 Notes `94475f6` fixes the [lifetime speed and latest fresh-game window](evidence/phase3/progress.md#what-the-dashboard-was-measuring). Both matched the logs across the routine v30592 recycle. Pinned the verified EMA archives v28836 and v30208. Stopped the [paired boss study](evidence/phase3/boss-switch.md) on request after 80 games with 160 matching controls. No training changes.

2026-12-20 · The full native learner stopped at v30367 with 7.33 GiB free commit below the 7.5 GiB guard. Retained the last published v30336 with a pin and checked its ZIP CRC. The existing watcher waited for four stable samples and resumed the same BF16 mode with 24 hosts. The first retry passed v30368 and published v30400 with a valid ZIP CRC. The [Phase 3 audit](evidence/phase3/progress.md) excludes the superseded 31 updates. No training settings or limits changed.

2026-12-19 · User-approved [EVENT-06 restart](archive/schema14/event-projection.md) from the pinned converted v30096. Preserve projected options and 256-update sharing. Remove exploration shifts from collection after 22 of 50 qualifying diagnostic menus lost their majority under replay. The archived branch includes the old checkpoints, pins, segment history, metrics and episode logs. The dashboard marker now describes the restart.

2026-12-19 · Recovery from pinned v30272. Segment 41bdfd4ff7e54b4d897572e03c26edf9 printed through v30293 and stopped on strict JSON encoding of the following metrics row. The row was never persisted. The pre-Adam loss and gradient checks and post-Adam weight check had passed. ZIP CRC and a CPU scan of 560 checkpoint tensors passed. Exclude the abandoned tail. A CPU regression reproduces nonfinite weighted start KL with finite log probabilities and PPO ratio, a plausible cause rather than a confirmed field. [Diagnostics](../experiments/silent_online/public_ppo/schema14_training.py) now use CPU FP64 and an algebraically equivalent large-drift expression. The new count covers both epochs above 88.72 nats. Strict logging still fails on nonfinite data and reports field paths. No change to gradients, sampling, checkpoint format or recovery limits.

2026-12-19 · [EVENT-06](archive/schema14/event-projection.md) went live at v30096 (1,500,512,256 Schema 14 decisions). The dashboard marks the transition in training and evaluation. The original checkpoint and metadata remain in `artifacts/s14-rollback-curse-v30096`. The converted checkpoint is pinned. All 24 streams passed two restorations. Full native BF16 resumed with 24 hosts and gap-v4. The v30100 publication passed ZIP CRC and exact CPU reload after 96 optimizer steps. The first 256 updates ramp shared item inputs. The 99% trigger and 10% alternative sampling apply only in training.

2026-12-19 · Helmer added [permanent removable curses](../experiments/silent_online/public_ppo/schema14_curses.py) at `v29600` (25,827 terms). `train/v29600.pin` protects the conversion. `train/curse-start.json` records both hashes and `artifacts/s14-rollback-arch15-v29600` holds the untouched ARCH-15 checkpoint, metadata and revision. The migration preserved AUX-02, all 98 Adam entries and the HL-Gauss critic. All 24 streams restored twice. Native FP32 and BF16 logits matched exactly. Full native BF16 resumed with 24 hosts. The v29604 CPU reload matched exactly after 96 optimizer steps and retained no transition markers.

2026-12-19 · Helmer activated [ARCH-15](archive/schema14/schema14-sequencing.md) and [AUX-02](archive/schema14/schema14-aux234.md#joint-deployment-and-rollback) together at `v29488`. The unmodified checkpoint and metadata remain in `artifacts/s14-rollback-arch14-v29488`. The pin protects the converted version. Full native BF16 resumed with 24 simulators. The first publication at `v29492` passed an exact CPU reload with all streams, optimizer state and gradient sampler position intact.

2026-12-19 · [ARCH-15 transition](archive/schema14/schema14-sequencing.md#coordinated-transition-with-aux-02) added manifest routing for a coordinated switch with AUX-02. A separately pinned host and save adapter support all 16 fields. Historical EMA evaluation retains its original projection. Staged CPU parity, stream restores and one paired EMA seed passed on Helmer.

2026-12-19 · [ARCH-15 parallel CPU test](archive/schema14/schema14-sequencing.md#python-hand-handling-and-parallel-actors-on-helmer) reduced hand copies and repeated lookups. Paired actor cycles on recorded replies fell 1.59% versus the initial implementation. During the shared pause at v29392, eight groups with 24 real simulators took a median 720.86 ms per 4,608 decisions versus 706.54 ms for baseline. All frozen logits matched and both 16-field variants produced identical frames. No activation.

2026-12-19 · [ARCH-15 CPU follow-up](archive/schema14/schema14-sequencing.md#matched-cpu-follow-up-on-helmer) timed 14,048 matched decisions per variant on Helmer. Frozen native BF16 scores matched exactly. Serial scoring and simulation took 3.46% longer with the new fields. Live training throughput remains unmeasured.

2026-12-19 · [ARCH-15](archive/schema14/schema14-sequencing.md) added an offline-only Silent combat projection with 16 fields. A private v29120 migration preserved all 24 streams. CPU and GPU outputs matched across the migration on 116 legal actions. The extended dense reference now preserves reduction order. Paired v0.114 tests keep hand previews outside historical command hashes, including nested selection prompts. Both hosts replayed all 24 streams twice. The preview host was slower in a single comparison. Main resumed from v29216 with unchanged settings.

2026-12-19 · At `v28832` (`v28832.pin` preserved), updated Phase 3 to `effective_rows=8,192` (`24` optimizer steps per `98,304`-row rollout, 2× accumulation), `40M` EMA half-life (`ema_decay=0.998298`), and `solver_mix=gap-v4` (`recommendation-v25664.json`, 29-encounter weights). Verified `v28832→v28836` live (`combat_kl` `0.00494→0.00300`, `macro_kl` `0.00298→0.00144`, `0` clipped steps, `2.86 GiB` learner RAM, `9.87 GiB` available RAM).

2026-12-19 · After v28601 a live practice play of VOID_FORM timed out on lane 4. The [recovery check](archive/schema14/schema14_interfaces.md#engine-recovery) rejected the valid internal reload at v28416 because the first log segment started at v28352. Verified the new journal matching against 56 multi-segment logs and reserved one full native BF16 restart at 08:51 CET from pinned v28544. The 57 unpublished updates are excluded. The underlying simulator timeout remains unexplained.

2026-12-19 · Advanced Schema 14 main training to Phase 3 (`stage=2`: `98,304` rows/update, `lr=5e-5`, `48` optimizer steps, `7.0 GiB` recycle threshold) at `v27408` (`v27408.pin` preserved for lossless rollback) after `v27200` reached 44.3% greedy EMA while live fresh WR oscillated at 17.2–18.4% with `combat_kl ≈ 0.014`. Verified `v27408→v27412` live (`combat_kl ≈ 0.0054`, 0 clipped steps, ~18–19 s/update, `3.1 GiB` learner RAM, `9.8 GiB` available RAM).

2026-12-18 · At 20:27 CET combat-v2 rejected AscendersBane as unplayable in practice lane 4, trajectory 989285, step 8. The menu index alone cannot establish the selected card. Pinned v26112, excluded the 41 unpublished updates through v26153, and resumed full native BF16 at 20:29:26. Verified v26113–15 with 24 hosts and finite losses. Added selected-card diagnostics on host rejection without changing action handling. The cause remains open. Updated the existing incident webhook to follow [current autonomous recovery and BF16 settings](windows-workstation.md#run-settings).

2026-12-18 · Pinned FP32 v24912 and resumed [full native training](windows-workstation.md#run-settings) with the AVX-512 BF16 ABI 6 actor and unchanged two-epoch PPO. All five initial updates had finite losses and gradient norms. Excluding startup, the first four eight-group updates (metrics versions 24913–24916) had medians of 9.74 s collection, 9.81 s learner time, 9.85 s between completions and 4,989 decisions/s (+19% against the 4,187 FP32 reference). This is a short startup sample. FP32 ABI 5 remains the evaluation default and fallback.

2026-12-18 · At the user's request, expanded [AGENTS.md](windows-workstation.md#run-settings) and [engine recovery](archive/schema14/schema14_interfaces.md#engine-recovery) so nightwatch and agents diagnose, fix, pin the pre-incident checkpoint, and resume live training autonomously after crashes/timeouts (bounded to 3 attempts per checkpoint without progress) instead of leaving training halted overnight.

2026-12-18 · After the v24000 and v24192 incidents, the user authorized [automatic engine recovery](archive/schema14/schema14_interfaces.md#engine-recovery) from the latest verified publication. Retention protects the two latest recovery points. Existing resource thresholds and in-process replay rules remain unchanged.

2026-12-18 · GPU desktop drained to v23184 and training resumed in [full native mode](windows-workstation.md#run-settings) at the user's request. The incident webhook follows full native recovery. Curriculum, model and safety thresholds remain unchanged.

2026-12-17 · At the user's request, full native training drained to v22992 and resumed in [GPU desktop mode](windows-workstation.md#run-settings). The incident webhook now follows that selection. Training weights, curriculum, and safety thresholds were preserved.

2026-12-16 · [REG-10](archive/schema14/schema14-hl-gauss.md) added an offline HL-Gauss critic and checked scalar migration and CPU resume. Public EMA predictions changed by less than 0.000002 on 586 archived menus. The supervised learner remains scalar.

2026-12-16 · The [192 updates from v13888](archive/schema14/perf08.md#matched-192-updates-from-v13888) passed three saves and the v14080 restart without a memory stop. The rate reached 3,941 decisions/s. Adjusted RAM draw was 7.898 GiB, down 2.253 GiB against an earlier model with a heap scan. The same-model comparison through 128 updates showed no material reduction. Across three timed rotations the rate retained 94.03% of the historical reference for their lengths. Keep the existing operating and recovery limits.

2026-12-16 · The [v13760 cycle](archive/schema14/perf08.md#full-cycle-with-an-internal-reload) reached v13888 with 7.572 GiB estimated RAM draw and 6.289 GiB private resident. It delivered 3,672 decisions/s including the internal reload after v13824, two saves and a restart. The middle boundary took 75 seconds longer than in the preceding cycle. The same six groups again accounted for all unique last replies.

2026-12-16 · The [v13632 full cycle](archive/schema14/perf08.md#clean-group-rotation-from-v13632) reached v13760, two saves and a verified restart at 3,868 decisions/s. All 126 unique last replies were observed in the groups with one reserved practice lane. Two sets tied. Even removing the whole final wait after learning would yield only 3,913/s. Keep the current dispatch and all safety checks.

2026-12-16 · [Group timings from v13632](archive/schema14/perf08.md#mixed-rotation-and-activation-at-v13632) passed three full native updates with one supervisor and 24 group replies. The previous mixed rotation included 33 EMA updates and a same-process reload at v13568. The original memory schedule and all guards remain active.

2026-12-16 · The [v13504 handoff](archive/schema14/perf08.md#natural-handoff-at-v13504) verified the original trim grid with one supervisor and three full updates. [Parent group timings](archive/schema14/perf08.md#native-group-timings) will first load at the following natural process start. Preserve wait sets and the existing processing order. The extra cost of the injected check including file append had a paired median of 0.060 ms per collection.

2026-12-16 · The [v13184 recovery](archive/schema14/perf08.md#clean-rotation-and-trim-decision) passed v13241, three saves, the v13376 handoff and three new full updates. No memory trip or retry. The full native trim trial improved measured margins and fell 0.11% short of the control wall rate. Return to the original 16-update grid at the next natural learner start. Preserve all thresholds and the running watcher. A separate observer read error after the handoff affects only later physical measurements.

2026-12-16 · A [diagnostic restart from v13184](archive/schema14/perf08.md#diagnostic-restart-from-v13184) passed three full updates. The previous attempt lost 57 provisional updates after a simulator exception. Fatal replies now preserve the host trace when available. The authorized restart also loaded the checked wait and exit handling. Keep fatal errors fatal.

2026-12-16 · The [scheduled EMA rotation](archive/schema14/perf08.md#rotation-with-the-scheduled-ema-panel) completed with 90 full and 38 reduced updates. The return to full respected the last reduced trim. One supervisor passed three new full updates from v13184 without a retry.

2026-12-16 · The [trim interval](archive/schema14/perf08.md#full-native-trim-interval) took effect at the natural v13056 restart. One supervisor passed three ordinary full updates before the paired evaluation. Check the subsequent clean rotation separately.

2026-12-16 · The next naturally launched learner will test a [full native trim interval](archive/schema14/perf08.md#full-native-trim-interval) of at least 16 updates with another opportunity every four updates after a skipped check. Preserve all thresholds, reduced schedules and desktop. Separate the scheduled EMA window from the comparison with v12800.

2026-12-16 · The next naturally started [Schema 14 watch](archive/schema14/perf08.md#wake-on-process-exit) can wake on supervisor exit for a fresh control pass. A live process retains the 20-second interval. Offline exit, identity, STOP and late-error checks passed. No live restart or mode change.

2026-12-16 · The [v12928 restart](archive/schema14/perf08.md#uninterrupted-full-measurement-to-v12928) verified three new updates after a full 128-update cycle without memory stops. The two consecutive rotations averaged 94.53% of the historical 128-update rate. Adjusted RAM draw was 1.586 GiB lower than through the corresponding publication from v12352. The [frozen packer check](archive/schema14/perf08.md#frozen-packer-check) now verifies the current S14D wire across all three builds.

2026-12-16 · The [v12800 restart](archive/schema14/perf08.md#matched-128-updates-to-v12800) completed a 128-update full rotation at 95.11% of the earlier matched rate. One supervisor passed the first three full updates. [Windows GPU counters](archive/schema14/perf08.md#windows-gpu-memory-and-host-release) distinguish changes in free commit from physical RAM.

2026-12-16 · The [PERF-08 observer](archive/schema14/perf08.md#supervisor-exit-at-v12672) follows a verified retiring process after CPU lock release. The v12736 publication cleared the previous recovery attempt. Its first 64 full updates peaked at 6.011 GiB private resident and 8.847 GiB private commit.

2026-12-16 · [PERF-08](archive/schema14/perf08.md#supervisor-exit-at-v12672) caught a planned recycle misclassified as a retry. The next watch waits for the verified owner to exit and rechecks the handoff before launch. The running watch and safety thresholds were left alone.

2026-12-16 · [PERF-08](archive/schema14/perf08.md#where-the-peaks-occur) identifies pipeline reloads from an additional ready record under the same supervisor. The v12288 reload took about 69 s before its first collection. Compare historical rotations by position in the 256 grid.

2026-12-16 · [PERF-08](archive/schema14/perf08.md#where-the-peaks-occur) separates collection, overlapping updates and actual publication brackets. The 192-update v12352 run had its largest adjusted system RAM draw before update 183. The first 16 ARCH-14 updates form a separate early window. An [isolated restore candidate](archive/schema14/perf08.md#isolated-restore-candidate) verified three exact v12624 boundaries and remains inactive.

2026-12-16 · [PERF-08](archive/schema14/perf08.md#first-restart-without-the-heap-walk) verified the v12544 restart without a heap walk. The reader now distinguishes the two contracts at v12560 and checks episode-mode accounting. No additional training switch.

2026-12-16 · [ARCH-14](archive/schema14/schema14-mode.md) starts at v12560. Full games and active practice condition the shared public context for both actor and critic. The pre-switch checkpoint, protocol and pointer are preserved together.

2026-12-16 · The [v12544 rotation](archive/schema14/perf08.md#full-rotation-at-v12544) finished 192 ordinary full updates and three saves without a memory stop. Its launch-to-launch rate reached 93.70% of the previous same-length aggregate.

2026-12-16 · [PERF-08](archive/schema14/perf08.md#recovery-headroom) measured 128 full updates through v12480. The read-only audit can use a closed migration's original manifest and replay the extra memory needed during an observed foreground increase. No guard changes.

2026-12-16 · [Ordinary full collection](archive/schema14/perf08.md#ordinary-full-collection) reached v12416. The first 64 updates include 63 warm intervals. Report launch time separately from the warm rate, evaluation and desktop.

2026-12-16 · The [desktop pressure report](archive/schema14/perf08.md#desktop-collection-failures) separates eight physical collection trips from the single published desktop rate window.

2026-12-16 · The next supervisor after v12352 records [collection guard minima](archive/schema14/perf08.md#counters) separately from learner metrics, including during overlap.

2026-12-16 · [PERF-08](archive/schema14/perf08.md#learner-maintenance) drops a heap scan that brought discarded learner pages back into memory. Resource checks, process counters and the trim schedule are unchanged.

2026-12-16 · [PERF-08](archive/schema14/perf08.md#reproduction) matches the original watcher measurements to launches. Keep historical whole-system changes separate from resident measurements and outside private commit.

2026-12-15 · [PERF-08 receipts](archive/schema14/perf08.md#matched-preflight-and-first-publication) compare the first 16 published evaluation-lease updates per cold launch. The worker fix reduced private peak by 1.60 GiB. Ordinary full and desktop comparisons remain separate.

2026-12-16 · The first [learner maintenance](archive/schema14/perf08.md#learner-maintenance) supervisor started at v12352 after the v12224 recovery published 128 updates. The original memory guards and full native mode remain active.

2026-12-15 · The [local watchdog](archive/schema14/schema14_interfaces.md#recovery-watch) reports the blocking resource, four-sample progress and backoff deadline on its next launch. All thresholds and retry rules remain in force.

2026-12-15 · At v12224 [active practice](combat_practice.md) restores the original v1 or v2 snapshot contract. [PERF-08](archive/schema14/perf08.md) removes a compiled menu reference cycle and releases per-lane feature storage during batch assembly.

2026-12-15 · [PERF-08](archive/schema14/perf08.md) adds a read-only Windows process and system sampler after the v12208 physical guard trip.

2026-12-15 · [Native resume](archive/schema14/schema14_interfaces.md#continuous-main) from v12176 waits for each worker group to confirm its restored lanes. A broken pipe had obscured a divergent replay prefix. Separate CPU restores passed on all 24 lanes. The initial divergence remains unexplained.

2026-12-15 · [PERF-07](archive/perf-legacy/perf07.md) requests working-set trimming for each idle Windows desktop worker and its own simulators even above 6 GiB free on the next start. Full mode is unchanged.

2026-12-15 · [Schema 14](windows-workstation.md#run-settings) switched to serial GPU desktop from v12160 after the full-speed RAM guard tripped during the requested transition. Exclude 25 unpublished updates from progress.

2026-12-15 · [HUM-02 v2](human-practice.md) expands late practice with fresh relic counters and supported enchantments.

2026-12-15 · [Act 3 human coverage](human-practice.md) tests modifier replay and shared reservation offline.

2026-12-15 · [HUM-02 live from v11904](human-practice.md) replaces matched random practice decks. First three updates verified.

2026-12-15 · [Bounded human practice audit](human-practice.md) covers source reuse, potion capacity, replay and isolated CPU cost. No live change.

2026-12-15 · [48 offline practice attempts and eight EMA replays](human-practice.md#audited-worker-fixture) and [16 privileged references](human-combat.md) passed their respective replay checks.

2026-12-15 · [Human practice candidate](human-practice.md#generated-slots-15-december-2026) targets existing generated starts only.

2026-12-15 · [Late deck coverage and decision audit](human-combat.md#late-decks-and-decision-audit-15-december-2026) separates human inventories from greedy picks and flags skipped search.

2026-12-15 · [PIMC-07 solver review](archive/pimc/pimc-reference-design.md) records the published benchmark, RNG access and offline replay requirements.

2026-12-15 · [Saved continuation heads and combat orientation](human-combat.md). The 2,000-start checkpoint passed reload on Omarchy and paired search started.

2026-12-15 · [Versioned combat references](human-combat.md#versioned-references-2026-12-15) compare the same attempt against separate EMA releases.

2026-12-15 · [Practice recovery](combat_practice.md), [supervised Notes host wait](archive/schema14/schema14_interfaces.md) and [first Away validation](human-combat.md).

2026-12-15 · Expanded full exports, quarantined eight newer-patch inventory discrepancies and matched 32 first encounters in isolation.

[HUM-01 to HUM-04 · 2026-12-15](human-combat.md) Started four offline workstreams. [HUM-01](human-decks.md) reconstructed loadouts, with no simulator parity claim. Five injected tests passed for the isolated S14 adapter. Omarchy can use Away mode for sequential batches. No live sampling changes.

[DISK-01 · 2026-12-15](windows-workstation.md#experiment-closeout) Retired 6.166 GiB of private intermediates and older optimizer states. Verified the retained weights and timing reports.

[CKPT-02 · 2026-12-15](archive/schema14/schema14_interfaces.md#resume-checkpoint-retention) Resumed full speed from v9920 after disk pressure. Replaced unbounded 512-generation milestones with time buckets. Preserved evaluation reports, archived weights, episode and metric logs. Verified SHA-256 for 293 cold text files after NTFS compression and kept the timing records for retired speed2–5 scratch saves.

[ARCH-13 · 2026-12-15](archive/schema14/schema14-macro.md) Enabled public routes, rest benefits and question-mark estimates at v9824 after verified backup and migration.

[RL-06 · 2026-12-15](alphadefect-comparison.md#rl-06--macro-choices-at-v9152) found HP-sensitive campfire choices and price-sensitive removal values. Verify zero-benefit rests and paired continuations before changing rewards or LR.

## 2026-12-15 · Evaluation recovery

Keep the [paired evaluator](archive/schema14/schema14_interfaces.md#evaluation-scheduling) waiting through temporary training lock gaps. Report competing process identities and allow brief cleanup after a verified supervised recycle.

## 2026-12-14 · Silent practice mix

Switched at v6528 to [act-specific practice](combat_practice.md#silent-mix-at-v6528), including generated loadouts and linked final bosses. Preserved six lanes and the pre-switch checkpoint.

## 2026-12-14 · Silent practice reference

Distinguished [synthetic boss fallback and random deck exposure](alphadefect-comparison.md#silent-practice-sampling). No change to training.

## 2026-12-14 · Full native handoff

The user requested full speed at the next desktop publication, v6048. Preserve serial desktop for future sessions.

## 2026-12-14 · Desktop memory at v6032

[Separate rollout and learning](archive/perf-legacy/perf07.md#desktop-memory-recovery-at-v6032) on desktop, reduce microbatches and keep waiting safely after repeated memory trips.

## 2026-12-14 · GPU desktop and EMA retention

Resumed GPU desktop at v5952 after a full-speed commit guard discarded 52 unpublished updates. Paired evaluations now [retain EMA actor and critic weights](archive/schema14/schema14_interfaces.md#ema-archive) independently of checkpoint rotation.

2026-12-14 - [Schema 14](archive/schema14/schema14_interfaces.md#evaluation-scheduling) at v5904 introduces generation-boundary pressure relief, a paired evaluator handshake and earlier publication during reduced operation.

2026-12-14 - [PERF-07](archive/perf-legacy/perf07.md#native-resumption) switches back to native full speed at v5728 at user request. The practice bank and phase 2 learning settings carry over.

2026-12-14 - [PERF-07](archive/perf-legacy/perf07.md#desktop-memory-recovery) lowers the desktop restart margins by 1.5 GiB each after the smaller passes were configured. Full speed and operating guards are unchanged.

2026-12-14 - [PERF-07](archive/perf-legacy/perf07.md#desktop-memory-recovery) reduces desktop target and gradient slices, releases idle host and device caches and saves every 16 updates following two commit trips after v5664.

2026-12-14 - [RL-01](combat_practice.md) adds six reserved streams with shared bounded replay, checkpoint migration and boss targets. [PERF-07](archive/perf-legacy/perf07.md) adds idle desktop working-set reclamation and guarded recovery after the v5648 RAM trip.

2026-12-14 - [PERF-07](archive/perf-legacy/perf07.md) desktop GPU mode requested for concurrent workstation use after the v5632 recovery. Check live learner overlap separately from the isolated collection result.

2026-12-14 - [Supervised learner rotation](archive/schema14/schema14_interfaces.md#recovery-watch) from v5568 adds clean process recycling at validated publications, earlier ROCm cache release under Windows commit pressure and per-update minimum headroom diagnostics. No optimizer, precision or safety threshold change.

2026-12-14 - [Schema 14 recovery](archive/schema14/schema14_interfaces.md#recovery-watch) now waits for sustained RAM and commit margins before retrying recognized memory trips. Two failed retries trigger diagnosis. The local watch was replaced at v5296 without restarting training. The incident task retains the same webhook.

2026-12-14 - [PERF-07](archive/perf-legacy/perf07.md#matched-worker-trial) resumed full speed at v5088 with overlapped native FP32 scoring and a compiled row cache. The [matched trial](evidence/perf07-trial.json) supports an optional [desktop GPU trunk](archive/schema14/schema14_interfaces.md#recovery-watch). Full-speed collection slowed on the GPU. The native actor and host remain pinned.

2026-12-14 - [EMA valuation](archive/schema14/schema14_interfaces.md#detailed-evaluation) separates the critic outputs and keeps the native candidate fixed across belt changes. Complete journals no longer require a new simulator.

2026-12-14 - [PERF-07](archive/perf-legacy/perf07.md#memory-recovery-at-v4864) recovered the published v4864 boundary with Torch-free CPU workers and stricter shard and slice validation. Added a supervised desktop mode, collection timers and [published receipts](evidence/perf07-live.json).

2026-12-14 - [PERF-07](archive/perf-legacy/perf07.md) resumed v4736 with the compiled CPU packer, flat GPU learner, accurate slice telemetry and verified fresh-game Shiv recovery.

2026-12-14 - [Schema 14 EMA](archive/schema14/schema14_interfaces.md#detailed-evaluation) adds public card, upgrade, relic and potion contrasts and receipt-checked backfill.

2026-12-14 - [Paired EMA](archive/schema14/schema14_interfaces.md#detailed-evaluation) now persists completed games and resumes after resource pressure without pausing training.

2026-12-14 - [PERF-06 recovery](archive/perf-legacy/perf06.md#live-at-v4592) verifies the original full prefix on a cached opening mismatch. STS2 Notes reads the six Schema 14 change boundaries from the canonical decision timeline.

2026-12-14 - [PERF-06 at v4592](archive/perf-legacy/perf06.md#live-at-v4592) enabled the pinned practice adapter, CPU packer, guarded single-action path, first-choice openings and mixed-precision head projections. Phase 2 continues.

2026-12-14 - [PERF-06](archive/perf-legacy/perf06.md) measured 2,765 unique decisions/s including one checkpoint over 64 phase 2 updates. Paired simulator and CPU tests support a private integrated trial. Keep the map cache, packer and forced-choice shortcut out of main.

2026-12-14 - [RL-01](archive/schema14/schema14-migration-audit.md#practice-correctness) selects first-choice-v1 at the next supervised launch. Private map saves remain disabled in main.

2026-12-14 - [Schema 14 migration audit](archive/schema14/schema14-migration-audit.md) documents checkpoint conflict protection, step-limit reporting, practice coverage and STS2 Notes corrections.

2026-12-14 - [ARCH-11 phase 2](archive/schema14/schema14_interfaces.md#phase-2) doubled rollout length and halved Adam LR at v4512. The dashboard reads the reported horizon.

2026-12-14 - [RL-01 incident](archive/schema14/schema14_interfaces.md#phase-2) rejects a new practice prefix on the specific missing Shiv ID reply during overlapped restore. Preserve strict active-game recovery.

2026-12-14 - [PIMC-06 laptop handoff](pimc-laptop-handoff.md) scopes an independent Arch Linux worker and local GUI. No workload moved or launched.

2026-12-14 - [RL-01](combat_practice.md#schema-14-selection) replaced boss priority with calibrated uncertainty, survivor HP cost and a uniform floor at v4224.

2026-12-14 - [ARCH-11](archive/schema14/schema14_interfaces.md#precision-and-collection) enabled selective BF16 projections, practice replay overlap and fewer checkpoint drains at v4144. [RL-01](combat_practice.md#paired-full-game-evaluation) restored full sampled and greedy reports with maps at v4096.

2026-12-14 - [RL-01](combat_practice.md#schema-14-live-practice) enabled single-fight practice after v4032. Added paired CPU EMA evaluation and separate practice counters. STS2 Notes displays Schema 14 diagnostics.

2026-12-14 - [ARCH-12](archive/schema14/schema14-enemies.md#combat-host-v2) migrated 24 lanes at v3920. Combat v2 retains reviving illusions, filters Hidden and appends permitted potion discards.

2026-12-14 - [ARCH-12](archive/schema14/schema14-enemies.md) checked enemy bindings and isolated a missing Illusion revival row in fast18b. No runtime change.

2026-12-14 - [Schema 14 event coverage](archive/schema14/schema14_interfaces.md#event-catalog-coverage) checks event declarations and rendered names offline. Added reviewed aliases for Mighty Wings, bath descriptions, empty slots and localized item names without changing the embedding table.

2026-12-14 - The [recovery watch](archive/schema14/schema14_interfaces.md#recovery-watch) now ignores trailing blank traceback lines when classifying a crash.

2026-12-14 - [ARCH-11 recovery watch](archive/schema14/schema14_interfaces.md#recovery-watch) adds local supervision and fault-only T3 dispatch. Fixed Stone of All Time potion labels and resumed from v32.

2026-12-14 - [ARCH-11 recovery](archive/schema14/schema14_interfaces.md#continuous-main) supports the three displayed Dagger variants and resumed from v16. The STS2 Notes live chart uses the scratch decision origin.

2026-12-14 - [ARCH-11 continuous main](archive/schema14/schema14_interfaces.md#continuous-main) adds a dedicated Schema 14 supervisor, paired training and episode journals for STS2 Notes, bounded checkpoint rotation and support for upgraded event card titles. Schema 13 remains retired.

2026-12-14 - [ARCH-11 lane overlap](archive/schema14/schema14_interfaces.md#lane-overlap-and-learner-cost) adds round-robin host dispatch, checked native inference and learner packing changes. speed15 reached 3,710 decisions/s over three warm PPO updates, 3,534/s during concurrent collection and 2,314/s across six updates including save from ready.

2026-12-14 - [ARCH-11 history and actor throughput](archive/schema14/schema14_interfaces.md#history-and-actor-throughput) adds two learned history summaries, reusable AVX-512 workspace and fast18b row references, direct pipe and compiled canonical output. The last three intervals reached 2,777 decisions/s. Schema 13 remains paused.

2026-12-14 - [ARCH-11 packed learner](archive/schema14/schema14_interfaces.md#six-generation-benchmark) completed six private updates at 1,716 decisions/s over the last three intervals. Added grouped GPU checks, pinned prefetch, sparse lane shards, packed projections, masked SDPA, shared native weights and vocabulary v7.

2026-12-14 - [ARCH-11 parallel rollout](archive/schema14/schema14_interfaces.md#parallel-rollout) adds eight actor groups, shared snapshots, numerical shards, optional AVX-512 inference, sparse public embeddings and grouped action attention. The private timing path uses a ten-million-decision EMA half-life. The user paused Schema 13 at v29640 and both recovery schedules were disabled.

2026-12-13 - [ARCH-11 initial rollout](archive/schema14/schema14_interfaces.md#staged-scratch-rollout) stages fresh CPU lanes before the GPU pause. Added rest-site actions and event card and relic variables in vocabulary v5.

2026-12-13 - [ARCH-11 GPU pilot](archive/schema14/schema14_interfaces.md#first-gpu-and-overnight-pilot) verifies a ROCm update after restore. Pin vocabulary v3, distinguish absent damage from zero and add guarded scratch blocks.

2026-12-13 - [ARCH-11 simulator](archive/schema14/schema14_interfaces.md#first-fast18b-check) passed capture and replay on four games. Recognize omitted empty lists at Neow and pin Tea Master fields in vocabulary v2.

2026-12-13 - [ARCH-11 private pipeline](archive/schema14/schema14_interfaces.md#private-pipeline) adds pinned content, simulator lanes, shared transport, native sampling, device selection and bounded overlap. Format 2 requires a frozen vocabulary. Schema 13 continues unchanged.

2026-12-13 - [ARCH-11 final CPU rerun](archive/schema14/schema14_interfaces.md#vocabulary-coverage-blocker) passed after 6284261. The fixture vocabulary misses terms in three other archives.

2026-12-13 - [ARCH-11 CPU integration](archive/schema14/schema14_interfaces.md#cpu-handoff-on-13-december-2026) checked 586 archived menus and a 24-row scratch update through disk reload. Live training unchanged.

2026-12-13 - [ARCH-11 FFN comparison](archive/perf-legacy/arch11-ffn.md) measures a 17.7% CPU cost for widening four blocks and 22.2% for five. Four blocks at 768 and five at 512 cost about the same. The replay now includes a full current-learner value pass and 8,545 nonterminal successors. No change to training.

2026-12-13 - [ARCH-11 implementation](archive/schema14/schema14_interfaces.md) started across six isolated CPU work packages. Main remains on Schema 13.

2026-12-13 - [ARCH-11](archive/schema14/schema14_design.md#scratch-learning-rate-and-rollout-growth) separates scratch learning rate from resume settings. First candidate 2e-4 with a 3e-4 stability check.

2026-12-13 - [ARCH-11](archive/schema14/schema14_design.md#learner-version-and-gradient-contract) supersedes actor-context reuse with a current-learner prepass and verifies both critic gradients on a CPU transformer. FFN 768 profiling requested.

2026-12-13 - [ARCH-11 CPU cost](archive/perf-legacy/arch11-cost.md) verifies Silent v26428, isolates deck expansion and prices a public 512-GELU policy with separate value reads. The first proposed GPU comparison uses four blocks and deck tokens at macro decisions. No launch or architecture lock.

2026-12-13 - [ARCH-11](archive/schema14/schema14_design.md#independent-gae-clocks) separates combat and macro GAE settings with identical initial decay. Three reference tests passed.

2026-12-13 - [ARCH-11](archive/schema14/schema14_design.md#post-transformer-value-interface) adds CPU reference heads and private input isolation tests. No production path changed.

2026-12-13 - [ARCH-11](archive/schema14/schema14_design.md#policy-and-critic-capacity) requires separate combat and macro policy and value MLPs with tests for continuation gradients and optimizer state.

2026-12-13 - [ARCH-11](archive/schema14/schema14_design.md#training-only-information-and-macro-credit) specifies a privileged training critic, 0.05 macro entropy, fewer optimizer steps and deck-only cost checks. Schema 13 remains unchanged.

2026-12-13 - [RL-01 routing check](combat_practice.md#head-routing-at-v26450) verified both archived heads and clarified the crossover interpretation. No live changes.

2026-12-13 - [ARCH-11 reward reference](archive/schema14/schema14_design.md#first-cpu-result) passed four CPU tests including the historical permutation panel. Offline only.

2026-12-13 - [ARCH-11](archive/schema14/schema14_design.md) prioritizes an isolated Schema 14 build from random initialization. The historical migration design remains available. No change to live training.

2026-12-13 - [ARCH-10 Test Subject audit](archive/schema13/mechanic_audit.md#test-subject-follow-up-at-v26805) checked host actions and documented discard and revival gaps. Training unchanged.

2026-12-13 - [Double-boss decline](archive/ideas-2026-12-26.md#double-boss-and-reward-credit-at-v27614) recorded. Protected v27136 and v27520 for comparison. No reward or training change.

2026-12-13 - [RL-01 crossover](combat_practice.md#first-boss-crossover) recorded 96 matched entries, 1,044 campfires and 1,891 offers. Both learning arms completed. Main resumed at v27268.

2026-12-13 - [RL-01](combat_practice.md#strength-pair-at-v25781) isolated evaluation from the private practice actor after both models reached v26450.

2026-12-13 - [RL-01](combat_practice.md#strength-pair-at-v25781) restarted the private candidate from v25781 with main paused at v27072.

2026-12-13 - [RL-01](combat_practice.md#strength-pair-at-v25781) paused after a second memory stop. Full-speed main recovered from v26881.

2026-12-13 - [RL-01 retry](combat_practice.md#strength-pair-at-v25781) excludes the first 12 updates after a memory interruption. Verified the v26881 main boundary before retry.

2026-12-13 - [RL-01](combat_practice.md#strength-pair-at-v25781) switched to 669 updates per arm before candidate launch. Desktop activity is allowed during this private comparison.

2026-12-13 - [Scaling runner](archive/pimc/pimc-scaling.md) prepared for archived combat continuations. [RL-01](combat_practice.md#strength-pair-at-v25781) records a short competing disk operation.

2026-12-13 - Linked the [first encounter report](archive/pimc/pimc-encounter-stats.md) and recorded Bayesian search tuning as a conditional proposal.

2026-12-13 - Completed the [PIMC-07 reference design](archive/pimc/pimc-reference-design.md). Select a diagnostic after the scaling pilot.

2026-12-13 - Opened [PIMC-05 through PIMC-07](archive/roadmap-2026-12-26.md#whole-fight-search-pilot) for offline preparation. RL-01 keeps the machine until its verified handoff.

2026-12-13 - Full-speed B resumed at v25747. Both monitors now restore full speed. [RL-01](combat_practice.md#strength-pair-at-v25781) started from v25781 after the two feasibility screens. Desktop optimization is deferred.

2026-12-13 - [Astra took over operational coordination](../AGENTS.md#project-coordination). Reserve Neon for explicit advisory requests. Existing scheduled monitoring and training settings remain unchanged.

2026-12-13 - [PERF-05](archive/perf-legacy/perf05.md) missed the 2,500 decisions/s target. The private screen reached 1,527/s across 12 warm intervals. Keep three active collectors.

2026-12-13 - Prepared [PERF-05](archive/perf-legacy/perf05.md) with a private memory-gated actor schedule and a read-only segment report. Main operation is unchanged.

2026-12-13 - Switched main training to [paced mode](archive/windows-workstation-2026-12-26.md#paced-training-speed) (`--half-speed`, 6 actors × 4 lanes, `schema13_tokens7.dll`, `PUBLIC_CRITIC_REFRESH=local`, `PUBLIC_DETERMINISTIC_GPU=1`) after desktop RAM stops at full speed: archived unreferenced pre-boundary orphan weights `v25598.npz`/`v25599.npz` privately under `perf04-runs/orphaned-memstop-v25525/`, verified 675 baseline at v25525–v25528 (`min_available=4.45 GiB`, `min_commit=16.48 GiB`, `max_private=5.43 GiB`), raised to `PUBLIC_PACED_DPS=2500` from v25529 (verified v25529–v25531, `min_available=5.34 GiB`, `min_commit=16.24 GiB`, `max_private=5.33 GiB`), and synced both scheduled monitors to read active paced settings from [Active Main Run](windows-workstation.md#run-settings).

2026-12-13 - Added an optional [paced speed ceiling](archive/windows-workstation-2026-12-26.md#paced-training-speed) and per-update target telemetry. Existing launches keep their default rate.

2026-12-13 - Activated [CKPT-01 eight-hour lag-safe checkpoint pruning](archive/schema13/schema13-checkpoint-retention.md#offline-retention-for-an-ordinary-ema-pause) in steps 2 and 4 of the existing 2h EMA scheduled task (`prompt SHA-256` `a09d3444...`, all safety guards and schedule unchanged, skip prune if EMA eval fails).

2026-12-13 - [RL-01 selection screen](combat_practice.md) passed from v25519 under full-speed B and local critic refresh (`selection-25519`, 72.4% weighted `[p(1-p)]^3` draws, Act 3 Boss 1+2 share of practice fights 35.2% to 59.6%, −0.08 pp encounter diff, 101.7% speed, Brier 0.0450). Main resumed and verified through v25521.

2026-12-13 - Verified [CKPT-01 offline retention](archive/schema13/schema13-checkpoint-retention.md#offline-retention-for-an-ordinary-ema-pause) on three copied checkpoints. The main dry run retained all 74 boundaries at v25519. Scheduled jobs stayed unchanged.

2026-12-13 - [RL-01 volume screen](combat_practice.md) passed from v25395 under full-speed B and local critic refresh (`volume-25395b`, +12.64 pp encounter share, 100% lane utilization, 11.09% fresh macro loss, 101.1% speed, 464 vs 26 completed encounter fights). Main resumed and verified through v25397.

2026-12-13 - Established a [single project handoff](../PROJECT_STATUS.md), assigned operations to Neon and recorded approval for the short RL-01 exposure test.

2026-12-13 - Prepared [RL-01](archive/schema13/private-learning.md#plan-and-reproduce) for a verified fresh main boundary and the approved refresh03 configuration. Added offline checks and [critic and cut reporting](combat_practice.md#read-the-result). Live input verification requires the exclusive window.

2026-12-13 - Recovered 8.12 GiB from retired performance labs, resumed at v25192 and verified the [read-only checkpoint preview](archive/schema13/schema13-checkpoint-retention.md#eight-hour-preview-on-13-december-2026).

2026-12-13 - [REG-07](archive/schema13/reg07-local.md) retained 1x. No GA2 or GA4 arm met the reversal gate on the repeated v18583 rollout. The separate Adam decay check stopped during a disk hold.

2026-12-13 - [REG-08 policy follow-up](archive/schema13/reg08-policy.md) verified 29 retained main pairs after the restart. Kept clipping and update frequency. The consecutive reader passed offline replay and remains inactive.

2026-12-13 - [DOC-01](archive/schema13/doc01.md) compared two independent reviews of the policy alarm question. Kept navigation guidance optional after one pair showed no input saving.

2026-12-13 - Added [post-update choice diagnostics](policy-diagnostics.md) for RL-03 and refreshed the private source pins. Retained raw entropy, PPO objectives and diagnostic cadence.

2026-12-13 - Added [targeted searches for new agents](README.md) with examples for experiment decisions and PPO code.

2026-12-13 - [PIMC-04](archive/pimc/pimc-quality-v22016.md#conditional-plan-results) confirmed 10 of 256 positions against a minimum of 13. Retained standard play and archived [PIMC-03 diagnostics](archive/pimc/pimc-quality-v22016.md#what-the-independent-replay-established) separately from the interrupted comparison.

2026-12-13 - [Matched the diagnostic replay](archive/pimc/pimc-quality-v22016.md#matched-prefix-and-independent-pilot) and admitted independent PIMC-04 blocks. Kept the interrupted routing panel closed.

2026-12-13 - Separated physical and commit limits for the [single-worker PIMC diagnostic](archive/pimc/pimc-quality-v22016.md#single-worker-beside-training). Added direct memory sampling for both private hosts and the worker.

2026-12-13 - Made [continuous training](windows-workstation.md#run-settings) the operating rule. Temporary pauses require a verified restart even if the side job fails, subject to all safety checks and user holds.

2026-12-13 - [PIMC-03 follow-up](archive/pimc/pimc-quality-v22016.md#separate-follow-up-on-13-december-2026) deferred by the RAM preflight. PIMC-04 has synthetic checks only. Training continued independently.

2026-12-13 - Prepared the [private prefix diagnostic and conditional card study](archive/pimc/pimc-quality-v22016.md#separate-follow-up-on-13-december-2026). Kept the interrupted full games separate from the frozen positions.

2026-12-13 - Continued from v21618 after the [combined GPU and restart checks](archive/perf-legacy/perf04.md). Enabled [local critic refresh](archive/schema13/reg08-refresh.md) and preserved both rollback weights and optimizer state. No strength result yet.

2026-12-13 - Declined the [overnight start](archive/perf-legacy/perf04.md#overnight-handoff) after quick01 failed. Verified both monitors and retained the original v21618 pause.

2026-12-13 - Corrected the pre-fight Adam entry count in the [private startup check](archive/perf-legacy/perf04.md). The first pilot stopped before training and the manual pause remains in place.

2026-12-13 - [PIMC-03](archive/pimc/pimc-quality-v22016.md#interrupted-before-intervention) stopped on a prefix mismatch after 1,374 complete triples. Added a descriptive audit and a private replay tracer. Keep standard search.

2026-12-13 - [REG-08 local refresh](archive/schema13/reg08-refresh.md#local-gpu-result) passed the private GPU screen. Value reversal fell sharply while most policy retracing remained. No live adoption.

2026-12-13 - [PIMC-03](archive/pimc/pimc-quality-v22016.md#pimc-03-allocation-check) restarted after distinguishing remembered-order skips from gameplay differences. Deferred [PIMC-04](archive/pimc/pimc-quality-v22016.md#pimc-04-conditional-card-sequence-pilot) for REG-08 after synthetic checks.

2026-12-13 - Registered the [PIMC-04 conditional sequence pilot](archive/pimc/pimc-quality-v22016.md#pimc-04-conditional-card-sequence-pilot) for any unused PIMC CPU window.

2026-12-13 - [PIMC-02](archive/pimc/pimc-quality-v22016.md) tied standard search on Act 3 wins. Registered a separate [PIMC-03](archive/pimc/pimc-quality-v22016.md#pimc-03-allocation-check) boss allocation test.

2026-12-13 - Registered [PIMC-02](archive/pimc/pimc-quality-v22016.md) to test individual combat choices on independent worlds.

2026-12-13 - Advanced the single [REG-07 CPU run](archive/schema13/private-learning.md#learning-rate-follow-up) to 00:11:20 CET after confirmed PIMC release. Added per-panel diagnostic logs. The overnight training handoff remains unchanged.

2026-12-13 - Closed [PIMC-01](archive/pimc/pimc-budget-v22016.md) with 12,288 completed games. Preserve the standard reference. The two private variants cut time per search by 22.65% and 15.01%.

2026-12-12 - Reopened [REG-07](archive/schema13/private-learning.md#learning-rate-follow-up) for a conditional four-arm CPU comparison after PIMC. No change to overnight training.

2026-12-12 - Restarted [PIMC-01](archive/pimc/pimc-budget-v22016.md) on an isolated host after reproducing a lost public ticket variable.

2026-12-12 - Registered [PIMC-01](archive/pimc/pimc-budget-v22016.md) for early stopping and a separate Act 2 schedule on fresh paired games.

2026-12-12 - Added an offline [REG-06 breakdown by losing stage](archive/schema13/schema13-campfire-swap.md#where-paired-wins-changed) and counted shared wins and losses without rerunning games.

2026-12-12 - Prepared [REG-08](archive/schema13/reg08-refresh.md) for private local and full critic refresh with replay and real cut observations. Eleven CPU tests passed, including exact synthetic control parity. No training or scheduling changes.

2026-12-12 - Expanded [private value diagnostics](archive/schema13/private-learning.md#diagnostic-coverage) to all lanes with absolute gap measurements. Archived acc4b results are unchanged.

2026-12-12 - Prepared [REG-09](archive/schema13/reg09-vtrace.md) for private value targets with separate GAE and unit-weight controls. All 22 CPU tests passed. Historical scoring and training remain deferred.

2026-12-12 - Retained 1x after the [REG-07 private pilot](archive/schema13/private-learning.md#reg-07-result). Documented the [selective codec35 estimate](archive/pimc/pimc-teacher-fast18b.md#selective-routing).

2026-12-12 - Registered the [REG-07 4x pilot](archive/schema13/private-learning.md) with full diagnostics and restored the [overnight launcher](archive/perf-legacy/perf04.md) through Windows Task Scheduler. No main changes.

2026-12-12 - Added the [private pair runner](archive/schema13/private-learning.md) for REG-07 accumulation and RL-01 combat practice. The 1x CPU control reproduced the original learner on synthetic data. Checked both speed plans without starting a GPU job. No main changes.

2026-12-12 - Verified the [standalone fast18b teacher](archive/pimc/pimc-teacher-fast18b.md) on 96 questions and ten targets. The private iterator matched all 1,120 calls and changed steps per CPU-second by +4.17%. Keep codec35 private and retain T. No change to training or services.

2026-12-12 - Closed [REG-06](archive/schema13/schema13-campfire-swap.md#result) after 192 exact control reproductions and 8,192 full-game evaluations across 4,096 seeds. A's menus gained 43 wins for v21618. Replacing A's menus with v21618's cost A 75 wins. Test on untouched seeds before considering changes.

2026-12-12 - Ranked [learning priorities](archive/roadmap-2026-12-26.md#learning-priorities), added REG-07 as an accumulation hypothesis and clarified the conditional PERF-04 restart. No new runs or live changes.

2026-12-12 - Replaced the scheduled crossover with [PERF-04 quick checks](archive/perf-legacy/perf04.md) and a conditional 01:36 CET review. Preserve v21618 and monitor the first full-speed segment. No main launch yet.

2026-12-12 - Reopened [PERF-02](archive/pimc/pimc-teacher-fast18b.md) for a separate CPU teacher and the predefined private iterator test only. No live changes.

2026-12-12 - Closed the [ARCH-08 comparison beyond Smith](archive/schema13/schema13-strategy-recovery.md). Only Elite choice reversed in both continuations under the fixed rule. Shop and draft changes remain exploratory. Published paired probabilities and a CPU check of all 12 changes. No change to training.

2026-12-12 - [EI-01](archive/schema13/ei-shadow.md) retained FIFO after a three-way offline comparison with changing policies. Priority cut wait 36.5% with extra polls, but random admission yielded more locked passes per proposal CPU second in both conditions. Safety and lost training time remain unknown.

2026-12-12 - Closed [REG-05](archive/schema13/schema13-ema-v22016.md). A v22016 won 472/4,096, up 5.42 percentage points from the paused EMA. Prioritize independent ordinary-PPO replication. The comparison with the hour endpoint was inconclusive.

2026-12-12 - Moved the [private crossover](archive/perf-legacy/perf04.md) to 01:30 CET on 13 December and its review to 04:32. Continue at full speed after a successful handoff without a scheduled morning pause.

2026-12-12 - A single conditional [overnight handoff](archive/perf-legacy/perf04.md#overnight-handoff) is authorized after the private comparison. Both monitors defer to its lock. Main is still paused pending review.

2026-12-12 - Registered the [EI-01 offline shadow comparison](archive/schema13/ei-shadow.md) with a random selector, changing frozen policies, delayed checks and equal proposal CPU allowances.

2026-12-12 - Preregistered [REG-06](archive/schema13/schema13-campfire-swap.md) for two rest-site menu exchanges on 4,096 paired seeds. The [collector](../scripts/archive/schema13/reg06_campfire.py) checks both frozen controls first and prioritizes transferring A's menu to the paused player. The [analysis](../scripts/archive/schema13/reg06_report.py) keeps each game intact in paired resampling.

2026-12-12 - Registered the [REG-05 intermediate EMA comparison](archive/schema13/schema13-ema-v22016.md) on the REG-04 seeds. Only A v22016 may collect new evaluation receipts.

2026-12-12 - [RL-01](combat_practice.md#native-restore-results) passed its follow-up CPU window. Both fixture starts reproduced the win. Two separate v21618 starts matched all 55 commands and both saved boundaries. The private volume A/B is ready for separate approval.

2026-12-12 - [PERF-04](archive/perf-legacy/perf04.md) verified the pinned v21618 manual pause text and passed preflight. One private crossover is scheduled. No main restart or promotion.

2026-12-12 - Closed [ARCH-09](archive/schema14/schema14_deck.md#historical-continuations) after reproducing 24 early card decisions and linking 192 historical continuations. One repeated Echoing Slash loss on a single seed does not justify a native port.

2026-12-12 - [RL-01](combat_practice.md) verified the private plan and saved training sources at v21618. Added embedded seed, map prefix and macro count checks. All 31 offline cases passed. The machine was busy during the CPU window, so the two-boss engine check and the volume pair remain pending.

2026-12-12 - [CKPT-01](archive/schema13/schema13-checkpoint-retention.md#test-matrix) verified the offline restart review in 84 monitor cases and 15 inventory cases. Both monitors can misinterpret an earlier EMA stop. Proposed joint safeguards remain offline.

2026-12-12 - [REG-04](archive/schema13/schema13-ppo-start.md#timing-and-persistence) traced the recovery through both private hours and found increased SMITH preference by v22016. Retain ordinary PPO. Check that intermediate EMA separately before replication. Main remains paused.

2026-12-12 - [ARCH-09](archive/schema14/schema14_deck.md#neutral-start-and-order) matched v21618 at zero initialization on 55 offers. Freezing the direct deck contribution preserved all order-sensitive first choices. Defer a native port.

2026-12-12 - Added the read-only [DISK-01 inventory and budget](archive/windows-workstation-2026-12-26.md#plan-a-private-job). Verified archive accounting and measured temporary logs separately from retained results. No scheduled action or restart changed.

2026-12-12 - [EI-01](archive/schema13/expert_bridge.md#ei-01-queue-results) cut simulated queue wait 77% normally and 80% under disruption. Advance priority to a separate shadow comparison with FIFO. EI-02 now measures actual age, delay, policy drift and verified yield. Training stays disabled.

2026-12-12 - [RL-04](archive/schema13/regression_watch.md#decision-after-independent-validation) retained manual comparisons. All 730 candidate win checks across three older runs lacked enough expected wins. Independent false alarm risk and warning time remain unknown.

2026-12-12 - Closed [REG-03](archive/schema13/credit_trial.md) after four archived panels. Both reserved error intervals included zero and raw advantage variance exceeded the limit in both directions. Keep the existing trace. No training trial.

2026-12-12 - Defined the [RL-01 restore decision](combat_practice.md#restore-decision) for the private fixture and both saved v21618 boss positions. The volume pair still requires separate approval.

2026-12-12 - Fixed the [ARCH-09 offer protocol](archive/schema14/schema14_deck.md#independent-offer-protocol) before scoring the paused policy. Keep historical branch outcomes separate until the original inputs are verified.

2026-12-12 - Defined the [EI-01 offline comparison](archive/schema13/expert_bridge.md#ei-01-queue-decision-before-testing) of queue wait and advice relevance under delayed delivery. Both training and teacher integration stay disabled.

2026-12-12 - Fixed the [REG-03 archive comparison](archive/schema13/credit_trial.md) at macro lambda 0.99 for two reserved panels. Keep development games separate and check seed identities before scoring.

2026-12-12 - [BUG-02](archive/schema13/schema13-combat-stall.md#losing-the-last-attack-against-spectral-knight) verified three missed combat wins by playing Neutralize at the original decision. Preserved all five capped outcomes in the primary evaluation.

2026-12-12 - [REG-04](archive/schema13/schema13-ppo-start.md) matched the paused EMA to both hour endpoints and reproduced all five capped games. Retain ordinary PPO for the [proposed throughput crossover](archive/perf-legacy/perf04.md). Main remains paused.

2026-12-12 - Prepared [RL-01 dedicated combat practice](combat_practice.md) with separate volume and selection comparisons, macro decision counts and per-enemy outcomes. All 23 offline checks passed. Native and training trials remain pending.

2026-12-12 - [ARCH-10](archive/schema13/mechanic_audit.md) traced public mechanics through 3,099 archived candidates. An optional intent array separated five constructed Weak variants. Keep it offline pending independent evidence that the extra information matters.

2026-12-12 - [RL-04](archive/schema13/regression_watch.md) confirmed a historical win loss at v20698 using completed blocks only. The earlier v19930 warning expired. Retained the rule for offline investigation pending independent calibration.

2026-12-12 - Verified the [EI-02 advice bridge](archive/schema13/expert_bridge.md) on synthetic fixtures. One CPU step responded to a correction against the student's third move. Off and shadow matched control. EI-01 remains a prerequisite for training.

2026-12-12 - [One-hour PPO comparison](archive/schema13/schema13-ppo-strength.md#result-after-one-hour-per-arm) completed. A won 446/4,096 and B won 465/4,096. B minus A was +0.46 percentage points (paired 95% interval [−0.68, +1.64]). The result is inconclusive. Main remains paused.

2026-12-12 - Prepared the [PERF-04 private crossover](archive/perf-legacy/perf04.md) with one objective per experiment, paired orders, restart checks and independent reporting. Both dry runs and eight fixture tests passed. No sustained trial ran.

2026-12-12 - Added the isolated [RL-05 campfire replay and export harness](archive/schema13/counterfactual.md). Synthetic checks passed. Engine replay and the effect on wins remain untested.

2026-12-12 - Verified the [ARCH-09 contextual deck query](archive/schema14/schema14_deck.md) on CPU with a neutral raw and EMA import, a candidate-only control and public ARCH-08 cases. Native parity and strength remain open.

2026-12-12 - Registered offline implementation work for targeted practice, verified search advice, mechanics coverage and regression warnings. [Scope and limits](archive/roadmap-2026-12-26.md#review-of-12-december-2026).

2026-12-12 - Verified the [REG-03 offline control](archive/schema13/credit_trial.md) and separate macro trace and delayed outcome calculations on synthetic lanes. The learner is unchanged.

2026-12-12 - Started isolated development of ARCH-09, RL-05, REG-03 and the PERF-04 launcher. [Implementation scope](archive/roadmap-2026-12-26.md#review-of-12-december-2026) excludes new training runs and performance measurements.

2026-12-12 - Planned [PERF-04](archive/schema13/performance-v21618.md#perf-04-follow-up-before-activation) to verify the combined full-speed options after the strength evaluation. The original benchmarks remain historical and the saved main settings are unchanged.

2026-12-12 - Locked the [private PPO strength protocol](archive/schema13/schema13-ppo-strength.md) before either arm. Each gets one hour from first dispatch and one EMA endpoint on 4,096 new paired seeds. Main remains paused.

2026-12-12 - [Seven frozen players](archive/schema13/schema13-checkpoint-comparison.md#results-at-the-pause) completed 2,048 common seeds each. v18583 leads v21618 under both raw and EMA weights. Keep v18583 as the strength benchmark and v21618 as the intact control for a possible [PPO test](archive/schema13/schema13-ppo-cost.md#decision-rule). Main remains paused.

2026-12-12 - The [Act 3 crossover](archive/schema13/schema13-boss-crossover.md#swapping-combat-policies) found a 32-win gap in 2,048 paired games. It followed the player outside both boss fights. The [campfire analysis](archive/schema13/schema13-boss-crossover.md#identical-legal-menus-by-act-and-arrival-health) separates each policy's offers by act and health and accounts for multiple offers per seed. No policy was changed.

2026-12-12 - [Two private timing pairs](archive/schema13/schema13-ppo-cost.md#timing-results-at-v21618) measured a 4.63% throughput loss from the new PPO reference. The [full model paths](archive/schema13/schema13-ppo-cost.md#stability-results) show less reversal of combat choices in both orders. The value oscillation persisted. Main stayed paused.

2026-12-12 - Expanded the [research backlog](ideas.md) with decision criteria, evidence and cost estimates. Added the [Schema 14 proposal](archive/schema14/schema14_design.md) and [AlphaDefect comparison](alphadefect-comparison.md). The [agent guide](../AGENTS.md#documentation-rules) now requires recording relevant discoveries across assignments. No experiment was activated.

2026-12-12 - Specified [two private timing pairs and a frozen stability check](archive/schema13/schema13-ppo-cost.md) for the separate PPO reference. Both orders retain the original one-generation delay.

2026-12-12 - A [fixed learner reference for PPO clipping](archive/schema13/schema13-ppo-reference.md#results-of-the-matched-reference-trial) reduced policy reversal on both matched combat panels. Verified all 96 control steps and tested the separate implementation on CPU. The main learner is unchanged.

2026-12-12 - Split [campfire probabilities by act and HP](archive/schema13/schema13-boss-crossover.md#rest-preferences-at-high-hp) using the existing choices. The first 512 paired seeds retained all earlier results.

2026-12-12 - [Two private 48-step updates](archive/schema13/schema13-critic-update.md#two-complete-updates) separated combat value reversal from policy movement. Changing the critic labels left 73–79% of the earlier policy gap retraced.

2026-12-12 - [Rehearsed seven recent checkpoints](archive/schema13/schema13-resume-readiness.md). All 168 open games restored on the target host. Four complete lagged publications and fourteen temporary aligned starts returned the expected first actor on CPU.

2026-12-12 - [CKPT-01](archive/schema13/schema13-checkpoint-retention.md) replaced scheduled EMA cleanup with a read-only check. Four main boundaries retained both policies, and a complete v10941 archive survived separately. Future publications record the protocol and optimizer hash. No original files were changed.

2026-12-12 - [The clipped PPO objective](archive/schema13/schema13-ppo-reference.md) increased toward the earlier actor on eight of eight frozen comparisons. Specified a paired CPU test of a separate clipping reference with the original sampling correction.

2026-12-12 - [ARCH-08 compared eight checkpoints](archive/schema13/schema13-strategy-history.md) on 113 unchanged menus and 14 fixed cases. Mean Act 1–2 skip probability increased from v19903 to v21618 in raw and EMA. The two REG-01 pairs moved in opposite directions. Test close card offers independently before drawing conclusions about wins.

2026-12-12 - [AUX-01 matched all 12 v21292 actor blocks](archive/schema13/schema13-aux-coverage.md#actor-validation-at-v21292). The actor emitted 17,189 direct and 487 delayed win labels for 24,576 decisions. The full gradient trace remains separate from REG-02.

2026-12-12 - Verified [first-minibatch estimates](archive/schema13/schema13-critic-update.md#sampling-results) against four complete private batches. The value shifts exceeded the sampling errors. Macro policy estimates need aggregation over multiple updates.

2026-12-12 - Prepared a [first-minibatch check](archive/schema13/schema13-critic-update.md#how-much-can-the-first-minibatch-tell-us) on archived decisions and an observation of the ratios used during the private CPU updates. The control matched fitted parameters exactly with and without collecting the scores.

2026-12-12 - Fixed the [raw and EMA restart comparison](archive/schema13/schema13-checkpoint-comparison.md) before collecting five additional arms. Added cross-runner controls and simultaneous bounds across 14 paired win differences. Both crossover controls matched all 256 recorded trajectories with menu scoring enabled.

2026-12-12 - Confirmed [fewer wins in both frozen raw comparisons](archive/schema13/schema13-win-trend.md#frozen-checkpoints). Both used the same host and upgrade rule. The later players lost 66 net wins on 2,048 paired seeds. The largest shortfall in players reaching a milestone was at the end of Act 2.

2026-12-12 - Prepared a [same-menu comparison](archive/schema13/schema13-boss-crossover.md#identical-campfires-and-card-offers) during the frozen boss study. Its only inputs are observed menus after choosing, with no additional sampling.

2026-12-12 - [AUX-01](archive/schema13/schema13-aux-coverage.md) reconstructed long-term label coverage on three frozen panels and pre-fight weighting across 508 historical updates. Added opt-in CPU diagnostics for every minibatch. The synthetic control reproduced both Adam states. Main training remains paused and unchanged.

2026-12-12 - Added the [ARCH-08 offline decision panel](archive/schema13/schema13-strategy.md). Three four-cell tests separate input sensitivity from preference changes. A route pair reproduces a known encoding collision. Trained checkpoint comparisons remain pending.

2026-12-12 - Added the [direct paired contrast between early play and boss decisions](archive/schema13/schema13-boss-crossover.md#additional-diagnostic-comparisons) and a same-enemy resource check before the new panel. Rechecked the identity control with the extended report.

2026-12-12 - Prepared a [private two-epoch CPU comparison](archive/schema13/schema13-critic-update.md) of three sets of critic labels at fixed PPO inputs. Verified the optimizer permutations against the records for v21293 and v21504.

2026-12-12 - [Rechecked fresh wins through v21618 and compared every remaining pair of adjacent checkpoints after v21228](archive/schema13/schema13-critic-timeline.md). The last 24 updates did not materially change the estimate. Both reporting parities showed a decline.

2026-12-12 - [One private CPU Adam step](archive/schema13/schema13-critic-step.md) isolated the effects of refreshing value labels. Gradient clipping changed appreciably while all 220 non-forced first choices stayed fixed. No weights were saved or activated.

2026-12-12 - Fixed the [eight-way Act 3 boss comparison](archive/schema13/schema13-boss-crossover.md) before measuring the new panel. The assignment controls passed on separate seeds. The original decline endpoint and paused training run are unchanged.

2026-12-12 - Set a 10 GiB planning reserve for new storage-heavy experiments and document [lossless storage management](windows-workstation.md#experiment-storage). The live supervisor is unchanged.

2026-12-12 - [Main paused at v21618](windows-workstation.md#run-settings) to investigate the drop in fresh wins. The supervisor recorded a normal user stop and the current and previous weight hashes passed the boundary check. The user will decide when to resume. Transparent compression of archived files freed about 5.36 GiB with content hashes verified. No checkpoints were removed during cleanup.

This is a selective history for Schema 13. For current settings use [Active Main Run](windows-workstation.md#run-settings). An earlier experiment result does not prescribe a later configuration.

| Checkpoint | Decision and reason | Record |
| --- | --- | --- |
| v0 | Start from the converted Schema 12 v9345 EMA after checking model parity. Reset Adam. Keep the earlier failed reward run separate. | [Design](archive/schema13/schema13_design.md) |
| v10941–11197 | Compare the Act 1 elite bonus with zero. Continue the bonus temporarily. | [Run history](windows-workstation.md#run-settings) |
| v11801 | Switch combat and macro discounting to 1.0. Preserve earlier evaluation protocols. | [Search compatibility](archive/pimc/pimc_v2_design.md) |
| v11849 | Admit high-loss and fatal encounters from all acts. Play the Act 3 pair through the second boss. | [Practice audit](archive/schema13/silent-training-v17941.md) |
| v12754 | The larger wall-time batch arm won 52/576 versus 40/576. The paired 95% difference interval was −0.52 to +4.86 points. The prespecified rule kept control. | Local report `artifacts/batch-walltime-ab/20261210-234317/report.json` |
| v15808 | Later batch settings increased generation size. This was a separate adoption decision. | [Run history](windows-workstation.md#run-settings) |
| v16538 | Enable online pre-fight supervision from fresh map decisions. | [Architecture](architecture.md) |
| v17111 | Remove the temporary Act 1 elite reward. | [Live reward record](windows-workstation.md#run-settings) |
| v17408–17664 | Pilot observation changes and action priors. Keep them isolated while evidence is inconclusive. | [Follow-up](archive/schema13/schema13-followup-v17664.md) |
| v17535–17719 | Introduce shared memory and sparse transfer. | [Throughput history](archive/schema13/schema13-throughput-v19142.md) |
| v17920 onward | Test PIMC advice outside the main learner. | [Prototype](archive/pimc/pimc-feedback-v17920.md) |
| v19926 | Require a valid upgrade after selecting Smith to stop cancellation loops. | [Campfires](archive/schema13/schema13-campfire.md) |
| v20492 | Adopt the fast17 training host and inline save transfer. | [Measurements](archive/schema13/schema13-throughput-v19142.md) |
| v20787 | Change full-speed actor layout and GPU lookup. Keep paced layout separate. | [Measurements](archive/schema13/schema13-throughput-v19142.md) |
| v21082–21132 | Confirm a lower fresh win rate after the original cutoff and start a read-only check on consecutive raw and EMA estimates. | [Win audit](archive/schema13/schema13-win-trend.md), [critic stability](archive/schema13/schema13-critic-stability.md) |
| v21161 | Use public row references at full speed after a paired 3.15% end-to-end gain. Keep ordinary replies for paced training and search. | [Training and equal-budget PIMC](archive/schema13/row-transport-v21161.md) |
| v21164–21228 | Confirm alternation of raw values on fixed positions. Compare behavior with both the pre-update and post-update policy. Continue investigating bootstrap targets without changing main. | [Value stability](archive/schema13/schema13-critic-stability.md), [EMA hybrids](archive/schema13/schema13-win-trend.md#what-changed-when-the-two-players-split-the-game) |
| v21293 | Verify 671 legal upgrades after the host change. Keep measuring fresh wins after an inconclusive three-win increase on the scheduled EMA panel. | [Campfires](archive/schema13/schema13-campfire.md#recorded-smith-menus), [Scheduled evaluation](archive/schema13/schema13-win-trend.md#next-scheduled-evaluation) |
| v21338 | Fresh wins recovered over 256 updates. Keep the live targets unchanged. Two private batches reproduced the alternating value gap in combat targets, and a selective refresh at combat exits disturbed policy advantages. | [Fresh games](archive/schema13/schema13-win-trend.md#fresh-runs-only), [Credit assignment](archive/schema13/schema13-critic-stability.md#effects-on-policy-training) |
| v21338 follow-up | Reserve a third batch from v21292 to test whether scoring the first decision of each new combat or macro span and every 32 decisions thereafter approximates a full value refresh. | [Development study](archive/schema13/schema13-critic-refresh.md) |
| v21292 held-out batch | Restrict future partial refresh work to critic labels. Local corrections closely approximated the full combat targets but left substantial errors in advantages. | [Reserved check](archive/schema13/schema13-critic-refresh.md#held-out-result) |
| v21594 | Confirm the fresh win decline at the original 1,024-update cutoff. Follow up both late boss transitions with paired frozen policies. | [Stage differences](archive/schema13/schema13-win-trend.md#what-changed-across-the-full-follow-up) |
| v21618 PPO review | Close PERF-01. Add optional early shard reads for full-speed overlap. Three load-matched pairs gained 2.74% with higher private memory. Preserve the manual pause and the paced path. | [Training and memory](archive/schema13/ppo-closeout-v21618.md) |
| v21618 performance handoff | Close the training study and hand off the paused search pilot. Keep the saved launch and search service unchanged. | [Decisions and reopening conditions](archive/schema13/performance-v21618.md) |
| v21618 PIMC review | Pause PERF-02 before ordinary closure. Record the original restore comparison and a correctness-only follow-up on the encounter iterator. | [Search and teaching costs](archive/pimc/pimc-closeout-v21618.md) |
| v21618 combat search | Keep optional bounded public frame and transformer reuse. All 1,152 fixed-budget searches and 768 teacher calls agreed across variants. The saved training and service settings remain unchanged. | [Cost, controls and implementation](archive/schema13/search-reuse-v21618.md) |
| v21618 full-speed follow-up | Measure +4.57% for direct replies plus a gradient gather on shared weights. Keep the saved launch unchanged. Separate loaded search screens from reserved comparisons. | [Collection and learning](archive/schema13/learner-overlap-v21618.md) |
| v21618 private comparisons | Verify shared actor weights with a live learner in separate copies, enable direct replies for compatible PIMC sessions and add an optional packed gradient path. Keep main paused. | [Matched trials](archive/schema13/paired-throughput-v21618.md) |
| v21618 performance study | Add optional shared weight panels and a cancellable private reply reader. Separate concurrent search costs from isolated tests and retain the saved settings. | [PPO and PIMC](archive/schema13/shared-panels-v21618.md) |

On 12 December, the [research review](roadmap.md) reopened ARCH-02 and ARCH-03 for analysis. The pilots showed behavioral changes but did not establish the effect on full wins. Main training remains unchanged by this decision.

Use [the register](experiments/README.md) to follow up unfinished work. For a later change, record the checkpoint, rationale and link to a result or reproducible test.

The [fixed-offset review](archive/schema13/action-priors.md) found substantial adaptation in one short pilot. ARCH-02 and ARCH-03 move to planned diagnostics. No training change was made.

The v21248 [offset diagnostic](archive/schema13/action-priors.md) separates type and menu effects. [EMA-01](evaluation.md) adds offline shadow preparation. No live weights changed.

2026-12-12 - Prioritize [ARCH-03](archive/schema13/action-priors.md) before ARCH-02. Menu order systematically favors Strike in several contexts. Preserving strength is sufficient for removal once the acceptable loss margin is set and tested. Main is unchanged.

2026-12-12 - Prepared [two independent withdrawal stages](archive/schema13/action-priors.md) with checkpoint metadata, behavior checks and rollback archives. Both remain disabled. CPU checks verify transport and action ordering. Recovery and strength remain unmeasured.
