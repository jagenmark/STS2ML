# PERF-08 · Schema 14 memory and recovery

## Decision and budget

Measure training memory and end-to-end decisions per second separately for full native and serial GPU desktop. Compare the same offsets from a cold supervisor launch, including collection, upload, learner work, save and supervised restart. The targets are 2 GiB less peak physical memory in full mode, 3 GiB less in desktop mode, at least 95% of the respective wall rate and a full rotation with no guard trip through restart. Aim for 4,500 unique decisions/s at full speed. Report evaluation and pressure windows separately. No gameplay, model, rollout, mix, numerical schedule or guard changes. Keep the [active mode](../../windows-workstation.md#run-settings) until a switch is requested.

Use the existing supervisor for live evidence. Run only bounded, single-threaded CPU checks on frozen data when headroom allows. Never run another GPU job, compete for a recovery window or open or close user applications. Stop probes on a resource conflict or parity failure. Preserve the [watcher](schema14_interfaces.md#recovery-watch), publication and integrity rules. Keep the last verified path if evidence is inconclusive. A desktop claim needs a separately approved live window including the actual foreground workload.

**Decision after v14080.** Keep full native, the [restored trim grid](#natural-handoff-at-v13504) and both recovery gates. The [matched 192 updates](#matched-192-updates-from-v13888) passed all three publications and restart at 3,941 decisions/s. Adjusted peak RAM draw was 2.253 GiB below v12352, which used an older model and an intrusive heap scan. The same-model comparison through 128 updates shows no material physical saving. The three timed rotations together retained 94.03% of the historical wall rate for their mix of lengths. Neither the 2 GiB reduction against the original trainer nor a sustained 95% rate is established. The [desktop budget](#foreground-budget-for-a-future-desktop-request) uses actual failures. A desktop rotation under foreground load remains unmeasured.

## Baseline

At v12208 the trainer had published and entered the next collection when available physical memory fell to 3.995 GiB. Free Windows commit was 15.339 GiB and disk space was 31.661 GiB. The watch correctly waited after trainer exit. Around 22:11 UTC on 15 December, free RAM remained about 14.4 GiB without the trainer. The full recovery gate therefore could not admit another launch. No supervisor remained behind the old PID file. The paired evaluator waited for the training lock.

Eight GPU desktop launches on 15 December from v12160 or v12176 hit the physical guard. The v12160 launch at 21:43:02 CET published v12176. The remaining two completed updates were provisional. The earlier attempts and abandoned tails measure pressure only. Read the ordered segment journal and published pointer before counting decisions. An input vN records the completion of vN+1.

## Recovery at v12224

The cold v12208 launch at 23:15:41 CET completed its first three updates with the scheduled evaluation lease. It published v12224, completed v12238 and stopped on the next update at 3.963 GiB available with 15.767 GiB commit free. Discard its unpublished tail. After the four-sample gate the watch relaunched at 23:29:18. An independent failure then prevented recovery. All six active practice lanes had the v1 contract, and the newly loaded code started lane 0 with v2. The single saved choice matched, but the complete final snapshot did not. [Practice](../../combat_practice.md) now validates and keeps the original version before any replay choice. Unknown versions, invalid indices, divergent prefixes, menus and boundaries remain fatal.

The private opt4 packer in artifacts/perf06-s14-20261215-opt4 uses the original compiler path and the same five source checks as opt3. The compiled module identifier is `_schema14_cpu_cd8264c7087d722818af`. The SHA-256 of its CPython 3.11 binary is `7797032fe746bc01d9915d4e10194f4fc3b1024f7d9fdaafae5f8cf1911787e0`. Keep both local bundles and their matching source bytes. Never bypass source verification. No change to the native FP32 actor or the pinned simulator.

Two nested functions shared a Cython closure that retained a public frame until cyclic collection. A rollout defers that collection. Moving the resolver to module scope removes the cycle. With GC deferred, the compiled menu test now releases a weak reference before the next decision. The archived action check covered 586 menus. The shard reader still validates frame lengths and CRCs. Separate metadata, flag and bulk allocations let the learner release each set of source features as soon as its flat rows have been copied. The writer fills a fixed-size view of the existing wire format.

The worker also closes every completed collection generator after receiving all sibling outcomes and before handing off any lane. This lets a consumed lane release its rows before encoding the next. A weak-reference test checks each handoff and still requires all sibling outcomes before the first checkpoint. New worker processes pick up this change. It does not change host dispatch, scoring, acknowledgements or the shared queue.

The final writer change joins the ages, lengths, weights and references directly into their output slices. The validated ID range still determines the ID width. The opt4 frozen check produced the same digest with peak private commit of 167,456,768 bytes versus 177,266,688 bytes before this change. This single-process observation is not additive to rollout peaks. The [wire tests](../../../experiments/silent_online/public_ppo/test_schema14_shard.py) cover 16-bit and 32-bit IDs, the int32 limit, invalid IDs, noncontiguous weights, history and CRC rejection. This writer enters service only with newly loaded workers.

## Learner maintenance

The v12224 recovery published v12240, v12288 and v12352. Its 128 updates included 20 with the evaluation lease and a same-process pipeline reload at v12288. The full supervisor cycle took 1,893.441 seconds, or 3,322.76 decisions/s including all three saves and the watch delay. The 63 warm full intervals after the reload averaged 4,099/s. Mixed schedules are not an ordinary full-rate comparison. The simultaneous private resident peak was 9.735 GiB. System draw after the outside adjustment peaked at 11.011 GiB and private commit at 10.446 GiB. The watch waited for process exit and launched exactly one new supervisor. Its first three full updates at v12353–12355 had all 24 hosts, the expected opt4 source identity and at least 9.938 GiB RAM and 18.527 GiB free commit in the guards. One optional new practice start was rejected across 1,035 draws. Active practice restored exactly.

An in-process pipeline reload at v12288 kept about 4.8 GiB of private learner pages resident during host restoration. Check both modes after loading a segment and before its first collection. From 0.5 GiB private resident, the learner can yield inactive pages for that idle period. The first update's segment_residency records the pre-trim margin and any release. The ready line reports a fresh guard reading. The native startup still requires all eight verified groups, whether the process itself is new or warm.

From the v12352 supervisor, record private working set, private commit and cumulative page faults. The last counter includes soft faults. Read the CPU bundle name in cpu_bundle. Read [PyTorch pinned allocator counters](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.host_memory_stats.html) in pinned_host when available. They exclude allocations outside that allocator. Device reservations and releases are separate. The first three updates each reported a 5-byte peak in this allocator.

The v12352 supervisor also measured the default Windows heap on every update. Its first two non-trimming diagnostics took 603 and 300 ms. A CPU check in a separate process allocated 196,608 owned 256-byte blocks with HeapAlloc. After trimming the test process before each read, a process counter query brought 0.19 MiB resident. HeapSummary brought 54.69 and 54.25 MiB resident in two trials. Decommitting idle heap resources brought 0.79 MiB resident. The heap walk itself changes the quantity under test. Subsequent cold supervisors only read the existing process counters. Both reruns of the new diagnostic brought 0.19 MiB resident in the same fixture. The test does not identify which library owns the learner's live allocations.

The learner first returns inactive device and supported pinned blocks and checks its usual resource margin. At a selected idle boundary [HeapOptimizeResources](https://learn.microsoft.com/en-us/windows/win32/api/heapapi/nf-heapapi-heapsetinformation) requests decommit of unused heap resources. [EmptyWorkingSet](https://learn.microsoft.com/en-us/windows/desktop/api/psapi/nf-psapi-emptyworkingset) then requests page removal through a handle to the calling process only. Neither request affects the safety limits. The post-maintenance check also contributes to the minimum. Through the v12928 launch, full native tried this from 1.5 GiB private resident at age 1 and every 16 updates, or every 4 during pressure or evaluation. Desktop lets the learner yield at 0.5 GiB before the first serial collection and 1 GiB after each update. The learner may fault pages back in. An immediate working set change is not a reduction in peak RAM. Compare the next collection, update and save with available memory and wall time. Monitor the independent private commit limit at every eligible rotation.

### Full native trim interval

At ages 96, 100 and 112, the v12672 learner had 1.428, 1.586 and 2.232 GiB private resident before maintenance. For v12800 the corresponding values were 1.402, 1.529 and 2.277 GiB. Both last trimmed at age 80. The old rule skipped age 96 when below 1.5 GiB, then waited until age 112. The interval trial first checked again at age 100 in that situation. Earlier trims may also shift the sequence. A replay of stored readings can validate eligibility only.

The trial retained the check after restore at 0.5 GiB and the age 1 full check at 1.5 GiB. For ordinary full native after age 1 it tested the same threshold at ages divisible by four, requiring at least 16 elapsed updates since the last successful trim. Reduced windows kept their original four-update grid. A successful trim during an evaluation, a pressure window or a same-process reload counted toward the next full interval. A new process started with zero. Skips, failures and missing readings left the last success unchanged. Desktop still checks its 1 GiB threshold every update. Full trial rows recorded the preceding successful age as `residency.previous_trim_age`. There was no checkpoint field or extra probe in the collection loop.

The preselected control was v12800 with 128 updates, two saves and a relaunch at 3,817.51 decisions/s. Its minimum guard readings were 7.997 GiB RAM and 11.816 GiB commit. The adjusted system estimate was 7.848 GiB and the private resident peak 6.430 GiB. Assess the first ordinary full rotation without competing work, reporting the 02:55:36 CET EMA panel separately. Compare equal ages and report whole cycles separately if their lengths differ. Revert the timing for subsequent processes on worse wall rate or worse RAM or commit margin. Respect any stop or integrity failure immediately. No manual restart. Keep the separate original 95% wall-rate and 2 GiB physical goals.

The final control with the original grid ran from v12928 to v13056. It published twice, took 1,648.177 s through the next launch and delivered 3,817.22 decisions/s. Its adjusted system RAM draw reached 7.577 GiB, peak private residency 6.394 GiB and private commit 9.804 GiB. Successful update trims occurred at ages 1, 32, 48, 80, 96 and 128. This control included the frozen packer and short CPU checks. Retain the preselected v12800 reference.

At 02:47:03 CET the same watcher launched the v13056 learner. One supervisor, eight native workers and 24 hosts passed the three-update checks at v13057–59. The new previous-age field read 0, 1, 1. The first update's private working set before maintenance was 2.322 GiB. Minima were 10.169 GiB RAM and 18.073 GiB free commit. The three updates included 7,557 human rows, 78 enchanted draws and zero optional rejections in 1,023 draws. No pause, mode change or watch restart.

#### Rotation with the scheduled EMA panel

The [v13056 receipt](../../evidence/perf08-live.json) covers v13057–13184. The scheduled 02:55:36 CET evaluation completed successfully. The first 36 updates ran full native. From v13093 through v13130 the lease selected four active groups and 256/256 slices. The remaining 54 updates used all eight groups and 512/1024 slices again. Publications at v13104, v13120 and v13184 and the next launch took 2,008.644 s in total, or 3,132.19 decisions/s. This mixed cycle is excluded from the full-rate decision.

The last reduced trim was at age 68. On returning to full at age 75 the learner remembered 68. It skipped age 80 even with 1.618 GiB resident because only 12 updates had passed. At age 84 it trimmed from 1.845 to 0.061 GiB. The following update measured 0.609 GiB before maintenance. Full trims occurred at ages 1, 32, 84, 100 and 116. Reduced trims occurred at ages 40, 48, 56, 60 and 68. All ten succeeded. Across 3,882 observations through the last update the longest sampling gap was 1.499 s. Peak private residency through publication was 6.192 GiB, the adjusted system RAM estimate was 7.618 GiB and private commit reached 11.025 GiB. The lowest readings across both sets of guards were 7.8995 GiB RAM and 11.7798 GiB commit free. There was no memory trip.

At 03:20:31 CET the same watch launched one supervisor from v13184 with zero retries. The first three full updates passed the contract checks with eight workers, 24 hosts, 6,608 human rows, 69 enchanted draws and no optional rejections in 942 draws. The minimum free RAM and commit readings across both sets of guards were 10.206 and 17.395 GiB. Reproduce the mixed window with `py -3.14 -B -S scripts/perf08_report.py 20261216-024703 --trim-rule interval --samples artifacts/s14-memory-wddm-12672.jsonl --phases --preflight artifacts/mode-stage/watch.log --burst-log artifacts/s14-memory-pre-12208.jsonl`. Compare the result with `trim_ema_rotation` and the separate `outside_growth` entry.

#### Diagnostic restart from v13184

The first v13184 attempt ended at 03:33 CET on 16 December. A simulator returned an invalid operation error during `play_card` because a collection changed during enumeration. The watch delivered the incident with zero retries. The last update was v13241. No checkpoint was published in that process. The [discarded_13184 record](../../evidence/perf08-live.json) excludes all 57 updates from progress and rate estimates. The lowest logged RAM and free commit readings were 8.987 and 14.147 GiB across the two sets of guards. The last complete 33-process observation preceded the final update metric by 7.093 s. Its margins were 9.371 and 15.311 GiB. The workers had already gone away by the final metric. The report reader rejects this launch as a source of published decisions.

The incident handler added fatal host stack logging in `5b039bea`. The original error had no such stack. Its underlying cause remains unknown. The lead authorized one supervised diagnostic restart from the verified v13184 with the existing full-native settings. No change to action dispatch, retries, sampling or exact restore. The offline watcher decisions on the original final error were fault after a verified exit, fault even with a hypothetical matching recycle marker, and pause with STOP. The checkpoint archive passed all 506 CRC checks. There was no competing owner, active reservation, pause or CPU lock. The old watch released its lock. Both manifests matched the active contract. The launch guard reported 16.681 GiB RAM, 31.940 GiB free commit and 31.119 GiB disk.

At 03:37:15 CET one new watcher launched a single supervisor from v13184. The normal verified restore completed for eight groups and 24 hosts. The v13185–13187 updates passed the full native, mode, practice, optimizer and residency checks. They included 6,570 human rows, 69 enchanted draws and no optional rejections in 941 draws. The minimum free RAM and commit were 10.024 and 16.206 GiB. The exact restore check applies to the published boundary. Subsequent training can produce different results. The first 171 completed episode records across the first two updates matched in order. Compressed bank sizes and floating-point diagnostics differed. The third update also had different menu counts. A successful passage beyond the old version cannot establish that the specific action was executed again.

The new watcher loads the verified exit and wait handling. Include the delay to relaunch in wall rate and measure it separately. The original v12800 control used the earlier polling watch. Differences in that delay cannot be attributed to the learner trim.

The recovery passed v13241 and published v13248 with one supervisor and no retry. The log, protocol, published pointer and 506 checkpoint directory entries agreed. The superseded segment contributes zero decisions. In the first 31 watch samples the owner stayed the same. The last 19 intervals in that sequence ranged from 20.030 to 20.050 s. The local watch kept its ordinary monitoring cadence.

| First 64 full updates through publication | v12800 control | v13184 recovery |
|---|---:|---:|
| Trim ages after loading | 1, 32, 64 | 1, 28, 44, 60 |
| Seconds to observed publication | 859.854 | 847.904 |
| Decisions/s including cold start | 3,658.44 | 3,710.00 |
| Peak private resident GiB | 6.010 | 5.632 |
| Adjusted system RAM draw GiB | 7.345 | 6.999 |
| Peak private commit GiB | 8.982 | 8.797 |
| Adjusted system commit draw GiB | 18.813 | 18.954 |
| Lowest RAM guard GiB | 8.674 | 8.959 |
| Lowest commit guard GiB | 13.337 | 13.085 |

These are intermediate [64-update receipts](../../evidence/perf08-live.json). The RAM guard improved by 0.285 GiB while the commit guard was 0.252 GiB lower. Evaluate the preselected complete-rotation floors separately. The v13184 reader had a vacant observation 0.445 s before launch. The first owned sample came 7.491 s after launch with one worker and two hosts. There are no owned samples for those initial seconds. The longest subsequent gap through update 64 was 0.553 s. Preflight totals and the age-one guard do not reconstruct an unseen peak.

#### Equal ages through the second full publication

The [first 128 published updates](../../evidence/perf08-live.json) came from the recovered v13184 launch with no evaluation or pressure reductions. The learner trimmed after ages 1, 28, 44, 60, 76, 92 and 108. The control from v12800 trimmed at ages 1, 32, 64, 80 and 112. Both observed system RAM and private resident peaks moved from age 112 to 108. During the new peak the learner had 2.376 GiB resident, workers together 1.174 GiB and engines together 2.764 GiB. Outside changes, the policy and the menu distribution can differ between launches.

| First 128 updates, including two saves | v12800–12928 | v13184–13312 |
|---|---:|---:|
| Seconds to observed publication | 1,630.491 | 1,615.475 |
| Decisions/s through publication | 3,858.63 | 3,894.49 |
| Warm decisions/s | 4,110.71 | 4,148.70 |
| Maintenance seconds | 0.818 | 1.122 |
| Peak private resident GiB | 6.430 | 6.313 |
| Adjusted system RAM draw GiB | 7.848 | 7.598 |
| Peak private commit GiB | 9.791 | 9.652 |
| Adjusted system commit draw GiB | 20.269 | 19.149 |
| Minimum free RAM across guards GiB | 7.997 | 8.205 |
| Minimum free commit across guards GiB | 11.816 | 12.848 |

This comparison ends at publication. The v12800 learner then exited. The v13184 process continued through a scheduled in-process reload at v13312. Both periods include startup and neither includes the subsequent handoff. The measured RAM difference at equal ages is 0.250 GiB on the adjusted system estimate and 0.117 GiB in private resident memory. Relative to the older v12352 window with a heap walk and the earlier model, the differences are 1.836 and 1.916 GiB respectively. Keep the two comparisons separate.

The new receipt includes 3,167 samples through the last update, with a 0.587 s maximum gap after the initial observation. All 128 paired post-update cache releases had a median 3.442 GiB decrease in the learner's WDDM commitment and 3.445 GiB increase in available system commit. Free physical RAM changed by a median of −0.037 GiB. The seven Windows trims had a median private resident drop of 1.494 GiB. Outside-adjusted available RAM rose by a median of 1.429 GiB after 3–4 s. The peak comparison already includes the effect of those operations.

#### Clean rotation and trim decision

The [trim_clean_rotation receipt](../../evidence/perf08-live.json) uses the authorized second v13184 launch. It completed 192 ordinary full updates, or 9,437,184 published decisions, without a memory stop, reduced schedule or retry. It saved v13248, v13312 and v13376. The first 128 updates improved the time to the same two publications by 15.016 s. The learner continued after the second save and reloaded the workers in the same process at the 256 boundary. The first completion after this save took 98.363 s from the preceding completion, including an estimated 72.028 s before collection from the observed pointer. That reload did not occur in the v12800 control.

| Complete rotation, launch to next launch | v12800 control | v13184 trial |
|---|---:|---:|
| Updates and ordinary saves | 128 and 2 | 192 and 3 |
| Wall time, seconds | 1,648.054 | 2,474.866 |
| Unique decisions/s | 3,817.51 | 3,813.21 |
| Last update through relaunch, seconds | 18.024 | 11.556 |
| Minimum free RAM across guards, GiB | 7.997 | 8.205 |
| Minimum free commit across guards, GiB | 11.816 | 12.107 |
| Peak private resident, GiB | 6.430 | 6.313 |
| Peak adjusted system RAM draw, GiB | 7.848 | 7.598 |
| Peak private commit, GiB | 9.791 | 10.095 |
| Peak adjusted system commit draw, GiB | 20.269 | 19.828 |

The two guard margins improved. The whole-cycle rate fell 0.11%. At the control rate the trial would have had 2,472.081 s for those decisions. Its 2.785 s excess is smaller than the five-second conflict check during the [handoff](#wake-on-process-exit). Keep all elapsed time. The different lengths, worker reload and changed watch make a causal speed conclusion unwarranted. Apply the conservative rule anyway. The v13504 learner returned to the original age 1 and every 16 updates in ordinary full mode. The threshold stays 1.5 GiB. The already running v13376 process retained the trial until it exited. No change to evaluation, pressure, desktop, restoration, checkpoint contents or operating limits.

The observer recorded 4,840 samples through the last update, with the initial seven-second limitation described above. The longest subsequent gap was 0.587 s. The private and adjusted physical peaks both occurred between updates at age 108. During overlapping collection and learning the private peak was 6.142 GiB. Four samples spanned the three publication brackets with a maximum of 5.524 GiB. The reload and the first collection after it peaked at 4.232 and 3.668 GiB private resident. The adjusted RAM estimates for these two phases were 5.219 and 5.308 GiB. The earlier v12288 reload happened at a different process age. Use each phase independently.

All ten update trims succeeded, at ages 1, 28, 44, 60, 76, 92, 108, 144, 160 and 180. The load checks also ran at ages 0 and 128. Across the ten update pairs median learner private residency fell 1.517 GiB. Available physical RAM after outside adjustment changed by −0.001 GiB immediately and +1.406 GiB after 3–4 seconds. Across 192 paired device releases median cache release was 4.513 GiB. The decrease in GPU commitment was 3.330 GiB in each of two overlapping views. Median free system commit increased by 3.307 GiB, while physical availability changed by −0.029 GiB.

Against the [v12352 rotation](#learner-maintenance) over the same 192 ages, peak private resident fell by 2.539 GiB and adjusted RAM draw by 2.553 GiB. Private commit fell by 0.175 GiB while adjusted commit draw grew by 0.084 GiB. That reference already had opt4, used the earlier model, walked the learner heap and had no internal reload. The older four 192-update timing controls averaged 4,111.89 decisions/s. The trial retained 92.74%. Reaching 95% would require saving 58.976 s. Collection took 2,276.748 s against a total budget of 2,097.152 s for 4,500/s. With other time held fixed, collection would need to take 16.59% less time. A startup-only optimization cannot meet that target.

#### Natural handoff at v13504

The v13376 process had already loaded the interval code when the decision was made. It completed 128 ordinary full updates, including v13440 and v13504, followed by one supervised restart. The 1,625.057 s launch-to-launch time yielded 3,871.53 decisions/s including 6.606 s after the last completion. The troughs were 8.105 GiB RAM and 11.743 GiB free commit. The latter was 0.073 GiB below the v12800 control. This follow-up includes short local CPU checks and is separate from the preselected comparison. No memory stop or retry.

The [interval_followup records](../../evidence/perf08-live.json) keep the entire wall receipt and separate the process observations around the read failure. The first eight updates reached 5.528 GiB private resident and an adjusted RAM draw of 6.612 GiB. Updates 42–128 reached 6.311 GiB and 7.719 GiB respectively. The reader rejects continuous physical attribution. There were twelve samples of the old learner after unlock and no vacant sample before the next launch. The first sample with the new tag had a CPU lock. No observed exit time or outside-adjusted baseline is inferred at this boundary.

At 04:45:35 CET the same watcher resumed from v13504 with zero retries. The single new supervisor passed v13505–13507 with all eight full native groups and 24 hosts, the active mode contract and v2 mixes, 512/1,024 slices, 49,152 decisions, lag one and 24 Adam steps. Both load and age 1 trims succeeded. The original grid rejects trial-only fields. Minimum free RAM and commit were 10.069 and 16.789 GiB. Those updates included 7,133 human rows, 77 enchanted draws and no optional rejections in 969 draws. This process predates the new group timing code.

## Matched preflight and first publication

[Published receipts](../../evidence/perf08-live.json) match a cold full-native launch, 16 updates with the CPU evaluation lease, and the first observed publication. Both launches used 24 resident simulators, four active worker groups, 256-row gradient and target slices and a 16-update drain. The actor weights and trajectories differ. The evaluation progressed through different games. Neither window measures ordinary eight-group speed. Both precede learner working set maintenance.

| Metric | v12208 to v12224, opt3 | v12224 to v12240, opt4 |
| --- | ---: | ---: |
| Payload MiB per update | 338.14 | 338.41 |
| Simultaneous peak training private working set, GiB | 8.689 | 7.085 |
| Learner, workers, engines at that sample, GiB | 3.382, 2.662, 2.645 | 3.389, 1.049, 2.646 |
| Peak training private commit, GiB | 9.302 | 7.715 |
| Peak training private working set during observed save, GiB | 8.549 | 6.916 |
| Minimum system RAM available in observer, GiB | 6.148 | 7.821 |
| Minimum free commit in observer, GiB | 17.010 | 18.619 |
| Estimated system RAM draw after outside adjustment, GiB | 9.977 | 8.470 |
| From process launch through observed publication, seconds | 419.085 | 417.964 |
| Unique decisions per second, launch through publication | 1,876.55 | 1,881.58 |
| Unique decisions per second, first completion to last | 2,403.98 | 2,415.45 |

This is a 1.604 GiB reduction in private resident peak and 1.507 GiB in estimated system draw. Neither reaches 2 GiB. The workload outside training is variable. For example, in the minute before the later v12238 trip the private resident total outside the trainer rose from about 5.70 to 7.74 GiB. Do not attribute that entire drop to training.

The archived S14C writer at b35cf916 produced `577d2125bc56dcec19462f1f8a81276d9ff6df04917ba54873511921d7e31ea5` for both opt3 and opt4. With all rows held, one process used 386.16 versus 138.83 MiB private working set. ARCH-14 adds a mode flag to each observation and uses a separate S14D digest. Keep the two fixtures distinct.

### Frozen packer check

Use three fresh processes on one BelowNormal core. Each arm requires the retained source and binary, the local archive, fresh health data, a stable native owner, no STOP or evaluation reservation and at least 6.5/11/18 GiB of RAM, commit and disk. Stop on any discrepancy. Each packs 6,144 decisions from 586 menus using synthetic action indices and rewards. The current reader checks the CRC, stream identity and all 2,048 full-game modes per lane.

```powershell
$expected = '43e483761184e67b08822f892be995e2323e7ae059d97710067822142bfe0671'
.venv/cpu/Scripts/python.exe -B scripts/perf08_packer.py opt3 --expect $expected
if ($LASTEXITCODE -ne 0) { throw 'Stop after the control' }
.venv/cpu/Scripts/python.exe -B scripts/perf08_packer.py opt4 --expect $expected
if ($LASTEXITCODE -ne 0) { throw 'Stop after the archived candidate' }
.venv/cpu/Scripts/python.exe -B scripts/perf08_packer.py opt4-mode --expect $expected
if ($LASTEXITCODE -ne 0) { throw 'Check current packer' }
```

The [three S14D receipts](../../evidence/perf08-live.json) match byte for byte. At 02:22 CET after verifying v12929–31, the opt3, opt4 and opt4-mode processes held 385.98, 139.16 and 139.64 MiB private resident respectively. Their peak private commits through verification were 420.61, 173.31 and 173.43 MiB. Cyclic collection found 286,788 unreachable objects in opt3 and zero in both later builds. The single encode timings were 2.34, 3.14 and 3.43 s. They include periodic guard checks and share a busy machine with training. The isolated test excludes simulation, scoring, learning, concurrent peaks and the practice mode. Never multiply one process's difference by eight to estimate the training peak.

## Rate references and desktop budget

### Ordinary full collection

The [matched receipts](../../evidence/perf08-live.json) below start at the cold v12112 and v12352 supervisors. Both use human-mix-v2, eight groups, no evaluation lease and 512/1,024 slices. The old launcher precedes staged group startup, mandatory removal in new shop games and the menu fix. The new launcher still includes the costly heap scan. The table counts only published decisions. Compare cumulative windows separately. They overlap.

| From launch | v12112 first 16 | v12352 first 16 | v12112 first 48 | v12352 first 48 |
|---|---:|---:|---:|---:|
| Mean payload, MiB | 338.93 | 342.98 | 338.38 | 342.31 |
| Whole-system drop to recorded RAM guard, GiB | 9.092 | 7.235 | 9.092 | 9.187 |
| Whole-system drop to recorded commit guard, GiB | 17.811 | 16.660 | 18.711 | 17.512 |
| Training private commit peak on 20 s watch, GiB | 8.782 | 7.174 | 9.704 | 8.230 |
| Training private working set peak on 0.5 s observer, GiB | unavailable | 5.941 | unavailable | 7.102 |
| Adjusted system RAM draw estimate, GiB | unavailable | 7.145 | unavailable | 8.402 |
| Unique/s first completion to last | 4,119 | 4,026 | 4,209 | 4,066 |
| Unique/s launch to last completion | 3,452 | 2,679 | 3,948 | 3,477 |

The first 16-update raw system drop improved by 1.86 GiB. By 48 updates that comparison no longer showed an improvement. The outside load differs. In particular, a separate approved CPU verification between 00:14 and 00:20:37 CET included a 1,025 MiB process peak at 00:15:21–28 during the 45th update. Single-threaded tests here ran in short blocks before 00:14 and again around 00:21:10–27. Keep all of these samples in the unadjusted total. No training was paused. The adjusted observer subtracts outside private pages. There is no equivalent historical series for v12112.

The v12352–12416 publication took 870.66 s including launch, 64 updates and save. This gives 3,613.05/s overall and 4,075.98/s over 63 warm intervals. Collection averaged 12.15 s and learner work 10.09 s, with overlap. Five older first-64 windows averaged 4,052.18/s from launch to completion and 4,247.84/s warm. The new equivalent rates of 3,615.32 and 4,075.98 are 89.2% and 96.0%. The first completion took 110.40 s versus 46.49–48.43 s. Preserve the staged restore checks. A partial cycle is no substitute for the full rotation test.

Training peaked at 7.427 GiB private resident and 8.814 GiB private commit. The same resident sample had 3.545 GiB learner, 1.178 GiB workers and 2.703 GiB hosts. The save bracket peaked at 4.293 GiB resident. The adjusted system draw was 8.688 GiB. Five trims succeeded through update 64. Maintenance including the heap scans took 35.98 s and can overlap collection. The pinned allocator reported a peak of 5 bytes on all 64 updates. This covers neither WDDM nor every source of page locking.

At v12480, 128 full updates included two saves and no evaluation or pressure interval. The rate reached 3,815.70/s through publication and 4,059.82/s warm. The equivalent launch-to-completion and warm values were 3,817.68 and 4,059.82 versus 4,097.97 and 4,198.39 for the earlier v11904 launch with human mix v1. The first 128 observations reached 8.229 GiB private resident and 9.658 GiB private commit. The second save bracket reached 4.307 GiB private resident. The learner remained below the private allocation trigger at that publication. The same process continued.

In the half-second journal the 24th host first appeared 71.53 seconds after the v12224 launch and 71.14 seconds after the v12352 launch. Subtract the supervisor log creation time from the first sample with 24 hosts and its PID. On v12352 the median observed gap between host arrivals was 3.02 seconds within groups and 3.03 seconds between groups. This observation covers process creation, startup and the prior replay, with no attempt to attribute the delay to a single call. The first collection itself dropped from 23.08–23.95 seconds on older launches to 14.86 seconds on v12352 as work moved earlier. Compare through the first completed update.

### Full rotation at v12544

The v12352 supervisor published v12416, v12480 and v12544. It retired after 192 ordinary full updates, or 9,437,184 unique decisions, with 5.77 GiB learner private commit after the last trim. The 24 hosts and eight active groups used the full schedule throughout. All 13 update trims succeeded. The pinned allocator reported at most 5 bytes. There were 43 rejected optional starts over 65,394 draws, 443,993 human rows and 5,192 human enchanted samples. No required replay failed.

| Same length, 192 updates | Four older full rotations | v12352 to v12544 |
|---|---:|---:|
| Unique decisions/s from launch to next launch | 4,111.89 | 3,852.79 |
| Time to first completion, seconds | 46.49–47.58 | 110.40 |
| Mean collection, seconds | 11.67 | 12.07 |
| Mean learner update, seconds | 9.78 | 10.03 |
| Whole-system drop to recorded RAM guard, GiB | 8.66–9.05 | 10.20 |
| Whole-system drop to recorded commit guard, GiB | 20.49–20.89 | 19.45 |
| Private commit peak on 20 s watch, GiB | 11.38–11.68 | 10.23 |

Over 2,449.44 seconds the cycle retained 93.70% of the earlier aggregate rate. The 95% target would require 3,906.30/s or 33.55 seconds less at the same decision count. The launches differ in restore scheduling, human practice and trajectories. The warm rate was 4,045.49/s. Through publication it was 3,881.16/s. Include the 17.91 seconds from the first observation of v12544 to the next launch in the cycle. The passive observer saw each new pointer 0.53–0.86 seconds after its corresponding update. This bounds the observed delay, including sampling resolution.

Private resident memory peaked at 8.853 GiB. The learner, workers and hosts accounted for 4.920, 1.107 and 2.826 GiB at that sample. The final save bracket peaked at 3.947 GiB. Peak private commit in the same journal was 10.270 GiB. The observer saw minima of 6.164 GiB available RAM and 12.621 GiB free commit. The guard minima were 6.180 and 12.679 GiB. The adjusted system draw estimate reached 10.151 GiB. This launch retained the diagnostic heap walk. Maintenance consumed 167.11 seconds, some overlapping collection. Neither adding that duration to available time nor comparing old private commit to new resident pages would establish a speed or RAM improvement.

### Where the peaks occur

The [phase receipts](../../evidence/perf08-live.json) split the same half-second journal at each reported learner interval. The first collection starts approximately one measured collection duration before the first learner step. Everything from launch to that point includes startup and restoration. An update ending at a save has no next rollout. In full mode the other updates allow prefetch. Time between updates can include a waiting learner, collection, packing or preparation of a fresh block. The publication bracket runs from the preceding update timestamp through the first observation of the published pointer. It can include watch and cleanup work. There is no direct timing of each allocation.

The v12352 supervisor ran with heap diagnostics for 192 updates. Values are GiB. System draw subtracts other processes' private changes relative to the idle reference. Each column has its own maximum. Age counts completed or in-progress updates since launch. Only the roles at the same sample can be added.

| Phase | Samples | Private RAM | Private commit | System RAM draw | System commit draw |
|---|---:|---:|---:|---:|---:|
| Before first collection | 145 | 3.241 | 3.566 | 4.105 | 4.626 |
| First collection | 30 | 3.806 | 5.003 | 4.977 | 6.200 |
| Update with prefetch | 4,098 | 8.853 | 10.270 | 10.041 | 19.744 |
| Between updates | 469 | 8.843 | 10.251 | 10.151 | 14.985 |
| Draining update | 56 | 8.508 | 9.920 | 9.709 | 17.552 |
| Publication | 6 | 4.307 | 9.824 | 9.615 | 14.124 |

The highest private resident sample occurred in update 185. The largest estimated system RAM draw occurred just before update 183. The high system draw at publication despite the learner's small working set after trimming shows why a working-set release is insufficient evidence of system savings. The largest measured system commit demand fell inside an update with prefetch. The gap between system demand and private process allocations cannot be assigned to ROCm from these counters alone.

An additional `ready` entry in a supervisor log marks a same-process pipeline reload. Split the time from the first observed publication through the next learner start into reload and first collection using the recorded collection duration. At v12288 the estimated reload took 68.696 s. Its 136 samples peaked at 7.231 GiB private resident and 7.949 GiB private commit. The first collection after reloading peaked at 8.304 and 9.116 GiB respectively. The estimated system RAM draws were 8.243 and 9.536 GiB. Those 166 samples are separate from routine inter-update waits.

In the matched 16-update evaluation leases the highest private working set in both runs occurred between updates. At those samples the workers fell from 2.662 to 1.049 GiB, the hosts moved from 2.645 to 2.646 GiB and the learner from 3.382 to 3.389 GiB. The estimated system RAM peak in both cases came just before update 15. Across the two publication brackets the estimated system RAM peaks were 9.787 and 8.181 GiB. Each bracket has only two samples.

### First restart without the heap walk

The same watch started the next native supervisor at 00:45:36 CET. One supervisor, eight workers and 24 hosts restored v12544. The first three full updates had at least 9.816 GiB free RAM and 17.864 GiB free commit in the learner checks. The new collection checks had at least 9.891 and 19.025 GiB. All 1,033 practice draws passed, with 6,410 human rows. The model owner then requested a separate approved stop. The v12560 publication still has the old contract in the preserved set. The [ARCH-14](schema14-mode.md) measurements start with the following launch.

| First 16 full updates from launch | v12112 before | v12352 with scan | v12544 without scan |
|---|---:|---:|---:|
| Whole-system drop to common RAM guard, GiB | 9.092 | 7.235 | 6.936 |
| Whole-system drop to common commit guard, GiB | 17.811 | 16.660 | 15.606 |
| Recorded maintenance, seconds | unavailable | 6.223 | 0.146 |
| Unique/s first completion to last | 4,119 | 4,026 | 4,097 |
| Unique/s launch to last completion | 3,452 | 2,679 | 2,705 |

The raw RAM drop improved by 2.156 GiB versus v12112. The additional collection guard on the v12544 launch saw 9.737 GiB free, a 7.011 GiB drop from launch. The historical comparison lacks that counter and cannot isolate training from other memory demand. The 16-update warm rate retained 99.5% and the rate including startup retained 78.4%. Launch through observed publication took 291.109 s or 2,701.51/s. Only the v12544 launch drained on its sixteenth update. No change to either recovery gate is warranted by this short comparison.

The half-second observer ended when the watcher accepted the owned pause. A separate bounded read of the same supervisor continued through publication. The 14.412 s gap overlaps completions 8 and 9. Report the first seven completions and the intervals ending at 10 through 16 separately. The [receipts](../../evidence/perf08-live.json) use the original idle samples for both windows. No interpolation or continuous 16-update resident peak.

| Matched private measurements | v12352 with scan | v12544 without scan |
|---|---:|---:|
| First seven, peak private working set, GiB | 5.672 | 5.566 |
| First seven, peak private commit, GiB | 6.816 | 6.800 |
| Intervals 10–16, peak private working set, GiB | 5.941 | 5.116 |
| Learner, workers and hosts at that peak, GiB | 2.195, 1.133, 2.612 | 1.240, 1.211, 2.665 |
| Intervals 10–16, peak private commit, GiB | 7.306 | 7.477 |
| Intervals 10–16, adjusted system draw, GiB | 7.145 | 6.576 |

The final seven intervals saved 0.824 GiB private resident and 0.570 GiB adjusted system RAM. Their private commit peak increased by 0.171 GiB. At age 16 the learner used 1.038 GiB private resident before maintenance, below the trim threshold. The visible decline in resident use therefore did not come from trimming at that last boundary.

### Context mode from v12560

The [ARCH-14 transition](schema14-mode.md) changes the model and bundle identity. The new launch used a single full native supervisor, the mode-aware opt4 packer, eight groups and 24 hosts. The first 16 published updates ran at full settings with no intervening save. They took 108.167 s to the first completion, including about 72.147 s before collection. The launch-to-update and warm rates were 2,723.39 and 4,082.33 decisions/s. These are an early window, separate from a complete rotation.

The private resident peak was 5.537 GiB at the first update with 2.308 GiB learner, 0.858 GiB workers and 2.371 GiB hosts. Private commit peaked at 7.468 GiB. The first observer sample came after launch, so the outside-adjusted draw is unavailable. Whole-system free RAM was 16.492 GiB at preflight, at least 9.692 GiB in the learner checks and at least 9.644 GiB in the collection checks. A paired EMA lease and then a hybrid evaluation followed. Keep the reduced periods separate from normal full cycles.

### Supervisor exit at v12672

On 16 December the supervisor finished update 12672 at 01:24:47.698 CET. The log recorded the save, retention and a final `recycle 12672 12208` by 01:24:48.407 with empty stderr. The half-second observer saw the new pointer and no CPU lock 0.741 s after the update. At 1.246 s the watch status was `retry`. Watch 11156 charged its first attempt and launched a single replacement at 01:24:58. The retired supervisor had published four times in the mixed cycle, including during the paired and hybrid evaluations.

The trainer closes its lock in a finally block before interpreter teardown completes. The previous watch considered the lock necessary for a running process and required the PID to be absent for a planned recycle. In the gap the ordinary empty-stderr branch could consume a retry, wait ten seconds or exhaust the retry cap. The corrected [watch](schema14_interfaces.md#recovery-watch) waits only on a matching clean recycle and rechecks the old PID, final log line, stderr and publication before relaunch. No process is killed. Synthetic regression cases cover both exit orders, a live lock, retries already at the cap, changed ownership, publication or marker, late faults and memory trips, STOP and timeout.

The original watch remained in place. Its single new supervisor 38728 restored the published v12672 with eight full native groups and 24 hosts. The first three completed updates v12673–12675 had the expected ARCH-14 manifest, episode accounting, both practice mixes, overlap, 512/1,024 slices, 49,152 rows and 24 optimizer steps. Their sampled guards had at least 10.029 GiB RAM, 17.546 GiB commit and 31.186 GiB disk available. The watch recorded verified progress past the previous boundary. Only a newer publication can clear its recorded retry. This verifies recovery under the older watch. The correction takes effect at a future natural watcher launch.

The retired v12560 supervisor completed 51 ordinary and 61 reduced updates. The four publications and 10.39 s between observation of the last pointer and the next launch are included in 2,058.67 s, or 2,674.07 decisions/s. Its 4,037 half-second process samples through the last update peaked at 6.332 GiB private resident and 10.555 GiB private commit. The original observer stopped assigning process memory to the trainer at CPU lock release. It still timestamped the final pointer. No final save peak or idle-adjusted draw is inferred from that unowned observation.

The next supervisor published v12736 after 64 full updates. At 01:39:25 CET the watch recorded verified v12736, zero retries and no failed version. The first publication took 851.207 s or 3,695.61/s from launch, with a warm rate of 4,180.85/s. Peak private residency was 6.011 GiB and private commit 8.847 GiB. Estimated system RAM draw peaked at 7.378 GiB compared with 8.688 GiB at the v12352 supervisor's first publication. The two 64-update windows differ in model contract and heap diagnostics. Neither covers a whole rotation.

### Matched 128 updates to v12800

The [v12672 receipt](../../evidence/perf08-live.json) and the earlier v11904 control both start at 128 modulo 256, run only ordinary full updates, publish twice and exit at the next multiple of 256. Neither has a same-process reload. Both count 6,291,456 published decisions. The new launch used ARCH-14, staged restore and human mix v2. The earlier one used ARCH-13 and human mix v1. The preflight, outside load and trajectories differ.

| From launch to next launch | v11904 | v12672 |
|---|---:|---:|
| Seconds including both saves and watch delay | 1,548.356 | 1,628.026 |
| Decisions/s including rotation | 4,063.31 | 3,864.47 |
| Warm decisions/s | 4,198.39 | 4,128.85 |
| First completion, seconds | 48.429 | 110.033 |
| Whole-system drop to common RAM guard, GiB | 8.796 | 8.669 |
| Whole-system drop to common commit guard, GiB | 20.206 | 19.794 |
| Peak training private commit on 20 s watch, GiB | 11.033 | 9.520 |
| Worker commit at that simultaneous peak, GiB | 2.698 | 1.213 |

The new cycle retained 95.11% of the matched wall rate. That narrowly clears 95% against this control, with about 1.82 s to spare. It did not reach 4,500/s. The collection guards separately recorded minima of 8.101 GiB RAM, 12.471 GiB commit and 30.446 GiB disk. All five update trims succeeded. The older watch lacks a private resident series. A 1.514 GiB reduction in sampled private commit cannot establish a 2 GiB physical saving.

The observer switched to Windows GPU counters after update 12774. Two starts failed the observer's own memory counter cross-check. The reader now materializes its process table once before the paired API reads. The same 1 MiB tolerance still applies. From 01:46:58.137 to 01:47:24.021 CET the 25.884 s observation gap intersected the intervals ending at v12775 through v12777. Both sides had the same tag, supervisor and all 33 training processes. The complete wall and guard records remain valid. Keep the two physical windows separate.

| Interval ending at | v12673–12774 | v12778–12800 |
|---|---:|---:|
| Samples through last update | 2,559 | 532 |
| Maximum gap within window, s | 0.894 | 0.965 |
| Private resident peak, GiB | 6.011 | 6.431 |
| Private commit peak, GiB | 9.393 | 9.841 |
| Estimated system RAM draw, GiB | 7.378 | 7.931 |
| Estimated system commit draw, GiB | 18.264 | 19.281 |

The second window includes a final save bracket peaking at 5.465 GiB private resident. The final update's learner was below 5.5 GiB private commit before the save. The observer saw 5.529 GiB during publication. The actual recycle used the learner's own post-save reading. The 24 hosts and eight workers exited first. Nine samples of the original learner followed lock release. Its private residency rose from 1.508 to 3.205 GiB, peaking 3.671 s after the update. It was absent at 5.685 s. The old watch launched a new native supervisor with zero retries.

At 01:52:06 CET one existing watch started supervisor 35940. The v12801–12803 checks verified its parent chain, eight native groups of three, the ARCH-14 manifest, episode counters, version lag, both v2 mixes, 512/1,024 slices, overlap, 49,152 rows, 24 Adam steps and all resource guards. The minima across collection and learner checks were 10.016 GiB RAM and 16.282 GiB commit. The first three updates included 6,093 human rows and 69 enchanted draws. No optional start was rejected across 957 draws.

### Uninterrupted full measurement to v12928

The [v12800 run](../../evidence/perf08-live.json) published v12864 and v12928 in 128 ordinary full updates. No lease, pressure reduction, internal reload, guard stop or failed trim intervened. The 3,158 samples through the last update came from one reader with a 0.5 s target. Its longest interval was 1.485 s during startup. Three gaps exceeded one second. A brief peak can still escape observation. There were no samples with the four foreground applications. The lowest learner guards were 7.997 GiB RAM and 11.816 GiB commit. Collection recorded 7.998 and 11.838 GiB. Free disk stayed above 30.42 GiB.

The following windows start cold, include the same two 64-grid saves and end at the observed pointer. Both already use the fix for retained menus. The earlier learner walked its heap, used ARCH-13 and continued to 192 updates. It overlapped a short CPU conversion at age 45. The later one used ARCH-14 and retired at age 128. Neither had an internal reload in the measured window.

| First 128 updates | From v12352 | From v12800 |
|---|---:|---:|
| Peak training private resident, GiB | 8.229 | 6.430 |
| Peak training private commit, GiB | 9.658 | 9.791 |
| Adjusted system RAM draw, GiB | 9.434 | 7.848 |
| Adjusted system commit draw, GiB | 19.744 | 20.269 |
| Maintenance time, seconds | 93.552 | 0.818 |
| Through publication, decisions/s | 3,815.70 | 3,858.63 |

The adjusted RAM difference was 1.586 GiB. The private resident difference was 1.799 GiB. These estimates overlap. Do not combine them with the separate result under evaluation. At age 112 the learner, workers and hosts accounted for 2.444, 1.212 and 2.774 GiB at the private resident peak. The maximum adjusted RAM draw also occurred at age 112, between updates. Adjusted commit peaked at age 127 during overlap. The largest observed publication sample was 4.117 GiB private resident across the two saves. The final save had only one sample, already down to 14 processes. Ten samples still saw the retiring learner after it dropped the CPU lock. It reached 3.315 GiB private resident 3.487 s after the last update and was gone at 6.009 s.

For the longer historical comparison, the v11904 control starts at 128 modulo 256 while v12800 starts at zero. Both ran 128 updates without an internal reload. The comparable unadjusted RAM draw from preflight to the guard went from 8.796 to 8.706 GiB. The 20 s private commit peak fell from 11.033 to 9.516 GiB. This older comparison has no training private resident series.

The second ARCH-14 rotation took 1,648.054 s to the next launch, including 111.483 s through the first completion and 18.024 s between the last completion and the next launch. Its 3,817.51 decisions/s were 93.95% of the v11904 reference. It needed 18.20 fewer seconds to reach 95%. The preceding ARCH-14 cycle finished 20.028 s faster, including 11.905 s less in that final interval. Together they reached 3,840.84/s over 12,582,912 published decisions, or 94.53% of the reference. The second cycle's warm rate was 4,110.71/s. Collection alone consumed 1,527.117 s, giving a ceiling of 4,119.83/s even without the remaining costs. Meeting 4,500/s would require cutting collection time by 16.37% with other time held fixed.

Of 3,026 complete process-group samples, 3,025 passed the GPU timing condition. Over 126 paired releases, the median reported device-cache release was 4.426 GiB. Median GPU commitment fell by 3.289 GiB for both the learner and adapter. The free system commit gain was 3.295 GiB and the change in available RAM was −0.019 GiB. The five successful update trims had a median learner resident drop of 1.717 GiB. After correcting for outside private changes, free RAM changed by −0.020 GiB immediately and +1.593 GiB three to four seconds later. The measurements describe the same memory from different counters.

The same watcher started supervisor 30020 at 02:19:34 CET. The parent chain contained one environment redirector. The v12929–12931 checks verified exactly eight native workers with three hosts each, mode accounting, both v2 mixes, 512/1,024 slices, 49,152 decisions, lag one, 24 Adam steps and all resource guards. The minima were 9.913 GiB RAM and 16.696 GiB free commit. These updates included 6,375 human rows, 76 enchanted draws and one optional rejection among 984 draws. The watcher recorded no retry. It predates the exit handling patch.

### Wake on process exit

At v12928 the first observation without the original PID occurred 6.009 s after the last update. The next launch occurred at 18.024 s. The remaining 12.015 s includes the watch delay and all launch checks. It is an upper bound on the time available for improvement. At v12800 that difference was just 0.434 s. Neither measurement is a speed gain from the new watch.

After a healthy poll the watch started in the v13184 recovery waits on the checked process for up to 20 s. A confirmed exit only wakes the ordinary decision loop. On wait failure without confirmed exit, the watch waits out the remainder of the interval. The next pass reads the current PID, lock, log, STOP and publication state again. Changed ownership or a conflicting recycle marker blocks a generic retry. A late failure follows normal error handling. The one-second retiring check, five-minute stall limit, memory sampling and backoff are unchanged.

The offline self-test covers timeout, a signalled process before and during the wait, a race in the wait call, a changed PID or start time, STOP, late failures and a conflicting marker. A Windows check invoked only the wait and decision functions on short-lived CPU processes. The already exited case returned in 11 ms and the in-flight case in 484 ms. A live control timed out in 20,012 ms. An injected wait error with an unconfirmed exit preserved the interval at 20,038 ms. No second watcher started.

At the first real handoff after recovery, the final update at v13376 preceded the next launch by 11.556 s. The CPU lock disappeared before the previous learner left the process table. Twelve samples still tracked the same owner after unlock. The first observation without it was 7.576 s after the update. The watch reported recycling. Its independent conflict check still listed the prior redirector and learner, so it waited the normal five seconds before checking again. The pause overlapped the tail of process retirement. No retry was charged. Keep that conflict check.

At 04:18:30 CET watcher 15328 launched the new learner from v13376. One supervisor, eight workers and 24 hosts passed the v13377–13379 full native checks. Both mixes, mode counts, model, 512/1,024 slices, 49,152 decisions, lag one, 24 Adam steps and trial age reports matched. The minima across guards were 10.041 GiB RAM and 16.173 GiB commit. The three updates included 7,533 human rows, 86 enchanted draws and zero optional rejections in 961 draws.

### Time available for collection

The [timing breakdown](../../evidence/perf08-live.json) uses the same two 128-update rotations. The first six rows divide the full elapsed time into disjoint intervals. The total collection time is a separate measurement spanning some of those intervals. Each collection must finish before the next starts. Learning can overlap the next collection, so its duration cannot be added to the collection total.

| Seconds | v11904 | v12672 |
|---|---:|---:|
| Before first collection, including restore | 4.519 | 72.401 |
| First collection | 23.894 | 17.209 |
| First learner interval | 20.016 | 20.422 |
| Other 126 intervals excluding the save boundary | 1,464.837 | 1,489.991 |
| Prior completion through first completion after the intermediate save | 21.995 | 21.883 |
| Final completion through next launch | 13.096 | 6.119 |
| Total elapsed | 1,548.356 | 1,628.026 |
| Total measured collection | 1,502.766 | 1,521.762 |
| Total measured training updates | 1,294.771 | 1,274.037 |

The first completion accounts for 61.604 s of the 79.670 s difference. The new startup verifies each restored group before the next. Keep those checks. Even substituting the old first completion and leaving every other interval unchanged would give 4,016/s. At the observed collection durations the ceiling with zero other time is 4,134/s. To reach 4,500/s, 6,291,456 decisions have to fit in 1,398.101 s. This requires at least 8.13% less time in collection. With the measured 106.264 s outside collection held fixed, the cut would be 15.11%. This is a timing constraint. It does not predict gains from a specific optimization.

At v12800 the local checkpoint archive was 231.83 MiB with 500 tensor records totalling 210.41 MiB. Compare the sizes in the zip directory entries containing `/data/`. Learner private commit rose by about 0.202 GiB between the observations 0.364 s before and 0.141 s after the final update timestamp. The timing and size are consistent with the separate CPU snapshot. The sample cannot identify the allocator or show a persistent leak. Peak physical demand in the measured window came earlier.

### Native group timings

**Decision.** Identify how often each of the eight groups appears alone in the final wait result. Measure the gap between the last two observations, actual parent wait time in that gap, the time to read and decode replies, and physical peaks in those intervals. Compare a clean launch through relaunch with the same full native schedule. Keep the 02:55 and 04:55 CET evaluations and any pressure windows separate. No extra learner, device work, engine, host probes or pause. Stop on changed dispatch, acknowledgement, ordering, parity or guard behavior. With injected replies reject an extra 1 ms or more at the paired 90th percentile per collection or over 4 KiB per update. A reported response time alone cannot justify changing dispatch order.

The parent records `collection_group_times` once per completed collection with eight native groups. The timing code adds no calls to wait, recv or send. It takes no readings in an actor or in the desktop device request path. It leaves no new checkpoint fields. On each collection the observer creates a fresh record. Prefetch may already be updating the next set when the learner logs the older one. `slots` is the active group limit when dispatch begins. The learner's subsequent `active_groups` can differ at an evaluation boundary. Group indices 0–5 have one reserved practice lane each. Reserved lanes can still produce full-game decisions. Indices 6–7 have no reserved lane.

All times are parent performance-counter nanoseconds. Each response records the dispatch, wait call number, start and return of that wait, total elapsed time in all waits so far including timeouts, start and end of the pipe read, and start and end of decoding. The read-to-decode interval includes opening the mapping, checksum verification and acknowledgement. The decode interval includes the three lane checks. `processed_ns` follows mapping closure. The collection ends after final assembly. Process scheduling can affect every elapsed interval.

A ready set is observed when the wait function returns. All connections in the same set share a time and wait number. The list preserves actual reading order. Count the last group as unique only when it was alone in that final set. A tie yields zero gap and zero extra wait. For two distinct final observations subtract their cumulative waits for the wait-only measure. The observation gap also includes parent processing of earlier replies. Actual worker completion times and their order remain unknown. The last visible group can have been ready while the parent was busy elsewhere. No part of these intervals is added to the wall time again.

Use `--groups` with the [local report reader](../../../scripts/perf08_report.py) and a complete window from launch. Separate the ordinary eight-slot collections from each fresh load and collection after saving. Add `--samples` and `--phases` for alignment on the verified performance clock. For a unique last reply, separate the interval after processing the penultimate response into `before_final_wait` and `final_wait_call`. The former can include empty polls and guard checks. The latter runs from entry to return of the final successful wait. Assign the sample using its performance counter, which follows the process query and free-memory read. A sample near a boundary may describe slightly earlier memory use. The reader rejects missing group data, broken sequence or wait accounting, impossible dispatch or read chronology, mismatched clocks and collections without a matching process observation. Short gaps between half-second observations can go unmeasured.

#### Overlap with the preceding update

The next collection usually runs alongside the preceding update. The report measures how much of the final wait falls after that update's `learner_end` on the same performance counter. This marker includes cache release and learner maintenance. It precedes the final log write. At a fresh start or after a save there is no preceding update in flight.

For a unique last reply, intersect its final successful wait with the time after that marker. Earlier empty polls since the penultimate reply have a known total duration. Place as much of that total as possible before the marker to obtain the lower bound. Place as much as possible after it for the upper bound. Only the time between the end of processing the penultimate response and the start of the final successful wait can contain those polls. Both bounds are zero for a tied last set. The bounds coincide when the marker is outside that interval.

Subtracting the upper bound from rotation time gives an optimistic scenario with all other measured costs held fixed. This assumes every such wait could disappear. It cannot establish an achievable gain, the cause of the delay or the time that a change in worker scheduling would save.

#### Timing cost

The [cost check](../../../scripts/perf08_group_cost.py) compares the original parent at 39350dee with the candidate using the same injected descriptors and mock mappings, 21 empty waits and six nonempty sets. It never runs workers or starts engines. One BelowNormal logical CPU, 16 matched blocks of 32 calls per arm in alternating order after two warmup blocks. Measure JSON serialization alone and separately with the actual append routine in a temporary directory. Reject a result mismatch. The test measures incremental parent work on small responses under load. It cannot predict scheduler variation or the wall rate of actual training.

On 16 December the paired median difference with writing was +0.060 ms and the paired 90th percentile +0.596 ms per collection. The largest extra record was 2,825 bytes. The serialization-only paired median was −0.003 ms with a 90th percentile of +0.596 ms. A median near zero on this CPU does not establish a speed gain. The check took 1.859 s and the process peaked at 37.37 MiB. For reproduction on Helmer, use the CPU environment and the control copy in artifacts/perf08-group-times-20261216/untimed.py. The script checks the original hash before loading it. Keep the timing harness out of a measured rotation.

The isolated CPU tests covered reverse order, ties within one or more waits, empty polls, a reduced schedule, unchanged lane ordering, cancellation, broken checksums and decode failures. The prefetch test forces the second collection to finish before the first receipt is written. All 32 checks passed including existing injected desktop and device paths. No live confirmation follows from these tests alone.

#### Mixed rotation and activation at v13632

The [v13504 receipt](../../evidence/perf08-live.json) covers the original grid before loading the timing code. The scheduled EMA run started at 04:55:37 CET and completed at 05:08:45. Updates v13505–48 were full. The 33 updates v13549–81 used four groups and 256/256 slices. From v13582 to v13632 the learner used the ordinary eight groups and 512/1,024 slices. The 2,001.974 s launch-to-launch time yielded 3,142.63 decisions/s, including the three publications at v13552, v13568 and v13632. The internal reload after v13568 kept the original learner. Its estimated time before the next collection was 73.751 s. The last update to the next launch took 8.708 s.

The minimum guards were 7.865 GiB RAM and 11.756 GiB commit. The passive observer recorded 3,879 samples through the last update, at most 1.520 s apart. Training peaked at 6.393 GiB private resident between updates at age 95. The separate private commit maximum through the last update was 10.637 GiB. Publication brackets peaked at 4.316 GiB private resident and the internal reload at 2.967 GiB. No complete vacancy was sampled before either launch, so the reader omits adjusted system draw. The last reading of the old owner was 0.423 s before the v13632 launch. The next reading had a new tag and CPU lock. No memory trip or watch retry.

At 05:18:57 CET the existing watch launched one supervisor from v13632. The 24 hosts passed staged restoration. Updates v13633–35 all ran full native with ARCH-14, the original trim grid and unchanged mixes. Guard minima were 10.081 GiB RAM and 17.539 GiB commit. The three updates included 6,902 human rows, 80 enchanted draws and one optional rejection in 999 draws. All 24 group replies passed timing checks, at 2,876 extra bytes per update. The first collection alone accounted for 1.513 s of the first three collections' 1.661 s final wait. Separate the cold start and each first collection after publication from ordinary overlap.

#### Clean group rotation from v13632

[Run 20261216-051857](../../evidence/perf08-live.json) completed 128 ordinary full native updates with eight slots. No pressure or evaluation window, internal reload, memory trip or watch retry. All 1,024 group replies passed the offline checks. The extra compact JSON was 368,172 bytes over the cycle and at most 2,878 bytes per update. The 42 CPU report and sampler checks include reverse-order responses, ties, shifts in dispatch slots, empty waits spanning the preceding learner boundary, logs after saves and clock alignment.

The 6,291,456 decisions took **1,626.559 s** from launch to launch, **3,867.96 decisions/s**. This retained 95.19% of the historical 128-update v11904 rate, with 3.289 s to spare. The same-model v12800 control took 1,648.054 s. Across the three uninterrupted full schedules without a pipeline reload at v12672, v12800 and v13632, the pooled rate was 3,849.84/s or 94.75% of v11904. Only the wall receipt is continuous for v12672. One pass above 95% does not prove a sustained result.

| Part of the wall receipt | Seconds |
|---|---:|
| Launch to first collection, estimated | 70.410 |
| First collection | 16.154 |
| First update including maintenance | 20.812 |
| 126 ordinary overlapping intervals | 1,489.803 |
| Last completion at v13696 to first after saving | 23.024 |
| Final completion through publication of v13760, exit and new launch | 6.357 |

The first cold collection observed group 0 last, with 1,512.6 ms of final waiting. The collection after saving v13696 observed group 4 last, with 157.8 ms of final waiting. For the other 126 collections the median final gap was 122.4 ms and the median final wait 75.2 ms. Their 90th percentiles were 435.2 and 389.5 ms. Across all 128 collections the medians were 123.4 and 75.3 ms. Of 14 wait results with multiple replies, two were final. The tied final sets were groups 2 and 3 for v13730 and 1 and 5 for v13737. The last read in each of those two waits contributes no unique last observation.

| Group | Alone in last wait | Read last | Median send end to observation, ms | Final waits, s |
|---|---:|---:|---:|---:|
| 0 | 26 | 26 | 11,189 | 5.486 |
| 1 | 18 | 18 | 11,178 | 1.899 |
| 2 | 16 | 16 | 11,136 | 2.685 |
| 3 | 15 | 16 | 11,235 | 1.425 |
| 4 | 18 | 18 | 11,141 | 2.757 |
| 5 | 33 | 34 | 11,205 | 4.602 |
| 6 | 0 | 0 | 10,136 | 0 |
| 7 | 0 | 0 | 10,103 | 0 |

All 126 unique last observations were in the groups with a reserved lane. In 106 of 128 collections both groups without one were observed strictly before any of the other six. For each collection compute the median delay from send end to observed availability within each set of groups. Across collections the two medians were 11.185 s for groups 0–5 and 10.145 s for groups 6–7. Dispatching all eight took a median 21.4 ms. This association cannot separate practice work, CPU scheduling and parent-side response handling. Actual finish times are unknown.

Per collection the eight pipe reads together took a median 0.164 ms. The interval from reads through mapping checks and acknowledgements totalled a median 194.6 ms, decoding 157.6 ms and work after processing the last response 73.9 ms. These intervals are already in the observed times. The final observation gaps summed to 25.269 s, with 18.854 s in waits. Both bounds on the portion after the preceding learner ended gave 18.783 s. Even removing that amount at fixed other costs would give only 3,913/s. The broader wait time after seeing both groups 6 and 7 was 115.869 s, including the final waits and possible overlap with learning. Do not add these totals together. Reaching 4,500/s would require 228.458 s less wall time. Collection alone took 1,520.809 s against a total budget of 1,398.101 s. Investigate the six groups' common work before attempting any scheduling change.

#### Memory during the group rotation

The lowest free guard readings were 8.183 GiB RAM, 10.711 GiB commit and 30.072 GiB disk. There were 3,145 process samples through the last update, at most 1.467 s apart. The first owner sample was 1.622 s after launch. The extra two samples through the last publication did not increase either peak. There was no idle observation immediately before launch. The 16.852 GiB preflight and 8.183 GiB RAM minimum measure the whole machine, including outside activity. No outside-adjusted RAM estimate is assigned to this cycle.

Training's **6.512 GiB private resident** peak at collection age 108 comprised 2.509 GiB learner, 1.207 GiB workers and 2.796 GiB hosts in one process snapshot. That sample was stamped 53.7 ms into the final wait and 25.3 ms before group 5 became visible. Only 29 collections had a sample stamped inside the final successful wait. The coincidence does not show that waiting caused the peak. The separate **9.856 GiB private commit** peak fell after the final response at age 125. Neither private value counts shared pages. At the same age limit the older v12352 run with a heap walk reached 8.229 GiB private resident. The current peak was 1.717 GiB lower. Relative to the v12800 control with the same model and ordinary trim grid it was 0.082 GiB higher.

The old owner was absent 6.226 s after the last completion, with no CPU lock and v13760 published. At 05:46:04 CET the existing watcher launched one new supervisor. Updates v13761–63 passed the same timing and full native checks with 24 hosts, 7,092 human rows, 89 enchanted draws and no optional rejections in 991 draws. Minimum free RAM and commit were 10.112 and 18.189 GiB respectively. The preceding process-free sample was 0.130 s before launch.

#### First 64 updates from v13760

The [v13760 follow-up](../../evidence/perf08-live.json) began after the first group timing cycle. There was a single vacant observation with 16.834 GiB RAM and 33.086 GiB commit free. Use it as the outside reference. Sampling began 1.594 s into the new process. The first 64 full updates and v13824 publication took 853.850 s, or 3,684.17 decisions/s. This includes short local CPU checks of the offline report reader. No competing engine, GPU work or evaluation. The same-process reload that followed is outside this matched prefix.

| Through the first save | v12800 grid | v13184 interval | v13760 grid |
|---|---:|---:|---:|
| Decisions/s | 3,658.44 | 3,710.00 | 3,684.17 |
| Peak private resident GiB | 6.010 | 5.632 | 5.629 |
| Adjusted RAM draw GiB | 7.345 | 6.999 | 7.014 |
| Peak private commit GiB | 8.982 | 8.797 | 8.810 |
| Adjusted commit draw GiB | 18.813 | 18.954 | 19.006 |

The two launches on the ordinary grid differed by 0.380 GiB private resident and 0.330 GiB adjusted RAM. Adjusted commit draw was 0.193 GiB higher at v13760. The effect of timing instrumentation cannot be identified from these trajectories. The 1,657 samples through the last update were at most 1.485 s apart. Groups 0–5 accounted for 60 unique last observations, with four tied sets. Group 4 was uniquely last 17 times. The most frequent index can change from one window to the next.

#### Full cycle with an internal reload

[Run 20261216-054604](../../evidence/perf08-live.json) completed 128 ordinary full updates and two saves from v13760 to v13888. The middle publication was a multiple of 256. The same learner reloaded the pipeline and all 24 hosts. The receipt includes that time, the final supervised recycle and all guard checks. No memory trip, pressure window, evaluation or retry.

| Wall component, seconds | v13632 without reload | v13760 with reload |
|---|---:|---:|
| Launch through first update | 107.375 | 109.379 |
| 126 ordinary overlapping intervals | 1,489.803 | 1,495.125 |
| Intermediate save boundary to next completion | 23.024 | 98.058 |
| Last completion to next launch | 6.357 | 10.712 |
| Launch to launch | 1,626.559 | 1,713.274 |
| Decisions/s including restart | 3,867.96 | 3,672.18 |

The 75.034 s difference around the middle save accounted for most of the 86.715 s between the two receipts. The measured interval from first observing the v13824 pointer to collection was about 71.501 s. The first collection after reloading took 15.219 s. At final exit the owner was absent 6.237 s after the last completion. The watch recorded a conflict with the retiring Python pair and performed its ordinary five-second recheck. Keep that safety check. The complete rate was 90.37% of the historical 128-update control without a reload. The two measured group rotations together gave 3,767.53/s.

The unique last counts for groups 0 through 7 were 15, 22, 11, 17, 29, 26, 0 and 0. Eight final waits tied. Both groups without a reserved lane were seen strictly first in 107 of 128 collections. Median final gap and final wait were 119.0 and 70.0 ms respectively. The final waits after learner overlap totalled 13.251 s. The highest count moved from group 5 to 4. Across both cycles the six groups with a reserved lane accounted for all 246 unique last replies. This finding alone cannot identify any single slow worker.

The lowest guard readings were 8.452 GiB RAM, 12.728 GiB commit and 30.447 GiB disk. At age 111 the private resident peak was 6.289 GiB and the adjusted system draw 7.572 GiB. The peak stamp was 48.2 ms before the last successful wait began. It fell between responses. This differs from the preceding cycle. Only 20 of the 128 collections had a sample stamped inside that final wait. Reload and publication bracket peaks were 4.104 and 5.419 GiB private resident. The independent private commit maximum was 9.890 GiB at age 124. Adjusted commit draw reached 20.279 GiB at age 113.

Against v12800 through the same 128 ages, adjusted RAM draw fell by 0.276 GiB, private resident by 0.141 GiB, and adjusted commit draw grew by 0.010 GiB. The v12800 control had no middle reload. Against v12352 with a different model and heap diagnostic the two physical differences were 1.862 and 1.940 GiB. The separate [recovery scenario](#recovery-headroom) still requires 14 GiB RAM and 30 GiB commit when rounded up. These values do not justify lowering the existing admission thresholds.

One watcher resumed from v13888 at 06:14:37 CET. The new supervisor passed v13889–91 with 24 hosts, full native, both v2 mixes and no retries. Minimum free RAM and commit were 10.091 and 16.752 GiB. The updates included 7,083 human rows, 84 enchanted draws and one optional rejection in 967 draws.

#### Same segment position from v13888

The [v13888 launch](../../evidence/perf08-live.json) started 64 updates past a multiple of 256, like v12352 and v13632. Its first 128 full updates included two publications at v13952 and v14016 with no reload. The process continued after the second save. Compare through that save, including launch time. Nine idle samples preceded launch. The median of the last three was 16.901 GiB free RAM and 33.045 GiB free commit.

| Through the second publication | v12352 | v13632 | v13888 |
|---|---:|---:|---:|
| Decisions/s | 3,815.70 | 3,881.49 | 3,887.33 |
| Peak private resident GiB | 8.229 | 6.512 | 6.423 |
| Adjusted RAM draw GiB | 9.434 | No idle sample | 7.898 |
| Private commit peak GiB | 9.658 | 9.856 | 9.766 |

From v13888 the first 128 updates took 1,618.453 s through publication. The 3,140 observations to the last update were at most 1.248 s apart. Adjusted RAM draw peaked at age 111 and private resident at 112. The adjusted system reduction against v12352 was 1.536 GiB and the private reduction 1.806 GiB. That reference still had the older model and heap scan. The same-model v12800 grid control reached 7.848 GiB adjusted RAM draw and 6.430 GiB private resident at a different grid offset. Differences of this size cannot establish the 2 GiB target. At v13888 even this prefix reached 21.039 GiB adjusted commit draw. Including the earlier outside increase gives 30.616 GiB of commit headroom.

#### Matched 192 updates from v13888

[Run 20261216-061437](../../evidence/perf08-live.json) continued at full speed through v14080. All 192 updates used eight groups, 24 lanes and 512/1,024 slices. Three saves at v13952, v14016 and v14080, then a supervised launch at 06:54:32 CET. The 06:55:37 evaluation started during the next restore. There was no intervening pipeline reload, evaluation, pressure reduction, memory trip or retry in the measured cycle.

The 9,437,184 decisions took **2,394.580 s** from launch to launch, **3,941.06 decisions/s**. This retained 95.85% of the four historical 192-update rotations and 95.63% of v11328 at the same position in the 256 grid. The final completion to the next launch took 11.311 s, including publication. The original process was observed absent after 7.722 s. The next launch is the endpoint. Its own startup belongs to the following cycle.

Warm throughput was 4,133.72/s. Launch to observed publication gave 3,958.66/s. The following intervals cover the full launch-to-launch period.

| Wall interval | Seconds |
|---|---:|
| Launch to first collection, estimated | 76.554 |
| First collection | 14.807 |
| First update including maintenance | 20.824 |
| 189 ordinary overlapping intervals | 2,226.604 |
| Completion of v13952 to the next completion | 21.965 |
| Completion of v14016 to the next completion | 22.515 |
| Completion of v14080 to the next launch | 11.311 |

The 192 collections from v13888 together occupied 2,267.908 s, above the entire 2,097.152 s budget for 4,500/s. Even with zero time outside collection, getting there would require a 7.53% reduction in collection time. Holding the 126.672 s outside collection fixed raises that requirement to 13.11%. Learner time already overlaps the total.

| Peak through three saves, GiB | v12352 | v13888 | Change |
|---|---:|---:|---:|
| Private resident | 8.853 | 6.423 | −2.430 |
| Adjusted system RAM draw | 10.151 | 7.898 | −2.253 |
| Private commit | 10.270 | 10.485 | +0.215 |
| Adjusted system commit draw | 19.744 | 21.039 | +1.295 |

The physical decrease exceeded 2 GiB against this particular reference. Both launches used the revised packer. The earlier learner ran ARCH-13 with the intrusive heap scan. The model change and removal of that scan rule out isolating the effect of memory work. The original full runs have no private resident series. Against the ARCH-14 v12800 control over 128 updates, the current adjusted draw was **0.050 GiB higher** and the private peak was 0.007 GiB lower. There is no comparable three-save ARCH-14 control before these changes at the same grid offset.

The two sequential journals cover 4,629 observations through the last update, at most 1.396 s apart. At v14016, the last observation in the first file and the first in the second were 1.148 s apart under the same supervisor and tag with all 33 processes. The second reader exited at 06:55:22, before the evaluation. The minimum free guard readings were 8.127 GiB RAM, 11.856 GiB commit and 29.677 GiB disk. The minimum available RAM from the independent process samples was 8.114 GiB. Never add private resident to adjusted system draw or use a commit change as a physical saving.

The private RAM peak at age 112 comprised 2.411 GiB learner, 1.256 GiB workers and 2.756 GiB hosts in one snapshot. Adjusted RAM draw peaked at age 111. Both fell between replies before the final wait. Only 37 of 192 collections had an observation inside the final successful wait, with a peak of 6.091 GiB private resident. The maximum in publication brackets was 5.530 GiB. Private commit reached its maximum after the final reply at age 192. Adjusted commit draw peaked during an overlapping update at age 127. The evidence places the two resource peaks in different intervals.

In 191 pairs around a device cache release, the median PyTorch release was 4.637 GiB. Learner GPU commit fell by a median 3.517 GiB and free system commit increased by 3.507 GiB. The corresponding change in available physical RAM was −0.025 GiB. In eight pairs around a learner working set trim, learner private resident fell by a median 1.857 GiB and the adjusted physical margin 3–4 s later increased by 1.547 GiB. Neither movement is an additional peak saving.

All 1,536 responses passed the ordering and timing checks. The extra compact records totalled 552,291 bytes, at most 2,878 per update. The eight reads together took a median 0.165 ms per collection. The additional median totals for mapping checks and acknowledgement, decoding and assembly after the last processed response were 197.5, 171.0 and 75.5 ms respectively. Last **read** counts were 25, 36, 29, 32, 36, 34, 0 and 0. A shared wait result can give an arbitrary last read. The separate counts below assign no last group for a tie.

The last observation was unique 178 times. Counts for groups 0 through 7 were 25, 36, 26, 27, 34, 30, 0 and 0. Fourteen final sets tied. The median observation gap was 106.5 ms and the 90th percentile 401.2 ms. The corresponding time spent in waits was 52.0 and 352.6 ms. The cold collection saw group 5 last with 404.3 ms of final waiting. The collections after v13952 and v14016 both saw group 2 last, with 0.1 and 478.7 ms respectively. The actual order of worker completion is unknown.

Groups 6 and 7 were both observed before the first of groups 0–5 in 167 of 192 collections. Across collections the median of the two unreserved groups' response delays was 10.067 s and that of the six with a reserved lane was 11.144 s. The cumulative wait after observing both unreserved groups was 167.234 s. That includes final waits and may overlap learning. The 22.197 s spent in final waits included 22.191 s after learner overlap. Removing the latter while keeping other costs fixed would raise the wall rate to 3,978/s. Reaching 4,500/s would require 297.428 s less wall time.

#### Three full rotations with group timings

Across the three consecutive full rotations from v13632 through v14080, observations gave 424 unique final replies and 24 ties in 448 collections. The unique counts were **66, 76, 53, 59, 81, 89, 0 and 0**. Both unreserved groups appeared first in 380 collections. The most frequent last group changed from 5 to 4 to 1. Every group with a reserved lane appeared alone at the end in each cycle. This supports investigating their common work. It does not show that an individual worker is faulty or that a different dispatch order would help.

The 22,020,096 decisions took 5,734.413 s including seven publications, one internal reload and three process transitions. For a length-matched reference, count the historical v11904 duration twice and add the mean duration of the four older 192-update runs. This weights launches in the same proportions as these three cycles. The measured **3,839.99/s** retained **94.03%** of that 4,083.99/s reference. The shortfall to 95% was 58.826 s, longer than the 54.225 s upper bound for all final waits after learner overlap. Even that optimistic subtraction would give only 94.92%. The original pre-change group delays were never measured. This comparison cannot isolate instrumentation cost.

#### Restart during the v14080 evaluation

One watcher launched one new supervisor, eight workers and 24 hosts. The [first three updates](../../evidence/perf08-live.json) v14081–83 all used the evaluation lease. The first collection started with eight slots before the learner applied the lease. The next two collections used four. All three updates used four active groups and 256/256 slices, ARCH-14, the expected source bundle and both v2 mixes. The minimum free guard readings were 9.953 GiB RAM, 20.276 GiB commit and 30.786 GiB disk. There were 7,440 human rows and 84 enchanted draws, with no optional rejections in 1,017 draws.

The scheduled v14080 panel completed 192 pairs at 07:09:51 CET and released the lease. The 39 updates through v14119 used the reduced schedule, with publications at v14096 and v14112. At v14120 the learner returned to eight groups and 512/1,024 slices after a collection dispatched with four slots. Updates v14121–23 passed the eight-slot checks for both collection and learning. The minimum free RAM, commit and disk for those three were 8.932, 16.468 and 30.462 GiB. One supervisor remained with zero retries. The v14144 publication at 07:14:56 CET confirmed the transition. All 24 collections from v14121 through v14144 used eight slots. No decisions from this subsequent launch enter the 192-update receipt. The [return record](../../evidence/perf08-live.json) ends at the first three consecutive eight-slot full updates. Add `--groups` to its 43-update command to inspect both dispatch transitions.

### Windows GPU memory and host release

The optional `--gpu-counters` argument to scripts/schema14_memory.py reads [Windows performance counters](https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetformattedcounterarrayw) without opening a GPU context. Collect the learner and adapter sets in a single query. Within each set, record dedicated usage, shared usage and total committed bytes, in that order. Pair only complete counter triples by adapter and exact learner PID. Compare [process and adapter counters](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/) separately because they can include the same allocations. Keep the two adapters separate too. Treat dedicated usage as diagnostic. Microsoft documents [incorrect process readings](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/gpu-process-memory-counters-report-wrong-value) on affected Windows 10 systems. The measured system ran Windows 11 build 26200. No adapter counter is added to available RAM or to the process-private totals.

The [device reader](../../../scripts/perf08_device.py) selects the adapter with the largest learner commitment observed in the window. It needs all 33 training processes and GPU readings within 50 ms of the system observation. Its paired observations bracket the interval from the end of training to the update record, including the guard and optional host maintenance. Each side must be within one second. Short GPU peaks may be missed between samples. Compare changes in free commit with and without the simultaneous change in all processes' private commit. Other kernel allocations and changes in the commit limit can also contribute.

For the last 23 updates to v12800, 532 of 533 complete-group samples passed the timing test. The busiest adapter's learner commitment ranged from 3.300 to 8.931 GiB. Shared usage ranged from 0.083 to 0.271 GiB. The second adapter's commitment remained near 0.272 GiB. Across 23 paired releases, the median reported device-cache release was 4.016 GiB. The median drop in learner and adapter commitments was 3.060 GiB in each view. Free system commit rose by 3.033 GiB. After allowing for changes in private commit the median increase was 3.069 GiB. The median absolute difference between that increase and the learner's GPU commitment drop was 0.012 GiB. Free physical RAM instead changed by a median of −0.017 GiB. These counter changes show why device-cache releases help the commit budget without proving a physical saving.

The one learner trim with complete pairs in that window occurred at v12784. Its private resident drop was 2.127 GiB. After adjusting for outside private pages, available RAM changed by −0.053 GiB immediately and by +2.105 GiB at the first sample three to four seconds later. Each gain uses the same pre-maintenance observation. Activity in the next collection or update may affect this later sample. No single trim establishes a sustained peak reduction.

### Isolated restore candidate

The [review patch](../../evidence/perf08-seed-prefetch.patch) is inactive. It targets the sources at 8dc18116 and includes injected-response tests. Keep it out of the running checkout. The immediate decision is whether to pursue a timed comparison of a shorter verified cold start. A pass here cannot approve a production switch.

Staged full-native startup restores one group of three and requires its acknowledgement before the next group. Within the isolated group the candidate can send the two nonreserved lanes' empty-history seed requests while setting up their siblings. It checks the stream identity, digest, counters, private record and derived seed. A pending request must match the next reset. The original restore still validates the response identity, seeded acts, every action prefix, menu, private record and final boundary. Practice side effects and actions remain in tuple order. The worker must acknowledge only after all three restores. No concurrent group or weight dispatch is allowed.

The isolated implementation requires the explicit candidate switch `STS2_S14_STAGE_SEEDS=1`, a native acknowledgement, the existing practice bank and a non-desktop worker. Nine injected-response checks passed before the paired evaluations. They cover both snapshot versions, invalid counters and identities, bad private records, action or menu divergence, duplicate pending requests and exclusions for reserved, unseeded and completed streams.

The single coordinated host check requires both the paired EMA and hybrid panels to finish, stable full mode, one BelowNormal core, no other reservation and a maximum of 60 seconds. Use one immutable published group with an active practice stream and two seeded games. Require exact collector records, lane boundaries, no pending replies and a single ordered acknowledgement. Stop on any resource conflict, rotation risk or discrepancy. Do not retry a failed replay. A single group on a restricted core measures parity only.

The [one-group receipt](../../evidence/perf08-restore.json) records the completed check on 16 December after both panels closed, three normal full collections and a fresh reservation check. It used the current published v12624, with the live supervisor at v12643. The local CPU-only harness in artifacts/perf08-restore-layout-20261216/proof.py checked the contract hash, publication, pinned dependencies, fresh group ownership and full settings. A separate kill-on-close job ran the proposed worker on CPU 15. The harness waited 250 ms between checks and imposed a 55 s internal limit. All three hosts inherited the core and priority. The two empty-history requests went out at 1.444 and 3.223 s. Lane 0 verification began at 3.287 s. The three restores replayed 26, 56 and 5 saved choices respectively. Every collector and lane snapshot matched exactly, including active practice, RNG state and ordered choices. The sole group acknowledgement followed all three restorations at 13.017 s. The command exited after 17.178 s.

The test tree peaked at a sampled 496.73 MiB private resident and 577.84 MiB private commit. Minimum observed free RAM, commit and disk were 8.478, 13.894 and 30.721 GiB. Main advanced through v12644 during the test and v12645 by the cleanup check. Only the original supervisor, eight workers and 24 hosts remained. No extra learner or GPU work ran. The evidence covers one equal replay, with no speed estimate or live activation. Timings for receipt of pending responses include time spent verifying other lanes. A future paired comparison would have to use identical frozen groups and matched CPU budgets. It would require separate coordination.

### Recovery headroom

The [startup_three records](../../evidence/perf08-live.json) cover only the first three completed updates of each published launch. Under an evaluation lease, adjusted RAM draw fell from 8.757 to 7.313 GiB between v12208 and v12224. Peak private resident memory went from 7.411 to 5.991 GiB and private commit from 8.029 to 6.793 GiB. First samples of each owned process arrived 1.494 and 4.457 s after launch. These are separate from the longer 16-update comparison.

Ten ordinary starts had an idle reference and three published updates. These were v12352, v12544, v12672, v12800, v12928, v13056, the verified v13184 recovery, v13376, v13760 and v13888. The largest adjusted draw through three updates was 6.930 GiB RAM at v12544 and 16.200 GiB commit at v13888. With the guards and the outside increase below, the separate maxima imply 12.963 and 25.777 GiB free. Rounded up to half a GiB, **13 and 26 GiB cover this startup scenario only**. The first nine starts suggested 25.5 GiB commit. The tenth exceeded that estimate. Even the first 64 updates from v13184 already required 13.033 and 28.531 GiB in that scenario. Do not select recovery limits from the early window.

Use the corresponding report commands below with `--updates 3`, the original watch output, all required observer files and `--burst-log artifacts/s14-memory-pre-12208.jsonl`. For v12672 the first file alone covers startup. For v13184 supply the single vacant observation and the subsequent process series in chronological order. Each record includes the delays relative to creation of its launch log. Exclude v12560, v13504 and v13632 where the observer lacked a vacant reference. The v13376 gap started after the first three updates. The single vacant reading before v13760 was 0.130 s before launch, with the first owned sample 1.594 s after launch. Before v13888 there were nine vacant readings. Use the usual median of the last three. The last was 0.454 s before launch and the first owned sample 1.602 s afterwards.

The [scenario](../../evidence/perf08-live.json) uses the last 60 passive samples over 29.838 s of the v12208 launch ending at the physical trip after v12238. Private working sets outside training grew from 5.705 to 7.739 GiB. Outside private commit grew from 11.942 to 14.019 GiB. Treat that one observed increase as an example. There is no evidence that the same applications were active in every run.

Each column gives GiB needed free before launch. The quiet column adds the operating limit to the maximum observed system draw after subtracting outside private changes. The next column adds the observed increase outside training. Do the arithmetic separately for RAM and commit. The two peaks need not coincide. The cold windows overlap.

| Window from launch | RAM quiet | RAM with growth | Commit quiet | Commit with growth |
|---|---:|---:|---:|---:|
| v12208 with evaluation, first 16 | 13.98 | 16.01 | 22.39 | 24.46 |
| v12224 with evaluation, first 16 | 12.47 | 14.50 | 20.59 | 22.67 |
| v12352 full, first 16 | 11.15 | 13.18 | 24.51 | 26.58 |
| v12352 full, first 64 | 12.69 | 14.72 | 25.19 | 27.27 |
| v12352 full, first 128 | 13.43 | 15.47 | 27.24 | 29.32 |
| v12352 full, all 192 | 14.15 | 16.18 | 27.24 | 29.32 |
| v12800 full, all 128 | 11.85 | 13.88 | 27.77 | 29.85 |
| v13184 full, first 128 | 11.60 | 13.63 | 26.65 | 28.73 |
| v13184 full, all 192 | 11.60 | 13.63 | 27.33 | 29.40 |
| v13760 full, first 64 | 11.01 | 13.05 | 26.51 | 28.58 |
| v13760 full, all 128 | 11.57 | 13.61 | 27.78 | 29.86 |
| v13888 full, first 128 | 11.90 | 13.93 | 28.54 | 30.62 |
| v13888 full, all 192 | 11.90 | 13.93 | 28.54 | 30.62 |

Rounding up to half-GiB increments gives 14 GiB RAM and 29.5 GiB commit for the recovered v13184 rotation with the observed increase. The v12800 control needed 14 GiB and 30 GiB. At v13888 the same calculation gives **14 GiB RAM and 31 GiB commit** through both 128 and 192 updates. The older v12352 window needed 16.18 GiB RAM under the same assumption. A lower RAM requirement during cold restore does not imply a lower commit requirement later. Keep admission at 15/26/15 GiB for full recovery and 10.5/20.5/15 GiB for desktop.

Quick starts alone underestimate the margin needed through the rest of the run. Keep both recovery gates unchanged. These scenarios omit uncertainty, including missed short peaks. They cannot establish a safe lower limit. The current gate also cannot guarantee the entire run under later foreground growth. The independent operating guards remain necessary.

### Historical references

The earlier five uninterrupted full cycles used 8.66–9.05 GiB of whole-system RAM and 20.21–20.89 GiB of commit between the preflight and the lowest update guards. In the closer 48-update v12112 reference these figures were 9.09 and 18.71 GiB. Separate minima may occur at different times. None of these totals isolate the trainer. The non-training processes had about 13–14 GiB private commit. The matched evaluation trials instead had about 11–12 GiB outside. Compare like schedules and use the resident observer where present.

The five pre-change full cycles in the receipts completed 896 published updates at 4,104.88 decisions/s in aggregate. Individual launch-to-launch rates were 4,063–4,121/s including checkpoint drains, exit and watch delay. These cycles predate sequential verified native startup and human-mix-v2. The closer v12112 to v12160 full reference has 48 committed updates with the current human mix and no clean recycle. Its warm rate was 4,209.41/s. Use both comparisons, separate pressure or evaluation windows and include supervisor startup in the rotation result.

The four 192-update controls pooled to 4,111.89 decisions/s. Each saved three times. Only v10944 included an extra pipeline reload, at v11008. The v11328 launch shares the same position in the 256 grid as v12352. The v11904 launch is a shorter 128-update reference. Check the original `ready`, `saved` and `recycle` lines before comparing startup costs.

| Start | Start modulo 256 | Updates | Pipeline reload after launch | Launch to launch, decisions/s |
|---|---:|---:|---:|---:|
| v10752 | 0 | 192 | None | 4,120.62 |
| v10944 | 192 | 192 | 64 | 4,085.52 |
| v11328 | 64 | 192 | None | 4,121.01 |
| v11520 | 0 | 192 | None | 4,120.65 |
| v11904 | 128 | 128 | None | 4,063.31 |

The desktop launch at 21:43:02 CET was the only one of the eight recent trips to publish. The 16 accepted updates ran at 1,297.32/s over 15 warm intervals and 1,224.30/s from launch through the sixteenth update, excluding its final save. Across 105 local launch logs with a ready record through the v12560 launch, ten showed a first desktop update with serial collection and 128-row training slices. None reached a supervised recycle. The watch measured 8.690 GiB of simultaneous private **commit** at its highest complete-group sample before the 21:43 launch's publication. No process-private physical series exists for that run. Do not claim a desktop reduction from this baseline alone.

At that desktop commit peak the learner had 3.825 GiB, workers 2.666 GiB and engines 2.199 GiB. An active desktop [device actor](../../../experiments/silent_online/public_ppo/schema14_gfx.py) holds two pinned CPU tensors of 8 and 16 MiB. The [broker](../../../experiments/silent_online/public_ppo/schema14_gfx_queue.py) uses eight shared 2 MiB slots. Count each slot once. Releasing inactive pinned caches leaves the active tensors intact. The journal's repeated 5-byte cache release in desktop does not measure total pinned residency. Preserve the four concurrent groups and the existing post-acknowledgement worker and simulator trims.

The 31.11 GiB Windows machine had 10.54–13.12 GiB available RAM and 22.16–24.81 GiB free commit immediately before the eight desktop attempts. With unchanged operating guards, the smallest observed allowances were 6.54 GiB RAM and 14.66 GiB commit, before any subsequent growth in foreground apps. The configured desktop restart floor guarantees only 6.5 GiB RAM and 13 GiB commit above the running guards. On several short runs the rest of the system committed around 21 GiB in private process allocations. At 21:43, this outside total ranged from 15.56 to 21.04 GiB through the failed tail. The older logs do not establish which apps were running together. A future requested desktop window must include a real match plus Firefox, Discord and Spotify to establish responsiveness and margins under that load. Do not start or stop them for measurement.

### Desktop collection failures

The [historical failures](../../evidence/perf08-live.json) below are pressure evidence only. They include superseded attempts and the two unpublished updates after v12176. The first two launches preceded the change to release idle desktop worker pages at every handoff. Four attempts overlapped the paired CPU evaluator. The last three had the current handoff rule and no evaluation lease. The later 22:21 launch had no recorded guard error and contributes no failure.

| Start, CET on Dec 15 | Completed updates observed | With eval lease | Last update to trip, RAM GiB | Whole-system draw, RAM GiB | Whole-system draw, commit GiB |
|---|---:|---:|---:|---:|---:|
| 20:29:35 | 1 | 0 | 1.08 | 6.87 | 12.82 |
| 21:05:37 | 4 | 1 | 2.59 | 9.14 | 13.97 |
| 21:10:13 | 6 | 2 | 2.70 | 7.76 | 12.25 |
| 21:21:10 | 7 | 2 | 2.83 | 7.30 | 12.96 |
| 21:32:46 | 5 | 2 | 2.88 | 7.48 | 12.92 |
| 21:43:02 | 18 | 0 | 2.65 | 8.62 | 13.22 |
| 22:06:01 | 3 | 0 | 2.45 | 6.58 | 11.99 |
| 22:10:16 | 6 | 0 | 2.47 | 6.92 | 12.37 |

Use the lower of the successful update margins and the actual failing guard for each reported resource. Other applications can grow or shrink during each window. Under the current desktop handoff rule, the last six failures all occurred after a further drop of 2.45–2.88 GiB available since the last completed update. Starting with 10.5 GiB free and replaying the worst whole-system draw of those six would leave only 1.88 GiB. Even a hypothetical 3 GiB reduction would leave 4.88 GiB, only 0.88 GiB above the operating limit. Commit must be budgeted independently. Replaying the 13.22 GiB draw from 20.5 GiB would leave 7.28 GiB. These are arithmetic stress cases, not forecasts or justification to lower the gates. The actual eight failures were physical, with at least 9.40 GiB commit free at the failing check.

### Foreground budget for a future desktop request

The [idle comparison](../../evidence/perf08-live.json) uses the ten seconds immediately before the v12928 launch. The 19 observations had no training owner, CPU lock, League match, League client, Firefox, Discord or Spotify. Available RAM ranged from 16.621 to 16.694 GiB and free commit from 32.130 to 32.213 GiB. Keep other system use in the baseline. This was an observation of normal activity. No application was started or stopped to obtain it.

Use the last three desktop failures without a concurrent evaluation and with the current worker handoff. Their largest observed whole-system draw was 8.615 GiB RAM and 13.222 GiB commit. For each resource take the larger of the admission threshold and the observed draw plus the operating guard. Subtract that requirement from the median idle reading. The result is the combined additional load that would fit at launch under this scenario. Later foreground changes already contribute to the observed draw. Do not count them a second time.

| GiB | Physical RAM | Commit |
|---|---:|---:|
| Median available before v12928 | 16.677 | 32.192 |
| Needed free in the historical stress case | 12.615 | 20.722 |
| Additional outside use that would fit | 4.062 | 11.470 |
| Additional outside use if RAM draw fell by exactly 3 GiB | 6.177 | 11.470 |

The three actual starts fell 0.069, 2.076 and 1.721 GiB short of the worst-case RAM requirement. All three started with at least 1.475 GiB above the corresponding commit requirement. If 3 GiB physical savings were achieved, the 10.5 GiB RAM admission threshold would limit the additional load. A physical improvement alone would give no extra commit allowance. The calculation cannot establish how much the four applications use together, which programs contributed to the older starts, or whether the desktop remains responsive during a match. Keep the existing thresholds. Verify using actual overlapping samples on the next requested desktop run.

To reproduce the idle median, read `artifacts/s14-memory-wddm-12672.jsonl` for the ten seconds before the creation time of `artifacts/s14-main-20261216-021934.log`. Check the 19 samples with latest v12928, zero pid, no CPU lock, empty train and app groups and no game. Use `available` and `commit_free` in bytes. Use the rows from 21:43:02, 22:06:01 and 22:10:16 of the desktop pressure report below.

### Comparing learner commit at equal ages

Use the [report reader](../../../scripts/perf08_report.py) with `--learner-ages 2 36 74 128` on each 128-update receipt. The first pair compares age 36 with age 2, the first update after the cold trim. The second and third pairs measure ages 37–74 and 75–128. These boundaries come from the v13056 evaluation lease. Use the same boundaries on the other receipts. The reader rejects missing counters, mixed schedules within a window, unpublished data and a reload between endpoints.

The change is a difference of two `residency.private_before` readings in the learner, after the update cache release and before Windows maintenance. The largest of the corresponding `resident_before` readings is a separate measure of physical memory at that point only. For each interval compare the medians of device allocations, reservations and transport size with the recorded pinned allocator high-water mark. These counters do not cover the same memory and cannot be summed. The evaluation process is outside the learner. Different slices, time spent in the interval, saves and trajectories can all affect comparisons.

| Launch | Ages 37–74 | Private commit at 36 GiB | Growth to 74 GiB | At 128 GiB |
|---|---|---:|---:|---:|
| v12672 | Full | 3.932 | 0.750 | 5.332 |
| v12800 | Full | 4.011 | 0.733 | 5.323 |
| v12928 | Full | 3.957 | 0.888 | 5.369 |
| v13056 | Evaluation | 3.872 | 1.746 | 6.403 |
| v13184 | Full | 3.960 | 0.668 | 5.249 |

The v13056 and v13184 processes used the same interval rule. The reduced window accumulated 1.078 GiB more private commit over those 38 updates. At age 128 the difference was 1.155 GiB. Median transport was 341.94 versus 342.33 MiB, median live device storage 0.900 versus 0.912 GiB and the PyTorch pinned allocator peak was 5 bytes in both. The extra learner commitment persisted after returning to full. One mixed rotation cannot establish the allocator or isolate a cause. The other three controls provide context. In particular, v12672 has complete per-update counters despite the gap in the separate passive reader. Use `learner_commit_windows` in the [evidence](../../evidence/perf08-live.json) for the exact tags and matching metric hashes.

#### Commit between publications

Use `--updates 64 --learner-ages 49 64` for the [seven ARCH-14 windows](../../evidence/perf08-live.json) in `learner_commit_ages_50_64`. Each interval starts at the end of age 49 and ends before saving age 64. This excludes the earlier save at age 48 in the two reduced windows. Require 15 accepted updates, the same schedule throughout and no publication or reload between endpoints. A gap in a separate process sampler does not affect the learner's own counters. The failed v13184 prefix is excluded.

| Launch | Schedule | Private commit growth per update, MiB | Growth per wall second, MiB | Growth per slice, KiB |
|---|---|---:|---:|---:|
| v12672 | Full | 15.74 | 1.36 | 66.90–67.18 |
| v12800 | Full | 12.42 | 1.05 | 52.76–52.98 |
| v12928 | Full | 12.06 | 1.02 | 51.23–51.44 |
| v13056 | EMA | 23.29 | 1.11 | 41.33–41.40 |
| v13184 | Full | 10.88 | 0.94 | 46.24–46.43 |
| v13376 | Full | 13.43 | 1.14 | 57.06–57.30 |
| v13504 | EMA | 39.19 | 1.88 | 69.56–69.68 |

Subtract `residency.private_before` at age 49 from the same field at age 64. Divide the difference by 15 or by the change in `learner_end`. To normalize by work, count [training slices](../../../experiments/silent_online/public_ppo/schema14_training.py) as 24 Adam steps times 4,096 divided by `micro_rows`. Add the [target slices](../../../experiments/silent_online/public_ppo/schema14_learner.py) for 49,152 decisions and up to 24 nonterminal lane ends. This gives 240–241 slices per full update and 576–577 during evaluation. Both are counts of prepared slices. A slice can contain many device operations.

The two reduced windows had faster private commit growth per update than all five full references. The differences overlap when divided by elapsed time or slice count. Median post-release live device storage ranged from 0.892 to 0.924 GiB and median transport size from 338.62 to 343.02 MiB. The pinned allocator high-water mark was 5 bytes throughout. These counters do not identify the allocating library. Changes in elapsed time, workload, trimming and slice count occur together. Serial desktop also uses a different collection order. Do not extrapolate its private commit growth from these seven windows.

## Reproduction

For the full native trim comparison, add `--trim-rule grid` to an original control or `--trim-rule interval` to a trial receipt. Begin at launch. This check reconstructs eligibility from the measured resident bytes and each segment's actual start. It rejects missing, extra or failed trims, inconsistent ages and a different last successful trim. It accepts both scheduled evaluation and pressure windows inside a full native run. The ordinary rate comparison still requires a separate complete rotation with no reduced window.

Use the [report reader](../../../scripts/perf08_report.py) with the original Windows creation timestamps. It rejects superseded segments, clipped receipts, missing group samples and inconsistent schedules. It never writes to the training directory. Add `--phases` to separate launch, collection, learner and publication intervals and include any WDDM counters. For a suffix after an observer gap, use `--skip` with the original launch age. The first interval must start after a completed update with no pending publication. The reader requires an observation of each new pointer before the next update. It omits outside-adjusted values without an idle reference.

```powershell
py -3.14 -B -S scripts/perf08_report.py 20261215-231541 --updates 16 --samples artifacts/s14-memory-pre-12208.jsonl
py -3.14 -B -S scripts/perf08_report.py 20261215-233313 --updates 16 --samples artifacts/s14-memory-opt4-12224.jsonl
py -3.14 -B -S scripts/perf08_report.py 20261215-214302 --preflight artifacts/desktop-watch-20261215-202433.log
py -3.14 -B -S scripts/perf08_report.py 20261215-171211 --preflight artifacts/watch-20261215-142423.log
py -3.14 -B -S scripts/perf08_report.py 20261215-200853 --preflight artifacts/hum02-watch-20261215-200853.log
py -3.14 -B -S scripts/perf08_report.py 20261216-000447 --updates 64 --samples artifacts/s14-memory-opt4-12224.jsonl --preflight artifacts/perf08-resume-20261215-233213.log
py -3.14 -B -S scripts/perf08_report.py 20261216-000447 --updates 128 --samples artifacts/s14-memory-opt4-12224.jsonl --burst-log artifacts/s14-memory-pre-12208.jsonl
py -3.14 -B -S scripts/perf08_report.py --desktop-trips artifacts/desktop-watch-20261215-202433.log
py -3.14 -B -S scripts/perf08_report.py 20261216-005040 --updates 16 --samples artifacts/s14-memory-arch14-12560.jsonl --preflight artifacts/mode-stage/watch.log --phases
py -3.14 -B -S scripts/perf08_report.py 20261216-005040 --samples artifacts/s14-memory-arch14-12560.jsonl --preflight artifacts/mode-stage/watch.log --phases
py -3.14 -B -S scripts/perf08_report.py 20261216-012458 --updates 64 --samples artifacts/s14-memory-arch14-12560.jsonl --samples artifacts/s14-memory-follow-exit-12672.jsonl --preflight artifacts/mode-stage/watch.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl
py -3.14 -B -S scripts/perf08_report.py 20261216-012458 --preflight artifacts/mode-stage/watch.log
py -3.14 -B -S scripts/perf08_report.py 20261215-192629 --archive artifacts/s14-rollback-before-mode-v12560 --timings
py -3.14 -B -S scripts/perf08_report.py 20261216-012458 --timings
py -3.14 -B -S scripts/perf08_report.py 20261216-015206 --samples artifacts/s14-memory-wddm-12672.jsonl --preflight artifacts/mode-stage/watch.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl --timings
py -3.14 -B -S scripts/perf08_report.py 20261216-015206 --trim-rule grid
py -3.14 -B -S scripts/perf08_report.py 20261216-021934 --trim-rule grid --samples artifacts/s14-memory-wddm-12672.jsonl --preflight artifacts/mode-stage/watch.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl --timings
py -3.14 -B -S scripts/perf08_report.py 20261216-015206 --trim-rule grid --updates 64 --samples artifacts/s14-memory-wddm-12672.jsonl --preflight artifacts/mode-stage/watch.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl
py -3.14 -B -S scripts/perf08_report.py 20261216-033715 --trim-rule interval --updates 64 --samples artifacts/s14-memory-pre-20261216-033715.jsonl --samples artifacts/s14-memory-v13184-recovery.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl
py -3.14 -B -S scripts/perf08_report.py 20261216-033715 --trim-rule interval --updates 128 --samples artifacts/s14-memory-pre-20261216-033715.jsonl --samples artifacts/s14-memory-v13184-recovery.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl
py -3.14 -B -S scripts/perf08_report.py 20261216-033715 --trim-rule interval --timings --samples artifacts/s14-memory-pre-20261216-033715.jsonl --samples artifacts/s14-memory-v13184-recovery.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl
py -3.14 -B -S scripts/perf08_report.py 20261216-044535 --trim-rule grid --samples artifacts/s14-memory-v13376-controls.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases
py -3.14 -B -S scripts/perf08_report.py 20261216-051857 --groups --trim-rule grid --samples artifacts/s14-memory-v13376-controls.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases --timings
py -3.14 -B -S scripts/perf08_report.py 20261216-054604 --groups --trim-rule grid --samples artifacts/s14-memory-v13376-controls.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl --updates 64
py -3.14 -B -S scripts/perf08_report.py 20261216-054604 --groups --trim-rule grid --samples artifacts/s14-memory-v13376-controls.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl --timings
py -3.14 -B -S scripts/perf08_report.py 20261216-061437 --groups --trim-rule grid --samples artifacts/s14-memory-v13376-controls.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl --updates 3
py -3.14 -B -S scripts/perf08_report.py 20261216-061437 --groups --trim-rule grid --samples artifacts/s14-memory-v13376-controls.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --phases --burst-log artifacts/s14-memory-pre-12208.jsonl --updates 128
py -3.14 -B -S scripts/perf08_report.py 20261216-061437 --groups --trim-rule grid --samples artifacts/s14-memory-v13376-controls.jsonl --preflight artifacts/perf08-recovery-20261216-033715.log --samples artifacts/s14-memory-v14016-tail.jsonl --phases --burst-log artifacts/s14-memory-pre-12208.jsonl --timings
py -3.14 -B -S scripts/perf08_report.py 20261216-065432 --updates 3 --groups
py -3.14 -B -S scripts/perf08_report.py 20261216-065432 --updates 43 --trim-rule grid
py -3.14 -B -S scripts/perf08_report.py 20261216-024703 --updates 128 --learner-ages 2 36 74 128
py -3.14 -B -S scripts/perf08_report.py 20261216-033715 --updates 128 --learner-ages 2 36 74 128
py -3.14 -B -S scripts/perf08_report.py 20261216-012458 --updates 102 --samples artifacts/s14-memory-arch14-12560.jsonl --samples artifacts/s14-memory-follow-exit-12672.jsonl --preflight artifacts/mode-stage/watch.log --phases
py -3.14 -B -S scripts/perf08_report.py 20261216-012458 --skip 105 --samples artifacts/s14-memory-arch14-12560.jsonl --samples artifacts/s14-memory-follow-exit-12672.jsonl --samples artifacts/s14-memory-wddm-12672.jsonl --phases
```

After a contract migration, add `--archive` and the path to the preserved directory containing the old latest.json and protocol.json for a historical receipt. Both the current and preserved pairs must agree internally. The archive version must match a closed segment boundary in the current publication history. Every measured row must use that archived manifest and precede the boundary. The reader never changes either pair, the checkpoint or any restore checks.

For all ordinary examples above before the mode migration, use `--archive artifacts/s14-rollback-before-mode-v12560`. The desktop pressure analysis reads its own launch records. Rechecking the original 192-update receipt after migration reproduced every field. Omitting the archived pair correctly rejected the old manifest. The v12544 launch tag is 20261216-004536. Use the same preflight as the v12352 launch, with the original observer for the first seven completions. For intervals 10–16 call `wall` with skip 9 and count 7, then `observed` on the original samples followed by artifacts/s14-memory-perf08-drain-12544.jsonl. The pause ended the 20 s watch before those seven intervals.

The v12560 ARCH-14 supervisor uses the separate watch output artifacts/mode-stage/watch.log. Look up launches under the main artifacts directory even when the redirected watch log is in a subdirectory. Verify the mode manifest, practice row count and total row count independently. Require collection margin coverage from input v12544. Keep the two contracts in separate measurements.

Pass adjacent observer files in chronological order with repeated `--samples`. Records may neither overlap nor be reordered. At 01:33:59 CET the first reader closed and a second continued on the same supervisor. The handoff gap was 0.894 s with all 33 processes present on both sides. Match the launch tag and the actual learner. A PID file can still name a previous process during startup. After a confirmed rotation an unowned observation can establish the time of the final pointer only if the tag, mode and version agree, no lock is present and the gap is at most two seconds. A missing earlier pointer still invalidates the phase report.

The optional preflight path is the original redirected watcher output. Pair each guard line in order with the launches between file creation and the final write, allowing two seconds to start the last process. The count must agree, including failed launches. Use a single live watch and retain every launch log in the original directory. For the unadjusted system change, subtract the lowest recorded update margin from that start guard. Include both the in-update minimum and the post-update reading. Historical receipts may miss start or save transients. The outside private commit range in the slower watch excludes learner, actors and engines. It cannot adjust historical physical memory.

In the matched runs, the observer sampled every 0.51 seconds or faster after the first PID observation. A save is bracketed by the final update timestamp and the first sample with the new pointer. Short transients can fall between samples. Report the independent in-update guard minima too. The system draw estimate subtracts the change in all other processes' private usage from the change in available memory, using up to three recent idle samples before launch. It includes shared or driver memory once, along with unrelated changes to file-backed and kernel allocations. It is an estimate, never an amount to add to process-private totals. Missing idle samples leave this estimate unset.

## Counters

All eight December 15 desktop failures reached the existing guard inside Workers.collect. In the 21:43 launch the completed rows had a minimum of 5.68 GiB available through update 18. The failed collection then reached 3.931 GiB. The last completed post-update figure was 6.586 GiB. Its gap to the failing reading is 2.655 GiB of whole-system RAM. The update record alone misses this event because collection uses its own guard.

The supervisor after v12352 captures collection_min_headroom_gib from those same checks, separately for each batch. The pipeline freezes these values at the same time as the public device counters, before the next prefetch. During overlap a collection can coincide with the previous learner update. A failed operation does not publish an update or a new metric. Inspect its actual guard error and keep the last published pointer. Compare historical min_headroom_gib with the same field on new runs. Separately report coverage and the new collection minima. Neither field measures process-private memory.

The sampler also records apps_present as a set of application categories without titles, command lines or URLs. A League launcher alone does not count as a match. The report counts simultaneous game, browser, voice client and music process samples separately in all_four_samples. An older sample without per-category presence cannot establish this overlap. Process presence alone cannot establish gameplay latency.

The second v12672 reader records CPU lock presence separately. When the lock closes it keeps counting only a previously identified Python learner with the same watch tag, PID and Windows creation time. The observer checks its own creation timestamp against GetProcessTimes. It does not record individual start times. For a confirmed rotation, the retirement window begins at the first owned observation of the final pointer. That endpoint is shared with the save bracket. Use maxima across the windows. The exit flag requires an observation of the owner's absence under the same tag, with no CPU lock, within two seconds of the last identified process sample. An unobserved exit is never proof of a release.

The [local watcher](schema14_interfaces.md#recovery-watch) records a nested memory_wait field during recovery. Use the actual blocker and sample count to distinguish waiting below a gate from the five-minute backoff. The watcher started at 23:32:13 CET predated this telemetry and exited during the v12560 handoff. The replacement started at 00:50:40 CET. Check live ownership rather than reusing a historical PID.

Run `py -3.14 -B -S scripts/schema14_memory.py` from the repository root on x64 Windows for one sample. Add `--out artifacts/s14-memory-example.jsonl --duration 1800 --interval 0.5` for a new bounded log. An adjacent file with the same stem and the extension `.stop` ends sampling. This reader cannot launch or attach a supervisor. Keep raw logs local.

The reader hit a permission error opening the watch state after 04:21:55.582 CET in the v13376 process. A replacement reader began at 04:28:11.433. Both endpoints had the same owner and all 33 training processes. Omit the intervals ending at v13385–13417 from physical comparisons. No interpolation across those 375.851 s. Update logs and the watch continued. This gap came after the complete v13184 rotation.

The revised reader checks the file identity, size and modification time of the two atomically replaced JSON files before opening them again. A new read denied by Windows can retry after 10, 20 and 40 ms. A persistent failure ends observation. Never reuse an earlier value when a replacement cannot be read. Always read the PID file directly. A local test found that holding a read handle with delete sharing still allowed Windows to deny a replacement. No handle is retained between samples.

Each role contains a process count, private working set in bytes and private commit in bytes from a single Windows process snapshot. The observer checks offsets on its own process against GetProcessMemoryInfo. It groups the supervisor, direct Python workers and their simulator children. The apps group covers League, Firefox, Discord and Spotify when present. The game flag requires the actual game process. The system-wide private total already includes those groups. Never sum their RSS. Private working sets exclude shared mappings, file-backed code, some driver allocations and the file cache. Compare simultaneous totals at each sample. Do not add independent role peaks. Cross-check against available system RAM, free commit and the non-training workload. System deltas alone cannot isolate trainer effects.

The old watch-memory.jsonl contains private commit only. The guard line and update minima measure system headroom. Neither establishes past private residency. ROCm allocator releases and pinned allocator counters also need separate labels. Match the launch PID, timestamps, gates and publication records before comparing runs.

The local learner uses PyTorch 2.14 with ROCm 10.1. The [pinned allocator counters](https://docs.pytorch.org/docs/2.14/generated/torch.cuda.memory.host_memory_stats.html) include the allocator's live and cached host blocks. They do not measure the whole process or every memory allocation made through the [HIP runtime](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html). [HIP device cache releases](https://docs.pytorch.org/docs/2.14/notes/hip.html#memory-management) return idle device allocations. Never count them as freed system RAM. During the v12352 cycle, the first and last post-update live device counters were each about 0.902 GiB. Learner private commit before maintenance moved from 2.955 to 5.827 GiB. The diagnostic heap's allocated bytes moved from 1.930 to 4.376 GiB. These observations locate much of the growth in live heap allocations. They do not identify which library owns those allocations or prove a leak.
