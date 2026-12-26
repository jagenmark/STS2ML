# ARCH-11 · Schema 14 implementation interfaces

[REG-10](schema14-hl-gauss.md) adds an offline opt-in learner value specification to full checkpoints and EMA archives. The scalar factory rejects a converted checkpoint. Public actor manifests remain unchanged.

[PERF-06](../perf-legacy/perf06.md) documents the independent practice opening rule, guarded private CPU extensions, one-shot profiler, restore checks and the read-only journal tools.

[RL-01](../../combat_practice.md#schema-14-live-practice) adds optional signed practice stream data at v4032. Resume with schema14_main.py. Keep practice terminations separate from full-game telemetry.

## Engine recovery

A single supervisor log can span multiple pipeline segments. Match all ready records to the trailing journal entries in order. Each internal reload requires contiguous updates and a published checkpoint at the next 256 boundary, with matching end and start entries. Use only the final segment to verify the current publication and count unpublished updates.

On an exact live play_card turn timeout or invalid hand index, the watcher can resume a fresh process from the latest complete publication. Discard the unpublished suffix. Never skip an action, mark a loss, rewrite a checkpoint, or silently choose an older version. The original logs remain available for diagnosis.

For ARCH-15 the transition receipt in `train/sequence-start.json` binds the first combined version. Only its initial save at N+4 may fall off the 16 grid. The converted archive has 530 entries, rising to 566 once Adam initializes the forecast moments. See [joint deployment](schema14-aux234.md#joint-deployment-and-rollback).

The [classifier](../../../scripts/schema14_engine_retry.py) checks the duplicated worker traceback, segment and publication, pinned manifest and checkpoint ZIP including CRC. Under the watch lock, exclusive creation of engine-recoveries/vN.json reserves one attempt per version even across watcher restarts. Two reservations per rolling hour are allowed. The two newest recovery checkpoints are excluded from pruning for manual rollback. Keep the receipts. Use a separate vN.pin to retain any point longer.

If a previous watcher exits with a matching fault, the incident handler can use `pwsh -NoProfile -File scripts/schema14_watch.ps1 -Resume -WaitForMemory -RecoverTag YYYYMMDD-HHMMSS` in the same mode (add `-Desktop -GpuInference` for GPU desktop). For other crashes, timeouts, or code/host bugs, nightwatch and agents are authorized to diagnose, pin the pre-incident checkpoint (`vN.pin`) for lossless rollback, apply a tested fix if needed, and resume in the selected mode via `pwsh -NoProfile -File scripts/schema14_watch.ps1 -Resume -WaitForMemory` (capped at 3 attempts per checkpoint without progress; respect intentional `STOP` files, resource checks, and checkpoint integrity). Verify healthy resumed updates and leave a short incident summary.

## Resume checkpoint retention

CKPT-02 applies only to full Schema 14 resume files in the main train directory. Each is self-contained, including the pending behavior policy. After replacing latest.json the supervisor checks the pointer and protocol, refuses unexpected pending saves and inspects the newest three ZIP directories for model metadata and tensor data. This is a structural check, not a full restore. A failed check defers cleanup and logs the exception. Disk guards remain active.

Always keep the latest three, existing v0, v4, v3920, v4032, v4096, v4512, v4516, v9728 and v9824, hardlinked files and files with a sibling vN.pin or vN.pt.pin. Pin research inputs before starting a job. Keep the highest version per four-hour UTC bucket for the newest 24 hours and per UTC day for older files up to seven days, using checkpoint modification times relative to the newest publication. A removed full checkpoint can no longer resume training at that version. This never prunes separate rollback directories, metrics, episodes, evaluations or the [EMA archive](#ema-archive). Its existing weight retention applies independently.

For a read-only preview use schema14_retention.prune(train, version, manifest) with the current published values. Only the publisher should execute pruning during training. The first stopped execution at v9920 removed 14 older checkpoints after a preview and a full ZIP CRC check of v9920. The former 192–240 update sweep missed irregular saves and kept every multiple of 512 indefinitely.

## Continuous main

[ARCH-14](schema14-mode.md) adds an episode mode to the public context. Select the matching actor by manifest for training and evaluation. Use the current CPU packer and normal recovery procedure in [Active Main Run](../../windows-workstation.md#run-settings).

[PERF-08](perf08.md) pins the source-matched opt4 CPU packer from v12224. New practice fights use v2. Active v1 practice fights finish under their saved menu contract. The verified replay, schedule and guards are unchanged.

On native resume, start one worker group at a time and require its restored lane tuple before starting another group. This avoids dispatching weights into an already closed worker pipe and preserves the original restoration traceback. Each group has a 90-second deadline and the parent checks the resource guard while waiting. A mismatch aborts startup. Desktop keeps lazy initialization. The first ready line still requires verification against actual updates.

[PERF-07](../perf-legacy/perf07.md) describes the post-v4736 transport, actual slice sizes and the one verified fresh-game Shiv recovery. An unverified active transition is still fatal.

[Combat host v2](schema14-enemies.md#combat-host-v2) applies from v3920. Preserve both host builds. Resume only with matching protocol and latest manifest.

The user approved the scratch run on 14 December 2026. See [active settings](../../windows-workstation.md#run-settings) for topology, binary and resource guards. The pinned Schema 13 retirement marker must remain unchanged. The main runner shares the exclusive Windows lock with private benchmarks. Never launch competing GPU jobs.

From the project root, after checking ownership, available resources, the absence of another trainer and the reason for the last exit, resume a clean boundary with the following command. A new run without `--resume` requires a new empty run directory. Do not remove an unknown STOP.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
.venv/rocm/Scripts/python.exe -B -u experiments/silent_online/public_ppo/schema14_main.py --out artifacts/public-ppo-schema14-v114-main --resume
```

Create `STOP` in the Schema 14 run root to drain the current block. Check `train/latest.json` and the matching complete vN.pt before resuming. After v4144, rejoin the next 64-update boundary. Check STOP before starting the final update on each 16-update grid to avoid launching another collection. An unexpected exit can lose up to 64 updates. Publish and fsync before applying [resume checkpoint retention](#resume-checkpoint-retention). Recycle the 24 simulators at 256-update boundaries to bound temporary logs. A resource failure or an invalid observation stops the process. There is no blind failure retry. Never restore an incomplete block.

STS2 Notes uses the appended segment journal, paired metrics and episode receipts. One metric at input version N means version N+1 has completed. Receipt ordering follows the decision offset and lane. A resumed segment supersedes earlier provisional rows at the same or higher input version. The dashboard keeps prior-schema history and labels archived evaluations separately. See [paired evaluation](../../combat_practice.md#schema-14-selection) for the two-hour Windows task. Follow [checkpoint conflict recovery](schema14-migration-audit.md#checkpoint-recovery) before resuming after an interrupted save.

The first run reached v12 before an event returned the rendered card name Sucker Punch+. The last published state was v4. The encoder now represents a known title followed by a plus suffix with its existing base title and numeric upgrade field. It keeps the frozen vocabulary intact and rejects unknown names. Replayed updates replace the uncommitted suffix.

### Event catalog coverage

Schema 13's feature sketch could hash an unfamiliar option string. Schema 14 uses field-specific embedding IDs. Keep those IDs fixed across resumes. On a missing string, the tensor encoder accepts unambiguous English titles from the matching pinned family only when the target exists. Mighty Wings uses its relic identity. Empty declared slots and Ranwid's generic item labels use field presence only. Bath event descriptions share the corresponding item description key. Unknown names still fail.

Run the CPU tests in test_schema14_vocab.py and test_schema14_main.py when the game or vocabulary changes. The catalog check covers 222 option keys and 11,504 generated variants. The optional local source check reads 48 event StringVar declarations in the v0.114 inspection tree. Trial's two narrative-only substitutions are outside the observation. This checks declarations, defaults and selected rendered forms. New runtime combinations can still fail. The five historical panels cover 1,524 menus.

## Phase 2

The user approved this transition after deteriorating act clears. In v3520–3775, 65.58% of 18,687 fresh runs cleared Act 1 and 4.03% cleared Act 2. In v4352–4479 the corresponding rates were 57.67% and 2.97% over 8,901 games. Practice, host and precision changes overlap that history. No causal inference is implied.

Use [active settings](../../windows-workstation.md#run-settings). The last phase 1 checkpoint v4512 is immutable. The main entry advances the in-memory learner there before any collection. Restore its previous actor, all streams, practice histories, Adam moments, EMA and RNG. A retry from the same boundary repeats that transition from its original state. Later saves already carry stage 1. Reject inconsistent stages or decision counts. The first short block publishes at v4516, then rejoin the ordinary grid. No stage 2 transition is scheduled.

The first attempt ended before publication when the host could not resolve a Shiv in the combat ID database while replaying a new practice prefix. Ignore that segment's three unpublished updates when comparing learning curves. On the overlapping path only that exact host error during a new practice draw permits a counted rejection and fresh reset. Required restores, transport failures and other host errors still fail closed. A live game cannot be rejected. See the [verified replay](../perf-legacy/perf07.md#recovery-at-v4736).

Two epochs at the same effective minibatch preserve optimizer steps per decision. EMA retention is time-scaled by decisions. Compare fresh act clears, floor and wins per decision and hour, separately from practice. Check memory, policy lag, clipping and throughput. Use the existing resource stops. Hold further schedule changes if results are inconclusive.

## Precision and collection

ARCH-11, 14 December 2026. Decide whether selective BF16 saves learner time with small policy drift on one private generation. During an owned maintenance pause, [schema14_precision.py](../../../experiments/silent_online/public_ppo/schema14_precision.py) requires the exact Schema 14 STOP digest, the exclusive CPU lock and standard guards. Compare against FP32 using identical data, initial weights, optimizer state and shuffle generator. Keep FP32 on invalid numbers or ambiguous speed. The script never publishes a checkpoint.

At v4144 one batch contained 24,576 decisions including 3,072 practice rows. Full update times in FP32, BF16, BF16, FP32 order were 8.138, 5.272, 4.870 and 6.209 seconds. First-pass warmup may inflate the first result. Maximum absolute differences before optimization were 0.09694 logits, 0.00771 action probability, 0.00445 value and 0.00500 continuation. Peak gradient norms were 0.19711 and 0.19738. Numerical equivalence and playing strength are unproven.

Adopted in the supervised entry only. Packed transformer projections return FP32 before attention, residuals or GELU. At v4144 policy and critic heads remained FP32. See [v4592](../perf-legacy/perf06.md#live-at-v4592) for selective head BF16. GAE, optimizer and native CPU inference stay FP32. The precision choice is a runner setting, not a weight conversion. Check learner_bf16 on resume. [Practice overlap](../../combat_practice.md#schema-14-live-practice) and fewer checkpoint drains changed simultaneously. Use elapsed wall time across several blocks for sustained throughput.

## Detailed evaluation

The existing STS2ML-S14-PairedEMA Windows task runs every two hours under the signed-in user. Training requires 4 GiB available RAM, 7.5 GiB free commit and 15 GiB disk. Its concurrent idle CPU evaluator yields earlier at 5, 9 and 16 GiB respectively. These are free-space margins. The extra 1 GiB RAM is a scheduling cushion, not a measured model requirement.

The launcher retries only resource exits (75) after two minutes for up to 45 minutes within the one-hour task limit. The evaluator closes its simulator and exits between attempts. At startup and between retries a missing training lock now waits in 15-second increments within the same deadline. A planned learner rotation at v6848 interrupted the v6784 panel after 156 pairs. The former loop exited when the lock was still absent after 120 seconds. STOP prevents a new attempt. Integrity errors abort the job. The next invocation finishes pending work before selecting a newer version. A single hard link in paired-evals/pending pins the source even after training rotates it. Each finished game is atomically saved there with a compressed trace authenticated by a Windows user-bound DPAPI-protected key. Never import foreign recovery files. Preserve resume.dpapi until pending work completes. A retry replays at most the interrupted game. After publishing both detailed reports and the paired summary, remove only the job's traces and link. Smoke runs bypass this journal.

Read paired-evaluation.log and the pending trace count (384 at completion before cleanup) to check progress. Inspect both policies in STS2 Notes Eval and their seed routes under Eval map. A stale report during a retry still represents the last completed panel.

### EMA archive

Before publishing a new 192-pair report, the evaluator writes and checks the exact EMA actor and critic plus inference contract under `artifacts/public-ppo-schema14-v114-main/ema-archive/vN.pt`. The adjacent JSON records SHA-256 and the report timestamp. Use `schema14_ema_archive.load_ema(path)` on CPU. Backfill can read this copy after training rotation. It omits optimizer, lane and simulator state and cannot resume training. Keep the critic and private vocabulary local. Export only the public actor, public vocabulary and architecture for laptop inference.

After publication preserve every snapshot for 48 hours, then the last per UTC day indefinitely. To preserve another version, create an empty sibling file such as `v4096.pin` before expiry and leave it in place. The archive never removes pins. Call `prune(folder)` for a dry run. Training checkpoints rotate independently. The v4096 milestone yielded a verified 44.15 MiB archive. No source survived locally for v5760.

### Evaluation scheduling

For a one-off crossover run `pwsh -NoProfile -File scripts/schema14_hybrid.ps1 -Version 12560`.
The idle CPU runner waits for the matching ordinary 192-pair report, uses the same
exclusive evaluator lock and training lease, and requires at least 35 minutes
before the next scheduled panel to start. Rerun the same command after a resource
timeout. It reuses authenticated receipts from the same protocol only.
Use archived ARCH-14 EMA weights and matching menu rules. The only unversioned
reference allowed is v12560, collected under shop v2 before journal versioning.
Subsequent ordinary panels include menu rules in their signed journal identity.

The two additional arms choose greedily in combat or macro respectively and
sample elsewhere. Both consume one RNG draw per menu to align decision indices.
All arms use full-game mode. Seeds 0 and 97 also replay both reference strategies
and must match their receipts. See `hybrid-evals/vN/progress.json` for partial
results and `finished.json` for all 192 seeds. Each contrast switches one domain
from sampled to greedy holding the other fixed. Higher and lower count raw
per-seed changes (higher step-limit counts are undesirable). Paired standard
errors describe variation across these reused seeds. Interaction is greedy
minus both hybrids plus sampled. Trajectories can diverge after one choice,
so the contrasts include downstream effects. No training settings are tuned.

The Windows paired evaluator opens a unique delete-on-close request under paired-evals before importing Torch. During the next update the learner limits upcoming dispatch to four groups, uses at most 256-row forward and target slices and releases idle caches. A completed reduced update acknowledges that request. Only then may the evaluator load its model, subject to all startup and running guards. A missing acknowledgement after 150 seconds yields to the existing retry loop. The evaluator closing, failing or exiting releases the request. Stale acknowledgements never enable another request. A resumed panel keeps its pinned checkpoint.

Full mode also reduces the next dispatch and learner slices below 5.5 GiB RAM or 10 GiB commit free. After pressure, require two consecutive generation checks with at least 6 GiB RAM and 11 GiB commit free. Desktop retains its own settings. The learner checks between collections. An already collected batch can therefore have the previous concurrency. All lanes and the selected actor backend remain in place. The number of decisions, Adam batches, practice allocation, EMA and learning rate stay fixed. Microbatch regrouping can affect floating-point rounding. At a reduced 16-generation boundary, drain and publish early, then rejoin the regular grid. This reduces possible lost work without relaxing the independent emergency guards.

The paired CPU job uses schema14_eval.py and schema14_report.py. The latter requires the existing Schema 10 EMA reporting modules in artifacts. A complete 192-pair panel publishes sampled and greedy EMA summaries and separate receipt and route directories. Route seeds use S14_EVAL_ followed by seven digits. The menu values use the public fallback, without privileged inputs. [Inventory valuation](../../../experiments/silent_online/public_ppo/schema14_valuation.py) compares the public EMA macro value before and after adding one item to the same observation. This is a critic estimate in reward units. It is not a win probability or the effect of taking the item in a simulation. The card+ row adds a leveled copy, rather than upgrading an existing copy. Observed cards and validated upgrade previews are used, excluding fallback copies without a preview. Already-owned relics are excluded. Both sides of a potion contrast receive the same spare slot when the belt is full. Report sample size, standard error and available acts per item. The website derives category means from base cards.

New panels sample every sixth seed per mode, retaining one hashed state per act and phase per game (map, shop or card reward), then round-robin up to 48 observations. Earlier completed games in a resumed old journal can lack samples. Recompute the public baseline within 1e-5 before publication. Select the first public critic output, excluding the continuation result. A fixed target-free candidate from the original menu satisfies the native ABI for both sides. Only the public context enters valuation. A changed belt can invalidate the original discard menu. Fully journaled panels skip simulator startup. Startup reserves 0.6 GiB above the 5 GiB running threshold for loading the evaluator. No GPU or training pause.

For an archived report with both receipts and its original weights, place its integer version in paired-evals/backfill.request. The regular launcher runs --backfill first with a separate authenticated journal. It replays every twelfth seed plus the first three Act 3 arrivals per mode and requires identical full receipts. Only the valuation fields are merged into each versioned summary. Existing counts, timestamps and routes remain intact. Check the request suffix and log after completion. A failed archive is set aside so regular panels can continue. Short panels stay in the smoke directory. Preserve the slim paired receipt as well as both detailed reports.

## Parallel rollout

The next run stopped after v19 on Dingy Dagger. The pinned English cards file has three variant title keys for this card. Map those to its model title and a numeric tier. Restart from v16 passed the prior failure. The first and repeated v18 updates took 8.672 and 6.328 seconds, v19 took 8.797 and 6.797 seconds. Both runs used the worker optimization. Menu counts matched, some floating-point diagnostics differed. These wall times include CPU staging. No isolated GPU timing or clock telemetry was captured.

### Synchronized combat export

The 16 December training incidents in the hand iterator and PublicPile both followed play_card. Their stacks identify the reader, not the concurrent writer. Training now selects the private perf06-map-sync1 adapter on the next supervised learner start. Existing learners keep their original adapter. The unchanged combat-v2 and game hashes remain part of the verified contract. The adapter adds its own source, Harmony and output hashes. Check save_bundle in the per-update journal and the actual host command lines. Evaluators using the direct host do not load this adapter.

CombatSync installs Harmony hooks before simulator construction in each private process. The host's normal executor wait is followed by a check of the actual PlayCardAction task. A pending player selection can return before the task finishes. Pumping occurs outside the pile monitor. Each combat view and training detail export excludes concurrent writes through the six CardPile mutators, including shuffle and clear. Nested reads are allowed for prompt views. Reentrant writes, a five-second gate timeout or an unfinished card without a prompt after five additional seconds are errors. Keep the existing narrowly classified clean-prefix recovery. Never drop a card, suppress a missing row or resample an action.

For a fresh build use scripts/perf06_helper.py with an empty artifacts/perf06-map-sync1 folder under the PERF-06 CPU safeguards. Preserve existing bundles. Run scripts/perf06_sync_check.py in an available CPU window for the real patched pile contention check and controlled prompt and task checks. For the private comparison, scripts/perf06_restore.py uses the v4416 fixture with its original snapshot version. Compare the reference digests across both adapters, including the two special cases. The original and synchronized adapters matched on all eight cases and 103 state witnesses per path, including three in-flight snapshots. This does not reproduce the original race or prove that other asynchronous engine code is safe.

### Recovery watch

The local watcher reports faults to the existing incident webhook. A successful delivery or completed incident turn does not prove that training resumed. For an unresolved unplanned stop, the incident handler must recheck the local tag and state, then hand ownership to the main conversation within three minutes of initial diagnosis. Include the failure, checkpoint, checks, and any required approval. Deduplicate by incident tag and do not launch after handoff. Report failed delivery explicitly. Deliberate pauses and stale notifications require no escalation. Unknown timeouts and integrity errors still block automatic retry.

The [parent collection timings](perf08.md#native-group-timings) use collection_group_times for eight-group native collections. Interpret slots at dispatch separately from the learner's subsequent active_groups. A single wait result has one observation time for all its replies. Read order and actual engine completion order may differ. No device requests, worker payloads, recovery rules or schedules are changed.

The [full native trim trial](perf08.md#clean-rotation-and-trim-decision) ended. Learners check the original age 1 and 16-update grid at 1.5 GiB in ordinary full mode. Reduced schedules and desktop keep their original intervals and thresholds. Keep watch and recovery decisions independent of these counters.

From the v13184 recovery, the [healthy wait](perf08.md#wake-on-process-exit) ends on a confirmed exit of the checked process or after the usual 20 seconds. An exit triggers a new pass through the checks below. It grants no restart by itself. A changed PID, a reused process identity or a conflicting recycle marker is a safety hold. An unconfirmed wait failure retains the remainder of the regular interval. Leave the current watch in charge.

See [learner maintenance](perf08.md#learner-maintenance) for the segment_residency, residency and pinned_host counters from the v12352 supervisor. Keep monitoring free RAM and free commit regardless of any reported cache or working set release.

The first new supervisor after v12352 also records collection_min_headroom_gib for the received batch. Check it separately from min_headroom_gib. A failing collection may have only the original error log. Respect the same RAM, commit and disk guards. No change to scheduling or verified recovery. See [collection counters](perf08.md#counters).

The next watchdog started after the v12224 recovery also reports `memory_wait` in watch-state.json. During sampling, inspect `free_gib`, `required_gib`, `blocked`, `stable` and `needed`. During the five-minute backoff after repeated confirmed memory trips, `resume_checks_utc` gives the expected start of the next checks. This is diagnostic information. A live waiting watcher owns the restart, including during backoff. Older watchers record only the waiting status. Do not start a replacement for new telemetry. Other faults still require incident review after two unsuccessful retries.

The supervised launcher supplies --supervised-recycle. See [active limits](../../windows-workstation.md#run-settings). Unlike an in-process segment rotation, the whole process exits after publication validation and host cleanup. A final recycle line must match the recorded PID and latest version, with empty stderr for the planned path. The watch waits for process exit, respects STOP and runs normal launch checks without charging a fault retry. After a verified recycle, allow up to 60 seconds for competing processes to exit. On any supervised resume, if the sole conflict is the exact Notes lab simulator DLL, wait up to 160 seconds for actual exit to cover its 120-second idle timeout. Log conflicts every three seconds for this case and every five seconds during ordinary recycle waits. Never terminate them or launch while they remain. STOP and a competing CPU lock still block startup. Other exits use normal incident handling. Unsupervised launches do not opt in.

The trainer releases its exclusive CPU lock before Python finishes exiting. After the [v12672 race](perf08.md#supervisor-exit-at-v12672), the watch started at v13184 also reports `recycling` while a verified retiring Python owner is still present. It rechecks once per second until the PID exits. STOP wins, a changed owner, marker, lock or version blocks launch, and a late error follows the ordinary error classification. A lingering process still triggers the five-minute stall limit. Immediately before a planned relaunch the watch verifies the same owner is gone and the publication, terminal marker and error tail still match. Leave a live watcher in control even when it predates the fix. Run `pwsh -NoProfile -File scripts/schema14_watch.ps1 -SelfTest` to check the decision sequence offline.

In phase 2 the GPU cache can temporarily coincide with low Windows commit. Before upload release inactive reservations from 4 GiB when free commit is below 12 GiB. At Adam boundaries allow one earlier trim per generation below 10.5 GiB with at least 3 GiB inactive if no release occurred yet. Preserve emergency release rules. Inspect min_headroom_gib in metrics, pressure lines for allocator bytes at guard failures and system_process_private in watch-memory.jsonl. Total process private bytes do not include all system commit. A low-water sample is a sampled minimum, not a continuous measurement.

Check [the active contract](../../windows-workstation.md#run-settings) first. Full speed is the default. Use the same switches on supervised resume and attachment. The following options apply to the PowerShell watcher.

| Selected operation | Additional switches | Actor behavior |
| --- | --- | --- |
| Full speed | None | Native FP32 with overlapped scoring |
| Desktop | `-Desktop` or `-HalfSpeed` | Native FP32 with limited concurrency |
| Desktop with GPU inference | `-Desktop -GpuInference` | Public trunk on the learner GPU, native FP32 policy head |

The trainer accepts `--desktop` or `--half-speed` with optional `--gpu-inference` on resume. The device option requires the verified phase 2 deployment. The watcher records mode and actor_backend in watch-state.json. Older records without actor_backend used native inference. On recovery, preserve both recorded choices. Check the command line and recent metrics if a record conflicts. Never retry by silently changing backend. A change of mode requires a graceful drain and an authorized supervised restart. Do not start a second trainer.

Check mode, active_groups, host_gc_conserve, actor_backend, group_cache, native_overlap, collection_seconds, update_seconds and learner_cache_releases in new metrics. Only the GPU actor reports public_device batch, request, menu, action and service counters. Verify those counters on three new updates and measure memory and CPU with the intended desktop workload before drawing conclusions about responsiveness. See [desktop collection](../perf-legacy/perf07.md#desktop-collection) and [device parity](../perf-legacy/perf07.md#device-parity-and-throughput).

The user authorized a local Windows watcher and an incident-only T3 handler for Schema 14. The local process checks the trainer PID, exclusive lock and log freshness every 20 seconds. Five minutes without a new log entry sends an incident without killing a live process. STOP ends monitoring. The watcher checks the last nonblank line of the final 64 stderr lines. An empty error tail, a recognized broken connection or an exact Pilot headroom exception for low RAM or commit with at least 15 GiB free disk can trigger up to two supervised retries. Other failures go to incident review. Memory-wait samples available RAM and commit every 20 seconds until four consecutive readings span one minute at or above 15/26 GiB (full) or 10.5/20.5 GiB (low-memory desktop). These are conservative prelaunch estimates after the previous processes exit. A low reading resets the count. Disk below 15 GiB blocks recovery. STOP cancels it. Running thresholds remain 4/7.5/15 GiB for physical, commit and disk. OOM exceptions, corrupted data and unknown errors are never classified as transient memory pressure.

The watch records failed_at and verified in watch-state.json. Verification needs at least three new updates and progress past the previous failed update. Reset the retry count only after verification and a newer published checkpoint. Do not launch another session simply to clear the retry count. During normal operation watch-memory.jsonl records process private bytes for the trainer, direct Python workers and their simulator children by version. Compare complete worker groups at the same offset across multiple rotations with system headroom in ram.jsonl. Private bytes exclude shared allocations and are not resident memory. The watcher checks reservations and process conflicts before launch. The trainer enforces the pinned contract and checks its own resources again.

On 16 December the run ending at provisional v15433 failed in combat-v2 while enumerating Hand.Cards at RunSimulator.cs line 2090. Resume from published v15424. The collector recognizes only the exact eight-frame export stack, error message, runtime identity and pending action. It closes the failed host, regenerates the pre-action boundary on a new host and checks every prefix digest, the frame, menu and command before repeating the original play without resampling. Active practice replays its own opening and boss bridge and verifies private labels without importing the queue again. This shares one recovery allowance with the Shiv path per in-memory episode. The log marker is `Verified hand read replay`. Recovery is never recursive and does not apply to checkpoint restoration. The writer responsible for the original concurrent mutation is unknown.

After provisional v15637 the error was a null reference in PublicPile at ObservationExport.cs:188 while building a combat decision. The restart from v15616 also recognizes this exact eight-frame stack paired with its own message, using the same single replay allowance. Both paths now log `Verified card export replay`. Neither the offending pile nor the source of the null reference is known. Do not discard null cards, reuse partial observations or retry on the same host.

Inspect `watch-state.json` in the Schema 14 run directory, the matching `artifacts/s14-main-<tag>.log` and `.err`, and `train/latest.json`. Treat a stale heartbeat as unverified. Check any active user instructions, locks and the actual process list before taking action. Do not retry unknown or repeated faults without a verified fix. In particular, rebuild the compiled projection from the CPU environment after changing schema14_public.py. Run the focused CPU regression before restarting. Never remove a manual STOP or bypass the safety guards.

After an incident, with no remaining trainer or watcher, run from the project root in PowerShell 7. The watcher launches the trainer with --resume. Verify a fresh heartbeat, exactly one supervisor and three new updates with correct counters, including progress beyond the previous fault when possible.

```powershell
$tag = Get-Date -Format yyyyMMdd-HHmmss
Start-Process -FilePath (Get-Command pwsh).Source -WindowStyle Hidden -WorkingDirectory $PWD.Path -ArgumentList "-NoProfile -File scripts/schema14_watch.ps1 -Resume" -RedirectStandardOutput "artifacts/watch-$tag.log" -RedirectStandardError "artifacts/watch-$tag.err"
```

For an already running trainer use `-Tag yyyyMMdd-HHmmss` with its exact log timestamp instead of `-Resume`. Test the decision rules with `pwsh -NoProfile -File scripts/schema14_watch.ps1 -SelfTest`. The T3 webhook task is `scheduled-task:349af084-ccc9-4049-a197-7e539b636e11`. Its URL is a secret stored only in local Windows user-protected watch-hook.dpapi. Never print it. Delivery sends a reason and tag only. Network failures retry after 60 seconds. The local watcher exits after successful dispatch. Recovery depends on the T3 agent and the machine remaining available. There is no boot service. A healthy test delivery returned HTTP 202 and the handler completed. This was not an injected live crash.

The v34 failure came from the Stone of All Time option DrinkRandomPotion. Its visible potion maps to the existing potion field using the pinned English labels. The v32 restart passed v35.

### Worker transport follow-up

The [speed15 and speed16 logs](../../evidence/arch11-worker.json) were summarized with `py -3.14 -B scripts/arch11_rollout_report.py --timings-only speed15 speed16`. Both runs used the same DLL. Its 22 prepacked matrices are shared by workers. Speed16 caches projected pile features and packed row bytes and transfers the three lane payloads together in one CRC-checked mapping per worker. Warm completed PPO throughput was 2,944/s against 3,710/s and whole-block throughput was 1,964/s against 2,314/s. This trial also had a slower learner. Do not treat the reduction from 24 to eight mappings as an established throughput improvement. The user requested the new path for the continuous run. Track performance over longer windows.

### Lane overlap and learner cost

ARCH-11 compares speed9 with private six-update runs under the same 24-lane schedule. Keep the 4,096-row effective batch, two epochs and 12 optimizer steps fixed. Seek at least 3,500 completed decisions/s warm, then check sustained speed before deployment. Stop on resource, protocol or parity failures. Keep the faster verified configuration for the next private trial when a change regresses. The user pause on Schema 13 remains in force.

Each worker can have one request outstanding per host while its single inference thread advances the other lanes. Each lane retains its own RNG and command order. Reused public rows are detached before use. Pile sorting still hides draw order. The new single-menu native path checks indirect indices before reading them.

The warm columns use 73,728 decisions. PPO uses the interval between completed updates three and six. Collection uses its own corresponding timestamps. Learner capacity divides by the sum of update times four through six, including CPU preparation. Stages overlap and these windows need not coincide. The final column includes all six updates through checkpoint save from ready. No process startup before ready is counted.

Speed10 combined interleaving, cache and serialization changes and disabled ReadyToRun with the speed9 DLL. Speed11 and speed12 used the new fused native DLL (SHA-256 `b2c1efece42d93d635d1822354eb941b7bc7e575394fc15f822977c67db94169`). Both used the same effective batch. The larger microbatch was slower in this sample. These short trials do not isolate individual optimizations, demonstrate identical trajectories or measure playing strength.

| Block | Micro rows | PPO/s | Interior/s | Collection/s | Learner capacity/s | Through save/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| speed9 | 256 | 2,777 | 2,691 | 2,675 | 3,580 | 1,928 |
| speed10 | 256 | 3,060 | 2,932 | 2,958 | 3,076 | 1,980 |
| speed11 | 512 | 2,489 | 2,458 | 2,490 | 2,499 | 1,738 |
| speed12 | 256 | 3,366 | 3,220 | 3,190 | 3,410 | 2,103 |
| speed13 | 256 | 3,407 | 3,256 | 3,268 | 3,424 | 2,161 |
| speed14 | 256 | 3,664 | 3,484 | 3,480 | 4,135 | 2,313 |
| speed15 | 256 | 3,710 | 3,503 | 3,534 | 3,995 | 2,314 |

Speed13 added compiled CPU projection, action embedding bags, reuse of identical private arrays in each microbatch and learner guard checks before each optimizer step instead of each microbatch. The thresholds are unchanged. Speed14 reused packed FP32 attention on ROCm for 64-wide heads. The masked baseline already selected efficient attention and Adam and gradient clipping already used foreach. Speed15 streamlined shard decoding and acknowledged the mapping after opening and checking its checksum, before decoding. Both builds had essentially the same total duration. The interior column excludes the last update, when the actors can finish early. It covers only updates four and five (49,152 decisions). Speed15 reached 3,503/s there. All 171 tests passed, including three interleaved lanes against serial collection and 586 archived menus. CPU reload recovered 147,456 decisions, 24 streams and 72 Adam steps. No long run or GPU restart was tested.

Build both private extensions using the wire build command below and build the vector DLL from the same revision. Use the six-generation command with a fresh directory and 256 micro rows for speed15. Redirect output to a sibling log with the directory name plus `.log` for the report. The private ROCm block probe (`schema14_attention_probe.py --sha $sha` in the PPO directory) reported maximum output and input-gradient differences at most 4.77e-7 and accumulated weight-gradient difference 8.39e-5. This is numerical agreement on that fixture, not bitwise equivalence.

Reproduce the [local timing report](../../evidence/arch11-overlap.json) with `py -3.14 -B scripts/arch11_rollout_report.py --timings-only speed9 speed10 speed11 speed12 speed13 speed14 speed15` using the original logs and the [verified timing receipts](../../evidence/arch11-retired-timings.json) for retired checkpoints.

### History and actor throughput

The next ARCH-11 comparison uses speed7 as the baseline. Keep the 24-lane schedule, 256-row microbatches, 4,096-row optimizer batches and six full generations. Compare the last three update intervals, the corresponding collection intervals and the complete block from ready through save. Each block has a four-minute budget. Stop on invalid actions, mismatched model outputs beyond tolerance, guard trips or invalid checkpoints. A throughput gain supports further work on this candidate. Playing strength requires separate evidence.

The public encoder still emits individual history rows. Before the transformer, a learned projection with GELU processes each historical record, including its age and identity. Sum within the command and past-enemy groups separately, weighting each projected vector by the reciprocal square root of age times group size. Each nonempty group contributes one token. This retains a dependence on recency and event identity but can lose distinctions. It does not reconstruct the original history. Current entities and individual macro deck cards stay directly addressable. The action encoder remaps references to current records only. Private inputs remain confined to the critic after the public transformer.

The [report script](../../../scripts/archive/perf_legacy/arch11_rollout_report.py) checks all 24 staged lanes against their recorded digests and reads the timing logs without loading a training checkpoint. Across 24,576 decisions in the frozen pre5 sample, the mean public record count before CLS was 38.82. Replacing the two history roles by one token per nonempty role gives 22.34. The 95th percentile changes from 60 to 40 and the maximum from 102 to 101. These are counts on fixed data. The projection still has a computation cost, and a fresh policy can visit different states.

The first serial pilot saved v1, then stopped at an unrecognized Endless Conveyor option on the next collection. Vocabulary v6 explicitly covers the current and last dish titles. Older v5 stages and checkpoints have different embedding IDs. Keep them separate.

The private speed check uses eight persistent processes with three independent lanes each. A shared, CRC-checked publication supplies only public actor weights. Each process takes its own native snapshot. Each completed lane publishes one CRC-checked numeric shard and waits for acknowledgement. The first two completed blocks transferred local pickled numeric records over shared mappings. The parent restores lane order before computing targets. Only the complete block can be checkpointed. An interrupted block must be discarded.

Cache input records under the frozen vocabulary. Reuse numeric features in the current learner prepass and both PPO epochs. Recompute the public transformer with gradients for PPO. Private records remain exclusive to the critic. The GPU path uses weighted embedding bags to omit padding features. The optional AVX-512 build uses the Schema 13 exponential kernel and interpolates the normal CDF for GELU. Check tolerances against Torch before measuring. The raw behavior model stays one update behind after the initial collection. The speed check uses a ten-million-decision EMA half-life, effective batch 4,096 and 12 optimizer steps.

Build a separate DLL with the CPU interpreter and `schema14_native_build.py --vector --test` on an AVX-512 host. The benchmark entry point is `schema14_speed.py --out NEW_DIR --dll PRIVATE_DLL --sha OWNED_STOP_SHA` under the ROCm interpreter with single-thread BLAS. The initial measurements used temporary pauses with external recovery. Do not run those recovery scripts during the explicit user pause. The entry point cannot pause or restart main. It checks pause ownership, reservations, disk and memory throughout the block. The default is three generations, microbatch 128 and a four-minute budget. Compare elapsed intervals between updates separately from cold startup and final save. Stop on any guard failure or mismatch. Schema 13 is now explicitly paused. Keep its STOP in place.

Six work packages share the [scratch design](schema14_design.md). These are implementation assignments under ARCH-11. The running Schema 13 modules, binaries and training directory stay untouched. Astra owns integration, compatibility review, the register and shared guides. Each owner supplies code, focused tests and an English module docstring in experiments/silent_online/public_ppo. Report gaps rather than returning silent fallback actions.

### Packed learner and transport

The next implementation uses numeric per-lane arrays with offsets, a separate private record per trajectory and compressed payloads. There is no pickle loader in the numeric shard path. Candidate routing indices are built on CPU. The learner prefetches one pinned microbatch and submits nonblocking transfers. It checks finite values and continuation agreement in groups before applying optimizer steps. QKV, feed-forward layers and normalization run on valid records. Attention uses masked SDPA with rectangular inputs, so padding still costs attention work. New scratch plans use a 10,000,000-decision EMA half-life. The benchmark uses 256 rows per microbatch and 4,096 per optimizer step.

Use the time between completed 24-lane collections and the update times separately. An already collected batch can be waiting when the first update finishes. Counting two later updates as two complete new collections then overstates sustainable throughput. Report the full block through save as well. A short block cannot establish overnight reliability.

The history test swaps card order, changes turns and reorders Test Subject forms. It checks both the pooled vectors and the transformer context, then backpropagates through the history projection and the enemy embedding. This checks distinguishability in those cases. It cannot establish that the trained policy will use those distinctions. The new projection changes parameter layout and initial weights. Use the new contract for scratch trials and keep the previous checkpoints separate.

The private actor uses reusable thread-local workspace and AVX-512 attention. A matrix multiplication variant changed a top choice between identical cards, so the selected implementation preserves query reduction order. All 586 archived top choices matched the Torch reference. The fast18b client uses msgspec 0.23.0 from the private CPython 3.11 directory `artifacts/schema14-wire-py311`. The row cache verifies sequence and count for each response. On 236 responses including reset and restore, 7,249 row references yielded the same public frames, commands and snapshot digests as the original client. Initial saves differed in timing metadata.

#### Results on 14 December

The [timing and length report](../../evidence/arch11-history.json) uses 73,728 fresh decisions divided by elapsed time from the third to the sixth completed update. Collection uses its own third and sixth 24-lane completion times. The last column divides all 147,456 decisions by time from ready to the final save. It excludes process startup before ready.

| Private block | Warm training decisions/s | Warm collection decisions/s | Entire block decisions/s |
| --- | ---: | ---: | ---: |
| speed7, previous control | 1,716 | 1,702 | 1,340 |
| speed8, history projection, native changes and row references | 2,202 | 2,164 | 1,631 |
| speed9, direct pipe and compiled canonical writer added | 2,777 | 2,675 | 1,928 |

Speed9 saved v6 in 76.50 s. Warm training rose 61.8% over speed7. This combines several changes. Speed8 and speed9 used the same manifest, but their decision mix differed by the sixth update. The comparison measures short-run performance and cannot establish long-run speed or playing strength. Avoid projecting the timing gain directly onto win rate. Use held-out fights to check whether compressed history preserves decisions across revival and enemy intent changes. All 166 tests passed. CPU reload recovered 147,456 decisions, 24 streams and 72 Adam steps for both history parameters. GPU continuation remains unverified.

For speed9, install the private CPython 3.11 codec once, build the private writer and then the AVX-512 DLL. The writer uses Rtools45 and Cython under Python 3.14. Run from the project root, with the original user pause still active, the GPU idle and no competing build. Use the printed absolute DLL path for $dll in the six-generation command below and select a fresh output directory. The speed9 DLL SHA-256 was 38185efbc8dfb23ed44ba6b6ca2f4506074b1f9b745bb68f505ac74f1f16599c. The new ABI and history weights require a new contract. Keep older builds for historical reproduction.

```powershell
uv pip install --python .venv/cpu/Scripts/python.exe --no-deps --only-binary=:all: --target artifacts/schema14-wire-py311 msgspec==0.23.0
.venv/cpu/Scripts/python.exe -B experiments/silent_online/public_ppo/schema14_wire_build.py
.venv/cpu/Scripts/python.exe -B experiments/silent_online/public_ppo/schema14_native_build.py --test --vector
```

Recompute the evidence on the original machine with `py -3.14 -B scripts/arch11_rollout_report.py speed7 speed8 speed9`. This requires local pre5 inputs, metrics, logs and final checkpoint files or matching archived timing receipts. The latter verify timing inputs only and cannot restore a retired model.

### Six-generation benchmark

The [complete measurements](../../evidence/arch11-speed.json) include speed4 and speed5, followed by speed7. Speed6 stopped after three updates when Endless Conveyor had an empty last dish title. The v7 public vocabulary includes that exact case. Its new vocabulary and initialization preclude a strictly paired comparison with v6 vocabulary runs.

Speed7 saved a private v6 checkpoint. The final three update intervals took 42.953 s for 73,728 decisions (1,716/s). Collections four through six took 43.313 s (1,702/s). The full block from ready through save took 110.078 s for 147,456 decisions (1,340/s), excluding process and pipeline creation. Updates two through six took 9.11-9.52 s each. Numeric shards totaled 11.87-12.08 MB per update. Peak Torch allocation was 2,143,320,576 bytes. Collection is now the slower stage. No strength measurement or production cutover.

For a new isolated measurement with the same explicit retirement marker and no competing GPU job, use single-thread BLAS and OMP. Build a fresh private DLL with the CPU interpreter and verify the native tests. Set $dll to its absolute path. The historical speed7 DLL SHA-256 was 69a8584af385abe094260edb3083980a2bce8d5e8f776ac63f99cad7128ec253. From the project root run the following in a fresh shell with an unused output path.

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$sha = (Get-FileHash artifacts/public-ppo-schema13-v114-main/STOP).Hash.ToLowerInvariant()
.venv/rocm/Scripts/python.exe -B -u experiments/silent_online/public_ppo/schema14_speed.py --out artifacts/s14-check-dec13/repeat7 --dll $dll --generations 6 --micro 256 --sha $sha
```

### First timing results

[Timing evidence](../../evidence/arch11-speed.json) records elapsed seconds from entry into the block after pipeline construction. The private 512-row attempt before sparse embeddings stopped at a memory guard. No timings from that partial update count. Both completed blocks used the separate vector DLL and 24,576 fresh decisions per update. The 256-row run also regrouped rows by record count within each Adam batch, padded policy logits with one gather and shared key/value memory across queries for ordinary menus. Very wide menus retain the original attention path. Numerical ordering can change. These measurements do not isolate the effect of microbatch size.

| Microbatch | Update wall time (s) | Last two intervals (decisions/s) | Entire block through save (decisions/s) | Torch peak GiB |
| --- | --- | ---: | ---: | ---: |
| 128 | 49.11, 40.25, 36.34 | 640 | 481 | 1.23 |
| 256 | 40.14, 31.17, 28.61 | 819 | 578 | 2.12 |

The last update drains the block without competing collection. Neither estimate establishes long-run speed. The earlier serial 100/s estimate was an extrapolation from two fresh lanes and a staged first update.

## CPU handoff on 13 December 2026

The [integration tests](../../../experiments/silent_online/public_ppo/test_schema14_integration.py) exercise the six modules together. Both checks passed again after all six local commits through 6284261. Recheck after changes to records, vocabulary or native layout.

- **Parity.** The first 500 mixed v16916 menus and all 86 ordinary v21293 reward menus retained the original command bindings. Using vocabulary built from these 586 examples (1,239 entries) and random seed 1411, the 4-block 256-wide public CPU model and native actor agreed on every top action. Maximum absolute differences were 1.44e-6 for contexts, 1.67e-6 for candidates, 5.67e-7 for logits and 1.20e-7 for probabilities, rounded up. This panel checks implementation agreement. It cannot measure vocabulary coverage on new games.
- **Update and reload.** On 12 combat and 12 reward observations a two-block width-32 model took 12 optimizer steps. All episodes were synthetic one-step terminals with artificial private IDs and rewards. Restore the checkpoint from disk and repeat the next lag-one update. Raw, EMA and behavior weights matched uninterrupted training exactly. This does not cover live sampler state or simulator restores.
- **Reproduction.** Use CPU Torch with one thread under the resource lock, the archived Python bridge, the v16916 inputs and the v21293 macro states. Build the isolated library with schema14_native_build.py, set S14_TEST_DLL to its absolute path and run pytest on test_schema14_integration.py. Require two passes without skips.
- **Remaining gates.** Audit unseen terms and unsupported menus, initial save contents and action independence before using private labels. Validate cut successors and simulator resume in actual rollouts. No actor throughput or GPU result is established by these checks.

### Vocabulary coverage blocker

At 6284261 freeze build_vocab on the above 586 examples. For every ordinary card_reward without reward_alternatives in each named macro-states.json, use the same certified legal_actions and both public encoders. Count menus where build_vocab on that single example has any key absent from the frozen set. Missing terms occurred in 38/86 at v20630, 39/86 at v19903 and 40/86 at v27696. Each failing menu had an unseen id, some also had stat or variable fields. Archives may share seeds. These counts describe the fixture vocabulary only. A production vocabulary must cover the pinned public content, constrain dynamic field names and preserve distinctions on unseen menus. Never expand a frozen embedding silently or use evaluation outcomes to initialize it.

## Staged scratch rollout

After the first GPU probes, a real rest site offered RESTORE (Wuppy). Vocabulary v4 added all rest-site IDs from the pinned UI table. A further attempt found a Card placeholder. Version 5 covers named card and relic title fields and additional event-specific public quantities. It has 25,667 terms including padding, SHA-256 20b9e7768aa05feec460157eb0fd39fae6122c0be6caec2df5e5a35584d96c3d. Earlier probes changed vocabulary and initialization. No weights or rows from those attempts carry forward.

Use schema14_pilot.stage with a caller-provided resource guard to collect the initial lanes with a single CPU host while the fallback trains. Stage into a new private directory. Only consume trusted local files. The first handoff used the equivalent local staging script at seed 141. Collection at version zero completed 485 trajectories across 24 lanes. Each lane contains 1,024 decisions, a compressed payload and the continuation state. Checks cover SHA-256, the manifest, behavior version, lane identity, the restored menu and the final cut. Reject missing or incompatible shards. The synthetic staged and direct updates and their next steps matched. On the pilot, --staged is only used for the first update. Its collect_seconds includes import and replay, excluding CPU staging.

On 13 December Schema 13 stopped cleanly at v29403. The local wrapper log is artifacts/s14-check-dec13/pilot4.log and the private output is artifacts/s14-check-dec13/night4. Version 1 completed 12 optimizer steps and was saved. Import and replay took 41.33 s of 141.44 s including the checkpoint. Peak Torch allocation was 1,639,067,136 bytes. All 12 gradient norms exceeded 0.5. Read metrics.jsonl for completed updates. Do not equate generation zero with a trained model. The first stage does not measure continuous end-to-end speed.

## First GPU and overnight pilot

On 13 December 2026 the RX 9070 XT passed the synthetic [device check](../../../experiments/silent_online/public_ppo/schema14_device.py) and a private simulator check. The full four-block model at seed 141 took two successive 64-decision updates (effective 64, micro 64). The second took 0.85 s and replay from the first boundary reproduced the next raw weights with maximum absolute error zero. One 64-decision native collection took 0.542 s. The separate cost check repeated 64 observations across 64 lane identities. Two epochs with one 4,096-row effective batch, micro 256, took 20.36 s and peaked at 1,683,787,264 allocated bytes. This is learner time on duplicated inputs. Do not report it as end-to-end rollout speed or a learning result. Local diagnostics are under artifacts/s14-check-dec13.

The fresh 4,096-row attempt stopped on Self Help Book. A broader random-action survey (150 seeds, 7,115 decisions) also exposed Wood Carvings. Public mapping v3 covers the three numbered enchantments, their amounts, BirdCard, ToricCard and SnakeEnchantment. A target with no damage estimate retains its legal binding without a preview feature. Explicit zero damage remains distinguishable. Numeric field keys are cached with a bounded cache.

**Overnight decision.** Test whether the [standalone pilot](../../../experiments/silent_online/public_ppo/schema14_pilot.py) can sustain full-size scratch updates before considering a permanent switch. Schema 13 remains the fallback. Use 24 independent streams of 1,024 decisions, effective 4,096, micro 128, two epochs and 12 steps per generation. Keep stage zero, Adam 0.0002, private initial capture, separate 0.95 clocks, macro entropy 0.05 and combat entropy 0.01. No warm start, practice or replay. Serial collection preserves the one-generation actor lag. This reference does not yet have the parallel actor throughput of Schema 13.

A local owner at artifacts/s14-check-dec13/owner.py exclusively creates the temporary manual pause, checks the clean boundary with perf04-runs/start_full1312.py, and launches the isolated pilot for up to seven hours plus the final generation. No change to either scheduled monitor. Check free disk, physical and commit headroom against 15, 4 and 7.5 GiB respectively. Stop on invalid input, changed ownership, resource failure or failed update. Save versions 1 to 3, then every fourth and a clean final boundary. On pilot exit the owner attempts a verified full-speed Schema 13 restart only for its own unchanged marker. Never remove another stop. If the owner itself exits unexpectedly, inspect the processes, logs and safety holds before recovery. No automatic Schema 14 retry.

## First fast18b check

On 13 December 2026 the [opt-in simulator tests](../../../experiments/silent_online/public_ppo/test_schema14_host.py) exercised one private fast18b host at a time on CPU. Run only outside training startup, evaluation and reserved timing windows. Under the exclusive CPU lock with one thread, BelowNormal priority, CPU Torch, S14_TEST_DLL and the PPO path set as above, set S14_HOST_CHECK=1 for this test module alone. Require identical hashes at every decision and exact continuation after reload. Stop on any divergence, unsupported term or resource conflict.

- S14_CHECK_001 through 004 reached terminal after 85, 96, 120 and 160 decisions with seeded random choices favoring playable cards. Capture on and off matched across all 461 decisions. The hash chain covers public states, ordered menus, choices, rewards, terminal and step-limit flags. Replaying to decision 12 and continuing reproduced each ending. These are observed paths, not a proof of equality for every random stream. The seven phases included 361 combat choices and three rest sites. Late-game coverage remains open.
- Automatic Neow entry omitted empty visited_map_coords and events_seen. Permit omissions only for verified untouched Neow history. The four initial records contained 183, 183, 182 and 183 room IDs. No draw order was available. Tea Master at decision offset 93 in the fourth game required three description keys and two prices. Public mapping version 2 has 16,327 entries with SHA-256 099940d51405bda2c05934856a53be4963e9d3a1b805b580c7cd9cf7e0702d82. Version 1 fixture checkpoints must not be resumed under this mapping.
- Seed 141 used the native actor and a two-block width-32 CPU learner with private capture. After eight decisions the pipeline saved to disk. A new host restored the lane and matched the next eight-decision lag-one update exactly, including weights, optimizer, RNG and streams. This check says nothing about full-size throughput or playing strength.

## Private pipeline

[Pipeline](../../../experiments/silent_online/public_ppo/schema14_pipeline.py) joins the native actor, collection lanes, shared mappings, current-learner scoring, PPO and checkpoint restore. It is an offline reference, separate from the Schema 13 supervisor. No invocation on import. The default device is CPU.

- **Identity.** Bind the seed, shape, rate and batch plan, lane count, host identity, native library SHA-256, full public mapping and private vocabulary to the collection manifest. The fast18b entry also binds the pinned content and feature contract. Unrecognized terms fail. Changing the number of lanes changes the streams.
- **Collection.** One worker iterates through the lanes in order. Each lane publishes a checked shared-memory mapping. Read and verify it before releasing it. This exercises the wire format in one process. It does not measure a production multiprocess actor pool. Only public weights enter native inference. Capture a private room record once on fresh reset if explicitly enabled. Carry that record across cuts and reloads. Never reconstruct it from subsequent actions.
- **Update.** Use step() for one generation or run_block(n) for a bounded overlap. The next collection uses an immutable copy of the pre-update public actor. At learner versions 0, 1, 2 and 3 the expected behavior versions are 0, 0, 1 and 2. Compute targets from the current learner, then rebuild the differentiable forward for PPO. Drain the worker before saving. No hidden prefetch after the last generation.
- **Recovery.** Save to a fresh path on a filesystem supporting hard links. Publish after flushing the complete private checkpoint. Use only trusted local files. On any failure close the lanes and resume from a clean file with new lanes and the same configuration. A partially collected batch cannot be retried in place. Simulator restore replays the saved commands and checks the public trajectory. Checkpoints include private data and must never be published as actor exports.
- **Entry.** Use Pipeline with injected lanes for CPU fixtures. In an approved simulator window only, use fast18b_pipeline as a context manager with a dedicated scratch directory, lane_count, seed and explicit private DLL path. It owns and closes all its lanes. The caller must enforce the resource window and storage guards. Keep capture_private disabled until paired runs verify that initial capture leaves the same menus, rewards and future randomness. Device selection alone establishes no GPU performance result.

### CPU evidence for the private pipeline

On 13 December 2026 the combined CPU suite passed 122 tests including transport across a spawned process. Run the test_schema14_*.py modules except the earlier deck, offers and reward studies under CPU Torch with one thread, the private S14_TEST_DLL and the fixtures above. Use the repository root and add the PPO directory and archived command bridge to PYTHONPATH. No game process or GPU was used.

- The version 1 public dictionary has 16,274 entries including padding, SHA-256 84d497b7b0cf57ffe08019e78931567ae1cc37bd5f10d0b8a460fadd9fa1b89b. All 7,488 commands across 500 mixed v16916 menus and 256 menus each from v21293, v20630, v19903 and v27696 had coverage, including the 40 earlier misses. The individual FP32 embedding table costs 16,664,576 bytes at width 256. Validate each collector's immutable mapping once, retaining strict term lookup on every decision. The separate 586-menu backend comparison still used a fixture vocabulary, now 1,224 entries after projection changes. All top choices agreed again.
- The private vocabulary contains 167 names plus padding with 1,152 slots. The static host audit found room generation before player input and automatic initial Neow entry. A save may include an untouched Neow history entry. Verify actual JSON at reset. No draw order is inferred.
- Two synthetic lanes, four generations of eight rows and a checkpoint after generation two exercised both capture modes. The next two overlapping updates matched sequential updates after disk reload, including sampler state, raw weights, EMA and optimizer. A separate injected host exercised the real lane adapter with pinned dictionaries, private capture and a nonterminal restore. A failed lane prevents publication.
- Live checks must cover event strings, at most eight intents, seven map children, two copies of a power and unsupported modified bundles. Sequential selection for large subsets can increase decision counts. The combat deck histogram can merge distinct upgrade distributions. Profile long menus and per-candidate attention before sizing GPU microbatches. No speed or playing strength conclusion follows from the CPU fixtures.

## First CPU integration

Use ordinary card rewards and a combat turn including targeting, a potion and end turn as the first common fixtures. Extend coverage within each module. Do not silently drop unsupported records. All dimensions below describe a reference interface. Native implementations may pack internally.

- **S14-01** owns schema14_public.py. Provide encode_public(state) taking a public host dictionary. Return a dictionary with records (ordered list of public feature dictionaries), refs (mapping from semantic reference keys to zero-based record rows) and macro (bool). Use tuple keys such as ("hand", index), ("enemy", index), ("reward", index), ("potion", index). Use named scalar string or numeric features. Physical indices stay in refs. Preserve valid public order semantics. Individual deck instances at macro, pooled deck at combat. Include public route summaries where available.
- **S14-03** owns schema14_actions.py. Provide encode_actions(state, actions, public) consuming the original legal command objects with kind and args. Return records (same public feature format), refs (one pair of public row indices per action, -1 absent) and bindings (original command objects aligned to rows). Keep IDs needed solely for execution outside the score path.
- **S14-02** owns schema14_model.py plus feature tensorization in schema14_tensor.py. Provide collate_public(examples, vocab) on pairs of the two dictionaries and a reproducible vocabulary builder. Freeze the vocabulary independently of presentation order. Return a tensor dictionary. PublicTrunk.forward(batch) returns a dictionary with context [B,D] and candidates [N,4D] concatenated as action, first reference, second reference, owner context. The batch supplies macro [B] bool and owner [N] long. Use packed valid candidates grouped by observation, no prior offsets. Reuse PublicPolicy from schema14_heads.py. Publish tensor layout to S14-05 early. Make depth, FFN and heads configurable. Default integration fixture uses 4 blocks, width 256, 4 heads and FFN 512. Include 5 blocks and FFN 768 as options. This is a cost control pending GPU work.
- **S14-04** owns schema14_learner.py and schema14_training.py. Integrate the public trunk, PublicPolicy and the S14-06 value interface with independent synthetic fixtures first. Derive candidate macro via macro[owner]. Preserve behavior log probabilities, current-learner prepass, differentiable PPO forwards and independent GAE clocks. Provide one CPU update and a resumable scratch state. No production launcher edits.
- **S14-05** owns schema14_native.py and separate schema14_native* sources/build tools. Implement an isolated public-only native path. Coordinate exact tensor and weight names with S14-02. Start with head parity and trunk kernels where possible. Do not use any production DLL path as an output.
- **S14-06** owns schema14_value.py and schema14_private.py. Reuse TrainingValue in schema14_heads.py. Provide ValueBranch.forward(context, macro, *, future_ids, future_slots) returning (value, continuation), both [B]. Return the macro value on macro rows for continuation and an independent continuation estimate on combat rows. Public trunk outputs only enter this branch after attention. Private data stay on the training path. Coordinate cut semantics with S14-04.

Use separate test_schema14_* files named for each owner module. Existing schema14_heads.py, schema14_reward.py and schema14_credit.py are shared read-only references for this wave. Report any interface issue to Astra. Validate with synthetic data or saved public fixtures on CPU only. Serialize short Torch tests or builds via an exclusive artifacts/s14-cpu.lock, release only the lock you created in a finally block. Leave conflicting live work alone. No GPU, simulator or main training pause is reserved. The first integration check connects both fixtures through scoring, current targets, a gradient step and reload. Check private isolation, action identity and CPU parity before requesting the separate GPU window.
