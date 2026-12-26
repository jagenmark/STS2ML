# PERF-04 · Full-speed rollout and private verification

## Combined handoff on 13 December 2026

Following a new user decision, refresh01 tested the complete B configuration with local critic refresh. Gather drift reached 3.8174e-6. In refresh02 even the ordinary repeat reached 3.4176e-6 with gather disabled. Both exceeded the 3e-6 limit and stopped. The control demonstrates variation in the baseline. It cannot isolate the first failure to gather.

Refresh03 enabled PyTorch deterministic algorithms for the entire learner with B and local refresh. All three first-minibatch comparisons matched exactly. The private restart loaded both Adam states, EMA and local mode at v21621 and completed four further updates. The [receipt](../../evidence/refresh03.json) records the verified handoff. On the original machine reconstruct with `py -3.14 -B experiments/silent_online/public_ppo/perf04.py --id refresh03 --quick --local-refresh --deterministic --report`. The diagnostic option `--ordinary-gradient` omits gather for both segments.

The one-time, manually triggered Windows task STS2ML-MainRefresh-v21618-20261213 runs the workstation helper `perf04-runs/main-refresh.py` independently of the chat. It checks hashes and the exact pause, archives the original boundary, starts the supervisor and releases the monitor lock after three verified updates. Follow [active settings](../../windows-workstation.md#run-settings) on subsequent starts. The pilot measures compatibility. Neither speedup nor win rate was established.

## Superseded first review

**13 December 2026. Hold at v21618.** The actor gate passed. At 01:31 CET the quick01 pilot stopped before the first update. In the private B0 segment log, verify_loaded completed tensor comparisons then called len on the pre-fight Adam object. Count its state entries instead. The regression fixture checks the count and rejection of a changed optimizer. Eleven launcher tests passed. Keep the failed receipts. Any retry needs a fresh manifest, a new output directory and a new authorization. The private REG-08 learner accepts only the initial v21618 boundary and cannot resume continuous training.

### Original plan

**12 December 2026.** The user replaced the four timed blocks with one private `--quick` run at 01:30 CET on 13 December. ID `quick01`, objective `actor`, manifest SHA-256 `f73fb8760b35c76781d4639b511e2918b99825bd2e4e2046def77a3937f34af4`. The original sleeper exited before launch. After the original replacement process disappeared before starting a trial, Windows Task Scheduler took over. The one-time interactive task STS2ML-PERF04-Quick01-20261213 starts the same launcher at 01:29:30 CET to wait for 01:30. No trial ran before this change. Ten launcher tests passed, including synthetic reconstruction and rejection of a modified optimizer checkpoint. Live checks remain pending. The [saved run](../../windows-workstation.md#run-settings) is paused.

Run actor parity, three private gradient-checked B updates and four more B updates after restoring the pilot checkpoint. Budget 17.5625 GiB free including the reserve. Reconstruct the receipts with `py -3.14 -B experiments/silent_online/public_ppo/perf04.py --id quick01 --quick --report`. The result verifies correctness on this sample only. It cannot measure a sustained speedup or learning quality.

The original crossover preflight rejected the full manual pause message. The launcher now recognizes the exact pinned v21618 marker by digest. It still checks the complete historical inputs before launch and between jobs. The marker was never changed. Nine launcher tests and five reader tests passed. The CPU Schema 13 suite passed 22 tests with one skip. Preflight found 24.62 GiB free, 17.59 GiB available RAM and 33.14 GiB commit headroom. The live checks run again before execution.

The one-off local process needs the Windows session to stay running. Under `perf04-runs`, create `cancel01` to cancel before launch. After launch use `trial-quick01/STOP` for a graceful stop. Check `events01.jsonl`, `output01.log` and the private trial's `report.json` or `failure.json`. A failed preflight may only produce the outer log. No automatic retry or promotion is authorized. The local process uses no agent calls.

## Overnight handoff

**Declined at 01:38 CET on 13 December.** The last event was `stopped`. The private failure receipt blocked reconstruction (exit 1). The helper SHA-256 matched, but its read-only check rejected changed inputs (exit 1). The main STOP digest matched the approved snapshot. Both scheduled monitors already enforce the manual pause, startup lock, safety hold and conditional B settings. No launch, retry or cleanup occurred. There is no main throughput sample.

### Original handoff conditions

The designated reviewer at 01:36 CET waits up to 25 minutes for completion. Require `candidate_checks_passed`, matching pins, complete independent reconstruction and safe preflight before starting B from main v21618. Preserve a verified copy under `perf04-runs/preserved-v21618`. Keep ordinary PPO and the saved lag. No private endpoint is eligible. A failed trial, new stop, unsafe resources or changed pins leaves main paused. The helper checks the first main segment for lag, batch size, gather and shared panels, numeric integrity and replay errors. Inspect the first three health records and use real training for descriptive throughput. Investigate failures before reverting.

The local `perf04-runs/main01.py` helper checks both launch configurations without starting a process when invoked with `--check`. The reviewer alone may authorize one start. The helper requires 18 GiB free and retains the original manual marker separately. It requests a graceful stop below 13.75 GiB free. Continue at full speed until the user requests a pause or a switch to half speed. There is no morning stop. The ordinary watchdog and EMA tasks yield to `perf04-runs/main01.lock` and the resulting safety hold. The helper renames the lock after the first update to return control to the scheduled monitors. The disk guard remains active. Creating `perf04-runs/cancel-main01` prevents or gracefully ends the main continuation. The local scripts are specific to this machine and window.

## Historical crossover design

The earlier `crossover01` manifest `5234dab88dffe2b3922994937d226e5303d0916a48df1c57d68b18720b55c7bd` is superseded. The following sustained comparison and its adoption criteria remain for reproduction only.

Follow the [performance handoff](../schema13/performance-v21618.md#perf-04-follow-up-before-activation) after the [strength study](../schema13/schema13-ppo-strength.md). Choose one objective explicitly for the whole experiment. Use `actor` for the unchanged PPO learner or `learner` for the reviewed [fixed clipping reference](../../../experiments/silent_online/public_ppo/clip_reference_trial.py). The latter scores the live actions under the pre-update learner. Both arms share the same private source tree and objective. A new learner revision requires review. The launcher rejects unknown source hashes.

- A uses the saved full-speed settings and tokens7. B uses a separate shared-panel DLL with direct replies, the packed gradient gather and early reading. Both retain fast18b, row references, replay, the saved seeds, one-generation lag, FP32 and the same memory guards. Paced training is outside this comparison.
- First compare two fixed actor passes through the [existing actor benchmark](../../../experiments/silent_online/public_ppo/bench_schema13_actors.py). Include all three windows, 24 lanes and 128 decisions per lane, for 9,216 paired decisions. Require matching seeds, ordered action bytes, priors, offsets, chosen indices, bound commands, public digests, log probabilities, values and outcomes. The benchmark clears inherited policy options. The [private instrumentation](../../../experiments/silent_online/public_ppo/perf04_probe.py) sets the intended reader inside each variant and records actual readers.
- Run a separate three-update B pilot. At the first minibatch of each update, remove the inverse gather plan for two ordinary passes and repeat with the plan. Use the same staged input, current weights and selected loss before clipping. Require equal forward results and loss, equal gradient coverage and relative L2 gradient error at most 3e-6 for both comparisons against the first ordinary pass. The [earlier measurements](../schema13/paired-throughput-v21618.md#independent-gpu-experiments) motivate this screen. It cannot certify long-run learning equivalence.
- Run A1, B1, B2, A2, sequentially. Every timed launch starts from its own complete copy of v21618. Request a graceful stop after 1,800 supervisor seconds. Require at least two scheduled checkpoint publications at the regular interval of 128 and stop the trial if the 512-update cap is reached. Resume each timed directory in another supervisor for four updates outside timing. Allow 360 seconds each for the pilot and each resume. Reserve a quiet three-hour slot for two hours of timed work plus checks, launches and drains. No automatic retries.

## Safe verification now

From the repository root in PowerShell, use Windows CPython 3.14. These commands need no local DLL or artifacts. They write no run data.

~~~powershell
$code = 'experiments/silent_online/public_ppo'
$tool = "$code/perf04.py"
$dll = "$PWD/perf04-runs/perf04_shared.dll"
py -3.14 -B "$code/test_perf04.py"
py -3.14 -B $tool --id inspect --objective actor --shared-dll $dll --dry-run
py -3.14 -B $tool --id inspect --objective learner --shared-dll $dll --dry-run
~~~

Inspect the JSON argument vectors, environment overlays, cleared prefixes, expected source hashes and generated module hashes. The resume target resolves to the new private endpoint plus four. The dry-run hash cannot authorize execution. Running an individual printed command bypasses the wrapper's checks.

## Reproduction for a separately approved trial

Obtain explicit scheduling approval and the selected objective after evaluation. Reserve exclusive GPU access and comparable CPU load. Close other evaluation, search, training, game and .NET tasks. Confirm the [workstation prerequisites](../../windows-workstation.md) and [operating guide](../../../AGENTS.md#verification--test-commands). Use the same Windows machine, RX 9070 XT, ROCm environment, psutil, certified exported source, packed sparse library, msgspec and current wire, role and canonical extensions. Keep the existing runtime and .NET toolchain. The build below requires Rtools45 and the cached SKYLAKEX OpenBLAS build. Use a new DLL path and run the [native and pipe release checks](../schema13/shared-panels-v21618.md#reproduction-and-limits) in the reserved slot.

~~~powershell
# Continue from the definitions above in a separately authorized window.
if (Test-Path -LiteralPath $dll) { throw 'Choose an unused private DLL path' }
New-Item -ItemType Directory -Force -Path "$PWD/perf04-runs" | Out-Null
& "$code/build-schema10-actor.ps1" -Schema 13 -Target SKYLAKEX -Prepack -TokenPanels -SharePanels -ReuseOpenBLAS -Output $dll
$objective = Read-Host 'Approved objective (actor or learner)'
$trial = @('--id','crossover01','--objective',$objective,'--shared-dll',$dll)
py -3.14 -B $tool @trial --preflight
~~~

The preflight reads the actual source and verifies hashes against the [historical pins](../../evidence/ppo-cost-v21618.json) and [actor evidence](../../evidence/shared-panels-v21618.json). Review the full manifest and retain its digest externally. Verify the chosen shared DLL's build provenance. The digest binds inputs and settings, while live capacity and load are sampled again. The launcher never chooses the objective from a result.

~~~powershell
# Only with explicit approval for that exact manifest.
$approved = Read-Host 'Approved manifest_sha256'
py -3.14 -B $tool @trial --execute $approved
py -3.14 -B $tool --id crossover01 --report
~~~

The private tree is `perf04-runs/trial-crossover01`. Preserve it locally. To interrupt, create its top-level `STOP` file. The monitor asks the active private supervisor to stop at a boundary. The actor gate checks between windows. Leave the main pause marker alone. Failures retain logs and invalidate the trial. A new attempt needs a fresh ID and review.

## Limits and reporting

The initial planning floor is **22.625 GiB free**. This includes 10 GiB reserved, 6.75 GiB for four blocks with seven possible retained boundaries each and logs, 0.625 GiB for the pilot, 0.25 GiB for code and receipts, 2 GiB for temporary hosts including engine logs, 1.75 GiB for two disk batches, 0.5 GiB for publication and 0.75 GiB of extra stop margin. Recheck before each stage. The estimates are allowances. Temporary files share the trial volume. Disk-backed training shards remain eligible after the normal integrity checks and are counted. The actor gate requires shared mappings.

Start with at least 11 GiB available RAM and 20.5 GiB free commit, CPU at most 25% and busiest GPU engine at most 15%. Sample around once per second. Stop at 16 GiB tree private memory, below 3 GiB available, below 5 GiB free commit, below 13 GiB disk or at 2 GiB temporary use. Process scans and sampled peaks can miss brief activity. Maintain exclusive use independently.

The [launcher](../../../experiments/silent_online/public_ppo/perf04.py) checks loaded raw and EMA tensors, Adam and pre-fight state, random state, decision counters, both policy pins and optimizer publications. The [receipt checks](../../../experiments/silent_online/public_ppo/perf04_protocol.py) require native bindings, early-read activity, valid lag, matched minibatch hashes, training diagnostics and the selected objective. Diagnostic absolute error caps are 0.0005 for log probability and 0.001 for each value estimate. Retain the strength study's relative ESS stops for learner clipping. Any failed replay, recovery or host check blocks further jobs. Preserve the affected segment log and investigate the seed, room and expected and actual digest against the [v21359 incident](../schema13/ppo-closeout-v21618.md). Asynchronous replay can change trajectories. Compare exact outputs on fixed inputs and verify live restores against their own saved hashes.

Reconstruct the report from retained logs and publications. Full rate counts all completed timed decisions including drain over process launch through exit. Warm rate uses the same complete learner-start intervals from the second start to the shortest common final start, including saves. Compare each order separately. Require more than 90% monitoring coverage, at most two other busy cores and a within-pair gap at most 0.75 cores. Only strictly positive full and warm gains in both orders with all checks passing justify a separate review. Otherwise retain the saved settings and isolate the failing component. These two pairs provide no win-rate estimate.
