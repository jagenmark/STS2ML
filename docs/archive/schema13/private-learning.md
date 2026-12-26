# Private learning comparisons

The [pair runner](../../../scripts/archive/schema13/learning_pair.py) prepares one change at a time. It does not change the live learner, touch the main pause marker or schedule a job. **REG-07 pilot decision, 12 December.** Run acc4 against 1x using the saved settings and full diagnostics on all eight updates per arm. Use the existing budget and stop rules below. The fast configuration awaits separate verification. Screen the six post-warmup updates using the median absolute combat value projection, median combat policy change (TV) and throughput. Advance for further study only if projection drops at least 25% relative to control, motion retains at least half the control median and throughput retains at least 90%. Report both version parities, the absolute actor gap and macro separately. A failure or missing comparison retains control. These are engineering screens, not strength results. Investigate refreshed targets or V-trace if substantial reversal persists. The [overnight handoff](../perf-legacy/perf04.md#overnight-handoff) is independent.

| Mode | Control | Candidate | Decision |
|---|---|---|---|
| REG-07 `acc4` | 1,024 decisions per Adam step | 4,096 | Hold after the [pilot](#reg-07-result). |
| REG-07 `acc8` | 1,024 decisions per Adam step | 8,192 | Check whether further accumulation suppresses useful movement. |
| RL-01 `volume` | Ordinary replay | Reserve lanes 0, 8 and 16 for uniform practice | Apply the [exposure rule](../../combat_practice.md#read-the-result). |
| RL-01 `selection` | Three uniform practice lanes | Same lanes with uncertainty sampling | Require a passing volume report with the same code and speed settings first. |

Both arms start privately from one verified boundary with the same Adam, raw and EMA weights, lagged actor, RNG and saved lanes. REG-07 stays at v21618. They run sequentially for eight updates each. Discard two updates per arm for timing. Six updates leave 147,456 measured decisions per arm. Later actions and trajectories can diverge even with the same shuffle. This short comparison cannot establish a win-rate change.

## REG-07 result

**Retain 1x.** The private tokens7 pair from v21618 passed the speed check only. Both arms completed eight updates with full diagnostics. The [screen](../../../scripts/archive/schema13/reg07_report.py) uses six post-warmup observations per arm. Rebuild the [recorded medians by parity](../../evidence/reg07-acc4b.json) on the original workstation with `py -3.14 -B scripts/reg07_report.py acc4b`. This requires the private pair and pinned inputs. The earlier acc4a attempt failed before training because the first check expected both source trees. The runner now stages both before launching either arm.

| Metric | 1x | 4x |
|---|---:|---:|
| Decisions/s with diagnostics | 3,599 | 3,519 |
| Combat policy gap at entry, TV | 8.45% | 1.30% |
| Combat policy movement, TV | 8.59% | 1.27% |
| Combat gap retraced | 89.36% | 60.49% |
| Absolute combat value projection | 1.030 | 1.068 |
| Even / odd combat projection | 1.287 / 0.889 | 1.087 / 1.049 |
| Macro policy movement, TV | 3.22% | 0.67% |
| Absolute macro value projection | 1.007 | 0.880 |

The median policy distance from the lagged actor to the final learner on each batch was 1.99% versus 1.00% in combat and 1.56% versus 0.58% in macro. Thus 4x retained about half the two-step combat distance despite retaining only 14.8% of the one-step change. The input panels differ across batches and arms.

The projection measures movement relative to the starting value difference. A projection near one can accompany a small absolute change. The policy gap is a separate quantity. Neither speed under normal diagnostics nor playing strength was measured. Before reconsidering 4x or 8x, record the absolute RMS value gap and compare net movement over two updates on identical inputs. Keep the overnight handoff unchanged.

## Learning rate follow-up

**REG-07 reopened on 12 December.** Check whether higher learning rates restore policy movement without worsening reversal. The [CPU screen](../../../scripts/archive/schema13/reg07_lr_screen.py) compares 48 Adam steps at 0.00005 with 12 at 0.00005, 0.00010 and 0.00020. For each [historical pair](schema13-critic-update.md), [reconstruct](../../../scripts/archive/schema13/reg07_lr_capture.py) 24,576 fresh decisions from the original seeds and verify each block against its saved arrays. The menus were never archived. The [group step](../../../scripts/archive/schema13/reg07_lr_step.py) averages four original objectives before one clip and Adam step. Preserve input and label hashes, order and optimizer moments. Require all 48 original losses and norms within 0.00001 of their archived values. No replay, backfill, pre-fight rows or EMA in this CPU approximation.

On each of the two fixed panels require at least half the control combat TV movement from the initial learner, no higher KL from that learner, at least ten percentage points less retracing and no greater absolute value return toward the actor. Report macro separately. A pass justifies a private follow-up only. The actor gap includes a historical ordinary step. This single update cannot estimate sustained GA4 dynamics or win rate. Retain ordinary PPO on failure or missing data.

Windows task `STS2ML-REG07-LR-20261213` invokes CPython 3.14 with `-B scripts/reg07_lr_screen.py --once` at 00:11:20 CET on 13 December, replacing the original 00:20 trigger after PIMC released the CPU at 00:08:18. Require an explicit RELEASED marker in `artifacts/pimc-released-20261212.txt` dated before 00:10, the manual v21618 pause and 23.3 GiB free. Use one CPU Torch thread and two lanes for reconstruction only. Expect 30–40 minutes. Defer a second panel after 00:49. Stop at group boundaries by 01:15. Check `artifacts/reg07-lr-20261212` for decision.json or hold.txt. Place STOP there to cancel between stages. No retry or main activation. The [private builder](../../../scripts/archive/schema13/reg07_lr_build.py) separately prepares four v21618 options with fixed pre-fight rate. It does not launch them. Eleven CPU tests and three offline guard and decision tests passed. The first real reconstruction started. Each panel writes a separate diagnostic log alongside its result.

**13 December closeout.** The [archived comparison](../../evidence/reg07-local-18583.json) reproduced the original control losses and norms exactly across both 48-step histories. GA4 at 0.00010 retained 41.2% and 38.5% of combat motion. At 0.00020 its absolute value returns of 0.611 and 0.510 exceeded 0.567 and 0.504. Neither passed both panels. The [local refresh stress test](reg07-local.md) also retained 1x on the only complete frozen rollout available without new game hosts.

## What accumulation changes

The [source builder](../../../scripts/archive/schema13/reg07.py) checks the reviewed learner and supervisor hashes before producing private code. The [group implementation](../../../scripts/archive/schema13/reg07_group.py) keeps 48 forward and backward passes across two epochs. Average the original microbatch objectives, including their assigned backfill and pre-fight terms. This preserves the weighting of those objectives even when label counts differ. Clip the network gradient once at 0.5 per complete group. Keep the separate pre-fight Adam outside that clip. Check finite losses and both gradient sets before stepping. Exclude expert advice and partial groups.

The 1x, 4x and 8x arms perform 48, 12 and 6 optimizer steps. Advance EMA once per step with decay 0.999 raised to the factor. This matches the retention of the initial shadow per generation. Intermediate model weights differ. Save the actual step count and the private factor. Never feed these endpoints to main or the existing 48-step EMA reconstruction tool.

## Diagnostic coverage

The archived acc4b pilot sampled the first 1,024 rows, all from lane 0 of 24. Its screening decision is unchanged. No absolute critic gap can be recovered from its relative projection alone.

Future private builds sample 1,024 rows across the entire batch. One deterministic draw per consecutive 24-row stratum covers all 24 lanes before excluding forced decisions. Sampling uses its own RNG. Probe the actor, initial learner and final learner on the same indices and index the combat mask identically. Record RMS differences for actor versus initial learner, final versus initial learner and final versus actor. Multiply the signed projection by the initial RMS gap to report the component toward the actor in value units (`value_return_rms`). Negative means away. A negligible denominator leaves the direction undefined. These diagnostics passed CPU tests. No new GPU comparison has used them yet.

Separate combat and macro choices, excluding forced rows. Inspect both KL references, the initial and remaining gaps, total movement, fraction retraced and signed value projection. These are batch-local observations. They do not measure displacement on a fixed panel across generations. Retain the control if apparent stability comes from negligible movement. Before using a GPU slot, specify the acceptable cost and movement thresholds. An isolated saved-batch comparison across both directions of the value oscillation is still recommended.

## Plan and reproduce

Use Windows CPython 3.14 at the repository root. For a read-only example while main runs, use `py -3.14 -B scripts/learning_pair.py volume --name preview --fast --start 25192`. This prints a plan and hash without verifying a checkpoint or starting workers.

**Only in an approved exclusive window** follow the [pause and restart contract](../../windows-workstation.md#run-settings) and [storage rules](../../windows-workstation.md#experiment-storage). The pause owner must create a new main STOP containing `Manual pause requested for RL-01 by <owner>` with their name. Never replace an existing marker. Wait for a clean user stop and supervisor exit. The runner checks the exact marker digest, startup lock, safety hold, supervisor and GPU reservation. It never writes main STOP. After either success or failure the owner must resume and verify main under the same contract.

~~~powershell
$pair = 'scripts/learning_pair.py'
$gen = (Get-Content 'artifacts/public-ppo-schema13-v114-main/segments.jsonl' -Tail 1 | ConvertFrom-Json).end_generation
$trial = @('volume', '--name', "volume-$gen", '--fast', '--start', "$gen")
$verified = py -3.14 -B $pair @trial --verify-inputs | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or !$verified.sha256) { throw 'Verification failed' }
$verified | ConvertTo-Json -Depth 12
~~~

For RL-01, `--start` requires the latest published main boundary after v21618, including both lagged weights, optimizer digest and matching protocol. Alternatively use `--preserved` for the verified v21618 archive. Fresh or fast RL-01 plans enable local critic refresh and deterministic GPU algorithms. The `--fast` path verifies the shared DLL against the [refresh03 receipt](../../evidence/refresh03.json) and reconstructs the private pilot and restart before launch. Omit it for tokens7. The original v21618 tokens7 plans keep their historical learner settings.

Review the verified plan before execution. Reserve at least 16.25 GiB free including the 10 GiB floor, 11 GiB available RAM and 20.5 GiB commit headroom. Allow 360 seconds per arm plus initialization and drain. Stop on changed inputs, host or restore failures, mismatched training conditions, invalid resource checks or incomplete publication. Create `combat_practice_runs/pair-volume-<gen>/STOP` for a graceful private stop. Never retry under the same name.

~~~powershell
py -3.14 -B $pair @trial --execute $verified.sha256
py -3.14 -B $pair report --name "volume-$gen"
~~~

For a separately approved selection window, repeat verification with `selection`, a fresh name and `--volume-run volume-<prior-gen>`. Require a passing volume report with the same code, speed and critic mode. For accumulation use `acc4` or `acc8` and a fresh name. The runner verifies both lagged weight chains, the final two model hashes, the ordered minibatches, EMA cadence and execution settings. It reconstructs the report from both arms. Assess uncertainty selection only at matched exposure. Require independent search-free full games before adoption.

## Offline verification

~~~powershell
$env:PYTHONPATH = 'experiments/silent_online/public_ppo;scripts'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast18b').Path
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
.venv/cpu/Scripts/python.exe -B -m pytest scripts/test_reg07.py -q
py -3.14 -B -m pytest scripts/test_learning_pair.py experiments/silent_online/public_ppo/test_combat_practice.py -k 'not native_dedicated' -q
~~~

The [CPU tests](../../../scripts/archive/schema13/test_reg07.py) compare the actual two-epoch learner on synthetic menus with delayed labels and a pre-fight example. The 1x arm reproduced every original metric and all raw, EMA and pre-fight tensors exactly. Independent mean-loss tests cover all three factors. [Pair tests](../../../scripts/archive/schema13/test_learning_pair.py) parse real supervisor commands without launching workers and reconstruct synthetic reports. The separate [native restore evidence](../../combat_practice.md#native-restore-results) predates this runner. Read-only input checks passed for volume, acc4 and acc8 under both speed configurations at the original pause. GPU speed, memory, fresh practice exposure, archive handoff and playing strength remain unverified.
