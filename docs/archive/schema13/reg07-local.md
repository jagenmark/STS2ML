# REG-07 · Accumulation with local critic refresh

## Result on 13 December 2026

**Retain 1x. No private candidate.** All four primary alternatives missed the predeclared reduction of 10 percentage points in combat retracing. GA2 came closest at 6.21 points less reversal and 95.6% of control movement. GA4 at 0.00015 recovered 99.2% of motion but reduced retracing by only 1.59 points. The highest rate also exceeded the combat KL and macro value movement limits.

The [receipt](../../evidence/reg07-local-18583.json) contains 118 non-forced combat and 102 non-forced macro probes. Combat TV from the actor to the entering learner was 1.977%. The cutoff for retracing was 15.85%. KL is in nats. The return column shows signed movement toward the actor's combat value. The gate uses its magnitude.

| Arm | LR | Combat TV | Retraced | KL | Return | Active RMS | Continuation RMS | Macro TV | Macro retraced | Macro value RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 0.00005 | 1.904% | 25.85% | 0.002656 | −0.0354 | 0.0701 | 0.1181 | 0.783% | 13.56% | 0.0966 |
| GA2 | 0.00010 | 1.821% | 19.64% | 0.002604 | −0.0328 | 0.0683 | 0.1177 | 0.870% | 14.48% | 0.1100 |
| GA4 | 0.00010 | 1.436% | 22.47% | 0.001478 | +0.0005 | 0.0327 | 0.0589 | 0.666% | 16.07% | 0.0866 |
| GA4 | 0.00015 | 1.889% | 24.26% | 0.002331 | −0.0224 | 0.0714 | 0.1102 | 0.775% | 14.95% | 0.1241 |
| GA4 | 0.00020 | 2.255% | 21.45% | 0.003539 | −0.0325 | 0.0876 | 0.1307 | 1.088% | 17.72% | 0.1501 |

The independent [minibatch path](../../../experiments/silent_online/public_ppo/critic_update.py) and [group path](../../../scripts/archive/schema13/reg07_lr_step.py) passed the 48-step tolerance and produced identical raw, EMA and Adam tensor hashes before GA2 ran. They share the loss function. The archived batch hash chain and original control permutation passed. The same 1,568 anchors and zero successor observations applied throughout. The local targets depend on the entering learner. All arms used the same updated labels.

A main-training disk safety hold interrupted the optional beta check after 12 of 48 minibatches. It has no endpoint. The worker was cancelled while waiting, releasing memory, and the unchanged private lock was removed after verifying process exit. The five completed endpoints were transcribed from the worker's printed JSON lines. The exact maximum control error and measured label hashes were only in memory. The [reader](../../../scripts/archive/schema13/reg07_local_report.py) checks the saved rows, reconstructs the TV identity and gates, and rejects any nomination from this interrupted archive. It cannot independently recover the missing verification trace. The runner now saves the primary receipt before the sensitivity arm and exits on a training stop. Fifteen lightweight tests passed for the reader, gates, lock and historical screen. The separate Torch unit suite was deferred during the hold.

The initial combat gap was much smaller than in the [lagged pilot](reg08-refresh.md#local-gpu-result). Reusing examples can favor continued movement along the first update. Differences in checkpoint, observations and replay also matter. The larger actor-to-end TV for GA2 (3.02% versus 2.86%) came with slightly more macro retracing. One repeated update cannot establish durable movement, critic accuracy, win rate or throughput. Fewer optimizer calls leave all forward and backward passes. Reopen only with complete matched lagged rollouts, including menus, both directions of the policy gap and independent outcomes. Isolate moment decay before any strength test.

## Decision fixed before fitting

13 December 2026. Can fewer Adam updates preserve movement while reducing reversal after [local refresh](reg08-refresh.md)? The [earlier screen](private-learning.md#learning-rate-follow-up) used actor labels. Neither higher rate passed both panels. Replaying those exact trajectories would require hosts because the [capture](../../../scripts/archive/schema13/reg07_lr_capture.py) kept menus in memory only. Use no hosts.

Use the six retained shards of the [v18583 advice study](../pimc/pimc-feedback-scale.md#one-full-update-at-v18583) without advice. Its 24,576 fresh decisions have no generation lag. Create one common displacement with a private 48-step update from the archived raw, EMA and Adam states using the optimizer's saved shuffle state. Reuse that same rollout for one measured update from a copy of the resulting state in every arm. Use the original advice control's verified two-epoch permutation for the measured update. Reuse actor actions, log probabilities, standardized GAE and auxiliary masks throughout. Recompute both detached local targets before each update, once for all measured arms. Retain the actor bootstrap at cuts. Match the CPU critic study's omissions of pre-fight rows and backfill. This stresses repeated data. It cannot reproduce ordinary overlap or establish transfer to new trajectories.

Use 48 minibatches of 1,024. Average their complete objectives within each group before clipping once at 0.5. Control takes 48 steps at 0.00005, GA2 takes 24 at 0.00010 and GA4 takes 12 at 0.00010, 0.00015 and 0.00020. Match EMA retention with 0.999 raised to group size. Keep Adam betas unchanged. Separately test both betas raised to four at GA4 0.00015 to match old-moment retention per decision. This sensitivity arm cannot win. Reproduce control independently with the ordinary CPU minibatch implementation, requiring matching raw parameters, optimizer tensors, EMA and all 48 losses and norms within 0.00001.

On the fixed 128 combat and 128 macro [historical probes](schema13-critic-update.md), measure mean TV and forward KL from the entering learner on non-forced menus. Retraced share is (initial actor gap + movement − final actor gap) / (2 × initial actor gap), all in TV. Absolute value return is the magnitude of the projection of the learner change onto the actor gap in reward units, normalized by gap RMS. Include forced menus for value metrics.

Require combat movement at least 50% of control, retracing at least 10 percentage points lower, KL no larger and absolute value return no more than control plus 0.01. Require active value RMS movement in each domain and combat continuation RMS movement at most 1.25 times control plus 0.01. Report macro separately. Rank passes by least combat retracing then greater TV. A pass at most nominates one candidate for an independent private comparison. Retain 1x on missing, inconsistent or inconclusive evidence, including a combat gap below 1% TV. No strength or speed inference.

Budget eight two-epoch fits including common displacement and control verification, single low-priority CPU thread under the shared offline lock, small JSON only. Defer on evaluation or resource pressure. Reject changed inputs, invalid boundaries, nonfinite results or control mismatch. No model publication, games, GPU or change to main.


## Reproduction on the original workstation

The [runner](../../../scripts/archive/schema13/reg07_local.py) needs the CPU virtual environment with psutil, the Schema 13 sparse decoder and runtime files for imports. It reads the original six shards and receipt in `artifacts/schema13-pilots/feedback-v18560/update-18583-c`, the sibling `checkpoints` folder, the archived v18583 macro states, the frozen combat cache and the `critic-65-a` probe manifest. No engine process is started. The runner requires unused private output paths for both the primary and full summaries. Use the [report reader](../../../scripts/archive/schema13/reg07_local_report.py) alone to check the published summary.

~~~powershell
py -3.14 -B scripts/reg07_local_report.py docs/evidence/reg07-local-18583.json
~~~

Append `--prior` to recheck the archived rate reports and paired updates in `artifacts/reg07-lr-20261212` and `artifacts/schema13-pilots/run-trend-v205xx`. For a new offline measurement, run outside timing windows. The following commands create new files only.

~~~powershell
.venv/cpu/Scripts/python.exe -B -u scripts/reg07_local.py --run
py -3.14 -B scripts/reg07_local_report.py artifacts/reg07-local-18583.json --archive artifacts/reg07-local-review.json
~~~

The worker takes `artifacts/refresh-offline-cpu.lock` exclusively and releases it in a finally block. It uses idle priority on Windows, deterministic CPU Torch with one thread and 64-row slices. It exits on a training stop. It defers for up to five minutes at each check during evaluations, reservations and maintenance, below 13.75 GiB free disk or below 5.5 GiB physical or commit headroom at launch and 4.5 GiB between groups. All candidate states stay in memory.

## Interpreting optimizer time

| Group | Adam steps | Old first moment retained | Old second moment retained | EMA step decay |
|---|---:|---:|---:|---:|
| 1 | 48 | 0.64% | 95.31% | 0.999 |
| 2 | 24 | 7.98% | 97.63% | 0.998001 |
| 4 | 12 | 28.24% | 98.81% | 0.996006 |
| 4 with adjusted betas | 12 | 0.64% | 95.31% | 0.996006 |

Each column reflects the fraction of the incoming exponential average left after the measured update, or the per-step decay for EMA. The EMA shadow retains 95.31% of its incoming weight in every arm. The archived EMA step count exceeds 890,000. For equally mature Adam moments, bias correction is effectively saturated. Raising both betas to the fourth power matches the retention of past moments only. Squaring a grouped gradient changes the second moment and clipping a mean differs from averaging clipped gradients. Policy and value measurements use raw weights.
