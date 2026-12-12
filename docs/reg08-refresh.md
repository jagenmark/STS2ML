# REG-08 · Refresh both critic targets before PPO

**Private implementation, 12 December 2026.** The [two frozen updates](schema13-critic-update.md#two-complete-updates) showed less movement toward old combat values with refreshed labels. Neither update established better outcome prediction. After the [accumulation screen](private-learning.md#reg-07-result), compare refresh alone at ordinary optimizer cadence. This work has no live integration, scheduled run or adoption decision.

## What changes

The [runner](../scripts/reg08.py) checks source hashes and adapts an in-memory copy of the [pair runner](../scripts/learning_pair.py). Each arm gets its own actor, supervisor and learner source tree. The [label code](../scripts/reg08_refresh.py) runs once before the first minibatch with detached FP32 predictions from the current raw learner. Both epochs use the same labels.

| Mode | Scored decisions | Nonterminal cuts |
|---|---|---|
| `behavior` | None. The control keeps the actor labels. | Original actor bootstrap |
| `full` | Every decision plus each live cut successor | Current learner on the actual next observation |
| `local` | First decision after each cut, lane start or combat transition, then every 32 decisions within that segment | Original actor bootstrap |

Local refresh adds the last measured learner-minus-actor difference separately to the two actor predictions. The [archived algorithm](../experiments/silent_online/public_ppo/critic_refresh.py) defines the resets and stride. Its historical 1,609 and 1,772 anchors per 24,576 decisions came from fresh games. Measure the actual fraction with replay.

The [two-clock calculation](../experiments/silent_online/public_ppo/schema10_credit.py) produces the selected value target and the continuation label on combat rows. It preserves the macro interval across combat and stops combat GAE at a macro transition. Linked successors use the refreshed next row. A new lane or episode never supplies the preceding bootstrap. Fresh, seed replay and encounter replay decisions follow the same rules. Death, victory and step limits have zero bootstrap. The original reward, including any step-limit penalty, remains intact.

Ordinary shards lack observations beyond cuts. Only full mode adds indexed board, legal action and prior arrays to each private shard for horizon ends, replay truncations and interruptions with a known successor. Missing or malformed cut data fail the update. A host failure without an observed successor retains the actor's terminal handling. Normal pair failure gates still apply. The private code cannot reconstruct full refresh from ordinary shards alone.

The actor log probabilities, actions, normalized policy advantages, reward diagnostics, auxiliary masks, backfill, pre-fight labels and shuffle stay on their original path. The refreshed residual never enters the policy objective. Shared gradients and clipping can still change the fitted policy. The value MSE diagnostics use each arm's own labels and cannot measure prediction accuracy across arms.

## Reproduce the CPU checks

On the training workstation, use the CPU environment and the local runtime manifest and assembly required by the existing imports. Run outside timing windows.

~~~powershell
$env:PYTHONPATH = 'experiments/silent_online/public_ppo;scripts'
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast18b').Path
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
.venv/cpu/Scripts/python.exe -B -m pytest scripts/test_reg08.py -q -p no:cacheprovider
~~~

All 11 [tests](../scripts/test_reg08.py) passed. Synthetic Schema 13 disk shards from two actors and four lanes exercised two epochs with both replay origins, backfill and pre-fight rows. Control reproduced every original metric and all raw, EMA, pre-fight and optimizer tensors exactly. Both treatments changed both detached label arrays before fitting, with unchanged policy inputs and minibatch order. Tests also cover hand calculations at a non-unit discount, archived local parity, malformed cuts, actor publication with a simulated game, command parsing and synthetic report reconstruction. No real engine, GPU, private training run or live state was used. Native shared-memory publication, packed GPU parity, peak memory, speed and strength remain unverified.

## Prepare a later pair

Use Windows CPython 3.14 at the repository root. These commands print plans only. Each compares a fresh behavior control with one treatment.

~~~powershell
py -3.14 -B scripts/reg08.py local --name r8-local01 --preserved
py -3.14 -B scripts/reg08.py full --name r8-full01 --preserved
~~~

Follow the [private pair prerequisites](private-learning.md#plan-and-reproduce), [storage rules](windows-workstation.md#experiment-storage) and [live instructions](../AGENTS.md#active-main-run). The preserved v21618 archive must exist before verification with `--preserved`. Omit that option only at the original verified v21618 pause. The default uses the saved execution settings. Optional `--fast` requires the existing PERF-04 gates. Leave the overnight handoff independent.

Only in a separately authorized exclusive window with an unchanged manual pause, append `--verify-inputs` to the chosen plan. Review the returned digest and repeat the same plan with `--execute <digest>` instead. Rebuild with `py -3.14 -B scripts/reg08.py report --name r8-local01` using the actual trial name. Use only the private pair's stop signal described in the pair guide. Never resume main from these endpoints.

## Decision and budget

Screen local first. Use a separate full pair to measure the cost and effect of exact successors if the local result warrants comparison. Each pair starts at v21618 with two sequential arms of eight updates, two warmups, 360 seconds per arm plus setup and drain, and the pair runner's memory and disk guards. Require at least 16.25 GiB free including the 10 GiB reserve and check extra cut storage before execution. Stop on changed inputs, failed guards, host or restore failures, missing observations, invalid metrics, a different shuffle or an incomplete weight chain. No automatic retries.

Inspect `reg08_refresh` for anchor and successor counts, label RMS changes and refresh time. Compare end-to-end decisions/s separately. The shared [diagnostic sampler](../scripts/reg07_group.py) spreads up to 1,024 decisions across the rollout without consuming training RNG. On identical non-forced menus within each update, `reg08_movement` records policy TV and KL, signed value projection, absolute value gaps and combat continuation RMS gaps. Split by version parity and domain. Later trajectories can diverge between arms.

For further study require at least a 25% reduction in median absolute combat `value_return_rms` over the six measured updates, at least half the control median combat policy movement and at least 90% of control throughput. Inspect the entering gap, residual gap and both parities before interpreting a smaller return. Retain control on missing, inconsistent or inconclusive evidence. The panel changes between updates. Require independent fixed-panel displacement, held-out outcome checks and a separate search-free strength comparison before adoption.
