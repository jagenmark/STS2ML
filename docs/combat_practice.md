# RL-01 · Dedicated combat practice

**Decision on 2026-12-12.** Keep main paused. The private two-boss check is in progress. A pass would support requesting a short volume pair. Training exposure, speed, calibration quality on real fights and strength are unmeasured.

[Historical accounting](silent-training-v17941.md) found that encounter replay supplied 1.17% of decisions across updates v20275–20786. A probability at an episode boundary can produce far fewer decisions than the same fraction of lanes. The first question is how much practice three reserved lanes actually buy and how many strategic choices they displace.

## Restore decision

Use one logical CPU at idle priority, at most two one-lane actors in sequence and one helper build in a reserved window. Defer while a game or timing run is active. The 2026-12-12 window is 21:23–21:45 CET. Do not start a learner or copy a checkpoint. Preserve the 10 GiB reserve and the pause marker.

Use the stock fixture's original decisions as the baseline. Require both reserved starts to reproduce public inputs, commands and successor digests through victory. Count the first boss reward only from the first start. Require one terminal cut per suffix, zero terminal bootstrap, correct masks, no recursive sampling or calibration and agreement between the actor logs and shard macro counts. Also check the two distinct Act 3 boss candidates in the pinned boundary against their recorded starts. Report the two sources separately. A failure, skipped engine test or missing window keeps the volume pair on hold. Passing these checks grants no launch authorization.

## What changes in the private copy

[The launcher](../experiments/silent_online/public_ppo/combat_practice_run.py) defaults to a plan printed to stdout. Only explicit execution freezes private sources under `combat_practice_runs/pair-<name>/code` and inserts the [actor subclass and replay manager](../experiments/silent_online/public_ppo/combat_practice.py) before worker creation in that copy of `ppo_timed.py`. Both arms use that same code. The repository supervisor, learner, actor, saved protocol and scheduled jobs stay unchanged. Direct production starts have no RL-01 configuration path.

The supervisor copies the pinned v21618 boundary into each new arm with its optimizer, previous and current weights, live lanes, ordinals, seed pool and actor RNG states. It inherits the [saved training settings](../AGENTS.md#active-main-run). The launcher checks historical hashes, the manual pause, room for the trial, competing processes and the original memory guards. Each arm has one segment, no restart and a separate output directory. As in the original supervisor, the shared encounter queue starts empty. Calibration also starts empty. Neither is checkpointed. Preserve the manifest beside private checkpoints. A stock continuation of a private checkpoint would lose the allocation.

- **Volume.** Compare zero reserved lanes with three of 24. Global lanes 0, 8 and 16 keep their identity across actor layouts. The count can range from zero to 23. Zero leaves the normal encounter and seed draws in place. A zero treatment gives an optional control versus control rehearsal.
- **Timing.** Finish inherited episodes first. At a reserved training reset request one save from the same bounded FIFO pool. Reuse the normal second draw from the episode's private selector RNG. Preserve the new episode ID and policy RNG. Unreserved resets follow the original distribution. Keep the saved admission threshold, death filter, maximum uses and rewards in both arms. Empty queues and failed restores start a fresh run without a second draw. A failed restore invalidates the comparison. Recovery resets explicitly marked fresh bypass the reservation.
- **Rollout semantics.** The existing [actor](../experiments/silent_online/public_ppo/ppo_actor.py) captures map saves, restores the command prefix, verifies the observation digest and computes rewards. An isolated survival cuts the trace with the actual successor values. Death zeroes the bootstrap. The step limit keeps its penalty and censors outcomes. [BUG-03](../experiments/silent_online/public_ppo/schema12_aux.py) masks run-win and floors-remaining labels on isolated rows and the next-boss label on isolated non-boss rows. The audit checks emitted masks and delegates delayed labels to the original backfill. Act 3 Boss 1 continues through Boss 2 on the same host. A Boss 2 start carries the earlier credit.
- **Separation.** Only fresh training games supply encounter saves and calibration observations. The pinned source namespace is `TIME1129_TRAIN_` followed by at least seven digits. The boundary check covers saved lanes, candidates and seed replay sources. Evaluation never requests a draw or contributes labels. Archived practice panels are rejected. Selection metadata stays outside features, learning targets and rewards. Reserve disjoint evaluation seeds for later strength tests.

### Second question, after the volume decision

At the same reservation compare uniform selection with an uncertainty sampler on dedicated draws only. Keep 25% of draws uniform over the entire eligible queue. For other draws sample proportionally to `[p(1-p)]³`, reverting to uniform if nothing qualifies. Ordinary encounter draws remain uniform. A save is still subject to the same eviction and shared use limit.

Here `p` estimates **survival of this fight**. Estimate empirical frequencies over the most recent 4,096 completed, identified fresh fights, including easy fights that never entered the pool. Exclude every observation from the queried source seed. Group by act, room, Act 3 boss position, public encounter ID or initial monster group and HP quartile. With fewer than eight prior observations, pool the HP bands for the same enemy and position. Require at least eight there too. Use one pseudo-win and one pseudo-loss. Unidentified or unsupported entries remain eligible for uniform draws. An inherited partial fight supplies no calibration label.

The report scores predictions before inserting each fresh outcome. Check counts, observed and predicted survival and Brier score per enemy. These are online training diagnostics. The estimator has no independent validation result yet. Enemy and health groups can miss decisive deck differences. Unknown cases, repeated saves and changing policies limit interpretation.

## Verification and later commands

Use Windows CPython 3.14 in a clean PowerShell session at the repository root with the pinned runtime and certified source export already present. The offline checks require NumPy, pytest and psutil. The [fixtures](../experiments/silent_online/public_ppo/test_combat_practice.py) ran on one logical CPU with single-threaded BLAS at idle priority. All 23 offline cases passed. They exercised the real Python save, digest, prefix, actor, auxiliary-mask and advantage paths against a scripted host. The private import, both arm plans and synthetic exposure reconciliation passed. No engine, GPU, full checkpoint copy or live evaluation ran.

The local v21618 pause marker includes an explanatory note beyond the short phrase in the operating guide. The launcher checks its exact [recorded hash](evidence/ppo-cost-v21618.json). Preserve the entire marker. A different or missing marker stops the private trial.

```powershell
$ppo = "experiments/silent_online/public_ppo"
$env:PYTHONPATH = $ppo
$env:PUBLIC_MODEL_SCHEMA = "13"
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "artifacts/public-ppo-schema13-v114-fast18b").Path
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
py -3.14 -B -c "import psutil,pytest; p=psutil.Process(); p.nice(psutil.IDLE_PRIORITY_CLASS); p.cpu_affinity(p.cpu_affinity()[-1:]); raise SystemExit(pytest.main())" -q -p no:cacheprovider "$ppo/test_combat_practice.py" -k "not native_dedicated"
py -3.14 -B "$ppo/combat_practice_run.py" volume --lanes 3 --name volume01
```

**Only after separate approval and an idle CPU window**, run the engine gate below. It uses the [existing double-boss fixture](../experiments/silent_online/public_ppo/test_encounter_replay.py) to construct a late map, checks fixed command replays and feeds the actual two captured saves through reserved resets. It requires the staged .NET toolchain and a working helper build. Require a pass, including both restored digests. A skip leaves the gate open.

```powershell
$env:PUBLIC_COMMIT_SMITH = "1"
$env:COMBAT_PRACTICE_NATIVE_FIXTURE = "1"
try {
    py -3.14 -B -m pytest -q -p no:cacheprovider "$ppo/test_combat_practice.py::test_native_dedicated_boss_restore"
} finally {
    Remove-Item -LiteralPath Env:COMBAT_PRACTICE_NATIVE_FIXTURE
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
- Positive macro loss means fewer candidate rows. Check raw loss, proportional loss and loss per second for all macro rows, full runs including seed replay, fresh runs alone and fresh choices with multiple legal actions. Report completed fights by origin, enemy and boss position. Count a death to Boss 2 separately from surviving Boss 1. Partial or ambiguous outcomes stay unscored. Open fights at the endpoint have no outcome. HP loss uses only observed HP pairs.
- **Proposed feasibility rule.** Require at least five percentage points more encounter decisions, at most 15% fewer fresh macro decisions and at least 90% of control speed. For selection, require shares within one percentage point and some weighted draws instead of the volume increase. Check calibration support and uncertainty before drawing conclusions. A short pair in one timing order can only screen feasibility.
- **Stop or defer** on any integrity failure, insufficient coverage or missed threshold. Investigate queue starvation and macro loss before changing admission or rewards. A pass supports proposing a longer experiment. Require full-run, search-free EMA wins on untouched paired seeds at matched time and matched decisions before considering adoption. Practice survival alone cannot establish that the policy improved.
