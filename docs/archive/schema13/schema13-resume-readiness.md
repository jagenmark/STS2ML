# Recovering candidate checkpoints during the v21618 pause

This is a technical check alongside the [player comparison](schema13-checkpoint-comparison.md) and [retention inventory](schema13-checkpoint-retention.md). It distinguishes three separate capabilities.

1. Can the CPU reader reconstruct the current learner, including Adam, EMA and pending episode positions?
2. Can each open game present the same next public menu under the target host?
3. Can the first rollout use the policy expected by the original overlap schedule?

## Findings

**Four of the seven tested publications retain their original lagged start.** v21618 is the most recent. All seven passed the separate current-policy rehearsal. The three older ones lack a pinned predecessor. Any trial using those older checkpoints would start a new trajectory and require a host transition.

| Version | Recorded host | First actor as published | First actor after alignment | Open games | Legal choices | Pending auxiliary rows | Retained seed pool |
|---|---|---|---|---:|---:|---:|---:|
| v18583 | [fast7](../../evidence/resume-lanes-fast7.json) | Missing v18582 | v18583 | 24 | 147 | 437 | 0 |
| v19903 | [fast14](../../evidence/resume-lanes-fast14.json) | Missing v19902 | v19903 | 24 | 139 | 567 | 0 |
| v20630 | [fast17](../../evidence/resume-lanes-fast17.json) | Missing v20629 | v20630 | 24 | 112 | 508 | 0 |
| v21293 | fast18b | v21292 | v21293 | 24 | 141 | 416 | 8,192 |
| v21376 | fast18b | v21375 | v21376 | 24 | 160 | 510 | 8,192 |
| v21504 | fast18b | v21503 | v21504 | 24 | 114 | 523 | 8,192 |
| v21618 | fast18b | v21617 | v21618 | 24 | 106 | 499 | 8,192 |

- [All seven CPU restores](../../evidence/resume-audit-v21618.json) loaded 53 main and four pre-fight Adam parameter states each. The main step counts matched their EMA step counts. The saved learning rate was 0.00005 throughout.
- [All 168 lanes on fast18b](../../evidence/resume-lanes-fast18b.json) reproduced the recorded final state. The 919 available actions and 3,460 pending auxiliary observations span those seven publications. No host reset or fallback episode was accepted. The three earlier hosts supplied 72 additional restoration checks with identical public input fingerprints to their respective fast18b copies. For the three migrations, 22, 23 and 22 fresh lanes respectively had old host metadata invalidated. Their three sets of 8,192 seed replay entries would be dropped.
- [All 18 learner starts](../../evidence/resume-probe-v21618.json) returned the expected learner and first actor. Four used the original markers. Fourteen were temporary aligned starts, one per version for each of the two lag settings. No model or optimizer was updated. The temporary folders were gone after the test.

The [seven-policy panel](schema13-checkpoint-comparison.md#results-at-the-pause) found that v18583 leads the paused player under both raw and EMA weights. Use v21618 to isolate a single change under the saved overlap regime. A trial from v18583 would require a control from the same aligned start. Comparing it directly with an untouched later boundary would confound policy age, lag reset and replay history.

## What the checks prove

[The optimizer audit](../../../experiments/silent_online/public_ppo/resume_audit.py) verifies both published weight pins where available. A missing previous weight is reported separately. A conflicting digest fails the audit. It checks all raw and shadow parameter shapes via the production readers, finite values, pre-fight parameters, both Adam states including moment shapes, saved generation, decision count and EMA step count. It restores the CPU and NumPy generator states and cross-checks the actor episode numbers and steps against the learner. The saved GPU RNG was checked as a nonempty byte tensor. Its restoration on a GPU remains untested.

These historical publications predate the optional optimizer digest and protocol snapshot. The audit hashes today's copies for reproducibility. It cannot certify which optimizer bytes were present on publication day. Historical runtime evidence comes from the two hashes retained by the seed replay pool. The [campfire rule history](../../windows-workstation.md#run-settings) is a separate source of evidence. A matching host cannot establish that every historical flag was identical.

[Lane restoration](../../../experiments/silent_online/public_ppo/resume_lanes.py) verifies the target host with the ordinary runtime validator. It uses two engines at a time and the same clone helper as save-backed practice. It replays the saved histories with the normal recovery code. A replaced host, fallback episode, altered seed, changed RNG, missing pending auxiliary label or observation mismatch invalidates the probe. It checks the next legal menu without selecting an action. A fingerprint over the ordered lane results includes the engine digest, encoded board, ordered actions and prior. Both hosts use the current binding upgrade rule during this comparison. This tests the same inputs for the next action under the proposed rules, with no assertion about every future state.

[The CPU loader rehearsal](../../../experiments/silent_online/public_ppo/resume_probe.py) copies hash-checked inputs into a private temporary directory. It round-trips the 24 saved lanes from pairs to groups of three and back. The normal boundary validator and CPU learner initialization both run. A pass-through observer records the initial rollout descriptor and its actual weight hash. The only input to the learner command loop is `done`. All files in the sandbox must retain their names and bytes. The entire directory expires after the check. No rollout or optimizer update runs.

## What changes on a separate branch

A published lagged boundary at generation `g` expects the actor at `g−1` and the optimizer and learner at `g`. Starting the normal driver with `sync` on such a boundary is rejected. A predecessor of the same size, an EMA, or a rename of the current file cannot satisfy that pin.

For an explicit **new experiment** the rehearsal creates a separate current-policy start in scratch, retaining the original pins in its provenance. It uses the current model, EMA, optimizer, saved actors and episode sequence. A runtime change requires equal menu fingerprints on both hosts. The seed pool is then emptied and fresh episodes discard their old start digest and active fight bookkeeping, as during an ordinary migration. The old protocol and marker on disk stay untouched. Old checkpoints from before v19926 also cross the upgrade rule change. The normal driver handles a menu-only migration separately from a host migration.

| Start | First rollout | Following rollout |
|---|---|---|
| Saved overlap or serial lag | actor g−1, learner g | actor g, learner g+1 |
| New aligned lagged experiment | actor g, learner g | actor g, learner g+1 |
| New aligned synchronous experiment | actor g, learner g | actor g+1, learner g+1 |

The first column of policy pairs is observed at initialization. The next one follows from [the learner and dispatcher](../../../experiments/silent_online/public_ppo/ppo_timed.py). The table assumes the first update succeeds. Serial lag changes timing while retaining the policy gap. Synchronous collection also changes which updates run the full [behavior parity check](../../../experiments/silent_online/public_ppo/ppo_learner.py). Compare wins at matched decisions and matched time before making a production decision. A shared replay pool can assign different practice games when process timing changes.

## Reproduction on the training workstation

Use an empty private output directory and a clean environment with the recorded binaries. Observe the [pause and resource rules](../../windows-workstation.md#run-settings). The following commands only check copies and produce reports.

```powershell
$p = 'experiments/silent_online/public_ppo'
$train = 'artifacts/public-ppo-schema13-v114-main/train'
$lab = 'artifacts/schema13-pilots/resume-verification'
New-Item -ItemType Directory -Path $lab -ErrorAction Stop | Out-Null
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$cpu = '.venv/cpu/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = (Resolve-Path $p).Path
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast18b').Path
$env:PUBLIC_PREFIGHT_HEAD = $env:PUBLIC_COMMIT_SMITH = '1'
$env:PUBLIC_ACT_LIST = 'seeded'
$env:PUBLIC_GAMMA = '1.0'
$env:PUBLIC_HORIZON = $env:PUBLIC_MINIBATCH = '1024'
$versions = 18583,19903,20630,21293,21376,21504,21618
& $cpu -B "$p/resume_audit.py" $train @versions --out "$lab/resume-audit.json"
& $cpu -B -m pytest "$p/test_resume_audit.py" "$p/test_resume_lanes.py" "$p/test_resume_probe.py" -q
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path 'artifacts/public-ppo-schema13-fp32/schema13_tokens7.dll').Path
$env:PUBLIC_SCHEMA13_INFERENCE = 'native'
$env:PUBLIC_SCHEMA13_FASTWIRE = $env:PUBLIC_SCHEMA13_ROW_REFS = '1'
$env:PUBLIC_ACTOR_LANES = '2'
$env:DOTNET_TieredCompilation = '0'
$versionsNow = 21618,21504,21376,21293,20630,19903,18583
py -3.14 -B "$p/resume_lanes.py" "$lab/resume-audit.json" @versionsNow --out "$lab/resume-lanes-fast18b.json"
$env:PUBLIC_SCHEMA13_ROW_REFS = '0'
foreach ($pair in @(@('fast7',18583),@('fast14',19903),@('fast17',20630))) {
    $hostName, $v = $pair
    $env:PUBLIC_PATCH_RUNTIME = (Resolve-Path "artifacts/public-ppo-schema13-v114-$hostName").Path
    py -3.14 -B "$p/resume_lanes.py" "$lab/resume-audit.json" $v --out "$lab/resume-lanes-$hostName.json"
    if ($LASTEXITCODE -ne 0) { throw "Inspect v$v" }
}
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path 'artifacts/public-ppo-schema13-v114-fast18b').Path
$env:PUBLIC_SCHEMA13_FASTWIRE = '0'
Remove-Item Env:PUBLIC_SCHEMA13_INFERENCE,Env:PUBLIC_SCHEMA13_DLL,Env:PUBLIC_SCHEMA13_ROW_REFS
$env:PUBLIC_ACTOR_LANES = '3'
$env:PUBLIC_MODEL_WIDTH = '256'
$env:PUBLIC_MODEL_HEADS = '8'
$env:PUBLIC_MODEL_LAYERS = '4'
$receipts = (Get-ChildItem "$lab/resume-lanes-*.json").FullName
& $cpu -B "$p/resume_probe.py" "$lab/resume-audit.json" @versions --lanes @receipts --out "$lab/resume-probe.json"
```

Adding `--require-complete` to the optimizer audit rejects a mixed list if any pinned predecessor is absent. In either mode, confirm the record for each candidate individually. None of these commands authorizes or performs a main restart.
