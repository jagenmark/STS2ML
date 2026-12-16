# Offline PIMC expert iteration for Schema 13

This pilot asks whether a search-free Silent A10 policy can retain an Act 3 boss benefit from PIMC. The unit of collection is a successfully searched, unique public decision. The unit of evaluation is a complete paired game seed. All four commands run on CPU. The only training-run input is the explicitly selected checkpoint.

For the separate asynchronous PPO experiment, see the [Schema 13 experiment index](../schema13/schema13-experiments.md). Its private CPU worker checks selected actions on fresh worlds while the actors keep playing. The [full-size update](pimc-feedback-scale.md) and [confirmation tests](pimc-confirmation.md) measure how quickly proposals arrive and how much they affect the policy.

## Run the pilot

From the repository root in PowerShell, select a retained Schema 13 checkpoint with EMA tensors and a new output directory. The example uses the EMA from the earlier 192-pair PIMC experiment.

```powershell
$pilot = 'experiments/silent_online/public_ppo/pimc_expert.py'
$checkpoint = 'artifacts/public-ppo-schema13-v114-main/train/v7364.npz'
$run = 'artifacts/pimc-exit13-v7364-pilot'

py -3.14 -B $pilot init $run --checkpoint $checkpoint
py -3.14 -B $pilot collect $run
.venv/cpu/Scripts/python.exe -B $pilot fit $run
py -3.14 -B $pilot eval $run
```

Check each command's exit status before advancing. The actor environment requires the frozen Windows Python 3.14 feature libraries. Fitting requires the CPU Torch environment. The default isolated evaluation host and native DLL live in `artifacts/public-ppo-pimc-v2-staging`. If needed, supply `--runtime` and `--actor-dll` to `init`. The PIMC host checks the restored public state and action order. Each worker verifies BelowNormal priority on its simulator processes. Neither collection nor evaluation launches a PPO learner.

`init` makes a private byte copy, validates its EMA tensors and records SHA-256 identities for the checkpoint, PIMC host, runtime manifest, game DLL, native actor and local public PPO sources. Architecture, vocabulary version, source EMA step, search budget, target parameters and split goals travel in `manifest.json`. All stages use the frozen copy. Reuse the same directory to resume and keep the recorded code and runtime available for that pilot.

## Collection and recovery

The default quotas are 1,800 train and 200 validation roots. Override both with `init --roots N --validation-roots V`, where N includes validation. Two BelowNormal workers each play one full fresh game at a time, with four native clone lanes per worker. They sample the frozen EMA throughout the game and play the gated search choice at eligible roots. Train and validation have separate game-seed namespaces and policy sampling streams. Every decision from a seed stays in one split. The `TIME1129_EVAL_` panel is reserved for evaluation.

The search budget matches `pimc-v2-v7364-act3-boss-192.json` in the isolated runtime. Search applies to Act 3 boss combat decisions with at least two alternatives and maximum policy probability below 0.90. It can search once per boss round, up to eight roots per seed, reserving a slot for Boss 2. Beam depth is zero. Sequential halving uses 4 candidates × 2 common worlds, then 2 × 4, with up to 4 extra worlds and 1 extra boss turn for close finalists. The ordinary horizon is two turns or 48 decisions. Roots with remembered draw-order risk or a missing map checkpoint are skipped.

Each split has a SQLite shard. The coordinator commits a complete seed, including its receipt, retries, skips and all accepted decisions, in one transaction. Zero-root seeds are recorded. The public-root digest is deduplicated across both shards. Collection finishes the scheduled seeds, so totals can exceed either quota. Repeating `collect` resumes at the next uncommitted seed in each split. Use `collect --max-waves 1` for one bounded worker batch or `--workers 1` to reduce concurrency. A process lock prevents concurrent stage writers. A clone failure adds a skip and produces no label. A main-game host failure retries the same seed from scratch up to twice. Exhausted seeds retain their errors and zero rows. Three consecutive exhausted seeds in a split stop the invocation for inspection.

`first-200.json` is published when the first completed seed transaction crosses 200 unique roots. It includes cumulative active collection wall time, end-to-end roots/hour, per-search median and p95 milliseconds, and per-split Boss 1/Boss 2 eligibility, searched, budget-blocked and unique counts. `collection.json` has the same metrics at a clean stop plus a completion flag. Time between invocations is excluded. Power loss can also exclude time spent on the last uncommitted work. Progress lines print the committed counts for both splits.

## What a target means

Each `decisions` row contains the exact encoded Schema 13 board (including public history), packed candidate documents, offsets, FP32 priors, legal mask and ordered `(kind, args)` action bindings. Board and candidate bytes are zlib-compressed in the existing distillation format. `original_policy` holds the native EMA sampling probabilities in little-endian FP64. `policy` is the normalized FP32 training target over the same menu.

* `searched_mask` marks every action actually evaluated. `evidence` stores the step, floor, boss stage, round, public digest, sampled baseline, chosen action, scores, switch gate, common world indices, horizons, candidate indices and per-world paired return deltas. The budget salt, root digest and world index reproduce the search seed.
* The target compares the gate's final challenger and the sampled baseline. It uses their shared worlds at the final horizon. Earlier short-horizon returns are excluded when the boss extension changes the horizon. The paired mean must reproduce the search gate's reported gain.
* For paired gain d, the heuristic margin is |d| − 2 × sample standard error. A margin of at least 0.005 with a consistent search choice supports a directional target. Within the pair, tilt the original odds by exp(sign(d) × min(margin / 0.15, 30)), preserve the pair's total mass, and blend this distribution halfway back toward the EMA. `supervised_mask` marks these two actions. Every other legal action keeps its original mass. Illegal entries remain zero.
* Weak or missing comparisons contribute the original EMA distribution as an anchor. A confident baseline win can teach the student to downweight its challenger. The confidence heuristic uses selected, small samples and has no calibrated statistical coverage. Examine supported switch, supported baseline and fallback counts alongside total roots.

## Fit and evaluate

`fit` loads the original EMA into the Schema 13 Torch model, uses the existing SQLite distillation batch reader, and minimizes policy KL on CPU with one Torch thread. Defaults are two epochs, batch size 32, Adam at 0.00005 and gradient norm cap 0.5. Only the combat slices of the policy input projection, bias and output vector can change. Macro parameters, both critics, auxiliary heads, shared representation and deck attention are checked byte-for-byte against the original EMA. Other combat states can still change, so the final evaluation starts every arm at floor one.

`fit.json` records the initial train/validation KL, each epoch, selected epoch, dataset hashes and student hash. The lowest-validation-KL **trained epoch** is selected. Compare it with the original's initial validation KL when interpreting the pilot. The command exports matching raw and EMA tensors in `student.npz` with a fresh EMA step count of zero. It reloads the file, checks raw/EMA equality and compares native policy logits and both value outputs against CPU Torch on a held-out validation row before publishing. The stored value estimates are diagnostic only. Fitting reads no evaluation receipts.

`eval` plays all 192 held-out seeds by default. Each seed gets original EMA, original EMA + the same PIMC budget, and search-free student. Each arm resets the same game seed and starts the same per-seed categorical RNG stream, consuming one policy sample per decision. Search worlds have a separate digest-derived RNG. PIMC verifies the baseline observation/action prefix through its first intervention. After trajectories diverge the uniforms stay paired by decision index. Evaluation retries an errored arm or pair and stops if retries are exhausted.

Complete triplets are saved atomically under `evaluation/NNN.json` with all three receipts, searched roots and skip reasons. Reruns reuse only receipts with matching seed and provenance. `evaluation/report-START-STOP.json` uses an exclusive stop index and reports three arm summaries and all three paired comparisons. Check full wins and Boss 1 clears (both, left-only, right-only, neither), Act 3 boss reach, earlier act progression and mean floor. Per-pair progress compares win then floor. A small or one-sided Boss 2 sample limits what the pilot can say about the second boss.

## Small smoke and focused tests

The following settings exercise the same search budget, seed split, CPU fit, native export and full-game evaluation. The single-wave first invocation also checks resume.

```powershell
$pilot = 'experiments/silent_online/public_ppo/pimc_expert.py'
$run = 'artifacts/pimc-exit13-v7364-verified'
py -3.14 -B $pilot init $run --checkpoint artifacts/public-ppo-schema13-v114-main/train/v7364.npz --roots 24 --validation-roots 6
py -3.14 -B $pilot collect $run --max-waves 1
py -3.14 -B $pilot collect $run
.venv/cpu/Scripts/python.exe -B $pilot fit $run
py -3.14 -B $pilot eval $run --seed-start 1 --seeds 2
```

The December 9 verification with EMA v7364 collected 37 distinct roots from 18 seeds in 108.4 seconds of collection wall time. It retained 30 train and 7 validation roots, with 32 Boss 1 and 5 Boss 2 decisions overall. Eight targets passed the confidence gate. Boss 2 occurred only in train. Native student logits and critics matched Torch to a maximum absolute error of 0.0000144 on the export check. All three arms won seed 1 and finished at floor 46 on seed 2. One pre-intervention divergence triggered a successful retry. These two pairs exercise the pipeline and cannot establish a win-rate change.

Use a new directory when repeating initialization. For the focused regression checks, run the PIMC suites as separate Python processes so the native fixture selects its own schema before imports.

```powershell
$code = 'experiments/silent_online/public_ppo'
py -3.14 -B -m pytest "$code/test_pimc_expert.py" "$code/test_pimc_eval.py" -q
py -3.14 -B -m pytest "$code/test_pimc_v2.py" -q
$env:PUBLIC_MODEL_SCHEMA = '13'
$env:PUBLIC_PATCH_RUNTIME = (Resolve-Path artifacts/public-ppo-pimc-v2-staging).Path
$env:PUBLIC_SCHEMA12_DLL = (Resolve-Path artifacts/public-ppo-pimc-v2-staging/schema12_actor.dll).Path
$env:PUBLIC_SCHEMA13_DLL = (Resolve-Path artifacts/public-ppo-pimc-v2-staging/schema13_actor.dll).Path
.venv/cpu/Scripts/python.exe -B -m pytest "$code/test_schema13.py" -q -k 'frozen_migration or native_abi or packed_residual_gradients'
```
