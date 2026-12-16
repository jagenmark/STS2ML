# PIMC-06 · Search budget through combat

**Prepared for calibration.** No engine run or timing result yet. Astra releases each CPU window separately. The question is whether more simulated worlds at the same eligible decisions justify a larger independent comparison. No adoption, training change or claim about complete games follows from this enriched pilot.

## Frozen design

- Use [PIMC-02](pimc-quality-v22016.md) v22016 EMA entry states. Verify the [published hashes](../../evidence/pimc-quality-v22016.json) of both manifests and all 256 ordered result files. Freeze four different games each from Act 2 elites, Act 2 bosses, first Act 3 bosses and second Act 3 bosses. These are previously searched decisions, potentially mid-fight. Results concern the rest of each fight. They do not represent random encounters.
- Rank by distance from 7–25 survivals out of 32 old sampled continuations, then by a salted public digest. The old opening was sampled once per position. This screen is noisy. Record every fallback outside the band. Never select by search improvement. Reject duplicate games or public roots.
- Use 16 fresh entry worlds and 16 corresponding policy streams per position, paired across all five arms. Calibration uses a separate domain and one world at the first position of each stratum. Keep the four calibration rows out of inference. Only the screen uses old results.
- Sample or take the policy argmax at every decision. The three search arms use a sampled baseline with the same draw ordinal. Apply ordinary PIMC eligibility, probability thresholds and remembered-order exclusions at **every** decision until combat exit. Remove the per-game and per-fight quotas equally. Keep candidate counts, horizon, greedy rollouts, scoring and switch threshold fixed. Multiply the standard 4 × 2 and 2 × 4 world counts and the four close-result worlds by 1, 4 or 16. The same ordered seed stream is shared across scales. Elimination boundaries move, so individual action simulations need not be nested. Divergent play can change later opportunities. Rotate arm order.
- Use the isolated [host recipe](../../../scripts/archive/pimc/pimc_scaling_host.py). A later root cannot be reconstructed by replaying the original save and all actions before the first world draw. The private restore transport replays to the frozen decision, applies the entry draw, and replays only actions already made. The normal host verifies the current public observation and then samples a fresh search world before simulating a candidate. The entry seed is confined to reconstruction. Search receives public features and a sampled baseline. No outcome, future action or held-out seed enters ranking. Turn snapshots stay disabled.
- Check feature, probability, memory, legal order and public identity at entry. Calibration must reproduce the archived standard opening with its original baseline, rounds and gate. Require at least one later search. Reject overlapping seeds, differences on identical played prefixes, unequal search eligibility on shared paths, and differing search scores or choices for repeated identical public inputs with the same baseline and budget. Report repeat coverage. This check cannot prove independence for unique inputs.

## Endpoints and decision

Analyze only the complete 16 × 16 panel. Primary contrast is survival at 16x minus 1x. Report all paired differences, including 4x and both controls. For HP, potions consumed after entry and inventory left, pool only world pairs where both survived and report denominators. These conditional comparisons can select different survivors. No calibrated combat-exit value is established across these four transitions. Omit it. Report seconds, combined Python and host CPU seconds, search time, counts, simulation steps and risk skips per fight.

Resample positions within each stratum 4,096 times with all worlds and arms intact. Use exploratory 95% percentile intervals. Omit an interval if a bootstrap denominator vanishes. No multiplicity adjustment. A positive primary interval warrants proposing a larger independent test with measured cost. Otherwise keep standard search and treat overlapping intervals as inconclusive. Never stop or extend based on outcomes.

## Operations and cost

The [runner](../../../scripts/archive/pimc/pimc_scaling.py) requires the local PIMC-02 capture and score archives, ticket build inputs, original private teacher, .NET SDK, v22016 model and CPython 3.14 environment from [PIMC-01](pimc-budget-v22016.md). No GPU. Each BelowNormal worker owns two hosts. Allow at least 18.1 GiB disk before staging, maintain 17.8 GiB disk and 7.45 GiB physical and commit headroom. Sample guards at decisions and within searches. Reserve one minute for exit. The runner never creates or removes a training stop.

Use only after explicit release with the exact coordinator-supplied main pause SHA-256 and offset-aware deadline. Run stage once. Record its manifest SHA as the host argument. A later window needs its own pause and deadline. Do not start the pilot on calibration permission.

~~~powershell
$window = @('--pause', $pauseSha, '--until', $until)
py -3.14 -I -B scripts/pimc_scaling.py stage @window
py -3.14 -I -B scripts/pimc_scaling.py plan --host $hostSha @window
py -3.14 -I -B scripts/pimc_scaling.py calibrate --host $hostSha --workers 4 @window
py -3.14 -I -B scripts/pimc_scaling.py pilot --host $hostSha --workers 8 @window
py -3.14 -I -B scripts/pimc_scaling.py report
~~~

Use the released worker count. Reissue the same mode for resume. The plan pins code, source, model and host. Checksum and atomically publish complete five-arm worlds under the private artifacts/pimc-scaling-v22016 folder. Ignore partial writes. On a stale lock, establish that all owners exited before recovery. Stop on guard failure, cap, mismatch, missing pair or host failure. Investigate before retrying. No substitutions or partial effects. The isolated build has no automatic cleanup.

PIMC-01 measured 0.475 CPU seconds per standard search. Assuming 10–30 eligible decisions per arm gives roughly 100–300 worker seconds per paired world before longer replay, or 7–21 CPU hours for 256 worlds. Allow 1.5–5 hours with eight workers including replay and scheduling uncertainty. Request 10–15 minutes with four workers for staging and calibration. One worker can run serially. Reforecast from 256 times measured mean paired seconds divided by workers, plus startup and a margin for long fights. Four worlds cannot bound tail cost. Defer if outside the released budget.

Synthetic checks use no game or private data.

~~~powershell
py -3.14 -I -B -m unittest discover -s scripts -p 'test_pimc_scaling.py'
~~~
