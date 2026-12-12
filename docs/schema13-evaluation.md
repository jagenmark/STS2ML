# Reproducible Schema 13 comparisons

The standard panel uses TIME1129_EVAL indices 0 through 191, seeded acts,
EMA weights when present, sampling, and a hard limit of 3,000 policy decisions.
Count a capped run as a loss. The CLI accepts explicit `--eval-weights raw`
and `--act-list default` for historical comparisons. CLI and dashboard
evaluation record the protocol in `eval-protocol.json`. Check the checkpoint
hash, environment options, weights, host, cap, panel and sampling mode before
pooling results. A null search discount means no search was used.

The dashboard evaluator retries host errors at the same cap. Its optional
`--long-diagnostic` mode retries unfinished runs up to 300,000 decisions,
publishes in a separate `long-diagnostic` directory and leaves the regular
latest report untouched. Route and telemetry backfills use the archived cap
policy. Archives without a protocol predate the change.

## Fixed public decisions

Use [ARCH-08](schema13-strategy.md) to compare raw and EMA preferences on the same public card offers and map choices, with explicit controls for index changes and action offsets. The [historical comparison](schema13-strategy-history.md) separates unchanged archive menus from synthetic changes. The panel does not measure win rates.

## Paired fight probes

Run on CPU using a separate output directory and the isolated PIMC runtime.
Use the original checkpoint path to infer its discount or supply `--gamma`.

```powershell
py -3.14 experiments/silent_online/public_ppo/pimc_fight_probe.py artifacts/probe-v16916-example artifacts/public-ppo-schema13-v114-main/train/v16916.npz --pairs 10 --targets elite boss1 boss2
```

Each target has its own full-run pairs. The default groups select the first
Act 1 elite, the first Act 3 boss and the second Act 3 boss respectively.
For a specific opening use `--targets 1:Elite:MONSTER.BYGONE_EFFIGY` or
`3:Boss2:ID`, replacing the identifier with the opening encounter key from
a receipt. If the host omits the encounter ID, the key is the sorted list
of monster IDs joined with `+`. The key is checked only at combat entry.

Both arms start with the same frozen policy and sampling seed. Only the
intervention arm may search in the selected fight. Search continuations
are greedy. `--greedy` also makes both outer policies greedy. The probe checks
the opening digest, target, floor and HP, and saves the compared roots.
The manifest pins code, checkpoint, runtime, options and search budgets.
Use a fresh folder when these change.

`--seed-start` and `--seeds` restrict the panel. The summary explicitly
reports shortfalls if too few fights occur. Reached pairs include decisions
where search never triggered. The HP delta is PIMC minus baseline among
pairs that survived both fights. Check survival changes, capped runs and
full-run wins alongside HP. Failed pair alignment is recorded separately.
