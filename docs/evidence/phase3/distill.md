# CombatSolver distillation feasibility · 19 December 2026

**Keep the full action distribution in the first offline comparison.** On 100 held-out PIMC-12 search openings from 100 games, the two determinizations disagreed on the first action in 57 openings. They disagreed on survival in only three. Requiring unanimity would have discarded nine of the 12 openings with a solver rescue.

| Historical paired check | Count |
|---|---:|
| Greedy v9728 EMA survived | 168/200 |
| CombatSolver v1.0.4 survived | 183/200 |
| Solver rescued a greedy loss | 15/200 |
| Solver lost after greedy survived | 0/200 |
| Rescues on openings with first-action disagreement | 11/15 |
| Roots with both solver draws surviving | 90/100 |
| Roots with both solver draws losing | 7/100 |

The three independent PIMC-15 planning draws available for one search opening selected three different first actions. All three survived. The planning sample overlaps the search panel. These are historical fights with privileged solver knowledge and correlated repeats. Multiple good orderings can disagree. The measurements establish neither a modern win-rate gain nor the causal effect of the first choice.

## What is ready

The offline converter in `scripts/solver_distill.py` projects public combat openings with the current Schema 14 encoder. It matches the checksum over state and ordered legal commands, then verifies each solver receipt against the same starting point and its expected planning stream. It preserves ties and losses and uses only the first move per independent draw. Each root gets a normalized distribution over its complete public action menu. It exports no private continuation, terminal outcomes, model weights, seed, host commands or solver identifiers. The audit never exports targets.

**Eligible training yield from the audit archive is zero.** All 100 openings belong to the search split. The separate planning receipts cover one of these openings and only three draws. Distinct planning seeds provide independent randomization and may still realize identical shuffles. The reader trusts the local verified receipt producer and cannot certify a fresh host execution. A capture requires trustworthy provenance and a complete list of excluded games and openings.

## Reproduce

From a checkout with the two scripts installed, run the following for aggregate counts and synthetic export tests.

```bash
python -B scripts/solver_distill.py audit ~/.local/state/sts2ml-pimc/campaign-v1
python -B -m pytest -q scripts/test_solver_distill.py
```

All 19 tests passed locally, including a public tensor round trip, ordering, private-field exclusion, bad or missing evidence, split isolation and refusal to overwrite. Ruff passed. As a separate CPU check, all 100 reconstructed search openings with 1,257 legal actions survived JSON serialization and Schema 14 collation with the archived v9728 vocabulary. No simulator, GPU job or student training was started.

## Future training-only inputs

Use the lab's checksummed JSON envelope with fields `row` and `sha` on each input. The digest covers sorted compact JSON of the row. Supply an independent directory containing the following files.

- `panel.json` contains a list of train-only rows with `source` matching Schema 14 training seeds, `split` equal to `train`, `id` equal to the source plus an underscore and numeric step, `capture` equal to the capture digest, and `opening` equal to the public decision digest.
- `<id>.json` contains the lab capture with `id`, `raw` and `history`. Require a supported first-round combat choice with no known-draw risk and unordered piles.
- `draws/verified-<id>-00.json` through the final zero-based index contain verified solver_v104 planning receipts as produced by the lab. Predeclare 4–8 draws per opening using `PIMC-15/planning`. Reject missing draws. Never repurpose the PIMC-12 evaluation stream.
- Pass each protected panel with `--exclude`. Its rows must include source and opening. Separate whole games before collection. Use a reviewed adapter for the training-only source and its independent planning draws. The existing lab pilot uses search data.

```bash
python -B scripts/solver_distill.py export TRAIN_DIR NEW_TARGETS.jsonl --draws 4 --exclude HELD_PANEL.json
```

Each JSONL object contains `public`, `menu` and `policy`. Pass the first two to `collate_public` with the frozen vocabulary. Menu bindings are inert placeholders. Keep labels separate from policy features. This pilot covers the public opening policy only. Private terminal survival is unsuitable as a direct estimate of the full-run student value.

The next useful test would compare four and eight planning draws on identical training openings, then evaluate the unaided student on distinct games against a frozen control. Check public macro behavior and full-game wins alongside combat survival. No change to PPO, curriculum or live training is included.
