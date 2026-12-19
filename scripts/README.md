# Scripts directory

Active operational, diagnostic, and human-data scripts for **Schema 14**. Historical scripts are archived under `scripts/archive/` and `scripts/legacy/`.

> **Maintenance rule:** Keep `scripts/` root focused on active tools. Move completed one-off experiment scripts and their tests to `scripts/archive/` at closeout.

## Active Schema 14 operations

- `schema14_watch.ps1` — Main supervised training watcher (full native & GPU desktop modes, memory recovery, rotation).
- `schema14_eval.ps1` — Paired sampled/greedy EMA evaluation launcher with resource-yield retries.
- `schema14_hybrid.ps1` — Hybrid evaluation/training helper.
- `schema14_memory.py` — Read-only Windows private working set, commit, and GPU counter sampler.
- `perf06_sync_check.py` — Verification helper for the active `perf06-map-sync1` save adapter.
- `experiment_storage.py` — Disk reserve and experiment storage hygiene checker.
- `check_docs.py` — Documentation link, English prose, anti-bloat size guard, and `docs/experiments/README.md` generator.

## Phase 3 offline diagnostics

See the [Phase 3 review](../docs/evidence/phase3/review.md) for reproduction and interpretation.

- `schema14_phase3_audit.py` compares published training windows, paired EMA outcomes and critic ranking.
- `solver_loss_audit.py` compares verified solver outcomes and matched final boss chains.
- `silent_card_audit.py` screens reward choices after related picks in same-patch human and EMA runs.
- `solver_distill.py` audits planning draws and exports public action targets from isolated training inputs.

## PERF-08 diagnostics

- `perf08_report.py`, `perf08_groups.py`, `perf08_group_cost.py`, `perf08_packer.py`, `perf08_device.py` — Read-only memory residency, native group timings, and opt4 packer parity checks.

## Human combat & practice (`HUM-01..04`)

- `human_roster.py`, `human_decks.py`, `human_decks_verify.py` — Roster building and human deck reconstruction.
- `human_pool_check.py`, `human_pool_measure.py`, `human_chain_check.py`, `human_worker_check.py`, `human_late.py` — Offline `human-mix-v3` queue, boss-chain, and late-deck checks.
- `human_paired.py`, `human_paired_wide.py` — Matched human combat evaluation runners.
- `omarchy_lab_v10176.py` — Omarchy laptop lab helper.
- `omarchy_curriculum_loop.py` — CPU-only [solver curriculum](../docs/solver-curriculum.md) review. Reads a separate staged export, never applies weights. Run `python -m pytest scripts/test_omarchy_curriculum_loop.py -q` offline.

### Omarchy curriculum review

Use `--source helmer:export` (batch SSH alias with SFTP/SCP) or a local directory outside artifacts. Stage `ema-archive/vN.pt` and its original JSON sidecar plus `openings/vN-greedy.json`. Publish the sidecar last. The opening export must contain `checkpoint` (vN), `ema_sha256`, `policy` (greedy) and `openings`. Summary receipts alone lack restorable starts. Each row needs `encounter` (panel display name or gap ID), numeric evaluation `index`, `act_floor`, boolean `greedy_alive` and `start` (original private start object with prefix and RNG). Supply a fixed JSON array of those rows as `--anchor`. Anchor outcomes are recomputed. Fresh wins are skipped.

`--runner` points to a trusted local executable or Python adapter for the private Omarchy host, absent from this checkout. One JSON request on stdin per clean reset includes `start`, `opening_sha256` (sorted compact Python JSON SHA-256), and `method` (solver, greedy or sampled). EMA calls add `ema` (local path) and `ema_sha256`. Use `schema14_ema_archive.load_ema` on CPU and NumPy default_rng with the supplied sampled `rng` list. Restore the original RNG and tuple location, verify the opening and replay solver lines to terminal HP. Return one JSON object with boolean `verified`, boolean `alive`, checked `opening_sha256` and for policy calls checked `ema_sha256`. Fail on mismatches. Pin host and solver dependencies with the adapter and use new state when changing them.

Run `python scripts/omarchy_curriculum_loop.py --source helmer:export --dry-run --ignore-ac` for discovery only. For the timer, put one argument per line in `~/.config/omarchy-curriculum.args` (e.g. `--source=helmer:export`, `--anchor=/absolute/anchor.json`, `--runner=/absolute/adapter.py`). Optional `--push-to=helmer:review` copies only the recommendation to an existing review directory. From the checkout with the CPU environment active, install the two units printed by `--print-systemd` with

```bash
mkdir -p ~/.config/systemd/user && python scripts/omarchy_curriculum_loop.py --print-systemd | awk '/^# omarchy-curriculum[.]/{f=ENVIRON["HOME"]"/.config/systemd/user/"$2; next} f {print > f}' && systemctl --user daemon-reload && systemctl --user enable --now omarchy-curriculum.timer
```

Inspect `journalctl --user -u omarchy-curriculum.service` and `~/.local/state/omarchy-curriculum/recommendation-vN.json`. The first run establishes the anchor baseline. Two further non-improving intervals with solver gap ≥0.5 and sampled gap ≤0.1 flag a possible ceiling. Each encounter per track votes for a five-point transfer between its eligible practice bucket and seed replay (sampled gap ≥0.2 favors practice, solver failure ≥0.5 or suspected ceiling favors replay, ties hold). Current shares come from the checked-out gap module. Fresh rates condition on losses. Small panels and solver failures warrant human review.

## Host patches & archives

- `headless/` and `headless-*.patch` — Headless C# host patches and observation export helpers.
- `archive/schema13/` — Archived Schema 13, REG-05..09, EI shadow, checkpoint retention, and strategy recovery scripts.
- `archive/pimc/` — Archived Schema 12/13 PIMC panels and tests.
- `archive/perf_legacy/` — Archived ARCH-11, PERF-06, and PERF-07 scripts.
- `legacy/` — Early Act 1 and offline micro-training scripts.
