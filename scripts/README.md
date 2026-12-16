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

## PERF-08 diagnostics

- `perf08_report.py`, `perf08_groups.py`, `perf08_group_cost.py`, `perf08_packer.py`, `perf08_device.py` — Read-only memory residency, native group timings, and opt4 packer parity checks.

## Human combat & practice (`HUM-01..04`)

- `human_roster.py`, `human_decks.py`, `human_decks_verify.py` — Roster building and human deck reconstruction.
- `human_pool_check.py`, `human_pool_measure.py`, `human_chain_check.py`, `human_worker_check.py`, `human_late.py` — Offline `human-mix-v3` queue, boss-chain, and late-deck checks.
- `human_paired.py`, `human_paired_wide.py` — Matched human combat evaluation runners.
- `omarchy_lab_v10176.py` — Omarchy laptop lab helper.

## Host patches & archives

- `headless/` and `headless-*.patch` — Headless C# host patches and observation export helpers.
- `archive/schema13/` — Archived Schema 13, REG-05..09, EI shadow, checkpoint retention, and strategy recovery scripts.
- `archive/pimc/` — Archived Schema 12/13 PIMC panels and tests.
- `archive/perf_legacy/` — Archived ARCH-11, PERF-06, and PERF-07 scripts.
- `legacy/` — Early Act 1 and offline micro-training scripts.
