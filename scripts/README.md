# Scripts

## Schema 16 (Active)

- [s16_supervisor.py](s16_supervisor.py) runs continuous Schema 16 training (`s16_live.trainer`) and automatic 512-update CPU milestone evaluations (`s16_live.evaluator`) under a single lockfile, with graceful `STOP`, finite checks, and safe checkpoint pruning.
- [s16_watchdog.py](s16_watchdog.py) is the single lightweight external watchdog that wakes the recovery thread only on real crashes, stalls, or nonfinite errors.
- [s16_cloud_curriculum.py](s16_cloud_curriculum.py) runs the end-to-end Schema 16 cloud curriculum pipeline (`capture` -> `launch` -> `report`): local CPU S16 ABI2 opening capture + 5 sampled draws, compact `solver_review` ZIP staging into `%LOCALAPPDATA%\STS2Evaluator`, `codex exec --cloud` launch, and joined `schema14_gap` encounter weight reporting.
- [patch_cloud_evaluator.py](patch_cloud_evaluator.py) patches Codex Cloud's `/workspace/target-eval/bridge/{poll.py,evaluate.py}` idempotently with Schema 16 `solver_review` support, deterministic victory-relic HP accounting (`RELIC.CHOSEN_CHEESE`, `RELIC.STRAWBERRY`, `RELIC.PEAR`, `RELIC.MANGO`), isolated clean-host per-row retries, and resumable `/v1/progress/<job_id>` sync.

## Schema 15 (Stopped)

- [Live supervisor](schema15_live_supervisor.py) coordinates segments, retries and milestones. Follow the [workstation guide](../docs/windows-workstation.md) before operating it.
- [Scratch panels](schema15_scratch_eval.py) evaluate the three weight types. [Full evaluation](schema15_full_eval.py) exports map and card traces. [Legacy milestones](schema15_eval_milestone.py) use the earlier protocol.
- [Kickstart watcher](schema15_kick_watch.py), [evaluation](schema15_kick_eval.py) and [report](schema15_kick_report.py) belong to separate comparisons.
- [Crossover](schema15_crossover.py) and [report](schema15_crossover_report.py) diagnose combat and macro choices offline.
- [Storage estimates](experiment_storage.py) and [documentation checks](check_docs.py) are independent of training.

## Schema 14 reference

The old watch, evaluation and hybrid launchers belong to the stopped run. [Event and Ranwid probes](archive/schema14/) run from the repository root. Archive completed one-off scripts with their tests after checking imports, recorded commands and evidence links.

## Reading source excerpts in PowerShell

For several ranges in a small UTF-8 file, read it once from the repository root.
Subtract one from the line numbers. PowerShell includes both endpoints.

```powershell
$path = "$PWD/experiments/silent_online/public_ppo/schema15/overlap_runner.py"
$lines = [IO.File]::ReadAllLines($path)
$lines[200..220]
$lines[350..370]
$lines[712..732]
```

Refresh after edits. Use `Get-Content -Tail` for growing logs.

## Phase 3 offline diagnostics

See the [Phase 3 review](../docs/evidence/phase3/review.md) for reproduction and interpretation.

- `schema14_phase3_audit.py` compares published training windows, paired EMA outcomes and critic ranking.
- `solver_loss_audit.py` compares verified solver outcomes and matched final boss chains.
- `silent_card_audit.py` screens reward choices after related picks in same-patch human and EMA runs.
- `solver_distill.py` audits planning draws and exports public action targets from isolated training inputs.

## Inspect repeated log samples

In a warm Node REPL at the repository root, set `metrics` and `episodes` to the verified segment paths. The [read-only helpers](agent_logs.mjs) take a fresh snapshot on each call.

```js
const { pathToFileURL } = await import('node:url')
const logs = await import(pathToFileURL('scripts/agent_logs.mjs').href)
nodeRepl.write(logs.recentRate(metrics, 32))
nodeRepl.write(logs.lineProgress(episodes))
```

Choose 32 consecutive updates after warm-up plus a reference row. Retry after a flush if the last row is incomplete. The line count includes blank lines and reports a partial suffix separately. Check progress and game types from the records themselves.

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

## Before sharing a compute window

Agree on the owner, end time and handoff. Check pending evaluations and watchdogs. For a run with a published checkpoint, take a [read-only snapshot](schema15_compute_audit.py) from the repository root.

```powershell
.venv/cpu/Scripts/python.exe scripts/schema15_compute_audit.py artifacts/public-ppo-schema15-v114-main
```

The one-second process sample can miss brief or scheduled work. Match parent PIDs to the supervisor and confirm availability with the owner. Keep the restart guards in force.

`error_tails` counts logged updates lost between an error and the next recorded restart. Fresh, practice and seed replay counts are decision rows. Learner time overlaps collection. Incomplete segments and errors without a later start are excluded.

## Host patches & archives

- `headless/` and `headless-*.patch` — Headless C# host patches and observation export helpers.
- `archive/schema13/` — Archived Schema 13, REG-05..09, EI shadow, checkpoint retention, and strategy recovery scripts.
- `archive/pimc/` — Archived Schema 12/13 PIMC panels and tests.
- `archive/perf_legacy/` — Archived ARCH-11, PERF-06, and PERF-07 scripts.
- `legacy/` — Early Act 1 and offline micro-training scripts.
