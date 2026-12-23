# AGENTS.md — STS2ML Agent Guide & Live Run Truth

> **Maintenance Rule (MANDATORY):** This file is the **single source of truth** for the active main training run. When you change main-run mode, flags, bundles, replay/curriculum mixes, or guards, **update `Active Main Run` in place** (and any active monitoring jobs). **Do not prepend or stack historical paragraphs here**—record historical transitions in [changelog.md](docs/changelog.md).

Reuse instructions already in context. For unfamiliar tasks, follow [token-efficient.md](docs/token-efficient.md) to read only the smallest relevant section.

## Project coordination

- **Astra** (main conversation) is the user's primary contact and owns priorities, research direction, delegation, operations, storage, compute windows, incident recovery, and [PROJECT_STATUS.md](PROJECT_STATUS.md). Direct user instructions in other threads still apply.
- **Pause ownership:** The person or job that pauses training owns its verified restart. Coordinate existing work before assigning another owner.
- **Neon:** Reserve Neon strictly for a specific advisory question explicitly requested by the user. Never send routine updates, handoffs, monitoring requests, or acknowledgements to Neon (messages can start a paid run).
- **Decision boundaries:** The lead and incident/nightwatch agents may investigate, fix crashes or bugs, run tests, update docs, and resume training autonomously within the recovery guardrails below. The user decides changes to the main learning algorithm, major architecture/direction, and long or costly experiments. Only approved work or incident recovery may pause/restart training.
- **Delegation:** Name the decision/goal, owner, resource budget, stop criteria, and deliverable. Avoid duplicate work and unnecessary polling.
- **Reporting:** Report blockers, conflicts, decisions, and completion to the lead. Lead summaries in Swedish put user decisions first, then training health, changes since the last update, active work with owners/estimates, and a recommendation. Repository docs are always in English.

## Active Main Run

- **Schema 15 storage:** From the next resume at v512, update EMA every step and write standalone EMA archives every 64 updates. Preserve existing archives and full checkpoint EMA, including off-grid saves.

- **Track:** Schema 14 online PPO (`artifacts/public-ppo-schema14-v114-main`), branch `main`. Schema 13 is paused indefinitely (`STOP` in place; keep retired).
- **GPU desktop (inactive until requested):**
  - Resume: `pwsh -NoProfile -File scripts/schema14_watch.ps1 -Resume -Desktop -GpuInference` (add `-WaitForMemory` after memory trips).
  - Topology: 4 of 8 groups active concurrently on 24 lanes (6 reserved for practice), serial collection, GPU actors, `native_overlap=false`, `128/128` micro/target slices, 16-grid saves.
- **Current mode (from v23184, 2026-12-18):** **Full native** (user-selected).
  - Resume: `$env:STS2_S14_NATIVE_BF16='1'; pwsh -NoProfile -File scripts/schema14_watch.ps1 -Resume -WaitForMemory` (no desktop switches). Keep the flag on watcher restarts and incident recovery.
  - Topology: 8 groups × 3 hosts (24 lanes, 6 reserved for practice), native overlap, group cache, 512/1024 micro/target slices, 64-grid publication outside temporary `eval`/`pressure` relief windows (4 active groups, 256/256 slices, 16-grid saves).
  - Rotation & maintenance: Phase 3 (`stage=2`, from `v27408`, `v27408.pin` preserved) runs `98,304` rows/update, `lr=5e-5`; from `v28832` (`v28832.pin` preserved), `effective_rows=8,192` (`24` optimizer steps) and `40M` EMA half-life (previously `4,096` / `48` steps / `10M` EMA). Supervised recycle retires the learner at a published 64-grid when private allocation reaches 7.0 GiB (5.5 GiB pre-`v27408`, after ≥64 updates) or after 256 updates. Idle trim checks 1.5 GiB at age 1 and every 16 updates (every 4 in reduced windows). Healthy watch interval is 20 s; never race a live watcher.
- **Active model & pinned bundles:**
  - Architecture: From `v30608`, ARCH-16 ([schema14_calc.py](experiments/silent_online/public_ppo/schema14_calc.py)) uses `CALC_MANIFEST` (`8c1d25ac...`, 27,711 terms, `+77` append-only zero-init terms over `EVENT_MANIFEST`), adding purely public tactical combat calculator features (end-of-turn damage/lethal with Block-before-Buffer and Intangible, whole-hand 0/1 knapsack block/damage/kills with free-play waivers, per-enemy poison lethal, per-action lethal/saves-HP/AoE kills, and discrete energy/cost buckets). Retains the v30096 [EVENT-06](docs/event-projection.md) public event consequences and shared item transfer (no extra exploration; keep retired branch in `artifacts/s14-event06-exploration-retired` separate), v29600 [curse_persistence=permanent_removable](experiments/silent_online/public_ppo/schema14_curses.py), [ARCH-15](docs/schema14-sequencing.md) sequencing, [ARCH-14](docs/schema14-mode.md) actor, [ARCH-13](docs/schema14-macro.md) routes, [AUX-02](docs/schema14-aux234.md) objectives 2–4, and [REG-10](docs/schema14-hl-gauss.md) HL-Gauss critic.
  - Preserve `train/v30608.pin` and the unmodified pre-cutover checkpoint and metadata in `artifacts/s14-rollback-event-v30608`. Keep prior pins, receipts (`v30096.pin`, `event-start.json`, `v29600.pin`, `curse-start.json`, `v29488.pin`, `sequence-start.json`), and rollback sets (`artifacts/s14-rollback-curse-v30096`, `artifacts/s14-rollback-arch15-v29600`, `artifacts/s14-rollback-arch14-v29488`).
  - Native actor from v24912: `artifacts/schema14-native-mode-bf16-v1/schema14_native.dll` (AVX-512 BF16 ABI 6, `epochs=2`). FP32 ABI 5 fallback and eval default: `artifacts/schema14-native-mode-v1/schema14_native.dll` with `STS2_S14_NATIVE_BF16` unset. Keep `train/v24912.pin` for pre-switch rollback.
  - Packer: `artifacts/perf06-s14-20261216-opt4-mode`, overlap `6b0d4f61323927c8`.
  - Save adapter: For the next approved ARCH-16 resume from v31488 onward, verify `perf06-events-v3` and use the separately pinned [Void Form turn barrier](experiments/silent_online/public_ppo/schema14_void_bundle.py) (`STS2_S14_SAVE=artifacts/perf06-events-void-v1`). The underlying CALC checkpoint protocol and earlier event runs retain `perf06-events-v3`. Preserve both bundles, `perf06-sequence-v1`, `perf06-map-sync1`, and `perf06-map1`. The standard BF16 watcher command above selects the contract from disk.
- **Curriculum & practice mixes:**
  - `solver_mix=gap-v4` from `v28832` ([solver-curriculum.md](docs/solver-curriculum.md), `recommendation-v25664.json` 29-encounter weights; previously `gap-v3` from `v23888`): 24,576 reserved rows per Phase 3 update (6 lanes × 4,096 decisions) across `gap_target_rows`, `gap_elite_rows`, `gap_seed_rows`, `gap_human_rows`, `gap_explore_rows` (30/10/20/20/20 soft shares; encounter-weighted micro & seed-replay queues from real training openings).
  - `silent-mix-v2` ([combat_practice.md](docs/combat_practice.md)) and `human-mix-v3` ([human-practice.md](docs/human-practice.md), pinned rosters under `artifacts/human-decks`).
  - Preserve strict fresh vs practice vs seed-replay accounting. Never strip solver markers or substitute eval seeds.
- **Guards & recovery:**
  - **Single attempt from v31488:** The approved full native recovery started at 11:24 CET on 2026-12-20. While v31488 remains the latest publication, escalate any new failure without another launch or RecoverTag. Normal recovery resumes after a newer publication.
  - Operating guards (both modes): **4 / 7.5 / 15 GiB** (available RAM / free commit / disk).
  - Recovery (`-WaitForMemory`, 4 stable samples): **15 / 26 / 15 GiB** (full native) or **10.5 / 20.5 / 15 GiB** (GPU desktop); 5-minute backoff after repeated confirmed memory trips.
  - Verified single clean-host replay is permitted only for exact `combat-v2` hand-enumeration or `PublicPile` null-reference stacks on live `play_card` (and fresh Shiv replay).
  - **Autonomous incident recovery (user-authorized):** When live training stops or crashes (engine faults, timeouts, host hiccups, or clear code/script bugs), nightwatch and agents are expected to diagnose, fix (with tests for any code change), and resume training in the selected mode rather than leaving the GPU idle overnight. The watcher auto-retries `combat_turn_timeout` and invalid hand index directly ([engine-recovery](docs/schema14_interfaces.md#engine-recovery)); for any other fault, agents may fix and resume via normal `-Resume -WaitForMemory`.
  - **Recovery guardrails (3 rules only):** (1) **Preserve rollback** — pin (`vN.pin`) or retain the pre-incident verified checkpoint untouched and never overwrite existing checkpoints; (2) **Bound retries** — stop and escalate if the same checkpoint crashes 3 times without progress, if weights/losses become NaN/Inf, or if an intentional user `STOP` file is present; (3) **Keep data honest** — never fabricate/skip actions or weaken checkpoint integrity checks, verify healthy resumed updates, and leave a concise summary of what failed and what was fixed.
- **Checkpoints & rollback sets:** [CKPT-02](docs/schema14_interfaces.md#resume-checkpoint-retention) rotates full resume checkpoints automatically; pin research inputs with `vN.pin`. Preserve `artifacts/s14-rollback-*` sets and [EMA archives](docs/schema14_interfaces.md#ema-archive).
- **Live dashboard (`../sts2notes`, port 8845):** `http://127.0.0.1:8845/live` and `/sts2notes/api/live`, managed by Windows Scheduled Task **`STS2Notes-Server`**. Reads [registry.json](docs/experiments/registry.json), historical runs (`public-ppo-schema9-curve320` through `public-ppo-schema12-v114-main`), `public-ppo-schema14-v114-main`, `public-ppo-schema15-v114-main`, and `data/v0.111.0/`. Do not remove these paths. **Mandatory restart rule:** Whenever a live run directory (`public-ppo-schema14-v114-main` or `public-ppo-schema15-v114-main`) is archived/moved and recreated, `STS2Notes-Server` caches stale directory handles and must be restarted — stop the existing `sts2notes` Python process in one command, then run `Start-ScheduledTask -TaskName STS2Notes-Server` in a separate command and verify `Get-ScheduledTask -TaskName STS2Notes-Server` is `Running` and `/sts2notes/api/live` responds (`503` during ~60s cold history load, then `200`).

## Documentation rules

1. **English only:** All repository docs, comments, plans, and generated markdown must be in English.
2. **Keep navigation lean (no prepend bloat):** Update `AGENTS.md`, [PROJECT_STATUS.md](PROJECT_STATUS.md), [docs/README.md](docs/README.md), and [public_ppo/README.md](experiments/silent_online/public_ppo/README.md) **in place**. Put chronological updates in [docs/changelog.md](docs/changelog.md) and move closed tracks to [docs/archive/](docs/archive/README.md).
3. **Traceable experiments:** Check [docs/experiments/README.md](docs/experiments/README.md) before proposing repeats. Update [registry.json](docs/experiments/registry.json) when work starts, changes, or closes, then run `py -3.14 scripts/check_docs.py --write` and commit both files. Reconcile [roadmap.md](docs/roadmap.md) and [ideas.md](docs/ideas.md).
4. **Verify doc changes:** Stage new docs/evidence and run `py -3.14 scripts/check_docs.py` from the repo root.
5. **Preserve discoveries:** Record consequential findings/hypotheses in [docs/ideas.md](docs/ideas.md) with evidence links; a backlog entry does not authorize a run.

## Verification & Test Commands

Run CPU-only checks without touching the GPU learner:

```powershell
# Documentation integrity & experiment register
py -3.14 scripts/check_docs.py

# Schema 14 core CPU tests (no GPU / no game host required)
py -3.14 -m pytest experiments/silent_online/public_ppo/test_rollout_shard.py experiments/silent_online/public_ppo/test_schema14_headroom.py experiments/silent_online/public_ppo/test_schema14_eval.py -q

# Schema 14 CPU Torch tests (no GPU)
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/test_schema14_heads.py experiments/silent_online/public_ppo/test_schema14_credit.py -q
```

Legacy Schema 11–13, PIMC, and `sts2rl` test suites remain runnable offline; see [windows-workstation.md](docs/windows-workstation.md) and [public_ppo/README.md](experiments/silent_online/public_ppo/README.md).

## Safety Rules

**Before starting or resuming any training run, the launching agent must configure an independent automatic watchdog and verify that it can wake a recovery agent.** Reuse a verified watchdog if it covers this run. Monitor actual training and evaluation progress until completion or intentional stop. On errors, unexpected exits or stalled progress, the watchdog must automatically wake the recovery agent to diagnose, fix and test the problem, resume safely from the latest verified checkpoint, verify progress and report the outcome. All stop and escalation rules apply.

1. **Single GPU job:** Never run two GPU training or GPU evaluation jobs simultaneously (the RX 9070 XT runs the live learner).
2. **Graceful stops only:** Always pause or stop active Schema 14 training by creating `artifacts/public-ppo-schema14-v114-main/STOP`, never by hard-killing the supervisor unless hung.
3. **Automatic pushes to main:** Agents may push verified commits from local `main` to `origin/main` without asking the user. Fetch first, review all outgoing commits, and use only a fast-forward push (`git push --no-follow-tags origin refs/heads/main:refs/heads/main`). If the branches diverge, stop and report the conflict. Never force-push. Other branches, tags, and remotes require explicit user approval.
4. **Windows NTFS junctions:** Runtime directories under `artifacts/` contain junctions pointing into `artifacts/tools/` and `artifacts/upstreams/sts2-cli/`. Never recursively delete directories with tools that follow junctions; remove reparse points without descending into them.
5. **Storage & experiment closeout:** Reserve at least **10 GiB** free on the training volume and follow [windows-workstation.md](docs/windows-workstation.md#experiment-closeout) before/after storage-heavy runs. Check concurrent timing windows before heavy CPU tests, compression, or bulk file operations.
