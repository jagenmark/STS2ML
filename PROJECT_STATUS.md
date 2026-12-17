# STS2ML project handoff

Reviewed 2026-12-17. Keep this page concise and update in place. For live run parameters, bundles, and guards, see [AGENTS.md](AGENTS.md#active-main-run).

## Decisions for the user

- **Schema 14** continuous training uses **GPU desktop** mode from v22992 (`ARCH-14`, `REG-10`, `perf06-map-sync1`, `gap16080-v2`, `silent-mix-v2`, `human-mix-v3`).
- **Schema 13** remains paused indefinitely (`STOP` in place; no automatic restart).

## Active priorities & owners

| Track | Owner | Current state & next step |
| --- | --- | --- |
| **Schema 14 main training** ([interfaces](docs/schema14_interfaces.md), [ARCH-14](docs/schema14-mode.md)) | Astra | Running GPU desktop from v22992 under `scripts/schema14_watch.ps1` with supervised rotation and `perf06-map-sync1`. Monitor live health, memory headroom ([PERF-08](docs/perf08.md)), and paired EMA strength. |
| **Solver curriculum & elite pilot** ([solver-curriculum.md](docs/solver-curriculum.md)) | Astra | `gap16080-v2` live from v16192 (12,288 gap rows, 10% elite resource share across four targeted elites). Compare post-v16192 paired EMA panels against the pre-elite baseline. |
| **Human combat & practice** ([human-practice.md](docs/human-practice.md), [human-combat.md](docs/human-combat.md)) | Helmer / Omarchy | `human-mix-v3` (with Act 3 boss chains) live from v15120. Matched human combat evaluation expanded to 556 source games; Omarchy runs interactive search/diagnostics ([laptop handoff](docs/pimc-laptop-handoff.md)). |
| **Combat practice bank** ([combat_practice.md](docs/combat_practice.md)) | Astra | `silent-mix-v2` active on 6 of 24 lanes alongside solver/human shares. Track fresh-game transfer separately from practice wins. |
| **Checkpoint & disk hygiene** ([windows-workstation.md](docs/windows-workstation.md#experiment-closeout)) | Astra | CKPT-02 rotates resume checkpoints automatically; EMA archives and `s14-rollback-*` sets preserved. Maintain ≥10 GiB free reserve. |

## Continuity

- Follow [project coordination](AGENTS.md#project-coordination). Astra handles operations, storage, and recovery; reserve Neon for explicit user-requested advisory questions only.
- Tracked experiments and closeout criteria live in the [experiment register](docs/experiments/README.md); deferred hypotheses live in [ideas.md](docs/ideas.md) and priorities in [roadmap.md](docs/roadmap.md).
- Historical Schema 13, PIMC, and legacy performance reports are archived under [docs/archive/](docs/archive/README.md).
