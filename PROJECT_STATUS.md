# STS2ML project handoff

2026-12-15 · [Saved continuation heads and combat orientation](docs/human-combat.md). The 2,000-start checkpoint passed reload on Omarchy and paired search started.

2026-12-15 · After the v10587 failure, the second practice boss accepts a pending card reward only on the verified victory path (3c4c3af). Full-speed recovery from v10560 passed v10589. Omarchy resumed Away collection toward 2,000 starts after AC power returned.

2026-12-15 · HUM-01 to HUM-04 advanced to first-opening validation, private lab folder import and live Away collection. Main training unchanged.

[HUM-01 to HUM-04 · 2026-12-15](docs/human-combat.md) Helmer owns data and isolated adapters. Omarchy owns interactive play and search diagnostics. No live changes.

[ARCH-13 at v9824](docs/schema14-macro.md) adds public route, rest and question-mark features at 371,982,336 decisions. The last pre-change paired panel at v9728 had one greedy win and zero sampled wins in 192 games each. Compare the next panels before attributing a strength change.

[RL-01 at v6528](docs/combat_practice.md#silent-mix-at-v6528) supersedes shared-boss-v1. Measure transfer on fresh games.

[PERF-06 launched at v4592](docs/perf06.md#live-at-v4592) supersedes the earlier private-only status and pending opening rollout. Preserve the verified local bundles and phase 2 schedule.

[PERF-07](docs/perf07.md#native-overlap-in-production) resumed full speed at v5088. Across 96 intervals including two saves and the v5120 worker recycle it sustained 4,856 unique decisions/s. Keep native inference on full speed. [Desktop GPU inference](docs/perf07.md#desktop-collection) saved CPU time in a short matched test and remains opt-in. Preserve the selected mode and backend on supervised recovery.

Use the [migration audit](docs/schema14-migration-audit.md) for phase 2 recovery, practice and site work. Schema 13 operating assignments below are historical. The current run and its guards are in [AGENTS.md](AGENTS.md#active-main-run).

[Phase 2 at v4512](docs/schema14_interfaces.md#phase-2) is the user-approved Schema 14 schedule. Preserve the transition boundary. Check fresh games and elapsed time independently of practice wins.

[Laptop handoff](docs/pimc-laptop-handoff.md) is the starting point for Omarchy. Prepare local controls and parity checks before any PIMC panel. Keep Helmer training.

[RL-01](docs/combat_practice.md#schema-14-selection) switched to survival uncertainty and HP cost at v4224. No rollout or learning rate change.

From v4144 see [learner precision and practice timing](docs/schema14_interfaces.md#precision-and-collection). STS2 Notes has separate sampled and greedy full reports and maps from v4096.

[RL-01](docs/combat_practice.md#schema-14-live-practice) is live from v4032. Evaluate full games separately using paired sampled and greedy EMA. Monitor wall time and choice exposure before scaling.

[ARCH-12](docs/schema14-enemies.md#combat-host-v2) migrated all 24 games at v3920. Verified three full-speed updates and healthy local supervision.

Reviewed 2026-12-14. Check [live settings and safety rules](AGENTS.md#active-main-run) before acting.

## Decisions for the user

Schema 13 is paused indefinitely by explicit user request. Keep its STOP in place. Schema 14 continuous training is authorized. Keep earlier automation disabled.

## Priorities and owners

| Work | Owner | State and next action |
| --- | --- | --- |
| [ARCH-11 Schema 14](docs/schema14_interfaces.md#continuous-main) | Astra | Continuous main with speed16 CPU path and [incident recovery](docs/schema14_interfaces.md#recovery-watch). Check live metrics, restart integrity and actual game progress. Schema 13 remains retired. |
| [Whole-fight pilot](docs/roadmap.md#whole-fight-search-pilot) | Astra | [PIMC-05 diagnostics](docs/pimc-encounter-stats.md) complete. [PIMC-06 runner](docs/pimc-scaling.md) ready for separate calibration, pending storage and compute. [PIMC-07 design](docs/pimc-reference-design.md) complete. Defer further engines during ARCH-11 design. |
| Schema 13 | User pause | Clean stop at v29640. The hourly recovery and EMA jobs are disabled. No automatic restart. |
| Desktop throughput | Performance team | Deferred during RL-01. Assess per-actor memory, shared inference and engine transport offline. Coordinate any test window with Astra. [Screen closed](docs/perf05.md). Guarded collection reached 1,527/s and missed the target. Main resumed from v25660 with three active collectors. |
| [Checkpoint retention](docs/schema13-checkpoint-retention.md) | Astra and scheduled EMA job | Eight-hour cleanup enabled in the two-hour EMA job. Copy restore passed. The first scheduled run at v25557 deleted zero files and passed inventory. Verify reclaimed space when eligible checkpoints first appear. |
| [RL-01 combat practice](docs/combat_practice.md) | Astra, project lead | [Volume screen](docs/evidence/combat-practice-volume-v25395.json) passed. Three lanes increased replay exposure by 12.64 percentage points with 11.09% fewer fresh macro decisions. [Selection](docs/evidence/combat-practice-selection-v25519.json) also passed. Weighted sampling accounted for 265 of 366 draws. Paired EMA wins were 518 vs 524 of 4,096. [First boss crossover](docs/combat_practice.md#first-boss-crossover) suggests investigating earlier choices before expanding practice. Both earlier attempts are excluded. See the [amended protocol](docs/combat_practice.md#strength-pair-at-v25781). |

## Recent decisions

- Astra handles operations and resource windows. Neon is available for user-requested advisory work only. The existing Codex monitors continue independently.

- [Policy oscillation](docs/reg08-policy.md) and [gradient accumulation](docs/reg07-local.md) support keeping the current PPO settings. Reconsider GA2 with matched delayed rollouts. The separate Adam decay check is incomplete.
- The dashboard team shipped the live trend changes. Check new diagnostics against real segment data before interpreting them.
- [Research backlog](docs/ideas.md) and [experiment register](docs/experiments/README.md) hold deferred ideas, evidence and reopening conditions. A register entry alone does not reserve compute.

## Continuity

Follow the [coordination rules](AGENTS.md#project-coordination). The lead updates this page at handoff, a priority change, a blocker or a decision. A successor checks pending user decisions, active owners, the latest training journal and existing reservations before assigning work. Reuse an existing owner when possible.
