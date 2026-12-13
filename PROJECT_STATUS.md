# STS2ML project handoff

Reviewed 2026-12-13 at 23:37 CET. This is a coordination snapshot. Check [live settings and safety rules](AGENTS.md#active-main-run) and the latest segment before acting.

## Decisions for the user

Schema 14 from scratch is the development priority. No decision needed for offline design. Bring measured costs and a training budget back before any long run or cutover.

## Priorities and owners

| Work | Owner | State and next action |
| --- | --- | --- |
| [ARCH-11 Schema 14](docs/schema14_design.md) | Astra | [Integrated CPU checks](docs/schema14_interfaces.md#cpu-handoff-on-13-december-2026) passed on 586 menus plus synthetic training and restore. The [private pipeline](docs/schema14_interfaces.md#private-pipeline) passed injected CPU tests. The [first four simulator games](docs/schema14_interfaces.md#first-fast18b-check) passed capture and restore. The [staged GPU pilot](docs/schema14_interfaces.md#staged-scratch-rollout) started from scratch after the v29403 pause. Version 1 completed 12 optimizer steps and was saved. Import and replay took 41.33 s of 141.44 s including the checkpoint. Peak Torch allocation was 1,639,067,136 bytes. All 12 gradient norms exceeded 0.5. Review the local metrics and exit state before considering a switch. Training-only privileged value inputs, 0.05 macro entropy and larger effective batches selected for design. Use the [scratch rate plan](docs/schema14_design.md#scratch-learning-rate-and-rollout-growth) for the new learner. Preserve Schema 13 as the running fallback. |
| [Whole-fight pilot](docs/roadmap.md#whole-fight-search-pilot) | Astra | [PIMC-05 diagnostics](docs/pimc-encounter-stats.md) complete. [PIMC-06 runner](docs/pimc-scaling.md) ready for separate calibration, pending storage and compute. [PIMC-07 design](docs/pimc-reference-design.md) complete. Defer further engines during ARCH-11 design. |
| Continuous training | Astra and scheduled monitors | Astra owns the temporary manual pause for the private Schema 14 pilot. The local owner attempts verified Schema 13 recovery at exit. Check the actual run directory before acting. |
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
