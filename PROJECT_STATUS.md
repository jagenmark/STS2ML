# STS2ML project handoff

Reviewed 2026-12-13 at 13:43 CET. This is a coordination snapshot. Check [live settings and safety rules](AGENTS.md#active-main-run) and the latest segment before acting.

## Decisions for the user

Decide whether to authorize a longer RL-01 strength comparison and its training budget. No pause for it is booked.

## Priorities and owners

| Work | Owner | State and next action |
| --- | --- | --- |
| Continuous training | Astra and scheduled monitors | The scheduled EMA at v25557 completed 192 games with 22 wins and restarted [paced training](docs/windows-workstation.md#paced-training-speed) automatically. The 2,500 decisions/s ceiling persisted. The first 58 warm intervals averaged 1,545 decisions/s. |
| Desktop throughput | Performance team | Assess per-actor memory, shared inference and engine transport offline. Coordinate any test window with Astra. [Screen closed](docs/perf05.md). Guarded collection reached 1,527/s and missed the target. Main resumed from v25660 with three active collectors. |
| [Checkpoint retention](docs/schema13-checkpoint-retention.md) | Astra and scheduled EMA job | Eight-hour cleanup enabled in the two-hour EMA job. Copy restore passed. The first scheduled run at v25557 deleted zero files and passed inventory. Verify reclaimed space when eligible checkpoints first appear. |
| [RL-01 combat practice](docs/combat_practice.md) | Astra, project lead | [Volume screen](docs/evidence/combat-practice-volume-v25395.json) passed. Three lanes increased replay exposure by 12.64 percentage points with 11.09% fewer fresh macro decisions. Playing strength remains unknown. [Selection](docs/evidence/combat-practice-selection-v25519.json) also passed. Weighted sampling accounted for 265 of 366 draws. Compare full-run wins on untouched paired seeds if approved. |

## Recent decisions

- Astra handles operations and resource windows. Neon is available for user-requested advisory work only. The existing Codex monitors continue independently.

- [Policy oscillation](docs/reg08-policy.md) and [gradient accumulation](docs/reg07-local.md) support keeping the current PPO settings. Reconsider GA2 with matched delayed rollouts. The separate Adam decay check is incomplete.
- The dashboard team shipped the live trend changes. Check new diagnostics against real segment data before interpreting them.
- [Research backlog](docs/ideas.md) and [experiment register](docs/experiments/README.md) hold deferred ideas, evidence and reopening conditions. A register entry alone does not reserve compute.

## Continuity

Follow the [coordination rules](AGENTS.md#project-coordination). The lead updates this page at handoff, a priority change, a blocker or a decision. A successor checks pending user decisions, active owners, the latest training journal and existing reservations before assigning work. Reuse an existing owner when possible.
