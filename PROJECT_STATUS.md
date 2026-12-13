# STS2ML project handoff

Reviewed 2026-12-13 at 12:10 CET. This is a coordination snapshot. Check [live settings and safety rules](AGENTS.md#active-main-run) and the latest segment before acting.

## Decisions for the user

Decide whether to screen uncertainty-based fight selection on three lanes before a strength comparison. The short screen can establish sampling feasibility only. Neither a new pause nor adoption has been approved.

## Priorities and owners

| Work | Owner | State and next action |
| --- | --- | --- |
| Continuous training | Neon, operations | Full speed resumed from v25395 after RL-01. Three updates verified. |
| [Checkpoint retention](docs/schema13-checkpoint-retention.md) | Neon | Eight-hour cleanup approved for implementation and verification at ordinary EMA pauses. Activation pending. |
| [RL-01 combat practice](docs/combat_practice.md) | Astra, project lead | [Volume screen](docs/evidence/combat-practice-volume-v25395.json) passed. Three lanes increased replay exposure by 12.64 percentage points with 11.09% fewer fresh macro decisions. Playing strength remains unknown. Review selection coverage before committing to a longer run. |

## Recent decisions

- [Policy oscillation](docs/reg08-policy.md) and [gradient accumulation](docs/reg07-local.md) support keeping the current PPO settings. Reconsider GA2 with matched delayed rollouts. The separate Adam decay check is incomplete.
- The dashboard team shipped the live trend changes. Check new diagnostics against real segment data before interpreting them.
- [Research backlog](docs/ideas.md) and [experiment register](docs/experiments/README.md) hold deferred ideas, evidence and reopening conditions. A register entry alone does not reserve compute.

## Continuity

Follow the [coordination rules](AGENTS.md#project-coordination). The lead updates this page at handoff, a priority change, a blocker or a decision. A successor checks pending user decisions, active owners, the latest training journal and existing reservations before assigning work. Reuse an existing owner when possible.
