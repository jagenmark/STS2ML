# STS2ML project handoff

Reviewed 2026-12-13 at 11:56 CET. This is a coordination snapshot. Check [live settings and safety rules](AGENTS.md#active-main-run) and the latest segment before acting.

## Decisions for the user

None pending at this review. The user approved the short RL-01 exposure test. A longer strength comparison and any change to the main learning algorithm require separate decisions.

## Priorities and owners

| Work | Owner | State and next action |
| --- | --- | --- |
| Continuous training | Neon, operations | Running at review. Protect training time, check disk headroom, and coordinate temporary pauses and verified restarts. [Retention](docs/schema13-checkpoint-retention.md) remains read-only. |
| [RL-01 combat practice](docs/combat_practice.md) | Neon and the RL-01 runner team | CPU preparation in progress. Verify the current training configuration and a fresh checkpoint. Compare zero and three dedicated lanes privately for eight updates each. Neon owns the pause, restart and report. |
| RL-01 decision | Astra, project lead | Review exposure, fresh strategic decisions, speed and integrity against the [predeclared criteria](docs/combat_practice.md#read-the-result). If they pass, propose a strength comparison. Otherwise report the limiting factor. |

## Recent decisions

- [Policy oscillation](docs/reg08-policy.md) and [gradient accumulation](docs/reg07-local.md) support keeping the current PPO settings. Reconsider GA2 with matched delayed rollouts. The separate Adam decay check is incomplete.
- The dashboard team shipped the live trend changes. Check new diagnostics against real segment data before interpreting them.
- [Research backlog](docs/ideas.md) and [experiment register](docs/experiments/README.md) hold deferred ideas, evidence and reopening conditions. A register entry alone does not reserve compute.

## Continuity

Follow the [coordination rules](AGENTS.md#project-coordination). The lead updates this page at handoff, a priority change, a blocker or a decision. A successor checks pending user decisions, active owners, the latest training journal and existing reservations before assigning work. Reuse an existing owner when possible.
