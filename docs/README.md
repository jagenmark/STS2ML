# STS2ML documentation index

Start small: use [token-efficient.md](token-efficient.md) to find the exact section you need, and check [AGENTS.md](../AGENTS.md#active-main-run) for live training settings and safety rules.

> **Maintenance rule:** Keep this index organized by topic—do not prepend chronological log entries here. Record dated updates in [changelog.md](changelog.md) and move closed tracks to [archive/](archive/README.md).

## Start here

| Document | Purpose |
| --- | --- |
| [README.md](../README.md) | Repository overview and quick CPU test |
| [AGENTS.md](../AGENTS.md) | Live run configuration, coordination, and safety rules |
| [PROJECT_STATUS.md](../PROJECT_STATUS.md) | Current priorities, owners, and pending user decisions |
| [token-efficient.md](token-efficient.md) | Fast navigation patterns for agents |
| [architecture.md](architecture.md) | High-level model and training architecture |
| [public_ppo/README.md](../experiments/silent_online/public_ppo/README.md) | Code map for the Schema 14 training and evaluation stack |
| [scripts/README.md](../scripts/README.md) | Index of active operational, PERF-08, and human-data scripts |

## Active Schema 14 architecture & training

| Document | Scope |
| --- | --- |
| [schema14_design.md](schema14_design.md) | Schema 14 model design, value heads, and version contract |
| [schema14_interfaces.md](schema14_interfaces.md) | Pipeline, recovery watch, EMA archive, evaluation scheduling, and CKPT-02 retention |
| [schema14-hl-gauss.md](schema14-hl-gauss.md) | REG-10 learner-only HL-Gauss distributional critic, offline migration, and rollout gates |
| [schema14-sequencing.md](schema14-sequencing.md) | ARCH-15 Silent combat fields, versioned host, checkpoint conversion, EMA parity and 24-simulator results |
| [schema14-aux234.md](schema14-aux234.md) | Adaptive combat forecasts, full-shape Helmer timing and joint rollback |
| [schema14-mode.md](schema14-mode.md) | ARCH-14 public full-game vs practice context embedding |
| [schema14-macro.md](schema14-macro.md) | ARCH-13 public map routes, rest options, and conditional room odds |
| [schema14-enemies.md](schema14-enemies.md) | ARCH-12 enemy audit and `combat-v2` host contract |
| [schema14_deck.md](schema14_deck.md) | Schema 14 deck and card-strategy encoding |
| [schema14-migration-audit.md](schema14-migration-audit.md) | Schema 13 → 14 migration audit and carryover checks |

## Practice, curriculum & human data

| Document | Scope |
| --- | --- |
| [solver-curriculum.md](solver-curriculum.md) | `gap16080-v2` solver curriculum, seed replays, and elite resource pilot |
| [combat_practice.md](combat_practice.md) | RL-01 combat practice bank (`silent-mix-v2`) and selection rules |
| [human-practice.md](human-practice.md) | HUM-02 `human-mix-v3` roster admission, enchantments, and Act 3 boss chains |
| [human-combat.md](human-combat.md) | HUM-01..04 matched human combat evaluation and tactical search |
| [human-decks.md](human-decks.md) | Human deck reconstruction and verification |

## Evaluation, research & planning

| Document | Scope |
| --- | --- |
| [evaluation.md](evaluation.md) | How to interpret win rates, paired EMA panels, and fresh vs diagnostic tests |
| [policy-diagnostics.md](policy-diagnostics.md) | Definitions of entropy, clip fraction, and policy diagnostics |
| [alphadefect-comparison.md](alphadefect-comparison.md) | External benchmark comparison and RL-06 macro-choice analysis |
| [experiments/README.md](experiments/README.md) | Generated experiment register (edit [registry.json](experiments/registry.json)) |
| [roadmap.md](roadmap.md) | Active research priorities and closeout criteria |
| [schema15_design.md](schema15_design.md) | Locked v5 design for the public actor, Calc, distillation and PPO pilot gates |
| [ideas.md](ideas.md) | Research backlog and deferred hypotheses |
| [changelog.md](changelog.md) | Chronological log of system and training changes |

## Operations & hardware

| Document | Scope |
| --- | --- |
| [perf08.md](perf08.md) | PERF-08 memory residency, learner maintenance, and native group timings |
| [windows-workstation.md](windows-workstation.md) | Helmer workstation setup, storage reserve, and experiment closeout checklist |
| [pimc-laptop-handoff.md](pimc-laptop-handoff.md) | Omarchy laptop setup, CPU research queue, and interactive search |

## Archive & evidence

- **[docs/archive/README.md](archive/README.md)** — Archived Schema 13 reports, Schema 12/13 PIMC studies, legacy PERF-04..07 / ARCH-11 cost reports, and early Act 1 offline imitation docs.
- **`docs/evidence/`** — Machine-readable JSON/CSV evidence fixtures referenced by tests, scripts, and [registry.json](experiments/registry.json).
