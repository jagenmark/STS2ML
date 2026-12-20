# STS2ML project handoff

Reviewed 2026-12-20. Keep this page concise and update in place. For live run parameters, bundles, and guards, see [AGENTS.md](AGENTS.md#active-main-run).

## Decisions for the user

- **Schema 14** uses full native BF16 with [ARCH-15](docs/schema14-sequencing.md), [AUX-02](docs/schema14-aux234.md), REG-10, gap-v4, silent-mix-v2 and human-mix-v3. Hold new architecture changes through the [first routine paired EMA panel at or beyond v31166](docs/evidence/phase3/post-ramp.md).
- **Schema 13** remains paused indefinitely (`STOP` in place; no automatic restart).

## Active priorities & owners

| Track | Owner | Current state & next step |
| --- | --- | --- |
| **Schema 14 main training** ([interfaces](docs/schema14_interfaces.md)) | Astra | Full native BF16 with supervised rotation and perf06-events-v3 from [EVENT-06](docs/event-projection.md) at v30096, shared item transfer and no exploration offsets. [AUDIT-03](docs/evidence/phase3/boss-switch.md) stopped after 80/192 matched games. The first-boss signal is preliminary. No extra job is running for this audit. |
| **Solver curriculum & elite pilot** ([solver-curriculum.md](docs/solver-curriculum.md)) | Astra | gap-v4 from v28832 with 24,576 reserved rows. Keep fresh games, seed replay and practice separate. |
| **Human combat & practice** ([human-practice.md](docs/human-practice.md), [human-combat.md](docs/human-combat.md)) | Helmer / Omarchy | `human-mix-v3` (with Act 3 boss chains) live from v15120. Matched human combat evaluation expanded to 556 source games; Omarchy runs interactive search/diagnostics ([laptop handoff](docs/pimc-laptop-handoff.md)). |
| **Combat practice bank** ([combat_practice.md](docs/combat_practice.md)) | Astra | `silent-mix-v2` active on 6 of 24 lanes alongside solver/human shares. Track fresh-game transfer separately from practice wins. |
| **Checkpoint & disk hygiene** ([windows-workstation.md](docs/windows-workstation.md#experiment-closeout)) | Astra | CKPT-02 rotates resume checkpoints automatically; EMA archives and `s14-rollback-*` sets preserved. Maintain ≥10 GiB free reserve. |

## Continuity

- Follow [project coordination](AGENTS.md#project-coordination). Astra handles operations, storage, and recovery; reserve Neon for explicit user-requested advisory questions only.
- Tracked experiments and closeout criteria live in the [experiment register](docs/experiments/README.md); deferred hypotheses live in [ideas.md](docs/ideas.md) and priorities in [roadmap.md](docs/roadmap.md).
- Historical Schema 13, PIMC, and legacy performance reports are archived under [docs/archive/](docs/archive/README.md).
