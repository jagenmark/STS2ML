# STS2ML documentation

## Schema 15

| Question | Start here |
| --- | --- |
| Who owns the run? | [Project status](../PROJECT_STATUS.md) and [operating rules](../AGENTS.md) |
| What is happening now? | [Inspect the workstation](windows-workstation.md#inspect-an-existing-run). Check the process and two readings of training or evaluation progress. |
| How does training work? | [Architecture](architecture.md), [PPO code map](../experiments/silent_online/public_ppo/README.md) and [scripts](../scripts/README.md) |
| What happens next? | [Roadmap](roadmap.md) and [open questions](ideas.md) |
| Have we tried this? | Search the [register](experiments/README.md) by ID or mechanism. Follow the evidence for the comparison and its limits. |
| How should I interpret a result? | [Evaluation rules](evaluation.md) and [policy diagnostics](policy-diagnostics.md) |

From the repository root, search for just the decision or implementation you need. Check the surrounding function and its tests before editing.

```powershell
git grep -h -A 10 '^### SCRATCH-01 ' -- docs/experiments/README.md
git grep -n 'def targets' -- experiments/silent_online/public_ppo/schema15/packed_learner.py
```

## Maintaining the index

Keep one entry per topic here. The [documentation checker](../scripts/check_docs.py) checks section links, example paths and navigation size. It flags open trials and pilots after 14 days without review. Change a status only when the evidence supports it. The review date records a real review, independent of the last training update.

## Reference

- [Original Schema 15 design](schema15_design.md) records the proposal and qualification gates. Current operating settings live in the [workstation guide](windows-workstation.md#run-settings).
- [Practice bank](combat_practice.md), [solver curriculum](solver-curriculum.md), [human practice](human-practice.md), [deck reconstruction](human-decks.md) and [human combat panels](human-combat.md) describe data provenance and earlier experiments.
- [AlphaDefect comparison](alphadefect-comparison.md) and [laptop handoff](pimc-laptop-handoff.md) cover external comparisons and separate CPU work.
- [Changelog](changelog.md) and [archive](archive/README.md) preserve dated decisions. [Evidence](evidence/) includes fixtures used by scripts, tests and the dashboard.
