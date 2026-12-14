# STS2ML

STS2ML trains one policy to play a complete run of **Slay the Spire 2** as the Silent on Ascension 10. The model chooses a route, builds a deck and plays individual turns through the final double boss.

The current research track uses **Schema 14**, an entity transformer trained with online proximal policy optimization (PPO) against a patched headless C# game host for v0.114.0. CPU actors play the game using public information. A PyTorch learner on Windows ROCm updates the model from those decisions.

## Start here

| Goal | Where to go |
| --- | --- |
| Run CPU research on the Omarchy laptop | [Laptop handoff](docs/pimc-laptop-handoff.md) |
| Current priorities, decisions and owners | [Project handoff](PROJECT_STATUS.md) |
| Understand what the policy sees and how it learns | [Architecture](docs/architecture.md) and [PPO code map](experiments/silent_online/public_ppo/README.md) |
| Interpret a reported win rate or compare checkpoints | [Evaluation guide](docs/evaluation.md) and [experiment register](docs/experiments/README.md) |
| See what changed and what comes next | [Changelog](docs/changelog.md), [learning priorities](docs/roadmap.md#learning-priorities) and [ideas](docs/ideas.md) |
| Work on the training machine | [Windows workstation](docs/windows-workstation.md) and [Active Main Run](AGENTS.md#active-main-run) |
| Find a technical report or an earlier research track | [Documentation index](docs/README.md) |

## Try a CPU test

The rollout storage tests exercise how actors send observations and candidate actions to the learner. They check round trips, document boundaries and corruption handling. A Windows checkout with Python 3.14 can run them from the repository root in an isolated environment.

```powershell
py -3.14 -m venv .venv/docs-check
$python = ".venv/docs-check/Scripts/python.exe"
& $python -m pip install numpy pytest
& $python -m pytest experiments/silent_online/public_ppo/test_rollout_shard.py -q
```

This check needs no game installation, checkpoint or GPU. For broader testing, see the [verification commands](AGENTS.md#verification--test-commands). Several integration suites depend on local binaries and archived inputs.

## What a result means

The long-term goal is to exceed expert human play under comparable conditions. That remains an open research question. The primary measure is the fraction of complete runs won on unseen seeds.

Training mixes fresh runs with practice on difficult encounters and previously seen seeds. To compare playing strength, check which frozen weights, seeds, action rules and search budget were used. The [evaluation guide](docs/evaluation.md) distinguishes repeated diagnostic panels from fresh tests.

## Repository boundaries

- [Online PPO](experiments/silent_online/public_ppo/README.md) contains the training system, evaluation tools and host patches. Reproducing the live setup requires local game files, certified bridge components, native builds and a compatible run directory. [Workstation prerequisites](docs/windows-workstation.md) describe the handoff.
- [The earlier Python package](src/sts2rl/) and [archived research](docs/archive/) cover offline card-choice imitation and early Act 1 experiments. The `sts2rl` command belongs to that track.
- The [agent guide](AGENTS.md) holds the current run configuration and safety rules. Use one GPU job at a time. Follow the documented graceful stop procedure before changing the running system.

STS2ML is independent research software and is unaffiliated with Mega Crit. The [MIT license](LICENSE) covers the project code. Game binaries, raw player datasets and trained checkpoints are outside this checkout.
