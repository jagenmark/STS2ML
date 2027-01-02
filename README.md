# STS2ML

STS2ML trains a single policy to play the Silent on Ascension 10 in **Slay the Spire 2**, from the first route choice through the final double boss.

[Schema 16](experiments/silent_online/public_ppo/s16_live/) is the active online PPO training stack (built on [schema16](experiments/silent_online/public_ppo/schema16/) and [schema15](experiments/silent_online/public_ppo/schema15/)). CPU actors choose actions from public game information in a headless C# host, and a PyTorch ROCm learner updates the policy, critic, and trainable public win head on GPU.

We measure strength by complete runs won on unseen seeds. Report practice and replay separately. Compare checkpoints under matched [evaluation conditions](docs/evaluation.md).

## Start here

- [Project status](PROJECT_STATUS.md) covers the live S16 run, decisions, and owners. [AGENTS.md](AGENTS.md) covers coordination and safety.
- Browse the [documentation](docs/README.md), [experiment results](docs/experiments/README.md), [PPO code map](experiments/silent_online/public_ppo/README.md), or [scripts](scripts/README.md).
- Live operations run from Git via [scripts/s16_supervisor.py](scripts/s16_supervisor.py) and [scripts/s16_watchdog.py](scripts/s16_watchdog.py).

## Try a CPU test

Run the Schema 16 live runtime, Schema 15 contract, and rollout storage tests from the repository root on Windows without a game installation, checkpoint, or GPU:

```powershell
.venv/cpu/Scripts/python.exe -m pytest -q
```

Training requires [local game files and native components](docs/windows-workstation.md). The [legacy Python package](src/sts2rl/) covers earlier offline research.

STS2ML is independent of Mega Crit. The [MIT license](LICENSE) covers project code. Game binaries, player datasets, and trained checkpoints are excluded from the repository.
