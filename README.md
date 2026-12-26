# STS2ML

STS2ML trains a single policy to play the Silent on Ascension 10 in **Slay the Spire 2**, from the first route choice through the final double boss.

[Schema 15](experiments/silent_online/public_ppo/schema15/) uses online PPO. CPU actors choose actions from public game information in a headless C# host. A PyTorch learner updates the policy on a GPU.

We measure strength by complete runs won on unseen seeds. Report practice and replay separately. Compare checkpoints under matched [evaluation conditions](docs/evaluation.md).

## Start here

- [Project status](PROJECT_STATUS.md) covers decisions and owners. [AGENTS.md](AGENTS.md) covers coordination and safety.
- Browse the [documentation](docs/README.md), [experiment results](docs/experiments/README.md) or [training code](experiments/silent_online/public_ppo/README.md).

## Try a CPU test

Run the Schema 15 contract and rollout storage tests from the repository root on Windows without a game installation, checkpoint or GPU.

```powershell
py -3.14 -m venv .venv/docs-check
$python = ".venv/docs-check/Scripts/python.exe"
& $python -m pip install numpy pytest
& $python -m pytest experiments/silent_online/public_ppo/schema15/tests/test_contract.py experiments/silent_online/public_ppo/test_rollout_shard.py -q
```

Training requires [local game files and native components](docs/windows-workstation.md). The [legacy Python package](src/sts2rl/) covers earlier offline research.

STS2ML is independent of Mega Crit. The [MIT license](LICENSE) covers project code. Game binaries, player datasets and trained checkpoints are excluded from the repository.
