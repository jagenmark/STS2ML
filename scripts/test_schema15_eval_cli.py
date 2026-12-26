"""Evaluation CLI checks without checkpoints, hosts or games."""

import importlib
import os
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "name, option, invalid, error",
    [
        ("eval_milestone", "--ckpt", [], "--ckpt, --out, --label"),
        ("scratch_eval", "--skip-full-eval", ["--version", "x"], "invalid int value"),
        ("kick_eval", "--no-entropy", ["255", "--no-entropy"], "KICK-02 only evaluates v256"),
        ("full_eval", "{raw,ema5m,ema}", ["--version", "1", "--weight-key", "x"], "invalid choice"),
    ],
)
def test_cli_without_site_packages(name, option, invalid, error):
    script = Path(__file__).with_name(f"schema15_{name}.py")
    command = [sys.executable, "-S", str(script)]
    help_result = subprocess.run([*command, "--help"], capture_output=True, text=True)
    assert help_result.returncode == 0 and not help_result.stderr
    assert f"usage: {script.name}" in help_result.stdout and option in help_result.stdout

    failure = subprocess.run([*command, *invalid], capture_output=True, text=True)
    assert failure.returncode == 2 and not failure.stdout
    assert f"{script.name}: error:" in failure.stderr and error in failure.stderr


@pytest.mark.parametrize(
    "name, worker",
    [
        ("eval_milestone", "_eval_seed"),
        ("scratch_eval", "init"),
        ("kick_eval", "play"),
        ("full_eval", "play"),
    ],
)
def test_import_and_spawn_ignore_parent_arguments(monkeypatch, name, worker):
    monkeypatch.setattr(sys, "argv", ["parent", "--help"])
    module = importlib.import_module(f"schema15_{name}")
    assert callable(getattr(module, worker))

    monkeypatch.setattr(sys, "path", sys.path.copy())
    limits = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    for key in limits:
        monkeypatch.setenv(key, "2")
    spawned = runpy.run_path(module.__file__, run_name="__mp_main__")
    assert callable(spawned[worker])
    if name == "full_eval":
        assert all(os.environ[key] == "1" for key in limits)


def test_imported_milestone_main_parses_each_call(monkeypatch):
    import schema15_eval_milestone as milestone

    evaluate = Mock()
    monkeypatch.setattr(milestone, "_evaluate", evaluate)
    for label in ("first", "second"):
        argv = ["milestone", "--ckpt", "model", "--out", "summary", "--label", label]
        monkeypatch.setattr(sys, "argv", argv)
        milestone.main()
        assert vars(evaluate.call_args.args[0]) == dict(
            ckpt=Path("model"), out=Path("summary"), label=label, workers=6
        )
