"""CLI startup and dispatch without launching workers."""

from contextlib import nullcontext
from inspect import signature
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest


CLI = ["-m", "schema15.s15_main"]


@pytest.mark.parametrize(
    "args, code, message",
    [
        (["-c", "from schema15.s15_main import exclusive"], 0, ""),
        ([*CLI, "--help"], 0, "--init-from-student"),
        ([*CLI, "--arm", "9"], 2, "invalid choice"),
        ([*CLI, "--arm", "0"], 2, "Expected an isolated run name"),
    ],
)
def test_cli_without_site_packages(args, code, message):
    result = subprocess.run(
        [sys.executable, "-E", "-S", *args],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == code, result.stderr
    if message:
        assert message in (result.stderr if code else result.stdout)


def test_isolated_dispatch(monkeypatch):
    from .. import overlap_runner, s15_main, watch

    # Scratch-capable runners also receive explicit legacy defaults.
    legacy = {"shuffle_chunk": 512, "effective_rows": 8192, "practice_lanes": 6}
    parameters = signature(overlap_runner.run).parameters
    if legacy.keys().isdisjoint(parameters):
        legacy = {}
    else:
        assert legacy.keys() <= parameters.keys()

    run, qualify, gate = Mock(), Mock(), Mock()
    monkeypatch.setattr(s15_main.os, "environ", s15_main.os.environ.copy())
    monkeypatch.setattr(s15_main, "exclusive", nullcontext)
    monkeypatch.setattr(overlap_runner, "restart_gate", gate)
    monkeypatch.setattr(overlap_runner, "run", run)
    monkeypatch.setattr(watch, "qualify", qualify)
    argv = ["schema15.s15_main", "--name", "sample", "--resume", "--micro", "256"]
    monkeypatch.setattr(sys, "argv", [*argv, "--qualify"])
    s15_main.main()
    qualify.assert_called_once_with("sample", 256, True)
    gate.assert_not_called()
    run.assert_not_called()

    monkeypatch.setattr(sys, "argv", [*argv, "--arm", "3"])
    s15_main.main()
    gate.assert_called_once_with()
    run.assert_called_once_with(
        overlap_runner.ROOT / "sample",
        None,
        256,
        34,
        True,
        preflight=gate.return_value,
        optimizer="adam",
        normuon_lr=5e-5,
        temperature=1.0,
        init_from_student=None,
        live=False,
        **legacy,
    )
