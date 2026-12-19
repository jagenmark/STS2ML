"""Recovery tests without a live checkpoint, game engine or GPU."""
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import schema14_eval as ev


@pytest.fixture
def calibrate():
    # Load the shared reporter without importing the Torch evaluation stack.
    root = Path(__file__).resolve().parents[3]
    return run_path(str(root / "artifacts/public-ppo-schema10-v114-main/ema-eval/telemetry.py"))["value_calibration"]


def test_win_calibration_with_saturated_floors(calibrate):
    results = [
        (dict(seed=i, status="terminal", floor=49, a1=True, a2=True, win=i >= 15),
         SimpleNamespace(calibration_values=dict(act1_mid=i, act2_start=-i)))
        for i in reversed(range(40))
    ]
    summary = calibrate(results)
    mid = summary["act1_mid"]
    assert mid["spearman_rho"] is None
    assert mid["win_auc"] == mid["win_rank_biserial"] == 1
    assert [b["win_pct"] for b in mid["buckets"]] == [0, 50, 100, 100]
    assert summary["act2_start"]["win_auc"] == 0
    assert summary["act2_start"]["win_rank_biserial"] == -1


def test_win_auc_ties_and_single_class(calibrate):
    results = [
        (dict(seed=i, status=status, floor=49, a1=True, a2=True, win=win),
         SimpleNamespace(calibration_values=dict(act1_mid=value, **({"act2_start": value} if win else {}))))
        for i, (value, win, status) in enumerate([
            (1, False, "terminal"), (2, True, "terminal"), (2, False, "terminal"),
            (3, True, "terminal"), (4, False, "step_limit"), (float("nan"), False, "terminal"),
        ])
    ]
    summary = calibrate(results)
    assert summary["act1_mid"]["win_auc"] == 3.5 / 4
    assert summary["act1_mid"]["win_rank_biserial"] == 0.75
    assert summary["act2_start"]["win_auc"] is None
    assert summary["act2_start"]["win_rank_biserial"] is None
    assert [b["win_pct"] for b in summary["act2_start"]["buckets"]] == [100, 100]


def test_pending_survives_training_rotation(tmp_path):
    source = tmp_path / "v32.pt"
    source.write_bytes(b"frozen")
    pending = tmp_path / "pending"
    pinned = ev.pending_checkpoint(tmp_path, pending, 32)
    source.unlink()
    assert ev.pending_checkpoint(tmp_path, pending, 64) == pinned
    assert pinned.read_bytes() == b"frozen"
    with pytest.raises(ValueError):
        ev.pending_checkpoint(tmp_path, pending, 16)


def test_separate_games_and_authenticated_resume(tmp_path):
    calls = []
    def play():
        calls.append(True)
        return len(calls), {"route": [1, 2]}
    def run(mode, i=0):
        return ev.game_result(tmp_path, b"test", 16, mode, i, play)
    assert run("sampled") == run("sampled") == (1, {"route": [1, 2]})
    assert run("greedy")[0] == 2
    assert run("sampled", 1)[0] == 3
    path = tmp_path / "v16-greedy-0.trace"
    path.write_bytes((tmp_path / "v16-sampled-0.trace").read_bytes())
    with pytest.raises(ValueError, match="signature"):
        run("greedy")
    assert len(calls) == 3


def test_incomplete_game_replayed(tmp_path):
    def interrupted():
        raise ev.Headroom()
    with pytest.raises(ev.Headroom):
        ev.game_result(tmp_path, b"test", 16, "sampled", 0, interrupted)
    assert not list(tmp_path.iterdir())


def test_retry_only_on_pressure(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "OUT", tmp_path / "run")
    ev.OUT.mkdir()
    (tmp_path / "s14-cpu.lock").touch()
    free = dict(ram=5, commit=9, disk=16)
    monkeypatch.setattr(ev, "guard", lambda: free)
    ev.budget()
    free["ram"] = 4.98
    with pytest.raises(ev.Headroom):
        ev.budget()
    (ev.OUT / "STOP").touch()
    with pytest.raises(RuntimeError, match="paused"):
        ev.budget()
