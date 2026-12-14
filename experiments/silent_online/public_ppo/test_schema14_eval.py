"""Recovery tests without a live checkpoint, game engine or GPU."""
import pytest
import schema14_eval as ev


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
