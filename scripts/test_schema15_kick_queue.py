"""Deterministic scheduling checks without processes, hosts or model inference."""

from concurrent.futures import Future
import json

import pytest

import schema15_kick_eval as ev


class Pool:
    def __init__(self):
        self.jobs = []

    def submit(self, fn, job):
        assert fn is ev.play
        future = Future()
        self.jobs.append((future, job))
        return future


def panel(root, count):
    tasks = [("block1", root / f"{i}.json", (f"seed{i}", i, "ema")) for i in range(count)]
    return tasks, {"block1": {"ema": [None] * count}}


def test_slow_first_game_does_not_block_persistence(tmp_path, monkeypatch):
    pool = Pool()
    tasks, games = panel(tmp_path, 5)

    def complete(pending, return_when):
        assert return_when == ev.FIRST_COMPLETED
        assert len(pending) <= 2
        if len(pool.jobs) == 3:
            assert json.loads(tasks[1][1].read_bytes()) == {"seed": "seed1"}
            assert not tasks[0][1].exists()
        future = list(pending)[-1]
        future.set_result({"seed": pending[future][2][0]})
        return {future}, set(pending) - {future}

    monkeypatch.setattr(ev, "wait", complete)
    ev.collect(pool, tasks, games, 128, tmp_path, 2)
    assert [r["seed"] for r in games["block1"]["ema"]] == [f"seed{i}" for i in range(5)]
    assert [job for _, job in pool.jobs] == [task[2] for task in tasks]


@pytest.mark.parametrize("reason", ["error", "stop", "wrong_seed"])
def test_failure_limits_discarded_work(tmp_path, monkeypatch, reason):
    pool = Pool()
    tasks, games = panel(tmp_path, 100)

    def fail(pending, return_when):
        future = next(iter(pending))
        if reason == "error":
            future.set_exception(TimeoutError())
        elif reason == "stop":
            (tmp_path / "STOP").touch()
            future.set_result({"seed": "seed0"})
        else:
            future.set_result({"seed": "other"})
        return {future}, set(pending) - {future}

    monkeypatch.setattr(ev, "wait", fail)
    with pytest.raises(dict(error=TimeoutError, stop=InterruptedError, wrong_seed=ValueError)[reason]):
        ev.collect(pool, tasks, games, 128, tmp_path, 12)
    assert len(pool.jobs) == 12
    assert all(f.cancelled() for f, _ in pool.jobs[1:])
    assert tasks[0][1].exists() == (reason == "stop")
