"""Scheduling and failure checks for optional PIMC process lanes, without an engine."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import Pipe
from threading import Event
from types import SimpleNamespace

import pytest

from pimc_process_lanes import ProcessLanes, _merge_choices, _receive, validate
from pimc_v2 import Budget


@dataclass
class Root:
    digest: str
    row: object


def test_process_lanes_require_compatible_inference_and_horizon():
    original = Budget()
    validate(original, 1)
    budget = replace(original, lanes=3, batch_size=1)
    validate(budget, 2)
    validate(budget, 3)
    for count in (0, -1, 4):
        with pytest.raises(ValueError, match="number of lanes"):
            validate(budget, count)
    for bad in (original, replace(budget, stream_lanes=False), replace(budget, beam_depth=1)):
        with pytest.raises(ValueError, match="batch size"):
            validate(bad, 2)


def test_merge_keeps_public_choices_and_rejects_conflicts():
    shared = {(0, "obs"): (1, {(1, "next"): (4, {})})}
    _merge_choices(shared, {(0, "obs"): (1, {(1, "other"): (5, {})})})
    assert shared[(0, "obs")][1] == {(1, "next"): (4, {}), (1, "other"): (5, {})}
    with pytest.raises(ValueError, match="disagreed"):
        _merge_choices(shared, {(0, "obs"): (1, {(1, "next"): (3, {})})})


def empty_group(pipes):
    group = ProcessLanes.__new__(ProcessLanes)
    group.pipes = pipes
    group.processes = []
    return group


def test_rollouts_keep_world_order_and_reload_each_root_even_if_digest_matches():
    parents, children = zip(Pipe(), Pipe(), strict=True)
    group = empty_group(list(parents))
    root = Root("first", lambda: None)  # A non-pickleable, unused feature row.
    budget = replace(Budget(), lanes=2, batch_size=1)
    profile = SimpleNamespace(samples=defaultdict(list))
    ready = Event()

    def lane(pipe):
        received = []
        try:
            while True:
                incoming, job, horizon, prefix, trace = pipe.recv()
                if incoming is not None:
                    assert incoming.row is None
                    received.append(incoming.digest)
                if job[0] == 0:
                    assert ready.wait(5)
                trace.append(job)
                prefix[(job[0], "s")] = (2, {})
                pipe.send(("score", (job[0] * 100 + job[1], prefix, {"moves": [1]}, trace)))
                if job[0] == 1:
                    ready.set()
        except EOFError:
            return received
        finally:
            pipe.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        workers = [executor.submit(lane, pipe) for pipe in children]
        try:
            for _ in range(2):
                loaded, shared, traces = set(), {}, {}
                batch = [(0, 3), (1, 3), (2, 3), (0, 4)]
                args = (root, batch, budget, profile, shared, loaded, traces)
                for _ in range(2):
                    assert group.evaluate(*args) == [3, 103, 203, 4]
                assert traces == {job: [job, job] for job in batch}
                assert len(loaded) == 2
                assert len(shared) == 3
        finally:
            group.close()
        assert all(w.result() == ["first", "first"] for w in workers)
    assert profile.samples["moves"] == [1] * 16


@pytest.mark.parametrize("kind,error", [("error", RuntimeError), ("timeout", TimeoutError)])
def test_bad_result_closes_all_pipes_before_next_search(kind, error):
    parents, children = zip(Pipe(), Pipe(), strict=True)
    group = empty_group(list(parents))
    try:
        children[0].send((kind, "failed"))
        args = (Root("root", None), [(0, 1), (2, 1)], Budget(), None, {}, set(), None)
        with pytest.raises(error, match="failed"):
            group.evaluate(*args)
        assert all(pipe.closed for pipe in parents)
        with pytest.raises(RuntimeError, match="closed"):
            group.evaluate(*args)
    finally:
        group.close()
        for pipe in children:
            pipe.close()


def test_dead_connection_is_not_a_valid_score():
    left, right = Pipe()
    right.close()
    with left, pytest.raises(RuntimeError, match="closed"):
        _receive(left, "score")
