"""Small CPU exercises of the opt-in timer boundaries and unchanged results."""

from contextlib import ExitStack
import json
import os
import pickle
from types import SimpleNamespace as NS
import zlib

import numpy as np
import pytest

from .. import collection_audit as audit
from .. import collection_probe as probe
from .. import overlap_collect as oc
from .. import overlap_profile
from .. import overlap_runner as runner
from .fixtures import commands, fight


def test_resume_excludes_yields_and_subtracts_children(monkeypatch):
    stamp = [0]
    monkeypatch.setattr(probe, "cycle_reader", lambda: lambda: stamp[0])
    monkeypatch.setattr(probe, "now", lambda: stamp[0])
    monkeypatch.setattr(probe, "thread_time_ns", lambda: stamp[0] * 2)
    clock = probe.Exclusive("idle")

    def inner():
        stamp[0] += 3

    def stream():
        stamp[0] += 1
        score = yield "menu"
        clock.wrap(inner, "child")()
        stamp[0] += 2
        yield score

    running = probe.resumed(stream, clock, "worker")()
    assert next(running) == "menu"
    stamp[0] += 100
    assert running.send(42) == 42
    running.close()
    record = clock.finish()
    assert record["self_ns"] == dict(worker=3, child=3, idle=100)
    assert record["self_cpu_ns"] == dict(worker=6, child=6, idle=200)


def test_parent_and_directory_isolation(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        audit.destination(tmp_path, "../live")
    dest = audit.destination(tmp_path, "fresh")
    dest.mkdir()
    with pytest.raises(ValueError):
        audit.destination(tmp_path, "fresh")
    before = runner.LIVE
    monkeypatch.setattr(runner, "update", lambda batch, model: batch.pop((0, 0)))
    with ExitStack() as stack:
        audit.parent_probes(stack, tmp_path)
        assert runner.LIVE == before
        with ExitStack() as blocks:
            shards = oc.Shards(blocks)
            shards.add((0, 0), [1, 2, 3])
            batch = runner.Rollout(0, 3)
            batch.blocks = {
                k: (runner.SharedMemory(n), length, crc)
                for k, (n, length, crc) in shards.descriptors.items()
            }
            assert runner.update(batch, NS(version=4)) == [1, 2, 3]
    measured = json.loads((tmp_path / "coordinator.jsonl").read_bytes())
    assert measured["calls"] == dict(copy=1, loads=1, crc=1, pop_rest=1)
    assert runner.pickle is pickle and "bytes" not in vars(runner)


@pytest.mark.parametrize("mode", ["off", "time", "sample", "alloc"])
def test_profile_preserves_projection_forest_and_sampling(tmp_path, mode, monkeypatch):
    import schema14_collect

    monkeypatch.setenv("S15_PROFILE_STRIDE", "1")
    monkeypatch.setenv("S15_PROFILE_AUDIT", "1")
    monkeypatch.setattr(probe, "MODES", (mode,))
    host = NS(
        _wire=NS(choice=lambda line: line),
        _send=lambda p: None,
        _receive=lambda: None,
        _read=lambda: None,
        _proc=NS(pid=os.getpid()),
    )
    facts = oc.Facts(search=oc.Native(solve=oc.kernels().solve))
    practice = oc.bank_practice()
    lane = NS(env=NS(_host=host), facts=facts, practice=practice.__new__(practice))
    sent = []
    conn = NS(send=sent.append)
    path = tmp_path / "profile-0.jsonl"
    original = oc.project
    state = fight()
    actions = commands(state)
    rng = np.random.default_rng(42)
    ref = np.random.default_rng(42)
    logits = ([0.0], [1.0, -0.5, 0.125])
    expected = [schema14_collect._sample(x, ref) for x in logits]

    def project(dispatch=None):
        cache = oc.FastRows(lambda x: json.dumps(x).encode())
        return oc.project(
            state, actions, calculate=True, facts=facts, cache=cache, on_projected=dispatch
        )

    baseline = project()
    control = oc.ForestBlock([baseline] * 2)
    calls = []
    with ExitStack() as stack:
        selected = overlap_profile.Profile(stack, {0: lane}, conn, path)
        selected.begin()
        queue = oc.ScoreQueue.__new__(oc.ScoreQueue)
        queue.handle, queue.keep = 1, [None, None]
        queue.actor = NS(dll=NS(schema15_submit=lambda *a: None, schema15_wait=lambda *a: None))
        for _ in range(2):
            scores = queue.submit(NS(input=NS(menu=3)))
            assert scores is queue.pending[1]
        queue.wait()
        assert queue.pending is None
        for _ in range(3):
            current = project(lambda: calls.append(1))
        assert oc.menu_state(current) == oc.menu_state(baseline)
        assert all(a is b for a, b in zip(current.bindings, actions, strict=True))
        assert [schema14_collect._sample(x, rng) for x in logits] == expected
        assert rng.bit_generator.state == ref.bit_generator.state
        block = oc.ForestBlock([current] * 2)
        for key in ("refs", "order", "hist", "routes", "scale", "values"):
            np.testing.assert_array_equal(getattr(block, key), getattr(control, key))
        shards = oc.Shards(stack)
        shards.add((0, 0), block)
        assert shards.descriptors[0, 0][2] == zlib.crc32(pickle.dumps(block, protocol=5))
        conn.send("primary")
        conn.send("panel")
        selected.finish(0, 2, 1000)
        assert oc.project is original
    assert sent == ["primary", "panel"] and calls == [1, 1, 1]
    row = json.loads(path.read_bytes())
    if mode == "time":
        assert sum(row["self_ns"].values()) == row["end_ns"] - row["start_ns"]
        assert row["calls"]["sample"] == 2 and row["calls"]["combat_projection"] == 3
        assert row["calls"]["mapping"] == 1 and row["self_ns"]["history"] > 0
        assert row["calls"]["score_wait"] == 2
    if mode == "alloc":
        assert row["allocations"]["combat_projection"] and not probe.tracemalloc.is_tracing()
    if mode == "sample":
        assert len(list(tmp_path.glob("*.prof"))) == 3
