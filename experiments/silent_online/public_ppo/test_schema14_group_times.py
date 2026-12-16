"""Injected parent pipe and mapping replies. No host, actor, learner or device."""
from contextlib import nullcontext
from itertools import count
from types import SimpleNamespace
import zlib

import pytest

import schema14_workers as worker


def simulate(monkeypatch, waits, *, slots=8, desktop=False, bad=None):
    calls, connections = [], {}
    clock = count(1000, 100)
    monkeypatch.setattr(worker, "time", SimpleNamespace(
        monotonic=lambda: 0., perf_counter_ns=lambda: next(clock)))

    class Pipe:
        def __init__(self, group):
            self.group = group

        def send(self, job):
            if type(job) is int:
                calls.append(("ack", self.group, job))
            else:
                self.seq, panel, size = job
                assert (panel, size) == ("panel", 2)
                calls.append(("dispatch", self.group))

        def recv(self):
            calls.append(("read", self.group))
            if bad == "response":
                return "worker fault"
            return self.seq, str(self.group), (1, 1, 1), zlib.crc32(b"abc") ^ int(bad == "crc")

    class Block:
        def __init__(self, name):
            self.group = int(name)
            self.size = 3
            self.buf = memoryview(b"abc")
            calls.append(("map", self.group))

        def close(self):
            calls.append(("close", self.group))
            self.buf.release()

    def decode(view, i, version, manifest, *, verify_crc):
        assert version == 43 and manifest == "m" and not verify_crc
        assert bytes(view) == b"abc"[i//8:i//8+1]
        calls.append(("decode", i))
        if bad == "decode":
            raise ValueError("decode fault")
        return [i, i], dict(last_version=version, lane=i)

    order = iter(waits)

    def ready(pipes, *, timeout):
        batch = next(order)
        assert timeout == .5
        calls.append(("wait", tuple(c.group for c in pipes)))
        assert all(connections[i] in pipes for i in batch)
        return [connections[i] for i in batch]

    for i in range(8):
        connections[i] = Pipe(i)
    p = SimpleNamespace(run=SimpleNamespace(device=SimpleNamespace(type="cuda")))
    pool = worker.Workers(p, None, 8, desktop=desktop, guard=lambda: dict(ram=9, commit=13, disk=28))
    pool.active_groups = slots
    pool.processes = {c: (None, tuple(range(i, 24, 8))) for i, c in connections.items()}
    monkeypatch.setattr(worker, "_panel", lambda _: nullcontext("panel"))
    monkeypatch.setattr(worker, "SharedMemory", Block)
    monkeypatch.setattr(worker, "FlatBatch", tuple)
    monkeypatch.setattr(worker, "decode_flat", decode)
    monkeypatch.setattr(worker, "wait", ready)
    return pool, calls


def collect(pool, calls):
    return pool.collect(SimpleNamespace(version=43, manifest="m"), 2,
                        lambda i: calls.append(("lane", i)))


@pytest.mark.parametrize("waits", [
    [(g,) for g in reversed(range(8))],
    [(7, 0, 6), (), (1, 2), (5, 4, 3)],
    [(), tuple(reversed(range(8)))],
    [(4, 3), (6, 5), (1, 0), (2,), (), (), (7,)],
])
def test_parent_keeps_ready_order_and_same_observation_for_ties(monkeypatch, waits):
    pool, calls = simulate(monkeypatch, waits)
    rows, streams, total = collect(pool, calls)
    assert rows == tuple([i, i] for i in range(24))
    assert {i: s["lane"] for i, s in streams.items()} == {i: i for i in range(24)}
    assert total == 24
    trace = pool.collection_group_times
    assert trace["sequence"] == 1 and trace["slots"] == 8
    assert trace["wait_calls"] == len(waits) and trace["wait_ns"] == len(waits)*100
    assert len(trace["responses"]) == 8
    replies = iter(trace["responses"])
    pending = list(range(8))
    expected = [("dispatch", g) for g in pending]
    previous = trace["start_ns"]
    for number, group in enumerate(waits, 1):
        expected.append(("wait", tuple(pending)))
        common = set()
        for g in group:
            pending.remove(g)
            indices = list(range(g, 24, 8))
            expected.extend([("read", g), ("map", g), ("ack", g, 1)])
            expected.extend(("decode", j) for j in indices)
            expected.append(("close", g))
            expected.extend(("lane", j) for j in indices)
            r = next(replies)
            assert r["group"] == g and r["wait_call"] == number and r["waited_ns"] == number*100
            assert trace["start_ns"] < r["send_start_ns"] < r["send_end_ns"] < r["wait_start_ns"]
            assert r["ready_ns"] - r["wait_start_ns"] == 100
            common.add(r["ready_ns"])
            assert (max(previous, r["ready_ns"]) < r["read_start_ns"] < r["read_end_ns"]
                    < r["decode_start_ns"] < r["decode_end_ns"] < r["processed_ns"] < trace["end_ns"])
            previous = r["processed_ns"]
        assert len(common) == bool(group)
    assert calls == expected


def test_reduced_window_dispatches_in_each_freed_slot_and_replaces_receipt(monkeypatch):
    waits = [(3, 0), (5,), (1, 2), (6, 4, 7)]
    pool, calls = simulate(monkeypatch, waits + [tuple(range(8))], slots=4)
    collect(pool, calls)
    first = pool.collection_group_times
    assert first["slots"] == 4
    assert [c for c in calls if c[0] == "wait"] == [
        ("wait", (0, 1, 2, 3)), ("wait", (1, 2, 4, 5)),
        ("wait", (1, 2, 4, 6)), ("wait", (4, 6, 7))]
    assert calls.index(("lane", 19)) < calls.index(("dispatch", 4)) < calls.index(("read", 0))
    pool.active_groups = 8
    collect(pool, calls)
    assert pool.collection_group_times["slots"] == 8 and pool.collection_group_times["sequence"] == 2
    assert first["slots"] == 4 and first["sequence"] == 1 and first["wait_calls"] == 4


@pytest.mark.parametrize("fault,reason", [("response", "worker fault"), ("crc", "Corrupt actor shard"),
                                           ("decode", "decode fault")])
def test_failure_cancels_without_timing_or_masking_errors(monkeypatch, fault, reason):
    pool, calls = simulate(monkeypatch, [(0,)], bad=fault)
    pool.collection_group_times = {"sequence": 0}
    with pytest.raises((RuntimeError, ValueError), match=reason):
        collect(pool, calls)
    assert pool.cancel.is_set() and pool.collection_group_times is None
    assert (("ack", 0, 1) in calls) == (fault == "decode")


def test_no_extra_clocks_during_desktop_collection(monkeypatch):
    pool, calls = simulate(monkeypatch, [tuple(range(4)), tuple(range(4, 8))], desktop=True, slots=4)
    monkeypatch.setattr(worker.time, "perf_counter_ns", lambda: pytest.fail("timed desktop"))
    collect(pool, calls)
    assert pool.collection_group_times is None
