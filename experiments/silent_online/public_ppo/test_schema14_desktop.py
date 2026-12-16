"""Scheduler and public actor checks with no game or GPU."""
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import schema14_workers as workers
from schema14_collect import Prepared
from schema14_env import _launch
from schema14_packed import slice_ext


def test_pre_upload_cache_release_only_uses_inactive_reservations():
    from schema14_training import _release_before_upload
    gib = 2**30
    assert not _release_before_upload(dict(ram=5, commit=8), 4*gib-1)
    assert not _release_before_upload(dict(ram=6, commit=12), 9*gib)
    assert _release_before_upload(dict(ram=9, commit=11.99), 4*gib)
    assert _release_before_upload(dict(ram=6, commit=10.9), 6*gib)
    assert _release_before_upload(dict(ram=5.9, commit=11), 6*gib)
    assert _release_before_upload(dict(ram=9, commit=15), 10*gib)


def test_desktop_releases_owned_pages_every_handoff(monkeypatch):
    import ctypes
    calls = []
    api = SimpleNamespace(EmptyWorkingSet=lambda h: calls.append(h.value))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(psapi=api), raising=False)
    monkeypatch.setattr(workers, "os", SimpleNamespace(name="nt"))
    lanes = {i: SimpleNamespace(env=SimpleNamespace(_host=SimpleNamespace(
        _proc=SimpleNamespace(_handle=h)))) for i, h in enumerate((33, None, 55))}
    for _ in range(2):
        workers._release_idle_pages(lanes)
    assert calls == [33, 55, ctypes.c_void_p(-1).value] * 2


def test_cpu_imports_do_not_load_learner():
    cmd = "import sys, schema14_main, schema14_workers, schema14_save; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-B", "-c", cmd], cwd=Path(__file__).parent, check=True, timeout=30)


def test_host_environment_is_local(tmp_path, monkeypatch):
    monkeypatch.delenv("DOTNET_GCConserveMemory", raising=False)
    _, default = _launch(tmp_path, combat_v2=True)
    _, desktop = _launch(tmp_path, combat_v2=True, desktop=True)
    assert "DOTNET_GCConserveMemory" not in default
    assert desktop == dict(default, DOTNET_GCConserveMemory="9")


@pytest.mark.parametrize("desktop, limit", [(False, 8), (True, 4)])
def test_desktop_limits_only_active_groups(monkeypatch, desktop, limit):
    active, order, peaks = set(), [], []

    class Pipe:
        def send(self, job):
            seq, panel, size = job
            assert (seq, panel, size) == (1, "same-publication", 2)
            assert self not in active
            active.add(self)
            peaks.append(len(active))

        def recv(self):
            active.remove(self)
            return self

    def receive(conn, item, seq, indices, behavior, count, *, flat, timing=None):
        assert conn is item and not flat
        assert (timing is None) == desktop
        order.append(indices[0])
        return [(i, [i, i], dict(lane=i), 1) for i in indices]

    p = SimpleNamespace(run=SimpleNamespace(device=SimpleNamespace(type="cpu")))
    samples = iter(dict(ram=5+i, commit=18-i, disk=32) for i in range(8))
    pool = workers.Workers(p, None, 8, desktop=desktop, guard=lambda: next(samples))
    pool.processes = {Pipe(): (None, tuple(range(i, 24, 8))) for i in range(8)}
    monkeypatch.setattr(workers, "_panel", lambda _: nullcontext("same-publication"))
    monkeypatch.setattr(workers, "_receive", receive)
    monkeypatch.setattr(workers, "wait", lambda pipes, timeout: [pipes[-1]])
    rows, streams, total = pool.collect(object(), 2, None)
    assert pool.collection_min_headroom_gib == dict(ram=5, commit=11, disk=32)
    assert (pool.collection_group_times is None) == desktop
    assert next(samples, None) is None
    assert max(peaks) == limit and not active
    assert sorted(order) == list(range(8))
    assert rows == [i for i in range(24) for _ in range(2)]
    assert streams == {i: {"lane": i} for i in range(24)}
    assert total == 24


def test_native_overlap_preserves_dispatches_at_restores_and_cuts():
    def run(queue):
        log = []

        class FakeLane:
            def __init__(self, number):
                self.number = number

            def pending_collection(self, count, *args, deferred, **kwargs):
                for step in range(count):
                    if self.number == 0 and step in (0, 3, 21):
                        log.append(("restore", step))
                        yield "restore"
                    score = self.number * count + step
                    if deferred:
                        got = yield Prepared(score, score if step % 5 == 0 else None)
                        assert got == score
                    log.append((self.number, step))
                    yield
                yield list(range(count))

            def checkpoint(self):
                return self.number

        behavior = SimpleNamespace(actor=SimpleNamespace(_score_encoded=lambda v: v))
        lanes = {i: FakeLane(i) for i in range(3)}
        result = list(workers._interleaved(lanes, 22, behavior, None, None, queue))
        return log, result

    assert run(workers._NativeQueue()) == run(None)


def test_abort_marks_publication_cancelled_before_unmapping(monkeypatch):
    from contextlib import contextmanager
    pool = workers.Workers(object(), None, 8, desktop=True)
    closed = []

    @contextmanager
    def panel(_):
        try:
            yield "handle"
        finally:
            closed.append(pool.cancel.is_set())

    monkeypatch.setattr(workers, "_panel", panel)
    with pytest.raises(TimeoutError):
        with pool._publishing(None):
            raise TimeoutError("bounded screen")
    assert closed == [True]


def test_cancelled_learner_does_not_wait_on_worker_response(monkeypatch):
    p = SimpleNamespace(run=SimpleNamespace(device=SimpleNamespace(type="cpu")))
    pool = workers.Workers(p, None, 1)
    monkeypatch.setattr(workers, "_panel", lambda _: nullcontext("publication"))
    monkeypatch.setattr(workers, "wait", lambda *args, **kwargs: pytest.fail("waited after cancellation"))

    class Pipe:
        def send(self, job):
            pool.cancel.set()

    pool.processes = {Pipe(): (None, (0,))}
    with pytest.raises(RuntimeError, match="cancelled"):
        pool.collect(object(), 2, None)


def test_slice_bounds_and_counts():
    ext = slice_ext()
    if ext is None:
        pytest.skip("Optional compiled slicer")
    start = np.zeros(2, np.int64)
    count = np.ones(2, np.int32)
    zero = np.zeros(2, np.int32)
    flags = np.zeros(2, np.uint8)
    args = [start, count, count, zero, zero, count, start, count, flags, count, count]
    ext.slice_indices(np.array([1, 0, 1], np.int64), *args)
    for bad in ([], [-1], [2]):
        with pytest.raises(ValueError):
            ext.slice_indices(np.array(bad, np.int64), *args)
    with pytest.raises(ValueError):
        ext.slice_indices(start, *args[:-1], count[:1])
    args[3] = count
    with pytest.raises(ValueError):
        ext.slice_indices(start, *args)
