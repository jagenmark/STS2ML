"""Exact packed-input parity and scratch bounds for PERF-11."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import schema14_packed as packed
from test_schema14_aux_integration import _flatten, _rows, _run
from test_schema14_training import assert_identical


@pytest.fixture(autouse=True)
def isolate_rng():
    with torch.random.fork_rng(devices=[]):
        yield


def _old_indices(starts, counts, total, arange):
    segments = torch.repeat_interleave(arange[:len(counts)], counts, output_size=total)
    return starts[segments] + (arange[:total] - (counts.cumsum(0) - counts)[segments])


@pytest.mark.parametrize("sizes", [[0], [0, 3, 0, 5, 1], [1, 1], [10000, 0, 11]])
def test_segment_offsets(sizes):
    counts = torch.tensor(sizes)
    starts = torch.arange(len(sizes)).flip(0) * (2**32 + 1)
    total = sum(sizes)
    buf = torch.arange(total + len(sizes))
    expected = _old_indices(starts, counts, total, buf)
    actual = packed._segment_gather_idx(starts, counts, total, buf)
    assert_identical(actual, expected)
    actual.zero_()
    assert_identical(buf, torch.arange(len(buf)))


def test_id_scratch_reuse():
    pool = packed._GpuPool("cpu")
    previous = []
    for n in (0, 2, 8, 25, 16, 5):
        src = torch.from_numpy(np.resize(np.array([65535, 0, 32768, 42], dtype=np.uint16), n))
        dest = torch.full((n + 1,), -1, dtype=torch.int32)
        pool._upload_ids(dest[:n], src, chunk=8)
        previous.append((dest, src))
        assert dest[-1] == -1
    assert pool.bufs["staging_u16"].nbytes == 16
    for dest, src in previous:
        assert torch.equal(dest[:-1], src.int())


@pytest.mark.parametrize("compiled", [False, True])
def test_exact_packed_updates(monkeypatch, compiled):
    if not compiled:
        monkeypatch.setattr(packed, "slice_ext", lambda: None)
    elif packed.slice_ext() is None:
        pytest.skip("Source-matched slicer unavailable")
    original = packed._GpuPool.upload

    def old_upload(self, name, arr, dtype):
        return original(self, name, arr, torch.int64 if name == "refs" else dtype)

    def simulate():
        run = _run(micro=1, aux234=True)
        reports = []
        for _ in range(2):
            rows, labels = _rows(run.behavior_version)
            reports.append(run.update(_flatten(rows, run.learner.vocab), aux_targets=labels))
        return reports, run.checkpoint()

    with monkeypatch.context() as legacy:
        legacy.setattr(packed, "_segment_gather_idx", _old_indices)
        legacy.setattr(packed._GpuPool, "upload", old_upload)
        expected = simulate()
    assert_identical(simulate(), expected)
