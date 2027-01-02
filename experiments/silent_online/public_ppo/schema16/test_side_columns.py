"""Lossless ragged transfers, including empty routes and negative zero."""

from types import SimpleNamespace

import numpy as np
import pytest

from . import forest, public_codec


@pytest.fixture
def codec():
    module = public_codec.load()
    if module is None:
        pytest.skip("Set both S16_PUBLIC_CODEC pins for the accelerated-path tests")
    return module


def _part(lengths, keys, values):
    return (
        np.array(lengths, np.int32),
        np.array(keys, np.uint16),
        np.array(values, np.float32),
    )


def test_native_ragged_transfer_exact(codec):
    parts = (
        _part([0, 3], [0, 2, 4], [1.5, -0.0, 3.125]),
        _part([], [], []),
        _part([1, 0], [1], [0.0]),
    )
    order = np.array([3, 2, 0, 1], np.int64)
    expected = _part([0, 1, 0, 3], [1, 0, 2, 4], [0.0, 1.5, -0.0, 3.125])
    copied = codec.gather_rows(parts, order)
    assert tuple(map(bytes, copied)) == tuple(map(bytes, expected))
    result = forest.Columns.gather([forest.Columns(*p) for p in parts], order, None)
    result.validate(4, 5)
    assert tuple(map(bytes, vars(result).values())) == tuple(map(bytes, expected))
    dense = np.zeros((4, 10), np.float32)
    dense[1, 6] = 1
    dense[3, [0, 2, 4, 5, 7, 9]] = [1.5, -0.0, 3.125, 1, 1, 1]
    assert codec.dense_rows(*expected, 5) == dense.tobytes()
    empty = _part([], [], [])
    assert codec.dense_rows(*empty, 5) == b""
    assert tuple(map(bytes, codec.gather_rows((empty,), order[:0]))) == (b"",) * 3


def test_native_ragged_transfer_rejects_malformed(codec):
    part = _part([0, 1], [1], [1.0])
    for ids in ([0], [1, 1], [0, -1], [0, 2]):
        assert codec.gather_rows((part,), np.array(ids, np.int64)) is NotImplemented
    for bad in (
        _part([1, 1], [1], [0.0]),
        _part([1, 0], [1, 2], [0.0, 1.0]),
        _part([0, -1], [], []),
        _part([0, 1], [1], []),
        (part[0].astype(np.float32), *part[1:]),
    ):
        assert codec.gather_rows((bad,), np.arange(2, dtype=np.int64)) is NotImplemented
        assert codec.dense_rows(*bad, 5) is NotImplemented
    for keys in ([1, 1], [1, 0], [1, 5]):
        assert codec.dense_rows(*_part([2], keys, [1.0, 2.0]), 5) is NotImplemented


def test_boundaries_include_empty_ranges_and_final_sentinel():
    base = SimpleNamespace(
        macro=np.array([False, True, False, False, True, False]),
        menus=np.array([99, 2, 90, 90, 1, 88]),
    )
    c = forest.Columns(*_part([0, 1], [0], [1]))
    a = forest.Columns(*_part([1, 0, 1], [1, 1], [0, 1]))
    cuts = forest.Merged(base, c, a)._cuts
    assert [cut.tolist() for cut in cuts] == [
        [0, 0, 1, 1, 1, 2, 2], [0, 2, 3], [0, 0, 1], [0, 1, 1, 2],
    ]
    assert all(not cut.flags.writeable for cut in cuts)
    base.menus[1] += 1
    with pytest.raises(ValueError, match="lost alignment"):
        forest.Merged(base, c, a)
