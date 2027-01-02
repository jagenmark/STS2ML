from contextlib import closing
import sqlite3
import zlib

import numpy as np
import pytest

from numeric import pack
from schema11_distill import batches


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("""CREATE TABLE decisions (
            id INTEGER PRIMARY KEY, split TEXT, board BLOB, candidates BLOB, offsets BLOB,
            prior BLOB, mask BLOB, policy BLOB, value REAL, combat INTEGER, macro_value REAL
        )""")
        for key, width, active in [(31, 1, True), (7, 3, False), (4, 4, True), (2, 2, True)]:
            data, offsets = pack([bytes([key, i]) for i in range(width)])
            prior = np.arange(width, dtype="<f4")
            conn.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                key, "train" if key == 4 else "validation", zlib.compress(bytes([key])),
                zlib.compress(data), offsets.astype("<i8").tobytes(), prior.tobytes(),
                (prior < 2).tobytes(), (prior == 0).astype("<f4").tobytes(),
                key / 2, active, -key if active else None,
            ))
        yield conn


def test_ordered_batches_stream_one_select_and_pad_per_batch(db):
    queries = []
    db.set_trace_callback(queries.append)
    first, last = batches(db, "validation", 2)
    assert len(queries) == 1
    for batch, keys, widths, labels, masks, combat, macro in [
        (first, [2, 7], [2, 3], [[1, 0, 0], [1, 0, 0]], [[1, 1, 0], [1, 1, 0]], [1, 0], [-2, 0]),
        (last, [31], [1], [[1]], [[1]], [1], [-31]),
    ]:
        rows, *arrays = batch
        for (board, docs, prior), key, width in zip(rows, keys, widths, strict=True):
            assert board == bytes([key])
            assert docs == [bytes([key, i]) for i in range(width)]
            np.testing.assert_array_equal(prior, np.arange(width, dtype="<f4"), strict=True)
        expected = [labels, masks, [key / 2 for key in keys], combat, macro]
        for actual, values, dtype in zip(arrays, expected, [np.float32, bool, np.float32, bool, np.float32], strict=True):
            np.testing.assert_array_equal(actual, np.asarray(values, dtype), strict=True)


def test_shuffle_sorts_only_within_each_batch(db):
    result = batches(db, "validation", 2, np.random.default_rng(0))
    assert [[board[0] for board, _, _ in rows] for rows, *_ in result] == [[2, 31], [7]]


def test_empty_split_and_invalid_size(db):
    assert list(batches(db, "missing", 2)) == []
    for size in (0, -1):
        with pytest.raises(ValueError):
            next(batches(db, "validation", size))


def test_ordered_cursor_released_on_close_and_decode_error(db):
    stream = batches(db, "validation", 1)
    next(stream)
    stream.close()
    db.execute("UPDATE decisions SET board = X'00' WHERE id = 7")
    stream = batches(db, "validation", 1)
    next(stream)
    with pytest.raises(zlib.error):
        next(stream)
    db.execute("DROP TABLE decisions")  # An unfinished SELECT would keep the table locked.


def test_large_limit_still_returns_one_ordered_batch(db):
    (batch,) = batches(db, "validation", 2**40)
    assert [board[0] for board, _, _ in batch[0]] == [2, 7, 31]
