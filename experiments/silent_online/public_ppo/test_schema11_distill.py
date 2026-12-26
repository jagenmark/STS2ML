import sqlite3
import zlib

from schema11_distill import batches
import numpy as np
import pytest


@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("""CREATE TABLE decisions (
            id INTEGER PRIMARY KEY, split, board, candidates, offsets, prior, mask, policy,
            value, combat, macro_value
        )""")
        for i in range(1, 8):
            connection.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                i, "train", zlib.compress(bytes([i])), zlib.compress(b"x" * i),
                np.arange(i + 1, dtype="<i8"), np.arange(i, dtype="<f4"),
                bytes(j % 2 for j in range(i)), np.full(i, 1 / i, dtype="<f4"),
                i, i % 2, i / 2 if i % 2 else None,
            ))
        yield connection
    finally:
        connection.close()


@pytest.mark.parametrize("size", [1, 3, 2**40])
def test_shuffled_batches_match_padded_rows(db, size):
    ids = np.arange(1, 8)
    np.random.default_rng(42).shuffle(ids)
    chunks = [sorted(ids[start:start + size]) for start in range(0, len(ids), size)]
    for chunk, batch in zip(chunks, batches(db, "train", size, np.random.default_rng(42)), strict=True):
        rows, labels, masks, values, combat, macro = batch
        width = max(chunk)
        for i, (board, docs, prior) in zip(chunk, rows, strict=True):
            assert board == bytes([i]) and docs == [b"x"] * i
            np.testing.assert_array_equal(prior, np.arange(i, dtype="<f4"), strict=True)
        expected = [np.pad(np.full(i, 1 / i, dtype="<f4"), (0, width - i)) for i in chunk]
        legal = [np.pad(np.arange(i) % 2 == 1, (0, width - i)) for i in chunk]
        np.testing.assert_array_equal(labels, np.asarray(expected), strict=True)
        np.testing.assert_array_equal(masks, np.asarray(legal), strict=True)
        np.testing.assert_array_equal(values, np.asarray(chunk, np.float32), strict=True)
        np.testing.assert_array_equal(combat, np.asarray(chunk) % 2 == 1, strict=True)
        secondary = [i / 2 if i % 2 else 0 for i in chunk]
        np.testing.assert_array_equal(macro, np.asarray(secondary, np.float32), strict=True)


def test_short_targets_are_padded_independently(db):
    db.execute("UPDATE decisions SET policy=?, mask=? WHERE id=2", (np.array([.5], "<f4"), b""))
    _, labels, masks, *_ = next(batches(db, "train", 2))
    np.testing.assert_array_equal(labels[1], [.5, 0])
    np.testing.assert_array_equal(masks[1], [False, False])


@pytest.mark.parametrize("width,policy,mask", [
    (1, bytes(8), b"x"), (1, bytes(4), b"xx"), (1, bytes(3), b"x"),
    (0, bytes(4), b""), (0, b"", b"x"),
])
def test_invalid_targets(db, width, policy, mask):
    db.execute("UPDATE decisions SET prior=?, policy=?, mask=? WHERE id=1", (bytes(4 * width), policy, mask))
    with pytest.raises(ValueError):
        next(batches(db, "train", 1))


def test_empty_split_and_unavailable_database(db):
    assert list(batches(db, "validation", 3)) == []
    db.execute("DROP TABLE decisions")
    with pytest.raises(sqlite3.OperationalError):
        next(batches(db, "train", 3))
    db.close()
    with pytest.raises(sqlite3.ProgrammingError):
        next(batches(db, "train", 3))
