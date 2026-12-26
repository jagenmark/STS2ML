"""Time the Schema 11 SQLite loader on 2048 synthetic decisions, without training."""

from contextlib import closing
import sqlite3
from statistics import median
from time import perf_counter
import zlib

from schema11_distill import batches
import numpy as np


def populate(db):
    db.execute("""CREATE TABLE decisions (
        id INTEGER PRIMARY KEY, split, board, candidates, offsets, prior, mask, policy,
        value, combat, macro_value
    )""")
    board = zlib.compress(b"board" * 80)
    for i in range(2048):
        n = i % 12 + 1
        db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            i, "train", board, zlib.compress(b"word" * n), np.arange(n + 1, dtype="<i8") * 4,
            bytes(4 * n), bytes([1]) * n, np.full(n, 1 / n, dtype="<f4"), 1., 1, .3,
        ))
    db.commit()


def main(baseline=None):
    """Optionally pass another checkout's batches function for alternating timings."""
    loaders = {"current": batches}
    if baseline is not None:
        loaders = {"baseline": baseline, **loaders}
    with closing(sqlite3.connect(":memory:")) as db:
        populate(db)
        for size in (512, 2048):
            samples = {name: [] for name in loaders}
            for repeat in range(16):
                for name in reversed(loaders) if repeat % 2 else loaders:
                    start = perf_counter()
                    count = sum(len(rows) for rows, *_ in loaders[name](db, "train", size))
                    samples[name].append(1000 * (perf_counter() - start))
                    assert count == 2048
            for name, times in samples.items():
                print(f"{name} batch={size} median={median(times[2:]):.3f} ms/2048 rows (14 runs after warmup)")


if __name__ == "__main__":
    main()
