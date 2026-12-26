"""Reproduce the published CROSS-01 contrasts from the archived paired outcomes."""

import csv

import numpy as np

import schema15_crossover_report as report


def check_totals(w, indices):
    actual = report._bootstrap_totals(w, indices)
    for arm in report.ARMS:
        expected = w[arm][indices].sum(axis=1, dtype=np.int16)
        np.testing.assert_array_equal(actual[arm], expected, strict=True)


def test_all_byte_totals_across_chunks():
    # Draw seed 1 from zero to 192 times, including a partial final chunk.
    indices = np.tile(np.arange(192) < np.arange(193)[:, None], (6, 1)).astype(np.int16)
    wins = np.zeros(192, dtype=np.int8)
    wins[1] = 1
    w = {arm: wins for arm in report.ARMS}
    assert report._pack_wins(w) is not None
    check_totals(w, indices)
    w["0R"] = 1 - wins
    check_totals(w, indices)


def test_unusual_arm_uses_original_signed_sum():
    indices = np.zeros((2, 192), dtype=np.int16)
    indices[1] = 1
    w = {arm: np.ones(192, dtype=np.int8) for arm in report.ARMS}
    for values in (np.full(192, -1, dtype=np.int8), np.full(192, 2, dtype=np.int8),
                   np.ones(192, dtype=np.int16), np.ones(193, dtype=np.int8)):
        w["0R"] = values
        assert report._pack_wins(w) is None
        check_totals(w, indices)


def test_published_contrasts():
    def read(name):
        with (report.DEST / f"{name}.csv").open(newline="", encoding="utf8") as stream:
            return list(csv.DictReader(stream))

    rows = read("outcomes")
    w = {k: np.array([int(r[k]) for r in rows], dtype=np.int8) for k in report.ARMS}
    pairs, effects = report.contrasts(w)
    for name, actual in (("paired", pairs), ("effects", effects)):
        assert [{k: str(v) for k, v in r.items()} for r in actual] == read(name)
