"""Reproduce the published CROSS-01 contrasts from the archived paired outcomes."""

import csv

import numpy as np

import schema15_crossover_report as report


def test_published_contrasts():
    def read(name):
        with (report.DEST / f"{name}.csv").open(newline="", encoding="utf8") as stream:
            return list(csv.DictReader(stream))

    rows = read("outcomes")
    w = {k: np.array([int(r[k]) for r in rows], dtype=np.int8) for k in report.ARMS}
    pairs, effects = report.contrasts(w)
    for name, actual in (("paired", pairs), ("effects", effects)):
        assert [{k: str(v) for k, v in r.items()} for r in actual] == read(name)
