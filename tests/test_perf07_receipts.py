"""Published throughput uses one coherent schedule and survives failed segment tails."""
import json

import pytest

from scripts.perf07_receipts import REQUIRED, ROWS, published, report


def example(main):
    train = main / "train"
    train.mkdir()
    (train/"latest.json").write_text(json.dumps(dict(version=108, manifest="m")))
    (train/"protocol.json").write_text(json.dumps(dict(schema=14, manifest="m")))
    events = [(100, "first"), (103, "discarded"), (103, "retired"), (102, "current")]
    (main / "segments.jsonl").write_text("".join(
        json.dumps(dict(event="start", generation=start, segment=name)) + "\n" for start, name in events))

    def write(start, stop, name, delay):
        with (train / f"metrics-{start}-{name}.jsonl").open("w") as f:
            for v in range(start, stop):
                row = dict(REQUIRED, version=v, behavior_version=v-1, manifest="m",
                           practice_rows=4500, practice_rejected=0, practice_selection=dict(draws=125),
                           decisions=v*ROWS, learner_start=v*10+delay, update_seconds=8,
                           free=dict(ram=6, commit=10, disk=18))
                print(json.dumps(row), file=f)
    write(100, 105, "first", 0)
    write(102, 110, "current", 5)


def test_published_rollback_window(tmp_path):
    example(tmp_path)
    summary = report(published(tmp_path, 100, 107))
    assert summary["decisions"] == 7 * ROWS
    assert summary["segments"] == ["first", "current"]
    assert summary["seconds"] == 75
    assert summary["selection_draws"] == 7 * 125
    assert summary["decisions_per_second"] == round(7 * ROWS / 75, 2)


def test_refuse_unpublished_tail_or_counter_gap(tmp_path):
    example(tmp_path)
    with pytest.raises(ValueError, match="published inputs"):
        published(tmp_path, 102, 108)
    data = published(tmp_path, 100, 107)
    data[2][1]["decisions"] += 1
    with pytest.raises(ValueError, match="Discontinuous"):
        report(data)
