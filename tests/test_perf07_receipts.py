"""Published throughput uses one coherent schedule and survives failed segment tails."""
import json

import pytest

from scripts.archive.perf_legacy.perf07_receipts import REQUIRED, ROWS, published, report, terminals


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


def test_runtime_change_requires_separate_windows(tmp_path):
    example(tmp_path)
    data = published(tmp_path, 100, 107)
    for i, (_, row, _) in enumerate(data):
        row.update(collection_seconds=10+i, learner_cache_releases=int(i == 1),
                   gpu_reserved_bytes=10, mode="full", actor_backend="native",
                   native_overlap=False, active_groups=8)
    assert report(data)["mean_collection_seconds"] == 13
    assert report(data)["cache_releases"] == 1
    data[-1][1]["group_cache"] = True
    with pytest.raises(ValueError, match="Mixed"):
        report(data)


def test_gpu_requires_desktop_and_complete_counters(tmp_path):
    example(tmp_path)
    data = published(tmp_path, 100, 107)
    for _, row, _ in data:
        row.update(collection_seconds=25., learner_cache_releases=0, gpu_reserved_bytes=10,
                   mode="full", actor_backend="gpu", native_overlap=False, active_groups=8,
                   group_cache=True, public_device=dict(batches=4, requests=6, menus=12,
                                                       actions=100, service_seconds=.5))
    with pytest.raises(ValueError, match="deployment"):
        report(data)
    for _, row, _ in data:
        row.update(mode="desktop", active_groups=4)
    assert report(data)["public_device"]["menus"] == 84
    data[2][1]["public_device"]["requests"] = 20
    with pytest.raises(ValueError, match="counters"):
        report(data)
    data[2][1]["public_device"] = None
    with pytest.raises(ValueError, match="deployment"):
        report(data)


def test_terminal_journal_excludes_discarded_tail_and_right_endpoint(tmp_path):
    example(tmp_path)
    data = published(tmp_path, 100, 107)
    for _, row, _ in data:
        row.update(terminal=3, practice_episodes=2, practice_wins=1, step_limits=0)

    def write(start, stop, sid):
        path = tmp_path / "train" / f"episodes-{start}-{sid}.jsonl"
        with path.open("w") as file:
            for v in range(start, stop):
                print(json.dumps(dict(version=v, lane=1, offset=0, steps=29,
                                      trajectory=v, step_limit=False)), file=file)

    write(100, 105, "first")
    write(102, 110, "current")
    result = terminals(tmp_path, data)
    assert result["terminal_reports"] == 21 and result["fresh_receipts"] == 7
    assert result["practice_episodes"] == 14 and result["fresh_lanes"] == 1
    write(102, 106, "current")
    with pytest.raises(ValueError, match="Unmatched"):
        terminals(tmp_path, data)
