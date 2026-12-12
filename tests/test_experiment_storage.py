"""Metadata-only tests. No fixture files, junctions or hard links are created."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from scripts import experiment_storage as storage


HERE = Path(__file__).absolute().parent
ROOTS = {"output": HERE, "temp": HERE.parent / "scripts"}
LIMITS = dict(output=100, fallback=200, temp=50, engine=150)
MARGIN = 20


def fake_files(monkeypatch, files):
    def paths(root, counts, exclude, pattern):
        return (p for p in files if p.parent == root)

    monkeypatch.setattr(storage, "walk", paths)
    monkeypatch.setattr(storage, "metadata", files.__getitem__)


def test_real_file_metadata():
    path = Path(__file__)
    data = storage.metadata(path)
    assert data == storage.metadata(path)
    assert data.logical == path.stat().st_size
    assert data.allocated > 0 and data.links >= 1
    counts = storage.inventory({"single": path.absolute()})[0]["total"]
    assert counts["allocated"] == data.allocated and counts["files"] == 1


def test_links_across_roots_compression_and_same_index_on_another_volume(monkeypatch):
    shared = storage.File((1, 7), 10000, 4096, 2, True)
    other = storage.File((2, 7), 10000, 12288, 3, False)
    fake_files(monkeypatch, {HERE / "a": shared, ROOTS["temp"] / "b": shared, HERE / "c": other})
    snap, _ = storage.inventory(ROOTS)
    assert snap["total"] == dict(paths=3, files=2, logical=30000, unique_logical=20000,
                                 allocated=16384, compressed=1, linked_paths=3, skipped_reparse=0,
                                 outside_link_bytes=12288, within_scope_bytes=4096)
    assert snap["roots"]["temp"]["allocated"] == 0
    assert snap["roots"]["temp"]["logical"] == 10000


def test_changing_link_is_inconclusive(monkeypatch):
    fake_files(monkeypatch, {HERE / "a": storage.File((1, 7), 10, 4, 2, True),
                             HERE / "b": storage.File((1, 7), 20, 8, 2, True)})
    with pytest.raises(ValueError, match="Changed link"):
        storage.inventory(ROOTS)


def entry(path, mode=stat.S_IFDIR, attributes=0):
    item = SimpleNamespace(st_mode=mode, st_file_attributes=attributes, st_dev=1)
    return SimpleNamespace(name=path.name, path=str(path), stat=lambda follow_symlinks: item)


def test_skip_junctions_symlinks_and_nested_temp(monkeypatch):
    entries = [entry(HERE / "junction", attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT),
               entry(HERE / "symlink", stat.S_IFLNK), entry(HERE / "tmp"),
               entry(HERE / "engine.log", stat.S_IFREG)]
    monkeypatch.setattr(storage.os, "scandir", lambda p: nullcontext({HERE: entries}[p]))
    counts = Counter()
    assert list(storage.walk(HERE, counts, HERE / "tmp")) == [HERE / "engine.log"]
    assert counts["skipped_reparse"] == 2


def test_reject_junction_in_ancestor(monkeypatch):
    real = storage.os.lstat
    junction = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
    monkeypatch.setattr(storage.os, "lstat", lambda p: junction if p == HERE else real(p))
    with pytest.raises(ValueError, match="reparse"):
        storage.checked_path(HERE / "planned", planned=True)


def test_ambient_temp_filter_does_not_visit_unrelated_trees(monkeypatch):
    actor = HERE / "tmp12a_b345"
    lane = actor / "game-2-1"
    helper = HERE / "sts2-encounter-host-abcdef12"
    entries = {HERE: [entry(HERE / "private"), entry(actor), entry(helper)],
               actor: [entry(lane), entry(actor / "game-unrelated")],
               lane: [entry(lane / "engine.log", stat.S_IFREG), entry(lane / "other", stat.S_IFREG)],
               helper: [entry(helper / "host.dll", stat.S_IFREG)]}
    monkeypatch.setattr(storage.os, "scandir", lambda p: nullcontext(entries[p]))
    monkeypatch.setattr(storage.os, "lstat", lambda p: entry(p).stat(False))
    logs, helpers = [list(storage.walk(HERE, Counter(), pattern=p))
                     for p in storage.TEMP_PATTERNS.values()]
    assert logs == [lane / "engine.log"]
    assert helpers == [helper / "host.dll"]


def test_in_progress_and_renamed_shards_and_other_pools(monkeypatch):
    files = [("output", "g000-actor03.tmp.npz"), ("output", "g001-actor01.npz"),
             ("output", "v003.tmp.npz"), ("temp", "engine.log"), ("temp", "host.dll")]
    fake_files(monkeypatch, {ROOTS[root] / name: storage.File((1, i), 20, 8, 1, False)
                             for i, (root, name) in enumerate(files)})
    snap, volumes = storage.inventory(ROOTS, planned=True)
    report = storage.budget(snap, volumes, LIMITS, MARGIN)
    assert report["used"] == dict(output=8, fallback=16, engine=8, temp=8)
    assert snap["kinds"]["weights"]["allocated"] == 8
    assert sum(report["used"].values()) == snap["total"]["allocated"]


def test_engine_on_wrong_volume_is_not_silently_charged_to_temp(monkeypatch):
    fake_files(monkeypatch, {HERE / "engine.log": storage.File((1, 1), 20, 8, 1, False)})
    with pytest.raises(ValueError, match="location"):
        storage.inventory(ROOTS, planned=True)


def snapshot(output=0, engine=0):
    return dict(total=Counter(allocated=output + engine),
                roots=dict(output=Counter(allocated=output), temp=Counter(allocated=engine, engine=engine)))


@pytest.mark.parametrize("difference,passes", [(0, True), (-1, False)])
def test_one_reserve_at_exact_limit_and_one_byte_short(monkeypatch, difference, passes):
    volumes = {name: (1, path) for name, path in ROOTS.items()}
    # Free space already reflects 20 bytes of output and 40 of temporary logs.
    required = storage.RESERVE + MARGIN + sum(LIMITS.values()) - 60
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=required + difference))
    report = storage.budget(snapshot(20, 40), volumes, LIMITS, MARGIN)
    assert len(report["volumes"]) == 1
    assert report["volumes"][0]["headroom"] == difference
    assert (not report["warnings"]) == passes


def test_tight_temp_volume_cannot_borrow_from_output(monkeypatch):
    volumes = dict(output=(1, HERE), temp=(2, ROOTS["temp"]))
    free = {HERE: 100 * storage.GIB, ROOTS["temp"]: storage.RESERVE + MARGIN + 199}
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda path: SimpleNamespace(free=free[path]))
    report = storage.budget(snapshot(), volumes, LIMITS, MARGIN)
    assert [v["remaining"] for v in report["volumes"]] == [300, 200]
    assert report["warnings"] == ["Insufficient space for temp"]


def test_watch_preserves_sampled_peak_after_logs_disappear(monkeypatch):
    volumes = {name: (1, path) for name, path in ROOTS.items()}
    frames = iter([snapshot(10), snapshot(15, 120), snapshot(20)])
    monkeypatch.setattr(storage, "inventory", lambda *a, **k: (next(frames), volumes))
    monkeypatch.setattr(storage.time, "sleep", lambda _: None)
    rows = list(storage.sample(ROOTS, LIMITS, MARGIN, 3, 10))
    assert [r["delta"] for r in rows] == [0, 125, 10]
    assert "engine at or above 80%" in rows[1]["warnings"]
    assert rows[-1]["sampled_peak"] == 135 and rows[-1]["pool_peaks"]["engine"] == 120


def test_rename_retries_a_complete_scan_and_repeated_error_fails(monkeypatch):
    results = iter([False, True, False, False])

    def scan(*args, **kwargs):
        if not next(results):
            raise FileNotFoundError("renamed")
        return snapshot(50), {k: (1, p) for k, p in ROOTS.items()}

    monkeypatch.setattr(storage, "inventory", scan)
    assert next(storage.sample(ROOTS, LIMITS, MARGIN, 1, 10))["allocated"] == 50
    with pytest.raises(FileNotFoundError):
        next(storage.sample(ROOTS, LIMITS, MARGIN, 1, 10))


def test_overrun_never_offsets_other_pools_and_links_raise_warnings():
    snap = snapshot(200)
    snap["total"].update(skipped_reparse=1, outside_link_bytes=50)
    report = storage.budget(snap, {k: (1, p) for k, p in ROOTS.items()}, LIMITS, MARGIN)
    assert report["volumes"][0]["remaining"] == 400
    assert "output over budget" in report["warnings"]
    assert any("Reparse" in w for w in report["warnings"])
    assert any("shared" in w for w in report["warnings"])


def metrics(shared):
    return dict(actor_seconds=[1, 2], shared_shards=shared, shard_bytes=200, shard_raw_bytes=900)


def test_known_and_mixed_disk_traffic_are_separate_from_peak():
    report = storage.audit_shards(map(metrics, [2, 0, 1, 2]))
    assert report == dict(updates=4, shards=8, disk_shards=3, disk_payload_lower=200,
                          disk_payload_upper=400, max_batch=200, max_raw_batch=900,
                          two_payload_batches=400, two_raw_batches=1800)


@pytest.mark.parametrize("rows", [[], [metrics(-1)], [metrics(3)], [metrics(True)],
                                  [dict(metrics(1), shard_bytes=-2)]])
def test_incomplete_or_impossible_counters_fail(rows):
    with pytest.raises(ValueError):
        storage.audit_shards(rows)


@pytest.mark.parametrize("bad", ["-0.01", "inf", "nan"])
def test_invalid_budget(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        storage.gib(bad)


def test_planned_job_is_not_created_and_preflight_exits_nonzero(monkeypatch, capsys):
    root = HERE / "absent-storage-test"
    assert not root.exists()
    args = ["budget", str(root), "--temp", str(root / "tmp"), "--margin-gib", "0.5",
            "--temp-gib", "0", "--engine-gib", "1", "--output-gib", "1", "--fallback-gib", "1"]
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda p: SimpleNamespace(free=storage.RESERVE))
    assert storage.main(args) == 1
    assert json.loads(capsys.readouterr().out)["volumes"][0]["required_free"] == 13.5 * storage.GIB
    assert not root.exists()


def test_missing_or_overlapping_scope_cannot_pass():
    for roots in [[HERE, HERE / "child"], [HERE / "absent-storage-test"]]:
        with pytest.raises(SystemExit) as exc:
            storage.main(["inventory", *map(str, roots)])
        assert exc.value.code == 2
