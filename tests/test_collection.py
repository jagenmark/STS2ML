from copy import deepcopy
from datetime import datetime, timezone
from email.utils import format_datetime
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from sts2rl import collection
from sts2rl.collection import (
    CollectionStopped, PacedRequests, collect_all_replays, collection_lock, retry_delay,
)
from sts2rl.adapters.spire_codex import RateLimitedError


class Clock:
    now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Direct:
    def call(self, label, operation):
        return operation()


def row(run_id, version="v0.111.0"):
    return {"run_hash": run_id, "character": "SILENT", "ascension": 10,
            "build_id": version, "submitted_at": "2026-01-01T00:00:00"}


def page(*rows):
    return {"runs": list(rows), "total": 1, "total_pages": 1, "total_is_lower_bound": True}


def download(run_id, destination, **kwargs):
    Path(destination).write_bytes(run_id.encode())
    return {"sha256": hashlib.sha256(run_id.encode()).hexdigest(), "bytes": len(run_id)}


def test_all_pages_short_pages_dedup_cache_and_reconciliation(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "a.jsonl.gz").write_bytes(b"a")
    sequence = [page(row("a")), page(row("a"), row("b")), page(),
                page(row("a"), row("c")), page(row("b")), page(),
                page(row("a"), row("b"), row("c")), page()]
    with patch("sts2rl.collection.list_replays", side_effect=sequence) as listing, \
            patch("sts2rl.collection.download_replay", side_effect=download) as fetch:
        report = collect_all_replays(tmp_path / "raw", cache_folders=[cache], requests=Direct())
    assert listing.call_count == 8  # Ignores lower-bound total_pages=1 and short pages.
    assert [call.args[0] for call in fetch.call_args_list] == ["b", "c"]
    assert report["discovery_complete"]
    assert report["discovered"] == 3
    assert report["counts"] == {"reused": 1, "downloaded": 2}


def test_resume_download_failure_retains_pending_hashes(tmp_path):
    def first(run_id, dest, **kw):
        if run_id == "b":
            raise TimeoutError()
        return download(run_id, dest)
    with patch("sts2rl.collection.list_replays", return_value=page(row("a"), row("b"))), \
            patch("sts2rl.collection.download_replay", side_effect=first):
        with pytest.raises(TimeoutError):
            collect_all_replays(tmp_path / "raw", requests=Direct())
    with patch("sts2rl.collection.list_replays", side_effect=[page(row("a"), row("b")), page()]), \
            patch("sts2rl.collection.download_replay", side_effect=download) as fetch:
        report = collect_all_replays(tmp_path / "raw", requests=Direct())
    assert report["discovery_complete"]
    assert [call.args[0] for call in fetch.call_args_list] == ["b"]


def test_cross_patch_discovery_is_explicit_and_cutoff_is_fixed(tmp_path):
    future = row("future") | {"submitted_at": "2099-01-01T00:00:00Z"}
    rows = page(row("old", "v0.other"), future)
    with patch("sts2rl.collection.list_replays", side_effect=[rows, page(), rows, page()]), \
            patch("sts2rl.collection.download_replay", side_effect=download):
        report = collect_all_replays(tmp_path / "all", game_version=None, requests=Direct())
    assert set(report["records"]) == {"old"}
    with patch("sts2rl.collection.list_replays", return_value=rows):
        with pytest.raises(ValueError, match="another game version"):
            collect_all_replays(tmp_path / "target", requests=Direct())


def test_deleted_replay_remains_explicitly_unavailable(tmp_path):
    with patch("sts2rl.collection.list_replays", side_effect=[page(row("gone")), page(), page(row("gone")), page()]), \
            patch("sts2rl.collection.download_replay", side_effect=HTTPError("url", 404, "gone", {}, None)):
        report = collect_all_replays(tmp_path / "raw", requests=Direct())
    assert report["counts"] == {"unavailable": 1}
    assert not list((tmp_path / "raw").glob("*.jsonl.gz"))


def test_repeated_page_cannot_falsely_complete(tmp_path):
    with patch("sts2rl.collection.list_replays", return_value=page(row("a"))), \
            patch("sts2rl.collection.download_replay", side_effect=download):
        with pytest.raises(ValueError, match="repeated a listing page"):
            collect_all_replays(tmp_path / "raw", requests=Direct())


def test_fresh_discovery_persists_each_download_before_malformed_page(tmp_path, monkeypatch):
    writes = []
    original = collection._write

    def save(path, data):
        original(path, data)
        writes.append((data.get("status", path.name), data.get("last_run_id")))

    monkeypatch.setattr(collection, "_write", save)
    pages = [page(row("a"), row("b")), {"runs": None}]
    with patch.object(collection, "list_replays", side_effect=pages), \
            patch.object(collection, "download_replay", side_effect=download), \
            pytest.raises(ValueError, match="Missing replay listing rows"):
        collect_all_replays(tmp_path, requests=Direct())
    assert writes == [
        ("listing", None), ("pass-1-page-1.json", None), ("downloading", None),
        ("downloading", "a"), ("downloading", "b"), ("listing", "b"),
        ("pass-1-page-2.json", None), ("collection_failed", "b"),
    ]


def test_pacing_transient_retry_and_long_retry_after():
    clock, calls, events = Clock(), [], []
    requests = PacedRequests(lambda *a, **kw: events.append(kw), lambda: False,
                             clock=clock.time, sleep=clock.sleep, wall_clock=clock.time)
    errors = iter([RateLimitedError("600"), TimeoutError(), None])

    def attempt():
        calls.append(clock.time())
        error = next(errors)
        if error:
            raise error
        return "done"
    assert requests.call("test", attempt) == "done"
    assert calls == [0, 600, 630]
    requests.call("next", lambda: calls.append(clock.time()))
    assert calls[-1] >= 634.1
    assert events[0]["wait_seconds"] == 600


def test_retry_after_http_date_and_permanent_failures():
    timestamp = 1_800_000_000
    date = format_datetime(datetime.fromtimestamp(timestamp + 900, timezone.utc), usegmt=True)
    assert retry_delay(RateLimitedError(date), 0, timestamp) == 900
    assert retry_delay(HTTPError("url", 503, "temporary", {}, None), 0, timestamp) == 15
    assert retry_delay(HTTPError("url", 401, "auth", {}, None), 0, timestamp) is None
    assert retry_delay(ValueError("invalid data"), 0, timestamp) is None


def test_stop_is_responsive_during_backoff():
    clock = Clock()
    requests = PacedRequests(lambda *a, **kw: None, lambda: clock.now >= 3,
                             clock=clock.time, sleep=clock.sleep)
    with pytest.raises(CollectionStopped):
        requests.call("test", lambda: (_ for _ in ()).throw(RateLimitedError("600")))
    assert clock.now == 3


def test_lock_releases_and_refuses_concurrent_writer(tmp_path):
    with collection_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another collector"):
            with collection_lock(tmp_path):
                pytest.fail("Lock admitted a second writer")
    with collection_lock(tmp_path):
        pass


def test_modified_cache_fails_checksum_validation(tmp_path):
    rows = page(row("a"))
    with patch("sts2rl.collection.list_replays", side_effect=[rows, page(), deepcopy(rows), page()]), \
            patch("sts2rl.collection.download_replay", side_effect=download):
        collect_all_replays(tmp_path / "raw", requests=Direct())
    (tmp_path / "raw/a.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum changed"):
        collect_all_replays(tmp_path / "raw", requests=Direct())


def retained(folder, size):
    records = {}
    for i in range(1, size + 1):
        key = str(i)
        path = folder / f"{key}.jsonl.gz"
        records[key] = dict(download(key, path), path=str(path.resolve()),
                            status="downloaded", listing=row(key))
    manifest = dict(target=dict(character="SILENT", ascension=10, game_version=collection.GAME_VERSION),
                    cutoff_utc="2026-02-01T00:00:00Z", records=records, counts={"stale": 42})
    collection._write(folder / "collection.json", manifest)
    return manifest


def test_resume_saves_boundaries_and_repairs_but_reports_every_check(tmp_path, monkeypatch):
    manifest = retained(tmp_path, 130)
    records = manifest["records"]
    records["3"]["path"] = "stale"
    records["4"]["bytes"] = True  # Compares equal to 1, but needs repair.
    records["5"]["status"] = "pending"
    del records["6"]["sha256"]
    collection._write(tmp_path / "collection.json", manifest)
    cache = tmp_path / "cache"
    cache.mkdir()
    (tmp_path / "7.jsonl.gz").rename(cache / "7.jsonl.gz")
    (tmp_path / "8.jsonl.gz").unlink()
    writes, events = [], []
    original = collection._write

    def save(path, data):
        original(path, data)
        if data.get("status") == "resuming":
            writes.append(data["last_run_id"])

    def progress(stage, **details):
        if stage == "resuming":
            events.append(details["last_run_id"])
            reused = int(len(events) >= 5) + int(len(events) >= 7)
            assert details["counts"].get("reused", 0) == reused
            assert sum(details["counts"].values()) == 130
            details["counts"].clear()

    monkeypatch.setattr(collection, "_write", save)
    with patch.object(collection, "list_replays", return_value=page()), \
            patch.object(collection, "download_replay", side_effect=download) as fetch, \
            patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
        result = collect_all_replays(tmp_path, requests=Direct(), progress=progress, cache_folders=[cache])
    assert digest.call_count == 129
    assert events == list(records)
    assert writes == ["1", "3", "4", "5", "6", "7", "8", "64", "128", "130"]
    assert [call.args[0] for call in fetch.call_args_list] == ["8"]
    assert result == json.loads((tmp_path / "collection.json").read_text(encoding="utf-8"))
    assert result["counts"] == {"downloaded": 128, "reused": 2}


@pytest.mark.parametrize("failure", ["checksum", "malformed", "timeout", "stop"])
def test_resume_failure_flushes_latest_progress_and_can_restart(tmp_path, failure):
    manifest = retained(tmp_path, 4)
    path = tmp_path / "collection.json"
    replay = tmp_path / "3.jsonl.gz"
    if failure == "checksum":
        replay.write_bytes(b"x")
    elif failure == "malformed":
        manifest["records"]["3"]["sha256"] = ["invalid"]
        collection._write(path, manifest)
    else:
        replay.unlink()
    clock, retries = Clock(), []
    requests = PacedRequests(lambda stage, **kw: retries.append(stage),
                             lambda: failure == "stop" and clock.now >= 1,
                             attempts=2, clock=clock.time, sleep=clock.sleep)
    expected = {"timeout": TimeoutError, "stop": CollectionStopped}.get(failure, ValueError)
    with patch.object(collection, "list_replays", return_value=page()) as listing, \
            patch.object(collection, "download_replay", side_effect=[ConnectionResetError(), TimeoutError()]):
        with pytest.raises(expected):
            collect_all_replays(tmp_path, requests=requests)
        listing.assert_not_called()
    failed = json.loads(path.read_text(encoding="utf-8"))
    assert failed["last_run_id"] == "2"
    assert failed["status"] == ("stopped" if failure == "stop" else "collection_failed")
    assert failed["records"] == manifest["records"]
    assert not failed["discovery_complete"]
    assert retries == (["retrying"] if failure in ("stop", "timeout") else [])
    if failure in ("checksum", "malformed"):
        assert "checksum changed" in failed["error"]
        return
    with patch.object(collection, "list_replays", return_value=page()), \
            patch.object(collection, "download_replay", side_effect=download) as fetch:
        result = collect_all_replays(tmp_path, requests=Direct())
    assert [call.args[0] for call in fetch.call_args_list] == ["3"]
    assert result["discovery_complete"]
