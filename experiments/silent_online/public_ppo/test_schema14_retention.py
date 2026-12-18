import json
import os
import zipfile

import pytest

from schema14_retention import prune


@pytest.fixture
def train(tmp_path):
    t = tmp_path / "public-ppo-schema14-v114-main" / "train"
    t.mkdir(parents=True)
    (t / "protocol.json").write_text(json.dumps(dict(schema=14, manifest="test")))
    (t / "latest.json").write_text(json.dumps(dict(version=10005, manifest="test")))
    for v, hours in [(9824, 200), (9990, 200), (9991, 25), (9992, 24.5),
                     (9993, 10), (9994, 9.5), (10002, 1), (10003, .5), (10004, .2), (10005, 0)]:
        path = t / f"v{v}.pt"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("archive/data.pkl", "test")
            archive.writestr("archive/data/0", "test")
        os.utime(path, (1700049600 - hours * 3600,) * 2)
    return t


def test_keep(train):
    report = train / "metrics.jsonl"
    report.write_text("unchanged")
    before = set(train.iterdir())
    expected = [9990, 9991, 9993, 10002]
    assert prune(train, 10005, "test") == expected
    assert set(train.iterdir()) == before
    assert prune(train, 10005, "test", execute=True) == expected
    assert before - set(train.iterdir()) == {train / f"v{v}.pt" for v in expected}
    assert not prune(train, 10005, "test")
    assert report.read_text() == "unchanged"


def test_keep_two_latest_engine_rollback_points(train):
    receipts = train.parent / "engine-recoveries"
    receipts.mkdir()
    for v in (9990, 9991, 9993):
        (receipts / f"v{v}.json").touch()
    assert prune(train, 10005, "test", execute=True) == [9990, 10002]
    assert all((train / f"v{v}.pt").exists() for v in (9991, 9993))


def test_references(train):
    (train / "v9990.pin").touch()
    (train / "v9991.pt.pin").touch()
    os.link(train / "v9993.pt", train / "eval")
    assert prune(train, 10005, "test", execute=True) == [10002]


@pytest.mark.parametrize("file", ["latest.json", "protocol.json", "v10004.pt", "v10006.pt", "latest.tmp"])
def test_fail_closed(train, file):
    (train / file).write_bytes(b"bad")
    before = set(train.iterdir())
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        prune(train, 10005, "test", execute=True)
    assert set(train.iterdir()) == before
