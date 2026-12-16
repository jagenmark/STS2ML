import os

import pytest

from checkpoint_retention_preview import preview


@pytest.fixture
def snapshot(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    rows = []
    for v in (21618, 24704, 24832, 24833, 24960, 25088, 25216, 25344, 25472):
        names = ["protocol.json", f"boundary-{v}.json", f"opt-{v}.pt",
                 f"v{v}.npz", f"v{v - 1}.npz"]
        for name in names:
            path = train / name
            path.write_bytes(b"x")
            os.utime(path, (1000000000, 1000000000))
        rows.append(dict(version=v, status="intact", protect=names, optimizer_pinned=True))
    return train, dict(rows=rows, scope="history", latest=25472, issues=[])


def test_shared_weight_and_pins(snapshot):
    train, report = snapshot
    (train.parent / "ema-eval-v24960-copy.json").write_text("{}")
    result = preview(train, report, [25088], 1000030000)
    assert result["review_versions"] == [24832, 25216]
    assert "v24832.npz" not in result["review_files"]  # required at v24833
    assert "v24831.npz" in result["review_files"]
    assert result["logical_bytes"] == 7
    assert len(list(train.glob("boundary-*"))) == 9


def test_age_and_uncertain_inputs(snapshot):
    train, report = snapshot
    assert not preview(train, report, [], 1000000000 + 8 * 3600)["review_files"]
    report["rows"][2]["status"] = "missing"
    report["rows"][4]["optimizer_pinned"] = False
    os.link(train / "opt-25088.pt", train / "other.pt")
    assert preview(train, report, [], 1000030000)["review_versions"] == [25216]


@pytest.mark.parametrize("problem", ["new", "unknown", "invalid", "pin", "partial", "issues"])
def test_refuse(snapshot, problem):
    train, report = snapshot
    if problem == "new":
        (train / "boundary-25473.json").touch()
    elif problem == "unknown":
        report["rows"][2]["protect"].append("other.txt")
    elif problem == "invalid":
        report["rows"][1]["status"] = "invalid"
    elif problem == "partial":
        report["scope"] = "latest"
    elif problem == "issues":
        report["issues"].append("unpublished")
    with pytest.raises(ValueError):
        preview(train, report, [123] if problem == "pin" else [], 1000030000)
