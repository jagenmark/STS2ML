"""Tiny temporary publications, no training or real model access."""

import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

import checkpoint_inventory as audit
from checkpoint_files import check_boundary, publication_metadata
from pipeline_state import ACTORS, sha


PROTOCOL = dict(schema=13, host="a" * 64, runtime_sha256="b" * 64)


@pytest.fixture
def train(tmp_path, monkeypatch):
    folder = tmp_path / "train"
    folder.mkdir()
    (folder / "protocol.json").write_text(json.dumps(PROTOCOL))
    monkeypatch.setattr(audit.shutil, "disk_usage", lambda _: SimpleNamespace(free=audit.RESERVE * 2))
    return folder


def optimizer(path, state=b"moments"):
    with ZipFile(path, "w") as archive:
        archive.writestr("store/data.pkl", b"never deserialize")
        archive.writestr("store/version", b"3")
        archive.writestr("store/data/0", state)


def publish(train, v, *, lagged=True, legacy=False):
    optimizer(train / f"opt-{v}.pt")
    data = dict(version=v, marks=[0, v], actors=[dict(lanes=[None, None], ordinal=[0, 0])] * ACTORS,
                seed_replay_state=dict(version=1, entries=[], runtime=[PROTOCOL["host"], PROTOCOL["runtime_sha256"]]))
    pins = {}
    for role, n in (("current", v), ("previous", v - 1)):
        if role == "previous" and not lagged:
            break
        path = train / f"v{n:03d}.npz"
        if not path.exists():
            np.savez(path, schema=13, ema_steps=n, value=n, ema__value=n)
        pins[role] = dict(version=n, sha256=sha(path))
    if lagged:
        data["weights"] = pins
    if not legacy:
        data.update(publication_metadata(train, v))
    marker = train / f"boundary-{v}.json"
    marker.write_text(json.dumps(data))
    return marker


def test_history_protects_lagged_dependencies_beyond_newest_two(train):
    publish(train, 9, legacy=True)
    publish(train, 17)
    publish(train, 18)
    (train.parent / "ema-eval-v9.json").write_text("{}")
    before = {p.name: sha(p) for p in train.iterdir()}
    result = audit.inventory(train)
    assert audit.ready(result)
    assert result["rows"][0]["protect"] == ["protocol.json", "v009.npz", "opt-9.pt", "v008.npz", "boundary-9.json"]
    assert "v017.npz" in result["rows"][1]["protect"] and "v017.npz" in result["rows"][2]["protect"]
    assert {p.name: sha(p) for p in train.iterdir()} == before
    # A previous EMA point can be broken while the current pair is still sound.
    (train / "v008.npz").unlink()
    history = audit.inventory(train)
    assert history["counts"] == {"missing": 1, "intact": 2}
    assert history["rows"][0]["missing"] == ["v008.npz"]
    assert history["rows"][0]["missing_sha256"] == {"v008.npz": before["v008.npz"]}
    assert not audit.ready(history)
    assert audit.ready(audit.inventory(train, latest=18))
    with pytest.raises(ValueError, match="Expected latest"):
        audit.inventory(train, latest=17)


@pytest.mark.parametrize("filename", ["v008.npz", "v009.npz", "opt-9.pt"])
def test_missing_or_damaged_dependency(train, filename):
    publish(train, 9)
    path = train / filename
    path.write_bytes(b"damaged")
    assert audit.inventory(train)["counts"] == {"invalid": 1}
    path.unlink()
    assert audit.inventory(train)["counts"] == {"missing": 1}


@pytest.mark.parametrize("filename", ["v008.npz", "v009.npz", "opt-9.pt"])
def test_wrong_bytes_in_valid_container(train, filename):
    publish(train, 9)
    path = train / filename
    if path.suffix == ".pt":
        optimizer(path, b"different")
    else:
        np.savez(path, schema=13, ema_steps=43, value=43, ema__value=43)
    assert audit.inventory(train)["counts"] == {"invalid": 1}
    with pytest.raises(ValueError, match="SHA"):
        check_boundary(train, 9)


def test_legacy_optimizer_crc_and_synchronous_boundary(train):
    publish(train, 9, lagged=False, legacy=True)
    assert audit.inventory(train)["counts"] == {"invalid": 1}
    result = audit.inventory(train, lagged=False)
    assert result["counts"] == {"review": 1} and not audit.ready(result)
    assert "v008.npz" not in result["rows"][0]["protect"]
    path = train / "opt-9.pt"
    path.write_bytes(path.read_bytes().replace(b"moments", b"damaged"))
    assert audit.inventory(train, lagged=False)["counts"] == {"invalid": 1}


def test_missing_marker_or_ambiguous_pin(train):
    publish(train, 9)
    marker = publish(train, 17)
    data = audit.read(marker)
    data["weights"]["previous"]["version"] = 9
    marker.write_text(json.dumps(data))
    assert not audit.ready(audit.inventory(train))
    marker.write_text('{"version":17,"version":17}')
    assert "Duplicate" in audit.inventory(train)["rows"][1]["error"]
    marker.unlink()
    assert not audit.ready(audit.inventory(train))
    (train / "boundary-x.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        audit.inventory(train)


def test_orphan_eval_and_reserve(train, monkeypatch):
    publish(train, 17)
    (train.parent / "ema-eval-v9.json").write_text("{}")
    assert not audit.ready(audit.inventory(train))
    size = audit.inventory(train, latest=17)["rows"][0]["bytes"]
    monkeypatch.setattr(audit.shutil, "disk_usage", lambda _: SimpleNamespace(free=audit.RESERVE + 2 * size))
    assert audit.ready(audit.inventory(train, latest=17, budget_checkpoints=2))
    assert not audit.ready(audit.inventory(train, latest=17, budget_checkpoints=3))


def test_protocol_change_requires_review_and_does_not_publish_copy(train):
    from ppo_long import copy_boundary

    publish(train, 9)
    (train / "protocol.json").write_text(json.dumps(dict(PROTOCOL, commit_smith=True)))
    assert audit.inventory(train)["counts"] == {"migration": 1}
    destination = train.parent / "copy"
    with pytest.raises(ValueError, match="migration"):
        copy_boundary(train, destination, 9)
    assert not destination.exists()
    (train / "protocol.json").write_text(json.dumps(dict(PROTOCOL, host="c" * 64)))
    assert audit.inventory(train)["rows"][0]["runtime_match"] is False


def test_damaged_staged_copy_never_published(train, monkeypatch):
    from ppo_long import copy_boundary

    publish(train, 9, legacy=True)
    copy = audit.shutil.copyfile

    def damage(source, target):
        copy(source, target)
        if source.suffix == ".pt":
            target.write_bytes(b"wrong")

    monkeypatch.setattr(audit.shutil, "copyfile", damage)
    destination = train.parent / "copy"
    with pytest.raises(ValueError, match="Staged copy"):
        copy_boundary(train, destination, 9)
    assert not destination.exists()
    assert audit.ready(audit.inventory(train))


def test_archived_predecessor_does_not_make_main_resumable(train):
    from ppo_long import copy_boundary

    publish(train, 9)
    backup = train.parent / "historical"
    copy_boundary(train, backup, 9)
    (train / "v008.npz").unlink()
    (train / "protocol.json").write_text(json.dumps(dict(PROTOCOL, host="c" * 64)))
    result = audit.inventory(train, archives=[backup])
    assert not audit.ready(result)
    row = result["rows"][0]
    assert row["status"] == "missing" and row["runtime_match"] is False
    assert row["archives"][0]["same_boundary_files"]
    (backup / "v008.npz").write_bytes(b"wrong")
    assert not audit.inventory(train, archives=[backup])["rows"][0]["archives"][0]["previous_matches"]
    assert not (train / "v008.npz").exists()


def test_withdrawal_backup_rejects_shared_files(train):
    from ppo_long import archive_prior_boundary

    publish(train, 9)
    backup = archive_prior_boundary(train, 9)
    path = backup / "v008.npz"
    path.unlink()
    path.hardlink_to(train / path.name)
    with pytest.raises(ValueError, match="backup"):
        archive_prior_boundary(train, 9)


def test_bad_publication_marker_not_hidden_by_missing_file(train):
    marker = publish(train, 9)
    (train / "v008.npz").unlink()
    marker.write_text(json.dumps(dict(audit.read(marker), marks=[0, 8])))
    assert audit.inventory(train)["counts"] == {"invalid": 1}
