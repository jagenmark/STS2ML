"""Initialization evidence must preserve the identity of each published save."""
from copy import deepcopy

import pytest

from policy_pilot import digest
from resume_probe import aligned_marker, check_files, check_receipt, copy_checked


def sample(migration=True):
    source = dict(version=17, marker="marker", same_runtime=not migration, same_replay_settings=True,
                  optimizer="opt", present=dict(current=True, previous=False),
                  weights=dict(current=dict(version=17), previous=dict(version=16)),
                  cpu_restore=dict(open=22, save_backed=1, replay=2))
    origin = dict(version=17, marker="marker", fingerprint="menus", original_entries=100, retained_entries=100,
                  lanes=24, live=22, save=1, replay=2, choices=33, pending=38, migration=False, cleared_fresh=0)
    target = dict(origin, retained_entries=0, migration=True, cleared_fresh=1) if migration else origin.copy()
    return source, origin, target


@pytest.mark.parametrize("change", ["fingerprint", "original_entries", "retained_entries", "migration",
                                    "marker", "version", "save", "live", "replay", "choices", "lanes", "pending"])
def test_origin_and_target_must_match(change):
    source, origin, target = sample()
    check_receipt(source, target, origin)
    with pytest.raises(ValueError):
        check_receipt(source, target, dict(origin, **{change: "changed"}))


def test_same_host_cannot_reset_seed_history_and_requires_current_file():
    source, _, target = sample(False)
    check_receipt(source, target)
    with pytest.raises(ValueError, match="seed pool"):
        check_receipt(source, dict(target, retained_entries=0))
    with pytest.raises(ValueError):
        check_receipt(dict(source, present={"current": False}), target)


@pytest.mark.parametrize("migrate", [True, False])
def test_aligned_copy_records_source_without_ever_creating_a_previous_file(migrate):
    source, origin, target = sample(migrate)
    old = ["old", "abc"] if migrate else ["same", "abc"]
    protocol = dict(host="new" if migrate else "same", runtime_sha256="abc")
    data = dict(version=17, weights=source["weights"], actors=[dict(lanes=[
        dict(ep=dict(start_digest=1, steps=7)), dict(ep=dict(start_digest=2, replayed=True))])],
        seed_replay_state=dict(version=1, runtime=old, entries=list(range(100))))
    before = deepcopy(data)
    check_receipt(source, target, origin)
    result = aligned_marker(data, source, target, protocol)
    assert data == before
    assert "weights" not in result and result["probe_source"]["weights"] == data["weights"]
    assert result["optimizer_sha256"] == source["optimizer"]
    assert result["protocol_snapshot"] == protocol
    assert len(result["seed_replay_state"]["entries"]) == (0 if migrate else 100)
    assert result["actors"][0]["lanes"][0]["ep"].get("start_digest") == (None if migrate else 1)
    assert result["actors"][0]["lanes"][1] == data["actors"][0]["lanes"][1]
    with pytest.raises(ValueError, match="source identity"):
        aligned_marker(dict(data, version=18), source, target, protocol)
    with pytest.raises(ValueError, match="source identity"):
        aligned_marker(dict(data, optimizer_sha256="bad"), source, target, protocol)
    with pytest.raises(ValueError, match="rehearsal"):
        aligned_marker(data, source, dict(target, cleared_fresh=7), protocol)


def test_detect_any_write_to_the_temporary_folder(tmp_path):
    source, folder = tmp_path/"original", tmp_path/"work"
    folder.mkdir()
    source.write_bytes(b"checkpoint")
    hashes = {source.name: digest(source)}
    copy = copy_checked(source, folder, digest(source))
    check_files(folder, hashes)
    with pytest.raises(FileExistsError):
        copy_checked(source, folder, digest(source))
    bad = folder/"extra"
    bad.write_text("extra")
    with pytest.raises(ValueError):
        check_files(folder, hashes)
    bad.unlink()
    copy.write_bytes(b"different")
    with pytest.raises(ValueError):
        check_files(folder, hashes)
    assert source.read_bytes() == b"checkpoint"
