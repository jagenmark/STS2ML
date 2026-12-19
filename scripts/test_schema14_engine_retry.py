import json
import time
import zipfile

import pytest

from schema14_engine_retry import MANIFEST, classify, reserve

TAG = "20261218-063935"
HAND = "RuntimeError: Invalid card index 7, hand has 6 cards"
TIMEOUT = ("RuntimeError: Combat turn timed out before reaching the next decision. "
           "The run has not been marked as a defeat; see stderr for engine diagnostics. "
           "[combat_turn_timeout {'round': 4, 'player_phase': 'End', 'combat_in_progress': True, "
           "'action_executor_running': False, 'hp': 62}]")


def trace(error):
    block = ("  in pending_collection\n  in _dispatch\n  in _receive\n" + error +
             "\ncard_index=7 card='CARD.X'\nlane=4 trajectory=922541 step=27 mode=practice action=play_card index=6\n")
    return block + "RuntimeError: Traceback (most recent call last):\n" + block


@pytest.mark.parametrize("error,kind", [(HAND, "hand-index"), (TIMEOUT, "turn-timeout")])
def test_exact_live_error(error, kind):
    text = trace(error)
    assert classify(text) == kind
    assert not classify(text.replace("play_card", "end_turn"))
    assert not classify(text.replace("_dispatch", "restore"))
    assert not classify(text + "ValueError: divergent replay")
    assert not classify("RuntimeError: sync timeout\n" + text)
    assert not classify(trace("TimeoutError: unknown"))


@pytest.fixture
def base(tmp_path):
    root = tmp_path / "run"
    train = root / "train"
    train.mkdir(parents=True)
    (train / "latest.json").write_text(json.dumps(dict(version=24192, manifest=MANIFEST)))
    (train / "protocol.json").write_text(json.dumps(dict(schema=14, manifest=MANIFEST)))
    (root / "segments.jsonl").write_text(json.dumps(dict(event="start", segment="abc", generation=24128)))
    (tmp_path / f"s14-main-{TAG}.log").write_text("ready abc 24128 {}\nsaved 24192\nupdate 24237 0\n")
    (tmp_path / f"s14-main-{TAG}.err").write_text(trace(TIMEOUT))
    with zipfile.ZipFile(train / "v24192.pt", "w") as z:
        z.writestr("archive/data.pkl", "test")
        for i in range(505):
            z.writestr(f"archive/data/{i}", "test")
    return root


def test_persistent_limit(base):
    assert reserve(base, TAG, time.time()) == 24192
    with pytest.raises(FileExistsError):
        reserve(base, TAG, time.time() + 7200)


@pytest.mark.parametrize("bad", ["STOP", "../s14-cpu.lock", "train/latest.tmp", "train/v24256.pt",
                                 "train/v24192.pt", "train/protocol.json", "segments.jsonl"])
def test_block(base, bad):
    (base / bad).write_text("{}")
    with pytest.raises((ValueError, KeyError, zipfile.BadZipFile)):
        reserve(base, TAG, time.time())
    assert not (base / "engine-recoveries/v24192.json").exists()


def test_hourly_limit(base):
    log = base / "engine-recoveries"
    log.mkdir()
    for v in (24000, 24064):
        (log / f"v{v}.json").touch()
    with pytest.raises(ValueError, match="Hourly"):
        reserve(base, TAG, time.time())


@pytest.mark.parametrize("bad", [None, "wrong-end", "wrong-ready", "wrong-generation",
                                 "missing-save", "missing-update", "duplicate", "stale",
                                 "recycle", "missing-active-save"])
def test_pipeline_reload(base, bad):
    # 24064 is the 256-grid boundary preceding the current checkpoint.
    events = [dict(event="start", segment="abc", generation=24062),
              dict(event="end", segment="abc", end_generation=24064),
              dict(event="start", segment="def", generation=24064)]
    lines = ["ready abc 24062 {}", "update 24063 0", "update 24064 0", "saved 24064",
             "retired checkpoints [23936]", "ready def 24064 {}", "saved 24192", "update 24237 0"]
    if bad == "wrong-end":
        events[1]["segment"] = "def"
    elif bad == "wrong-ready":
        lines[0] = "ready aaa 24062 {}"
    elif bad == "wrong-generation":
        events[2]["generation"] = 24065
    elif bad == "missing-save":
        lines.remove("saved 24064")
    elif bad == "missing-update":
        lines.remove("update 24063 0")
    elif bad == "duplicate":
        events[2]["segment"] = "abc"
        lines[5] = "ready abc 24064 {}"
    elif bad == "stale":
        lines.remove("saved 24192")
        lines.insert(2, "saved 24192")
    elif bad == "recycle":
        lines.insert(5, "recycle 24064 100")
    elif bad == "missing-active-save":
        lines.remove("saved 24192")
    (base / "segments.jsonl").write_text("\n".join(map(json.dumps, events)))
    (base.parent / f"s14-main-{TAG}.log").write_text("\n".join(lines))
    if bad:
        with pytest.raises(ValueError):
            reserve(base, TAG, time.time())
        assert not (base / "engine-recoveries/v24192.json").exists()
    else:
        assert reserve(base, TAG, time.time()) == 24192


@pytest.mark.parametrize("version,entries", [(30000, 530), (30004, 566), (30016, 566), (30080, 566),
                                             (29984, None), (30008, None), (30020, None)])
def test_sequence_publications(tmp_path, version, entries):
    from schema14_engine_retry import archive_size, contracts
    manifest = contracts().SEQUENCE_MANIFEST
    (tmp_path / "sequence-start.json").write_text(json.dumps(dict(version=30000, manifest=manifest)))
    if entries:
        assert archive_size(tmp_path, manifest, version) == entries
    else:
        with pytest.raises(ValueError):
            archive_size(tmp_path, manifest, version)
    with pytest.raises(ValueError):
        archive_size(tmp_path, "other", version)


def test_sequence_retry_rejects_wrong_adam_layout(base):
    from schema14_engine_retry import contracts
    SEQUENCE_MANIFEST = contracts().SEQUENCE_MANIFEST
    train = base / "train"
    start = dict(version=30592, manifest=SEQUENCE_MANIFEST)
    (train / "sequence-start.json").write_text(json.dumps(start))
    (train / "latest.json").write_text(json.dumps(dict(start, version=30596)))
    (train / "protocol.json").write_text(json.dumps(dict(schema=14, manifest=SEQUENCE_MANIFEST)))
    (base / "segments.jsonl").write_text(json.dumps(dict(event="start", segment="abc", generation=30592)))
    (base.parent / f"s14-main-{TAG}.log").write_text("ready abc 30592 {}\nsaved 30596\nupdate 30597 0\n")
    for entries in (530, 566):
        with zipfile.ZipFile(train / "v30596.pt", "w") as z:
            z.writestr("archive/data.pkl", "test")
            for i in range(entries - 1):
                z.writestr(f"archive/data/{i}", "test")
        if entries == 530:
            with pytest.raises(ValueError, match="Invalid checkpoint"):
                reserve(base, TAG, time.time())
        else:
            assert reserve(base, TAG, time.time()) == 30596


def test_curse_publications(tmp_path):
    from schema14_engine_retry import archive_size, contracts
    main = contracts()
    (tmp_path / "sequence-start.json").write_text(json.dumps(dict(version=29488, manifest=main.SEQUENCE_MANIFEST)))
    (tmp_path / "curse-start.json").write_text(json.dumps(dict(version=30000, manifest=main.CURSE_MANIFEST, terms=25827)))
    for version in (30000, 30004, 30016, 30080):
        assert archive_size(tmp_path, main.CURSE_MANIFEST, version) == 566
    for version in (29984, 30008, 30020):
        with pytest.raises(ValueError):
            archive_size(tmp_path, main.CURSE_MANIFEST, version)
    (tmp_path / "event-start.json").write_text(json.dumps(dict(version=30096, manifest=main.EVENT_MANIFEST, terms=27634)))
    for version in (30096, 30100, 30144):
        assert archive_size(tmp_path, main.EVENT_MANIFEST, version) == 566
    for version in (30080, 30104, 30148):
        with pytest.raises(ValueError):
            archive_size(tmp_path, main.EVENT_MANIFEST, version)
