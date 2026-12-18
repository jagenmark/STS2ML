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
