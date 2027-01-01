import json
from pathlib import Path

import pytest

from . import potions, reward_capture
from .potions import Drops, Offer


def test_generated_offers_independent_of_belt_and_deduplication():
    tracker = Drops()
    full = dict(
        potion_slots=[0], potions=[{"id": "POTION.FIRE_POTION"}], relics=[{"id": "RELIC.SOZU"}]
    )
    assert tracker.describe(1, full)["drop.elite"] == pytest.approx(0.525)
    offer = Offer(1, 2, "Monster", 1)
    tracker.record(offer)
    tracker.record(offer)
    assert tracker.rolled == tracker.hits == 1
    assert tracker.describe(1, full)["drop.hallway"] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        tracker.record(Offer(1, 2, "Monster", 0))
    tracker.record(Offer(1, 3, "Elite", 0))
    assert tracker.raw == potions.f32(0.4)
    assert tracker.describe(3, full)["drop.boss"] == 0


def test_punch_off_and_forced_statue_do_not_count_extras_as_random():
    tracker = Drops()
    tracker.record(Offer(1, 7, "Monster", 1), event="PUNCH_OFF")
    assert tracker.raw == pytest.approx(0.5)
    tracker.record(Offer(1, 8, "Monster", 2), event="PUNCH_OFF")
    assert tracker.raw == pytest.approx(0.4)
    tracker.record(Offer(1, 9, "Monster", 2), event="PUNCH_OFF", forced=True)
    tracker.record(Offer(1, 10, "Monster", 1), forced=True)
    assert tracker.raw == pytest.approx(0.4) and tracker.hits == 1 and tracker.extras == 3
    assert tracker.rolled == 2 and "latest_hit" not in tracker.latest
    tracker.record(Offer(3, 10, "Boss", 0))
    tracker.record(Offer(3, 11, "Monster", 1), event="BATTLEWORN_DUMMY")
    assert tracker.rolled == 2
    for room in ("Shop", "RestSite", "Treasure", "Event"):
        assert not potions.rolls(2, room, None)
    tracker.record(Offer(2, 4, "Monster", 2))
    assert tracker.raw is None
    ctx = tracker.describe(3, dict(relics=[{"id": "RELIC.WHITE_BEAST_STATUE"}]))
    assert ctx["drop.hallway"] == ctx["drop.elite"] == 1
    assert ctx["drop.boss"] == 0 and "drop.raw" not in ctx
    assert "drop.hallway" not in tracker.describe(1, dict(relics=[]))


def test_unclamped_state_and_missing_offer():
    tracker = Drops(raw=0)
    tracker.record(Offer(2, 5, "Elite", 1))
    assert tracker.raw < 0 and tracker.probability("Monster") == 0
    assert tracker.probability("Elite") == pytest.approx(0.025)
    tracker.record(Offer(2, 6, "Monster", 0))
    assert tracker.raw == 0
    tracker.unknown()
    tracker.record(Offer(2, 7, "Monster", 0))
    assert tracker.raw is None and tracker.rolled == 3
    assert set(tracker.describe(2, {})) <= set(potions.CONTEXT_FIELDS)
    tracker = Drops()
    tracker.record(Offer(2, 8, "Monster", 0), forced=True)
    assert tracker.raw is None


@pytest.mark.parametrize("raw,hit", [(0, 1), (1, 0), (-0.1, 1), (1.1, 0)])
def test_impossible_roll_removes_prediction_and_preserves_receipt(raw, hit):
    tracker = Drops(raw=raw)
    offer = Offer(1, 5, "Monster", hit)
    tracker.record(offer)
    tracker.record(offer)
    assert tracker.raw is None and tracker.missed == 1 and len(tracker.seen) == 1
    assert tracker.latest == {"latest_offers": hit}
    tracker = Drops(raw=raw)
    tracker.record(offer, event=potions.UNKNOWN_EVENT, forced=True)
    assert tracker.raw == raw and tracker.latest["latest_rolled"] == 0


def test_in_memory_patch_on_complete_pinned_source_when_available():
    path = Path("artifacts/public-ppo-schema13-v114-fast18b/src/Sts2Headless/RunSimulator.cs")
    if not path.is_file():
        pytest.skip("Optional pinned simulator source is unavailable")
    original = path.read_text(encoding="utf-8")
    patched = reward_capture.patched_source(original)
    assert patched.count(reward_capture.ENV) == 1
    assert patched.replace(reward_capture._CODE, "") == original
    assert ".OfType<" in original
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "column,value",
    [
        ("version", True),
        ("version", 1.0),
        ("act", False),
        ("floor", 0),
        ("act", 4),
        ("potions", -1),
        ("potions", True),
        ("room", "Shop"),
        ("unrelated", 1),
    ],
)
def test_strict_public_receipt(column, value):
    row = dict(version=1, act=1, floor=8, room="Elite", potions=1)
    row[column] = value
    with pytest.raises(ValueError):
        Offer.read(row)


def test_v2_status_is_public_and_strictly_bound_to_the_count():
    row = dict(version=2, act=1, floor=8, room="Elite", potions=1)
    for bad in (
        row,
        dict(row, statue=1),
        dict(row, statue=None),
        dict(row, version=1, statue=False),
    ):
        with pytest.raises(ValueError):
            Offer.read(bad)
    tracker = Drops()
    captured = Offer.read(dict(row, statue=True))
    tracker.record(captured, forced=None)
    tracker.record(captured)
    assert tracker.raw == pytest.approx(0.4) and tracker.rolled == 0
    with pytest.raises(ValueError, match="Contradictory"):
        tracker.record(Offer.read(dict(row, statue=False)))


def test_source_only_observer_and_reader():
    # Use the actual project patch anchors without touching a host.
    directory = Path(__file__).parent.parent / "patch-v0114"
    source = (directory / "headless-rule-parity.patch").read_text(encoding="utf-8")
    lines = [line[1:] for line in source.splitlines() if line.startswith("+")]
    start = lines.index("    " + reward_capture._START)
    end = lines.index("    }", start)
    code = "\n".join(lines[start : end + 1])
    hook = reward_capture._HOOK
    assert "+" + (" " * 8) + hook in (directory / "headless-rule-parity2.patch").read_text(
        encoding="utf-8"
    )
    code = code.replace(
        "        _syncCtx.Pump();", "        " + hook + "\n        _syncCtx.Pump();", 1
    )
    patched = reward_capture.patched_source(code)
    assert (
        patched.index(hook)
        < patched.index(reward_capture.ENV)
        < patched.index("reward.SelectUnsynchronized")
    )
    swaps = (directory / "headless-potion-choices.patch").read_text(encoding="utf-8")
    branch = "\n".join(
        line[1:]
        for line in swaps.splitlines()
        if line.startswith("+")
        and ("CanSwap(player, potion)" in line or "_potionOffers.Enqueue(potion)" in line)
    )
    old = "            else if (reward is GoldReward or RelicReward or PotionReward)"
    assert old in code and len(branch.splitlines()) == 2
    choices = reward_capture.patched_source(
        code.replace(old, branch + "\n" + old).replace("\n", "\r\n")
    )
    assert (
        choices.index(hook)
        < choices.index(reward_capture.ENV)
        < choices.index("_potionOffers.Enqueue")
    )
    assert choices.index(reward_capture.ENV) < choices.index("reward.SelectUnsynchronized")
    assert "PlayerOdds" not in patched and "Rng" not in patched
    assert "player.Relics.OfType<WhiteBeastStatue>" in patched and "IsWax" not in patched
    for bad in (code + code, patched, code.replace(hook, "")):
        with pytest.raises(ValueError):
            reward_capture.patched_source(bad)
    with reward_capture.isolated_trace() as (env, reader):
        path = Path(env[reward_capture.ENV])
        assert reader.drain() == ()
        line = dict(version=1, act=1, floor=7, room="Monster", potions=2)
        path.write_text(json.dumps(line) + "\n", encoding="utf-8")
        assert reader.drain() == (Offer(1, 7, "Monster", 2),)
        assert not reader.drain()
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(dict(line, private=1)) + "\n")
        with pytest.raises(ValueError):
            reader.drain()
        with pytest.raises(ValueError):
            reader.drain()
        path.write_bytes(b"")
        with pytest.raises(ValueError, match="Truncated"):
            reader.drain()
        path.write_bytes(json.dumps(line).encode())
        with pytest.raises(ValueError, match="Incomplete"):
            reward_capture.Reader(path).drain()
    assert not path.exists()
