"""Regression for a play-phase observation during Void Form's automatic turn end."""
from contextlib import closing
import os

import pytest

import schema14_void_bundle as barrier
from schema14_env import _Fast18b, _COMBAT_RUNTIME
from schema14_sequence_lane import SequenceLane


def test_reject_ambiguous_patch(tmp_path, monkeypatch):
    monkeypatch.setattr(barrier.events, "patch", lambda *args: None)
    source = tmp_path / "host.cs"
    source.write_text("\n".join(old for old, _ in barrier.CHANGES) * 2)
    with pytest.raises(ValueError, match="Ambiguous"):
        barrier.patch(tmp_path, source)


def test_wrong_lane_bundle():
    with pytest.raises(ValueError, match="matching"):
        SequenceLane.deployed(".", events=False, save_bundle=_COMBAT_RUNTIME.parent / barrier.NAME)


def play(host, seed):
    host.reset(f"TIME1129_EVAL_{seed:07}")
    host.request(dict(cmd="set_player", deck=["VOID_FORM", "ASCENDERS_BANE"] + ["DEFEND_SILENT"] * 4))
    state = host.request(dict(cmd="enter_room", type="monster", encounter="SHRINKER_BEETLE_WEAK"))
    index = next(i for i, card in enumerate(state["hand"]) if card["id"] == "CARD.VOID_FORM")
    result = host.request(dict(cmd="action", action="play_card", args=dict(card_index=index)))
    assert result["decision"] == "combat_play" and result["round"] == state["round"] + 1
    assert all(c["id"] == "CARD.DEFEND_SILENT" for c in result["hand"])
    host.request(dict(cmd="action", action="play_card", args=dict(card_index=1)))


@pytest.mark.skipif(os.getenv("S14_VOID_TEST") != "1", reason="Requires pinned v0.114 CPU host")
def test_live_host(tmp_path):
    with closing(SequenceLane.deployed(tmp_path, events=True,
                                      save_bundle=_COMBAT_RUNTIME.parent / barrier.NAME)) as lane:
        for seed in range(1, 25):
            play(lane._host, seed)


@pytest.mark.skipif(os.getenv("S14_VOID_TEST") != "1", reason="Requires private test build")
def test_stale_round(tmp_path, monkeypatch):
    # Simulate a stale round counter for 200 ms, longer than the ordinary 100 ms timeout.
    def inject(project, simulator):
        barrier.patch(project, simulator)
        text = simulator.read_text(encoding="utf8")
        check = "combat.DebugOnlyGetState()?.RoundNumber > _endingRound"
        assert text.count(check) == 1
        simulator.write_text(text.replace(check, "Environment.TickCount64 >= deadline - 4800 && " + check),
                             encoding="utf8")

    import schema14_save_bundle as save
    folder = tmp_path / barrier.NAME
    digest = barrier.seq.stage(folder, name_override=barrier.NAME, extension=inject, inputs=barrier.inputs)
    monkeypatch.setattr(barrier, "SIGNATURE", digest)
    monkeypatch.setattr(save, "verify", barrier.verify)
    with closing(_Fast18b(tmp_path, combat_v2=True, save_bundle=folder)) as host:
        play(host, 1)
