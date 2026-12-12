"""An archived combat comparison must start from the same public decision."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import check_combat_stall as stall


def test_replay_requires_the_same_recording_and_detects_extra_internal_steps():
    entry = dict(save="original", prefix=[dict(action="select_map_node")], relics=[["X", "Normal"]],
                 episode=dict(steps=574, floors=[17, 16, 7]))
    late = deepcopy(entry)
    late["prefix"].append(dict(action="end_turn"))
    late["episode"]["steps"] += 1
    assert stall.verified_suffix(entry, late) == [dict(action="end_turn")]
    for change in (dict(save="wrong"), dict(relics=[]), dict(episode=entry["episode"]),
                   dict(episode=dict(steps=575, floors=[17, 16, 8])),
                   dict(prefix=[dict(action="unexpected"), dict(action="end_turn")])):
        with pytest.raises(ValueError):
            stall.verified_suffix(entry, dict(late, **change))


def test_legal_recording_includes_the_target_and_must_be_unambiguous():
    def command(target):
        return dict(action="play_card", args={"card_index": 0, "target_index": target})

    menu = [SimpleNamespace(command=lambda n=n: command(n)) for n in range(2)]
    assert stall.legal_command(menu, command(1)) == 1
    with pytest.raises(ValueError):
        stall.legal_command(menu, command(2))
    with pytest.raises(ValueError):
        stall.legal_command(menu + menu, command(0))


class Duel:
    def __init__(self):
        self._state = dict(player=dict(hp=45), round=11, enemies=[dict(hp=16, id="MONSTER.SPECTRAL_KNIGHT")],
                           hand=[dict(id="CARD.NEUTRALIZE", index=2, keywords=["Ethereal"], cost=0, upgrades=1)])
        self.phase = "combat_play"
        self._pending = None, [
            SimpleNamespace(kind="play_card", args=dict(card_index=2, target_index=0)),
            SimpleNamespace(kind="end_turn", args={}),
        ]

    def features(self, *, include_teacher):
        assert not include_teacher
        return "ticket", (b"example", [b"a", b"b"])

    def step(self, ticket, index):
        assert ticket == "ticket" and index in (0, 1)
        if index == 0:
            self._state["enemies"][0]["hp"] -= 8
            if not self._state["enemies"][0]["hp"]:
                self.phase = "card_reward"
                self._state["enemies"] = []
        else:
            self._state["round"] += 1


def test_continuation_counts_final_decision_and_distinguishes_limit_from_combat_exit(tmp_path, monkeypatch):
    import ppo_actor

    monkeypatch.setattr(ppo_actor, "infer_np", lambda *_: np.array([[0., 1.]]))
    monkeypatch.setattr(stall, "ready", lambda *_: True)

    def simulate(prefix, n):
        game = Duel()
        return stall.continuation(game, game.features(include_teacher=False), prefix, n, {}, tmp_path, 6.)

    closed = simulate([0, 1, 0], 3)
    assert not closed["at_limit"] and closed["phase"] == "card_reward"
    assert closed["initial"][0] == dict(index=0, forced=True, action="play_card", id="CARD.NEUTRALIZE",
                                        ethereal=True, upgrades=1, cost=0, target=0, hp=[8])
    capped = simulate([1], 13)
    assert capped["decisions"] == 13 and len(capped["initial"]) == 8
    assert capped["at_limit"] and capped["board"]["turn"] == 24
    assert capped["initial"][0]["forced"] and not capped["initial"][1]["forced"]
    for prefix in ([], [2], [-1], [1]*5, [0, 0, 1]):
        with pytest.raises(ValueError):
            simulate(prefix, 4)
    monkeypatch.setattr(stall, "ready", lambda *_: False)
    with pytest.raises(InterruptedError):
        simulate([1], 3)


def test_search_summary_separates_resolved_fights_from_high_value_guesses():
    from check_stall_search import summarize

    def result(cleared, resolved, score, hp):
        return dict(cleared=cleared, resolved=resolved, score=score, hp=hp, steps=4)

    rows = [result(True, True, 2., 45), result(False, False, 6., 48),
            result(False, True, 0., 0), result(False, False, 4., 42)]
    assert summarize(rows, 2, 2) == [
        dict(action=0, cleared=1, resolved=2, mean_score=1., hp=22.5, steps=8),
        dict(action=1, cleared=0, resolved=0, mean_score=5., hp=45., steps=8),
    ]
    with pytest.raises(ValueError):
        summarize(rows[:-1], 2, 2)
