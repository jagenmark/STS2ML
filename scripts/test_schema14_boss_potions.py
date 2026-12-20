from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import schema14_boss_potions as bp


def player_frame(n):
    potions = [dict(id="POTION.TEST", index=i) for i in range(n)]
    actions = [SimpleNamespace(kind="use_potion", args=dict(potion_index=i)) for i in range(n)]
    actions.append(SimpleNamespace(kind="end_turn", args={}))
    state = dict(decision="combat_play", round=1, player=dict(potions=potions))
    return SimpleNamespace(actions=actions, steps=125, state=state)


def tap_for(frame):
    tap = bp.Readout.__new__(bp.Readout)
    tap.menu = frame.actions
    tap.logits = np.arange(len(frame.actions), 0, -1, dtype=float)
    return tap


def test_fallback_keeps_the_highest_legal_move_and_menu_order():
    kinds = ["discard_potion", "use_potion", "play_card", "end_turn", "play_card"]
    assert bp.fallback(kinds, [5, 6, 3, 3, 2]) == 2
    assert bp.fallback(kinds, [5, 6, 3, 3, 4]) == 4
    assert bp.fallback(kinds[:2], [1, 2]) is None
    with pytest.raises(ValueError):
        bp.fallback(kinds, [1, 2, 3, float("nan"), 4])
    with pytest.raises(ValueError):
        bp.fallback(kinds, [1, 2, 3])


@pytest.mark.parametrize("slot,n,restricted", [
    (1, 1, ["reserve", "without_first"]), (1, 2, ["without_first"]),
    (2, 1, ["without_second"]), (2, 2, ["without_second"])])
def test_each_rule_applies_only_at_its_choice(slot, n, restricted):
    frame = player_frame(n)
    tap = tap_for(frame)
    groups, change = bp.decision(frame, tap, bp.RULES, slot, 0)
    assert groups[n] == restricted and set(groups[0]) == set(bp.RULES)-set(restricted)
    assert change["original"][1]["id"] == "POTION.TEST" and change["replacement"][0] == "end_turn"
    assert bp.decision(frame, tap, bp.RULES, 0, 0) == ({0: list(bp.RULES)}, None)
    assert bp.decision(frame, tap, bp.RULES, slot, n) == ({n: list(bp.RULES)}, None)
    tap.menu = list(reversed(tap.menu))
    with pytest.raises(ValueError, match="binding"):
        bp.decision(frame, tap, bp.RULES, slot, 0)


def test_paired_ranking_handles_ties_and_no_winner():
    assert bp.auc([(1, 0), (3, 0), (3, 1), (4, 1)]) == .875
    assert bp.auc([(1, 0), (2, 0)]) is None
    assert bp.auc([(5, 1), (5, 0)]) == .5


def fixture():
    fight = dict(slot=1, proof="x"*64, start=124, steps=4, hp=50, max_hp=70, belt=1,
                 inventory=["POTION.TEST"], deck_size=28, potions=1)
    receipt = dict(seed="S14_EVAL_0000000", steps=128, reached_a3_boss=True, status="terminal",
                   win=False, step_limit=False, act3_boss1_clear=False)
    before = dict(fights=[fight], receipt=receipt, final="y"*64)
    control = dict(outcome=before, values=[2.5], changes=[])
    frame = player_frame(1)
    groups, change = bp.decision(frame, tap_for(frame), bp.RULES, 1, 0)
    split = dict(before=bp.RULES, restricted=groups[1], step=125, slot=1, proof="z"*64)
    after = dict(outcome=before | {"fights": [fight | {"potions": 0}], "final": "z"*64},
                 values=[2.5], changes=[change])
    return before, dict(index=0, splits=[split], rows={r: deepcopy(after if r in groups[1] else control)
                                                       for r in bp.RULES})


def test_reject_unmatched_potion_controls_and_changes():
    before, row = fixture()
    bp.verify(row, before)
    broken = deepcopy(row)
    broken["rows"]["reserve"]["outcome"]["fights"][0]["hp"] -= 1
    with pytest.raises(ValueError):
        bp.verify(broken, before)
    broken = deepcopy(row)
    broken["splits"] = []
    with pytest.raises(ValueError):
        bp.verify(broken, before)
    for rule in ("reserve", "without_first"):
        row["rows"][rule]["changes"][0]["belt"] = 2
    with pytest.raises(ValueError, match="Illegal action"):
        bp.verify(row, before)


def test_no_selection_on_second_fight_entry():
    before, row = fixture()
    early = dict(fights=[], receipt=before["receipt"] | {"reached_a3_boss": False})
    summary = bp.contrast("reserve", [before, early], {0: row})
    assert summary["outcomes"] == "10"
    assert summary["opened"]["n"] == 1 and summary["panel"]["n"] == 2
    assert summary["affected"] == [0] and summary["overrides"] == 1
    assert summary["shared"] is None and summary["value_flips"]["n"] == 0
