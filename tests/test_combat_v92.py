"""Persistent potion timing and its flag-off policy behavior."""

from dataclasses import replace

import pytest

from sts2rl.combat_search_v2.planner import Config, _Search
from sts2rl.combat_search_v2.state import Intent, Move, Potion
from sts2rl.combat_search_v2.transitions import _resilient_potion_cost, advance
from test_combat_v91b import combat, monster


@pytest.mark.parametrize("room,act,turn,hp,before,after", [
    ("Monster", 1, 1, 120, 15.0, 15.0),
    ("Boss", 1, 1, 120, 2.4, 1.2),
    ("Boss", 2, 2, 120, 2.4, 1.2),
    ("Boss", 2, 3, 120, 2.4, 2.4),
    ("Boss", 3, 1, 120, 0.9, 0.45),
    ("Elite", 1, 1, 90, 5.25, 3.255),
    ("Elite", 1, 2, 89, 5.25, 5.25),
    ("Elite", 2, 3, 100, 5.25, 5.25),
])
def test_persistent_potion_reserve(room, act, turn, hp, before, after):
    state = combat(monster("ENTOMANCER", hp, (Intent("Buff"),)), room=room, act=act, round=turn)
    for potion in ("FYSH_OIL", "DEXTERITY_POTION", "STRENGTH_POTION", "HEART_OF_IRON", "LIQUID_BRONZE"):
        assert _resilient_potion_cost(state, potion) == before
        assert _resilient_potion_cost(state, potion, potion_early_v92=True) == after
    for potion in ("GHOST_IN_A_JAR", "AMBERGRIS", "POISON_POTION"):
        assert _resilient_potion_cost(state, potion, potion_early_v92=True) == _resilient_potion_cost(state, potion)


def test_potion_switch_changes_only_reserve_in_the_selected_move():
    foe = monster("ENTOMANCER", 120, (Intent("Buff"),))
    potion = Potion(0, "DEXTERITY_POTION", "Self", True, (("dexterity", 2),))
    state = replace(combat(foe, room="Boss", round=1), potions=(potion,))
    move = Move("use_potion", 0)
    assert Config().potion_early_v92 is False
    legacy = advance(state, move)
    assert advance(state, move, potion_early_v92=False) == legacy
    assert legacy.spent_cost == 2.4
    search = _Search((move,), 0, Config(potion_early_v92=True), None, False, False, None)
    search.child(state, (), 0, move)
    assert search.scores[0].state == replace(legacy, spent_cost=1.2)
