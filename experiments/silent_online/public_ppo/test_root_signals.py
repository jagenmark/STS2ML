"""Role-only aggregation must match the pinned public root, including rejections."""

import pickle
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.version_info[:2] != (3, 14), reason="Certified actor ABI")


@pytest.fixture(scope="module")
def signals():
    import rollout  # Select and verify the certified sts2rl sources.
    import root_signals

    assert rollout.native and root_signals._role_board is not None
    return root_signals


def _card(name, kind="Attack", cost=1, **fields):
    return dict(id=f"CARD.{name}", type=kind, target_type="AnyEnemy", cost=cost, **fields)


def _view():
    return dict(
        decision="combat_play", observation_version=2, pile_order="unordered", round=2, energy=3, max_energy=3,
        context=dict(act=2, floor=8, room_type="Elite"),
        player=dict(hp=42, max_hp=66, gold=12, potions=[], relics=[]),
        enemies=[dict(index=1, id="MONSTER.SKULKING_COLONY", hp=21, max_hp=26,
                      intents=[dict(type="Attack", damage=7, hits=1)])],
        hand=[_card("FINISHER", index=2, can_play=True, stats={"calculatedhits": 3}),
              _card("SHIV", cost=0, index=5, can_play=True, stats={"damage": 4})],
        draw_pile=[_card("DEFEND_SILENT", "Skill"), _card("NOXIOUS_FUMES", "Power")],
        discard_pile=[_card("BACKFLIP", "Skill")], exhaust_pile=[], play_pile=[],
    )


def _compare(signals, state):
    from public_cache import with_session_globals

    original = with_session_globals(signals.root_signals, _role_board=None)
    before = pickle.dumps(state)
    expected = original(state)
    actual = signals.root_signals(state)
    assert pickle.dumps(actual) == pickle.dumps(expected)
    assert pickle.dumps(state) == before
    return actual


def test_role_counts_and_history_are_live(signals):
    state = _view()
    assert signals._role_board(state) is not None
    first = _compare(signals, state)
    assert first["counts"]["attacks_this_turn"] == 3
    state["hand"][0]["stats"]["calculatedhits"] = 5
    state["hand"][1]["cost"] = 1
    state["draw_pile"].reverse()
    second = _compare(signals, state)
    assert second["counts"]["attacks_this_turn"] == 5
    assert second["hand_roles"] != first["hand_roles"]
    assert second["pile_roles"] == first["pile_roles"]


@pytest.mark.parametrize("case", ["counts", "fraction", "duplicate", "bool", "powers", "hit", "multiple"])
def test_full_projection_retains_rejection_precedence(signals, case):
    state = _view()
    if case in ("counts", "multiple"):
        state["draw_pile_count"] = 99
    if case in ("fraction", "multiple"):
        state["energy"] = 2.5
    if case == "duplicate":
        state["hand"][1]["index"] = state["hand"][0]["index"]
    if case == "bool":
        state["draw_pile"][0]["stats"] = {"block": True}
    if case == "powers":
        state["player_powers"] = [dict(id="POWER.WEAK_POWER", amount=2)] * 2
    if case == "hit":
        state["hand"][0]["damage_by_target"] = [dict(target_index=0, damage=4, repeat=1.5)]
    assert signals._role_board(state) is None
    assert "unsupported" in _compare(signals, state)


def test_prompt_and_resurrection_use_full_projection(signals):
    state = _view()
    prompt = dict(decision="card_select", combat_state=state, in_combat=True)
    assert _compare(signals, prompt) == {"unsupported": "selection operation"}
    for name in ("DECIMILLIPEDE_SEGMENT_FRONT", "KNOWLEDGE_DEMON"):
        state["enemies"][0]["id"] = "MONSTER." + name
        assert signals._role_board(state) is None
        _compare(signals, state)
    state["enemies"] = []
    assert signals._role_board(state) is None
    _compare(signals, state)
