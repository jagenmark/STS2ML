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


def test_role_extension_requires_matching_source(signals, monkeypatch):
    import hashlib
    import runpy
    from pathlib import Path
    from types import SimpleNamespace
    import root_roles

    def load():
        return runpy.run_path(signals.__file__)["_role_board"]

    monkeypatch.setenv("PUBLIC_MODEL_SCHEMA", "13")
    monkeypatch.setenv("PUBLIC_SCHEMA13_FASTWIRE", "1")
    fake = SimpleNamespace(role_board=object(), SOURCE_SHA256="0" * 64)
    monkeypatch.setitem(sys.modules, "_root_roles_v3", fake)
    assert load() is root_roles.role_board
    fake.SOURCE_SHA256 = hashlib.sha256(Path(root_roles.__file__).read_bytes()).hexdigest()
    assert load() is fake.role_board
    monkeypatch.setenv("PUBLIC_SCHEMA13_FASTWIRE", "0")
    assert load() is root_roles.role_board
    monkeypatch.setenv("PUBLIC_SCHEMA13_FASTWIRE", "1")
    monkeypatch.setenv("PUBLIC_MODEL_SCHEMA", "12")
    assert load() is root_roles.role_board
    monkeypatch.setenv("PUBLIC_MODEL_SCHEMA", "13")
    monkeypatch.setitem(sys.modules, "_root_roles_v3", None)
    assert load() is root_roles.role_board


def test_native_role_rows_match_python(signals):
    import hashlib
    from pathlib import Path
    import root_roles
    from public_cache import with_session_globals

    native = pytest.importorskip("_root_roles_v3")
    if native.SOURCE_SHA256 != hashlib.sha256(Path(root_roles.__file__).read_bytes()).hexdigest():
        pytest.skip("Optional role projection was built for a different source")
    python = with_session_globals(signals.root_signals, _role_board=root_roles.role_board)
    accelerated = with_session_globals(signals.root_signals, _role_board=native.role_board)
    for enemy in ("SKULKING_COLONY", "CULTIST"):
        state = _view()
        state["enemies"][0]["id"] = "MONSTER." + enemy
        assert native.role_board(state) is not None
        for energy in (3, 3.0, False, 3.5):
            state["energy"] = energy
            before = pickle.dumps(state)
            assert pickle.dumps(accelerated(state)) == pickle.dumps(python(state))
            assert pickle.dumps(state) == before


def test_role_projection_preserves_every_profile_and_history(signals):
    from sts2rl.combat_search_v2 import encounters_v91

    for name in sorted(encounters_v91.PROFILES):
        for move in encounters_v91.RULES[name].values():
            state = _view()
            enemy = state["enemies"][0]
            enemy["id"] = f"MONSTER.{name}"
            enemy["intents"] = [
                dict(type=i.kind, hits=i.hits, **({"damage": i.damage} if i.damage is not None else {}))
                for i in move.intents
            ]
            enemy["powers"] = [{"id": "POWER.HARDENED_SHELL_POWER", "amount": 1}]
            state["public_combat_history"] = [
                dict(round=1, enemies=[dict(enemy, hp=26)]),
                dict(round=2, enemies=[dict(enemy, hp=24)]),
            ]
            _compare(signals, state)
            enemy["hp"] -= 2
            _compare(signals, state)
            enemy["powers"].append(dict(id="POWER.SKITTISH_POWER", amount=2))
            enemy["block"] = 4
            _compare(signals, state)


def test_card_prompt_validates_enclosing_selection(signals):
    for name in ("SURVIVOR", "ACROBATICS", "PREPARED", "DAGGER_THROW"):
        view = _view()
        view["hand"][0]["upgrades"] = 1
        view["play_pile"] = [_card(name, "Skill")]
        state = dict(decision="card_select", in_combat=True, combat_state=view,
                     selection_source={"kind": "play_card", "id": f"CARD.{name}"},
                     min_select=1, max_select=1, cards=[dict(row, upgraded=bool(row.get("upgrades")))
                                                      for row in view["hand"]])
        assert signals._role_board(view, state) is not None
        _compare(signals, state)
        state["cards"][0]["upgraded"] = False
        assert signals._role_board(view, state) is None
        assert _compare(signals, state)["unsupported"] == "selection mapping"
        state["cards"][0]["upgraded"] = True
        state["cards"][0]["index"] = state["cards"][1]["index"]
        assert signals._role_board(view, state) is None
        _compare(signals, state)
        state["selection_source"]["id"] = "CARD.HAND_TRICK"
        assert signals._role_board(view, state) is None
        _compare(signals, state)




def test_public_witnesses_are_reconstructed_without_inventing_slots(signals):
    state = _view()
    front = state["enemies"][0]
    front["id"] = "MONSTER.DECIMILLIPEDE_SEGMENT_FRONT"
    tail = dict(front, id="MONSTER.DECIMILLIPEDE_SEGMENT_BACK", hp=16, index=2,
                powers=[dict(id="POWER.REATTACH_POWER", amount=1)])
    state["public_combat_history"] = [dict(round=1, enemies=[front, tail]), dict(round=2, enemies=[front])]
    assert signals._role_board(state) is not None
    result = _compare(signals, state)
    assert [r["slot"] for r in result["enemies"]] == [0, 1]
    tail["powers"][0]["amount"] = 0
    assert len(_compare(signals, state)["enemies"]) == 1
    state["public_combat_history"].clear()
    assert signals._role_board(state) is None
    _compare(signals, state)


def test_demon_history_preserves_original_validation(signals):
    state = _view()
    demon = state["enemies"][0]
    demon["id"] = "MONSTER.KNOWLEDGE_DEMON"
    opening = dict(demon, intents=[dict(type="Debuff")])
    state["public_combat_history"] = [dict(round=1, enemies=[opening]), dict(round=2, enemies=[demon])]
    assert signals._role_board(state) is not None
    _compare(signals, state)
    opening["intents"] = [dict(type="Stun")]
    _compare(signals, state)
    opening["intents"] = None
    assert signals._role_board(state) is None
