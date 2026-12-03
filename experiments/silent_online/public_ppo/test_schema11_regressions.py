from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import schema10_features as s10
import schema11_features as s11
from numeric import SCHEMA
from settings import PATCH_RUNTIME


def test_pooling_plan_preserves_pile_children_and_split_order():
    roles = s11.ROLE_IDS
    records = np.array([roles[name] for name in (
        "deck", "deck_card", "deck_card", "pile_attention", "enemy", "enemy_power", "intent",
        "enemy_power", "player", "player_power", "equipment", "potion",
    )])
    groups = np.array([0, 3, 4, 8, 10, 12])
    plan = s11.pooling_plan(records, groups)
    expected = (
        [0, 3, 4, 8, 10],
        [True, False, True, True, True],
        [0, 1, 2, 1, 2, 6, 5, 7, 9, 11],
        [0, 1, 3, 5, 6, 8, 9, 10],
        [0, 1, 1, 2, 2, 3, 4, 4, 5, 6],
        [0, 0, 0, 1, 1, 0, 0, 0, 4, 0],
        [[1, 0], [2, 0], [3, 4], [5, 0], [0, 6]],
    )
    for array, expected_array in zip(plan, expected, strict=True):
        np.testing.assert_array_equal(array, expected_array)


@pytest.fixture
def game(tmp_path):
    if SCHEMA != 11 or PATCH_RUNTIME is None:
        pytest.skip("Set PUBLIC_MODEL_SCHEMA=11 and select the v0.114 Schema 11 runtime")
    from rollout import Rollout

    game = Rollout(tmp_path / "host")
    try:
        game.reset("SCHEMA11-REGRESSIONS")
        yield game
    finally:
        game.close()


def test_native_lookup_and_strict_mode(monkeypatch, tmp_path):
    from schema11_native import library

    monkeypatch.delenv("PUBLIC_SCHEMA11_DLL", raising=False)
    monkeypatch.setenv("PUBLIC_SCHEMA11_INFERENCE", "native")
    library.cache_clear()
    try:
        if SCHEMA == 11 and PATCH_RUNTIME:
            dll = library()
            assert Path(dll._name) == PATCH_RUNTIME / "schema11_actor.dll"
        broken = tmp_path / "broken.dll"
        broken.write_bytes(b"not a DLL")
        monkeypatch.setenv("PUBLIC_SCHEMA11_DLL", str(broken))
        library.cache_clear()
        with pytest.raises(RuntimeError, match="broken.dll"):
            library()
        monkeypatch.setenv("PUBLIC_SCHEMA11_DLL", str(tmp_path / "missing.dll"))
        with pytest.raises(RuntimeError, match="missing.dll"):
            library()
        monkeypatch.setenv("PUBLIC_SCHEMA11_INFERENCE", "auto")
        assert library() is None
    finally:
        library.cache_clear()


@pytest.mark.parametrize("flag, value", [("width", 128), ("heads", 4), ("layers", 3)])
def test_supervisor_rejects_checkpoint_architecture_conflicts(flag, value):
    pytest.importorskip("msvcrt")
    from ppo_long import checkpoint_architecture

    saved = dict(schema=11, width=192, heads=6, layers=4)
    args = SimpleNamespace(schema=11, width=None, heads=None, layers=None)
    assert checkpoint_architecture(args, saved) == (11, 4, 192, 6)
    setattr(args, flag, value)
    with pytest.raises(ValueError, match=f"--{flag}={value} conflicts with checkpoint"):
        checkpoint_architecture(args, saved)


def test_selection_source_is_shared_and_discard_requires_current_prompt(game):
    from verify_schema11 import choose, install, play, select_defend, take

    game._game._request(dict(cmd="set_player", deck=["SURVIVOR", "SNAP", *["DEFEND_SILENT"] * 3]))
    install(game, cmd="enter_room", type="monster", encounter="SHRINKER_BEETLE_WEAK")
    survivor = {"kind": "play_card", "id": "CARD.SURVIVOR"}
    play(game, "SURVIVOR")
    assert game._state["selection_source"] == survivor
    rows = []
    take(game, rows, "discard")
    board = s11.decode(rows[-1][0][0])[-1]
    assert s11.ROLE_IDS["selection_source"] in board["ids"][:, 0]
    (*_, candidates, _) = next(s11.decoded_rows([rows[-1][0]]))
    assert any(c["fields"][0, s11.FIELD_INDEX["discard"]] == s10.transform(1) for c in candidates)
    select_defend(game)

    play(game, "SNAP")
    assert game._state["selection_source"]["id"] == "CARD.SNAP"
    game._state["selection_source"] = survivor
    take(game, rows, "retain")
    board = s11.decode(rows[-1][0][0])[-1]
    assert s11.ROLE_IDS["selection_source"] not in board["ids"][:, 0]
    (*_, candidates, _) = next(s11.decoded_rows([rows[-1][0]]))
    assert all(c["fields"][0, s11.FIELD_INDEX["discard"]] == 0 for c in candidates)
    assert s10.Effects(game._state).action("select_cards", {"selected": game._state["cards"][:1]})["discard"] == 1
    select_defend(game)

    install(game, cmd="enter_room", type="event", event="SAPPHIRE_SEED")
    choose(game, "EAT")
    assert game._state["card_selection"]["kind"] == "smith"
    assert not game._state.get("selection_source")
    game._state["selection_source"] = survivor
    take(game, rows, "smith")
    board = s11.decode(rows[-1][0][0])[-1]
    assert s11.ROLE_IDS["selection_source"] not in board["ids"][:, 0]
    (*_, candidates, _) = next(s11.decoded_rows([rows[-1][0]]))
    assert all(c["fields"][0, s11.FIELD_INDEX["discard"]] == 0 for c in candidates)


def test_smith_uses_canonical_upgrade_deltas_with_steady(game):
    from verify_schema11 import choose, install, step

    game._game._request(dict(cmd="set_player", deck=["BLADE_DANCE", *["DEFEND_SILENT"] * 4], gold=1000))
    install(game, cmd="enter_room", type="event", event="WATERLOGGED_SCRIPTORIUM")
    choose(game, "PRICKLY_SPONGE")
    cards = game._state["cards"]
    blade = next(c["index"] for c in cards if c["id"] == "CARD.BLADE_DANCE")
    extra = [c["index"] for c in cards if c["index"] != blade]
    selection = sorted([blade, *extra[:game._state["min_select"] - 1]])
    step(game, "select_cards", indices=",".join(map(str, selection)))
    install(game, cmd="enter_room", type="rest_site")
    choose(game, "SMITH")
    blade = next(c for c in game._state["cards"] if c["id"] == "CARD.BLADE_DANCE")
    assert blade["enchantment_state"]["id"] == "ENCHANTMENT.STEADY"
    assert "Retain" not in (blade["after_upgrade"]["removed_keywords"] or ())
    # Live stats can include modifiers. The preview supplies the matching base stats.
    payload = s11.model_payload(dict(blade, stats={"Cards": 100}))
    assert payload["delta_cards"] == 1 and "delta_draw" not in payload
    assert not payload.get("removed_retain")


@pytest.mark.parametrize("name, kind, fillers", [
    ("DUAL_WIELD", "duplicate", ["STRIKE_SILENT", "NEUTRALIZE"]),
    ("HEIRLOOM_HAMMER", "duplicate", ["FLASH_OF_STEEL", "FINESSE"]),
    ("GUARDS", "transform", ["STRIKE_SILENT", "NEUTRALIZE"]),
])
def test_new_native_selection_kinds(game, name, kind, fillers):
    from verify_schema11 import install, play, take

    game._game._request(dict(cmd="set_player", deck=[name, *fillers, *["DEFEND_SILENT"] * 2]))
    install(game, cmd="enter_room", type="monster", encounter="SHRINKER_BEETLE_WEAK")
    play(game, name)
    assert game._state["card_selection"]["kind"] == kind
    take(game, [], kind)


def test_description_removed_from_nested_options_and_bundle_cards():
    card = dict(id="CARD.MALAISE", cost=0, description="card prose", after_upgrade={
        "description": "X{IfUpgraded:show:+1}", "cost": 0,
    })
    option = dict(index=0, option_id="PICK", description="event prose", nested=[{"description": "more"}])
    bundle = dict(index=0, description="bundle prose", cards=[card])
    state = dict(decision="event_choice", options=[option], bundles=[bundle], player={})
    cleaned = deepcopy(state)
    cleaned["options"][0].pop("description")
    cleaned["options"][0]["nested"][0].clear()
    cleaned["bundles"][0].pop("description")
    cleaned["bundles"][0]["cards"][0].pop("description")
    actions = [SimpleNamespace(kind="choose_option", args={"option_index": 0})]
    assert s11.encode_board(state, actions, [{"option": option, "bundle": bundle}]) == s11.encode_board(
        cleaned, actions, [{"option": cleaned["options"][0], "bundle": cleaned["bundles"][0]}])
    assert s11.model_payload(card)["delta_x_bonus"] == 1
    features = np.frombuffer(s11.model_record("selectable", card), s11.DTYPE)["fields"][0]
    assert features[s11.FIELD_INDEX["delta_x_bonus"]] == pytest.approx(s10.transform(1))


def test_legacy_schema11_weights_keep_feature_indices():
    from schema11_model import initialize, load_weights

    checkpoint = initialize(7, width=128, heads=4, layers=4)
    checkpoint["fields"] = checkpoint["fields"][:-1]
    migrated = load_weights(checkpoint)["fields"]
    np.testing.assert_array_equal(migrated[:-1], checkpoint["fields"])
    assert not migrated[-1].any()
