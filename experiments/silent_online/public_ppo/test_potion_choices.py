"""CPU tests for the opt-in potion menus. Host tests use a separate parity4 build."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from potion_choices import extend_actions


def test_extension_honours_native_availability_and_preserves_existing_choices():
    native = SimpleNamespace(Action=lambda *values: values, digest=lambda arg: str(arg))
    potions = [dict(index=i, can_use=usable, target_type=target)
               for i, (usable, target) in enumerate(((False, "AnyPlayer"), (True, "AnyEnemy"),
                                                     (True, "AnyPlayer")))]
    state = dict(decision="map_select", player=dict(potions=potions))
    actions = ["map"]
    extend_actions(state, actions, "board", native)
    assert actions[0] == "map"
    assert len(actions) == 2 and actions[1][1:] == ("use_potion", {"potion_index": 2}, "board")
    for changed in [dict(decision=d) for d in ("shop", "combat_play", "bundle_select", "card_select")] + [
        dict(decision="event_choice", options=[dict(option_id="POTION_KEEP")]),
        dict(decision="card_reward", in_combat=True), dict(decision="card_reward", from_event=True),
    ]:
        extend_actions(dict(state, **changed), actions, "board", native)
        assert len(actions) == 2


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    root = os.getenv("PUBLIC_PATCH_RUNTIME")
    if (not root or os.getenv("PUBLIC_MODEL_SCHEMA") != "13"
            or os.getenv("PUBLIC_POTION_CHOICES") != "1"
            or json.loads((Path(root) / "runtime.json").read_text(encoding="utf-8-sig")).get("potion_choices") != 1):
        pytest.skip("Set PUBLIC_PATCH_RUNTIME to the isolated potion choices host with Schema 13 enabled")
    from rollout import Rollout
    game = Rollout(tmp_path_factory.mktemp("potion-choices") / "session", act_list="seeded")
    try:
        yield game
    finally:
        game.close()


def install(game, **room):
    from macro import MacroMemory
    state, fingerprint = game._game._request_observation(dict(cmd="enter_room", **room))
    game._game._install_observation(state, fingerprint)
    game._state = state
    game.macro = MacroMemory(state)


def choose(game, kind, index=0):
    ticket, _ = game.features(include_teacher=False)
    selected = [j for j, a in enumerate(game._pending[1]) if a.kind == kind][index]
    game.step(ticket, selected)


def setup_belt(game, seed, potions=("FRUIT_JUICE", "ENERGY_POTION")):
    game.reset(seed)
    game._game._request(dict(cmd="set_player", potions=list(potions), deck=["BLUDGEON"] * 7))
    install(game, type="rest_site")


def enter_fight(game):
    choose(game, "choose_option")
    choose(game, "select_map_node")
    assert game.phase == "combat_play"
    for _ in range(20):
        ticket, _ = game.features(include_teacher=False)
        actions = game._pending[1]
        selected = next((j for j, a in enumerate(actions) if a.kind == "play_card"),
                        next(j for j, a in enumerate(actions) if a.kind == "end_turn"))
        game.step(ticket, selected)
        if game.phase != "combat_play":
            return
    pytest.fail("Controlled opening fight did not finish")


@pytest.mark.parametrize("phase", ["rest_site", "event_choice", "map_select", "card_reward"])
def test_native_anytime_usage_keeps_the_current_menu(host, phase):
    setup_belt(host, "SWAP-POTION-0")
    if phase == "event_choice":
        install(host, type="event", event="SLIPPERY_BRIDGE")
    elif phase == "map_select":
        choose(host, "choose_option")
    elif phase == "card_reward":
        enter_fight(host)
    assert host.phase == phase
    before = host._state
    choose(host, "use_potion")
    assert host.phase == phase
    assert host._state["player"]["max_hp"] == before["player"]["max_hp"] + 5
    assert [p["id"] for p in host._state["player"]["potions"]] == ["POTION.ENERGY_POTION"]
    if phase == "card_reward":
        assert before["cards"] == host._state["cards"]
        choose(host, "skip_card_reward")
        assert host.phase == "map_select"


@pytest.mark.parametrize("option", [0, 1, 2])
def test_full_belt_choices_reach_real_card_reward(host, option):
    from schema13_features import MODEL_IDS
    from schema10_features import ADDRESS
    from struct import unpack_from
    setup_belt(host, "SWAP-POTION-1")
    enter_fight(host)
    assert host.phase == "event_choice"
    menu = host._state["options"]
    assert [o["option_id"] for o in menu] == ["POTION_KEEP", "POTION_REPLACE", "POTION_REPLACE"]
    assert [o["physical_slot"] for o in menu[1:]] == [0, 1]
    existing = [p["id"] for p in host._state["player"]["potions"]]
    assert [o["id"] for o in menu[1:]] == existing
    assert menu[0]["id"] == "POTION.SHIP_IN_A_BOTTLE"
    ticket, row = host.features(include_teacher=False)
    assert len(row[1]) == len(set(row[1])) == 3
    assert [unpack_from("<HH", doc, ADDRESS.size)[1] for doc in row[1]] == [MODEL_IDS[o["id"]] for o in menu]
    assert [a.args["option_index"] for a in host._pending[1]] == [0, 1, 2]
    host.step(ticket, option)
    if option:
        existing[option - 1] = menu[0]["id"]
    assert [p["id"] for p in host._state["player"]["potions"]] == existing
    assert host.phase == "card_reward"
    choose(host, "skip_card_reward")
    assert host.phase == "map_select"


def test_open_belt_auto_collects_and_shop_keeps_free_slot_mask(host):
    setup_belt(host, "SWAP-POTION-1", ("FRUIT_JUICE",))
    enter_fight(host)
    assert host.phase == "card_reward"
    assert [p["id"] for p in host._state["player"]["potions"]] == ["POTION.FRUIT_JUICE", "POTION.SHIP_IN_A_BOTTLE"]
    choose(host, "use_potion")
    choose(host, "skip_card_reward")
    install(host, type="shop")
    host.features(include_teacher=False)
    assert all(a.kind != "discard_potion" for a in host._pending[1])


def test_experiment_disabled_retains_original_menu_and_full_belt(host, monkeypatch, tmp_path):
    from contextlib import closing
    from rollout import Rollout
    # Launch a separate host, since its mode is fixed at startup.
    monkeypatch.delenv("PUBLIC_POTION_CHOICES")
    with closing(Rollout(tmp_path / "vanilla", act_list="seeded")) as game:
        setup_belt(game, "SWAP-POTION-1")
        game.features(include_teacher=False)
        assert all(a.kind != "use_potion" for a in game._pending[1])
        enter_fight(game)
        assert game.phase == "card_reward"
        assert [p["id"] for p in game._state["player"]["potions"]] == ["POTION.FRUIT_JUICE", "POTION.ENERGY_POTION"]
