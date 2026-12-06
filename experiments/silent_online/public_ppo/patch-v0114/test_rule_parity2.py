"""Play through the Package 2 regressions on the optimized engine and rollout bridge."""

import json

import pytest

from test_host_transport import install
from test_late_acts import action, host, play
from test_rule_parity import probe, pytestmark


@pytest.mark.parametrize(("scenario", "expected"), [
    ("treasure", None),
    ("candy", {"cards": [3, 4]}),
    ("boots", {"TimesUsed": 1}),
    ("shop-prices", {"rngCalls": 3}),
    ("stars", {"cost": 0}),
    ("no-creature", {"gold": 100}),
])
def test_native_rule_parity(probe, scenario, expected, tmp_path):
    receipt = probe(f"parity2-{scenario}", tmp_path)
    if scenario == "treasure":
        assert 31 <= receipt["gold"] <= 39
    else:
        assert {key: receipt[key] for key in expected} == expected


def reject(session, kind, message, **args):
    # Keep the host open and check the same run after a rejected command.
    command = dict(cmd="action", action=kind, args=args)
    session.process.stdin.write(json.dumps(command) + "\n")
    session.process.stdin.flush()
    error = session._read()
    assert error["type"] == "error"
    assert message in error["message"]


def test_slippery_bridge_exports_the_card_it_removes(tmp_path):
    with host(tmp_path / "host") as game:
        game.reset("PARITY2-BRIDGE")
        request = game._game._request
        request(dict(cmd="set_player", deck=["STRIKE_SILENT", "ACROBATICS", "BLADE_DANCE"]))
        state = request(dict(cmd="enter_room", type="event", event="SLIPPERY_BRIDGE"))
        hints = []
        for _ in range(2):
            overcome = next(row for row in state["options"] if row["text_key"].endswith(".OVERCOME"))
            hints.append(overcome["vars"]["RandomCard"])
            if len(hints) == 1:
                assert hints[-1] in {"Acrobatics", "Blade Dance"}
                hold = next(row for row in state["options"] if ".HOLD_ON_" in row["text_key"])
                state = action(request, "choose_option", option_index=hold["index"])
        assert hints[0] != hints[1]
        after = action(request, "choose_option", option_index=overcome["index"])
        assert {row["name"] for row in state["player"]["deck"]} - {
            row["name"] for row in after["player"]["deck"]
        } == {hints[-1]}


@pytest.mark.parametrize("card_id", ["ACROBATICS", "TYRANNY"])
def test_required_combat_choice_rejects_empty_and_malformed_subsets(tmp_path, card_id):
    with host(tmp_path / "host") as game:
        game.reset(f"PARITY2-{card_id}")
        request = game._game._request
        request(dict(cmd="set_player", deck=[card_id, *["DEFEND_SILENT"] * 4]))
        combat = request(dict(cmd="enter_room", type="monster", encounter="MAWLER_NORMAL"))
        prompt = play(request, combat, card_id)
        if card_id == "TYRANNY":
            prompt = action(request, "end_turn")
        assert prompt["decision"] == "card_select"
        assert prompt["min_select"] == prompt["max_select"] == 1
        assert not prompt.get("can_skip")
        assert action(request, "skip_select") == prompt
        for indices in ("", "0,bad", "0,0", "999"):
            assert action(request, "select_cards", indices=indices) == prompt
        assert action(request, "select_cards", indices="0")["decision"] == "combat_play"


@pytest.mark.parametrize(("option", "invalid", "valid"), [("SMITH", "0,1", "0"), ("COOK", "0", "0,1")])
def test_rest_site_validates_choice_before_mutating_and_exposes_cancel(tmp_path, option, invalid, valid):
    from verify_schema11 import choose, step

    with host(tmp_path / "host") as game:
        game.reset(f"PARITY2-{option}")
        request = game._game._request
        request(dict(cmd="set_player", relics=["MEAT_CLEAVER"]))
        install(game, cmd="enter_room", type="rest_site")
        choose(game, option)
        prompt = game._state
        assert prompt["decision"] == "card_select" and prompt["can_skip"]
        assert action(request, "select_cards", indices=invalid) == prompt
        assert action(request, "select_cards", indices="0,0") == prompt
        step(game, "skip_select")
        assert game._state["decision"] == "rest_site" and not game._state["can_leave"]
        assert game._state["player"]["deck"] == prompt["player"]["deck"]
        choose(game, option)
        step(game, "select_cards", indices=valid)
        assert game.phase == "map_select"
        deck = game._state["player"]["deck"]
        if option == "SMITH":
            assert sum(card["upgraded"] for card in deck) == 1
        else:
            assert len(deck) == len(prompt["player"]["deck"]) - 2
            assert game._state["player"]["max_hp"] == prompt["player"]["max_hp"] + 5


def test_disabled_rest_site_option_and_miniature_tent_exit(tmp_path):
    from verify_schema11 import choose, step

    with host(tmp_path / "host") as game:
        game.reset("PARITY2-TENT")
        request = game._game._request
        request(dict(cmd="set_player", relics=["MINIATURE_TENT", "MEAT_CLEAVER"],
                     deck=["STRIKE_SILENT"], hp=20))
        install(game, cmd="enter_room", type="rest_site")
        before = game._state
        cook = next(row for row in before["options"] if row["option_id"] == "COOK")
        assert not cook["is_enabled"] and not before["can_leave"]
        reject(game._game, "choose_option", "unavailable", option_index=cook["index"])
        reject(game._game, "leave_room", "Complete a rest site option")
        choose(game, "HEAL")
        assert game._state["player"]["hp"] > 20
        assert game._state["player"]["deck"] == before["player"]["deck"]
        assert game._state["can_leave"]
        assert any(row["option_id"] == "SMITH" and row["is_enabled"] for row in game._state["options"])
        step(game, "leave_room")
        assert game.phase == "map_select"


def test_potion_usage_and_event_lock_are_checked_before_execution(tmp_path):
    with host(tmp_path / "host") as game:
        game.reset("PARITY2-POTIONS")
        session = game._game
        request = session._request
        request(dict(cmd="set_player", potions=["FAIRY_IN_A_BOTTLE", "FRUIT_JUICE"]))
        combat = request(dict(cmd="enter_room", type="monster", encounter="MAWLER_NORMAL"))
        assert not combat["player"]["potions"][0]["can_use"]
        reject(session, "use_potion", "cannot be used manually", potion_index=0)
        after = action(request, "use_potion", potion_index=1)
        assert [potion["id"] for potion in after["player"]["potions"]] == ["POTION.FAIRY_IN_A_BOTTLE"]
        assert after["player"]["max_hp"] == combat["player"]["max_hp"] + 5

    with host(tmp_path / "event") as game:
        game.reset("PARITY2-STONE")
        session = game._game
        request = session._request
        request(dict(cmd="set_player", potions=["FRUIT_JUICE", "FLEX_POTION"]))
        reject(session, "use_potion", "cannot be used manually", potion_index=1)
        stone = request(dict(cmd="enter_room", type="event", event="STONE_OF_ALL_TIME"))
        assert all(not potion["can_use"] and not potion["can_discard"] for potion in stone["player"]["potions"])
        reject(session, "discard_potion", "cannot be discarded", potion_index=0)
        reject(session, "use_potion", "cannot be used manually", potion_index=0)
        lift = next(row["index"] for row in stone["options"] if row["text_key"].endswith(".LIFT"))
        after = action(request, "choose_option", option_index=lift)
        assert len(after["player"]["potions"]) == 1
        assert after["player"]["max_hp"] == stone["player"]["max_hp"] + 10
