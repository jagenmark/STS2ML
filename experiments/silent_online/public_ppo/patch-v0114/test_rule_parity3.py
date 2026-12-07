"""Verify the boss completion signal and upgraded X-cost offers on v0.114.0."""

import json

import pytest

from test_late_acts import action, at_act, host, play, pytestmark


@pytest.mark.parametrize("source,seed,energy_cost_key", [
    ("card_reward", "PARITY3-CARD-0", "cost"),
    ("shop", "PARITY3-CARD-4", "card_cost"),
])
def test_upgraded_x_cost_offers(tmp_path, source, seed, energy_cost_key):
    with host(tmp_path / "host") as game:
        game.reset(seed)
        request = game._game._request
        action(request, "leave_room")
        request(dict(cmd="set_player", hp=200, max_hp=200, relics=["MOLTEN_EGG"],
                     deck=["GRAND_FINALE"] * 5))
        state = request(dict(cmd="enter_room", type="shop"))
        if source == "card_reward":
            action(request, "leave_room")
            state = request(dict(cmd="enter_room", type="monster", encounter="MAWLER_NORMAL"))
            for _ in range(5):
                if state["decision"] != "combat_play":
                    break
                state = play(request, state, "GRAND_FINALE")
        assert state["decision"] == source
        skewer, = [card for card in state["cards"] if card["id"] == "CARD.SKEWER"]
        assert skewer["upgrades"] == 1
        assert skewer["costs_x"] is True
        assert skewer[energy_cost_key] == 0
        assert all(type(card["upgrades"]) is int and type(card["costs_x"]) is bool for card in state["cards"])
        if source == "shop":
            assert skewer["cost"] > 0


def test_native_first_boss_win_emits_clear_before_map_action(tmp_path):
    from ppo_actor import Episode

    checkpoint = tmp_path / "boss-predecessor.json"
    with at_act(tmp_path / "setup", 3, "PARITY3-BOSS-0") as request:
        action(request, "leave_room")
        layout = request(dict(cmd="get_map"))
        boss = {key: layout["boss"][key] for key in ("col", "row")}
        predecessor = next(node for row in layout["rows"] for node in row if boss in node["children"])
        request(dict(cmd="write_continue_save", path=str(checkpoint)))
    save = json.loads(checkpoint.read_text(encoding="utf-8"))
    save["visited_map_coords"] = [{key: predecessor[key] for key in ("col", "row")}]

    with host(tmp_path / "host") as game:
        request = game._game._request
        assert request(dict(cmd="load_save", json=json.dumps(save)))["decision"] == "map_select"
        request(dict(cmd="set_player", hp=5000, max_hp=5000, relics=[], deck=["GRAND_FINALE"] * 5))
        game._state = action(request, "select_map_node", **boss)
        assert game.phase == "combat_play"
        assert game._state["enemies"][0]["id"] == "MONSTER.AEONGLASS"

        episode = Episode("PARITY3-BOSS-0", None)
        episode.act = 3
        assert episode.observe(game)[1] == 0
        for _ in range(36):
            assert game.phase == "combat_play"
            if any(card["can_play"] for card in game._state["hand"]):
                game._state = play(request, game._state, "GRAND_FINALE")
            else:
                game._state = action(request, "end_turn")
            units = episode.observe(game)[1]
            if game.phase == "map_select":
                assert game.act3_boss1_cleared
                assert units == 8
                break
            assert not game.act3_boss1_cleared
            assert units == 0
        else:
            pytest.fail("Aeonglass did not fall within 36 decisions")

        second, = game._state["choices"]
        game._state = action(request, "select_map_node", col=second["col"], row=second["row"])
        assert game.phase == "combat_play"
        assert not game.act3_boss1_cleared
        assert episode.observe(game)[1] == 0
