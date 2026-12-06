"""Verify late-act transitions on the v0.114.0 headless host."""

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytestmark = pytest.mark.skipif(
    not os.getenv("PUBLIC_PATCH_RUNTIME"), reason="Set PUBLIC_PATCH_RUNTIME to built v0.114.0"
)


@contextmanager
def host(path, *, timeout=None):
    from rollout import Rollout

    game = Rollout(path, reference=True)
    if timeout is not None:
        game._game.timeout = timeout
    try:
        yield game
    finally:
        game.close()


@contextmanager
def at_act(tmp_path, act, seed, *, relic=None, relic_pools=None, timeout=None):
    checkpoint = tmp_path / "fixture.save.json"
    with host(tmp_path / "setup", timeout=timeout) as game:
        game.reset(seed)
        game._game._request(dict(cmd="write_continue_save", path=str(checkpoint)))
    save = json.loads(checkpoint.read_text(encoding="utf-8"))
    save["current_act_index"] = act - 1
    if relic:
        save["players"][0]["relics"].append({"id": f"RELIC.{relic}"})
    if relic_pools:
        save["players"][0]["relic_grab_bag"]["relic_id_lists"] = relic_pools
    with host(tmp_path / "run", timeout=timeout) as game:
        request = game._game._request
        loaded = request(dict(cmd="load_save", json=json.dumps(save)))
        assert loaded["context"]["act"] == act
        yield request


@contextmanager
def parasol_orrery_shop(tmp_path):
    relic_pools = {
        "common": ["RELIC.ANCHOR", "RELIC.BRONZE_SCALES"],
        "uncommon": ["RELIC.HORN_CLEAT", "RELIC.PEN_NIB"],
        "rare": ["RELIC.RAZOR_TOOTH", "RELIC.CAPTAINS_WHEEL"],
        "shop": ["RELIC.ORRERY"],
    }
    checkpoint = tmp_path / "before-shop.json"
    with at_act(tmp_path / "setup-shop", 2, "SPRINT-LATE-SOZU", relic="LORDS_PARASOL",
                relic_pools=relic_pools, timeout=5) as request:
        nodes = [node for row in request(dict(cmd="get_map"))["rows"] for node in row]
        shop = next(node for node in nodes if node["type"] == "Shop")
        destination = {key: shop[key] for key in ("col", "row")}
        parent = next(node for node in nodes if destination in node["children"])
        request(dict(cmd="write_continue_save", path=str(checkpoint)))
    save = json.loads(checkpoint.read_text(encoding="utf-8"))
    # Put the saved run at the shop's immediate predecessor for a legal map entry.
    save["visited_map_coords"] = [{key: parent[key] for key in ("col", "row")}]
    with host(tmp_path / "run", timeout=5) as game:
        request = game._game._request
        loaded = request(dict(cmd="load_save", json=json.dumps(save)))
        assert any(all(choice[key] == value for key, value in destination.items())
                   for choice in loaded["choices"])
        yield request


def open_parasol_shop(request):
    map_state = request(dict(cmd="get_map"))
    shop = next(node for row in map_state["rows"] for node in row if node["type"] == "Shop")
    return shop, action(request, "select_map_node", col=shop["col"], row=shop["row"])


def action(request, kind, **args):
    return request(dict(cmd="action", action=kind, args=args))


def play(request, state, card_id):
    card = next(c for c in state["hand"] if c["id"] == f"CARD.{card_id}")
    return action(request, "play_card", card_index=card["index"])


def choose(request, state, key):
    option = next(row for row in state["options"]
                  if row.get("option_id", row.get("text_key", "").rsplit(".", 1)[-1]) == key)
    return action(request, "choose_option", option_index=option["index"])


@pytest.mark.parametrize(("encounter", "act", "seed", "finales"), [
    ("KAISER_CRAB_BOSS", 2, "PPO10_31129_TRAIN_0148484", 3),
    ("DECIMILLIPEDE_ELITE", 2, "PPO10_31129_TRAIN_0147728", 0),
    ("SOUL_NEXUS_ELITE", 3, "PPO10_31129_TRAIN_0148858", 3),
])
def test_poison_kill_advances_combat(encounter, act, seed, finales, tmp_path):
    with at_act(tmp_path, act, seed) as request:
        request(dict(cmd="set_player", hp=5000, max_hp=5000,
                     deck=["NOXIOUS_FUMES"] * 2 + ["GRAND_FINALE"] * 3))
        state = request(dict(cmd="enter_room", type="monster", encounter=encounter))
        assert state["context"]["act"] == act
        for _ in range(2):
            state = play(request, state, "NOXIOUS_FUMES")
        for _ in range(finales):
            state = play(request, state, "GRAND_FINALE")

        # Poison triggers on the enemy side of end_turn. A failing death hook
        # used to fault the turn loop before the normal victory transition.
        for _ in range(12):
            assert state["decision"] == "combat_play"
            state = action(request, "end_turn")
            if state["decision"] == "card_reward":
                break
        assert state["decision"] == "card_reward"
        after = action(request, "skip_card_reward")
        if encounter == "KAISER_CRAB_BOSS":
            assert after["context"]["act"] == 3
        else:
            assert after["decision"] == "map_select"


@pytest.mark.parametrize("reject_first", [False, True])
def test_trial_accept_resolves_native_verdict(tmp_path, reject_first):
    with at_act(tmp_path, 3, "PPO10_31129_TRAIN_0148858") as request:
        state = request(dict(cmd="enter_room", type="event", event="TRIAL"))
        if reject_first:
            state = choose(request, state, "REJECT")
        state = choose(request, state, "ACCEPT")
        assert [o["text_key"] for o in state["options"]] == [
            "TRIAL.pages.NONDESCRIPT.options.GUILTY",
            "TRIAL.pages.NONDESCRIPT.options.INNOCENT",
        ]
        state = choose(request, state, "GUILTY")
        assert [card["id"] for card in state["player"]["deck"]].count("CARD.DOUBT") == 1
        for _ in range(2):
            assert state["decision"] == "card_reward"
            state = action(request, "skip_card_reward")
        assert state["decision"] == "map_select"


def test_trial_double_down_abandons_run(tmp_path):
    with at_act(tmp_path, 3, "PPO10_31129_TRAIN_0148858") as request:
        state = request(dict(cmd="enter_room", type="event", event="TRIAL"))
        state = choose(request, state, "REJECT")
        state = choose(request, state, "DOUBLE_DOWN")
        assert state["decision"] == "game_over"
        assert state["victory"] is False
        assert state["player"]["hp"] == 0


@pytest.mark.parametrize("relic", [None, "SOZU"])
def test_shop_potion_legality(tmp_path, relic):
    from rollout import native

    with at_act(tmp_path, 2, "SPRINT-LATE-SOZU", relic=relic) as request:
        request(dict(cmd="set_player", gold=1000))
        state = request(dict(cmd="enter_room", type="shop"))
        assert len(state["potions"]) > 0
        offers = [a for a in native.legal_actions(state) if a.kind == "buy_potion"]
        if relic:
            assert not offers
            assert all(p["is_stocked"] for p in state["potions"])
        else:
            assert offers
            after = request(offers[0].command())
            assert len(after["player"]["potions"]) == 1
            assert after["player"]["gold"] < 1000


def test_lords_parasol_resolves_orrery_before_publishing_shop(tmp_path):
    def deck(state):
        return Counter(card["id"] for card in state["player"]["deck"])

    with parasol_orrery_shop(tmp_path) as request:
        initial = deck(request(dict(cmd="set_player", gold=100)))
        shop, state = open_parasol_shop(request)
        assert state["decision"] == "card_reward"
        assert [r["id"] for r in state["player"]["relics"]].count("RELIC.ORRERY") == 1
        assert deck(state) >= initial
        assert sum((deck(state) - initial).values()) == 7  # The seven shop cards precede the relics.

        for take in (True, False, False, True, False):
            assert state["decision"] == "card_reward"
            expected = deck(state)
            if take:
                option = state["cards"][0]
                expected[option["id"]] += 1
                state = action(request, "select_card_reward", card_index=option["index"])
            else:
                state = action(request, "skip_card_reward")
            assert deck(state) == expected

        assert state["decision"] == "card_select"
        option = next(card for card in state["cards"] if card["id"] == "CARD.STRIKE_SILENT")
        expected[option["id"]] -= 1
        state = action(request, "select_cards", indices=str(option["index"]))
        assert state["decision"] == "shop"
        assert not state["card_removal_available"]
        assert all(not item["is_stocked"] for item in state["cards"] + state["relics"])
        assert deck(state) == expected

        state = action(request, "leave_room")
        assert state["decision"] == "map_select"
        assert {(n["col"], n["row"]) for n in state["choices"]} == {
            (n["col"], n["row"]) for n in shop["children"]
        }
        assert deck(state) == expected


@pytest.mark.parametrize(("rewards_skipped", "pending"), [(2, "card_reward"), (5, "card_select")])
def test_training_restore_cancels_pending_parasol_shop(tmp_path, rewards_skipped, pending):
    restore = dict(cmd="training_restore", seed="PARASOL-NEXT-RUN", ascension=10,
                   encounter="SHRINKER_BEETLE_WEAK",
                   history=[dict(action="end_turn", args={})])
    with host(tmp_path / "reference", timeout=5) as game:
        fresh = game._game._request
        expected = fresh(restore)
        assert expected["decision"] == "combat_play"
        expected_next = action(fresh, "end_turn")

    with parasol_orrery_shop(tmp_path) as request:
        _, state = open_parasol_shop(request)
        assert any(relic["id"] == "RELIC.ORRERY" for relic in state["player"]["relics"])
        for _ in range(rewards_skipped):
            assert state["decision"] == "card_reward"
            state = action(request, "skip_card_reward")
        assert state["decision"] == pending

        assert request(restore) == expected
        assert action(request, "end_turn") == expected_next

    log = (tmp_path / "run" / "engine.log").read_text(encoding="utf-8")
    before_new_run = log.split("Creating RunState with seed=PARASOL-NEXT-RUN")[0]
    assert "CleanUp canceled room entry" in before_new_run
    assert "CleanUp canceled Lord's Parasol purchases" in before_new_run


def test_dense_vegetation_followed_by_next_combat(tmp_path):
    with host(tmp_path / "run") as game:
        game.reset("PPO10_31129_TRAIN_0149818")
        request = game._game._request
        request(dict(cmd="set_player", deck=["HYPERBEAM"] * 5))
        state = request(dict(cmd="enter_room", type="event", event="DENSE_VEGETATION"))
        state = choose(request, state, "REST")
        state = choose(request, state, "FIGHT")
        state = action(request, "end_turn")
        state = play(request, state, "HYPERBEAM")
        assert state["decision"] == "card_reward"
        state = action(request, "skip_card_reward")
        node = next(n for n in state["choices"] if n["type"] == "Monster")
        state = action(request, "select_map_node", col=node["col"], row=node["row"])
        assert state["decision"] == "combat_play"
        assert state["round"] == 1


@pytest.mark.parametrize("first,second", [("HEAL", "SMITH"), ("SMITH", "HEAL")])
def test_miniature_tent_preserves_the_other_rest_site_option(tmp_path, first, second):
    with at_act(tmp_path, 2, "SPRINT-LATE-TENT", relic="MINIATURE_TENT") as request:
        request(dict(cmd="set_player", hp=20))
        state = request(dict(cmd="enter_room", type="rest_site"))
        for option in (first, second):
            state = choose(request, state, option)
            if option == "SMITH":
                assert state["decision"] == "card_select"
                state = action(request, "select_cards", indices="0")
            if option == first:
                assert state["decision"] == "rest_site"
                assert [o["option_id"] for o in state["options"] if o["is_enabled"]] == [second]
        assert state["decision"] == "map_select"
        assert state["player"]["hp"] > 20
        assert sum(card["upgraded"] for card in state["player"]["deck"]) == 1
