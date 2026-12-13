"""S14-01 public-only projections. No game, policy, training process or RNG."""

from collections import Counter, deque
from copy import deepcopy
import hashlib
from itertools import permutations
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import pytest

from schema14_public import encode_public


ART = Path(__file__).resolve().parents[3] / "artifacts"


def at(public, *key):
    return public["records"][public["refs"][key]]


def rows(public, role):
    return [r for r in public["records"] if r["role"] == role]


def combat():
    strike = dict(id="CARD.A", cost=1, stats={"damage": 5}, target_type="AnyEnemy", can_play=True)
    skill = dict(id="CARD.B", cost=0, type="Skill")
    weak = dict(id="POWER.WEAK", amount=2, display_amount=1, visible=True)
    foe = dict(id="MONSTER.A", hp=8, max_hp=12, intents=[dict(type="Attack", hits=2, damage=5)])
    potion = dict(id="POTION.A", index=0, can_use=True, target_type="AnyEnemy")
    return dict(decision="combat_play", round=3, energy=2, player_powers=[weak],
                player=dict(hp=12, max_hp=70, deck=[strike, skill, strike], deck_size=3,
                            relics=[dict(id="RELIC.A", counter=4)], potions=[potion], potion_slots=[-1, 0]),
                hand=[dict(strike, index=5), dict(strike, index=1)],
                enemies=[dict(foe, index=7, powers=[weak]),
                         dict(foe, index=-2, is_reviving=True, hp=0), dict(foe, index=2)],
                draw_pile=[strike, skill, strike], discard_pile=[skill], pile_order="unordered",
                public_combat_history=[dict(round=1, enemies=[foe])],
                observed_history=[["play_card", dict(id="CARD.A", card_index=5)], ["end_turn", {}]])


def test_reward_and_deck_instances_in_any_order():
    cards = [dict(id="A", instance_id=i, cost=1, upgrades=u) for i, u in enumerate([0, 0, 1])]
    cards[2].update(enchantment_state=dict(id="SWIFT", amount=2))
    state = dict(decision="card_reward", player=dict(hp=28, max_hp=56, deck=cards),
                 cards=cards, can_skip=True, context=dict(boss=dict(id="A")))
    base = encode_public(state)
    assert base["macro"] and len(rows(base, "deck")) == 3 and not rows(base, "deck_pool")
    assert rows(base, "player")[0]["hp_fraction"] == .5
    assert at(base, "reward", 0) == at(base, "reward", 1) != at(base, "reward", 2)
    assert at(base, "reward", 2)["enchantment_state.amount"] == 2
    assert len(set(base["refs"].values())) == 6
    for order in permutations(range(3)):
        rotated = [dict(cards[j], index=i) for i, j in enumerate(order)]
        public = encode_public(dict(state, cards=rotated, player=dict(state["player"], deck=cards[::-1])))
        for i in range(3):
            assert at(public, "reward", order.index(i)) == at(base, "reward", i)
            assert at(public, "deck", 2 - i) == at(base, "deck", i)
    assert encode_public(dict(state, context=dict(boss=dict(id="B")))) != base
    assert encode_public(dict(state, player=dict(state["player"], hp=31))) != base


def test_combat_targets_and_pooled_multiplicity():
    state = combat()
    public = encode_public(state)
    assert not public["macro"] and not rows(public, "deck")
    assert rows(public, "deck_pool") == [dict(role="deck_pool", count=3,
                                              **{"copies.CARD.A": 2, "copies.CARD.B": 1})]
    assert len(rows(public, "enemy")) == 3 and ("enemy", -2) not in public["refs"]
    assert at(public, "hand", 1) == at(public, "hand", 5)
    assert public["refs"]["hand", 1] != public["refs"]["hand", 5]
    assert at(public, "potion", 0) is at(public, "potion_slot", 1)
    assert at(public, "enemy", 7) != at(public, "enemy", 2)
    assert at(public, "enemy", 7)["intent.0.hits"] == 2
    assert at(public, "enemy", 7)["power.POWER.WEAK.0.display_amount"] == 1
    assert rows(public, "relic")[0]["counter"] == 4
    assert len(rows(public, "player_power")) == 1
    assert sorted(r["count"] for r in rows(public, "draw_pile")) == [1, 2]
    assert encode_public(dict(state, draw_pile=state["draw_pile"][:-1])) != public
    state["player"]["deck"][1]["upgrades"] = 1
    assert rows(encode_public(state), "deck_pool") != rows(public, "deck_pool")


def test_hidden_changes_and_order_do_not_enter_observation():
    state = combat()
    original = deepcopy(state)
    public = encode_public(state)
    assert state == original
    state.update(seed=101, rng_state={"roll": 99}, future_ids=[1, 4], hidden_draw_order=[1, 3],
                 save={"event": "secret"}, act_list="future", private={"boss": "secret"})
    state["player"].update(schema12_end_combat_hp=1, future_rewards=["secret"])
    state["player"]["deck"].reverse()
    state["draw_pile"] = [dict(c, index=i, instance_id=100-i, guid=str(i))
                          for i, c in enumerate(reversed(state["draw_pile"]))]
    state["hand"][0].update(instance_id=42, deck_index=3, save_id=31, stats={"damage": 5, "rng": 42})
    hidden = dict(id="POWER.HIDDEN", visible=False, amount=3)
    state["player_powers"].append(hidden)
    state["enemies"][0]["powers"].append(hidden)
    state["public_combat_history"][0]["enemies"][0].update(powers=[hidden], next_roll=8)
    state["observed_history"][0][1].update(card_index=6, target_index=100)
    assert encode_public(state) == public
    assert all(isinstance(k, str) and type(v) in (str, int, float)
               for record in public["records"] for k, v in record.items())


def test_known_order_and_combat_selection():
    board = combat()
    board["known_draw"] = board["draw_pile"][:2]
    cards = [dict(id=name, index=i) for i, name in enumerate("ABCD")]
    state = dict(decision="card_select", cards=cards, combat_state=board,
                 selection_source=dict(kind="play_card", id="CARD.SURVIVOR"),
                 subset_progress=dict(selected=[0, 2], cursor=3))
    base = encode_public(state)
    assert not base["macro"] and rows(base, "deck_pool")
    assert at(base, "selectable", 2)["chosen_order"] == 2
    assert at(base, "selectable", 3)["selection_step"] == 0
    assert rows(base, "past_enemy")[0]["round"] == 1
    assert rows(base, "context")[0]["source.id"] == "CARD.SURVIVOR"
    for key, role in (("known_draw", "known_draw"), ("observed_history", "history")):
        board[key].reverse()
        changed = encode_public(state)
        assert rows(base, role) != rows(changed, role)[::-1]
        assert rows(base, role) != rows(changed, role)
        board[key].reverse()


def test_extra_menu_roles_and_invalid_bindings():
    def view(phase, **fields):
        return encode_public(dict(decision=phase, player={}, **fields))

    assert at(view("event_choice", options=[dict(text_key="A")]), "option", 0)["text_key"] == "A"
    assert at(view("rest_site", options=[dict(option_id="SMITH")]), "option", 0)["option_id"] == "SMITH"
    assert at(view("bundle_select", bundles=[dict(cards=[dict(id="A")])]), "bundle", 0)["copies.A"] == 1
    assert at(view("card_reward", cards=[], reward_alternatives=["SACRIFICE"]),
              "alternative", 0)["option_id"] == "SACRIFICE"
    with pytest.raises(ValueError, match="Duplicate"):
        view("card_reward", cards=[dict(index=1, id="A")] * 2)
    with pytest.raises(ValueError, match="Invalid"):
        view("card_reward", cards=[dict(index=False, id="A")])
    with pytest.raises(ValueError, match="Unsupported"):
        view("future_menu")
    with pytest.raises(ValueError, match="Incomplete"):
        encode_public(dict(decision="shop", player=dict(deck_size=1)))


def test_joint_paths_against_enumeration():
    def node(row, col, kind, *destinations):
        return dict(row=row, col=col, type=kind, children=[dict(row=row+1, col=d) for d in destinations])

    root = node(1, 0, "Unknown", 0, 1, 2)
    shop = node(2, 0, "Shop", 0)
    rest = node(2, 1, "RestSite", 1)
    bypass = node(2, 2, "Shop", 2)
    middle = [node(3, 0, "Monster", 0), node(3, 1, "Unknown", 0), node(3, 2, "RestSite", 1)]
    end = [node(4, 0, "Elite", 0), node(4, 1, "Monster", 0)]
    boss = node(5, 0, "Boss")
    levels = [[root], [shop, rest, bypass], middle, end, [boss]]
    state = dict(decision="map_select", player={}, choices=[root], map_rows=levels)

    def enumerate_paths(point):
        if point["type"] == "Boss":
            yield []
        for child in point["children"]:
            for tail in enumerate_paths(levels[child["row"] - 1][child["col"]]):
                yield [point["type"], *tail]

    for linked in (False, True):
        if linked:
            shop["children"].append(dict(row=3, col=2))
            middle[2]["children"].append(dict(row=4, col=0))
        paths = list(enumerate_paths(root))
        row = at(encode_public(state), "map", 1, 0)
        assert row["paths_to_boss"] == len(paths)
        assert row["min_elites_on_path"] == 0 and row["max_elites_on_path"] == 1
        prefixes = [p[:p.index("Elite")] for p in paths if "Elite" in p]
        assert row["min_monsters_before_elite"] == min(p.count("Monster") for p in prefixes)
        both = [p.count("Monster") for p in prefixes if "Shop" in p and "RestSite" in p]
        assert row.get("before_elite.shop_rest") == min(both, default=None)
        assert bool(both) == linked
    root["current"] = True
    menu = encode_public(dict(state, decision="card_reward", choices=[], cards=[]))
    assert at(menu, "map", 2, 0)["before_elite.shop_rest"] == 0


def test_v16916_route_collision():
    import strategy_cases as cases

    if not cases.ARCHIVE.exists():
        pytest.skip("Requires the pinned ARCH-08 public map")
    pair = cases.route(cases.sources()["map"]).states
    for name, costs in (("base", [0, 2]), ("x", [1, 2])):
        state = pair[name]
        public = encode_public(state)
        assert [at(public, "map", c["row"], c["col"])["min_monsters_before_elite"]
                for c in state["choices"]] == costs


def test_v16916_public_hosts():
    from audit_schema13 import CACHE_SHA

    path = ART / "pimc-tuning-v16916/inputs.pkl"
    if not path.exists():
        pytest.skip("Requires the local frozen v16916 decision cache")

    class Archive(pickle.Unpickler):
        # Resolve only the pinned archive's containers, with no simulator imports.
        def find_class(self, module, name):
            return {("sts2rl.native", "Action"): SimpleNamespace, ("collections", "deque"): deque,
                    ("schema12_features", "CommandHistory"): SimpleNamespace}[module, name]

    phases = Counter()
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == CACHE_SHA
        stream.seek(0)
        for _ in range(500):
            (state, actions), _ = Archive(stream).load()
            history = state["observed_history"]._commands
            state["observed_history"] = [(kind, item) for kind, item, _ in history]
            public = encode_public(state)
            phases[state["decision"]] += 1
            assert public["macro"] == (not state["in_combat"])
            assert len(rows(public, "history")) == len(history)
            for action in actions:
                args = action.args
                if "target_index" in args:
                    assert at(public, "enemy", args["target_index"])["targetable"]
                if action.kind == "play_card":
                    assert at(public, "hand", args["card_index"])["can_play"]
                if action.kind == "use_potion":
                    assert at(public, "potion", args["potion_index"])["can_use"]
            board = state.get("combat_state") or state
            if board.get("draw_pile"):
                board["draw_pile"].reverse()
                assert encode_public(state) == public
        assert not stream.read(1)
    assert phases == dict(combat_play=380, map_select=44, card_select=30, card_reward=16,
                          event_choice=10, shop=10, rest_site=10)


def test_v21293_macro_menus():
    path = ART / "public-ppo-schema13-v114-main/ema-eval/v21293/macro-states.json"
    if not path.exists():
        pytest.skip("Requires the local v21293 public archive")
    phases = Counter()
    for entry in json.loads(path.read_bytes()):
        state = entry["state"]
        public = encode_public(state)
        phases[state["decision"]] += 1
        assert public["macro"]
        assert [r["id"] for r in rows(public, "deck")] == [c["id"] for c in state["player"]["deck"]]
        for c in state.get("cards", []):
            role = "reward" if state["decision"] == "card_reward" else "shop_card"
            assert at(public, role, c["index"]).get("id") == c.get("id")
    assert phases == dict(card_reward=86, map_select=85, shop=85)


def test_v26805_partial_test_subject_trace():
    path = ART / "test-subject-check-v26805/block0.json"
    if not path.exists():
        pytest.skip("Requires the local Test Subject enemy trace")
    # These traces retain enemy snapshots, not full decisions. Replay only the
    # public enemy fields and construct turn history from first observations.
    trace = next(iter(json.loads(path.read_bytes()).values()))
    history, forms = [], set()
    seen_revival = False
    for snapshot in trace:
        enemy = snapshot["enemy"]
        turn = snapshot["turn"]
        if not history or turn != history[-1]["round"]:
            history.append(dict(round=turn, enemies=[enemy]))
        public = encode_public(dict(decision="combat_play", player={"hp": snapshot["hp"]},
                                    enemies=[enemy], public_combat_history=history))
        row, = rows(public, "enemy")
        forms.add(row["max_hp"])
        seen_revival |= bool(row["is_reviving"])
        assert (("enemy", enemy["index"]) in public["refs"]) == enemy["targetable"]
        assert [r["max_hp"] for r in rows(public, "past_enemy")] == [
            h["enemies"][0]["max_hp"] for h in history]
    assert seen_revival and forms == {111, 212, 313}
