"""S14-03 public command alignment checks, offline and single-threaded."""

from collections import Counter, deque
from copy import deepcopy
import hashlib
from itertools import permutations
import json
import pickle
from types import SimpleNamespace

import pytest

from schema14_actions import encode_actions


def command(kind, **args):
    return SimpleNamespace(kind=kind, args=args, id="execution only", snapshot="private")


def board(*keys):
    # Reverse the address space and leave a leading context row.
    refs = {key: i for i, key in enumerate(reversed(keys), 1)}
    return dict(records=[{"role": "context"}] + [{"role": k[0]} for k in refs], refs=refs)


def check(state, actions, public, expected):
    menu = encode_actions(state, iter(actions), public)
    assert set(menu) == {"records", "refs", "bindings"}
    assert all(a is b for a, b in zip(actions, menu["bindings"], strict=True))
    assert [r["kind"] for r in menu["records"]] == [a.kind for a in actions]
    assert menu["refs"] == [tuple(public["refs"][k] for k in keys) + (-1,) * (2 - len(keys))
                            for keys in expected]
    return menu["records"]


def test_duplicate_reward_copies_skip_upgrade_and_external_identity():
    cards = [dict(id="A", upgrades=u, instance_id=i) for i, u in enumerate((0, 0, 1))]
    for order in permutations(range(3)):
        offers = [dict(cards[j], index=i) for i, j in enumerate(order)]
        state = dict(decision="card_reward", cards=offers, can_skip=True)
        actions = [command("select_card_reward", card_index=i) for i in range(3)]
        actions.append(command("skip_card_reward"))
        public = board(*(("reward", i) for i in range(3)))
        for i, j in enumerate(order):
            public["records"][public["refs"]["reward", i]] = dict(id="A", upgrades=cards[j]["upgrades"])
        menu = encode_actions(state, reversed(actions), public)
        assert menu["refs"][0] == (-1, -1) and menu["bindings"][0] is actions[-1]
        assert menu["records"] == [{"kind": "skip_card_reward"}] + [{"kind": "select_card_reward"}] * 3
        assert len(set(menu["refs"])) == 4
        for original in range(3):
            display = order.index(original)
            row = 3 - display
            assert menu["bindings"][row] is actions[display]
            assert menu["refs"][row] == (public["refs"]["reward", display], -1)
            assert public["records"][menu["refs"][row][0]]["upgrades"] == cards[original]["upgrades"]


def test_target_binding_preview_potion_slot_and_end_turn():
    hand = [dict(index=5, can_play=True, target_type="AnyEnemy",
                 damage_by_target=[dict(target_index=8, damage=0), dict(target_index=2, damage=9)]),
            dict(index=1, can_play=True, target_type="Self"), dict(index=4, can_play=False)]
    enemies = [dict(index=2, hp=20), dict(index=-1, hp=0, is_reviving=True),
               dict(index=8, hp=2), dict(index=4, hp=3, targetable=False)]
    potion = dict(index=0, can_use=True, target_type="AnyEnemy")
    state = dict(decision="combat_play", hand=hand, enemies=enemies,
                 player=dict(potions=[potion], potion_slots=[-1, 0]))
    actions = [command("end_turn"), command("play_card", target_index=8, card_index=5),
               command("use_potion", potion_index=0, target_index=2), command("play_card", card_index=1),
               command("use_potion", potion_index=0, target_index=8),
               command("play_card", card_index=5, target_index=2)]
    public = board(("potion", 0), ("hand", 1), ("enemy", 8), ("enemy", 2), ("hand", 5))
    expected = [(), (("hand", 5), ("enemy", 8)), (("potion", 0), ("enemy", 2)),
                (("hand", 1),), (("potion", 0), ("enemy", 8)), (("hand", 5), ("enemy", 2))]
    records = check(state, actions, public, expected)
    assert records == [dict(kind="end_turn"), dict(kind="play_card", preview_damage=0),
                       dict(kind="use_potion"), dict(kind="play_card"), dict(kind="use_potion"),
                       dict(kind="play_card", preview_damage=9)]
    no_preview = deepcopy(state)
    del no_preview["hand"][0]["damage_by_target"][0]["damage"]
    assert check(no_preview, actions, public, expected)[1] == dict(kind="play_card")
    changed = deepcopy(actions)
    for i, action in enumerate(changed):
        action.id, action.snapshot = str(i), "other"
    other = dict(state, enemies=enemies[::-1], hand=hand[::-1], seed=999, future_ids=[1, 7])
    assert check(other, changed, public, expected) == records
    for extra in (command("play_card", card_index=5), command("play_card", card_index=4),
                  command("use_potion", potion_index=0, target_index=4),
                  command("play_card", card_index=5, target_index=-1), command("discard_potion", potion_index=0)):
        with pytest.raises(ValueError):
            encode_actions(state, actions + [extra], public)
    with pytest.raises(ValueError):
        encode_actions(state, actions[1:], public)


def test_combat_reindexing_preserves_the_public_source_target_and_preview():
    from schema14_public import encode_public

    def resolve(strike, weak):
        card = dict(id="CARD.STRIKE_SILENT", index=strike, can_play=True, target_type="AnyEnemy",
                    damage_by_target=[dict(target_index=weak, damage=9), dict(target_index=1-weak, damage=6)])
        defend = dict(id="CARD.DEFEND_SILENT", index=1-strike, can_play=True, target_type="Self")
        enemies = [dict(id="MONSTER.SEAPUNK", index=i, hp=4 if i == weak else 18) for i in range(2)]
        potion = dict(id="POTION.FIRE_POTION", index=0, can_use=True, target_type="AnyEnemy")
        state = dict(decision="combat_play", hand=[defend, card] if strike else [card, defend],
                     enemies=enemies, player=dict(potions=[potion], potion_slots=[-1, 0]))
        actions = [command("play_card", card_index=strike, target_index=i) for i in (weak, 1-weak)]
        actions += [command("use_potion", potion_index=0, target_index=i) for i in (weak, 1-weak)]
        actions += [command("play_card", card_index=1-strike), command("end_turn")]
        public = encode_public(state)
        menu = encode_actions(state, actions, public)
        assert all(a is b for a, b in zip(actions, menu["bindings"], strict=True))
        return [(record, [public["records"][r] for r in pair if r != -1])
                for record, pair in zip(menu["records"], menu["refs"], strict=True)]

    base = resolve(0, 0)
    assert base[0][0]["preview_damage"] == 9 and base[0][1][1]["hp"] == 4
    assert base[2][1][0]["id"] == "POTION.FIRE_POTION"
    assert base == resolve(0, 1) == resolve(1, 0) == resolve(1, 1)


def test_bad_commands_and_addresses_are_never_dropped_or_coerced():
    state = dict(decision="card_reward", cards=[dict(index=0), dict(index=1)], can_skip=False)
    first, second = [command("select_card_reward", card_index=i) for i in range(2)]
    public = board(("reward", 0), ("reward", 1))
    for bad in ([], [first], [first, second, first], [first, second, command("skip_card_reward")],
                [first, command(second.kind, card_index=True)], [first, command(second.kind, card_index=1.0)],
                [first, command(second.kind, card_index=1, instance_id=1)]):
        with pytest.raises(ValueError):
            encode_actions(state, bad, public)
    for row in (None, False, -1, 3, public["refs"]["reward", 1]):
        broken = deepcopy(public)
        broken["refs"]["reward", 0] = row
        with pytest.raises(ValueError):
            encode_actions(state, [first, second], broken)
    with pytest.raises(ValueError):
        encode_actions(dict(state, decision="unknown"), [first, second], public)
    with pytest.raises(ValueError):
        encode_actions(dict(state, cards=state["cards"][:1] * 2), [first, second], public)


def test_ordered_pairs_sequential_selection_and_unsupported_width():
    state = dict(decision="card_select", min_select=2, max_select=2, cards=[dict(index=i) for i in (9, 3)])
    public = board(("selectable", 9), ("selectable", 3))
    check(state, [command("select_cards", indices="9,3")], public, [(("selectable", 9), ("selectable", 3))])
    for indices in ("3,9", "9,9"):
        with pytest.raises(ValueError):
            encode_actions(state, [command("select_cards", indices=indices)], public)
    state.update(max_select=3, cards=state["cards"] + [dict(index=4)])
    with pytest.raises(ValueError, match="two references"):
        encode_actions(state, [command("select_cards", indices="9,3,4")], public)
    state.update(subset_progress=dict(selected=[9], cursor=1))
    check(state, [command("include_card", card_index=3), command("omit_card", card_index=3)],
          public, [(("selectable", 3),)] * 2)


def test_alternative_and_bundle_reference():
    state = dict(decision="card_reward", cards=[], reward_alternatives=["SACRIFICE", "REROLL"])
    actions = [command("choose_card_reward_alternative", option_id=o) for o in ("REROLL", "SACRIFICE")]
    check(state, actions, board(("alternative", 0), ("alternative", 1)),
          [(("alternative", 1),), (("alternative", 0),)])
    check(dict(decision="bundle_select", bundles=[{}]), [command("select_bundle", bundle_index=0)],
          board(("bundle", 0)), [(("bundle", 0),)])


def test_potion_inventory_purchase_use_and_discard_have_distinct_bindings():
    potion = dict(index=0, can_use=True, target_type="AnyPlayer")
    player = dict(gold=40, potions=[potion], potion_slots=[0])
    state = dict(decision="shop", player=player,
                 potions=[dict(index=0, cost=10, is_stocked=True, can_procure=True)])
    public = board(("potion", 0), ("shop_potion", 0))
    use = command("use_potion", potion_index=0)
    actions = [use, command("buy_potion", potion_index=0), command("discard_potion", potion_index=0),
               command("leave_room")]
    check(state, actions, public, [(("potion", 0),), (("shop_potion", 0),), (("potion", 0),), ()])
    with pytest.raises(ValueError):
        encode_actions(dict(state, player=dict(player, potion_slots=[0, -1])), actions, public)
    reward = dict(decision="card_reward", cards=[], can_skip=True, player=player)
    skip = command("skip_card_reward")
    check(reward, [skip], public, [()])
    check(reward, [skip, use], public, [(), (("potion", 0),)])
    with pytest.raises(ValueError):
        encode_actions(dict(reward, from_event=True), [skip, use], public)


def archived_keys(action):
    """Independent oracle from the original command, never the generated row."""
    kind, args = action.kind, action.args
    if kind == "select_cards":
        return tuple(("selectable", int(i)) for i in args["indices"].split(","))
    if kind == "select_map_node":
        return (("map", args["row"], args["col"]),)
    if not args:
        return ()
    role, field = {
        "play_card": ("hand", "card_index"), "use_potion": ("potion", "potion_index"),
        "discard_potion": ("potion", "potion_index"), "select_card_reward": ("reward", "card_index"),
        "choose_option": ("option", "option_index"), "buy_card": ("shop_card", "card_index"),
        "buy_potion": ("shop_potion", "potion_index"), "buy_relic": ("shop_relic", "relic_index"),
    }[kind]
    keys = ((role, args[field]),)
    return keys + (("enemy", args["target_index"]),) if "target_index" in args else keys


def test_v16916_frozen_commands(monkeypatch):
    from audit_schema13 import ROOT, CACHE_SHA
    from schema14_public import encode_public
    import strategy_cases as cases

    path = ROOT / "pimc-tuning-v16916/inputs.pkl"
    if not path.exists() or not cases.SOURCE.exists():
        pytest.skip("Requires the pinned v16916 archive and Python action class")
    monkeypatch.syspath_prepend(str(cases.SOURCE))
    cases.legal_actions()  # Check the offline bridge hashes. Never import rollout.
    from sts2rl.native import Action

    class Archive(pickle.Unpickler):
        def find_class(self, module, name):
            return {("sts2rl.native", "Action"): Action, ("collections", "deque"): deque,
                    ("schema12_features", "CommandHistory"): SimpleNamespace}[module, name]

    counts = Counter()
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == CACHE_SHA
        stream.seek(0)
        for _ in range(500):
            (state, actions), _ = Archive(stream).load()
            # Mirror CommandHistory.export without loading old model code.
            history = state["observed_history"]._commands
            state["observed_history"] = [(kind, item) for kind, item, _ in history]
            expected = [archived_keys(a) for a in actions]
            check(state, actions, encode_public(state), expected)
            counts.update((a.kind, "target_index" in a.args) for a in actions)
        assert not stream.read(1)
    assert counts.total() == 3099
    assert counts["play_card", True] == 888 and counts["end_turn", False] == 380
    assert counts["use_potion", True] == 15 and counts["use_potion", False] == 519
    assert counts["discard_potion", False] == 20


def test_v21293_all_ordinary_reward_orders(monkeypatch):
    from schema14_public import encode_public
    import strategy_cases as cases

    path = cases.REPO / "artifacts/public-ppo-schema13-v114-main/ema-eval/v21293/macro-states.json"
    if not path.exists() or not cases.SOURCE.exists():
        pytest.skip("Requires the v21293 archive and certified Python bridge")
    monkeypatch.syspath_prepend(str(cases.SOURCE))
    legal = cases.legal_actions()
    menus = rotations = 0
    for item in json.loads(path.read_bytes()):
        state = item["state"]
        if state["decision"] != "card_reward" or state.get("reward_alternatives"):
            continue
        menus += 1
        cards = state["cards"]
        base = encode_public(state)
        original = [base["records"][base["refs"]["reward", c["index"]]] for c in cards]
        for order in permutations(range(len(cards))):
            rotated = dict(state, cards=[dict(cards[j], index=i) for i, j in enumerate(order)])
            actions = legal(rotated)[::-1]
            public = encode_public(rotated)
            menu = encode_actions(rotated, actions, public)
            restored = [None] * len(cards)
            for action, (row, target) in zip(menu["bindings"], menu["refs"], strict=True):
                assert target == -1
                if action.kind == "skip_card_reward":
                    assert row == -1
                else:
                    restored[order[action.args["card_index"]]] = public["records"][row]
            assert restored == original
            rotations += 1
    assert (menus, rotations) == (86, 552)
