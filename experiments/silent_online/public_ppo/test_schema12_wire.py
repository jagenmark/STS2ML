"""Byte parity for the optional CPython actor encoder and the portable codec."""

import os
import random

import pytest

import schema12_features as wire


@pytest.fixture(scope="module")
def fast():
    if os.getenv("PUBLIC_SCHEMA13_FASTWIRE") != "1":
        pytest.skip("Build the actor encoder and set PUBLIC_SCHEMA13_FASTWIRE=1")
    from importlib import import_module

    _schema12_wire = import_module(wire._record.__module__)

    assert wire._record.__module__ in {"_schema12_wire", "_schema12_wire_v2", "_schema12_wire_v3", "_schema12_wire_v4"}
    assert wire._record is _schema12_wire.pack
    return wire._record


def test_wire_all_axes_and_roles(fast):
    rng = random.Random(17256)
    values = [0, False, True, 1, -3, 5.4, -0.5, None, "outside", [0.01, 1, -3]]
    for role in wire.ROLE_IDS:
        payload = {k: rng.choice(values) for k in wire.FIELD_INDEX if k not in ("id", "count", "second_boss_id")}
        payload.update(count=17, id=next(iter(wire.MODEL_IDS)), arbitrary={
            "nested": [None, 42, False, {"abc": 3.14, "description": "omitted"}],
            "ordered": (0.25, -2, "text", 1.1),
        })
        assert fast(role, payload) == wire._record_python(role, payload)


@pytest.mark.parametrize("role,payload,odds", [
    ("enemy", {"target_index": 1, "hp": 42}, None),
    ("macro", {"second_boss_id": wire.SECOND_BOSSES[0]}, None),
    ("action/play_card", {"hits": 1, "_schema12_overrides": {"hits": 3}}, None),
    ("action/choose_card_reward_alternative", {"count": 0}, None),
    ("event_odds", {"id": "test", "probability": 0.1}, {"test": 0.5}),
    ("hand", {"skills": 3, "description": "skip", "_schema12_internal": True}, None),
])
def test_wire_corrections_and_legacy_fields(fast, role, payload, odds):
    assert fast(role, payload, odds) == wire._record_python(role, payload, odds)


def test_wire_unknown_model_is_rejected(fast):
    with pytest.raises(ValueError, match="absent"):
        fast("hand", {"id": "CARD.UNREGISTERED_TEST_CARD"})


@pytest.mark.parametrize("role, payload, odds", [
    ("action/play_card", {
        "hits": 3, "enemy_hp_after": 213, "poison_lethal": False, "skills": 2,
        "_schema12_overrides": {"hits": None, "enemy_hp_after": 211, "lethal": True},
    }, None),
    ("macro", {
        "public_odds": {"z": [4.5, 0, -0.5], "a": True},
        "_schema12_overrides": {"public_odds": {"a": 5.0, "z": [None, 42]}, "nested": [1, 2]},
    }, None),
    ("event_odds", {"id": "test", "probability": 0.123456}, {"test": 0.123457}),
    ("event_odds", {"id": "test", "probability": 0.123456}, {}),
    ("enemy", {"target_index": 1, "schema12_target_index": 2, "second_boss_id": "unseen"}, None),
    ("action/end_turn", {"hits": 2**70, "damage": -2**45, "net_damage": -64, "hp": 256}, None),
])
def test_wire_revised_sketch_and_fp32_rounding(fast, role, payload, odds):
    assert fast(role, payload, odds) == wire._record_python(role, payload, odds)


def test_group_cache_keeps_only_owned_results(fast):
    model = next(name for name in wire.MODEL_IDS if name.startswith("CARD."))
    cards = [{"id": model, "stats": {"damage": 7}}]
    models = wire.Models()
    original = models.group("draw_pile", cards)
    for damage in range(8, 15):
        cards[0]["stats"]["damage"] = damage
        observed = models.group("draw_pile", cards)
        assert observed == wire.model_record("pile_card", cards[0]) != original
    cards[0]["stats"]["damage"] = 7
    assert models.group("draw_pile", cards) == original
    assert models.group("draw_pile", []) == b""


def test_cache_key_order_types_and_large_int(fast):
    assert wire._cache_key({"a": 1, "b": 2}) != wire._cache_key({"b": 2, "a": 1})
    assert len({wire._cache_key({"x": x}) for x in (True, 1, 1.0, "1", 2**90)}) == 5
    with pytest.raises(ValueError, match="Nonfinite"):
        wire._freeze({"nested": [None, float("inf")]})


@pytest.mark.parametrize("name, legacy_repeat, enemy_name, reviving", [
    ("STRIKE_SILENT", None, "DUMMY", False),
    ("DEADLY_POISON", None, "DUMMY", False),
    ("DISMANTLE", None, "DUMMY", False),
    ("SKEWER", 1, "DUMMY", False),
    ("STRIKE_SILENT", None, "DECIMILLIPEDE_SEGMENT", False),
    ("STRIKE_SILENT", None, "DUMMY", True),
])
def test_preview_matches_independent_actions(name, legacy_repeat, enemy_name, reviving):
    hit = dict(target_index=0, damage=7, repeat=2)
    if legacy_repeat is not None:
        hit["schema12_legacy_repeat"] = legacy_repeat
    card = dict(id="CARD." + name, type="Attack", cost=1, index=0, damage_by_target=[hit])
    target = dict(id="MONSTER." + enemy_name, index=0, hp=10, block=0)
    other = dict(id="MONSTER." + enemy_name, index=1, hp=10, block=0, is_reviving=reviving)
    state = dict(decision="combat_play", energy=3, player=dict(hp=31, block=0),
                 hand=[card], enemies=[target, other])
    bound = dict(card=card, target=target, damage_on_target=hit)
    old_hit = hit if legacy_repeat is None else dict(hit, repeat=legacy_repeat)
    old_bound = dict(bound, card=dict(card, damage_by_target=[old_hit]), damage_on_target=old_hit)
    old = wire.previous.Effects(wire.live_enemy_view(state)).action("play_card", old_bound)
    new = wire.Effects(state).action("play_card", bound)
    observed = wire.PreviewCorrections(state).action("play_card", bound)
    delta = observed.pop("_schema12_overrides", {})
    assert observed.pop("poison_lethal") == new.pop("poison_lethal")
    assert observed == old
    assert delta == {key: new.get(key) for key in old.keys() | new.keys() if old.get(key) != new.get(key)}


@pytest.fixture(scope="module")
def fast_frame(fast):
    if not hasattr(wire._CODEC, "board_frame"):
        pytest.skip("Build the v3 actor wire")
    return wire._CODEC.board_frame


def test_history_frame_matches_reference(fast_frame):
    import struct

    first = wire.record("player", {"hp": 42, "block": 0})
    second = wire.record("enemy", {"hp": 3, "block": 1})
    groups = [[first, second], first + second, [second]]
    for n in range(wire.base.HISTORY_LIMIT + 3):
        hist = wire.CommandHistory([("end_turn", {"phase": "combat_play", "n": i}) for i in range(n)])
        prefix, latest = hist.packed12()
        counts = [2, 2, 1] + ([1] if latest else [])
        for combat in (False, True):
            header = wire.base.HEADER.pack(combat, len(counts), len(prefix) // wire.RECORD.size)
            sizes = struct.pack(f"<{len(counts)}H", *counts)
            expected = b"".join((header, sizes, prefix, first, second, first, second, second, latest))
            assert fast_frame(combat, groups, hist) == expected
            assert fast_frame(combat, groups, hist) == expected
    assert len(groups) == 3


def test_fast_frame_rejects_bad_dimensions(fast_frame):
    commands = [("end_turn", None, None)]
    args = (True, [], commands, lambda *_: b"bad", wire.RECORD.size, wire._AGE_OFFSET)
    with pytest.raises(ValueError):
        wire._native.board_frame(*args, wire._AGES)
    with pytest.raises(ValueError):
        wire._native.board_frame(*args, ())
    with pytest.raises(ValueError):
        fast_frame(False, [b"bad"], None)
    with pytest.raises(ValueError):
        fast_frame(False, [b""] * 65536, None)


def test_native_payload_preserves_typed_order_and_mutations(fast_frame):
    import marshal

    item = dict(id="CARD.MALAISE", type="Skill", keywords=["Sly"], stats={"X": 1, "STR": False},
                vars={"str": 2, "Count": 0}, upgraded=False, max_hp=9, hp=4,
                retain_this_turn=True, enchantment_state={"Amount": 2.0}, damage_by_target=[{"damage": 5}])

    def check():
        expected = wire._model_payload_python(item)
        assert marshal.dumps(wire.model_payload(item), 2) == marshal.dumps(expected, 2)
        key = wire.base.freeze(expected)
        assert marshal.dumps(wire._unfreeze(key), 2) == marshal.dumps(wire.base.unfreeze(key), 2)

    check()
    item["keywords"][:] = ["Exhaust", "Unplayable", "Ethereal"]
    item["upgrades"] = 1
    for value in (False, True, 0, 1, 0.0, -0.0, -65, -64, 255, 256, 2**70):
        item["stats"]["X"] = value
        check()
    item.update(id="CARD.CASCADE", after_upgrade=None)
    check()
    item.clear()
    item.update(id="MONSTER.TEST", is_reviving=True, targetable=False, hp=0, max_hp=25)
    check()


@pytest.fixture(scope="module")
def prepared(fast):
    if not hasattr(wire._native, "bind"):
        pytest.skip("Optional v4 codec")
    return wire._native


def test_prepared_actions_preserve_shape_duplicates_and_failure_order(prepared):
    from types import SimpleNamespace
    import numeric

    def action(**args):
        return SimpleNamespace(kind="play_card", args=args)

    card = dict(index=1, damage_by_target=[dict(target_index=2, damage=7)])
    enemy = dict(index=2, id="MONSTER.TEST")
    board = dict(hand=[card], enemies=[enemy])
    one = action(card_index=1, target_index=2)
    same = action(target_index=2, card_index=1)
    for value in (1, 1.0, True):
        actions = [one, same, action(card_index=value, target_index=2)]
        bounds, keys = prepared.bind(board, actions, numeric._repeated_wire)
        assert bounds == [numeric.candidate_fields(board, a) for a in actions]
        assert len(keys) == len({numeric.wire([a.kind, a.args]) for a in actions})
        assert bounds[0]["target"] is enemy
        assert bounds[0]["damage_on_target"] is card["damage_by_target"][0]
        assert "damage_by_target" not in bounds[0]["card"]
    with pytest.raises(ValueError, match="invalid entity binding"):
        prepared.bind(board, [one, same, action(card_index=9)], numeric._repeated_wire)


def test_target_rules_replay_in_order_with_current_values(prepared):
    import copy

    nested = [0.25, 2.75, -3.0, 0.125, True] * 8
    rule = {"id": "TEST", "moves": [{"hits": nested}, {"hits": [2, 1]}]}
    data = {"nested": [0.05, 0.25], "target_rule": rule, "more": [4.1, 5.2],
            "_schema12_overrides": {"target_rule": copy.deepcopy(rule)}}
    for value in (False, 1, 1.5, None, 2**80, -0.0, "test"):
        nested[0] = value
        for _ in range(2):
            assert prepared.pack("action/play_card", data) == wire._record_python("action/play_card", data)
        rule["moves"].reverse()


def test_prepared_discard_uses_current_order_multiplicity_and_types(prepared):
    first = {"id": "CARD.DEFEND_SILENT", "stats": {"block": 5}}
    other = {"id": "CARD.STRIKE_SILENT", "stats": {"damage": 6}}
    for field in (5, 6, "6", False, 2**40):
        first["stats"]["block"] = field
        for cards in ([first, first, other], [other, first], [first], []):
            assert prepared.Models().group("discard_pile", cards) == wire.Models().group("discard_pile", cards)


@pytest.mark.parametrize("name", ["DEADLY_POISON", "SKEWER", "STRIKE_SILENT", "DISMANTLE"])
def test_compiled_preview_tracks_mutated_combat(prepared, name):
    import marshal

    hit = dict(target_index=0, damage=7, repeat=2)
    card = dict(id="CARD." + name, type="Attack", cost=1, index=0, damage_by_target=[hit])
    target = dict(id="MONSTER.DUMMY", index=0, hp=10, block=0, powers=[])
    other = dict(id="MONSTER.DUMMY", index=1, hp=10, block=0)
    state = dict(decision="combat_play", energy=3, max_energy=3, player=dict(hp=31, block=0),
                 hand=[card], enemies=[target, other])
    for i in range(4):
        other["is_reviving"] = bool(i % 2)
        hit["schema12_legacy_repeat"] = i
        target["powers"] = [{"id": "POWER.ARTIFACT_POWER", "amount": i}]
        for kind, bound in (("play_card", dict(card=card, target=target, damage_on_target=hit)), ("end_turn", {})):
            observed = prepared.PreviewCorrections(state).action(kind, bound)
            expected = wire.PreviewCorrections(state).action(kind, bound)
            assert marshal.dumps(observed, 2) == marshal.dumps(expected, 2)
