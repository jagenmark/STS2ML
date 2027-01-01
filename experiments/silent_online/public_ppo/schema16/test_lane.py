from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from . import greedy, offline
from .base import calc, projection, routes
from .observation import Frame, Lane, commands
from .potions import Offer
from .test_inventory import merchant, removals
from .test_travel import frame, node

if "." in __package__:
    from ..schema15.tests.fixtures import fight, macro_states
else:
    from schema15.tests.fixtures import fight, macro_states


def battle(state, monster="NIBBIT", room="Monster", floor=2, count=1):
    return dict(
        decision="combat_play",
        player=deepcopy(state["player"]),
        energy=3,
        round=1,
        hand=[],
        enemies=[
            dict(index=i, id="MONSTER." + monster, hp=30, max_hp=30, intents=[])
            for i in range(count)
        ],
        context=dict(state["context"], floor=floor, room_type=room),
    )


def prize(state):
    return dict(
        decision="card_reward",
        player=deepcopy(state["player"]),
        context=state["context"],
        cards=[dict(id="CARD.SURVIVOR")],
        can_skip=True,
    )


def with_context(state, room="Monster", floor=2):
    return dict(state, context=dict(act=1, floor=floor, room_type=room, act_name="Overgrowth"))


def test_history_digest_matches_original_canonical_snapshot_without_aliases():
    from dataclasses import asdict
    import hashlib
    from . import history, shop

    def original(h):
        ev = asdict(h.events)
        ev["seen"] = sorted(ev["seen"])
        if ev["exchangeable"] is not None:
            ev["exchangeable"] = sorted(ev["exchangeable"])
        legacy = h.legacy
        if legacy:
            legacy = dict(
                act=legacy.act, compass=legacy.compass, boss=legacy.boss,
                memory=asdict(legacy.memory) if legacy.memory else None,
            )
        data = dict(
            version=history.VERSION, game=history.manifest.GAME, fresh=h.fresh, events=ev,
            replacement=h.replacement, same_room=h.same_room, legacy=legacy,
        )
        for key in ("pools", "map", "drops", "visit", "arrival", "reward", "merchant"):
            obj = getattr(h, key)
            data[key] = asdict(obj) if obj is not None else None
        return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()

    def check(h):
        raw = original(h)
        saved = h.snapshot()
        assert saved == dict(payload=json.loads(raw), sha256=hashlib.sha256(raw).hexdigest())
        assert saved["sha256"] == h.digest() == history.History.restore(saved).digest()
        saved["payload"]["drops"]["seen"]["edited"] = 1
        assert h.digest() == saved["sha256"] and "edited" not in h.drops.seen

    check(history.History.partial())
    lane = Lane.new_game()
    state = frame()
    opening = battle(state)
    d = lane.observe(Frame(state))
    lane.history.map.undeclared = object()
    check(lane.history)
    lane.advance(d, 0, opening)
    check(lane.history)
    lane.observe(Frame(opening))
    check(lane.history)
    h = lane.history
    h.events.exchangeable = {"z", "a"}
    h.merchant = shop.Pending("card", (shop.Stock("attack", 20),), 20, True, 50, None)
    check(h)
    before = h.digest()
    h.map.opening = not h.map.opening
    assert h.digest() != before
    h.drops.raw = float("nan")
    with pytest.raises(ValueError):
        h.digest()


def test_hidden_fields_cannot_change_observations_histories_or_grouped_receipts():
    class Forbidden:
        def fail(self, *args, **kwargs):
            raise AssertionError("A private value was read")

        __bool__ = __repr__ = __str__ = __eq__ = __iter__ = __hash__ = __getitem__ = fail

    hidden = dict.fromkeys(
        (
            "seed",
            "private",
            "rng",
            "rng_state",
            "future_ids",
            "future_rewards",
            "next_roll",
            "hidden_draw_order",
            "save",
            "act_list",
            "schema12_end_combat_hp",
            "schema12_enemy_hp_loss",
            "schema12_target_index",
            "schema12_legacy_repeat",
            "instance_id",
            "guid",
            "deck_index",
            "save_id",
            "handle",
        ),
        Forbidden(),
    )
    strike = dict(id="CARD.STRIKE_SILENT")
    for clean in (
        frame(deck=[strike]),
        merchant("BING_BONG", "LUCKY_FYSH"),
        removals([strike, strike]),
        battle(frame()),
        *macro_states(),
    ):
        state = deepcopy(clean)
        state.update(hidden)
        state["player"].update(hidden)
        for owner in (state, state["player"]):
            for field in ("cards", "deck", "relics", "potions", "enemies", "choices"):
                for row in owner.get(field, ()):
                    row.update(hidden)
        base, extended = Lane.new_game(), Lane.new_game()
        original, changed = base.observe(Frame(clean)), extended.observe(Frame(state))
        assert original == changed
        assert base.snapshot() == extended.snapshot()
        assert offline.fingerprint(original) == offline.fingerprint(changed)
        scores = [0.0] * len(original.base.menu)
        assert offline.evaluate(Frame(clean), original, scores, grouped=True) == offline.evaluate(
            Frame(state), changed, scores, grouped=True
        )


@pytest.mark.parametrize("index", range(9))
def test_preserves_student_rows_commands_and_bias(index):
    source = (macro_states() + [fight()])[index]
    state = with_context(source)
    before = deepcopy(state)
    actions = commands(state)
    bias = tuple(0.1 * i for i in range(len(actions)))
    record = Frame(state, actions, bias=bias)
    base = projection.project(state, actions, calculate=True, facts=calc.Facts(), event_bias=bias)
    d = Lane().observe(record)
    assert d.base == base and state == before
    assert all(a is b for a, b in zip(d.base.bindings, base.bindings, strict=True))
    assert d.base.event_bias == base.event_bias
    assert Lane().observe(record, prepared=base).base is base
    with pytest.raises(ValueError):
        Lane().observe(replace(record, actions=commands(state)), prepared=base)
    if base.macro:
        assert len(d.actions) == len(actions)
    else:
        assert not d.actions and not d.context


def test_replay_practice_first_nested_combat_once_and_after_reward():
    state = frame()
    state["choices"][0]["type"] = "Unknown"
    opening = battle(state)
    select = dict(
        decision="card_select",
        player=state["player"],
        min_select=1,
        max_select=1,
        context=opening["context"],
        cards=[dict(id="CARD.STRIKE_SILENT")],
        combat_state=opening,
        selection_source=dict(id="CARD.DUAL_WIELD", purpose="duplicate"),
    )
    result = Frame(prize(opening), offers=(Offer(1, 2, "Monster", 1),))
    records = [
        offline.Step(Frame(state), 0, "select_map_node", {"row": 1, "col": 0}),
        offline.Step(Frame(select), 0, "select_cards", {"indices": "0"}),
        offline.Step(Frame(opening), 0, "end_turn", {}),
    ]
    lane, observed = offline.replay(records, result, fresh=True)
    assert not observed[1].base.macro and not observed[2].base.macro
    row = observed[-1].context
    assert row["hallway.count"] == row["fight.seen.NIBBITS_WEAK"] == 1
    assert row["weak_remaining"] == 2 and row["fight.next.NIBBITS_WEAK"] == 0
    assert row["path.forced_elite"] == 1 and row["path.Elite.nearest"] == 3
    assert row["drop.raw"] == pytest.approx(0.3)
    assert lane.history.map.memory.odds == (10, 4, 6)
    assert lane.history.legacy.memory.odds == (10, 4, 6)
    restored = Lane.restore(json.loads(json.dumps(lane.snapshot())))
    assert restored.observe(result).context == row
    assert restored.history.drops.rolled == 1
    assert restored.history.pools.hallway is not lane.history.pools.hallway
    practiced, series = offline.practice(result, steps=records, fresh=True)
    assert series[-1].base.mode == 0 and series[-1].context == row
    assert practiced.history.pools == lane.history.pools
    partial, (unseen,) = offline.practice(Frame(opening))
    assert unseen.base.mode == 0 and not unseen.context
    row = partial.observe(result).context
    assert "weak_remaining" not in row and "hallway.count" not in row
    assert "drop.raw" not in row and "path.paths" not in row
    assert row["fight.seen.NIBBITS_WEAK"] == 1
    with pytest.raises(ValueError, match="diverged"):
        offline.replay([replace(records[0], args={"row": 1, "col": 1})], result, fresh=True)


def test_punch_off_event_does_not_consume_hallway_bag():
    state = frame()
    state["context"]["act_name"] = "Underdocks"
    event = dict(
        macro_states()[4],
        event_id="EVENT.PUNCH_OFF",
        player=state["player"],
        context=dict(state["context"], floor=2),
    )
    lane = Lane.new_game()
    d = lane.observe(Frame(state))
    lane.advance(d, 1, event)
    # This fixture reuses a public event prompt only as a historical observation.
    lane.history.observe(event)
    opening = battle(state, "PUNCH_CONSTRUCT", count=2)
    lane.observe(Frame(opening))
    reward = lane.observe(Frame(prize(opening), offers=(Offer(1, 2, "Monster", 1),)))
    assert reward.context["fight.next.CORPSE_SLUGS_WEAK"] == 0.25
    assert reward.context["hallway.count"] == 0
    assert reward.context["event.seen.PUNCH_OFF"] == 1
    assert reward.context["drop.extras"] == 1 and reward.context["drop.raw"] == pytest.approx(0.5)
    assert lane.history.map.memory.odds == (20, 4, 3)


def test_scripted_reward_without_a_combat_menu_still_binds_the_public_parent():
    state = frame()
    state["context"]["act_name"] = "Underdocks"
    event = dict(
        macro_states()[4],
        event_id="EVENT.PUNCH_OFF",
        player=state["player"],
        context=dict(state["context"], floor=2),
    )
    lane = Lane.new_game()
    lane.advance(lane.observe(Frame(state)), 1, event)
    lane.history.observe(event)
    prefix = lane.snapshot()
    offer = Offer(1, 2, "Monster", 1, False)
    after = dict(prize(event), from_event=True)
    with pytest.raises(ValueError, match="does not match"):
        Lane.restore(prefix).observe(Frame(after, offers=(replace(offer, room="Elite"),)))
    lane = Lane.restore(prefix)
    ctx = lane.observe(Frame(after, offers=(offer,))).context
    assert ctx["drop.raw"] == pytest.approx(0.5) and ctx["drop.extras"] == 1
    assert ctx["hallway.count"] == 0 and lane.history.visit.scripted
    synthetic = dict(event, event_id="POTION_KEEP")
    lane = Lane.new_game()
    lane.advance(lane.observe(Frame(state)), 1, synthetic)
    lane.history.observe(synthetic, offers=(offer,))
    assert lane.history.visit.event is None and lane.history.drops.raw is None
    assert not lane.history.pools.hallway and not lane.history.events.complete


def test_post_reward_statue_cannot_replace_missing_precombat_inventory():
    s = frame()
    del s["player"]["relics"]
    opening = battle(s)
    reward = prize(opening)
    reward["player"]["relics"] = [dict(id="RELIC.WHITE_BEAST_STATUE")]
    lane = Lane.new_game()
    lane.advance(lane.observe(Frame(s)), 0, opening)
    prefix = lane.snapshot()
    offer = Offer(1, 2, "Monster", 1, False)
    ctx = Lane.restore(prefix).observe(Frame(reward, offers=(offer,))).context
    assert ctx["drop.raw"] == pytest.approx(0.3) and ctx["drop.forced"] == 1
    assert "drop.raw" not in Lane.restore(prefix).observe(Frame(reward)).context


def test_question_to_scripted_battle_with_missing_event_screen_and_partial_parent():
    state = frame()
    state["context"]["act_name"] = "Underdocks"
    lane = Lane.new_game()
    d = lane.observe(Frame(state))
    opening = battle(state, "PUNCH_CONSTRUCT", count=2)
    lane.advance(d, 1, opening)
    lane.observe(Frame(opening))
    assert lane.history.visit.origin == "Event" and lane.history.visit.event == "PUNCH_OFF"
    assert lane.history.pools.hallway == []
    assert lane.history.map.memory.odds == (20, 4, 3)
    restored = Lane.restore(lane.snapshot())
    row = restored.observe(Frame(prize(opening), offers=(Offer(1, 2, "Monster", 1),))).context
    assert row["drop.raw"] == pytest.approx(0.5) and row["drop.extras"] == 1
    assert row["event.seen.PUNCH_OFF"] == 1
    missing = dict(opening, round=3, from_event=True)
    lane = Lane.new_game()
    d = lane.observe(Frame(state))
    lane.advance(d, 1, missing)
    lane.observe(Frame(missing))
    row = lane.observe(Frame(prize(missing), offers=(Offer(1, 2, "Monster", 1),))).context
    assert "drop.raw" not in row and row["drop.latest_offers"] == 1
    assert row["drop.missed"] == 1 and row["hallway.count"] == 0


def test_act_transition_persists_global_data_and_resets_pools_map_and_odds():
    state = frame([[node(1, 0, "Boss")]])
    opening = battle(state, room="Boss")
    lane = Lane.new_game()
    d = lane.observe(Frame(state))
    lane.advance(d, 0, opening)
    lane.observe(Frame(opening))
    lane.observe(Frame(prize(opening), offers=(Offer(1, 2, "Boss", 0),)))
    lane.history.events.observe("BRAIN_LEECH")
    first = frame()
    first["context"].update(act=2, act_name="Hive")
    d = lane.observe(Frame(first))
    assert d.context["hallway.count"] == 0 and d.context["weak_remaining"] == 2
    assert d.context["event.remaining.BRAIN_LEECH"] == 0
    assert d.context["drop.raw"] == pytest.approx(0.5)
    assert lane.history.map.memory == routes.Memory()
    with pytest.raises(ValueError, match="rewound"):
        lane.observe(Frame(state))
    lane.reset(fresh=True)
    d = lane.observe(Frame(state))
    assert d.context["event.remaining.BRAIN_LEECH"] == 1
    assert d.context["drop.raw"] == pytest.approx(0.4)


def test_missing_previous_act_does_not_invent_complete_shared_or_potion_history():
    state = frame()
    lane = Lane.new_game()
    opening = battle(state)
    lane.advance(lane.observe(Frame(state)), 0, opening)
    lane.observe(Frame(opening))
    lane.observe(Frame(prize(opening), offers=(Offer(1, 2, "Monster", 0),)))
    lane.history.events.observe("BRAIN_LEECH")
    first = frame(deck=[dict(id="CARD.DOWSING")])
    first["context"].update(act=2, act_name="Hive")
    d = lane.observe(Frame(first))
    assert d.context["hallway.count"] == d.context["elite.count"] == 0
    assert d.context["event.remaining.BRAIN_LEECH"] == 0
    assert d.context["event.remaining.AMALGAMATOR"] == 1
    assert "event.remaining.SYMBIOTE" not in d.context
    assert "drop.raw" not in d.context and "travel.questions_to_dowsing" not in d.context
    assert lane.history.map.memory == routes.Memory()


def test_missing_receipt_is_unknown_unless_statue_already_owned():
    for active in (False, True):
        s = frame(relics=[{"id": "RELIC.WHITE_BEAST_STATUE"}] if active else [])
        lane = Lane.new_game()
        fight_state = battle(s)
        d = lane.observe(Frame(s))
        lane.advance(d, 0, fight_state)
        lane.observe(Frame(fight_state))
        outcome = prize(fight_state)
        outcome["player"]["relics"] = [{"id": "RELIC.WHITE_BEAST_STATUE"}]
        observed = lane.observe(Frame(outcome))
        assert observed.context["drop.hallway"] == 1
        assert ("drop.raw" in observed.context) == active


@pytest.mark.parametrize("statue,expected", [(True, 0.4), (False, 0.3), (None, None)])
def test_toy_box_can_melt_a_wax_statue_at_combat_end(statue, expected):
    s = frame(relics=[dict(id="RELIC.WHITE_BEAST_STATUE"), dict(id="RELIC.TOY_BOX", counter=2)])
    lane = Lane.new_game()
    opening = battle(s)
    d = lane.observe(Frame(s))
    assert "drop.forced" not in d.context and "drop.hallway" not in d.context
    lane.advance(d, 0, opening)
    lane.observe(Frame(opening))
    reward = prize(opening)
    captured = Offer(1, 2, "Monster", 1, statue)
    lane = Lane.restore(lane.snapshot())
    lane.observe(Frame(reward, offers=(captured,)))
    lane = Lane.restore(lane.snapshot())
    lane.observe(Frame(reward, offers=(captured,)))
    assert len(lane.history.drops.seen) == 1
    if expected is None:
        assert lane.history.drops.raw is None
    else:
        assert lane.history.drops.raw == pytest.approx(expected)


def test_capture_must_match_the_observed_public_fight():
    start = frame()
    opening = battle(start)
    lane = Lane.new_game()
    lane.advance(lane.observe(Frame(start)), 0, opening)
    lane.observe(Frame(opening))
    prefix = lane.snapshot()
    with pytest.raises(TypeError, match="generated offer"):
        lane.observe(Frame(prize(opening), offers=({},)))
    for bad in (Offer(1, 2, "Elite", 0), Offer(1, 3, "Monster", 1), Offer(2, 2, "Monster", 1)):
        with pytest.raises(ValueError, match="does not match"):
            Lane.restore(prefix).observe(Frame(prize(opening), offers=(bad,)))
    offer = Offer(1, 2, "Monster", 1)
    with pytest.raises(ValueError, match="Contradictory pre-reward"):
        Lane.restore(prefix).observe(Frame(prize(opening), offers=(replace(offer, statue=True),)))
    restored = Lane.restore(prefix)
    with pytest.raises(ValueError, match="Contradictory combat reward receipts"):
        restored.observe(Frame(prize(opening), offers=(offer, replace(offer, potions=0))))
    assert restored.snapshot() == prefix
    restored.observe(Frame(prize(opening), offers=(offer, offer)))
    assert restored.history.drops.rolled == 1
    with pytest.raises(ValueError, match="Contradictory"):
        restored.observe(Frame(prize(opening), offers=(replace(offer, potions=0),)))


def test_stale_reward_receipt_is_not_evidence_of_a_second_scripted_fight():
    s = frame()
    lane = Lane.new_game()
    opening = battle(s)
    lane.advance(lane.observe(Frame(s)), 0, opening)
    lane.observe(Frame(opening))
    offer = Offer(1, 2, "Monster", 0)
    lane.observe(Frame(prize(opening), offers=(offer,)))
    # A missing floor invalidates probabilities but never invents a second
    # combat from a replayed receipt for the prior floor.
    event = dict(
        macro_states()[4],
        event_id="EVENT.PUNCH_OFF",
        player=s["player"],
        context=dict(s["context"], floor=4),
    )
    lane.history.observe(event, offers=(offer,))
    assert not lane.history.visit.observed and not lane.history.visit.scripted
    assert lane.history.drops.rolled == 1 and lane.history.drops.extras == 0


def test_save_at_map_dispatch_opening_and_pending_merchant():
    state = frame()
    lane = Lane.new_game()
    d = lane.observe(Frame(state))
    opening = battle(state)
    lane.advance(d, 0, opening)
    saved = lane.snapshot()
    restored = Lane.restore(saved)
    restored.observe(Frame(opening))
    restored = Lane.restore(restored.snapshot())
    receipt = Offer(1, 2, "Monster", 1)
    ctx = restored.observe(Frame(prize(opening), offers=(receipt,))).context
    assert ctx["drop.raw"] == pytest.approx(0.3) and ctx["hallway.count"] == 1
    assert '"seed":' not in json.dumps(saved).lower()
    saved["payload"]["drops"]["raw"] = 0.9
    with pytest.raises(ValueError, match="Invalid S16 public prefix"):
        Lane.restore(saved)
    for bad in ({}, [], {"payload": None}, False):
        with pytest.raises(ValueError, match="Invalid S16 public prefix"):
            Lane.restore(bad)
    assert Lane.restore(None).history.drops.raw is None
    shop = with_context(merchant(), "Shop")
    prompt = with_context(removals([dict(id="CARD.SURVIVOR")] * 2), "Shop")
    prompt["player"]["gold"] = 170
    prompt["can_skip"] = True
    lane = Lane()
    start = lane.observe(Frame(shop))
    index = next(i for i, a in enumerate(start.base.menu) if a.role == "remove_card")
    lane.advance(start, index, prompt)
    restored = Lane.restore(lane.snapshot())
    choice = restored.observe(Frame(prompt))
    assert choice.actions[0]["shop.gold_after"] == 70
    assert choice.actions[-1]["shop.gold_after"] == 170
    restored.advance(choice, len(choice.actions) - 1, shop)
    assert restored.history.merchant is None
    with pytest.raises(ValueError, match="stale"):
        restored.advance(choice, 0, shop)


def test_all_macro_menus_see_same_public_frontier_and_distillation_order():
    state = frame()
    lane = Lane.new_game()
    start = lane.observe(Frame(state))
    ctx = start.context
    for sample in macro_states():
        if sample["decision"] == "map_select":
            continue
        sample = dict(sample, context=state["context"])
        sample["player"].setdefault("relics", [])
        sample["player"].update(potions=[], hp=20, max_hp=70)
        d = lane.observe(Frame(sample))
        assert d.context["path.paths"] == ctx["path.paths"] == 3
        assert d.context["path.fork_escape"] == 1
        targets = [0.1] * len(d.base.menu)
        assert offline.distill(d, d.base.bindings, targets) == (d, tuple(targets))
        if len(targets) > 1:
            with pytest.raises(ValueError):
                offline.distill(d, d.base.bindings[::-1], targets)


def test_missing_room_context_requires_the_dispatched_public_parent():
    state = frame()
    state["choices"][0]["type"] = "Unknown"
    shop = with_context(merchant(), "Shop")
    shop["player"]["deck"] = [dict(id="CARD.SURVIVOR")] * 2
    prompt = removals(shop["player"]["deck"])
    prompt["player"] = dict(shop["player"], hp=43)
    lane = Lane.new_game()
    first = lane.observe(Frame(state))
    lane.advance(first, 0, shop)
    parent = lane.observe(Frame(shop))
    i = next(i for i, row in enumerate(parent.base.menu) if row.role == "remove_card")
    lane.advance(parent, i, prompt)
    restored = Lane.restore(lane.snapshot())
    d = restored.observe(Frame(prompt))
    assert "context" not in prompt
    assert d.context["travel.hp"] == 43 and d.context["path.forced_elite"] == 1
    assert d.context["hallway.count"] == 0 and d.context["drop.known"] == 1
    assert d.actions[0]["shop.gold_after"] == 70
    standalone = Lane().observe(Frame(prompt))
    assert "path.paths" not in standalone.context and "hallway.count" not in standalone.context
    assert d.base == standalone.base
    with pytest.raises(ValueError, match="contradicts"):
        restored.observe(Frame(dict(prompt, context=dict(act=2))))


def test_missing_context_directly_after_map_command_uses_the_host_row_rule():
    state = frame()
    state["choices"][0]["type"] = "Unknown"
    shop = merchant()
    shop.pop("context", None)
    lane = Lane.new_game()
    d = lane.observe(Frame(state))
    lane.advance(d, 0, shop)
    restored = Lane.restore(lane.snapshot())
    query = restored.observe(Frame(shop))
    assert "context" not in shop and query.base == Lane().observe(Frame(shop)).base
    assert restored.history.visit.floor == 2 and restored.history.visit.origin == "Shop"
    assert query.context["travel.previous_shop"] and query.context["path.forced_elite"]
    assert query.context["drop.known"] and query.context["hallway.count"] == 0
    assert restored.history.map.memory.odds == (20, 4, 3)
    rejected = Lane.new_game()
    d = rejected.observe(Frame(state))
    with pytest.raises(ValueError, match="contradicts"):
        rejected.advance(d, 0, dict(shop, context=dict(floor=4)))
    with pytest.raises(ValueError, match="stale"):
        rejected.advance(d, 0, shop)


@pytest.mark.parametrize("event", [False, True])
def test_contextless_combat_rounds_and_reward_use_only_the_dispatched_public_origin(event):
    state = frame()
    state["context"]["act_name"] = "Underdocks" if event else "Overgrowth"
    opening = battle(state, "PUNCH_CONSTRUCT", count=2) if event else battle(state)
    if event:
        opening["event_id"] = "EVENT.PUNCH_OFF"
    reward = prize(opening)
    del opening["context"], reward["context"]
    second = dict(opening, round=2, enemies=opening["enemies"][:1])
    lane = Lane.new_game()
    lane.advance(lane.observe(Frame(state)), 1, opening)
    lane.advance(lane.observe(Frame(opening)), 0, second)
    lane = Lane.restore(lane.snapshot())
    lane.advance(lane.observe(Frame(second)), 0, reward)
    ctx = lane.observe(Frame(reward, offers=(Offer(1, 2, "Monster", int(event)),))).context
    assert ctx["path.paths"] == 1 and ctx["drop.raw"] == pytest.approx(0.5)
    assert ctx["hallway.count"] == int(not event)
    assert lane.history.visit.origin == ("Event" if event else "Monster")
    assert "context" not in reward


def test_ambiguous_or_inconsistent_public_chronology_is_rejected():
    state = frame()
    opening = battle(state)
    conflict = dict(opening, combat_state=opening, context=dict(opening["context"], floor=9))
    with pytest.raises(ValueError, match="Nested combat position"):
        Lane().observe(Frame(conflict))
    with pytest.raises(ValueError, match="number and name"):
        Lane().observe(Frame(dict(state, context=dict(state["context"], act_name="Hive"))))
    lane = Lane.new_game()
    d = lane.observe(Frame(state))
    prefix = lane.snapshot()
    with pytest.raises(ValueError, match="did not advance"):
        lane.advance(d, 0, state)
    assert lane.snapshot() == prefix
    with pytest.raises(ValueError, match="skipped a public floor"):
        lane.advance(lane.observe(Frame(state)), 1, battle(state, floor=8))
    assert lane.snapshot() == prefix
    lane = Lane.new_game()
    lane.advance(lane.observe(Frame(state)), 0, opening)
    with pytest.raises(ValueError, match="destination differs"):
        lane.observe(Frame(battle(state, floor=4)))
    lane = Lane.new_game()
    lane.observe(Frame(state))
    with pytest.raises(ValueError, match="identity changed"):
        lane.observe(Frame(dict(state, context=dict(state["context"], act_name="Underdocks"))))


def test_unresolved_question_and_missing_floors_invalidate_only_justified_history():
    state = frame()
    state["choices"][0]["type"] = "Unknown"
    lane = Lane.new_game()
    d = lane.observe(Frame(state))
    after = frame()
    after["context"].update(floor=2, room_type="Map")
    lane.advance(d, 0, after)
    query = lane.observe(Frame(after))
    assert query.context["elite.count"] == 0 and query.context["drop.known"] == 0
    assert not {"hallway.count", "weak_remaining", "events.remaining"} & query.context.keys()
    assert "next.Event" not in query.actions[1]
    lane = Lane.new_game()
    lane.observe(Frame(state))
    gap = battle(state, floor=5)
    lane.observe(Frame(gap))
    restored = Lane.restore(lane.snapshot())
    ctx = restored.observe(Frame(prize(gap), offers=(Offer(1, 5, "Monster", 1),))).context
    assert ctx["fight.seen.NIBBITS_WEAK"] == 1 and ctx["drop.known"] == 0
    assert not {"hallway.count", "elite.count", "events.seen", "path.paths"} & ctx.keys()
    old = Lane.new_game()
    d = old.observe(Frame(state))
    with pytest.raises(ValueError, match="skipped"):
        old.advance(d, 0, gap)


def test_owner_route_facts_take_precedence_and_failure_invalidates_the_old_command():
    state = frame()
    actions = commands(state)
    supplied = Frame(state, actions, facts=calc.Facts(), owner_facts=True)
    lane = Lane.new_game()
    d = lane.observe(supplied)
    assert d.base == projection.project(state, actions, calculate=True, facts=calc.Facts())
    assert d.actions[1]["next.Event"] == 0.88
    standalone = Lane.new_game().observe(replace(supplied, owner_facts=False))
    assert standalone.actions == d.actions and standalone.base != d.base
    with_prefix = [calc.values(row) for row in standalone.base.board if row.role == "map"]
    without_prefix = [calc.values(row) for row in d.base.board if row.role == "map"]
    assert with_prefix[1]["odds.Event"] == pytest.approx(2.251176)
    assert "odds.Event" not in without_prefix[1]
    with pytest.raises(ValueError, match="alignment"):
        lane.observe(replace(supplied, actions=commands(state)), prepared=d.base)
    with pytest.raises(ValueError, match="stale"):
        lane.advance(d, 0, battle(state))


def test_practice_combat_start_retains_s16_memory_without_replacing_s15_route_facts():
    state = frame()
    opening = battle(state)
    lane = Lane.new_game()
    lane.advance(lane.observe(Frame(state)), 0, opening)
    lane.observe(Frame(opening))
    prefix = offline.start_prefix(lane)
    current = frame()
    current["context"].update(floor=2, room_type="Monster")
    current["choices"] = current["map_rows"][1][:1]
    steps = (offline.Step(Frame(opening), 0, "end_turn", {}),)
    _, (_, d) = offline.practice(Frame(current), steps=steps, prefix=prefix)
    assert d.base == projection.project(
        current, d.base.bindings, calculate=True, mode=0, facts=calc.Facts()
    )
    assert d.context["hallway.count"] == 1 and d.context["path.forced_elite"] == 1


def test_grouped_decision_is_opt_in_and_receipt_is_separate(tmp_path):
    a, b = dict(id="CARD.STRIKE_SILENT"), dict(id="CARD.DEFEND_SILENT")
    public = Frame(removals([a, a, b]))
    d = Lane().observe(public)
    z = [0.0, 0.0, 0.4]
    assert offline.evaluate(public, d, z) == (2, None)
    selected, receipt = offline.evaluate(public, d, z, grouped=True)
    assert selected == 0 and receipt.baseline == 2
    path = greedy.save_receipts(tmp_path, [receipt])
    encoded = json.loads(path.read_text())
    assert encoded["rule"] == greedy.VERSION and encoded["post_bias_logits"] == z
    assert encoded["public_sha256"] == offline.fingerprint(d)
    assert offline.verify_receipt(public, d, z, encoded) == selected
    for bad in (
        dict(encoded, selected=False),
        dict(encoded, baseline=0),
        dict(encoded, groups=[]),
        dict(encoded, public_sha256=None),
        dict(encoded, extra="unknown"),
    ):
        with pytest.raises(ValueError, match="Grouped receipt"):
            offline.verify_receipt(public, d, z, bad)
    with pytest.raises(ValueError, match="Grouped receipt"):
        offline.verify_receipt(public, d, [0.0, 0.0, 0.41], encoded)
    altered = replace(d, context=dict(d.context, **{"deck.size": 4}))
    with pytest.raises(ValueError, match="Grouped receipt"):
        offline.verify_receipt(public, altered, z, receipt)
    with pytest.raises(FileExistsError):
        greedy.save_receipts(tmp_path, [receipt])


def test_sequence_bridge_and_first_map_before_event():
    state = frame()
    event = dict(macro_states()[4], context=state["context"])
    layout = dict(type="map", rows=state["map_rows"], context=state["context"])
    calls = []

    def read():
        calls.append(True)
        return layout

    bridge = offline.Student(
        project_student=projection.project, student_event=lambda s: s, read_map=read
    )
    bridge.reset(fresh=True)
    env = SimpleNamespace(source=None, event_state=lambda s: s, sequence_state=lambda s: s)
    observed = bridge.observe(
        env, SimpleNamespace(state=event, actions=commands(event)), facts=calc.Facts()
    )
    assert observed.context["path.paths"] == 3 and calls == [True]
    bridge.dispatched(0, observed.base.bindings[0])
    observed = bridge.observe(
        env, SimpleNamespace(state=state, actions=commands(state)), facts=calc.Facts()
    )
    assert observed.context["path.paths"] == 3 and calls == [True]
    with pytest.raises(ValueError):
        bridge.dispatched(0, commands(state)[0])


def test_immediate_identity_probabilities_are_distinct_from_legacy_aggregates():
    s = frame()
    d = Lane.new_game().observe(Frame(s))
    legacy = projection.project(
        s, d.base.bindings, calculate=True, facts=calc.Facts(memory=routes.Memory())
    )
    assert d.base == legacy
    aggregate = [calc.values(row) for row in d.base.board if row.role == "map"]
    assert aggregate[1]["odds.Event"] == pytest.approx(2.251176)
    assert d.actions[1]["next.Event"] == 0.88
    for row, mass in zip(d.actions, (1, 0.1), strict=True):
        assert sum(v for k, v in row.items() if k.startswith("fight.p.")) == pytest.approx(mass)
        assert row["fight.p.NIBBITS_WEAK"] == mass / 4
        assert row["drop.direct_combat"] == pytest.approx(0.4 * mass)


def test_partial_history_preserves_known_non_event_exclusions_only():
    state = frame()
    d = Lane().observe(Frame(state))
    assert d.actions[0]["event.p.MORPHIC_GROVE"] == 0
    assert "event.p.MORPHIC_GROVE" not in d.actions[1]
    assert "events.seen" not in d.context


def test_partial_history_gaps_delayed_identity_and_repeated_frame():
    s = frame()
    fight = battle(s, floor=8)
    fight["round"] = 4
    del fight["context"]["act_name"]
    lane = Lane()
    lane.observe(Frame(fight))
    first = lane.snapshot()
    lane.observe(Frame(fight))
    assert lane.snapshot() == first
    reward = prize(fight)
    reward["context"]["act_name"] = "Overgrowth"
    ctx = lane.observe(Frame(reward)).context
    assert ctx["hallway.unidentified"] == ctx["hallway.observed"] == 1
    assert "hallway.count" not in ctx and "weak_remaining" not in ctx
    assert "fight.seen.NIBBITS_WEAK" not in ctx
    assert "fight.next.NIBBITS_WEAK" not in ctx and "drop.raw" not in ctx


def test_identified_opening_survives_delayed_act_and_prefix_restore():
    fight = battle(frame(), floor=8)
    del fight["context"]["act_name"]
    lane = Lane()
    lane.observe(Frame(fight))
    prefix = json.loads(json.dumps(lane.snapshot()))
    assert lane.history.pools.act is None and lane.history.pools.hallway == ["NIBBITS_WEAK"]
    reward = prize(fight)
    reward["context"]["act_name"] = "Overgrowth"
    ctx = Lane.restore(prefix).observe(Frame(reward)).context
    assert ctx["fight.seen.NIBBITS_WEAK"] == ctx["hallway.observed"] == 1
    assert ctx["hallway.unidentified"] == 0 and "fight.next.NIBBITS_WEAK" not in ctx
    reward["context"]["act_name"] = "Underdocks"
    other = Lane.restore(prefix).observe(Frame(reward)).context
    assert other["hallway.unidentified"] == 1 and "fight.seen.NIBBITS_WEAK" not in other


def test_unobserved_opening_and_synthetic_potion_menu_are_not_scripted_events():
    s = frame()
    lane = Lane.new_game()
    d = lane.observe(Frame(s))
    fake = dict(
        decision="event_choice",
        event_id="POTION_KEEP",
        player=s["player"],
        context=battle(s)["context"],
    )
    lane.advance(d, 1, fake)
    lane.history.observe(fake, offers=(Offer(1, 2, "Monster", 1),))
    assert lane.history.visit.event is None
    assert lane.history.pools.hallway == [None] and not lane.history.pools.elite
    assert lane.history.drops.raw == pytest.approx(0.3)
    assert lane.history.map.memory.odds == (10, 4, 3)
    assert not lane.history.events.seen


def test_nested_selector_without_outer_context_and_terminal_observation():
    s = frame()
    origin = battle(s)
    child = dict(
        decision="card_select",
        player=s["player"],
        min_select=1,
        max_select=1,
        cards=[dict(id="CARD.STRIKE_SILENT")],
        combat_state=origin,
        public_combat_history=[dict(round=1, enemies=origin["enemies"])],
        selection_source=dict(id="CARD.DUAL_WIELD", purpose="duplicate"),
    )
    lane = Lane.new_game()
    initial = lane.observe(Frame(s))
    lane.advance(initial, 0, child)
    lane.observe(Frame(child))
    assert lane.history.pools.hallway == ["NIBBITS_WEAK"]
    terminal = dict(decision="game_over", context=origin["context"], player=None)
    assert lane.observe(Frame(terminal)) is None
    assert lane.history.drops.raw is None


def test_real_s15_student_bridge_and_terminal(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from schema15 import overlap_collect as s15

    student = offline.Student(project_student=s15.project_student, student_event=s15.student_event)
    student.reset(fresh=True)
    env = SimpleNamespace(source=None, sequence_state=lambda state: state)
    s = frame()
    step = SimpleNamespace(state=s, actions=commands(s))
    d = student.observe(env, step, facts=calc.Facts())
    assert d.actions[1]["next.Event"] == 0.88
    assert d.base == projection.project(s, step.actions, calculate=True, facts=calc.Facts())
    facts = calc.Facts(memory=routes.Memory(odds=(30, 2, 3)))
    alternate = offline.Student(
        project_student=s15.project_student, student_event=s15.student_event
    )
    alternate.reset(fresh=True)
    supplied = alternate.observe(env, step, facts=facts)
    assert supplied.base == projection.project(s, step.actions, calculate=True, facts=facts)
    assert supplied.actions == d.actions
    student.dispatched(0, d.base.bindings[0])
    start = battle(s)
    now = student.observe(
        env, SimpleNamespace(state=start, actions=commands(start)), facts=calc.Facts()
    )
    student.dispatched(0, now.base.bindings[0])
    final = SimpleNamespace(state=dict(decision="game_over", context=start["context"]))
    assert student.observe(None, final, facts=calc.Facts()) is None
    assert student.lane.history.pools.hallway == ["NIBBITS_WEAK"]
    student.reset()
    assert student.lane.history.pools is None and student.index is None


@pytest.mark.parametrize("opening_observed", [False, True])
def test_terminal_loss_precedes_generation_and_does_not_consume_a_potion_roll(opening_observed):
    state = frame()
    opening = battle(state)
    terminal = dict(
        decision="game_over",
        context=opening["context"],
        victory=False,
        player=dict(opening["player"], hp=0),
    )
    lane = Lane.new_game()
    lane.advance(lane.observe(Frame(state)), 0, opening if opening_observed else terminal)
    if opening_observed:
        lane.advance(lane.observe(Frame(opening)), 0, terminal)
    assert lane.observe(Frame(terminal)) is None
    drops = lane.history.drops
    assert drops.raw == pytest.approx(0.4)
    assert drops.rolled == drops.missed == 0 and not drops.seen and lane.history.reward is None


@pytest.mark.parametrize(
    "key,variable,result", [("BIRD", "BirdCard", "PECK"), ("TORUS", "ToricCard", "TORIC_TOUGHNESS")]
)
def test_public_carving_target_survives_replay_without_changing_s15(key, variable, result):
    card = dict(id="CARD.STRIKE_SILENT")
    start = frame(
        deck=[card],
        relics=[dict(id="RELIC." + r) for r in ("BING_BONG", "LUCKY_FYSH", "TOXIC_EGG")],
    )
    event = dict(
        decision="event_choice",
        event_id="EVENT.WOOD_CARVINGS",
        player=start["player"],
        context=dict(start["context"], floor=2),
        options=[
            dict(
                text_key=f"WOOD_CARVINGS.pages.INITIAL.options.{key}",
                vars={variable: result + ".title"},
            )
        ],
    )
    chooser = dict(
        decision="card_select",
        min_select=1,
        max_select=1,
        player=start["player"],
        cards=[card],
        context=event["context"],
    )
    src = dict(id="EVENT.WOOD_CARVINGS", entry="FromDeckGeneric")
    lane = Lane.new_game()
    initial = lane.observe(Frame(start))
    lane.advance(initial, 1, event)
    d = lane.observe(Frame(event))
    lane.advance(d, 0, chooser)
    lane = Lane.restore(lane.snapshot())
    d = lane.observe(Frame(chooser, source=src))
    unbound = Lane().observe(Frame(chooser, source=src))
    assert d.base == unbound.base
    assert d.actions[0]["add.unrevealed"] == 0 and unbound.actions[0]["add.unrevealed"] == 2
    assert d.actions[0]["add.gold"] == 30 and d.actions[0]["delta.size"] == 1
    assert d.actions[0]["delta.upgraded"] == (2 if key == "TORUS" else 0)
    assert "result_id" not in src
    with pytest.raises(ValueError, match="contradicts"):
        lane.observe(
            Frame(
                chooser,
                source=dict(
                    src, result_id=("CARD.PECK" if key == "TORUS" else "CARD.TORIC_TOUGHNESS")
                ),
            )
        )


def test_quest_completes_only_on_the_fourth_question():
    state = frame(
        deck=[
            dict(id="CARD.DOWSING", stats={"Rooms": 1}),
            dict(id="CARD.DOWSING", stats={"Rooms": 2}),
        ],
        relics=[dict(id="RELIC.BING_BONG"), dict(id="RELIC.LUCKY_FYSH")],
    )
    direct, unknown = Lane.new_game().observe(Frame(state)).actions
    assert "delta.size" not in direct and unknown["next.Monster"] == 0
    assert unknown["delta.skill"] == 2 and unknown["delta.quest"] == -1
    assert unknown["add.gold"] == 30 and unknown["delta.size"] == 1
    state["player"]["deck"][1].pop("stats")
    mixed = Lane.new_game().observe(Frame(state)).actions[1]
    assert mixed["next.Monster"] == 0 and "delta.size" not in mixed and "add.gold" not in mixed


def test_single_quest_with_no_public_counter_uses_only_verified_question_prefix():
    rows = [[node(i, 0, "Unknown", (i + 1, 0))] for i in range(1, 5)] + [[node(5, 0, "Boss")]]
    state = frame(rows, deck=[dict(id="CARD.DOWSING")], relics=[dict(id="RELIC.LUCKY_FYSH")])
    lane = Lane.new_game()
    for floor in range(1, 4):
        d = lane.observe(Frame(state))
        assert d.context["travel.questions_to_dowsing"] == 5 - floor
        assert "delta.size" not in d.actions[0]
        after = dict(state, context=dict(state["context"], floor=floor + 1), choices=rows[floor])
        lane.advance(d, 0, after)
        state = after
    row = Lane.restore(lane.snapshot()).observe(Frame(state)).actions[0]
    assert row["next.Monster"] == 0 and row["delta.quest"] == -1
    assert row["delta.skill"] == 1 and row["add.gold"] == 15
    assert "add.gold" not in Lane().observe(Frame(state)).actions[0]
