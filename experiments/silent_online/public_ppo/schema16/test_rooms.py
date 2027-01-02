from itertools import permutations
from pathlib import Path

import pytest

from . import encounters as pools, events
from .deck import Card
from .host_reference import inspect


def opening(name, i=0):
    return {"enemies": [{"id": "MONSTER." + m} for m in reversed(pools.openings(name)[i])]}


def test_host_reference_when_available():
    folder = Path("artifacts/v114-parity-inspect")
    if not folder.is_dir():
        pytest.skip("Offline decompilation is optional")
    assert inspect(folder) == pools.ROOMS


def test_scripted_openings_do_not_overlap_normal_rosters():
    cases = (
        ("PUNCH_CONSTRUCT", 2, "PUNCH_OFF"),
        ("WRIGGLER", 4, "DENSE_VEGETATION"),
        ("FAKE_MERCHANT_MONSTER", 1, "FAKE_MERCHANT"),
        ("MYSTERIOUS_KNIGHT", 1, "THE_LANTERN_KEY"),
        *((f"BATTLE_FRIEND_V{i}", 1, "BATTLEWORN_DUMMY") for i in range(1, 4)),
    )
    for monster, n, event in cases:
        initial = dict(enemies=[{"id": "MONSTER." + monster}] * n, round=1)
        assert pools.event_parent(initial) == event and pools.recognize(initial) is None
        assert pools.event_parent(dict(initial, round=3)) is None
        assert pools.event_parent(dict(round=3, public_combat_history=[initial])) == event
    assert pools.event_parent(opening("PUNCH_CONSTRUCT_NORMAL")) is None


def test_catalog_rosters_and_random_variants():
    assert len(pools.HALLS) == 56 and len(pools.ELITES) == 12
    assert len(events.NAMES) == 62
    for name in (*pools.HALLS, *pools.ELITES):
        for i in range(len(pools.openings(name))):
            assert pools.recognize({"combat_state": opening(name, i)}) == name
    assert pools.recognize({"enemies": [{"id": "MONSTER.PUNCH_CONSTRUCT"}] * 2}) is None
    assert pools.recognize({"enemies": [{"id": "MONSTER.NIBBIT"}] * 2}) == "NIBBITS_NORMAL"
    assert pools.recognize({"enemies": [{"id": "MONSTER.NIBBIT"}]}) == "NIBBITS_WEAK"
    assert (
        pools.recognize({"enemies": [{"id": "MONSTER.CORPSE_SLUG"}] * 3}) == "CORPSE_SLUGS_NORMAL"
    )
    assert pools.recognize({"enemies": [{"id": "MONSTER.AXEBOT"}]}) == "AXEBOTS_NORMAL"
    assert len(pools.openings("RUBY_RAIDERS_NORMAL")) == 10


def test_training_history_uses_the_opening_even_when_first_visible_board_has_survivors():
    initial = dict(opening("NIBBITS_NORMAL"), round=1)
    later = dict(opening("NIBBITS_WEAK"), round=3)
    assert pools.recognize(later) is None
    assert pools.recognize(dict(initial, public_combat_history=[initial])) == "NIBBITS_NORMAL"
    assert (
        pools.recognize(dict(combat_state=later, public_combat_history=[initial, later]))
        == "NIBBITS_NORMAL"
    )
    assert pools.recognize(dict(later, public_combat_history=[later])) is None


@pytest.mark.parametrize("act", pools.ACTS)
def test_per_destination_identity_mass_and_partial_zeros(act):
    p = pools.Encounters(act)
    info = pools.ACTS[act]
    for kind in ("Monster", "Elite"):
        branch = {
            "next.Monster": 0.1 if kind == "Monster" else 0,
            "next.Elite": 1 if kind == "Elite" else 0,
        }
        out = p.immediate(branch, p.describe())
        assert sum(out.values()) == pytest.approx(sum(branch.values()))
        assert all(out["fight.p." + k] == 0 for k in info["normal"])
        assert all(
            out["fight.p." + k] == branch["next.Elite"] / len(info["elite"]) for k in info["elite"]
        )
    out = p.immediate({"next.Elite": 0}, {})
    assert set(out) == {"fight.p." + k for k in info["elite"]}


@pytest.mark.parametrize("act", pools.ACTS)
@pytest.mark.parametrize("elite", (False, True))
def test_pools_visitation_tag_fallback_recycling_and_wrap(act, elite):
    tracker = pools.Encounters(act)
    spec = pools.ACTS[act]
    limit = 15 if elite else spec["rooms"]
    room, group = ("Elite", "elite") if elite else ("Monster", "hallway")
    observed = []
    remaining = set()
    for i in range(limit):
        if not remaining or (not elite and i == spec["weak_quota"]):
            source = "elite" if elite else "weak" if i < spec["weak_quota"] else "normal"
            remaining = set(spec[source])
        bag = tracker.bag(elite)
        assert not bag.wrapped
        assert set(bag.remaining) == remaining
        last = observed[-1] if i else None
        allowed = {
            k
            for k in remaining
            if k != last and not (set(pools.TAGS.get(k, ())) & set(pools.TAGS.get(last, ())))
        } or remaining
        assert set(bag.allowed) == allowed
        assert sum(bag.probabilities().values()) == pytest.approx(1)
        ctx = tracker.describe()
        assert ctx[group + ".count"] == i
        assert ctx["weak_remaining"] == max(0, spec["weak_quota"] - (0 if elite else i))
        assert set(ctx) <= set(pools.CONTEXT_FIELDS)
        key = sorted(allowed)[0]
        assert ctx["fight.next." + key] == 1 / len(allowed)
        remaining.remove(key)
        observed.append(key)
        tracker.observe(room, opening(key))
    assert tracker.bag(elite).wrapped
    assert tracker.bag(elite).probabilities() == {observed[0]: 1}
    tracker.observe(room, opening(observed[0]))
    assert tracker.bag(elite).probabilities() == {observed[1]: 1}


@pytest.mark.parametrize("act", pools.ACTS)
@pytest.mark.parametrize("elite", (False, True))
def test_all_opening_prefixes_and_first_bag_boundary(act, elite):
    # Enumerate every reachable weak prefix and every first elite cycle.
    # Compute the next distribution by counting independent permutations
    # of the eligible subset, also at the transition into the regular bag.
    info = pools.ACTS[act]
    initial = info["elite" if elite else "weak"]
    limit = len(initial) if elite else info["weak_quota"]
    room = "Elite" if elite else "Monster"
    prefixes = [pools.Encounters(act)]
    for depth in range(limit + 1):
        assert prefixes
        following = []
        for tracker in prefixes:
            known = tracker.elite if elite else tracker.hallway
            unused = set(initial) - set(known)
            if depth == limit:
                unused = set(info["elite" if elite else "normal"])
            last = known[-1] if known else None
            legal = {
                k
                for k in unused
                if k != last
                and not set(pools.ROOMS["tags"].get(k, ())).intersection(
                    pools.ROOMS["tags"].get(last, ())
                )
            } or unused
            probabilities = tracker.bag(elite).probabilities()
            assert set(probabilities) == legal
            if depth == limit and not elite:
                assert all(p == 1 / len(legal) for p in probabilities.values())
                continue
            orders = tuple(permutations(legal))
            for candidate in legal:
                count = sum(x[0] == candidate for x in orders)
                assert probabilities[candidate] == count / len(orders)
                if depth < limit:
                    child = pools.Encounters(act, tracker.hallway[:], tracker.elite[:])
                    child.observe(room, opening(candidate))
                    following.append(child)
        prefixes = following


def test_tag_boundary_and_unknown_prefix_are_conservative():
    tracker = pools.Encounters("Hive")
    tracker.observe("Monster", opening("TUNNELER_WEAK"))
    tracker.observe("Monster", opening("BOWLBUGS_WEAK"))
    ctx = tracker.describe()
    assert ctx["fight.next.BOWLBUGS_NORMAL"] == 0
    assert ctx["fight.next.SLUMBERING_BEETLE_NORMAL"] == 0
    assert ctx["fight.remaining.SLUMBERING_BEETLE_NORMAL"] == 1
    assert ctx["fight.next.THE_OBSCURA_NORMAL"] == 1 / 8
    tracker.observe("Monster", {"enemies": []})
    assert tracker.bag() is None and tracker.bag(True)
    assert tracker.describe()["hallway.count"] == 3
    assert "fight.seen.MYTES_NORMAL" not in tracker.describe()
    tracker = pools.Encounters.start("Hive", False)
    tracker.observe("Elite", opening("ENTOMANCER_ELITE"))
    ctx = tracker.describe()
    assert ctx["fight.seen.ENTOMANCER_ELITE"] == 1 and "elite.count" not in ctx
    assert not any(key.startswith("fight.next") for key in ctx)
    assert "weak_remaining" not in ctx
    assert pools.Encounters("Factory").describe() == {}


def test_equal_tags_override_only_if_no_remaining_valid():
    # The last two regular encounters can share a tag.
    info = pools.ACTS["Overgrowth"]
    prefix = (
        info["weak"][:3]
        + [e for e in info["normal"] if e not in ("FLYCONID_NORMAL", "SLIMES_NORMAL")]
        + ["FLYCONID_NORMAL"]
    )
    assert pools.Encounters("Overgrowth", prefix).bag().probabilities() == {"SLIMES_NORMAL": 1}


@pytest.mark.parametrize("elite", [False, True])
def test_impossible_repeat_invalidates_only_its_own_bag(elite):
    p = pools.Encounters("Hive")
    key = p.bag(elite).allowed[0]
    for _ in range(2):
        p.observe("Elite" if elite else "Monster", opening(key))
    assert p.bag(elite) is None and p.bag(not elite) is not None
    assert p.describe()["fight.seen." + key] == 2
    assert "fight.next." + key not in p.describe()
    with pytest.raises(ValueError, match="reset"):
        p.identify("Overgrowth")


def test_trade_lower_and_upper_bounds_and_private_eligibility():
    known = dict(id="RELIC.AKABEKO", status="Normal")
    dynamic = dict(id="RELIC.LIZARD_TAIL", status="Normal")
    assert events._trade(None, 1) is None
    assert events._trade([known], 1)
    assert events._trade([dict(known, status="Disabled")], 1) is None
    assert events._trade([dict(known, status="UsedUp")], 1) is False
    assert events._trade([dynamic], 1) is None
    assert events._trade([dict(dynamic, is_used_up=False)], 1)
    assert events._trade([dict(dynamic, is_used_up=True)], 1) is False
    private = dict(id="RELIC.CURSED_KETTLE", status="Normal")
    assert events._trade([known, private], 2) is None
    assert events._trade([known, private], 3) is False
    assert events.gates(
        "Hive", player(relics=[known], potions=[dict(id="POTION.FIRE_POTION")]), 1, (), None
    )["RANWID_THE_ELDER"]


def player(**kwargs):
    return dict(hp=35, max_hp=70, gold=100, potions=[], relics=[]) | kwargs


def test_event_gates_unknown_and_eligibility_changes():
    cards = (Card("CARD.STRIKE_SILENT"), Card("CARD.DEFEND_SILENT")) * 2
    history = events.Events()
    ctx = history.describe("Overgrowth", player(), 4, cards)
    assert ctx["event.eligible.MORPHIC_GROVE"] == ctx["event.allowed.UNREST_SITE"] == 1
    assert ctx["event.eligible.SLIPPERY_BRIDGE"] == 0
    assert ctx["event.next.MORPHIC_GROVE"] == 1 / ctx["events.eligible"]
    assert sum(v for k, v in ctx.items() if k.startswith("event.next.")) == pytest.approx(1)
    history.observe("MORPHIC_GROVE", ctx)
    second = history.describe("Overgrowth", player(), 5, cards)
    assert second["event.remaining.MORPHIC_GROVE"] == 0
    assert second["event.next.MORPHIC_GROVE"] == 0
    assert second["event.next.UNREST_SITE"] == 1 / second["events.eligible"]
    prior = history.exchangeable.copy()
    history.observe("UNREST_SITE", second | {"event.eligible.SLIPPERY_BRIDGE": 1})
    assert history.exchangeable == prior - {"UNREST_SITE"}
    later = history.describe("Overgrowth", player(gold=150), 7, cards)
    assert later["event.allowed.SLIPPERY_BRIDGE"] == 1
    assert "event.allowed.LUMINOUS_CHOIR" not in later
    assert later["event.next.UNREST_SITE"] == 0
    assert "event.next.SLIPPERY_BRIDGE" not in later
    assert later["events.observed"] == later["events.seen"] == 2
    history.enter(True)
    next_act = history.describe("Hive", player(), 1, cards)
    assert next_act["events.observed"] == 2 and next_act["events.seen"] == 0
    assert set(later) <= set(events.CONTEXT_FIELDS)
    assert not events.gates("Hive", player(), 3, cards[:3], None)["AMALGAMATOR"]
    assert events.gates("Hive", player(), 3, cards, None)["AMALGAMATOR"]
    assert events.gates("Underdocks", player(), 6, cards, None)["PUNCH_OFF"]
    assert not events.gates("Underdocks", player(), 5, cards, None)["PUNCH_OFF"]
    assert not events.gates(
        "Underdocks", player(), 5, (Card("CARD.STRIKE_SILENT", enchant="SHARP"),), None
    )["SPIRALING_WHIRLPOOL"]


def test_event_pets_ancients_shared_historical_visits_and_lantern():
    history = events.Events()
    initial = history.describe("Overgrowth", player(), 2, (Card("CARD.BYRDONIS_EGG"),))
    assert initial["event.eligible.BYRDONIS_NEST"] == 0
    history.observe("BRAIN_LEECH", initial)
    history.enter(True)
    next_act = history.describe(
        "Hive", player(potions=[{"id": "POTION.FOUL_POTION"}], gold=0), 1, ()
    )
    assert next_act["event.remaining.BRAIN_LEECH"] == 0
    assert next_act["event.eligible.FAKE_MERCHANT"] == 1
    assert next_act["event.eligible.STONE_OF_ALL_TIME"] == 1
    history.ancient = "TANX"
    forced = history.describe("Glory", player(), 6, (Card("CARD.LANTERN_KEY"),))
    assert forced["event.allowed.SHRINE_OF_THE_WARLORD"] == 0
    assert forced["event.allowed.WAR_HISTORIAN_REPY"] == 0
    assert forced["event.next.WAR_HISTORIAN_REPY"] == 1
    assert forced["event.next.ROUND_TEA_PARTY"] == 0
    history = events.Events(complete=False, act_complete=False)
    partial = history.describe("Hive", player(), 6, ())
    assert partial["events.observed"] == 0 and "events.seen" not in partial
    assert "events.remaining" not in partial and "event.eligible.BUGSLAYER" not in partial
    assert not any(key.startswith("event.next.") for key in partial)
    history.enter(True)
    later = history.describe("Glory", player(), 6, ())
    assert later["event.eligible.ROUND_TEA_PARTY"] == 1
    assert "event.eligible.THIS_OR_THAT" not in later
