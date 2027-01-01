"""Event gates for the next public room, before any future purchases or heals."""

from dataclasses import dataclass, field
from functools import lru_cache

from .base import manifest
from .encounters import ACTS, ROOMS

SHARED = frozenset(ROOMS["shared"])
NAMES = tuple(sorted(SHARED.union(*(act["events"] for act in ACTS.values()))))
CONTEXT_FIELDS = (
    "events.observed",
    "events.seen",
    "events.remaining",
    "events.eligible",
    "events.unresolved",
    *(
        f"event.{key}.{name}"
        for key in ("remaining", "seen", "allowed", "eligible", "next")
        for name in NAMES
    ),
)
ACTION_FIELDS = tuple("event.p." + name for name in NAMES)
_PETS = {"RELIC.BYRDINE", "RELIC.BYRDPIP", "RELIC.PAELS_LEGION", "RELIC.WUPPY"}
_TRADE = frozenset(ROOMS["trade"])
_DYNAMIC = frozenset(ROOMS["dynamic"])
_UNKNOWN = frozenset(ROOMS["unknown_trade"])


def _all(*values):
    return False if False in values else None if None in values else True


def _any(*values):
    return True if True in values else None if None in values else False


def _trade(relics, need):
    if relics is None:
        return None
    known = unknown = 0
    for r in relics:
        key = r["id"].removeprefix("RELIC.")
        if r.get("is_used_up") or r.get("status") == "UsedUp":
            continue
        if key in _UNKNOWN:
            unknown += 1
        elif key in _TRADE:
            # Melted relics are disabled. Disabled can have other causes.
            if r.get("status") in (None, "Disabled") or (key in _DYNAMIC and "is_used_up" not in r):
                unknown += 1
            else:
                known += 1
    return True if known >= need else False if known + unknown < need else None


@lru_cache(maxsize=256)
def _deck_gates(cards):
    if cards is None:
        return (None,) * 6
    removable = basic = strikes = defends = spiral = fit = souls = 0
    for c in cards:
        words = c.keywords
        is_basic = manifest.CATALOG[c.key]["rarity"] == "Basic"
        strike = is_basic and c.key.startswith("CARD.STRIKE_")
        defend = is_basic and c.key.startswith("CARD.DEFEND_")
        if "Eternal" not in words and c.removable is not False:
            removable += 1
            basic += is_basic
            strikes += strike
            defends += defend
        normal = c.type in ("Attack", "Skill", "Power") or c.key == "CARD.MAD_SCIENCE"
        if normal and not c.enchant and "Unplayable" not in words:
            fit += 1
            spiral += strike or defend
            souls += "Exhaust" in words
    return removable, bool(basic), min(strikes, defends) >= 2, bool(spiral), bool(fit), bool(souls)


def gates(act, player, floor, cards, ancient):
    """The host calls IsAllowed before appending the destination history entry.
    In act one TotalFloor at that point equals the *current* act floor.
    """
    number = ACTS[act]["number"]
    hp, cap, gold = (player.get(k) for k in ("hp", "max_hp", "gold"))
    belt, relics = player.get("potions"), player.get("relics")
    pet = _any(
        None if relics is None else any(r["id"] in _PETS for r in relics),
        None if cards is None else any(c.key == "CARD.BYRDONIS_EGG" for c in cards),
    )
    removable, basic, amalgam, spiral, fit, souls = _deck_gates(cards)

    def at_least(value, n):
        return None if value is None else value >= n

    def wounded(percent):
        return None if hp is None or cap is None else hp * 100 <= cap * percent

    def other_ancient(name):
        return None if not ancient else ancient != name

    pot = None if belt is None else bool(belt)
    hundred = at_least(gold, 100)
    without_pet = None if pet is None else not pet
    return {
        "BYRDONIS_NEST": without_pet,
        # The relic grab bag is private. Affording it is necessary, not sufficient.
        "LUMINOUS_CHOIR": _all(at_least(gold, 149), None),
        "MORPHIC_GROVE": _all(hundred, at_least(removable, 2)),
        "UNREST_SITE": wounded(70),
        "WHISPERING_HOLLOW": at_least(gold, 44),
        "WOOD_CARVINGS": basic,
        "ENDLESS_CONVEYOR": at_least(gold, 120),
        "PUNCH_OFF": at_least(floor, 6),
        "SPIRALING_WHIRLPOOL": spiral,
        "TRASH_HEAP": at_least(hp, 6),
        "WATERLOGGED_SCRIPTORIUM": at_least(gold, 55),
        "WUPPY_IN_TROUBLE": _all(without_pet, at_least(hp, 1)),
        "AMALGAMATOR": amalgam,
        "COLOSSAL_FLOWER": at_least(hp, 19),
        "FIELD_OF_MAN_SIZED_HOLES": fit,
        "ZEN_WEAVER": at_least(gold, 125),
        "GRAVE_OF_THE_FORGOTTEN": souls,
        "ROUND_TEA_PARTY": at_least(hp, 12),
        "SHRINE_OF_THE_WARLORD": other_ancient("TANX"),
        "THERMAE_NONUPEIPE": _all(at_least(gold, 176), wounded(75), other_ancient("NONUPEIPE")),
        "BRAIN_LEECH": number < 3,
        "CRYSTAL_SPHERE": _all(hundred, number > 1),
        "DOLL_ROOM": number == 2,
        "MUSEUM_OF_TORTURE": number == 2,
        "FAKE_MERCHANT": _all(
            number > 1,
            _any(
                hundred,
                None if belt is None else any(p["id"] == "POTION.FOUL_POTION" for p in belt),
            ),
        ),
        "POTION_COURIER": number > 1,
        "RANWID_THE_ELDER": _all(number > 1, _trade(relics, 1), hundred, pot),
        "RELIC_TRADER": _all(number > 1, _trade(relics, 5)),
        "ROOM_FULL_OF_CHEESE": number < 3,
        "SLIPPERY_BRIDGE": _all(_any(number > 1, at_least(floor, 7)), at_least(removable, 1)),
        "STONE_OF_ALL_TIME": _all(number == 2, pot),
        "SYMBIOTE": number > 1,
        "TEA_MASTER": _all(number < 3, at_least(gold, 150)),
        "THE_FUTURE_OF_POTIONS": None if belt is None else len(belt) >= 2,
        "THE_LEGENDS_WERE_TRUE": _all(
            number == 1, None if cards is None else bool(cards), at_least(hp, 10)
        ),
        "WAR_HISTORIAN_REPY": False,
        "WELCOME_TO_WONGOS": _all(number == 2, hundred),
    }


@dataclass
class Events:
    seen: set = field(default_factory=set)
    complete: bool = True
    act_complete: bool = True
    ancient: str | None = None
    pulled: bool = False
    # In a shuffled list previously allowed, unvisited identities remain
    # exchangeable. Newly eligible ones may already have been skipped.
    exchangeable: set | None = None

    def enter(self, complete):
        self.act_complete = complete
        self.ancient = None
        self.pulled = False
        self.exchangeable = None

    def observe(self, identity, previous=None):
        self.pulled = True
        if not identity or identity not in NAMES:
            self.complete = self.act_complete = False
            self.exchangeable = set()
            return
        self.seen.add(identity)
        possible = {k for k in NAMES if (previous or {}).get("event.eligible." + k)}
        if self.exchangeable is not None:
            possible.intersection_update(self.exchangeable)
        self.exchangeable = possible - self.seen

    def describe(self, act, player, floor, cards):
        if act not in ACTS:
            return {}
        allowed = gates(act, player, floor, cards, self.ancient)
        forced = (
            act == "Glory" and cards is not None and any(c.key == "CARD.LANTERN_KEY" for c in cards)
        )
        return dict(_context(
            act, tuple(allowed.items()), forced, cards is not None, frozenset(self.seen),
            self.complete, self.act_complete, self.pulled, frozenset(self.exchangeable or ()),
        ))

    def _describe(self, act, allowed, forced, known_deck):
        names = (*ACTS[act]["events"], *ROOMS["shared"])
        out, eligible = {}, set()
        remaining = unresolved = missing = 0
        for key in names:
            seen = key in self.seen
            if seen or (self.act_complete and (self.complete or key not in SHARED)):
                out["event.seen." + key] = int(seen)
                out["event.remaining." + key] = int(not seen)
                remaining += not seen
                present = not seen
            else:
                present = None
                missing += 1
            gate = allowed.get(key, True)
            if gate is not None:
                out["event.allowed." + key] = int(gate)
            result = _all(gate, present)
            if result is None:
                unresolved += 1
            else:
                out["event.eligible." + key] = int(result)
                if result:
                    eligible.add(key)
        out["events.observed"] = len(self.seen)
        out["events.eligible"] = len(eligible)
        out["events.unresolved"] = unresolved
        if not missing:
            out["events.seen"] = len(names) - remaining
            out["events.remaining"] = remaining
        if forced:
            for key in names:
                out["event.next." + key] = int(key == "WAR_HISTORIAN_REPY")
        elif eligible and (act != "Glory" or known_deck):
            uniform = not unresolved and (
                len(eligible) == 1
                or (
                    self.act_complete
                    and (not self.pulled or eligible <= (self.exchangeable or set()))
                )
            )
            for key in names:
                if out.get("event.eligible." + key) == 0:
                    out["event.next." + key] = 0
                elif uniform:
                    out["event.next." + key] = 1 / len(eligible)
        return out


@lru_cache(maxsize=128)
def _context(act, gates, forced, known_deck, seen, complete, act_complete, pulled, exchangeable):
    # Actual gate results include the effects of the current inventory, HP,
    # gold and ancient. Snapshot the two mutable identity sets by value.
    snapshot = Events(seen, complete, act_complete, pulled=pulled, exchangeable=exchangeable)
    return tuple(snapshot._describe(act, dict(gates), forced, known_deck).items())
