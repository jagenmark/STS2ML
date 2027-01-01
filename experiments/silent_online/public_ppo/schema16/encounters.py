"""Visible first-frame inference for vanilla, fully unlocked, solo v114.

The static catalog is extracted from ActModel.GenerateRooms and subclasses.
Only names in an observed opening roster are used to identify a fight.
"""

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
import json

from .base import manifest
from .host_reference import CATALOG

ROOMS = json.loads(CATALOG.read_bytes())
if ROOMS["game"] != manifest.GAME:
    raise RuntimeError("Host and S16 room catalog disagree")
ACTS = ROOMS["acts"]
TAGS = {key: frozenset(tags) for key, tags in ROOMS["tags"].items()}
HALLS = tuple(sorted(k for a in ACTS.values() for k in a["weak"] + a["normal"]))
ELITES = tuple(sorted(k for a in ACTS.values() for k in a["elite"]))
CONTEXT_FIELDS = (
    "weak_quota",
    "weak_remaining",
    *(
        f"{group}.{key}"
        for group in ("hallway", "elite")
        for key in (
            "count",
            "observed",
            "remaining",
            "choices",
            "recycles",
            "wrapped",
            "unidentified",
        )
    ),
    *(
        f"fight.{key}.{name}"
        for key in ("in_act", "seen", "remaining", "allowed", "next")
        for name in (*HALLS, *ELITES)
    ),
)
ACTION_FIELDS = tuple("fight.p." + k for k in (*HALLS, *ELITES))

# Encounter.GenerateMonsters. AllPossibleMonsters also includes mid-fight
# summons, and misses multiplicities and some random subsets.
_COUNT = {
    "INKLETS_NORMAL": 3,
    "NIBBITS_NORMAL": 2,
    "CORPSE_SLUGS_NORMAL": 3,
    "CORPSE_SLUGS_WEAK": 2,
    "PHANTASMAL_GARDENERS_ELITE": 4,
    "TOADPOLES_WEAK": 2,
    "TWO_TAILED_RATS_NORMAL": 3,
    "CHOMPERS_NORMAL": 2,
    "EXOSKELETONS_NORMAL": 4,
    "EXOSKELETONS_WEAK": 3,
    "MYTES_NORMAL": 2,
    "SCROLLS_OF_BITING_NORMAL": 4,
    "SCROLLS_OF_BITING_WEAK": 3,
}
_SOLO = {
    "FOGMOG_NORMAL": "FOGMOG",
    "PHROG_PARASITE_ELITE": "PHROG_PARASITE",
    "GREMLIN_MERC_NORMAL": "GREMLIN_MERC",
    "LIVING_FOG_NORMAL": "LIVING_FOG",
    "OVICOPTER_NORMAL": "OVICOPTER",
    "THE_OBSCURA_NORMAL": "THE_OBSCURA",
}
_SMALL = ("LEAF_SLIME_S", "TWIG_SLIME_S")
_MEDIUM = ("LEAF_SLIME_M", "TWIG_SLIME_M")


def openings(key):
    monsters = ROOMS["monsters"][key]
    if key in _SOLO:
        return [(_SOLO[key],)]
    if len(monsters) == 1:
        return [tuple(monsters) * _COUNT.get(key, 1)]
    if key == "RUBY_RAIDERS_NORMAL":
        return list(combinations(monsters, 3))
    if key == "BOWLBUGS_NORMAL" or key == "BOWLBUGS_WEAK":
        workers = [m for m in monsters if m != "BOWLBUG_ROCK"]
        return [
            ("BOWLBUG_ROCK", *pair)
            for pair in combinations(workers, 1 if key.endswith("WEAK") else 2)
        ]
    if key == "SLIMES_WEAK":
        return [(*_SMALL, m) for m in _MEDIUM]
    if key == "SLITHERING_STRANGLER_NORMAL":
        return [
            ("SLITHERING_STRANGLER", *others)
            for others in (
                ("SNAPPING_JAXFRUIT",),
                *((m,) for m in _MEDIUM),
                *combinations_with_replacement(_SMALL, 2),
            )
        ]
    if key == "FLYCONID_NORMAL":
        return [("FLYCONID", m) for m in _MEDIUM]
    if key == "CONSTRUCT_MENAGERIE_NORMAL":
        return [("PUNCH_CONSTRUCT", "CUBEX_CONSTRUCT", "CUBEX_CONSTRUCT")]
    return [tuple(monsters)]


def _rosters():
    result = {}
    for key in (*HALLS, *ELITES):
        for roster in openings(key):
            signature = tuple(sorted("MONSTER." + m for m in roster))
            if signature in result:
                raise RuntimeError("Ambiguous opening roster")
            result[signature] = key
    return result


_OPENING = _rosters()

# All five v114 scripted event encounters have opening multisets distinct
# from the standard bags. This can identify a parent omitted on a nested
# or restored combat, even if it shares a monster with a normal hallway.
_SCRIPTED = {
    ("MONSTER.PUNCH_CONSTRUCT",) * 2: "PUNCH_OFF",
    ("MONSTER.WRIGGLER",) * 4: "DENSE_VEGETATION",
    ("MONSTER.FAKE_MERCHANT_MONSTER",): "FAKE_MERCHANT",
    ("MONSTER.MYSTERIOUS_KNIGHT",): "THE_LANTERN_KEY",
    **{(f"MONSTER.BATTLE_FRIEND_V{i}",): "BATTLEWORN_DUMMY" for i in range(1, 4)},
}
SCRIPTED_EVENTS = frozenset(_SCRIPTED.values())
if _OPENING.keys() & _SCRIPTED.keys():
    raise RuntimeError("Ambiguous scripted combat")


def _signature(state):
    board = state.get("combat_state") or state
    # TrainingSupport appends an opening snapshot even on the first frame.
    # A lone survivor in a later board does not prove a weak encounter.
    history = state.get("public_combat_history") or board.get("public_combat_history")
    if history:
        board = history[0]
    if board.get("round", 1) not in (0, 1):
        return None
    return tuple(sorted(e.get("id") or "" for e in board.get("enemies") or ()))


def recognize(state):
    return _OPENING.get(_signature(state))


def event_parent(state):
    return _SCRIPTED.get(_signature(state))


@dataclass(frozen=True)
class Bag:
    remaining: tuple
    allowed: tuple
    recycles: int
    wrapped: bool = False

    def probabilities(self):
        return {key: 1 / len(self.allowed) for key in self.allowed}


@lru_cache(maxsize=1024)
def _bag(act, elite, prefix):
    """The host refills on empty, excludes the previous identity and tags,
    then falls back to the remaining bag if no candidate passes. The host
    pre-generates a finite sequence and cycles that sequence thereafter.
    """
    info = ACTS[act]
    n = len(prefix)
    limit = 15 if elite else info["rooms"]
    quota = 0 if elite else info["weak_quota"]
    if n >= limit:
        key = prefix[n % limit]
        return Bag((key,), (key,), n // limit, True) if key else None
    weak = n < quota
    pool = info["elite" if elite else "weak" if weak else "normal"]
    cycles, used = divmod(n if weak else n - quota, len(pool))
    recent = prefix[n - used :]
    if None in recent or (n and not prefix[-1]):
        return None
    remaining = tuple(name for name in pool if name not in recent)
    if len(remaining) != len(pool) - used:
        return None
    last = prefix[-1] if prefix else None
    tags = TAGS.get(last, frozenset())
    allowed = tuple(k for k in remaining if k != last and tags.isdisjoint(TAGS.get(k, ())))
    return Bag(remaining, allowed or remaining, cycles)


@dataclass
class Encounters:
    act: str | None
    hallway: list = field(default_factory=list)
    elite: list = field(default_factory=list)
    hallway_known: bool = True
    elite_known: bool = True

    @classmethod
    def start(cls, act, complete):
        return cls(act, hallway_known=complete, elite_known=complete)

    def bag(self, elite=False):
        if self.act not in ACTS or not (self.elite_known if elite else self.hallway_known):
            return None
        return _bag(self.act, elite, tuple(self.elite if elite else self.hallway))

    def observe(self, room, state):
        if room not in ("Monster", "Elite"):
            return
        elite = room == "Elite"
        self._append(elite, recognize(state))

    def identify(self, name):
        """Validate earlier public openings when act metadata arrives late."""
        if self.act is not None and self.act != name:
            raise ValueError("Public act changed without a reset")
        self.act = name
        hallway, elite = self.hallway, self.elite
        self.hallway, self.elite = [], []
        for is_elite, prefix in ((False, hallway), (True, elite)):
            for key in prefix:
                self._append(is_elite, key)

    def _append(self, elite, key):
        if self.act not in ACTS:
            names = ELITES if elite else HALLS
            (self.elite if elite else self.hallway).append(key if key in names else None)
            return
        info = ACTS[self.act]
        if key not in (info["elite"] if elite else info["normal"] + info["weak"]):
            key = None
        current = self.bag(elite)
        if key and current and key not in current.allowed:
            # A missing prefix or nonstandard rule invalidates only this pool.
            if elite:
                self.elite_known = False
            else:
                self.hallway_known = False
        (self.elite if elite else self.hallway).append(key)

    def describe(self):
        if self.act not in ACTS:
            return {}
        return dict(_context(
            self.act, tuple(self.hallway), tuple(self.elite), self.hallway_known, self.elite_known
        ))

    def _describe(self):
        info = ACTS[self.act]
        out = {"weak_quota": info["weak_quota"]}
        if self.hallway_known:
            out["weak_remaining"] = max(0, info["weak_quota"] - len(self.hallway))
        for group, names, prefix, known in (
            ("hallway", info["weak"] + info["normal"], self.hallway, self.hallway_known),
            ("elite", info["elite"], self.elite, self.elite_known),
        ):
            out[group + ".observed"] = len(prefix)
            out[group + ".unidentified"] = prefix.count(None)
            counts = Counter(prefix)
            if known:
                out[group + ".count"] = len(prefix)
            bag = self.bag(group == "elite")
            if bag:
                out[group + ".remaining"] = len(bag.remaining)
                out[group + ".choices"] = len(bag.allowed)
                out[group + ".recycles"] = bag.recycles
                out[group + ".wrapped"] = bag.wrapped
                probs = bag.probabilities()
            for name in names:
                out["fight.in_act." + name] = 1
                if counts[name] or (known and not counts[None]):
                    out["fight.seen." + name] = counts[name]
                if bag:
                    out["fight.remaining." + name] = int(name in bag.remaining)
                    out["fight.allowed." + name] = int(name in bag.allowed)
                    out["fight.next." + name] = probs.get(name, 0)
        return out

    def immediate(self, branch, context):
        """Only direct map fights. A Monster roll can consume a weak encounter."""
        if self.act not in ACTS:
            return {}
        spec = ACTS[self.act]
        result = {}
        for room, names in (("Monster", spec["weak"] + spec["normal"]), ("Elite", spec["elite"])):
            probability = branch.get("next." + room)
            for name in names:
                conditional = context.get("fight.next." + name)
                if probability == 0 or conditional == 0:
                    result["fight.p." + name] = 0
                elif probability is not None and conditional is not None:
                    result["fight.p." + name] = probability * conditional
        return result


@lru_cache(maxsize=128)
def _context(act, hallway, elite, hallway_known, elite_known):
    """Pool contents can stay fixed for several menus. Never retain a lane."""
    snapshot = Encounters(act, hallway, elite, hallway_known, elite_known)
    return tuple(snapshot._describe().items())
