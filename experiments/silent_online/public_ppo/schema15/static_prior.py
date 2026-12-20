"""Immutable, level-keyed public priors from extract.ps1. No gameplay or RNG."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import struct

from .manifest import CATALOG, IDENTITIES, KEYWORDS, STATIC_GROUPS, digest

DAGGER = "CARD.DINGY_DAGGER"
MAX_LEVEL = 999_999_999


@dataclass(frozen=True)
class StaticPrior:
    identity: str
    level: int
    group: str
    row: tuple[float, ...]

    @property
    def key(self):
        return self.identity, self.level, self.group

    def value(self, name):
        i = STATIC_GROUPS[self.group].index(name)
        return self.row[i] if self.row[64 + i] else None


def variant(identity, level):
    if (
        identity not in IDENTITIES
        or type(level) is not int
        or not 0 <= level <= CATALOG.get(identity, {}).get("max", 0)
    ):
        raise ValueError(f"Unknown variant {identity}+{level}")
    m = CATALOG.get(identity, {})
    if identity == DAGGER:
        # CurrentUpgradeLevel is incremented before OnUpgrade adds 3 + level.
        return dict(m["variants"][0], stats={"damage": 7 + 3 * level + level * (level + 1) // 2})
    return m["variants"][level] if "variants" in m else m


# Catalog mechanisms that are sufficient to resolve a complete play. New
# operations must supply ordering and live preview semantics before admission.
OPS = {
    **{
        key[5:]: "damage" if key.startswith("CARD.STRIKE_") else "block"
        for key, m in CATALOG.items()
        if key.startswith(("CARD.STRIKE_", "CARD.DEFEND_")) and m["rarity"] == "Basic"
    },
    "DEFLECT": "block",
    "PREPARED": "draw discard",
    "ESCAPE_PLAN": "conditional_draw",
    "DASH": "block damage",
    "DAGGER_SPRAY": "damage",
    "NEUTRALIZE": "damage weak",
    "LEG_SWEEP": "block weak",
    "DEADLY_POISON": "poison",
    "POISONED_STAB": "damage poison",
    "CLOAK_AND_DAGGER": "block shivs",
    "BLADE_DANCE": "shivs",
    "ADRENALINE": "energy draw",
    "OUTMANEUVER": "next",
    "BACKFLIP": "block draw",
    "ACROBATICS": "draw discard",
    "SURVIVOR": "block discard",
    "SHIV": "damage",
    "BURST": "burst",
    "MALAISE": "malaise",
    "SKEWER": "damage skewer",
    "DINGY_DAGGER": "damage",
    "EXPOSE": "strip vulnerable",
    "STRANGLE": "damage strangle",
    "POUNCE": "damage free_skill",
    "SYNTHESIS": "damage free_power",
    "UNRELENTING": "damage free_attack",
    "FOOTWORK": "dexterity",
    "CALTROPS": "thorns",
    "FINESSE": "block draw",
    "FIRE_POTION": "damage",
    "BLOCK_POTION": "block",
    "ENERGY_POTION": "energy",
    "POISON_POTION": "poison",
    "WEAK_POTION": "weak",
}


def descriptors(identity, level):
    v = variant(identity, level)
    m = CATALOG.get(identity, {})
    if not identity.startswith(("CARD.", "POWER.", "POTION.", "RELIC.")) or not m:
        return {"main": {}}
    stats = v.get("stats", {})
    out = {k + "." + m[k]: 1 for k in ("type", "target", "rarity", "stack") if k in m}
    groups = {
        "main": out,
        "stats": stats,
        "hooks": dict.fromkeys(m.get("hooks", ()), 1),
        "mechanisms": dict.fromkeys(m.get("mentions", ()), 1),
    }
    for k in ("damage", "block"):
        if k in stats:
            out[k] = stats[k]

    if "hitcount" in stats:
        out.update(hits=stats["hitcount"], multi_hit=stats["hitcount"] > 1)
    if "variants" in m:
        valid = level < m["max"]
        out.update(cost=v["cost"], x=v["x"], valid_next=valid)
        out.update({k: k in v["keywords"] for k in KEYWORDS})
        if identity == DAGGER:
            out.update(fine=3 <= level < 6, pristine=level >= 6)
        if valid:
            nxt = variant(identity, level + 1)
            out["cost_delta"] = nxt["cost"] - v["cost"]
            delta = {
                k: nxt["stats"].get(k, 0) - stats.get(k, 0)
                for k in stats.keys() | nxt["stats"].keys()
            }
            groups["delta"] = delta
            for k in ("damage", "block"):
                if k in delta:
                    out[k + "_delta"] = delta[k]
            groups["keywords"] = {
                ("add." if k in nxt["keywords"] else "remove.") + k: 1
                for k in set(v["keywords"]) ^ set(nxt["keywords"])
            }
    # Reviewed effects supplement raw vars and localization mentions. Absence
    # means inapplicable/unreviewed, never a guaranteed zero in Calc.
    ops = OPS.get(identity.removeprefix("CARD."), "").split()
    if "draw" in ops or identity == "CARD.REFLEX":
        out["draw"] = stats["cards"]
    if "conditional_draw" in ops:
        out["draw"] = 1
    if "discard" in ops:
        out["discard"] = stats["cards"] if identity == "CARD.PREPARED" else 1
    if "shivs" in ops:
        out["shivs"] = stats["cards"]
    if "strip" in ops:
        groups["effects"] = dict(artifact_strip=1, vulnerable=stats["power"])
    if identity in {"CARD.ACCURACY", "POWER.ACCURACY_POWER"}:
        out["shiv_payoff"] = 1
    if identity == "CARD.ADRENALINE":
        out["energy_now"] = stats["energy"]
    if identity == "CARD.OUTMANEUVER":
        out["energy_next"] = stats["energy"]
    if "energizedenergy" in stats:
        out["energy_next"] = stats["energizedenergy"]
    if "turns" in stats:
        out["duration"] = stats["turns"]
    if identity == "CARD.BURST":
        out["burst"] = 1
    if identity in {"CARD.CATALYST", "CARD.RAMPAGE", "CARD.ACCURACY", "CARD.NOXIOUS_FUMES", DAGGER}:
        out["scaling"] = 1
    for stat in ("strength", "dexterity"):
        if stat + "power" in stats:
            n = stats[stat + "power"]
            out[stat + ("_gain" if n > 0 else "_loss")] = abs(n)
        if stat + "loss" in stats:
            out[stat + "_loss"] = stats[stat + "loss"]
    counter = groups["counter"] = {}
    if identity == "RELIC.NUNCHAKU":
        counter.update(attack_played=1, threshold=stats["cards"], gain_energy=stats["energy"])
    if identity == "RELIC.HAPPY_FLOWER":
        counter.update(player_turn_started=1, threshold=stats["turns"], gain_energy=stats["energy"])
    if identity == "RELIC.PEN_NIB":
        counter.update(attack_played=1, threshold=10, attack_damage_multiplier=2)
    return groups


def priors(identity, level=0, *, depth=0):
    if type(level) is not int or not 0 <= depth <= 2:
        raise ValueError("Invalid prior level or depth")
    rows = _rows(identity, level)
    if depth == 2 and len(rows) > 1:
        raise ValueError("Depth-2 prior cannot have additional groups")
    return rows


@lru_cache(maxsize=4096)
def _rows(identity, level):
    groups = descriptors(identity, level)
    result = []
    for group, names in STATIC_GROUPS.items():
        values = groups.get(group.partition(".")[0], {})
        if group != "main" and not values.keys() & set(names):
            continue
        x = [0.0] * 128
        for i, k in enumerate(names):
            if k in values:
                x[i], x[64 + i] = float(values[k]), 1.0
        result.append(StaticPrior(identity, level, group, tuple(x)))
    return tuple(result)


def static_table():
    """Sorted finite variants and representatives of the procedural template."""
    for identity in sorted(IDENTITIES):
        levels = (
            (0, 3, 6, MAX_LEVEL - 1, MAX_LEVEL)
            if identity == DAGGER
            else range(1 + CATALOG.get(identity, {}).get("max", 0))
        )
        for level in levels:
            yield from sorted(priors(identity, level), key=lambda p: p.group)


def static_hash():
    h = hashlib.sha256(digest(STATIC_GROUPS).encode())
    for i, p in enumerate(static_table()):
        h.update(digest((p.key, i)).encode())
        h.update(struct.pack("<128f", *p.row))
    return h.hexdigest()
