"""Card-level evidence and additive deck features on top of immutable S15 records.

Counts describe cards with a mechanic, not the number of times it will fire.
A value and its unresolved count are a lower bound and its uncertainty. A
delta in unresolved is signed too. Missing deck data is represented by absence.
"""

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import json

from .base import calc, manifest, projection, static_prior
from .host_reference import CARD_RULES

FLAGS = json.loads(CARD_RULES.read_bytes())
_BLOCK = frozenset(FLAGS["gains_block"])
_VARIABLE_BLOCK = frozenset(FLAGS["unknown_block_flag"])
_DIRECT = {metric: frozenset(names) for metric, names in FLAGS["direct"].items()}

MECHANICS = (
    "draw",
    "discard",
    "shivs",
    "shiv_payoff",
    "scaling",
    "block",
    "poison",
    "weak",
    "vulnerable",
    "artifact_strip",
    "energy",
)
TYPES = ("attack", "skill", "power", "curse", "status", "quest")
COSTS = ("cost_0", "cost_1", "cost_2", "cost_3", "cost_4plus", "cost_x", "unplayable")
COUNTS = (
    *MECHANICS,
    *TYPES,
    *COSTS,
    "upgraded",
    "upgradeable",
    "aoe",
    "retain",
    "innate",
    "exhaust",
    "ethereal",
    "sly",
    "enchanted",
    "afflicted",
    "self_weak",
    "energy_loss",
)
SUMMARY = (
    "size",
    *COUNTS,
    *("unresolved." + k for k in COUNTS),
    *("known." + k for k in MECHANICS),
)
EGGS = {"RELIC.MOLTEN_EGG": "Attack", "RELIC.TOXIC_EGG": "Skill", "RELIC.FROZEN_EGG": "Power"}

# v114 Models.Cards. The empty set is an explicit negative review. Do not
# infer trigger semantics from localized mentions or a generic "Cards" var.
_REVIEWED = {
    "ASCENDERS_BANE": (),
    "DAZED": (),
    "INJURY": (),
    "WOUND": (),
    "DOUBT": ("self_weak",),
    "VOID": ("energy_loss",),
    "AMNESIA": ("energy_loss",),
    "BYRDONIS_EGG": (),
    "BYRD_SWOOP": (),
    "DOWSING": (),
    "LANTERN_KEY": (),
    "TACTICIAN": ("energy",),
    "REFLEX": ("draw",),
    "ACCURACY": ("shiv_payoff", "scaling"),
    "BURNING_PACT": ("draw",),
    "DAGGER_THROW": ("draw", "discard"),
    "HIDDEN_DAGGERS": ("discard", "shivs"),
    "FOOTWORK": ("scaling",),
    "CALTROPS": ("scaling",),
    "MAUL": ("scaling",),
}
# Reviewed positive triggers in the corresponding v114 Cards and Powers
# classes. This does not resolve other unreviewed mechanics on those cards.
_POSITIVE = {
    "draw": {"CALCULATED_GAMBLE", "EXPERTISE", "PREDATOR", "TOOLS_OF_THE_TRADE", "DEMESNE"},
    "energy": {"AUTOMATION", "COMPOST", "DEMESNE", "FRIENDSHIP", "ORBIT", "PYRE", "YAH"},
    "discard": {"CALCULATED_GAMBLE", "SHADOW_STEP", "STORM_OF_STEEL", "TOOLS_OF_THE_TRADE"},
    "shivs": {
        "BLADE_OF_INK",
        "BLADE_SYMPHONY",
        "FAN_OF_KNIVES",
        "INFINITE_BLADES",
        "LEADING_STRIKE",
        "STORM_OF_STEEL",
        "UP_MY_SLEEVE",
    },
    "shiv_payoff": {"KNIFE_TRAP", "PHANTOM_BLADES"},
    "scaling": {
        "ABRASIVE",
        "AFTERIMAGE",
        "ENVENOM",
        "INFINITE_BLADES",
        "SERPENT_FORM",
        "SNEAKY",
        "SPEEDSTER",
        "TOOLS_OF_THE_TRADE",
    },
    "block": {"AFTERIMAGE", "SNEAKY"},
    "poison": {"CONCOCT", "CORROSIVE_WAVE", "ENVENOM", "NOXIOUS_FUMES"},
    "artifact_strip": {"FLANKING", "PIERCING_WAIL"},
}
_MODIFIERS = {
    "ADROIT",
    "SWIFT",
    "ROYALLY_APPROVED",
    "INKY",
    "STEADY",
    "GOOPY",
    "SOULS_POWER",
    "TEZCATARAS_EMBER",
    "NIMBLE",
    "SHARP",
    "SLITHER",
    "SLUMBERING_ESSENCE",
    "SOWN",
    "MOMENTUM",
    "CLONE",
    "CORRUPTED",
    "GLAM",
    "IMBUED",
    "INSTINCT",
    "PERFECT_FIT",
    "SPIRAL",
    "VIGOROUS",
}
_WORDS = ("Unplayable", "Innate", "Retain", "Exhaust", "Ethereal", "Sly", "Eternal")
_TAGS = {k: projection.tag("keywords", k) for k in _WORDS}
_DISABLED = projection.tag("status", "Disabled")
_CREATED_TYPES = {k: projection.tag("type", k) for k in ("Attack", "Skill", "Power")}


@dataclass(frozen=True, slots=True)
class Card:
    """Only public values relevant to these counts enter the bounded cache."""

    key: str | None
    level: int | None = 0
    kind: str | None = None  # Known pool for a still-unrevealed transform.
    cost: int | None = None
    x: bool | None = None
    words: frozenset = frozenset()
    stats: frozenset = frozenset()
    enchant: str | None = None
    amount: int | None = None
    disabled: bool = False
    affliction: str | None = None
    next_cost: int | None = None
    added: frozenset = frozenset()
    removed: frozenset = frozenset()
    removable: bool | None = None
    uncertain_upgrade: bool = False

    @classmethod
    def read(cls, row):
        fields = calc.values(row)
        mod = next((c for c in row.children if c.relation == "enchantment"), None)
        aff = next((c for c in row.children if c.relation == "affliction"), None)
        words = {k for k, tag in _TAGS.items() if tag in row.tags}
        if fields.get("is_unplayable"):
            words.add("Unplayable")
        for field, word in (
            ("retain_this_turn", "Retain"),
            ("exhaust_on_next_play", "Exhaust"),
            ("sly_this_turn", "Sly"),
        ):
            if fields.get(field):
                words.add(word)
        # A shop price isn't a card cost. Use the projected card preview.
        cost = fields.get("displayed_cost", fields.get("nominal_cost"))
        actual = None
        if row.identity == "CARD.MAD_SCIENCE":
            actual = next((kind for kind, tag in _CREATED_TYPES.items() if tag in row.tags), None)
        return cls(
            row.identity,
            row.prior.level,
            kind=actual,
            cost=cost,
            x=fields.get("costs_x"),
            words=frozenset(words),
            stats=frozenset(
                k.split(".", 1)[1]
                for k, v in fields.items()
                if k.startswith(("stats.", "enhanced_stats.")) and v > 0
            ),
            enchant=mod.identity.removeprefix("ENCHANTMENT.") if mod else None,
            amount=mod.fields.get("amount") if mod else None,
            disabled=bool(mod and _DISABLED in mod.tags),
            affliction=aff.identity if aff else None,
            next_cost=fields.get("upgrade.cost"),
            added=frozenset(
                k for k in _WORDS if manifest.VOCAB.get("added_keywords:" + k) in row.tags
            ),
            removed=frozenset(
                k for k in _WORDS if manifest.VOCAB.get("removed_keywords:" + k) in row.tags
            ),
            removable=(
                False
                if fields.get("is_unremovable")
                else bool(fields["is_removable"])
                if "is_removable" in fields
                else None
            ),
        )

    @property
    def type(self):
        if not self.key or self.key == "CARD.MAD_SCIENCE":
            return self.kind
        return manifest.CATALOG[self.key]["type"]

    @property
    def keywords(self):
        words = set(static_prior.variant(self.key, self.level)["keywords"]) | self.words
        if self.enchant == "ROYALLY_APPROVED":
            words.update(("Innate", "Retain"))
        elif self.enchant == "STEADY":
            words.add("Retain")
        elif self.enchant == "GOOPY":
            words.add("Exhaust")
        elif self.enchant == "SOULS_POWER":
            words.discard("Exhaust")
        elif self.enchant == "TEZCATARAS_EMBER":
            words.add("Eternal")
        return words

    def upgrade(self):
        model = manifest.CATALOG[self.key]
        if self.level >= model["max"]:
            return self
        old = static_prior.variant(self.key, self.level)
        new = static_prior.variant(self.key, self.level + 1)
        cost = self.next_cost
        if cost is None and self.cost is not None and self.cost != old["cost"]:
            cost = max(0, self.cost + new["cost"] - old["cost"])
        return replace(
            self,
            level=self.level + 1,
            cost=cost,
            x=None,
            next_cost=None,
            words=(self.words - frozenset(old["keywords"]) | self.added) - self.removed,
            stats=self.stats.difference(old["stats"]),
            added=frozenset(),
            removed=frozenset(),
        )

    def with_egg(self, relics):
        if self.key == "CARD.MAD_SCIENCE" and self.type is None and not self.level:
            if all(egg in relics for egg in EGGS):
                return self.upgrade()
            return replace(self, uncertain_upgrade=any(egg in relics for egg in EGGS))
        if self.key and any(k in relics and self.type == t for k, t in EGGS.items()):
            # MoltenEgg checks level < 1 even on the repeatable Dingy Dagger.
            if self.type != "Attack" or self.level == 0:
                return self.upgrade()
        return self

    def acquired(self, relics):
        new = self.with_egg(relics)
        if new.key == "CARD.MAD_SCIENCE" and "RELIC.FRESNEL_LENS" in relics and not new.enchant:
            if new.type == "Skill":
                return replace(new, enchant="NIMBLE", amount=2)
            return new if new.type else replace(new, enchant="MAYBE_NIMBLE")
        if (
            "RELIC.FRESNEL_LENS" in relics
            and new.key
            and not new.enchant
            and new.type in ("Attack", "Skill", "Power")
        ):
            if new.key in _BLOCK:
                return replace(new, enchant="NIMBLE", amount=2)
            if new.key in _VARIABLE_BLOCK:
                return replace(new, enchant="MAYBE_NIMBLE")
        return new


@lru_cache(maxsize=4096)
def evidence(card):
    """Immutable positive and unresolved fields for exactly one physical copy."""
    if card.key is None:
        known = {"size"}
        unresolved = set(COUNTS)
        if card.type is not None:
            unresolved.difference_update(TYPES)
            if card.type in ("Curse", "Status"):
                known.add(card.type.lower())
            elif card.type == "Normal":
                # Ordinary random replacements are attacks, skills or powers.
                unresolved.update(("attack", "skill", "power"))
            else:
                raise ValueError("Unreviewed transformation pool")
        if card.level is not None:
            unresolved.remove("upgraded")
            if card.level:
                known.add("upgraded")
        return tuple(sorted(known)), tuple(sorted(unresolved))
    model = manifest.CATALOG[card.key]
    v = static_prior.variant(card.key, card.level)
    name = card.key.removeprefix("CARD.")
    ops = set(static_prior.OPS.get(name, "").split())
    prior = static_prior.priors(card.key, card.level)[0]
    stats = {k for k, value in v["stats"].items() if value > 0} | card.stats
    known = {"size", *_REVIEWED.get(name, ())}
    if card.type is not None:
        known.add(card.type.lower())
    known.update(k for k, members in _POSITIVE.items() if name in members)
    known.update(k for k, members in _DIRECT.items() if card.key in members)
    if card.key in _BLOCK or (name == "MAD_SCIENCE" and card.type == "Skill"):
        known.add("block")
    words = card.keywords
    for key in ("draw", "discard", "shivs", "shiv_payoff", "scaling"):
        if prior.value(key):
            known.add(key)
    # An Energy variable can denote a cost threshold or a penalty. A
    # conditional rider such as Mad Science cannot be inferred from its ID.
    if "block" in stats and name != "MAD_SCIENCE":
        known.add("block")
    if name not in ("DOUBT", "MAD_SCIENCE"):
        known.update(k for k in ("weak", "poison", "vulnerable") if k + "power" in stats)
    if "malaise" in ops:
        known.add("weak")
    if "vulnerable" in ops:
        known.add("vulnerable")
    unresolved = set()
    if name == "MAD_SCIENCE" and card.type is None:
        unresolved.update(("attack", "skill", "power"))
    for enchant, key in (
        ("ADROIT", "block"),
        ("SWIFT", "draw"),
        ("SOWN", "energy"),
        ("MOMENTUM", "scaling"),
    ):
        if card.enchant != enchant or (card.disabled and enchant in ("SWIFT", "SOWN")):
            continue
        if card.amount is None:
            if key not in known:
                unresolved.add(key)
        elif card.amount > 0:
            known.add(key)
    if card.enchant == "INKY":
        known.add("weak")
    if known & {"weak", "poison", "vulnerable"} or ops & {"strip", "strangle"}:
        known.add("artifact_strip")
    known.update(k.lower() for k in words if k in _WORDS)
    if card.enchant in ("UNRESOLVED", "MAYBE_NIMBLE"):
        unresolved.add("enchanted")
    elif card.enchant:
        known.add("enchanted")
    if card.affliction:
        known.add("afflicted")
    if card.uncertain_upgrade:
        unresolved.update(("upgraded", "upgradeable"))
    else:
        if card.level:
            known.add("upgraded")
        if card.level < model["max"]:
            known.add("upgradeable")
    if model["target"] == "AllEnemies":
        known.add("aoe")
    cost = v["cost"] if card.cost is None else card.cost
    if card.enchant == "TEZCATARAS_EMBER":
        cost = 0
    if "Unplayable" not in words:
        if v["x"] if card.x is None else card.x:
            known.add("cost_x")
        elif cost >= 0:
            known.add("cost_4plus" if cost >= 4 else f"cost_{int(cost)}")
        else:
            unresolved.update(COSTS)
    if (
        (not ops and name not in _REVIEWED)
        or card.affliction
        or (card.enchant and card.enchant not in _MODIFIERS and card.enchant != "MAYBE_NIMBLE")
    ):
        unresolved.update(set(MECHANICS) - known)
    if card.enchant == "UNRESOLVED":
        unresolved.update({"retain", "innate", "exhaust"} - known)
    return tuple(sorted(known & set((*COUNTS, "size")))), tuple(sorted(unresolved))


def counts(cards):
    """The input is a public multiset of (Card, signed multiplicity) pairs."""
    out = Counter()
    for card, n in cards:
        positive, unresolved = evidence(card)
        for k in positive:
            out[k] += n
        for k in unresolved:
            out["unresolved." + k] += n
    for k in MECHANICS:
        out["known." + k] = out["size"] - out["unresolved." + k]
    return out


@lru_cache(maxsize=256)
def _deck(items):
    result = counts(items)
    return tuple(result[k] for k in SUMMARY)


def summarize(cards):
    # Return a fresh mapping even on a hit. Never cache a mutable host row.
    key = tuple(Counter(cards).items())
    return dict(zip(SUMMARY, _deck(key), strict=True))
