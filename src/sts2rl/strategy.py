"""Public deck, event and camp choices fitted to paired native continuations."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

from .native import legal_actions
from .deck_policy import DeckPolicy, deck_context
from .draft_v92 import bubble_reward_scores
from .encounter_draft import matchup_features
from .offer_policy import OfferModel, draft_prior, draft_prior_parts, offer_features, offer_type
from .run_policy import IDENTITY, INFERENCE_IDENTITY, _card_id, _cost, _hits, _shiv_count


def strategy_kind(state):
    if state.get("in_combat"):
        return None
    decision = state["decision"]
    if decision == "event_choice":
        if state.get("event_name") == "Neow":
            return "neow"
        if state["context"]["act"] > 1 and state["context"]["floor"] == 1:
            return "ancient"
        return "event"
    return {"card_reward": "card", "rest_site": "camp", "shop": "shop"}.get(decision)


def _deck_strength(deck):
    attacks = block = poison = shivs = discards = sly = 0
    for card in deck:
        stats = card.get("stats") or {}
        attacks += card.get("type") == "Attack"
        block += bool(stats.get("block"))
        poison += bool(stats.get("poisonpower") or stats.get("poisonperturn"))
        shivs += bool(_shiv_count(card))
        discards += "Discard" in (card.get("description") or "")
        sly += "Sly" in (card.get("keywords") or [])
    return attacks, block, poison, shivs, discards, sly


def _first_power_scaling(card, ctx, info, deck, mode):
    name = _card_id(card)
    if name != "ACCELERANT" and (mode != "scaling_powers_4" or name not in ("ACCURACY", "PHANTOM_BLADES", "INFINITE_BLADES")):
        return 0.0
    counts, copies = info
    if copies.get(name):
        return 0.0
    if name == "ACCELERANT" and not any(
        _card_id(c) != "BUBBLE_BUBBLE" and (
            (c.get("stats") or {}).get("poisonpower") or (c.get("stats") or {}).get("poisonperturn")
        ) for c in deck
    ):
        return 0.0
    if name in ("ACCURACY", "PHANTOM_BLADES") and not counts["shiv"]:
        return 0.0
    return DeckPolicy.terms(card, ctx, info)["scaling"]


def _event_terms(option, hp, maximum, gold, *, event_fixes_v4=False):
    desc = (option.get("description") or "").lower()
    var = {
        k.lower(): v for k, v in (option.get("vars") or {}).items() if isinstance(v, (int, float))
    }
    text = re.sub(r"\{(\w+)\}", lambda m: str(var.get(m[1], m[0])), desc)

    def amount(pattern):
        match = re.search(pattern, text)
        if not match:
            return 0.0
        for grp in match.groups():
            if grp is not None:
                return float(grp)
        return 0.0

    if event_fixes_v4 and ("heal to full" in text or "heal all" in text):
        heal = float(max(0, maximum - hp))
    else:
        heal = min(maximum - hp, amount(r"heal (\d+) hp"))
    hp_cost = (
        amount(r"(?:lose (\d+) hp|take (\d+) damage)")
        if event_fixes_v4
        else amount(r"lose (\d+) hp")
    )
    max_hp = (
        amount(r"(?:gain|raise your max hp by) (\d+)(?: max hp|\b)") if "max hp" in text else 0.0
    )
    gold_gain = (
        amount(r"(?:gain|obtain) (\d+) gold")
        if event_fixes_v4
        else amount(r"gain (\d+) gold")
    )
    effective_hp = hp
    if event_fixes_v4 and max_hp > 0:
        max_pos = text.find("max hp")
        take_pos = text.find("take ")
        if max_pos != -1 and (take_pos == -1 or max_pos < take_pos):
            effective_hp = hp + max_hp
    clean_desc = re.sub(r"\[/?[^\]]+\]", "", desc)
    curse_term = float(
        "curse" in desc
        or "guilty" in desc
        or (
            event_fixes_v4
            and bool(re.search(r"\b(?:add|gain|obtain|receive)\b[^.\n]*\bregret\b", clean_desc))
        )
    )
    return {
        "heal": heal / 12,
        "hurt": hp_cost / 12,
        "danger": float(hp_cost > 0 and hp_cost >= effective_hp),
        "maxhp": (max_hp - amount(r"lose (\d+) max hp")) / 8,
        "gold": (
            gold_gain
            - amount(r"(?:lose|pay) (\d+) gold")
            - (gold if "lose all" in text and "gold" in text else 0)
        )
        / 75,
        "curse": curse_term,
        "relic": float("relic" in desc and ("obtain" in desc or "gain" in desc)),
        "upgrade": float("upgrade" in desc),
        "transform": float("transform" in desc),
        "potion": float("potion" in desc and ("procure" in desc or "gain" in desc)),
        "permanent_energy": float(
            ("each turn" in desc or "every turn" in desc) and "energy" in desc
        ),
    }


def strategy_arms(
    state,
    policy,
    opening=None,
    *,
    matchups=False,
    group_probability=None,
    unified_draft=False,
    deck_size_penalty=0.12,
    event_fixes_v4=False,
    power_draft=None,
):
    kind = strategy_kind(state)
    if not kind or state.get("runtime_identity") != INFERENCE_IDENTITY.get():
        raise ValueError("Expected a public Silent A10 strategy decision")
    player = state["player"]
    deck = player["deck"]
    hp = player["hp"] / max(1, player["max_hp"])
    act = state["context"]["act"]
    floor = state["context"]["floor"]
    boss = (state["context"].get("boss") or {}).get("id", "")
    attacks, blocks, poison, shivs, discards, sly = _deck_strength(deck)
    info = deck_context(deck) if power_draft and kind == "card" and unified_draft else None
    arms = []
    for action in legal_actions(state):
        features = {}
        prior = 0.0
        if kind in ("neow", "event", "ancient"):
            option = next(
                (o for o in state["options"] if o["index"] == action.args.get("option_index")), {}
            )
            key = option.get("text_key") or option.get("title", action.kind)
            term = _event_terms(
                option, player["hp"], player["max_hp"], player["gold"], event_fixes_v4=event_fixes_v4
            )
            features = {"event:" + key: 1.0, **{"event/" + k: v for k, v in term.items() if v}}
            prior = (
                2.3 * term["heal"]
                - 2.5 * term["hurt"]
                - 35 * term["danger"]
                + 1.8 * term["maxhp"]
                + term["gold"]
                - 2 * term["curse"]
                + 2 * term["relic"]
                + term["upgrade"]
                + term["permanent_energy"]
            )
            if kind == "ancient":
                words = (option.get("description") or "").lower()
                variables = {
                    k.lower(): v
                    for k, v in (option.get("vars") or {}).items()
                    if isinstance(v, (float, int))
                }
                energy = "energy" in words and ("turn" in words or "each combat" in words)
                ongoing_draw = "draw" in words and (
                    "each turn" in words or "start of your turn" in words
                )
                upgrades = (
                    variables.get("cards", 1) if "upgrade" in words and "pickup" in words else 0
                )
                strength = variables.get("strengthpower", 0) if "turn" in words else 0
                carry = {
                    "energy": float(energy),
                    "draw": float(ongoing_draw),
                    "upgrades": upgrades / 3,
                    "strength": strength,
                    "turn-block": float("block" in words and "turn" in words),
                    "potion-slots": variables.get("potionslots", 0),
                    "heal-need": (1 - hp) * term["heal"],
                }
                features.update({"ancient/" + k: v for k, v in carry.items() if v})
                prior += (
                    4.7 * energy
                    + 2.8 * ongoing_draw
                    + 1.1 * upgrades
                    + 2.0 * strength
                    + 0.8 * carry["potion-slots"]
                )
            if kind == "neow" and opening:
                prior = opening.predict(*offer_features(state, action, policy))
            if key in ("TRIAL.confirm.ABANDON", "TRIAL.pages.REJECT.options.DOUBLE_DOWN"):
                prior = -1000.0
        elif kind == "camp":
            option = next(
                (o for o in state["options"] if o["index"] == action.args.get("option_index")), {}
            )
            name = option.get("option_id", action.kind)
            features = {"camp:" + name: 1.0}
            if name == "HEAL":
                recovered = min(0.30, 1 - hp)
                features.update(
                    {
                        "heal:amount": recovered / 0.30,
                        "heal:missing": 1 - hp,
                        "heal:critical": float(hp < 0.38),
                        "heal:near-boss": floor >= 13,
                        "heal:act": (act - 1) / 2,
                    }
                )
                prior = 12 * (0.72 - hp)
        elif kind in ("card", "shop"):
            card = None
            if action.kind in ("select_card_reward", "buy_card"):
                card = next(c for c in state["cards"] if c["index"] == action.args["card_index"])
            if card:
                cid = _card_id(card)
                stats = card.get("stats") or {}
                copies = sum(_card_id(c) == cid for c in deck)
                value = policy.card_value(card, deck=deck)
                if info is not None:
                    value += _first_power_scaling(card, state["context"], info, deck, power_draft)
                cost = _cost(card)
                attack = stats.get("calculateddamage", stats.get("damage", 0)) * _hits(card) / 10
                block = stats.get("calculatedblock", stats.get("block", 0)) / 8
                psn = (stats.get("poisonpower", 0) + 3 * stats.get("poisonperturn", 0)) / 5
                shiv = _shiv_count(card) / 3
                scaling = float(card.get("type") == "Power")
                features = {
                    "card:" + cid: 1.0,
                    "type:" + card.get("type", ""): 1.0,
                    "card:take": 1.0,
                    "take:deck-size": (len(deck) - 14) / 6,
                    "take:copies": copies,
                    "take:cost": cost / 2,
                    "take:value": value / 10,
                    "take:attack": attack,
                    "take:low-offense": attack * (8 - attacks) / 4,
                    "take:block": block,
                    "take:low-defense": block * (7 - blocks) / 3,
                    "take:poison": psn,
                    "take:poison-deck": psn * min(3, poison) / 2,
                    "take:shiv": shiv,
                    "take:shiv-deck": shiv * min(3, shivs) / 2,
                    "take:sly-deck": ("Sly" in (card.get("keywords") or [])) * min(4, discards) / 2,
                    "take:discard-deck": ("Discard" in (card.get("description") or ""))
                    * min(4, sly)
                    / 2,
                    "take:power-late": scaling * (act - 1),
                    "take:power-boss": scaling * floor / 16,
                    "take:aoe": float("ALL enemies" in (card.get("description") or "")),
                    "boss/" + boss + "/attack": attack,
                    "boss/" + boss + "/block": block,
                }
                if matchups and kind == "card":
                    features.update(matchup_features(card, deck, state["context"], group_probability))
                if unified_draft and kind == "card":
                    # Single monotone take-vs-skip score: skip is 0, size penalty applies once.
                    features.pop("take:deck-size", None)
                    prior = 0.35 * (value - 1.5 * copies - policy.weights.draft_threshold) - (
                        deck_size_penalty * max(0, len(deck) - 12)
                    )
                else:
                    prior = draft_prior(value, copies, len(deck), policy.weights.draft_threshold, 0.35)
                    if kind == "card" and opening and offer_type(state):
                        prior = opening.predict(*offer_features(state, action, policy))
            elif kind == "card" and not unified_draft and opening and offer_type(state):
                prior = opening.predict(*offer_features(state, action, policy))
            if kind == "shop" and action.kind != "leave_room":
                features["shop:" + action.kind] = 1.0
                if action.kind == "remove_card":
                    curses = sum(
                        c.get("type") == "Curse" and _card_id(c) != "ASCENDERS_BANE" for c in deck
                    )
                    features["shop:removable-curses"] = curses
                    features["shop:price"] = state["card_removal_cost"] / 100
                    prior = 4.5 if curses else 0.7
                    arms.append((action, prior, features))
                    continue
                item = card or next(
                    x
                    for x in state["relics" if action.kind == "buy_relic" else "potions"]
                    if x["index"] == next(iter(action.args.values()))
                )
                price = item["cost"]
                features["shop:price"] = price / 100
                features["shop:balance"] = price / max(1, player["gold"])
                if not card:
                    features["shop/item:" + item.get("name", "")] = 1.0
                    prior = (
                        3.0
                        if action.kind == "buy_relic"
                        else (1.5 if not player["potions"] else 0.4)
                    )
        arms.append((action, prior, features))
    return arms


_V78_SHIV_GENS = frozenset({
    "BLADE_DANCE", "CLOAK_AND_DAGGER", "HIDDEN_DAGGERS", "LEADING_STRIKE",
    "INFINITE_BLADES", "BLADE_OF_INK", "FAN_OF_KNIVES", "UP_MY_SLEEVE",
})
_V78_ATK_EXEMPT = frozenset({
    "NEUTRALIZE", "PREDATOR", "GLASS_KNIFE", "DIE_DIE_DIE", "FINISHER",
    "LEADING_STRIKE", "SUCKER_PUNCH", "BUBBLE_BUBBLE", "SNAKEBITE",
})


def _surgical_draft_v78_adjustment(card, state) -> float:
    """Counterfactually validated Act 2-3-only 7-rule surgical draft adjustment.

    Strictly returns 0.0 in Act 1 (zero Act 1 touch). In Act 2-3, applies only the
    single-card actions proven +EV by 718 paired Act 2 fork/restore counterfactuals:
      + PIERCING_WAIL (+1.04, 28/9, +5 A2B)
      + ACCURACY when shiv_gens >= 1 (+1.24, 9/5, +2 A2B)
      + Mild PHANTOM_BLADES when shiv_gens >= 2 (+0.56, beats Skip without overriding Predator/Leg Sweep)
      - Skip SKEWER (+1.86, 9/3), POISONED_STAB (+0.93, 8/3), DASH at len>=20 (+0.79, 4/2),
        and generic Attack bloat at len>=24 (+0.88, 11/4, +1 A10 Win).
    """
    ctx = state["context"]
    if int(ctx["act"]) < 2:
        return 0.0
    cid = _card_id(card)
    deck = state["player"]["deck"]
    dlen = len(deck)
    copies = sum(_card_id(c) == cid for c in deck)
    shiv_gens = sum(_card_id(c) in _V78_SHIV_GENS for c in deck)

    if cid == "PIERCING_WAIL":
        return 3.0 / (1.0 + 1.0 * copies)
    if cid == "ACCURACY" and shiv_gens >= 1:
        return (3.4 + 0.5 * min(3, shiv_gens - 1)) / (1.0 + 1.2 * copies)
    if cid == "PHANTOM_BLADES" and shiv_gens >= 2:
        return 2.2 / (1.0 + 1.5 * copies)
    if cid == "SKEWER":
        return -3.8
    if cid == "POISONED_STAB":
        return -2.6 - 0.5 * copies
    if cid == "DASH" and dlen >= 20:
        return -3.1
    if dlen >= 24 and card.get("type") == "Attack" and cid not in _V78_ATK_EXEMPT:
        return -min(3.5, 0.45 * (dlen - 23))
    return 0.0


class StrategyModel(OfferModel):
    def __init__(
        self,
        weights,
        kinds,
        strength=1.0,
        strengths_by_kind=None,
        card_offsets=None,
        *,
        unified_draft=False,
        deck_size_penalty=0.12,
        offset_scale=1.0,
        event_fixes_v4=False,
        power_draft=None,
        trap_cleanup_v65=False,
        surgical_draft_v78=False,
        macro_bubble_only_v92=False,
    ):
        super().__init__(weights)
        self.kinds = frozenset(kinds)
        self.strength = strength
        self.strengths_by_kind = strengths_by_kind or {}
        self.card_offsets = card_offsets or {}
        self.trap_cleanup_v65 = trap_cleanup_v65
        self.surgical_draft_v78 = bool(surgical_draft_v78)
        self.macro_bubble_only_v92 = macro_bubble_only_v92
        self.unified_draft = bool(unified_draft)
        if deck_size_penalty < 0:
            raise ValueError("deck_size_penalty must be nonnegative")
        self.deck_size_penalty = float(deck_size_penalty)
        self.offset_scale = float(offset_scale)
        self.event_fixes_v4 = bool(event_fixes_v4)
        if power_draft not in (None, "accelerant_only", "scaling_powers_4"):
            raise ValueError("Unknown scaling-power draft mode")
        self.power_draft = power_draft
        self.uses_matchups = any(k.startswith("matchup/") for k in weights)

    def choose(self, state, policy, opening=None, *, group_probability=None, explanation=None):
        arms = strategy_arms(
            state,
            policy,
            opening,
            matchups=self.uses_matchups,
            group_probability=group_probability,
            unified_draft=self.unified_draft,
            deck_size_penalty=self.deck_size_penalty,
            event_fixes_v4=self.event_fixes_v4,
            power_draft=self.power_draft,
        )
        kind = strategy_kind(state)
        strength = self.strengths_by_kind.get(kind, self.strength)
        offsets = {}
        if kind == "card" and self.card_offsets and self.offset_scale != 0.0:
            act = state["context"]["act"] - 1
            for card in state["cards"]:
                name = _card_id(card)
                key = name + "+" if card.get("upgrades") or card.get("upgraded") else name
                values = self.card_offsets.get(key, self.card_offsets.get(name))
                if values is not None:
                    offsets[card["index"]] = self.offset_scale * values[act]
        cleanup_cards = {}
        if self.trap_cleanup_v65 and kind == "card":
            from .draft_v65 import cleanup, role_context
            from .unified_draft import public_context
            cleanup_ctx = public_context(state)
            cleanup_info = role_context(state["player"]["deck"], cleanup_ctx["max_energy"])
            cleanup_cards = {c["index"]: c for c in state["cards"]}
        totals = []
        options = []
        for action, prior, features in arms:
            index = action.args.get("card_index")
            offset = offsets.get(index, 0.0)
            strategy_score = strength * self.predict(0.0, features)
            total = prior + strategy_score + offset
            if index in cleanup_cards:
                total = cleanup(cleanup_cards[index], total, cleanup_ctx, cleanup_info, scale=0.35)
            if self.surgical_draft_v78 and kind == "card" and index is not None:
                c_obj = cleanup_cards.get(index) or next(
                    (c for c in state["cards"] if c["index"] == index), None
                )
                if c_obj is not None:
                    total += _surgical_draft_v78_adjustment(c_obj, state)
            totals.append(total)
            if explanation is not None and kind == "card":
                card = next((c for c in state["cards"] if c["index"] == index), None)
                base = prior
                prior_terms = {}
                if self.unified_draft:
                    if card is None:
                        base_parts = {"value": 0.0, "copies": 0.0, "size": 0.0, "threshold": 0.0}
                    else:
                        deck_cards = state["player"]["deck"]
                        cid = _card_id(card)
                        copies = sum(_card_id(c) == cid for c in deck_cards)
                        value = policy.card_value(card, deck=deck_cards)
                        base_parts = {
                            "value": 0.35 * value,
                            "copies": -0.35 * 1.5 * copies,
                            "size": -self.deck_size_penalty * max(0, len(deck_cards) - 12),
                            "threshold": -0.35 * policy.weights.draft_threshold,
                        }
                        if self.power_draft:
                            base_parts["power_scaling"] = 0.35 * _first_power_scaling(
                                card, state["context"], deck_context(deck_cards), deck_cards, self.power_draft)
                else:
                    if opening is not None and offer_type(state):
                        base, opening_features = offer_features(state, action, policy)
                        prior_terms = opening.contributions(opening_features)
                    base_parts = draft_prior_parts(
                        card, state["player"]["deck"], policy, 0.2 if opening and offer_type(state) else 0.35,
                    )
                options.append({
                    "action": action.command(), "card": card["id"] if card else "skip",
                    "prior_base": base, "prior_base_parts": base_parts, "prior_terms": prior_terms, "prior": prior,
                    "strategy_terms": self.contributions(features, strength),
                    "strategy": strategy_score, "card_offset": offset, "total": total,
                })
        if self.macro_bubble_only_v92 and kind == "card":
            totals = bubble_reward_scores(state, [a for a, _, _ in arms], totals)
            for option, score in zip(options, totals):
                option["total"] = score
        winner = max(range(len(arms)), key=totals.__getitem__)
        if explanation is not None and kind == "card":
            prior_source = (
                "unified_draft"
                if self.unified_draft
                else ("opening_model" if opening is not None and offer_type(state) else "card_heuristic")
            )
            explanation.update({
                "context": state["context"], "group_probability": group_probability,
                "prior_source": prior_source,
                "strategy_strength": strength, "chosen": options[winner]["card"],
                "chosen_action": arms[winner][0].command(), "options": options,
            })
        return arms[winner][0]

    def save(self, path):
        payload = {
            "version": 1,
            "runtime_identity": IDENTITY,
            "weights": self.weights,
            "kinds": sorted(self.kinds),
            "strength": self.strength,
            "strengths_by_kind": self.strengths_by_kind,
            "card_offsets": self.card_offsets,
        }
        if self.unified_draft:
            payload["unified_draft"] = True
            payload["deck_size_penalty"] = self.deck_size_penalty
        if self.offset_scale != 1.0:
            payload["offset_scale"] = self.offset_scale
        if self.trap_cleanup_v65:
            payload["trap_cleanup_v65"] = True
        if self.surgical_draft_v78:
            payload["surgical_draft_v78"] = True
        if self.event_fixes_v4:
            payload["event_fixes_v4"] = True
        if self.power_draft:
            payload["power_draft"] = self.power_draft
        with Path(path).open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)

    @classmethod
    def from_data(cls, data, *, macro_bubble_only_v92=False):
        if data.get("version") != 1 or data.get("runtime_identity") != IDENTITY:
            raise ValueError("Incompatible strategy model")
        copied = deepcopy(data)
        return cls(
            copied["weights"],
            copied["kinds"],
            copied["strength"],
            copied.get("strengths_by_kind"),
            copied.get("card_offsets"),
            trap_cleanup_v65=copied.get("trap_cleanup_v65", False),
            surgical_draft_v78=copied.get("surgical_draft_v78", False),
            unified_draft=copied.get("unified_draft", False),
            deck_size_penalty=copied.get("deck_size_penalty", 0.12),
            offset_scale=copied.get("offset_scale", 1.0),
            event_fixes_v4=copied.get("event_fixes_v4", False),
            power_draft=copied.get("power_draft"),
            macro_bubble_only_v92=macro_bubble_only_v92,
        )

    @classmethod
    def load(cls, path, *, macro_bubble_only_v92=False):
        return cls.from_data(json.loads(Path(path).read_text(encoding="utf-8")),
                             macro_bubble_only_v92=macro_bubble_only_v92)
