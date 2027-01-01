"""Private Schema 15 two-stage greedy evaluation on already validated legal logits."""

from collections import Counter, defaultdict
import json
import math

from schema15 import projection, selection

POLICY = "s15-two-stage-v2"
FAMILIES = ("play_card", "use_potion", "discard_potion", "discard", "exhaust", "upgrade", "remove")

# Hidden riders, per-instance play history, accumulating stats and permanent changes.
INSTANCE = frozenset(
    """
    MAD_SCIENCE FETCH GENETIC_ALGORITHM THE_SCYTHE SHOW_OFF RAMPAGE KINGLY_PUNCH
    KINGLY_KICK MELANCHOLY MODDED FRANTIC_ESCAPE ROCKET_PUNCH THE_BALL THRASH UP_MY_SLEEVE
    MOMENTUM_STRIKE
""".split()
)
# Tie-breaking, batch play/discard/exhaust and random hand indexing can expose
# the order of the remaining cards. Also guard queued effects and held potions.
ORDER = frozenset(
    """
    SIMPLETON SIMPLETON_POWER STAMPEDE STAMPEDE_POWER SOW SOW_POWER TUNE TUNE_POWER
    ECSTASY ECSTASY_POWER MUMMIFIED_HAND SNECKO_OIL CHO_CHORUS CINDER TRUE_GRIT
    THRASH GROWTH PUNCH_OF_JOY SECOND_WIND STOKE FLAK_CANNON OPTIMISM
    CALCULATED_GAMBLE STORM_OF_STEEL FIEND_FIRE GAMBLERS_BREW SHADOW_STEP
    THE_DEVIL THE_FOOL WHEEL_OF_FORTUNE
""".split()
)
CARD_FIELDS = frozenset(
    """
    index id name description type rarity cost upgrades max_upgrades can_play upgraded
    costs_x stars_x star_cost exhaust_on_next_play retain_this_turn sly_this_turn
    target_type stats damage_by_target sequence keywords after_upgrade is_removable
    base_stats enhanced_stats stats_mode enchantment enchantment_amount enchantment_state
    affliction affliction_amount affliction_state
""".split()
)
STATIC_MODIFIERS = {"ADROIT", "SHARP", "NIMBLE", "INKY", "INSTINCT", "ENTANGLED"}
# These describe the forecast horizon, not a difference in the two bindings.
# E.g. Survivor asks for a discard after resolving either copy.
FORECAST_ONLY = {"discard_choice", "hidden_draw", "unresolved_operation", "modified_card"}


def raw_key(item):
    return json.dumps(dict(item, index=None), sort_keys=True, allow_nan=False)


def ordinary(card):
    key = card["id"]
    if (
        not key.startswith("CARD.")
        or key not in selection.CATALOG
        or key.removeprefix("CARD.") in INSTANCE
        or not card.keys() <= CARD_FIELDS
        or type(card.get("upgrades")) is not int
        or type(card.get("cost")) is not int
        or card.get("upgraded", bool(card["upgrades"])) is not bool(card["upgrades"])
    ):
        return False
    for kind in ("enchantment", "affliction"):
        mod = card.get(kind + "_state") or {}
        if mod or card.get(kind) or card.get(kind + "_amount"):
            if (
                mod.get("id", "").split(".")[-1] not in STATIC_MODIFIERS
                or type(mod.get("amount")) is not int
                or mod.keys() - {"id", "amount"}
            ):
                return False
    return True


def order_sensitive(combat):
    player = combat["player"]
    for items in (
        combat["hand"],
        combat.get("play_pile"),
        combat.get("player_powers"),
        player.get("relics"),
        player.get("potions"),
    ):
        for item in items or ():
            if item["id"] == "CARD.TRUE_GRIT" and item.get("upgrades") == 1:
                continue  # Upgraded True Grit issues an explicit exhaust prompt.
            if item["id"].split(".")[-1] in ORDER:
                return True
    return any(
        c["id"] == "CARD.MAD_SCIENCE"
        or c.get("sly_this_turn")
        or "Sly" in (c.get("keywords") or ())
        for c in combat["hand"]
    )


def indexed(items, d, role):
    refs = [i for i, row in enumerate(d.board) if row.role == role]
    result = {}
    for item, ref in zip(items, refs, strict=True):
        idx = item["index"]
        if type(idx) is not int or idx < 0 or idx in result or item["id"] != d.board[ref].identity:
            raise ValueError("Ambiguous item address")
        result[idx] = (item, ref)
    return result


def potion_keys(player, d):
    belt = player.get("potions") or ()
    slots = player.get("potion_slots")
    if (
        len(belt) < 2
        or not slots
        or any(p["id"] == "POTION.ENTROPIC_BREW" for p in belt)
        or any(r["id"] == "RELIC.DELICATE_FROND" for r in player.get("relics", ()))
    ):
        return {}
    items = indexed(belt, d, "potion")
    if any(type(i) is not int for i in slots) or sorted(i for i in slots if i != -1) != sorted(
        items
    ):
        return {}
    # Only interchangeable neighbors in both occupied order and physical
    # order. A hole or another potion splits the run. Never infer slots from
    # command indices. The concrete winning command still selects the slot.
    order = {index: j for j, index in enumerate(items)}
    keys = {}
    previous = None
    for slot, i in enumerate(slots):
        if i == -1:
            previous = None
            continue
        item, ref = items[i]
        if (
            item.keys()
            - {
                "id",
                "index",
                "name",
                "description",
                "vars",
                "target_type",
                "damage_by_target",
                "can_use",
                "can_discard",
            }
            or item["id"] not in selection.CATALOG
            or item["id"] == "POTION.FAIRY_IN_A_BOTTLE"
            or not item.get("target_type")
        ):
            previous = None
            continue
        key = raw_key(item), d.board[ref]
        if previous != (key, order[i] - 1):
            start = slot
        previous = key, order[i]
        keys[i] = (item, ref, start)
    return keys


def commands(state, d):
    combat = state["decision"] == "combat_play" and not d.macro
    if (
        state.get("combat_state")
        or any(o.get("option_id") == "POTION_KEEP" for o in state.get("options", ()))
        or (
            not combat
            and (
                state["decision"] not in ("map_select", "card_reward", "rest_site")
                or not d.macro
                or state.get("from_event")
                or state.get("in_combat")
            )
        )
    ):
        return {}
    cards, targets = {}, {}
    if combat:
        if not order_sensitive(state):
            hand = indexed(state["hand"], d, "hand")
            if list(hand) != list(range(len(hand))):
                return {}
            copies = Counter(c["id"] for c, _ in hand.values() if c.get("can_play") is True)
            for pos, (card, src) in hand.items():
                sequence = card.get("sequence") or {}
                if (
                    copies[card["id"]] > 1
                    and card.get("can_play") is True
                    and ordinary(card)
                    and type(sequence.get("cost_without_free")) is int
                    and (sequence.get("play_count") or sequence.get("target_plays"))
                    and card.get("target_type")
                ):
                    cards[pos] = card, src, raw_key(card)
        enemies = [i for i, row in enumerate(d.board) if row.role == "enemy"]
        for enemy, ref in zip(state["enemies"], enemies, strict=True):
            if d.board[ref].fields["targetable"]:
                idx = enemy["index"]
                if type(idx) is not int or idx in targets:
                    return {}
                targets[idx] = ref

    potions = potion_keys(state["player"], d)
    groups = defaultdict(list)
    seen = set()
    for i, (action, row, (src, dst)) in enumerate(zip(d.bindings, d.menu, d.refs, strict=True)):
        kind = row.role
        if kind not in ("play_card", "use_potion", "discard_potion"):
            continue
        if action.kind != kind or (kind, src, dst) in seen:
            return {}
        seen.add((kind, src, dst))
        items, field = (cards, "card_index") if kind == "play_card" else (potions, "potion_index")
        args = action.args
        pos = args[field]
        if type(pos) is not int:
            return {}
        if pos not in items:
            continue
        item, ref, key = items[pos]
        discard = kind == "discard_potion"
        if ref != src or (
            kind != "play_card" and item.get("can_discard" if discard else "can_use") is not True
        ):
            return {}
        if not discard and item["target_type"] == "AnyEnemy":
            target = args.get("target_index")
            if type(target) is not int or targets.get(target) != dst or len(args) != 2:
                return {}
            if kind == "play_card":
                plays = item["sequence"].get("target_plays")
                if plays and not any(p["target_index"] == target for p in plays):
                    continue
        elif dst != -1 or len(args) != 1:
            return {}
        if not d.board[src].reasons and not set(row.reasons) - FORECAST_ONLY:
            groups[kind, key, d.board[src], dst, row, d.event_bias[i]].append(i)
    return {tuple(g): k[0] for k, g in groups.items() if len(g) > 1}


def selector_family(state, d, source):
    if (
        state.get("subset_progress") is not None
        or type(state.get("max_select")) is not int
        or state["max_select"] != 1
        or type(state.get("min_select")) is not int
        or state["min_select"] not in (0, 1)
    ):
        return None
    embedded = state.get("selection_source")
    src = selection.provenance(state, source or embedded)
    # The frame may contain only the preceding command (id + kind).
    # The host sidecar supplies the hook, level and verified purpose.
    if embedded:
        if any(src.get(k) != v for k, v in embedded.items() if k != "kind"):
            return None
        if embedded.get("kind") == "play_card" and src.get("family") != "CARD":
            return None
    entry, purpose, ident = src["entry"], src["purpose"], src.get("id")
    kind = (state.get("card_selection") or {}).get("kind")
    if (
        src.get("result_id")
        or (src.get("amounts") or {}).get("count", 1) != 1
        or state.get("selection_purpose", purpose) != purpose
        or (
            kind
            and kind != purpose
            and {kind, purpose} not in ({"smith", "upgrade"}, {"combat_upgrade", "upgrade"})
        )
    ):
        return None
    if src.get("family", "HOOK") != (ident.partition(".")[0] if ident else "HOOK"):
        return None
    if not ident and ("level" in src or "upgrades" in src):
        return None
    if ident and ident.startswith("CARD.") and type(src.get("level")) is not int:
        return None
    if d.macro:
        if state.get("in_combat") or state.get("combat_state"):
            return None
        if (
            entry == "FromDeckForRemoval"
            and purpose == "remove"
            and ident
            in (None, "RELIC.PRECISE_SCISSORS", "EVENT.DOORS_OF_LIGHT_AND_DARK", "EVENT.ZEN_WEAVER")
        ):
            family = "remove"
        elif entry == "FromDeckForUpgrade" and purpose in ("upgrade", "smith") and ident is None:
            family = "upgrade"
        else:
            return None
    else:
        if not state.get("combat_state") or not ident or order_sensitive(state["combat_state"]):
            return None
        if (entry, purpose) not in {
            ("FromHandForDiscard", "discard"),
            ("FromHand", "exhaust"),
            ("FromHandForUpgrade", "combat_upgrade"),
        } or selection.PAIRS.get((entry, selection.normalize(ident))) != purpose:
            return None
        family = "upgrade" if purpose == "combat_upgrade" else purpose
    expected, _ = projection.context(state, state.get("combat_state") or state, src)
    bindings = [r for r in expected.children if r.relation == "source"]
    if len(bindings) != 1 or bindings != [r for r in d.board[0].children if r.relation == "source"]:
        return None
    return family


def selections(state, d, source):
    family = selector_family(state, d, source)
    if not family:
        return {}
    options = indexed(state["cards"], d, "selectable")
    pile = state["player"]["deck"] if d.macro else state["combat_state"]["hand"]
    if d.macro:
        if len(pile) != state["player"].get("deck_size", len(pile)) or [
            projection.card(c, "deck", {}) for c in pile
        ] != [r for r in d.board if r.role == "deck"]:
            return {}
    else:
        indexed(pile, d, "hand")
    # A filtered/sorted prompt does not identify a pile position. Check every
    # compatible owner, including hand-only previews omitted from the prompt.
    owners = defaultdict(list)
    for pos, card in enumerate(pile):
        owners[card["id"], card["upgrades"]].append((pos, card))
    counts = Counter((c["id"], c["upgrades"]) for c, _ in options.values())
    groups = defaultdict(list)
    seen = set()
    for i, (action, row, (src, dst)) in enumerate(zip(d.bindings, d.menu, d.refs, strict=True)):
        if row.role == "skip_select":
            continue
        if row.role != "select_cards" or action.kind != row.role or dst != -1:
            return {}
        idx = int(action.args["indices"])
        card, ref = options[idx]
        if idx in seen or action.args != {"indices": str(idx)} or ref != src:
            return {}
        seen.add(idx)
        key = card["id"], card["upgrades"]
        matches = owners[key]
        if (
            not ordinary(card)
            or row.reasons
            or d.board[src].reasons
            or counts[key] < 2
            or counts[key] > len(matches)
        ):
            continue
        if projection.card(card, "selectable", {}, membership="undecided") != d.board[src]:
            return {}
        first, owner = matches[0]
        if (
            not ordinary(owner)
            or any(raw_key(c) != raw_key(owner) for _, c in matches)
            or any(card[k] != owner[k] for k in card.keys() & owner.keys() - {"index"})
        ):
            continue
        if family == "remove":
            # Every possible removal must leave exactly the same ordered deck.
            if matches[-1][0] - first + 1 != len(matches) or any(
                c.get("is_removable", True) is not True or "Eternal" in (c.get("keywords") or ())
                for c in (owner, card)
            ):
                continue
        if family == "upgrade":
            if card["upgrades"] >= selection.CATALOG[card["id"]]["max"]:
                continue
            # Ordinary deck copies are shuffled before play. Exclude forced
            # ordering and effects that can attach a second upgrade rider.
            if d.macro and (
                any(
                    "Innate" in (c.get("keywords") or ()) or c.get("enchantment_state")
                    for c in pile
                )
                or any(r["id"] == "RELIC.FRESNEL_LENS" for r in state["player"].get("relics", ()))
            ):
                continue
        groups[raw_key(card), d.board[src], row, d.event_bias[i]].append(i)
    if seen != set(options):
        return {}
    return {tuple(g): family for g in groups.values() if len(g) > 1}


def groups_for(state, d, source=None):
    """Only non-singletons. Missing or inconsistent evidence leaves vanilla intact."""
    try:
        if state["decision"] == "card_select":
            return selections(state, d, source)
        return commands(state, d)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return {}


def choose(logits, groups, baseline):
    """Sum legal mass, then keep the strongest concrete binding in the winner."""
    if not groups:
        return baseline
    scores = [float(x) for x in logits]
    offset = scores[baseline]
    # The vanilla maximum dominates every singleton. If it belongs to a
    # group, that group will score at least as high as its vanilla member.
    best = (0.0, True, -baseline)
    picked = baseline
    for group in groups:
        representative = max(group, key=lambda i: (scores[i], i == baseline, -i))
        peak = scores[representative]
        mass = (peak - offset) + math.log(math.fsum(math.exp(scores[i] - peak) for i in group))
        rank = (mass, representative == baseline, -representative)
        # Equal masses can differ by a rounding error after centering logs.
        tied = math.isclose(mass, best[0], rel_tol=0.0, abs_tol=1e-14)
        if (tied and rank[1:] > best[1:]) or (not tied and mass > best[0]):
            best, picked = rank, representative
    return picked


class Selector:
    def __init__(self, env):
        self.env = env
        self.stats = dict(
            decisions=0,
            combat_play=0,
            grouped=0,
            nonadjacent_play_menus=0,
            gameplay_changed=0,
            copy_only=0,
            baseline_group_preserved=0,
        )
        for family in FAMILIES:
            self.stats["grouped_" + family] = self.stats["changed_to_" + family] = 0

    def __call__(self, state, d, logits, baseline):
        self.stats["decisions"] += 1
        if state["decision"] == "combat_play":
            self.stats["combat_play"] += 1
            state = self.env.sequence_state(state)
        groups = groups_for(state, d, getattr(self.env, "source", None))
        if not groups:
            return baseline
        self.stats["grouped"] += 1
        for family in set(groups.values()):
            self.stats["grouped_" + family] += 1
        for group, family in groups.items():
            if family == "play_card":
                positions = [d.bindings[i].args["card_index"] for i in group]
                if max(positions) - min(positions) + 1 > len(group):
                    self.stats["nonadjacent_play_menus"] += 1
                    break
        picked = choose(logits, groups, baseline)
        for group, family in groups.items():
            if picked in group:
                if baseline in group:
                    self.stats["baseline_group_preserved"] += int(picked == baseline)
                    self.stats["copy_only"] += int(picked != baseline)
                else:
                    self.stats["gameplay_changed"] += 1
                    self.stats["changed_to_" + family] += 1
                break
        return picked
