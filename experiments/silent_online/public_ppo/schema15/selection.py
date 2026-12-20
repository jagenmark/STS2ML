"""Public selector provenance and incremental CardSelectCmd consequences."""

from collections import Counter

from .manifest import CATALOG, RULES, PURPOSES
from .projection import resolve, record
from .static_prior import variant


def normalize(name):
    return name.rsplit(".", 1)[-1].replace("_", "").upper()


DIRECT = {
    "FromDeckForRemoval": "remove",
    "FromDeckForUpgrade": "upgrade",
    "FromDeckForEnchantment": "enchant",
    "FromDeckForTransformation": "transform",
    "FromHandForDiscard": "discard",
    "FromHandForUpgrade": "combat_upgrade",
    "FromChooseABundleScreen": "bundle_select",
    "FromChooseACardScreen": "choose_add",
    "FromSimpleGrid": "choose_add",
    "FromSimpleGridForRewards": "choose_add",
}
HAND = {
    normalize(name): purpose
    for purpose, names in {
        "retain": "Snap",
        "duplicate": "DualWield HeirloomHammer",
        "copy_next_turn": "Nightmare",
        "put_on_draw": "Glimmer PhotonCut ThinkingAhead",
        "transform": "EntropyPower Begone Florescence Guards",
        "exhaust": "Ashwater Brand BurningPact Purity Scavenge ToastyMittens TrueGrit TyrannyPower",
        "autoplay": "DecisionsDecisions",
        "grant_sly": "HandTrick",
        "grant_ethereal": "SculptingStrike",
        "free_this_combat": "TouchOfInsanity",
        "modify_cost_replay": "Transfigure",
    }.items()
    for name in names.split()
}


def classify(entry, source):
    name = normalize(source)
    if entry == "FromHand":
        return HAND[name]
    if entry == "FromDeckGeneric":
        return {"DOLLYSMIRROR": "duplicate", "WOODCARVINGS": "transform"}[name]
    if entry == "FromCombatPile":
        if name == "CLEANSE":
            return "exhaust"
        if name in {"CHARGE", "SEANCE"}:
            return "transform"
        if name in {"COSMICINDIFFERENCE", "HEADBUTT", "WAHKI"}:
            return "put_on_draw"
        return "fetch_to_hand"
    if entry == "FromChooseACardScreen" and name in {"KNOWLEDGEDEMON", "KNOWLEDGEDEMONDOMINION"}:
        return "choose_effect"
    return DIRECT[entry]


PAIRS = {
    (entry, normalize(name)): classify(entry, name)
    for entry, names in RULES["selectors"].items()
    for name in names
}
FIXED = {
    "CARD.BEGONE": "CARD.MINION_STRIKE",
    "CARD.GUARDS": "CARD.MINION_SACRIFICE",
    "CARD.CHARGE": "CARD.MINION_DIVE_BOMB",
    "CARD.FLORESCENCE": "CARD.THE_SHOT",
    "CARD.SEANCE": "CARD.SOUL",
}


def provenance(state, source):
    """No initiating-command heuristic. Shared hooks alone cannot identify a buff."""
    source = dict(source or {})
    label = source.get("id")
    entry = source.get("entry")
    supplied = source.get("purpose") or state.get("selection_purpose")
    if label:
        source["id"] = resolve(label, *([source["family"].upper()] if source.get("family") else []))
        matches = {
            p
            for (hook, name), p in PAIRS.items()
            if name == normalize(source["id"]) and (not entry or hook == entry)
        }
        if not matches or (
            supplied
            and supplied not in matches
            and not (supplied == "smith" and "upgrade" in matches)
        ):
            raise ValueError("Unreviewed selector source or purpose")
        if len(matches) == 1:
            supplied = supplied or next(iter(matches))
    elif entry:
        if entry not in RULES["selectors"]:
            raise ValueError("Unknown selector entry")
        options = {p for (hook, _), p in PAIRS.items() if hook == entry}
        if len(options) == 1:
            supplied = supplied or next(iter(options))
        if (
            supplied
            and supplied not in options
            and not (supplied == "smith" and "upgrade" in options)
        ):
            raise ValueError("Conflicting selector entry")
    if not supplied:
        kind = (state.get("card_selection") or {}).get("kind")
        supplied = kind if kind in PURPOSES and kind != "smith" else "unknown"
    source["purpose"] = supplied
    return source


def transform_pool(identity):
    m = CATALOG[identity]
    if m["type"] == "Quest" or m["rarity"] in ("Event", "Ancient", "Token"):
        return "COLORLESS"
    return RULES["pools"].get(identity)


def transform_options(identity, eligible, *, combat_allowed=None):
    """eligible is the public unlock/run/multiplayer-filtered set. Never sample."""
    pool = transform_pool(identity)
    if not pool:
        raise ValueError("No verified original pool")
    return tuple(
        sorted(
            k
            for k in set(eligible)
            if k != identity
            and RULES["pools"].get(k) == pool
            and (
                pool in ("CURSE", "STATUS")
                or CATALOG[k]["rarity"] in ("Common", "Uncommon", "Rare")
            )
            and (combat_allowed is None or k in combat_allowed)
        )
    )


def transform(
    identity,
    level,
    *,
    own=None,
    enchanted=False,
    fixed=None,
    astrolabe=False,
    claws=False,
    compatible=None,
    result_level=None,
):
    variant(identity, level)
    if claws:
        fixed = "CARD.MAUL"
    m = CATALOG[identity]
    pool = RULES["pools"].get(fixed) if fixed else transform_pool(identity)
    if not pool:
        raise ValueError("Unknown transformation pool")
    curse, status = pool == "CURSE", pool == "STATUS"
    new_level = int((claws and level > 0) or (astrolabe and not (curse or status)))
    if result_level is not None:
        variant(fixed, result_level)
        new_level = result_level
    out = dict(
        deck_delta=0,
        net_curse_delta=int(curse) - int(m["type"] == "Curse"),
        net_status_delta=int(status) - int(m["type"] == "Status"),
        transform_yields_curse=curse,
        transform_yields_status=status,
        transform_yields_colorless=pool == "COLORLESS",
        transform_yields_fixed_card=bool(fixed),
        transform_upgrades_basic_to_cur=m["rarity"] == "Basic" and not fixed,
        transform_result_upgraded=new_level,
        loses_upgrade_levels=max(0, level - new_level),
    )
    if own:
        out.update(
            transform_yields_own_class=pool == own,
            transform_yields_off_class=pool
            in {"IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT", "FOOL"}
            and pool != own,
        )
    if not (claws and enchanted and compatible is None):
        out["loses_enchantment"] = bool(enchanted and not (claws and compatible))
    return out


def enchantment(existing, amount, offered, added, *, stackable=False, replace=False):
    if existing and not replace and (existing != offered or not stackable):
        raise ValueError("Incompatible enchantment")
    return dict(
        amount_before=amount,
        amount_after=added + (0 if replace else amount),
        stacks_existing_enchantment=bool(existing and not replace),
        replaces_existing_enchantment=bool(existing and replace),
        loses_enchantment=bool(existing and replace),
    )


def sly_effects(combat, selected, out, reasons):
    """Discard first, then resolve only publicly verified Sly autoplays."""
    player = combat.get("player", {})
    powers = {p["id"] for p in combat.get("player_powers") or () if p.get("visible", True)}
    hooks = any("ShouldPlay" in CATALOG.get(k, {}).get("hooks", ()) for k in powers)
    choker = next((r for r in player.get("relics", ()) if r["id"] == "RELIC.VELVET_CHOKER"), None)
    used = choker.get("counter") if choker else 0
    autoplays = 0
    for row in selected:
        v = variant(row.identity, row.prior.level)
        if not row.fields.get("sly_this_turn", "Sly" in v["keywords"]):
            continue
        if (
            row.fields.get("is_unplayable")
            or not player.get("hp", 1)
            or (choker and used is not None and used >= 6)
        ):
            continue
        if hooks or used is None or any(c.relation == "affliction" for c in row.children):
            reasons.add("autoplay_hook")
            used = None
            if row.identity == "CARD.REFLEX":
                out.pop("hand_delta", None)
            continue
        used += 1
        autoplays += 1
        if row.identity == "CARD.TACTICIAN":
            out["energy_now"] += v["stats"]["energy"]
        elif row.identity == "CARD.REFLEX" and "POWER.NO_DRAW_POWER" not in powers:
            out["draw"] += v["stats"]["cards"]
    if "draw" in out and "hand_delta" in out:
        if "hand" not in combat:
            out.pop("hand_delta")
            reasons.add("hand_capacity")
            return
        slots = max(0, 10 - len(combat["hand"]) - out["hand_delta"])
        available = 0
        for pile in ("draw_pile", "discard_pile"):
            if pile not in combat and pile + "_count" not in combat:
                out.pop("hand_delta")
                reasons.add("draw_supply")
                return
            available += combat.get(pile + "_count", len(combat.get(pile) or ()))
        # Simultaneous Sly autoplays leave the discard supply before drawing.
        out["hand_delta"] += min(slots, available + len(selected) - autoplays, out["draw"])


def delta(source, selected, own, selection, *, combat=None):
    purpose = source["purpose"]
    ident = source.get("id")
    lv = source.get("level", source.get("upgrades"))
    amounts = source.get("amounts") or {}
    reasons = set()
    out = Counter()
    children = []
    if not selected:
        return {}, (), ("selector_provenance",) if purpose == "unknown" else ()
    if purpose == "unknown":
        return {}, (), ("selector_provenance",)
    if not ident and purpose in {
        "duplicate",
        "exhaust",
        "transform",
        "choose_add",
        "discard",
        "fetch_to_hand",
    }:
        reasons.add("selector_provenance")
    for row in selected:
        key, level = row.identity, row.prior.level
        m = CATALOG[key]
        mod = next((x for x in row.children if x.relation == "enchantment"), None)
        if purpose == "transform":
            if not ident:
                continue
            fixed = source.get("result_id")
            if ident == "EVENT.WOOD_CARVINGS" and fixed not in (
                "CARD.PECK",
                "CARD.TORIC_TOUGHNESS",
            ):
                # Both reviewed Wood Carvings replacements are one-for-one.
                out["deck_delta"] += 0
                reasons.add("fixed_replacement")
                continue
            if ident == "RELIC.CLAWS":
                fixed = "CARD.MAUL"
            result_level = None
            if ident in FIXED:
                if fixed and fixed != FIXED[ident]:
                    raise ValueError("Inconsistent replacement")
                fixed = FIXED[ident]
                result_level = 0 if ident == "CARD.SEANCE" else lv
                if result_level is None:
                    reasons.add("source_level")
                    continue
            elif fixed and ident not in {"RELIC.CLAWS", "EVENT.WOOD_CARVINGS"}:
                raise ValueError("Unverified fixed replacement")
            elif ident.startswith(("CARD.", "POWER.")) and ident != "POWER.ENTROPY_POWER":
                reasons.add("combat_transform")
                continue
            values = transform(
                key,
                level,
                own=own,
                enchanted=bool(mod),
                fixed=fixed,
                result_level=result_level,
                astrolabe=ident == "RELIC.ASTROLABE",
                claws=ident == "RELIC.CLAWS",
                compatible=amounts.get("compatible"),
            )
            if "loses_enchantment" not in values:
                reasons.add("enchantment_compatibility")
            out.update(values)
            if fixed:
                children.append(
                    record(
                        "binding",
                        dict(upgrades=values["transform_result_upgraded"]),
                        identity=fixed,
                        relation="target",
                    )
                )
        elif purpose == "remove":
            if (
                row.fields.get("is_unremovable")
                or row.fields.get("is_removable") == 0
                or "Eternal" in variant(key, level)["keywords"]
            ):
                raise ValueError("Ineligible removal")
            out.update(
                deck_delta=-1,
                net_curse_delta=-int(m["type"] == "Curse"),
                net_status_delta=-int(m["type"] == "Status"),
            )
        elif purpose == "duplicate":
            if ident == "CARD.DUAL_WIELD":
                lv = source.get("level", source.get("upgrades"))
                if lv is None:
                    reasons.add("source_level")
                    continue
                copies = int(variant(ident, lv)["stats"]["cards"])
                if amounts.get("copies", copies) != copies:
                    raise ValueError("Inconsistent Dual Wield copies")
                out.update(copies=copies, hand_delta=copies)
            elif ident == "CARD.HEIRLOOM_HAMMER":
                out.update(copies=1, hand_delta=1)
            elif ident == "RELIC.DOLLYS_MIRROR":
                out.update(copies=1, deck_delta=1, net_curse_delta=int(m["type"] == "Curse"))
            elif ident and "copies" in amounts:
                out.update(copies=amounts["copies"], hand_delta=amounts["copies"])
            else:
                reasons.add("copies")
        elif purpose in ("smith", "upgrade", "combat_upgrade"):
            if level >= m["max"]:
                raise ValueError("Capped upgrade")
            before, after = variant(key, level), variant(key, level + 1)
            out.update(upgrade_delta=1, cost_delta=after["cost"] - before["cost"])
            for name in ("damage", "block"):
                out[name + "_delta"] += after["stats"].get(name, 0) - before["stats"].get(name, 0)
        elif purpose == "enchant":
            if not selection.get("enchantment_id") or "amount" not in selection:
                reasons.add("enchantment_offer")
                continue
            out.update(
                enchantment(
                    mod.identity if mod else None,
                    mod.fields.get("amount", 0) if mod else 0,
                    resolve(selection["enchantment_id"], "ENCHANTMENT"),
                    selection["amount"],
                    stackable=amounts.get("stackable", False),
                    replace=amounts.get("replace", False),
                )
            )
        elif purpose == "exhaust":
            out["exhaust"] += 1
            if ident in ("RELIC.TOASTY_MITTENS", "POWER.TYRANNY_POWER"):
                out["strength"] = int(ident == "RELIC.TOASTY_MITTENS")
            elif ident in ("CARD.BRAND", "CARD.BURNING_PACT", "CARD.SCAVENGE"):
                if lv is None:
                    reasons.add("source_level")
                    continue
                field, stat = {
                    "CARD.BRAND": ("strength", "strengthpower"),
                    "CARD.BURNING_PACT": ("draw", "cards"),
                    "CARD.SCAVENGE": ("energy_next_turn", "energy"),
                }[ident]
                out[field] = int(variant(ident, lv)["stats"][stat])
        elif purpose == "discard":
            out.update(discard=1, hand_delta=-1)
        elif purpose == "fetch_to_hand":
            out["hand_delta"] += 1
            if ident:
                discard = ident in {
                    "CARD.DREDGE",
                    "CARD.GRAVEBLAST",
                    "CARD.HOLOGRAM",
                    "CARD.NEOWS_FURY",
                    "POTION.LIQUID_MEMORIES",
                }
                out.update(from_discard=int(discard), from_draw=int(not discard))
                if ident == "POTION.LIQUID_MEMORIES":
                    out["temporary_cost"] = 0
                if ident == "CARD.KI_CHANT" and "discard" not in amounts:
                    reasons.add("unpicked_count")
        elif purpose == "modify_cost_replay":
            out["replay"] += 1
            v = variant(key, level)
            out["cost_delta"] += int(not v["x"] and v["cost"] >= 0)
        elif purpose == "choose_add":
            out["copies"] += amounts.get("copies", 1)
        elif purpose == "copy_next_turn":
            if ident == "CARD.NIGHTMARE":
                out["next_copies"] += 3
            elif "copies" in amounts:
                out["next_copies"] += amounts["copies"]
            else:
                reasons.add("copies")
        else:
            out[purpose] += 1
    combat = combat or {}
    if purpose == "discard":
        sly_effects(combat, selected, out, reasons)
    elif out.get("hand_delta", 0) > 0:
        if "hand" in combat:
            out["hand_delta"] = min(out["hand_delta"], max(0, 10 - len(combat["hand"])))
        else:
            del out["hand_delta"]
            reasons.add("hand_capacity")
    # Amalgamator removes the chosen pair and adds one Ultimate card.
    if ident == "EVENT.AMALGAMATOR" and purpose == "remove":
        if len(selected) != 2:
            raise ValueError("Amalgamator requires a pair")
        out["deck_delta"] += 1
    for name in (
        "strength",
        "draw",
        "discard",
        "replay",
        "cost_delta",
        "buffs",
        "energy_now",
        "temporary_cost",
    ):
        if name in amounts:
            if name == "strength" and name in out and out[name] != amounts[name]:
                raise ValueError("Conflicting selector buff")
            out[name] = amounts[name]
    return dict(out), children, tuple(sorted(reasons))
