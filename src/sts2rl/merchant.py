"""Choose an affordable basket while retaining gold for subsequent shops."""

from .native import discard_potion, legal_actions, use_shop_potion
from .run_policy import _card_id


_SHOP_S_TIER_POTIONS = frozenset({
    "FAIRY_IN_A_BOTTLE",
    "GHOST_IN_A_JAR",
    "AMBERGRIS",
    "HEART_OF_IRON",
    "MAZALETHS_GIFT",
    "POWDERED_DEMISE",
    "FYSH_OIL",
    "DEXTERITY_POTION",
    "STRENGTH_POTION",
    "LIQUID_BRONZE",
    "LUCKY_TONIC",
    "BLESSING_OF_THE_FORGE",
    "CLARITY",
    "POISON_POTION",
    "DUPLICATOR",
    "ENTROPIC_BREW",
    "FRUIT_JUICE",
})
_SHOP_LOW_TIER_POTIONS = frozenset({
    "FIRE_POTION",
    "BLOCK_POTION",
    "WEAK_POTION",
    "VULNERABLE_POTION",
    "SPEED_POTION",
    "FLEX_POTION",
    "POTION_SHAPED_ROCK",
    "POTION_OF_BINDING",
    "EXPLOSIVE_AMPOULE",
    "COLORLESS_POTION",
    "ATTACK_POTION",
    "SKILL_POTION",
    "ENERGY_POTION",
    "SWIFT_POTION",
    "FEAR_POTION",
    "BLOOD_POTION",
    "STEROID_POTION",
    "ANCIENT_POTION",
})


def _potion_id(item) -> str:
    raw = item.get("id") or item.get("name") or ""
    return raw.removeprefix("POTION.").upper().replace(" ", "_").replace("'", "")


def _potion_tier(item) -> int:
    pid = _potion_id(item)
    if pid == "FOUL_POTION":
        return 0
    if pid in _SHOP_S_TIER_POTIONS:
        return 3
    if pid in _SHOP_LOW_TIER_POTIONS:
        return 1
    return 2


def _is_removable(card):
    cid = _card_id(card)
    if cid == "ASCENDERS_BANE" or card.get("removable") is False:
        return False
    return "Eternal" not in (card.get("keywords") or ())


def marginal_removal_value(card, deck, grade, *, act=1, keep_quests=False):
    """Estimate the marginal gain of permanently deleting one eligible card."""
    if not _is_removable(card):
        return -100.0
    cid = _card_id(card)
    card_score = grade(card)
    bad_types = ("Curse", "Status") if keep_quests else ("Curse", "Status", "Quest")
    if card.get("type") in bad_types:
        return 15.0 + max(0.0, -card_score) * 0.35
    if keep_quests and card.get("type") == "Quest":
        return -90.0
    removable = [c for c in deck if _is_removable(c)]
    if not removable:
        return 0.0
    deck_mean = sum(grade(c) for c in removable) / len(removable)
    drag = max(0.0, deck_mean - card_score)
    is_basic = card.get("rarity") == "Basic" or cid in ("STRIKE_SILENT", "DEFEND_SILENT")
    value = drag * 0.75 + (4.2 if is_basic else 0.0)
    if len(deck) > 12:
        value += min(3.0, (len(deck) - 12) * 0.25)
    if card.get("upgrades", 0) or card.get("upgraded"):
        value -= 1.5
    attacks = sum(c.get("type") == "Attack" for c in deck)
    blocks = sum(
        bool((c.get("stats") or {}).get("block") or (c.get("stats") or {}).get("calculatedblock"))
        for c in deck
    )
    if act == 1 and card.get("type") == "Attack" and attacks <= 4:
        value -= 2.5
    card_has_block = bool(
        (card.get("stats") or {}).get("block") or (card.get("stats") or {}).get("calculatedblock")
    )
    if card_has_block and blocks <= 4:
        value -= 2.5
    if card_score > deck_mean + 1.0 and not is_basic:
        value = min(value, deck_mean - card_score)
    return value


def _retained_gold_value(gold, unit, act, floor):
    """Concave value of retained gold: high utility up to 200g, diminishing above 400g."""
    g = max(0.0, float(gold))
    tier1 = min(g, 200.0)
    tier2 = min(max(0.0, g - 200.0), 200.0)
    tier3 = max(0.0, g - 400.0)
    return unit * (tier1 + 0.55 * tier2 + 0.20 * tier3)


def merchant_choice(
    state,
    grade,
    *,
    reserve,
    permanent,
    marginal_removal=False,
    gold_curve=False,
    potion_capacity=False,
    shop_fixes_v4=False,
    unified_card_values=False,
    positive_cards_only=False,
    card_adjust=None,
    shop_potions_v73=False,
):
    player = state["player"]
    gold = player["gold"]
    act = state["context"]["act"]
    floor = state["context"]["floor"]
    hp = player["hp"] / player["max_hp"]
    cards = player["deck"]
    if shop_potions_v73:
        held = player.get("potions") or ()
        # 1. Throw Foul Potion at Merchant for +100g if usable; otherwise discard it to free the belt slot.
        for pot in held:
            pid = _potion_id(pot)
            if pid == "FOUL_POTION":
                if pot.get("can_use"):
                    return use_shop_potion(state, pot["index"])
                return discard_potion(state, pot["index"])
            if pid == "FRUIT_JUICE" and pot.get("can_use"):
                return use_shop_potion(state, pot["index"])
        # 2. If belt is full and holds a low-tier potion while shop stocks an affordable S-tier potion
        #    that would actually be purchased once a slot opens, discard the weakest held potion first.
        max_pots = int(player.get("max_potions", 2))
        if len(held) >= max_pots:
            low_held = [p for p in held if _potion_tier(p) <= 1]
            s_shop = [
                item
                for item in state.get("potions", ())
                if item.get("is_stocked")
                and item.get("cost", gold + 1) <= gold
                and _potion_tier(item) >= 3
            ]
            if low_held and s_shop:
                worst = min(low_held, key=lambda p: (_potion_tier(p), p["index"]))
                virt_player = {
                    **player,
                    "potions": [p for p in held if p["index"] != worst["index"]],
                }
                virt_state = {
                    **state,
                    "player": virt_player,
                    "potions": [{**it, "can_procure": True} for it in state.get("potions", ())],
                }
                sim = merchant_choice(
                    virt_state,
                    grade,
                    reserve=reserve,
                    permanent=permanent,
                    marginal_removal=marginal_removal,
                    gold_curve=gold_curve,
                    potion_capacity=potion_capacity,
                    shop_fixes_v4=shop_fixes_v4,
                    unified_card_values=unified_card_values,
                    positive_cards_only=positive_cards_only,
                    card_adjust=card_adjust,
                    shop_potions_v73=False,
                )
                if sim.kind == "buy_potion":
                    bought = next(
                        (it for it in state.get("potions", ()) if it["index"] == sim.args["potion_index"]),
                        None,
                    )
                    if bought is not None and _potion_tier(bought) >= 3:
                        return discard_potion(state, worst["index"])
    actions = legal_actions(state)
    leave = next(a for a in actions if a.kind == "leave_room")
    budget = gold
    # Value declines near the end of the last act, when there may be no further merchant.
    unit = reserve * (0.035 if act == 3 and floor >= 8 else 0.070)
    offers = []
    for action in actions:
        kind = action.kind
        if kind == "leave_room":
            continue
        if kind == "remove_card":
            cost = state["card_removal_cost"]
            if marginal_removal:
                value = max(
                    (
                        marginal_removal_value(
                            c, cards, grade, act=act, keep_quests=shop_fixes_v4
                        )
                        for c in cards
                    ),
                    default=0.0,
                )
            else:
                curse = any(
                    c.get("type") == "Curse" and _card_id(c) != "ASCENDERS_BANE" for c in cards
                )
                value = 15.0 if curse else 3.0 + min(4.0, max(0, len(cards) - 13) * 0.28)
        else:
            category, key = {
                "buy_card": ("cards", "card_index"),
                "buy_relic": ("relics", "relic_index"),
                "buy_potion": ("potions", "potion_index"),
            }[kind]
            item = next(x for x in state[category] if x["index"] == action.args[key])
            cost = item["cost"]
            desc = (item.get("description") or "").lower()
            name = item.get("name", "")
            if kind == "buy_card":
                if unified_card_values:
                    raw = grade(item)
                    if positive_cards_only and raw <= 0:
                        continue
                    value = 1.4 + raw
                elif shop_fixes_v4:
                    raw_cid = item.get("id") or item.get("name") or ""
                    cid = raw_cid.removeprefix("CARD.").upper().replace(" ", "_") if isinstance(raw_cid, str) else ""
                    if cid == "THE_GAMBIT":
                        value = -10.0
                    elif cid == "PANIC_BUTTON":
                        value = -4.0
                    else:
                        value = 1.4 + max(-6, grade(item))
                else:
                    value = 1.4 + max(-6, grade(item))
                if card_adjust is not None:
                    value = card_adjust(item, value)
            elif kind == "buy_potion":
                empty_bonus = 2.7 if (not shop_fixes_v4 and not player["potions"]) else 0.0
                value = (
                    (2.3 + empty_bonus)
                    + (2 if floor >= 12 else 0)
                    + 2 * (1 - hp)
                )
                pid = _potion_id(item)
                if shop_potions_v73 and pid == "FOUL_POTION":
                    value = -100.0
                elif name in (
                    "Fairy in a Bottle",
                    "Ghost in a Jar",
                    "Ambergris",
                    "Heart of Iron",
                    "Mazaleth's Gift",
                    "Powdered Demise",
                ):
                    value += 7
                elif shop_potions_v73 and pid in _SHOP_S_TIER_POTIONS:
                    value += 4.5
                if "cannot" in desc:
                    value -= 2
            else:
                value = 12.0
                if "each combat" in desc or "every combat" in desc or "each turn" in desc:
                    value += 4.0
                if "strength" in desc or "dexterity" in desc:
                    value += 4.0
                if "energy" in desc or "free to play" in desc:
                    value += 5.0
                if "block" in desc and "combat" in desc:
                    value += 2.0
                if "heal" in desc or "max hp" in desc:
                    value += 3.5 * (1.35 - hp)
                if "card reward" in desc and "rare" not in desc:
                    value -= 1.5
                if name in (
                    "Kunai",
                    "Shuriken",
                    "Ornamental Fan",
                    "Tough Bandages",
                    "Tingsha",
                    "Letter Opener",
                    "Tungsten Rod",
                    "Meat on the Bone",
                    "Torii",
                    "Unceasing Top",
                    "Incense Burner",
                ):
                    value += 5.0
                if name in (
                    "White Star",
                    "Ceramic Fish",
                    "Tiny Chest",
                    "Juzu Bracelet",
                    "Dingy Rug",
                ):
                    value -= 5.0
                value *= permanent
        offers.append((action, cost, value))
    # Each listed purchase is available at most once at the current prices. Replan after the best first purchase.
    if potion_capacity:
        if "max_potions" in player:
            potion_cap = max(0, int(player["max_potions"]) - len(player["potions"]))
        else:
            # Standard A10 runs have at least 2 slots; when already >=2 held (e.g. Potion Belt), plan 1 and reobserve.
            potion_cap = max(1, 2 - len(player["potions"]))
        states = {(0, 0): (0.0, ())}
        for i, (act_i, cost, value) in enumerate(offers):
            is_pot = int(act_i.kind == "buy_potion")
            for (spent, pots), (benefit, basket) in list(states.items()):
                price = spent + cost
                next_pots = pots + is_pot
                extra_first_pot = (
                    2.7
                    if (shop_fixes_v4 and is_pot and pots == 0 and not player["potions"])
                    else 0.0
                )
                if (
                    price <= budget
                    and next_pots <= potion_cap
                    and benefit + value + extra_first_pot
                    > states.get((price, next_pots), (-float("inf"), ()))[0]
                ):
                    states[(price, next_pots)] = (
                        benefit + value + extra_first_pot,
                        basket + (i,),
                    )

        def quality(entry):
            (spent, _), (benefit, _) = entry
            retained = gold - spent
            if gold_curve:
                return (
                    benefit
                    + _retained_gold_value(retained, unit, act, floor)
                    - _retained_gold_value(gold, unit, act, floor)
                )
            savings = 0.0 if act == 3 else min(140, retained) * 0.019 * reserve
            return benefit - spent * unit + savings

        _, (_, best) = max(states.items(), key=quality)
    elif shop_fixes_v4 and not player["potions"]:
        states = {(0, 0): (0.0, ())}
        for i, (act_i, cost, value) in enumerate(offers):
            is_pot = int(act_i.kind == "buy_potion")
            for (spent, has_pot), (benefit, basket) in list(states.items()):
                price = spent + cost
                next_has_pot = 1 if (has_pot or is_pot) else 0
                extra_first_pot = 2.7 if (is_pot and has_pot == 0) else 0.0
                cand_benefit = benefit + value + extra_first_pot
                if (
                    price <= budget
                    and cand_benefit
                    > states.get((price, next_has_pot), (-float("inf"), ()))[0]
                ):
                    states[(price, next_has_pot)] = (cand_benefit, basket + (i,))

        def quality(entry):
            (spent, _), (benefit, _) = entry
            retained = gold - spent
            if gold_curve:
                return (
                    benefit
                    + _retained_gold_value(retained, unit, act, floor)
                    - _retained_gold_value(gold, unit, act, floor)
                )
            savings = 0.0 if act == 3 else min(140, retained) * 0.019 * reserve
            return benefit - spent * unit + savings

        _, (_, best) = max(states.items(), key=quality)
    else:
        states = {0: (0.0, ())}
        for i, (_, cost, value) in enumerate(offers):
            for spent, (benefit, basket) in list(states.items()):
                price = spent + cost
                if price <= budget and benefit + value > states.get(price, (-float("inf"), ()))[0]:
                    states[price] = (benefit + value, basket + (i,))

        def quality(entry):
            spent, (benefit, _) = entry
            retained = gold - spent
            if gold_curve:
                return (
                    benefit
                    + _retained_gold_value(retained, unit, act, floor)
                    - _retained_gold_value(gold, unit, act, floor)
                )
            savings = 0.0 if act == 3 else min(140, retained) * 0.019 * reserve
            return benefit - spent * unit + savings

        _, (_, best) = max(states.items(), key=quality)
    if not best:
        return leave
    first = max(
        best, key=lambda i: (offers[i][0].kind == "buy_relic", offers[i][2] - offers[i][1] * unit)
    )
    return offers[first][0]


class PendingRelicPurchase:
    """Track paid relics while their native card-selection prompt is being resolved."""

    def __init__(self):
        self.paid = {}

    def observe(self, before, action, after):
        if before.get("decision") == "map_select":
            self.paid.clear()
        if action.kind != "buy_relic" or after.get("decision") != "card_select":
            return
        if after["player"]["gold"] >= before["player"]["gold"] or len(after["player"]["relics"]) <= len(before["player"]["relics"]):
            return
        index = action.args["relic_index"]
        item = next(r for r in before["relics"] if r["index"] == index)
        self.paid[index] = (item["name"], item["cost"])

    def corrected_view(self, state, chosen):
        if chosen.kind != "buy_relic" or not self.paid:
            return None
        index = chosen.args["relic_index"]
        item = next(r for r in state["relics"] if r["index"] == index)
        if self.paid.get(index) != (item["name"], item["cost"]):
            return None
        return {**state, "relics": [
            {**r, "is_stocked": False} if self.paid.get(r["index"]) == (r["name"], r["cost"]) else r
            for r in state["relics"]
        ]}
