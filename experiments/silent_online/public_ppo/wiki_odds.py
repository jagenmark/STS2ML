"""Public rule functions from sts2wiki/odds_calc.py, game v0.111.0."""

from collections import Counter


def grab_bag_next_odds(
    pool_ids: list[str],
    seen_history: list[str],
    encounters: dict[str, dict],
) -> dict[str, float]:
    """Exact next-draw probability under weight-1.0 GrabBag + AddWithoutRepeatingTags.

    Simulates the GrabBag state from the observed prefix (exact when no refill ambiguity,
    which holds whenever each seen encounter came from the current bag cycle).
    """
    if not pool_ids:
        return {}
    pool_set = list(pool_ids)
    bag = list(pool_set)
    prev: str | None = None
    for s in seen_history:
        if not bag:
            bag = list(pool_set)
        if s in bag:
            bag.remove(s)
        else:
            # Bag refilled before this draw
            bag = [x for x in pool_set if x != s]
        prev = s

    if not bag:
        bag = list(pool_set)

    prev_tags = set(encounters.get(prev, {}).get("tags", [])) if prev else set()

    def allowed(eid: str) -> bool:
        if prev is None:
            return True
        if eid == prev:
            return False
        etags = set(encounters.get(eid, {}).get("tags", []))
        return not (prev_tags & etags)

    eligible = [eid for eid in bag if allowed(eid)]
    if not eligible:
        eligible = list(bag)

    counts = Counter(eligible)
    total = len(eligible)
    return {eid: counts[eid] / total for eid in pool_ids}


def event_is_allowed(
    event_id: str,
    *,
    act_index: int,
    total_floor: int,
    gold: int,
    hp: int,
    max_hp: int,
    potions: int,
    relics: int,
) -> tuple[bool, str | None]:
    """Evaluate exact v0.111.0 IsAllowed conditions for solo Silent A10."""
    if event_id == "WAR_HISTORIAN_REPY":
        return False, "alltid inaktiverad i v0.111.0"
    if event_id == "BRAIN_LEECH":
        return (act_index < 2), "Act 1–2"
    if event_id == "ROOM_FULL_OF_CHEESE":
        return (act_index < 2), "Act 1–2"
    if event_id == "CRYSTAL_SPHERE":
        return (act_index > 0 and gold >= 100), "Act 2–3 & ≥100g"
    if event_id == "DOLL_ROOM":
        return (act_index == 1), "Act 2"
    if event_id == "FAKE_MERCHANT":
        return (act_index >= 1 and gold >= 100), "Act 2–3 & ≥100g (solo)"
    if event_id == "POTION_COURIER":
        return (act_index > 0), "Act 2–3"
    if event_id == "RANWID_THE_ELDER":
        return (act_index > 0 and relics >= 1), "Act 2–3 & relik"
    if event_id == "RELIC_TRADER":
        return (act_index > 0 and relics >= 5), "Act 2–3 & ≥5 reliker"
    if event_id == "SYMBIOTE":
        return (act_index > 0), "Act 2–3"
    if event_id == "STONE_OF_ALL_TIME":
        return (act_index == 1 and potions >= 1), "Act 2 & ≥1 potion"
    if event_id == "TEA_MASTER":
        return (act_index < 2 and gold >= 150), "Act 1–2 & ≥150g"
    if event_id == "WELCOME_TO_WONGOS":
        return (act_index == 1 and gold >= 100), "Act 2 & ≥100g"
    if event_id == "THE_LEGENDS_WERE_TRUE":
        return (act_index == 0 and hp > 10), "Act 1 & >10 HP"
    if event_id == "THE_FUTURE_OF_POTIONS":
        return (potions >= 2), "≥2 potions"
    if event_id == "SLIPPERY_BRIDGE":
        return (total_floor > 6), "Total våning > 6"
    if event_id == "PUNCH_OFF":
        return (total_floor >= 6), "Total våning ≥ 6"
    if event_id == "ENDLESS_CONVEYOR":
        return (gold >= 120), "≥120g"
    if event_id == "MORPHIC_GROVE":
        return (gold >= 100), "≥100g"
    if event_id == "WATERLOGGED_SCRIPTORIUM":
        return (gold >= 55), "≥55g"
    if event_id == "WHISPERING_HOLLOW":
        return (gold >= 44), "≥44g"
    if event_id == "COLOSSAL_FLOWER":
        return (hp >= 19), "≥19 HP"
    if event_id == "ROUND_TEA_PARTY":
        return (hp >= 12), "≥12 HP"
    if event_id == "TRASH_HEAP":
        return (hp > 5), ">5 HP"
    if event_id == "UNREST_SITE":
        return (hp <= max_hp * 0.70), "≤70% HP"
    return True, None
