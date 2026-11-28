"""Deterministic player actions and visible operation continuations."""
from dataclasses import replace
from itertools import combinations
from . import encounters_v91, encounters_v91b, late_encounters, silent_cards

from ._kernels import with_queue, with_state
from .state import (END_TURN, HAND_CAP, Boundary, Card, DrawEffect, Effect, Move, Play, Prompt, Variant,
                    add_power, attack_preview, block_preview, power, target_preview)

# Base, upgraded values from the pinned card models. Hand damage/block fields
# are mutable previews and are deliberately excluded from the projection.
ATTACKS = {
    "STRIKE_SILENT": (6, 9), "NEUTRALIZE": (3, 4), "SHIV": (4, 6),
    "SLICE": (6, 9), "DASH": (10, 13), "DAGGER_THROW": (9, 12),
    "POISONED_STAB": (6, 8), "SUCKER_PUNCH": (8, 10), "BACKSTAB": (11, 15),
    "DAGGER_SPRAY": (4, 6), "FLICK_FLACK": (7, 9), "SKEWER": (8, 11),
    "PREDATOR": (15, 20), "LEADING_STRIKE": (3, 6), "PECK": (2, 2),
    "GRAND_FINALE": (60, 75), "FLECHETTES": (5, 7), "PRECISE_CUT": (13, 16),
}
BLOCKS = {
    "DEFEND_SILENT": (5, 8), "SURVIVOR": (8, 11), "DASH": (10, 13),
    "DEFLECT": (4, 7), "BLUR": (5, 8), "CLOAK_AND_DAGGER": (6, 6),
    "LEG_SWEEP": (11, 14), "BACKFLIP": (5, 8),
}
STATUS = {"BURN", "WITHER", "DAZED", "ASCENDERS_BANE", "VOID", "SLIMED", "INFECTION",
          "CLUMSY", "CURSE_OF_THE_BELL", "FOLLY", "GUILTY", "INJURY", "GREED", "WOUND",
          "SPOILS_MAP", "POOR_SLEEP", "BECKON", "TOXIC"}
UNPLAYABLE = STATUS - {"SLIMED", "TOXIC", "BECKON"}
SKILLS = {
    "ADRENALINE", "BURST", "SURVIVOR", "ACROBATICS", "PREPARED", "CALCULATED_GAMBLE",
    "REFLEX", "TACTICIAN", "BLADE_DANCE", "CLOAK_AND_DAGGER", "MALAISE",
    "DEADLY_POISON", "DEFEND_SILENT", "DEFLECT", "BLUR",
    "FRANTIC_ESCAPE", "SLIMED",
    "SNAKEBITE", "BUBBLE_BUBBLE", "HAZE", "LEG_SWEEP", "BACKFLIP", "ANTICIPATE",
}
CARD_BOUNDARIES = {"NIGHTMARE", "TOOLS_OF_THE_TRADE", "ECHOING_SLASH", "POUNCE", "RICOCHET",
                   "FINISHER", "MEMENTO_MORI", "UP_MY_SLEEVE", "PANIC_BUTTON",
                   "OUTBREAK"}
POWER_CARDS = {"AFTERIMAGE", "WELL_LAID_PLANS", "BUFFER", "FOOTWORK", "NOXIOUS_FUMES", "FAN_OF_KNIVES", "ACCELERANT"}
CARDS = ATTACKS.keys() | BLOCKS.keys() | STATUS | SKILLS | POWER_CARDS | CARD_BOUNDARIES
CARD_FIDELITY_V91B = frozenset({"CAPTURE_SPIRIT", "FINESSE", "SOUL"})
POTIONS = {
    "ENERGY_POTION": ("energy", "energy"), "BLOCK_POTION": ("block", "block"),
    "FIRE_POTION": ("damage", "damage"), "EXPLOSIVE_AMPOULE": ("damage", "damage"),
    "POISON_POTION": ("poison", "poisonpower"), "WEAK_POTION": ("weak", "weakpower"),
    "VULNERABLE_POTION": ("vulnerable", "vulnerablepower"),
    "DEXTERITY_POTION": ("dexterity", "dexteritypower"),
    "STRENGTH_POTION": ("strength", "strengthpower"),
    "GHOST_IN_A_JAR": ("intangible", "intangiblepower"), "SWIFT_POTION": ("draw", "cards"),
    "DUPLICATOR": ("duplication", None),
    "SPEED_POTION": ("speed", "dexteritypower"), "GIGANTIFICATION_POTION": ("gigantification", None),
    "LIQUID_BRONZE": ("thorns", "thornspower"), "HEART_OF_IRON": ("plating", "platingpower"),
}
PLAYER_POWERS = {
    "STRENGTH", "DEXTERITY", "WEAK", "VULNERABLE", "FRAIL", "AFTERIMAGE", "BURST",
    "DUPLICATION", "WELL_LAID_PLANS", "BLUR", "BUFFER", "INTANGIBLE", "CONSTRICT", "SHRINK",
    "ARTIFACT", "POISON", "NO_DRAW", "TOOLS_OF_THE_TRADE", "NIGHTMARE", "TAINTED",
    "SPEED_POTION", "GIGANTIFICATION", "DRAW_CARDS_NEXT_TURN", "NOXIOUS_FUMES", "PLATING",
    "THORNS", "ANTICIPATE",
    "ENERGY_NEXT_TURN", "FAN_OF_KNIVES", "ACCELERANT", "VIGOR", "ACCURACY", "RITUAL", "DISINTEGRATION", "REGEN", "CLARITY", "RADIANCE",
    "PHANTOM_BLADES",
}
ENEMY_POWERS = {
    "STRENGTH", "WEAK", "VULNERABLE", "POISON", "ARTIFACT", "BUFFER", "INTANGIBLE",
    "VITAL_SPARK", "SANDPIT", "SLIPPERY",
    "PLOW", "BURROWED", "MINION", "ASLEEP", "PLATING", "HARD_TO_KILL", "IMBALANCED",
    "TERRITORIAL", "STEAM_ERUPTION", "PERSONAL_HIVE", "CURL_UP", "THORNS",
    "FLUTTER", "SWIPE", "ESCAPE_ARTIST", "ILLUSION", "RAVENOUS", "RITUAL", "HATCH", "INFESTED", "SLUMBER", "REATTACH",
}
# These hooks finish before the first decision or act after the combat exit.
PASSIVE_RELICS = {
    "LOST_COFFER", "LARGE_CAPSULE", "SWORD_OF_STONE", "GOLDEN_PEARL", "LEAD_PAPERWEIGHT",
    "NUTRITIOUS_OYSTER", "POMANDER", "STONE_HUMIDIFIER", "FESTIVE_POPPER", "SMALL_CAPSULE",
    "AMETHYST_AUBERGINE", "BOOK_OF_FIVE_RINGS", "REGAL_PILLOW", "RED_MASK", "NEW_LEAF",
    "GORGET", "ODDLY_SMOOTH_STONE", "POTION_BELT", "WHETSTONE", "ETERNAL_FEATHER",
    "BAG_OF_MARBLES", "PLANISPHERE", "WINGED_BOOTS", "JUZU_BRACELET", "PAELS_TOOTH",
    "VERY_HOT_COCOA", "YUMMY_COOKIE", "SAND_CASTLE", "WAR_PAINT", "ALCHEMICAL_COFFER",
    "PAELS_HORN", "BING_BONG", "TOUCH_OF_OROBAS", "MEAL_TICKET", "FISHING_ROD",
    "GAMBLING_CHIP", "LUCKY_FYSH", "ASTROLABE", "VAJRA", "BRONZE_SCALES",
    "ELECTRIC_SHRYMP",
    "SCROLL_BOXES", "NEOWS_TALISMAN", "VENERABLE_TEA_SET", "PETRIFIED_TOAD",
    "TEA_OF_DISCOURTESY", "TWISTED_FUNNEL", "STONE_CRACKER",
    "TINY_MAILBOX", "PRAYER_WHEEL", "BELLOWS", "FROZEN_EGG", "MOLTEN_EGG", "TOXIC_EGG",
    "GIRYA", "VEXING_PUZZLEBOX", "PAELS_WING", "LASTING_CANDY", "PANTOGRAPH", "GLASS_EYE",
    "BOWLER_HAT", "SIGNET_RING", "WAR_HAMMER", "SILKEN_TRESS",
    "PHILOSOPHERS_STONE", "ECTOPLASM", "WHITE_BEAST_STATUE", "CALLING_BELL",
    "AKABEKO", "BLOOD_SOAKED_ROSE", "LAVA_ROCK", "ARCANE_SCROLL", "NINJA_SCROLL",
    "LEES_WAFFLE", "SOZU", "NUTRITIOUS_SOUP", "SHOVEL", "MINIATURE_TENT",
    "SEA_GLASS", "WHITE_STAR", "THE_COURIER", "OLD_COIN", "MAW_BANK", "EMPTY_CAGE",
    "MEMBERSHIP_CARD", "BLESSED_ANTLER", "BLACK_STAR",
}
RELICS = PASSIVE_RELICS | {
    "RING_OF_THE_SNAKE", "CLOAK_CLASP", "LANTERN", "STRAWBERRY", "PEAR", "MANGO",
    "ANCHOR", "BAG_OF_PREPARATION", "BLOOD_VIAL", "ORICHALCUM", "HAPPY_FLOWER",
    "BOOMING_CONCH", "KALEIDOSCOPE", "LAVA_LAMP", "NEOWS_SACRIFICE", "PHIAL_HOLSTER",
    "PRECISE_SCISSORS", "SILVER_CRUCIBLE", "CURSED_PEARL", "RING_OF_THE_DRAKE",
    "SPARKLING_ROUGE", "PAELS_BLOOD", "PAELS_TEARS", "UNCEASING_TOP",
    "PUMPKIN_CANDLE", "PRISMATIC_GEM", "PAELS_FLESH", "CANDELABRA",
    "RIPPLE_BASIN", "KUSARIGAMA", "PAPER_KRANE", "DAUGHTER_OF_THE_WIND",
    "PENDULUM", "HORN_CLEAT", "STRIKE_DUMMY", "MINIATURE_CANNON", "TUNING_FORK",
    "LIZARD_TAIL", "GAME_PIECE", "MUMMIFIED_HAND", "REPTILE_TRINKET", "PERMAFROST",
    "CENTENNIAL_PUZZLE", "GREMLIN_HORN",
    "LETTER_OPENER", "CAPTAINS_WHEEL", "UNSETTLING_LAMP", "PARRYING_SHIELD", "TINGSHA",
    "SNECKO_SKULL", "NUNCHAKU", "ORNAMENTAL_FAN", "CHANDELIER", "PEN_NIB",
    "SEAL_OF_GOLD", "ART_OF_WAR", "VELVET_CHOKER", "POCKETWATCH", "VAMBRACE", "JOSS_PAPER",
}
KEYWORDS = {"Exhaust", "Ethereal", "Innate", "Retain", "Sly", "Unplayable", "Eternal"}
MAX_EVENTS = 40
HALLWAY_RELICS = {"DOLLYS_MIRROR", "BURNING_STICKS", "BEATING_REMNANT"}
SIMPLE_CARDS = {"STRIKE_SILENT", "DEFEND_SILENT", "SLICE", "SHIV", "DEFLECT", "BACKSTAB", "DASH"}
DEBUFFS = {
    "NEUTRALIZE": (("WEAK", 1, 1),), "SUCKER_PUNCH": (("WEAK", 1, 1),),
    "DEADLY_POISON": (("POISON", 5, 2),), "POISONED_STAB": (("POISON", 3, 1),),
    "SNAKEBITE": (("POISON", 7, 3),), "LEG_SWEEP": (("WEAK", 2, 1),),
    "HAZE": (("POISON", 4, 2), ("WEAK", 1, 1)),
}


def card_supported(v, late=False, *, kaiser=False, silent_cards_v66=False, silent_cards_v67=False,
                   resilient_v72=False, card_fidelity_v91b=False):
    if resilient_v72:
        return True
    silent_cards_v66 = silent_cards_v66 or silent_cards_v67
    tainted = (len(v.modifier) == 1 and v.modifier[0][:2] == ("affliction_state", "TAINTED")
               and v.kind == "Skill")
    ember = len(v.modifier) == 1 and v.modifier[0][:2] == ("enchantment_state", "TEZCATARAS_EMBER")
    hexed = (late and len(v.modifier) == 1 and v.modifier[0][:2] == ("affliction_state", "HEXED")
             and "Ethereal" in v.keywords)
    enchanted = late and len(v.modifier) == 1 and v.modifier[0][:2] in (
        ("enchantment_state", "NIMBLE"), ("enchantment_state", "PERFECT_FIT"))
    return ((v.name in CARDS or (silent_cards_v67 and v.name in silent_cards.BATCH2) or (silent_cards_v66 and (v.name in silent_cards.PROMOTED or v.name in silent_cards.WAVE or v.name == "I_AM_INVINCIBLE")) or (late and v.name in late_encounters.CARDS)
             or (kaiser and v.name in ("ENVENOM", "EXTERMINATE"))
             or (card_fidelity_v91b and v.name in CARD_FIDELITY_V91B))
            and v.upgrade in (0, 1) and (not v.modifier or (silent_cards_v66 and v.name == "SHIV" and v.modifier == silent_cards.INK)
                                         or tainted or ember or hexed or enchanted or
                                         (late and len(v.modifier) == 1 and late_encounters.bound(v)))
            and all(k in KEYWORDS for k in v.keywords)
            and all(f in ("costs_x", "exhaust_on_next_play", "retain_this_turn", "sly_this_turn")
                    for f in v.flags)
            and ("costs_x" in v.flags) == (v.name in ("MALAISE", "SKEWER")))


def can_play(state, v):
    if state.encounters_complete_v91 and encounters_v91.SMOG in v.modifier:
        return False
    if state.late and state.bound_used and late_encounters.bound(v):
        return False
    if state.late and (limit := power(state.powers, "SLOTH")) and state.sloth_plays >= limit:
        return False
    if state.resilient_v72 and ("star_cost" in v.flags or "stars_x" in v.flags):
        return False
    return (not any(r.name == "VELVET_CHOKER" and (r.counter or 0) >= power(r.stats, "cards") for r in state.relics)
            and v.name not in UNPLAYABLE and "Unplayable" not in v.keywords
            and (v.name != "GRAND_FINALE" or not state.draw)
            and ("costs_x" in v.flags or 0 <= v.cost <= state.energy))


def admission(projected):
    return next(admission_reasons(projected), None)


def admission_reasons(projected):
    state = projected.state
    if state.resilient_v72:
        for v in state.play:
            if not state.prompt:
                yield f"active play pile/{v.name}"
        return
    for name, _ in state.powers:
        if state.encounters_complete_v91 and name in encounters_v91.PLAYER_POWERS:
            continue
        if (state.v61_rules or state.silent_cards_v66) and name == "THE_HUNT":
            continue  # The extra reward is resolved after combat.
        if state.hallway and name == "TENDER":
            if state.tender_plays < 0 or power(state.powers, "ARTIFACT"):
                yield "unwitnessed tender count or artifact"
            continue
        if state.silent_cards_v67 and name in ("MASTER_PLANNER", "WRAITH_FORM"):
            continue
        if name not in PLAYER_POWERS and not (state.silent_cards_v66 and name in silent_cards.PLAYER) and not (state.late and name in late_encounters.PLAYER):
            yield f"player power/{name}"
    for relic in state.relics:
        if state.kaiser_v63 and relic.name in ("GHOST_SEED", "CAULDRON") and relic.stacks == 1:
            # Ghost Seed's Ethereal keyword is already public on every affected card.
            continue
        if state.kaiser_v63 and relic.name == "BEATING_REMNANT" and relic.stacks == 1 and state.remnant_floor is not None:
            continue
        if state.hallway and relic.name == "BEATING_REMNANT" and state.remnant_floor is None:
            yield "unwitnessed remnant damage"
        if state.v61_rules and relic.name == "TOY_BOX" and (relic.used or relic.counter == 0):
            yield "spent toy box wax relic"
        if relic.name == "VAMBRACE" and relic.status == "Active" and (
            power(state.powers, "AFTERIMAGE") or any(r.name in ("ORNAMENTAL_FAN", "DAUGHTER_OF_THE_WIND", "TUNING_FORK")
                                                     for r in state.relics)
        ):
            yield "vambrace triggered block ordering"
        if (relic.name not in RELICS and not (state.late and relic.name in late_encounters.RELICS)
                and not (state.hallway and relic.name in HALLWAY_RELICS)) or relic.stacks != 1:
            yield f"relic/{relic.name}"
    for card, playable in zip(state.hand, projected.playable):
        v = card.variant
        plain = replace(v, modifier=tuple(m for m in v.modifier if m != encounters_v91.SMOG)) \
            if state.encounters_complete_v91 and encounters_v91.SMOG in v.modifier else v
        if not card_supported(plain, state.late, kaiser=state.kaiser_v63, silent_cards_v66=state.silent_cards_v66,
                              silent_cards_v67=state.silent_cards_v67, card_fidelity_v91b=state.card_fidelity_v91b):
            yield f"card/{v.name}"
        elif v.modifier and v.modifier[0][:2] == ("affliction_state", "TAINTED") and not any(
            e.name == "INFESTED_PRISM" and power(e.powers, "VITAL_SPARK") == v.modifier[0][2]
            for e in state.enemies
        ):
            yield f"tainted source/{v.name}"
        # During a pending prompt CanPlay is a UI preview rather than an action.
        elif not state.prompt and playable != can_play(state, v):
            yield f"legality/{v.name}"
    for enemy in state.enemies:
        for name, _ in enemy.powers:
            if state.encounters_complete_v91 and enemy.name in encounters_v91.PROFILES and name in encounters_v91.ENEMY_POWERS:
                continue
            if name not in ENEMY_POWERS and not (state.silent_cards_v66 and name in silent_cards.ENEMY) and not (state.late and name in late_encounters.ENEMY):
                yield f"enemy power/{name}"
    for v in state.play:
        if not state.prompt:
            yield f"active play pile/{v.name}"


def targets(state, target):
    if target == "AnyEnemy":
        return tuple(enemy.slot for enemy in state.enemies if enemy.hp > 0)
    return (-1,)


def legal(state):
    if state.outcome or state.boundary:
        return ()
    if state.prompt:
        p = state.prompt
        return tuple(Move("select_cards", selection=slots) for count in range(p.minimum, p.maximum + 1)
                     for slots in combinations(p.candidates, count))
    return (*(
        Move("play_card", c.slot, target) for c in state.hand if can_play(state, c.variant)
        for target in targets(state, c.variant.target)
    ), *(
        Move("use_potion", potion.slot, target) for potion in state.potions if potion.usable
        for target in targets(state, potion.target)
    ), END_TURN)


def boundary(state, reason, count=0, shuffle=False):
    return with_state(state, boundary=Boundary(reason, count, shuffle))


def draw(state, count, *, source="", escape_plan=None, expertise=False):
    if state.late and any(r.name == "FIDDLE" and not r.used for r in state.relics):
        return state
    count = min(count, HAND_CAP - len(state.hand), len(state.draw) + len(state.discard))
    if count > 0 and not power(state.powers, "NO_DRAW"):
        if state.draw_select_v91b_v2:
            if not source:
                return boundary(state, "unqualified draw")
            effect = DrawEffect(source, escape_plan, expertise)
            return silent_cards.draw_known(state, count, escape_plan, expertise=expertise, effect=effect)
        if state.silent_cards_v66 and (expertise or escape_plan or power(state.powers, "CORROSIVE_WAVE") or power(state.powers, "SPEEDSTER")):
            return silent_cards.draw_known(state, count, escape_plan, expertise=expertise)
        return boundary(state, "draw", count, count > len(state.draw))
    return state


def outside_hand(variant, *, keep_turn_flags=False):
    if variant.free_skill_cost >= 0:
        variant = replace(variant, cost=variant.free_skill_cost, free_skill_cost=-1, bullet_time_free=False)
    if keep_turn_flags:
        return variant
    # Historical projection discards temporary hand metadata at the pile boundary.
    flags = tuple(flag for flag in variant.flags
                  if flag not in ("exhaust_on_next_play", "retain_this_turn", "sly_this_turn"))
    return replace(variant, flags=flags) if flags != variant.flags else variant


def _put(state, zone, variant):
    variant = outside_hand(variant, keep_turn_flags=state.silent_cards_v67)
    return replace(state, **{zone: tuple(sorted((*getattr(state, zone), variant)))})


def block_gain(base, powers, modified=True, *, multiplier=1):
    if modified:
        base = max(0, base + power(powers, "DEXTERITY")) * multiplier
        if power(powers, "FRAIL"):
            return max(0, ((base * 3) << power(powers, "SHADOWMELD")) // 4)
    base <<= power(powers, "SHADOWMELD")
    return max(0, base)


def unpowered_block(state, amount):
    return amount << power(state.powers, "SHADOWMELD") if state.silent_cards_v66 else amount


def lose_hp(hp, block, powers, amount, *, bypass=False, reduction=0):
    if amount <= 0:
        return hp, block, powers
    if power(powers, "INTANGIBLE"):
        amount = min(amount, 1)
    if not bypass:
        absorbed = min(block, amount)
        block -= absorbed
        amount -= absorbed
    if amount and power(powers, "BUFFER"):
        powers = add_power(powers, "BUFFER", -1)
        amount = 0
    if amount and power(powers, "SLIPPERY"):
        amount = 1
        powers = add_power(powers, "SLIPPERY", -1)
    if amount and (cap := power(powers, "HARD_TO_KILL")):
        amount = min(amount, cap)
    return max(0, hp - max(0, amount - reduction)), block, powers


def _enemy_change(state, slot, fn):
    prior = state.enemies[slot]
    if prior.hp <= 0:
        return state
    enemy = fn(prior)
    if state.combat_bugs_v91b and (unknown := encounters_v91b.unknown_egg_hit(state, prior, enemy.hp)):
        return unknown
    if state.encounters_complete_v91 and enemy.hp < prior.hp:
        if prior.spawn_hp_min:
            return boundary(state, "unrevealed gremlin summon HP")
        enemy = replace(enemy, hp=encounters_v91.limit_hp_loss(prior, enemy.hp))
    enemies = (*state.enemies[:slot], enemy, *state.enemies[slot + 1:])
    state = with_state(state, enemies=enemies)
    if enemy.hp < prior.hp or enemy.block < prior.block:
        from .encounters import after_damage
        return after_damage(state, prior, enemy)
    return state


def _damage(state, slot, base, *, attacker_powers=None, gigantification=False, resolved=False):
    if not resolved and state.encounters_complete_v91 and attacker_powers is not None and state.enemies[slot].slow_plays < 0:
        return boundary(state, "unwitnessed slow count")
    if not resolved and state.late and attacker_powers is not None and power(state.enemies[slot].powers, "SOAR"):
        if not state.resilient_v72:
            return boundary(state, "soaring owl damage")
        base = base // 2
    def resolve(enemy):
        value = base
        if attacker_powers is not None and not resolved:
            value = max(0, value + power(attacker_powers, "STRENGTH"))
            # Multiply before truncating because previews and attacks round once.
            weak = 3 if power(attacker_powers, "WEAK") else 4
            vulnerable = 3 if power(enemy.powers, "VULNERABLE") else 2
            shrink = 7 if power(attacker_powers, "SHRINK") else 10
            flutter = 160 if power(enemy.powers, "FLUTTER") else 80
            scale = 100
            if state.silent_cards_v66:
                if power(enemy.powers, "WEAK"):
                    scale += power(attacker_powers, "TRACKING")
                if power(attacker_powers, "DOUBLE_DAMAGE"):
                    scale *= 2
            value = value * weak * vulnerable * shrink * (3 if gigantification else 1) * scale
            if state.encounters_complete_v91 and enemy.slow_plays:
                value = value * (10 + enemy.slow_plays) // (flutter * 1000)
            else:
                value //= flutter * 100
        hp, block, powers = lose_hp(enemy.hp, enemy.block, enemy.powers, value)
        return replace(enemy, hp=hp, block=block, powers=powers)
    previous = state.enemies[slot]
    player_dead = False
    if (state.combat_bugs_v91b and attacker_powers is not None and previous.hp > 0
            and (thorns := power(previous.powers, "THORNS"))):
        from .end_turn import _hurt

        state = _hurt(state, thorns)
        if state.boundary:
            return state
        # CreatureCmd continues resolving this hit after the before-damage hook.
        player_dead = state.outcome == "dead"
    state = _enemy_change(state, slot, resolve)
    if player_dead:
        return with_state(state, outcome="dead", boundary=None)
    if attacker_powers is not None and previous.hp > 0 and not state.outcome and not state.boundary:
        from .encounters import after_attack
        if (state.late or state.silent_cards_v66) and state.enemies[slot].hp < previous.hp and (venom := power(state.powers, "ENVENOM")):
            state = _debuff(state, slot, "POISON", venom)
            if state.boundary:
                return state
        return after_attack(state, previous, state.enemies[slot])
    return state


def _debuff(state, slot, name, amount):
    if amount <= 0:
        return state
    if name == "POISON" and any(r.name == "SNECKO_SKULL" and not r.used for r in state.relics):
        amount += 1
    if not state.resilient_v72 and any(r.name == "UNSETTLING_LAMP" and r.status == "Active" and not r.used for r in state.relics):
        return boundary(state, "unsettling lamp first debuff")

    def resolve(enemy):
        powers = enemy.powers
        if power(powers, "ARTIFACT"):
            powers = add_power(powers, "ARTIFACT", -1)
        else:
            powers = add_power(powers, name, -amount if name == "STRENGTH" else amount)
        return replace(enemy, powers=powers)
    return _enemy_change(state, slot, resolve)


def _add_player_power(state, name, amount):
    return with_state(state, powers=add_power(state.powers, name, amount))


def _queue(state, *events):
    return with_queue(state, queue=(*events, *state.queue))


def _draw_event(state, count, play):
    return Effect("draw", count, play if state.draw_select_v91b_v2 else None)


def _shiv(state, count, upgrade=0, modifier=()):
    if state.late and power(state.powers, "HEX"):
        return boundary(state, "hexed created shiv")
    in_hand = min(count, HAND_CAP - len(state.hand))
    target = "AllEnemies" if power(state.powers, "FAN_OF_KNIVES") else "AnyEnemy"
    keywords = ("Exhaust", "Retain") if state.silent_cards_v66 and power(state.powers, "PHANTOM_BLADES") else ("Exhaust",)
    variant = Variant("SHIV", "Attack", 0, target, upgrade, keywords=keywords, modifier=modifier,
                      flags=("retain_this_turn",) if "Retain" in keywords else ())
    return replace(state, hand=(*state.hand, *(Card(state.next_slot + i, variant) for i in range(in_hand))),
                   discard=tuple(sorted((*state.discard, *((variant,) * (count - in_hand))))),
                   next_slot=state.next_slot + in_hand)


def _card_targets(state, variant, target):
    if variant.target in ("All", "AllEnemies"):
        return tuple(e.slot for e in state.enemies if e.hp > 0)
    return (target,) if target >= 0 else ()


def _refresh_block_preview(state, observed, original, current):
    if original == current:
        return observed
    dexterity, frail, shadowmeld, vambrace = original
    numerator = ((1 + vambrace) << shadowmeld) * (3 if frail else 1)
    denominator = 4 if frail else 1
    # Invert the old rounding, including the Dexterity clamp at zero.
    low = (observed * denominator + numerator - 1) // numerator
    high = ((observed + 1) * denominator - 1) // numerator
    first = max(0, low - dexterity) if low else 0
    last = high - dexterity
    if first > last:
        return None
    least = block_gain(first, state.powers, multiplier=1 + current[-1])
    most = block_gain(last, state.powers, multiplier=1 + current[-1])
    return least if least == most else None


def _generic_block(state, variant, amount, preview):
    if not preview:
        return _draw_card_block(state, amount)
    current = block_preview(state.powers, state.relics)
    if variant.block_preview:
        amount = _refresh_block_preview(state, amount, variant.block_preview, current)
        if amount is None:
            return boundary(state, f"stale block preview/{variant.name}")
    if amount and current[-1]:
        state = _consume_vambrace(state)
    return with_state(state, block=state.block + amount)


def _stale_attack_preview(state, variant, slots):
    if not variant.attack_preview:
        return False
    current = attack_preview(state.powers, state.relics)
    # A generic attack cannot certify the consumption of one-shot damage bonuses.
    return current != variant.attack_preview or any(current[-4:]) or any(
        slot >= len(variant.target_previews) or target_preview(state.enemies[slot]) != variant.target_previews[slot]
        for slot in slots if state.enemies[slot].hp > 0
    )


def _resilient_unknown_card(state, play, slots):
    v = play.card.variant
    if v.kind in ("Status", "Curse"):
        return state
    if v.target == "RandomEnemy":
        living = [e for e in state.enemies if e.hp > 0]
        slots = (min(living, key=lambda e: (e.hp, e.slot)).slot,) if living else ()
    cards = power(v.stats, "cards")
    if (state.card_fidelity_v91b and cards > 0 and len(state.hand) < HAND_CAP
            and (state.draw or state.discard) and not power(state.powers, "NO_DRAW")
            and not (state.late and any(r.name == "FIDDLE" and not r.used for r in state.relics))):
        return boundary(state, f"unqualified draw/{v.name}")
    preview = state.card_fidelity_v91b and v.stats_are_preview
    blk = power(v.stats, "block") or power(v.stats, "calculatedblock")
    raw_dmg = power(v.stats, "damage")
    dmg = raw_dmg or power(v.stats, "calculateddamage")
    track_preview = state.card_fidelity_v91b and state.draw_select_v91b_v2
    if v.kind != "Power" and (blk > 0 or track_preview and v.block_preview):
        if track_preview:
            state = _generic_block(state, v, blk, preview)
            if state.boundary:
                return state
        else:
            state = with_state(state, block=state.block + (blk if preview else block_gain(blk, state.powers)))
    if track_preview and slots and v.kind != "Power" and _stale_attack_preview(state, v, slots):
        return boundary(state, f"stale damage preview/{v.name}")
    if v.kind != "Power" and (dmg > 0 or preview and v.damage_by_target) and slots:
        hits = power(v.stats, "calculatedhits") or power(v.stats, "hits") or power(v.stats, "repeat") or 1
        hits = max(1, min(10, hits))
        use_powers = state.powers if raw_dmg > 0 or preview and v.kind == "Attack" else None
        target_previews = {slot: (amount, count) for slot, amount, count in v.damage_by_target} if preview else {}
        for hit in range(max((hits, *(min(10, count) for _, count in target_previews.values())))):
            if hit and track_preview and _stale_attack_preview(state, v, slots):
                return boundary(state, f"stale damage preview/{v.name}")
            for slot in slots:
                amount, count = target_previews.get(slot, (dmg, hits))
                if hit >= count:
                    continue
                state = _damage(state, slot, amount, attacker_powers=use_powers, resolved=preview)
                if state.outcome or state.boundary:
                    return state
    if v.kind != "Power":
        for stat_key, p_name in (("poisonpower", "POISON"), ("weakpower", "WEAK"), ("vulnerablepower", "VULNERABLE")):
            amt = power(v.stats, stat_key)
            if amt > 0:
                for slot in slots:
                    state = _debuff(state, slot, p_name, amt)
                    if state.boundary:
                        return state
    if gain_e := power(v.stats, "energy"):
        state = with_state(state, energy=state.energy + gain_e)
    added_power = False
    for stat_key, p_name in (
        ("strengthpower", "STRENGTH"),
        ("dexteritypower", "DEXTERITY"),
        ("afterimagepower", "AFTERIMAGE"),
        ("bufferpower", "BUFFER"),
        ("blur", "BLUR"),
        ("thornspower", "THORNS"),
    ):
        if amt := power(v.stats, stat_key):
            state = _add_player_power(state, p_name, amt)
            added_power = True
    if v.kind == "Power" and not added_power:
        amt = max(1, raw_dmg or blk or power(v.stats, "poisonpower") or 1)
        state = _add_player_power(state, v.name, amt)
    if not state.card_fidelity_v91b and v.kind != "Power" and cards > 0:
        state = _queue(state, Effect("draw", min(5, cards)))
    return state


def _consume_vambrace(state):
    return with_state(
        state,
        relics=tuple(
            replace(r, status="Normal") if r.name == "VAMBRACE" and r.status == "Active" else r
            for r in state.relics
        ),
    )


def _draw_card_block(state, base):
    vambrace = any(r.name == "VAMBRACE" and r.status == "Active" and not r.used for r in state.relics)
    amount = block_gain(base, state.powers, multiplier=1 + vambrace)
    if vambrace and amount:
        state = _consume_vambrace(state)
    return with_state(state, block=state.block + amount)


def _card_fidelity_effect(state, play, up):
    v = play.card.variant
    if v.name == "CAPTURE_SPIRIT":
        def capture(enemy):
            hp, block, powers = lose_hp(enemy.hp, enemy.block, enemy.powers, 3 + up, bypass=True)
            return replace(enemy, hp=hp, block=block, powers=powers)

        state = _enemy_change(state, play.target, capture)
        if state.outcome or state.boundary:
            return state
        if power(state.powers, "HEX"):
            return boundary(state, "hexed generated soul")
        soul = Variant("SOUL", "Skill", 0, "Self", keywords=("Exhaust",), stats=(("cards", 2),))
        return with_state(state, draw=tuple(sorted((*state.draw, *((soul,) * (3 + up))))))
    if v.name == "FINESSE":
        state = _draw_card_block(state, 4 + 3 * up + silent_cards.nimble(v))
        return draw(state, 1, source=v.name)
    return draw(state, 2 + up, source=v.name)


def _card_effect(state, play):
    v = play.card.variant
    name, up = v.name, min(1, max(0, v.upgrade))
    slots = _card_targets(state, v, play.target)
    if state.late or state.resilient_v72:
        for relic in state.relics:
            if not state.resilient_v72 and relic.name == "RAZOR_TOOTH" and not v.upgrade and v.kind in ("Skill", "Attack") and (
                    name not in late_encounters.RAZOR_UPGRADES or v.modifier or play.replay
                    or power(state.powers, "DUPLICATION") or power(state.powers, "BURST")):
                return boundary(state, "razor tooth upgrade")
            if relic.name == "INTIMIDATING_HELMET" and not relic.used:
                cost = play.x if "costs_x" in v.flags else v.cost
                if cost >= power(relic.stats, "energy"):
                    if not state.resilient_v72 and (play.replay or power(state.powers, "DUPLICATION") or power(state.powers, "BURST")):
                        return boundary(state, "intimidating helmet replay")
                    state = with_state(state, block=state.block + unpowered_block(state, power(relic.stats, "block")))
    if state.silent_cards_v66 and name == "I_AM_INVINCIBLE":
        if any(r.name == "VAMBRACE" and r.status == "Active" for r in state.relics):
            if not state.resilient_v72:
                return boundary(state, "vambrace first card block")
            return replace(_consume_vambrace(state), block=state.block + 2 * block_gain(10 + 3 * up, state.powers))
        return with_state(state, block=state.block + block_gain(10 + 3 * up, state.powers))
    if not state.resilient_v72 and v.kind == "Power" and any(r.name in ("GAME_PIECE", "MUMMIFIED_HAND", "PERMAFROST")
                                 and not r.used for r in state.relics):
        return boundary(state, "power-triggered relic")
    if not state.resilient_v72 and v.modifier and v.modifier[0][0] == "enchantment_state" and not state.late and not (state.silent_cards_v66 and v.modifier == silent_cards.INK):
        return boundary(state, "enchanted attack")
    if state.card_fidelity_v91b and name in CARD_FIDELITY_V91B:
        return _card_fidelity_effect(state, play, up)
    known_card = (
        name in CARDS
        or (state.silent_cards_v67 and name in silent_cards.BATCH2)
        or (state.silent_cards_v66 and (name in silent_cards.PROMOTED or name in silent_cards.WAVE or name == "I_AM_INVINCIBLE"))
        or ((state.late or state.resilient_v72) and name in late_encounters.CARDS)
        or (state.kaiser_v63 and name in ("ENVENOM", "EXTERMINATE"))
    )
    if state.resilient_v72 and not known_card:
        return _resilient_unknown_card(state, play, slots)
    if state.silent_cards_v67:
        if name == "EXPERTISE":
            result = draw(state, 2 + up, source=name, expertise=True)
            if not state.draw_select_v91b_v2 and result.boundary and result.boundary.reason == "draw":
                return replace(result, boundary=replace(result.boundary, reason="expertise draw"))
            return result
        if name == "MASTER_PLANNER":
            return _add_player_power(state, name, 1)
        if name in ("MIRAGE", "UNTOUCHABLE"):
            base = (sum(power(e.powers, "POISON") for e in state.enemies if e.hp > 0)
                    if name == "MIRAGE" else 6 + 3 * up)
            if any(r.name == "VAMBRACE" and r.status == "Active" for r in state.relics):
                if not state.resilient_v72:
                    return boundary(state, "vambrace first card block")
                return replace(_consume_vambrace(state), block=state.block + 2 * block_gain(base + silent_cards.nimble(v), state.powers))
            return with_state(state, block=state.block + block_gain(base + silent_cards.nimble(v), state.powers))
        if name == "WRAITH_FORM":
            state = _add_player_power(state, "INTANGIBLE", 2 + up)
            return with_state(state, powers=silent_cards.player_debuff(state.powers, name, 1))
        if name == "NIGHTMARE":
            if power(state.powers, "NIGHTMARE") or play.replay or any(e.kind == "play" for e in state.queue):
                return boundary(state, "instanced nightmare")
            if len(state.hand) > 1:
                return with_state(state, prompt=Prompt(name, tuple(c.slot for c in state.hand), 1, 1))
            return silent_cards.choose_nightmare(state, state.hand[0].slot) if state.hand else state
    if state.silent_cards_v66 and (name in silent_cards.WAVE or name == "TOOLS_OF_THE_TRADE"):
        effect = silent_cards.card_effect(state, play, slots)
        if effect is not None:
            return effect
    if not state.silent_cards_v66 and power(state.powers, "PHANTOM_BLADES") and name in ("SHIV", "BLADE_DANCE", "LEADING_STRIKE",
                                                          "CLOAK_AND_DAGGER", "FAN_OF_KNIVES"):
        return boundary(state, "phantom blades shiv trigger")
    if (state.kaiser_v63 or state.silent_cards_v66) and name == "ENVENOM":
        return _add_player_power(state, "ENVENOM", 1 + up)
    if state.silent_cards_v66 and name == "OUTBREAK":
        for slot in slots:
            state = _debuff(state, slot, "POISON", 9 + 3 * up)
            if state.boundary:
                return state
        for slot in slots:
            for _ in range(1 + power(state.powers, "ACCELERANT")):
                enemy = state.enemies[slot]
                if not enemy.hp or not (poison := power(enemy.powers, "POISON")):
                    break
                hp, block, powers = lose_hp(enemy.hp, enemy.block, enemy.powers, poison, bypass=True)
                updated = replace(enemy, hp=hp, block=block, powers=add_power(powers, "POISON", -1) if hp else powers)
                state = _enemy_change(state, slot, lambda _: updated)
                if state.outcome or state.boundary:
                    return state
        return state
    if state.kaiser_v63 and name == "OUTBREAK":
        if power(state.powers, "ACCELERANT"):
            return boundary(state, "outbreak with accelerant")
        for slot in slots:
            state = _debuff(state, slot, "POISON", 9 + 3 * up)
            if state.boundary:
                return state
            enemy = state.enemies[slot]
            poison = power(enemy.powers, "POISON")
            if poison >= enemy.hp:
                return boundary(state, "outbreak lethal ordering")
            if poison:
                hp, block, powers = lose_hp(enemy.hp, enemy.block, enemy.powers, poison, bypass=True)
                updated = replace(enemy, hp=hp, block=block, powers=add_power(powers, "POISON", -1))
                state = with_state(state, enemies=(*state.enemies[:slot], updated, *state.enemies[slot + 1:]))
        return state
    if name in CARD_BOUNDARIES and not ((state.late and name == "ECHOING_SLASH") or
            (state.silent_cards_v66 and (name in silent_cards.PROMOTED or name in silent_cards.WAVE))):
        return boundary(state, name.lower())
    if name in BLOCKS and any(r.name == "VAMBRACE" and r.status == "Active" for r in state.relics):
        if not state.resilient_v72:
            return boundary(state, "vambrace first card block")
        bonus = v.modifier[0][2] if (state.late or state.resilient_v72) and v.modifier and v.modifier[0][1] == "NIMBLE" else 0
        state = replace(_consume_vambrace(state), block=state.block + block_gain(BLOCKS[name][up] + bonus, state.powers))
    if name == "DASH":
        bonus = v.modifier[0][2] if (state.late or state.resilient_v72) and v.modifier and v.modifier[0][1] == "NIMBLE" else 0
        state = with_state(state, block=state.block + block_gain(BLOCKS[name][up] + bonus, state.powers))
    exterminate = (state.kaiser_v63 or state.silent_cards_v66) and name == "EXTERMINATE"
    promoted = state.silent_cards_v66 and name in silent_cards.PROMOTED
    wave_attack = state.silent_cards_v66 and name in silent_cards.ATTACKS
    suppress = state.silent_cards_v67 and name == "SUPPRESS"
    if suppress or exterminate or wave_attack or name in ATTACKS or ((state.late or state.resilient_v72 or promoted) and name in late_encounters.ATTACKS):
        hits = {"SKEWER": play.x, "DAGGER_SPRAY": 2, "PECK": 3 + up}.get(name, 1)
        if name == "FLECHETTES":
            hits = sum(c.variant.kind == "Skill" for c in state.hand)
        if wave_attack:
            if name == "FINISHER":
                if state.attacks_this_turn < 0:
                    if not state.resilient_v72:
                        return boundary(state, "finisher unwitnessed attacks")
                    hits = max(1, power(v.stats, "calculatedhits"))
                else:
                    hits = state.attacks_this_turn
            if name == "RICOCHET":
                slots = tuple(e.slot for e in state.enemies if e.hp > 0)
                if len(slots) != 1:
                    if not state.resilient_v72:
                        return boundary(state, "ricochet random target")
                    slots = (min(slots, key=lambda s: state.enemies[s].hp),) if slots else ()
                hits = 4 + up
        if not state.resilient_v72 and hits > 1 and any(power(state.enemies[slot].powers, "CURL_UP") for slot in slots):
            return boundary(state, "multi-hit curl up ordering")
        if suppress:
            damage = 11 + 6 * up
        elif exterminate:
            hits, damage = 4, 3 + up
        elif wave_attack:
            damage = silent_cards.ATTACKS[name][up]
            if name == "MURDER":
                if state.draws_this_combat < 0:
                    if not state.resilient_v72:
                        return boundary(state, "murder unwitnessed draws")
                    damage = max(damage, power(v.stats, "calculateddamage") or damage)
                else:
                    damage += state.draws_this_combat
            if name == "MEMENTO_MORI":
                if state.discards_this_turn < 0:
                    if not state.resilient_v72:
                        return boundary(state, "memento mori unwitnessed discards")
                    damage = max(damage, power(v.stats, "calculateddamage") or damage)
                else:
                    damage += (4 + up) * state.discards_this_turn
        else:
            damage = (ATTACKS[name] if name in ATTACKS else late_encounters.ATTACKS[name])[up]
        if (state.late or state.resilient_v72) and v.modifier and v.modifier[0][0] == "enchantment_state":
            if v.modifier[0][1] == "TEZCATARAS_EMBER":
                damage += 3
            elif state.resilient_v72 and v.modifier[0][1] in ("SHARP", "VIGOROUS"):
                damage += v.modifier[0][2]
            damage += sum(power(r.stats, "damage") for r in state.relics if r.name == "MYSTIC_LIGHTER" and not r.used)
        if name == "PRECISE_CUT":
            damage -= 2 * len(state.hand)
            if not (state.v61_rules or state.silent_cards_v66):
                damage = max(0, damage)
        if vigor := power(state.powers, "VIGOR"):
            if not state.resilient_v72:
                return boundary(state, "vigor consumption timing")
            damage += vigor
            state = _add_player_power(state, "VIGOR", -vigor)
        if any(r.name == "PEN_NIB" and r.counter == 9 for r in state.relics):
            if not state.resilient_v72 or (state.card_fidelity_v91b and name == "DAGGER_THROW"):
                return boundary(state, "pen nib damage ordering")
            damage *= 2
            state = with_state(state, relics=tuple(
                replace(r, counter=0, status="Normal") if r.name == "PEN_NIB" and r.counter == 9 else r
                for r in state.relics
            ))
        if name == "SHIV":
            damage += power(state.powers, "ACCURACY")
            if state.silent_cards_v66 and (phantom := power(state.powers, "PHANTOM_BLADES")):
                if state.shivs_this_turn < 0:
                    if not state.resilient_v72:
                        return boundary(state, "phantom blades unwitnessed first shiv")
                elif not state.shivs_this_turn:
                    damage += phantom
        for relic in state.relics:
            if not relic.used and ((relic.name == "STRIKE_DUMMY" and (name in ("STRIKE_SILENT", "LEADING_STRIKE")
                                    or (state.late and name == "ULTIMATE_STRIKE")))
                                   or (relic.name == "MINIATURE_CANNON" and up)):
                damage += power(relic.stats, "extradamage")
        gigantic = power(state.powers, "GIGANTIFICATION") > 0
        if gigantic:
            state = _add_player_power(state, "GIGANTIFICATION", -1)
        # The frozen headless host executes Neutralize via CreatureCmd.Damage,
        # so it has no AttackCommand for Skittish's AfterAttack listener.
        skittish_hits = {} if state.encounters_complete_v91 and name != "NEUTRALIZE" else None
        remaining_hits = hits
        while remaining_hits > 0:
            remaining_hits -= 1
            # One AoE hit uses the modifiers present at the start of that hit.
            # The next repeated hit sees the removal of a killed power source.
            attacker_powers = state.powers
            for slot in slots:
                before = state
                state = _damage(state, slot, damage, attacker_powers=attacker_powers, gigantification=gigantic)
                if skittish_hits is not None:
                    skittish_hits.setdefault(slot, state.enemies[slot].hp < before.enemies[slot].hp)
                if (state.late and len(slots) > 1 and slot != slots[-1] and not state.enemies[slot].hp
                        and power(state.enemies[slot].powers, "CRAB_RAGE")):
                    return boundary(before, "crab rage area hit ordering")
                if state.outcome or state.boundary:
                    return state
                if (state.v61_rules or state.silent_cards_v66) and name == "THE_HUNT" and state.enemies[slot].hp == 0:
                    if any(power(before.enemies[slot].powers, p) for p in ("MINION", "REATTACH", "ILLUSION", "INFESTED")):
                        return boundary(state, "the hunt fatal eligibility")
                    state = _add_player_power(state, "THE_HUNT", 1)
                if (state.late or promoted) and name == "ECHOING_SLASH" and before.enemies[slot].hp and not state.enemies[slot].hp:
                    if not state.silent_cards_v66:
                        return boundary(state, "echoing slash repeats after kill")
                    if (state.encounters_complete_v91 and before.enemies[slot].name == "GREMLIN_MERC"
                            and len(state.enemies) > len(before.enemies)):
                        # Echoing Slash resolves the hittable formation again for the
                        # repeat. The new Gremlins' HP rolls are still private.
                        return boundary(state, "unrevealed gremlin summon HP")
                    remaining_hits += 1
        if skittish_hits:
            state = encounters_v91.after_card_attack(state, skittish_hits)
    if suppress:
        return _debuff(state, play.target, "WEAK", 3 + 2 * up)
    if state.silent_cards_v66:
        if name == "POUNCE":
            return silent_cards.free_skills(_add_player_power(state, "FREE_SKILL", 1))
        if name == "STRANGLE":
            return _debuff(state, play.target, name, 2 + up)
        if v.modifier == silent_cards.INK:
            for slot in slots:
                state = _debuff(state, slot, "WEAK", 1)
                if state.boundary:
                    break
            return state
        if name == "HAND_TRICK":
            if any(r.name == "VAMBRACE" and r.status == "Active" for r in state.relics):
                if not state.resilient_v72:
                    return boundary(state, "vambrace first card block")
                state = replace(_consume_vambrace(state), block=state.block + 2 * block_gain(7 + 3 * up + silent_cards.nimble(v), state.powers))
            else:
                state = with_state(state, block=state.block + block_gain(7 + 3 * up + silent_cards.nimble(v), state.powers))
            choices = silent_cards.hand_trick_slots(state)
            if len(choices) > 1:
                return with_state(state, prompt=Prompt("HAND_TRICK", choices, 1, 1))
            return silent_cards.grant_sly(state, choices[0]) if choices else state
    if state.late or state.resilient_v72 or promoted:
        if name in ("SEEKER_STRIKE", "HAND_TRICK"):
            return boundary(state, "card selection/" + name)
        if name == "SIDESTEP":
            return _add_player_power(state, "ENERGY_NEXT_TURN", 1 + up)
        if state.silent_cards_v66 and name == "PHANTOM_BLADES":
            return _add_player_power(silent_cards.retain_shivs(state), name, 9 + 3 * up)
        if name == "PHANTOM_BLADES" and any(v.name == "SHIV" for v in (
                *(c.variant for c in state.hand), *state.draw, *state.discard, *state.exhaust)):
            return boundary(state, "phantom blades existing shiv")
        if name in ("PHANTOM_BLADES", "ACCURACY"):
            return _add_player_power(state, name, 9 + 3 * up if name == "PHANTOM_BLADES" else 4 + 2 * up)
        if name == "ENLIGHTENMENT":
            if not state.resilient_v72 and any(c.variant.name in ("FRANTIC_ESCAPE", "PINPOINT") for c in state.hand):
                return boundary(state, "enlightenment changing combat cost")
            return with_state(state, hand=tuple(replace(c, variant=replace(c.variant, cost=1)) if c.variant.cost > 1
                                             and "costs_x" not in c.variant.flags else c for c in state.hand))
        if name == "BOUNCING_FLASK":
            living = [e.slot for e in state.enemies if e.hp > 0]
            if len(living) != 1:
                if not state.resilient_v72:
                    return boundary(state, "bouncing flask random target")
                if not living:
                    return state
                for idx in range(3 + up):
                    state = _debuff(state, living[idx % len(living)], "POISON", 3)
                    if state.boundary:
                        break
                return state
            for _ in range(3 + up):
                state = _debuff(state, living[0], "POISON", 3)
                if state.boundary:
                    break
            return state
        if name == "SHRUG_IT_OFF":
            if any(r.name == "VAMBRACE" and r.status == "Active" for r in state.relics):
                if not state.resilient_v72:
                    return boundary(state, "vambrace first card block")
                return _queue(replace(_consume_vambrace(state), block=state.block + 2 * block_gain(8 + 3 * up, state.powers)), _draw_event(state, 1, play))
            return _queue(with_state(state, block=state.block + block_gain(8 + 3 * up, state.powers)), _draw_event(state, 1, play))
        if name == "HIDDEN_DAGGERS":
            if not state.silent_cards_v66 and power(state.powers, "PHANTOM_BLADES"):
                return boundary(state, "phantom blades created shiv")
            return _queue(state, Effect("prompt", 2, play), Effect("hidden_daggers_shivs", up))
        if name == "INFINITE_BLADES":
            return _add_player_power(state, name, 1)
        if name == "ASSASSINATE":
            return _debuff(state, play.target, "VULNERABLE", 1 + up)
        if name in ("DANSE_MACABRE", "PREP_TIME"):
            return _add_player_power(state, name, 4 + 2 * up)
        if name == "RELAX":
            if any(r.name == "VAMBRACE" and r.status == "Active" for r in state.relics):
                if not state.resilient_v72:
                    return boundary(state, "vambrace first card block")
                bonus = v.modifier[0][2] if (state.v61_rules or state.resilient_v72) and v.modifier and v.modifier[0][1] == "NIMBLE" else 0
                state = replace(_consume_vambrace(state), block=state.block + 2 * block_gain(16 + 2 * up + bonus, state.powers))
                return _add_player_power(_add_player_power(state, "DRAW_CARDS_NEXT_TURN", 2 + up),
                                         "ENERGY_NEXT_TURN", 2 + up)
            bonus = v.modifier[0][2] if (state.v61_rules or state.resilient_v72) and v.modifier and v.modifier[0][1] == "NIMBLE" else 0
            state = with_state(state, block=state.block + block_gain(16 + 2 * up + bonus, state.powers))
            return _add_player_power(_add_player_power(state, "DRAW_CARDS_NEXT_TURN", 2 + up),
                                     "ENERGY_NEXT_TURN", 2 + up)
    if name in BLOCKS and name != "DASH":
        bonus = v.modifier[0][2] if (state.late or state.resilient_v72) and v.modifier and v.modifier[0][1] == "NIMBLE" else 0
        state = with_state(state, block=state.block + block_gain(BLOCKS[name][up] + bonus, state.powers))
    if name in ("SURVIVOR", "ACROBATICS", "PREPARED", "DAGGER_THROW"):
        if state.card_fidelity_v91b and name == "DAGGER_THROW":
            state = with_state(state, relics=tuple(_advance_pen_nib(r) for r in state.relics))
        events = [Effect("prompt", 1 + up if name == "PREPARED" else 1, play)]
        count = {"ACROBATICS": 3 + up, "PREPARED": 1 + up, "DAGGER_THROW": 1}.get(name)
        if count:
            events.insert(0, _draw_event(state, count, play))
        return _queue(state, *events)
    if name == "CALCULATED_GAMBLE":
        if state.draw_select_v91b_v2:
            return _queue(state, Effect("discard", len(state.hand), play, tuple(c.slot for c in state.hand)))
        return _queue(state, Effect("discard", slots=tuple(c.slot for c in state.hand)),
                      _draw_event(state, len(state.hand), play))
    if name in ("ADRENALINE", "TACTICIAN"):
        state = with_state(state, energy=state.energy + 1 + up)
    if name in ("ADRENALINE", "REFLEX"):
        return _queue(state, _draw_event(state, 2 + (up if name == "REFLEX" else 0), play))
    if name == "SLIMED":
        return _queue(state, _draw_event(state, 1, play))
    if name == "BACKFLIP":
        return _queue(state, _draw_event(state, 2, play))
    if name == "PREDATOR":
        return _add_player_power(state, "DRAW_CARDS_NEXT_TURN", 2)
    if name == "LEADING_STRIKE":
        return _shiv(state, 2)
    if name == "FOOTWORK":
        return _add_player_power(state, "DEXTERITY", 2 + up)
    if name == "ANTICIPATE":
        amount = 2 + up * 2
        return _add_player_power(_add_player_power(state, "DEXTERITY", amount), "ANTICIPATE", amount)
    if name == "NOXIOUS_FUMES":
        return _add_player_power(state, "NOXIOUS_FUMES", 2 + up)
    if name == "ACCELERANT":
        return _add_player_power(state, "ACCELERANT", 1 + up)
    if name == "FAN_OF_KNIVES":
        if power(state.powers, "FAN_OF_KNIVES"):
            return boundary(state, "stacked fan of knives")
        hand = tuple(replace(c, variant=replace(c.variant, target="AllEnemies"))
                     if c.variant.name == "SHIV" else c for c in state.hand)
        return _shiv(_add_player_power(with_state(state, hand=hand), "FAN_OF_KNIVES", 1), 4 + up)
    if name == "BUBBLE_BUBBLE":
        return (_debuff(state, play.target, "POISON", 9 + up * 3)
                if power(state.enemies[play.target].powers, "POISON") else state)
    if name in ("BLADE_DANCE", "CLOAK_AND_DAGGER"):
        return _shiv(state, 3 + up if name == "BLADE_DANCE" else 1 + up)
    if name in ("AFTERIMAGE", "WELL_LAID_PLANS", "BURST", "BLUR"):
        return _add_player_power(state, name, 1 + (up if name == "BURST" else 0))
    if name == "BUFFER":
        return _add_player_power(state, "BUFFER", 1 + up)
    if name == "FRANTIC_ESCAPE":
        from .encounters import escape
        return escape(state)
    debuffs = (("STRENGTH", play.x, 1), ("WEAK", play.x, 1)) if name == "MALAISE" else DEBUFFS.get(name, ())
    for slot in slots:
        for effect, amount, upgrade in debuffs:
            state = _debuff(state, slot, effect, amount + up * upgrade)
    return state


def _start_play(state, play):
    v = play.card.variant
    if play.target >= 0 and state.enemies[play.target].hp <= 0:
        return boundary(state, "replay target died")
    if not play.replay:
        copies = 0
        for name in ("DUPLICATION", "BURST"):
            if power(state.powers, name) and (name != "BURST" or v.kind == "Skill"):
                copies += 1
                state = _add_player_power(state, name, -1)
        state = _queue(state, *(Effect("play", play=replace(play, replay=True)) for _ in range(copies)),
                       Effect("finish", 1 + copies, play))
    triggers = []
    if state.silent_cards_v66:
        if v.kind == "Skill" and power(state.powers, "FREE_SKILL"):
            if v.name == "UP_MY_SLEEVE" and v.free_skill_cost < 0:
                return boundary(state, "up my sleeve underlying combat cost")
            state = silent_cards.consume_free_skill(state)
            if state.boundary:
                return state
        for enemy in state.enemies:
            if enemy.hp > 0 and (amount := power(enemy.powers, "STRANGLE")):
                triggers.append(Effect("strangle", amount, slots=(enemy.slot,)))
        if amount := power(state.powers, "SERPENT_FORM"):
            triggers.append(Effect("serpent_form", amount))
    return _queue(state, Effect("body", play=play), Effect("after_play", power(state.powers, "AFTERIMAGE"), play),
                  *triggers)


def _after_play(state, play, afterimage, resume_at=None):
    if resume_at is None:
        state, play = _before_iron_club(state, play)
        if state.draw_select_v91b_v2 and afterimage:
            # Native player powers run before relic AfterCardPlayed listeners.
            state = with_state(state, block=state.block + unpowered_block(state, afterimage))
            afterimage = 0
    if state.late or state.silent_cards_v66:
        for i in range(resume_at or 0, len(state.relics)):
            relic = state.relics[i]
            if relic.used or relic.name != "IRON_CLUB":
                continue
            threshold = power(relic.stats, "cards")
            if state.draw_select_v91b_v2 and not threshold:
                return boundary(state, "iron club counter")
            count = ((relic.counter or 0) + 1) % threshold
            updated = replace(relic, counter=count, status="Active" if count == threshold - 1 else "Normal")
            state = with_state(state, relics=(*state.relics[:i], updated, *state.relics[i + 1:]))
            if not count:
                state = draw(state, 1, source="IRON_CLUB")
                if state.draw_select_v91b_v2 and state.outcome:
                    return state
                if state.boundary:
                    if state.draw_select_v91b_v2 and state.boundary.draw_effect:
                        state = _queue(state, Effect("resume_after_play", afterimage, play, (i + 1,)))
                    return state
    return _after_iron_club(state, play, afterimage)


def _before_iron_club(state, play):
    v = play.card.variant
    if state.silent_cards_v67 and v.kind == "Skill" and power(state.powers, "MASTER_PLANNER") and "Sly" not in v.keywords:
        # AfterCardPlayed changes the physical copy while it is still in the play pile.
        # A queued replay (and its selection prompt) must see the new keyword.
        sly = replace(v, keywords=tuple(sorted((*v.keywords, "Sly"))),
                      flags=tuple(dict.fromkeys((*v.flags, "sly_this_turn"))))
        pile = list(state.play)
        pile[pile.index(v)] = sly
        state = replace(state, play=tuple(pile), queue=tuple(
            replace(e, play=replace(e.play, card=replace(play.card, variant=sly)))
            if e.play and e.play.card == play.card else e for e in state.queue))
        if state.draw_select_v91b_v2:
            play = replace(play, card=replace(play.card, variant=sly))

    if state.encounters_complete_v91:
        state = encounters_v91.after_play(state, play)
    if state.hallway and power(state.powers, "TENDER"):
        powers = add_power(add_power(state.powers, "STRENGTH", -1), "DEXTERITY", -1)
        state = replace(state, powers=powers, tender_plays=state.tender_plays + 1)
    if state.late or state.silent_cards_v66:
        if play.card.variant.kind == "Skill":
            if state.draw_select_v91b_v2:
                state = silent_cards.discount_pinpoint(state)
            elif any(c.variant.name == "PINPOINT" for c in state.hand):
                state = with_state(state, hand=tuple(replace(c, variant=replace(c.variant, cost=max(0, c.variant.cost - 1)))
                                if c.variant.name == "PINPOINT" else c for c in state.hand))
            state = with_state(state, enemies=tuple(replace(e, powers=add_power(e.powers, "STRENGTH", n))
                            if e.hp > 0 and (n := power(e.powers, "ENRAGE")) else e for e in state.enemies))
        if (play.x if "costs_x" in play.card.variant.flags else play.card.variant.cost) >= 2:
            state = with_state(state, block=state.block + unpowered_block(state, power(state.powers, "DANSE_MACABRE")))
    return state, play


def _after_iron_club(state, play, afterimage):
    for i, relic in enumerate(state.relics):
        if relic.name not in ("VELVET_CHOKER", "POCKETWATCH") or relic.used:
            continue
        count = (relic.counter or 0) + 1
        if relic.name == "VELVET_CHOKER":
            if count >= power(relic.stats, "cards") and not state.resilient_v72:
                return boundary(state, "velvet choker cap")
            updated = replace(relic, counter=count)
        else:
            if count >= 4 and not state.silent_cards_v67 and not state.resilient_v72:
                return boundary(state, "pocketwatch card limit")
            updated = replace(relic, counter=count, status=("Active" if count <= 3 else "Normal")
                              if state.silent_cards_v67 else relic.status)
        state = with_state(state, relics=(*state.relics[:i], updated, *state.relics[i + 1:]))
    if afterimage:
        state = with_state(state, block=state.block + unpowered_block(state, afterimage))
    if play.card.variant.kind == "Skill":
        for i, relic in enumerate(state.relics):
            if relic.name in ("TUNING_FORK", "LETTER_OPENER") and not relic.used:
                threshold = power(relic.stats, "cards")
                if not threshold or relic.counter is None:
                    return boundary(state, "skill relic counter")
                n = (relic.counter + 1) % threshold
                updated = replace(relic, counter=n, status="Active" if n == threshold - 1 else "Normal")
                state = with_state(state, relics=(*state.relics[:i], updated, *state.relics[i+1:]),
                                block=state.block + unpowered_block(state, (0 if n else power(relic.stats, "block"))))
                if n == 0 and relic.name == "LETTER_OPENER":
                    for enemy in state.enemies:
                        if enemy.hp > 0:
                            state = _damage(state, enemy.slot, power(relic.stats, "damage"))
                            if state.boundary or state.outcome:
                                return state
        for enemy in state.enemies:
            if (enemy.hp > 0 and (spark := power(enemy.powers, "VITAL_SPARK"))
                    and (not state.combat_bugs_v91b or any(m[:2] == ("affliction_state", "TAINTED")
                                                         for m in play.card.variant.modifier))):
                state = _enemy_change(state, enemy.slot,
                                      lambda e: replace(e, attack_delta=e.attack_delta + spark))
                state = _add_player_power(state, "TAINTED", spark)
    if play.card.variant.kind == "Attack":
        if state.silent_cards_v66:
            if state.attacks_this_turn >= 0:
                state = with_state(state, attacks_this_turn=state.attacks_this_turn + 1)
            if play.card.variant.name == "SHIV":
                state = replace(state, shivs_this_turn=max(1, state.shivs_this_turn + 1))
        state = _attack_relics(state, pen_nib_counted=state.card_fidelity_v91b and play.card.variant.name == "DAGGER_THROW")
    return state


def _advance_pen_nib(relic):
    if relic.used or relic.name != "PEN_NIB":
        return relic
    counter = (relic.counter or 0) + 1
    return replace(relic, counter=counter, status="Active" if counter == 9 else "Normal")


def _attack_relics(state, *, pen_nib_counted=False):
    target = None
    extra_damage = 0
    relics = []
    for relic in state.relics:
        if (state.late or state.resilient_v72) and not relic.used and relic.name in ("SHURIKEN", "KUNAI"):
            threshold = power(relic.stats, "cards")
            if threshold > 0:
                count = ((relic.counter or 0) + 1) % threshold
                if not count:
                    name = "STRENGTH" if relic.name == "SHURIKEN" else "DEXTERITY"
                    state = _add_player_power(state, name, power(relic.stats, name.lower() + "power") or 1)
                relic = replace(relic, counter=count, status="Active" if count == threshold - 1 else "Normal")
        if not pen_nib_counted:
            relic = _advance_pen_nib(relic)
        if not relic.used and relic.name in ("RIPPLE_BASIN", "ART_OF_WAR"):
            relic = replace(relic, status="Normal")
        if not relic.used and relic.name == "DAUGHTER_OF_THE_WIND":
            state = with_state(state, block=state.block + unpowered_block(state, power(relic.stats, "block")))
        if (not relic.used and relic.name in ("KUSARIGAMA", "NUNCHAKU", "ORNAMENTAL_FAN")
                    and not (state.melted_fan and relic.name == "ORNAMENTAL_FAN")):
            threshold = power(relic.stats, "cards")
            if relic.counter is None or not 0 <= relic.counter < threshold:
                if not state.resilient_v72:
                    return boundary(state, "kusarigama counter")
                relics.append(relic)
                continue
            counter = (relic.counter + 1) % threshold
            if counter == 0 and relic.name == "NUNCHAKU":
                state = with_state(state, energy=state.energy + power(relic.stats, "energy"))
            if counter == 0 and relic.name == "ORNAMENTAL_FAN":
                state = with_state(state, block=state.block + unpowered_block(state, power(relic.stats, "block")))
            if counter == 0 and relic.name == "KUSARIGAMA":
                enemies = tuple(e.slot for e in state.enemies if e.hp > 0)
                if len(enemies) != 1:
                    if not state.resilient_v72:
                        return boundary(state, "kusarigama random target")
                    if enemies:
                        target = min(enemies, key=lambda s: state.enemies[s].hp)
                        extra_damage = power(relic.stats, "damage")
                else:
                    target, = enemies
                    extra_damage = power(relic.stats, "damage")
            relic = replace(relic, counter=counter, status="Active" if counter == threshold - 1 else "Normal")
        relics.append(relic)
    state = with_state(state, relics=tuple(relics))
    return _damage(state, target, extra_damage) if target is not None else state


def _discard_cards(state, slots, *, draw_count=0, draw_play=None):
    if slots and any(r.name == "TINGSHA" and not r.used for r in state.relics):
        if not state.resilient_v72:
            return boundary(state, "tingsha discard target")
        for _ in range(len(slots)):
            living = [e for e in state.enemies if e.hp > 0]
            if not living:
                break
            t_slot = min(living, key=lambda e: (e.hp, e.slot)).slot
            state = _damage(state, t_slot, 3)
            if state.outcome or state.boundary:
                return state
    cards = tuple(c for c in state.hand if c.slot in slots)
    if (state.late or state.resilient_v72) and cards:
        gain = sum(power(r.stats, "block") for r in state.relics if r.name == "TOUGH_BANDAGES" and not r.used)
        state = with_state(state, block=state.block + unpowered_block(state, gain * len(cards)))
    if state.silent_cards_v66 and state.discards_this_turn >= 0:
        state = replace(state, discards_this_turn=state.discards_this_turn + len(cards))
    state = with_state(state, hand=tuple(c for c in state.hand if c.slot not in slots))
    triggered = []
    for card in cards:
        v = card.variant
        if "Sly" in v.keywords or "sly_this_turn" in v.flags:
            triggered.append(Effect("sly", play=Play(card)))
            if state.draw_select_v91b_v2:
                v = replace(v, pending_sly_slot=card.slot)
        state = _put(state, "discard", v)
    # DiscardAndDraw moves all copies and draws before auto-playing Sly.
    draw_events = (_draw_event(state, draw_count, draw_play),) if draw_count and cards else ()
    return _queue(state, *draw_events, *triggered)


def _sly_location(state, slot):
    for copy in state.hand:
        if copy.variant.pending_sly_slot == slot:
            return replace(state, hand=tuple(c for c in state.hand if c.slot != copy.slot)), copy
    for zone in ("draw", "discard"):
        pile = getattr(state, zone)
        for i, variant in enumerate(pile):
            if variant.pending_sly_slot == slot:
                return replace(state, **{zone: (*pile[:i], *pile[i + 1:])}), Card(slot, variant)
    return state, None


def _sly(state, card):
    if state.draw_select_v91b_v2:
        remaining, physical = _sly_location(state, card.slot)
        if physical is None:
            return boundary(state, "unwitnessed sly card location")
        card = replace(physical, variant=replace(physical.variant, pending_sly_slot=-1))
    else:
        remaining = state
    v = card.variant
    if state.v61_rules and power(state.powers, "SLOTH"):
        return boundary(state, "sloth automatic discard play")
    if "costs_x" in v.flags or not card_supported(v, silent_cards_v66=state.silent_cards_v66,
                                                  silent_cards_v67=state.silent_cards_v67,
                                                  card_fidelity_v91b=state.card_fidelity_v91b):
        return boundary(state, "sly modifier")
    candidates = targets(state, v.target)
    if len(candidates) != 1 or (v.target == "RandomEnemy" and not (state.silent_cards_v66 and v.name == "RICOCHET")):
        return boundary(state, "sly target")
    if not state.draw_select_v91b_v2:
        discarded = list(state.discard)
        discarded.remove(outside_hand(v, keep_turn_flags=state.silent_cards_v67))
        remaining = with_state(state, discard=tuple(discarded))
    return _queue(with_state(remaining, play=(*remaining.play, v)),
                  Effect("play", play=Play(card, candidates[0])))

def _finish(state, play, plays):
    v = play.card.variant
    # Powers are consumed. Frantic Escape remains the same copy, with a combat
    # cost increase, after its play.
    remaining = list(state.play)
    remaining.remove(v)
    return _finish_card(with_state(state, play=tuple(remaining)), play, plays)


def _finish_card(state, play, plays=1):
    v = play.card.variant
    if state.late and v.name in late_encounters.RAZOR_UPGRADES and not v.upgrade and any(
            r.name == "RAZOR_TOOTH" for r in state.relics):
        if plays != 1:
            return boundary(state, "razor tooth replay timing")
        v = replace(v, upgrade=1)
    if state.right_hand_return and (play.x if "costs_x" in v.flags else v.cost) >= 2:
        returns = [copy for copy in state.discard if copy.name == "RIGHT_HAND_HAND"]
        if returns:
            if len(returns) != 1 or len(state.hand) >= HAND_CAP or plays != 1:
                return boundary(state, "right hand return ordering")
            state = replace(state, discard=tuple(c for c in state.discard if c.name != "RIGHT_HAND_HAND"),
                            hand=(*state.hand, Card(state.next_slot, returns[0])), next_slot=state.next_slot + 1)
    if v.kind != "Power":
        if state.silent_cards_v66 and v.free_skill_cost >= 0:
            v = replace(v, cost=v.free_skill_cost, free_skill_cost=-1, bullet_time_free=False)
        exhausted = "Exhaust" in v.keywords or "exhaust_on_next_play" in v.flags
        if state.silent_cards_v67 and "exhaust_on_next_play" in v.flags:
            v = replace(v, flags=tuple(f for f in v.flags if f != "exhaust_on_next_play"))
        if not state.resilient_v72 and exhausted and any(r.name == "JOSS_PAPER" for r in state.relics):
            return boundary(state, "joss paper exhaust counter")
        if state.silent_cards_v66 and v.name == "UP_MY_SLEEVE":
            v = replace(v, cost=max(0, v.cost - plays))
        if v.name == "FRANTIC_ESCAPE":
            v = replace(v, cost=v.cost + plays)
        if "costs_x" in v.flags:
            v = replace(v, cost=play.x)
        state = _put(state, "exhaust" if exhausted else "discard", v)
        if state.late and exhausted:
            state = late_encounters.on_exhaust(state)
            if state.outcome or state.boundary:
                return state
    if not state.hand and any(r.name == "UNCEASING_TOP" and not r.used for r in state.relics):
        return draw(state, 1, source="UNCEASING_TOP")
    return state


def _drain(state):
    for _ in range(MAX_EVENTS):
        if state.boundary or state.outcome or state.prompt or not state.queue:
            return state
        event, *tail = state.queue
        state = with_queue(state, queue=tuple(tail))
        match event.kind:
            case "play":
                state = _start_play(state, event.play)
            case "body":
                state = _card_effect(state, event.play)
            case "after_play":
                state = _after_play(state, event.play, event.amount)
            case "resume_after_play":
                state = _after_play(state, event.play, event.amount, resume_at=event.slots[0])
            case "finish":
                state = _finish(state, event.play, event.amount)
            case "draw":
                state = draw(state, event.amount, source=event.play.card.variant.name if event.play else "")
            case "prompt":
                slots = tuple(c.slot for c in state.hand)
                count = min(len(slots), event.amount)
                if count and count == len(slots):
                    state = _discard_cards(state, slots)
                elif count:
                    if (not state.card_fidelity_v91b and state.encounters_complete_v91 and not state.resilient_v72
                            and event.play.card.variant.name == "DAGGER_THROW"
                            and any(r.name == "PEN_NIB" and not r.used for r in state.relics)):
                        # Native Pen Nib counts the attack before play, while the
                        # shared card queue updates its counter after the choice.
                        return boundary(state, "pen nib before dagger throw discard")
                    state = with_state(state, prompt=Prompt(event.play.card.variant.name, slots, count, count))
            case "discard":
                state = _discard_cards(state, event.slots, draw_count=event.amount, draw_play=event.play)
            case "sly":
                state = _sly(state, event.play.card)
            case "serpent_form":
                living = tuple(e.slot for e in state.enemies if e.hp > 0)
                if len(living) != 1:
                    return boundary(state, "serpent form random target")
                state = _damage(state, living[0], event.amount)
            case "strangle":
                def strangle(enemy):
                    hp, block, powers = lose_hp(enemy.hp, enemy.block, enemy.powers, event.amount, bypass=True)
                    return replace(enemy, hp=hp, block=block, powers=powers)
                state = _enemy_change(state, event.slots[0], strangle)
            case "finish_tools_start":
                state = silent_cards.finish_tools_start(state)
            case "shadow_step":
                state = _add_player_power(state, "SHADOW_STEP", 1)
            case "storm_shivs":
                state = _shiv(state, event.amount, event.play.card.variant.upgrade)
            case "knife_trap":
                card = event.play.card
                if state.enemies[event.play.target].hp <= 0:
                    return boundary(state, "knife trap target died")
                exhaust = list(state.exhaust)
                exhaust.remove(card.variant)
                v = replace(card.variant, upgrade=1) if event.amount else card.variant
                state = _queue(with_state(state, exhaust=tuple(exhaust), play=(*state.play, v)),
                               Effect("play", play=replace(event.play, card=replace(card, variant=v))))
            case "hidden_daggers_shivs":
                state = _shiv(state, 2, event.amount)
    return boundary(state, "automatic event cap") if state.queue else state


_S_TIER_POTIONS = frozenset({
    "GHOST_IN_A_JAR", "DEXTERITY_POTION", "STRENGTH_POTION", "DUPLICATOR",
    "HEART_OF_IRON", "LIQUID_BRONZE", "STABLE_SERUM", "FAIRY_IN_A_BOTTLE",
    "FYSH_OIL", "FORTIFIER", "LUCKY_TONIC", "MAZALETHS_GIFT", "POISON_POTION",
    "POWDERED_DEMISE", "CLARITY", "RADIANT_TINCTURE",
})
_B_TIER_POTIONS = frozenset({
    "FIRE_POTION", "EXPLOSIVE_AMPOULE", "POTION_SHAPED_ROCK", "POTION_OF_BINDING",
    "WEAK_POTION", "BLOCK_POTION", "SPEED_POTION", "VULNERABLE_POTION",
})
_EARLY_PERSISTENT_POTIONS = frozenset({
    "FYSH_OIL", "DEXTERITY_POTION", "STRENGTH_POTION", "HEART_OF_IRON", "LIQUID_BRONZE",
})


_PERMANENT_COMBAT_POTIONS = frozenset({
    "DEXTERITY_POTION", "STRENGTH_POTION", "HEART_OF_IRON", "LIQUID_BRONZE",
    "STABLE_SERUM", "FYSH_OIL", "CLARITY", "RADIANT_TINCTURE", "REGEN_POTION",
    "ENTROPIC_BREW", "POWER_POTION", "ESSENCE_OF_STEEL", "CULTIST_POTION",
})
_TS_PHASE1_SAVE_POTIONS = frozenset({
    "GHOST_IN_A_JAR", "POISON_POTION", "WEAK_POTION", "VULNERABLE_POTION",
    "POWDERED_DEMISE", "SHACKLING_POTION",
})


def _resilient_potion_cost(state, potion_name: str, *, potion_early_v92=False) -> float:
    if potion_name == "FRUIT_JUICE":
        return 0.0
    if potion_name == "AMBERGRIS":
        missing_frac = (state.max_hp - state.hp) / max(1, state.max_hp)
        return 1.0 if missing_frac >= 0.35 else 14.0
    if potion_name == "FOUL_POTION":
        # Foul Potion damages the player for 12 HP (save for Merchant +100g or discard; only use in combat if lethal/life-saving).
        return 24.0 if state.room != "Boss" else 14.0
    # TEST_SUBJECT Phase 1 (111 HP, ADAPTABLE) wipes all enemy debuffs on revive and precedes
    # Phase 2's 11x5/11x6 PAINFUL_STABS and Phase 3's 313 HP NEMESIS/45-dmg hits.
    # Allow permanent combat-long buff potions early, but preserve temporary/debuff/Ghost potions for P2-P3!
    in_ts_phase1 = (
        state.act == 3
        and state.room == "Boss"
        and any(
            e.name == "TEST_SUBJECT" and e.hp > 0 and e.max_hp <= 150 and power(e.powers, "ADAPTABLE")
            for e in state.enemies
        )
    )
    if state.act == 3 and state.room == "Boss" and state.floor >= 16 and not (
        in_ts_phase1 and potion_name not in _PERMANENT_COMBAT_POTIONS
    ):
        return 0.0
    if potion_name == "REGEN_POTION" and (state.max_hp - state.hp) >= 15:
        base = 4.5
    elif potion_name in _S_TIER_POTIONS:
        base = 15.0
    elif potion_name in _B_TIER_POTIONS:
        base = 6.0
    else:
        base = 9.0
    if in_ts_phase1 and potion_name not in _PERMANENT_COMBAT_POTIONS:
        mult = 0.60 if potion_name in _TS_PHASE1_SAVE_POTIONS else 0.40
    elif state.room == "Boss":
        # Act 3 Boss neural value scale is ~0.5/10 HP; price potions accordingly so
        # S-tier scaling potions aren't suppressed by a penalty larger than median leaf value.
        mult = 0.06 if state.act == 3 else 0.16
    elif state.room == "Elite":
        mult = 0.35
    else:
        mult = 1.0
    if state.room != "Boss" and len(state.potions) >= 3:
        mult *= 0.75
    if potion_early_v92 and state.round <= 2 and potion_name in _EARLY_PERSISTENT_POTIONS:
        if state.room == "Boss":
            mult *= 0.5
        elif state.room == "Elite" and sum(e.hp for e in state.enemies if e.hp > 0) >= 90:
            mult *= 0.62
    return round(base * mult, 4)


def _potion(state, move, *, potion_early_v92=False):
    if not state.resilient_v72 and state.late and len(state.potions) == 1 and any(r.name == "BELT_BUCKLE" for r in state.relics):
        return boundary(state, "belt buckle last potion")
    if not state.resilient_v72 and any(r.name == "REPTILE_TRINKET" and not r.used for r in state.relics):
        return boundary(state, "reptile trinket temporary strength")
    potion = next(p for p in state.potions if p.slot == move.slot)
    extra_cost = (_resilient_potion_cost(state, potion.name, potion_early_v92=potion_early_v92)
                  if state.resilient_v72 else 0.0)
    state = replace(state, potions=tuple(p for p in state.potions if p.slot != move.slot),
                    spent=state.spent + 1, spent_cost=state.spent_cost + extra_cost)
    if (state.late or state.silent_cards_v66 or state.resilient_v72) and potion.name == "STABLE_SERUM":
        return _add_player_power(state, "RETAIN_HAND", power(potion.stats, "repeat") or 2)
    if state.resilient_v72:
        if potion.name == "FLEX_POTION":
            amt = power(potion.stats, "strengthpower") or 5
            return _add_player_power(_add_player_power(state, "STRENGTH", amt), "FLEX_POTION", amt)
        if potion.name == "REGEN_POTION":
            amt = power(potion.stats, "regenpower") or 5
            return _add_player_power(state, "REGEN", amt)
        if potion.name == "CUNNING_POTION":
            amt = power(potion.stats, "cards") or 3
            return _shiv(state, amt, upgrade=1)
        if potion.name == "POWDERED_DEMISE":
            amt = power(potion.stats, "demise") or 9
            if move.target >= 0:
                return _debuff(state, move.target, "DEMISE", amt)
        if potion.name == "FYSH_OIL":
            s_amt = power(potion.stats, "strengthpower") or 1
            d_amt = power(potion.stats, "dexteritypower") or 1
            return _add_player_power(_add_player_power(state, "STRENGTH", s_amt), "DEXTERITY", d_amt)
        if potion.name == "FORTIFIER":
            return with_state(state, block=state.block * 3)
        if potion.name == "POTION_SHAPED_ROCK":
            amt = power(potion.stats, "damage") or 15
            if move.target >= 0:
                return _damage(state, move.target, amt)
        if potion.name == "POTION_OF_BINDING":
            v_amt = power(potion.stats, "vulnerablepower") or 1
            w_amt = power(potion.stats, "weakpower") or 1
            for e in state.enemies:
                if e.hp > 0:
                    state = _debuff(state, e.slot, "VULNERABLE", v_amt)
                    if state.boundary:
                        return state
                    state = _debuff(state, e.slot, "WEAK", w_amt)
                    if state.boundary:
                        return state
            return state
        if potion.name == "LUCKY_TONIC":
            return _add_player_power(state, "BUFFER", power(potion.stats, "bufferpower") or 1)
        if potion.name == "MAZALETHS_GIFT":
            return _add_player_power(state, "RITUAL", power(potion.stats, "ritualpower") or 1)
        if potion.name == "SHACKLING_POTION":
            amt = power(potion.stats, "strengthpower") or 7
            for e in state.enemies:
                if e.hp > 0:
                    prev_art = power(e.powers, "ARTIFACT")
                    state = _debuff(state, e.slot, "PIERCING_WAIL", amt)
                    if state.boundary:
                        return state
                    if not prev_art:
                        state = _enemy_change(state, e.slot, lambda en, a=amt: replace(en, powers=add_power(en.powers, "STRENGTH", -a)))
            return state
        if potion.name == "RADIANT_TINCTURE":
            e_amt = power(potion.stats, "energy") or 1
            r_amt = power(potion.stats, "radiancepower") or 3
            return _add_player_power(with_state(state, energy=state.energy + e_amt), "RADIANCE", r_amt)
        if potion.name == "CLARITY":
            c_amt = power(potion.stats, "claritypower") or 3
            d_amt = power(potion.stats, "cards") or 1
            return draw(_add_player_power(state, "CLARITY", c_amt), d_amt, source=potion.name)
        if potion.name == "CURE_ALL":
            e_amt = power(potion.stats, "energy") or 1
            d_amt = power(potion.stats, "cards") or 2
            return draw(with_state(state, energy=state.energy + e_amt), d_amt, source=potion.name)
        if potion.name == "SHIP_IN_A_BOTTLE":
            amt = power(potion.stats, "block") or 10
            return _add_player_power(with_state(state, block=state.block + unpowered_block(state, amt)), "BLOCK_NEXT_TURN", amt)
        if potion.name == "FRUIT_JUICE":
            amt = power(potion.stats, "maxhp") or 5
            return replace(state, max_hp=state.max_hp + amt, hp=state.hp + amt)
        if potion.name == "AMBERGRIS":
            pct = power(potion.stats, "healpercent") or 50
            heal = (state.max_hp * pct) // 100
            return with_state(state, hp=min(state.max_hp, state.hp + heal))
        if potion.name == "FOUL_POTION":
            dmg = power(potion.stats, "damage") or 12
            for e in state.enemies:
                if e.hp > 0:
                    state = _damage(state, e.slot, dmg)
                    if state.outcome or state.boundary:
                        return state
            from .end_turn import _hurt
            return _hurt(state, dmg)
    rule = POTIONS.get(potion.name)
    if rule is None:
        return boundary(state, f"potion/{potion.name}")
    kind, key = rule
    amount = power(potion.stats, key) if key else 1
    if amount <= 0:
        return boundary(state, f"potion amount/{potion.name}")
    if kind == "energy":
        return with_state(state, energy=state.energy + amount)
    if kind == "block":
        return with_state(state, block=state.block + unpowered_block(state, amount))
    if kind == "draw":
        return draw(state, amount, source=potion.name)
    if kind == "speed":
        return _add_player_power(_add_player_power(state, "DEXTERITY", amount), "SPEED_POTION", amount)
    if kind in ("strength", "dexterity", "duplication", "intangible", "gigantification", "plating", "thorns"):
        return _add_player_power(state, kind.upper(), amount)
    slots = tuple(e.slot for e in state.enemies if e.hp > 0) if kind == "damage" and move.target < 0 else (move.target,)
    for slot in slots:
        if slot < 0:
            return boundary(state, "potion target")
        state = (_damage(state, slot, amount) if kind == "damage" else
                 _debuff(state, slot, kind.upper(), amount))
        if state.outcome or state.boundary:
            break
    return state


def advance(state, move, *, potion_early_v92=False):
    if (state.late or state.resilient_v72) and move.target >= 0 and power(state.powers, "SURROUNDED"):
        state = replace(state, facing=move.target)
    result = _advance(state, move, potion_early_v92=potion_early_v92)
    if (not state.resilient_v72 and state.hallway and any(r.name == "BURNING_STICKS" and r.status == "Active" for r in state.relics)
            and len(result.exhaust) > len(state.exhaust)
            and sum(v.kind == "Skill" for v in result.exhaust) > sum(v.kind == "Skill" for v in state.exhaust)):
        return boundary(replace(result, outcome=""), "burning sticks generated skill")
    if result.late and (not result.boundary or result.outcome == "completed"):
        for i, relic in enumerate(result.relics):
            if relic.name == "MEAT_ON_THE_BONE" and not relic.used:
                status = "Active" if result.hp * 2 <= result.max_hp else "Normal"
                if relic.status != status:
                    result = replace(result, relics=(*result.relics[:i], replace(relic, status=status), *result.relics[i + 1:]))
    if (result.late and not result.boundary and not result.outcome and result.facing != result.preview_facing
            or not result.outcome and not result.boundary and result.enemies != state.enemies
            and any(e.preview_weak or e.attack_delta or state.preview_intangible for e in result.enemies)):
        from .end_turn import attack_amount

        if any(attack_amount(result, e, intent) is None for e in result.enemies if e.hp > 0
               for intent in e.intents if intent.damage is not None):
            return boundary(result, "ambiguous attack preview")
    if state.silent_cards_v67 and result.boundary and result.boundary.reason == "expertise draw":
        return with_state(state, boundary=result.boundary)
    if state.silent_cards_v66 and result.boundary and result.boundary.reason in (
            "serpent form random target", "ricochet random target", "knife trap unordered exhaust",
            "finisher unwitnessed attacks", "murder unwitnessed draws", "memento mori unwitnessed discards",
            "phantom blades unwitnessed first shiv", "sly target"):
        return with_state(state, boundary=result.boundary)
    return result


def _advance(state, move, *, potion_early_v92=False):
    """Apply a previously enumerated local move."""
    if move.kind == "end_turn":
        from .end_turn import resolve
        return resolve(state)
    if move.kind == "select_cards":
        if state.silent_cards_v67 and state.prompt.operation == "NIGHTMARE":
            if not state.queue and not state.resilient_v72:
                return boundary(state, "nightmare selection continuation")
            if not state.queue and state.play:
                v, = state.play
                state = _queue(state, Effect("after_play", power(state.powers, "AFTERIMAGE"), Play(Card(-1, v))),
                               Effect("finish", play=Play(Card(-1, v))))
            return _drain(silent_cards.choose_nightmare(with_state(state, prompt=None), move.selection[0]))
        if state.silent_cards_v66 and state.prompt.operation == "HAND_TRICK":
            return _drain(silent_cards.grant_sly(with_state(state, prompt=None), move.selection[0]))
        if state.silent_cards_v66 and state.prompt.operation == "TOOLS_OF_THE_TRADE":
            return _drain(_queue(with_state(state, prompt=None), Effect("discard", slots=move.selection),
                                 Effect("finish_tools_start")))
        if state.late and state.prompt.operation == "KNOWLEDGE_CURSE":
            return late_encounters.choose_curse(state, move.selection[0])
        if state.late and state.prompt.operation == "TOASTY_MITTENS":
            card = next(c for c in state.hand if c.slot == move.selection[0])
            if any(r.name == "JOSS_PAPER" for r in state.relics):
                return boundary(state, "joss paper exhaust counter")
            state = with_state(state, prompt=None, hand=tuple(c for c in state.hand if c.slot != card.slot))
            state = late_encounters.on_exhaust(_put(state, "exhaust", card.variant))
            if state.boundary or state.outcome:
                return state
            if power(state.powers, "PLATING"):
                state = _add_player_power(state, "PLATING", -1)
            if state.v61_rules and state.round == 2:
                # Candelabra's start-turn energy follows the post-draw Mittens choice.
                bonus = sum(power(r.stats, "energy") for r in state.relics
                            if r.name == "CANDELABRA" and not r.used)
                if bonus:
                    state = with_state(state, energy=state.energy + bonus)
            if state.silent_cards_v66:
                state = with_state(state, relics=tuple(replace(r, status="Active") if r.name == "POCKETWATCH" else r
                                                    for r in state.relics))
            if state.silent_cards_v67:
                state = with_state(state, powers=silent_cards.wraith_turn_start(state.powers))
            return _add_player_power(state, "STRENGTH", 1)
        if not state.queue and state.play:
            v, = state.play
            extra = (Effect("hidden_daggers_shivs", min(1, max(0, v.upgrade))),) if v.name == "HIDDEN_DAGGERS" else ()
            state = _queue(state, *extra, Effect("after_play", power(state.powers, "AFTERIMAGE"), Play(Card(-1, v))),
                           Effect("finish", play=Play(Card(-1, v))))
        return _drain(_queue(with_state(state, prompt=None), Effect("discard", slots=move.selection)))
    if move.kind == "use_potion":
        return _potion(state, move, potion_early_v92=potion_early_v92)
    card = next(c for c in state.hand if c.slot == move.slot)
    v = card.variant
    if not state.resilient_v72 and state.hallway and power(state.powers, "TENDER") and late_encounters.untracked_plays(state, v):
        return boundary(state, "tender automatic play count")
    if state.late:
        if late_encounters.bound(v):
            state = replace(state, bound_used=True)
        if any(power(e.powers, "WITHERING_PRESENCE") for e in state.enemies):
            if not state.resilient_v72:
                if late_encounters.untracked_plays(state, v) or state.aeon_plays < 0:
                    return boundary(state, "withering presence automatic play count")
                if state.aeon_plays % 6 == 5:
                    return boundary(state, "withering presence creates wither")
            elif state.aeon_plays >= 0 and state.aeon_plays % 6 == 5:
                w_dmg = min(12, 3 + 3 * (state.round // 3))
                w_card = replace(late_encounters.WITHER, stats=(("damage", w_dmg),))
                state = _put(state, "discard", w_card)
            if state.aeon_plays >= 0:
                state = replace(state, aeon_plays=state.aeon_plays + 1)
        if power(state.powers, "SLOTH"):
            if not state.resilient_v72 and late_encounters.untracked_plays(state, v):
                return boundary(state, "sloth automatic play count")
            if state.sloth_plays >= 0:
                state = with_state(state, sloth_plays=state.sloth_plays + 1)
    if not card_supported(v, state.late, kaiser=state.kaiser_v63, silent_cards_v66=state.silent_cards_v66,
                          silent_cards_v67=state.silent_cards_v67, resilient_v72=state.resilient_v72,
                          card_fidelity_v91b=state.card_fidelity_v91b):
        return boundary(state, f"card/{v.name}")
    x = state.energy if "costs_x" in v.flags else 0
    state = with_state(state, energy=state.energy - (x if "costs_x" in v.flags else v.cost),
                    hand=tuple(c for c in state.hand if c.slot != move.slot))
    play = Play(card, move.target, x)
    if not state.resilient_v72 and state.late and v.name == "SHIV" and any(r.name == "HELICAL_DART" for r in state.relics):
        return boundary(state, "helical dart temporary dexterity")
    if (not state.encounters_complete_v91 and not state.silent_cards_v66 and v.name in SIMPLE_CARDS
            and not (state.late and (power(state.powers, "DANSE_MACABRE") or
            (state.hallway and power(state.powers, "TENDER")) or
            any(c.variant.name == "PINPOINT" for c in state.hand) or
            any(power(e.powers, "ENRAGE") for e in state.enemies) or
            any(r.name in ("IRON_CLUB", "SHURIKEN", "KUNAI") for r in state.relics)))
            and not any(r.name in ("VELVET_CHOKER", "POCKETWATCH", "ART_OF_WAR", "PEN_NIB") for r in state.relics)
            and not any(power(state.powers, p) for p in ("DUPLICATION", "BURST", "AFTERIMAGE"))
            and (v.kind != "Attack" or not any(
                r.name in ("KUSARIGAMA", "RIPPLE_BASIN", "DAUGHTER_OF_THE_WIND", "NUNCHAKU", "ORNAMENTAL_FAN")
                and not r.used for r in state.relics))
            and (v.kind != "Skill" or (not any(power(e.powers, "VITAL_SPARK") for e in state.enemies)
                                       and not any(r.name in ("TUNING_FORK", "LETTER_OPENER") for r in state.relics)))):
        # With no listening triggers this play cannot suspend or replay.
        state = _card_effect(state, play)
        return state if state.outcome or state.boundary else _finish_card(state, play)
    return _drain(_queue(with_state(state, play=(*state.play, v)), Effect("play", play=play)))
