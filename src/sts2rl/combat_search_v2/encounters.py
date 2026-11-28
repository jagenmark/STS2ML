"""Encounter-specific hooks with visible preconditions."""
from dataclasses import replace
from . import encounters_v91, encounters_v91b, late_encounters

from .state import Boundary, Intent, Variant, add_power, power, set_power

BEETLE = "SHRINKER_BEETLE"
STRANGLER = "SLITHERING_STRANGLER"
JAXFRUIT = "SNAPPING_JAXFRUIT"
INSATIABLE = "THE_INSATIABLE"
PRISM = "INFESTED_PRISM"
ORDINARY = {BEETLE, STRANGLER, JAXFRUIT, "TWIG_SLIME_M", "TWIG_SLIME_S", "WRIGGLER",
            "NIBBIT", "FUZZY_WURM_CRAWLER", "MAWLER", "LEAF_SLIME_M", "LEAF_SLIME_S"}
SLIMED_COUNT = {"TWIG_SLIME_M": 1, "TWIG_SLIME_S": 1, "LEAF_SLIME_M": 2, "LEAF_SLIME_S": 1}
FORMATIONS = ORDINARY | {
    INSATIABLE, PRISM, "KIN_FOLLOWER", "KIN_PRIEST", "CEREMONIAL_BEAST", "FLYCONID",
    "TUNNELER", "CHOMPER", "CUBEX_CONSTRUCT", "VANTOM", "INKLET", "SOUL_FYSH",
    "LAGAVULIN_MATRIARCH", "WATERFALL_GIANT", "BOWLBUG_ROCK", "BOWLBUG_EGG",
    "BOWLBUG_NECTAR", "ENTOMANCER", "BYRDONIS", "EXOSKELETON", "HUNTER_KILLER",
    "VINE_SHAMBLER", "SPINY_TOAD", "LOUSE_PROGENITOR", "MYTE",
    "THE_OBSCURA", "PARAFRIGHT", "THIEVING_HOPPER",
    "CORPSE_SLUG", "SEAPUNK", "CALCIFIED_CULTIST", "FOGMOG", "EYE_WITH_TEETH",
    "BOWLBUG_SILK", "OVICOPTER", "TOUGH_EGG",
    "SLUDGE_SPINNER", "TOADPOLE", "TWO_TAILED_RAT", "HAUNTED_SHIP", "SEWER_CLAM",
    "ASSASSIN_RUBY_RAIDER", "TRACKER_RUBY_RAIDER", "AXE_RUBY_RAIDER", "BRUTE_RUBY_RAIDER",
    "CROSSBOW_RUBY_RAIDER", "PHROG_PARASITE", "SLUMBERING_BEETLE",
    "DAMP_CULTIST", "DEVOTED_SCULPTOR", "PUNCH_CONSTRUCT",
    "DECIMILLIPEDE_SEGMENT_FRONT", "DECIMILLIPEDE_SEGMENT_MIDDLE", "DECIMILLIPEDE_SEGMENT_BACK",
}
DAZED = Variant("DAZED", "Status", 0, "None", keywords=("Ethereal", "Unplayable"))
WOUND = Variant("WOUND", "Status", 0, "None", keywords=("Unplayable",))
BECKON = Variant("BECKON", "Status", 1, "None")
TOXIC = Variant("TOXIC", "Status", 1, "None", keywords=("Exhaust",))
STUN = (Intent("Stun"),)

# These profiles need latent phase, move or generated-card state.
ENCOUNTER_BOUNDARIES = {
    "MECHA_KNIGHT": "mecha reattach", "MECHA_KNIGHT_SEGMENT": "mecha reattach",
    "KNOWLEDGE_DEMON": "knowledge demon prompt/sloth",
    "CRUSHER": "kaiser facing", "ROCKET": "kaiser facing", "KAISER_CRAB": "kaiser facing",
    "ROCK_BOWLBUG": "bowlbug stun source", "AXEBOT": "axebot stock",
}


def encounter_reason(state):
    living = tuple(e.name for e in state.enemies if e.hp > 0)
    if state.combat_bugs_v91b and state.reattach_pending and any(name in encounters_v91b.SEGMENTS for name in living):
        return "unwitnessed segment knockout"
    if not living:
        if (state.resilient_v72 or state.combat_bugs_v91b) and (
            (state.act == 3 and state.room == "Boss")
            or any(e.name == "TEST_SUBJECT" and power(e.powers, "ADAPTABLE") for e in state.enemies)
        ):
            return None
        return "no living enemy"
    if state.resilient_v72:
        return None
    if state.late and (reason := late_encounters.reason(state)):
        return reason
    if (not state.hallway and not state.combat_bugs_v91b
            and any(name.startswith("DECIMILLIPEDE_SEGMENT_") for name in living) and len(living) != 3):
        return "segment reattachment"
    for name in living:
        if name == "KNOWLEDGE_DEMON" and power(state.powers, "DISINTEGRATION"):
            continue
        if state.encounters_complete_v91 and name in encounters_v91.PROFILES:
            continue
        if name not in FORMATIONS and not (state.late and name in late_encounters.PROFILES):
            return ENCOUNTER_BOUNDARIES.get(name, f"profile/{name}")
    if INSATIABLE in living and living != (INSATIABLE,):
        return "sandpit formation"
    if PRISM in living and living != (PRISM,):
        return "vital spark formation"
    if "KIN_FOLLOWER" in living and living.count("KIN_PRIEST") != 1:
        return "kin leader dependency"
    if any(power(e.powers, "MINION") and e.name not in ("KIN_FOLLOWER", "PARAFRIGHT", "EYE_WITH_TEETH", "TOUGH_EGG")
           for e in state.enemies if e.hp > 0 and not (state.late and e.name in ("TORCH_HEAD_AMALGAM", "ZAPBOT", "NOISEBOT"))
           and not (state.encounters_complete_v91 and e.name == "GAS_BOMB")):
        return "unqualified minion dependency"
    if "THE_OBSCURA" in living and state.round > 1 and "PARAFRIGHT" not in living:
        return "obscura hidden revival state"
    if "FOGMOG" in living and state.round > 1 and "EYE_WITH_TEETH" not in living:
        return "fogmog hidden revival state"
    if any(e.name == "WATERFALL_GIANT" and e.max_hp == 999_999_999 for e in state.enemies):
        return "waterfall post-knockout eruption"
    if power(state.powers, "CONSTRICT") and living.count(STRANGLER) != 1:
        return "constrict source"
    if power(state.powers, "SHRINK") and living.count(BEETLE) != 1:
        return "shrink source"
    return None


def after_death(state, enemy):
    if not state.resilient_v72 and any(r.name == "GREMLIN_HORN" and not r.used for r in state.relics):
        return replace(state, boundary=Boundary("gremlin horn death trigger"))
    if power(enemy.powers, "REATTACH"):
        if state.combat_bugs_v91b and enemy.name in encounters_v91b.SEGMENTS:
            return encounters_v91b.knockout(state, enemy)
        if state.hallway and enemy.name.startswith("DECIMILLIPEDE_SEGMENT_"):
            if any(e.hp > 0 for e in state.enemies):
                return state
            return replace(state, outcome="victory", queue=(), prompt=None)
        if state.resilient_v72:
            if any(e.hp > 0 for e in state.enemies):
                return state
            return replace(state, outcome="victory", queue=(), prompt=None)
        return replace(state, boundary=Boundary("segment reattachment"))
    if power(enemy.powers, "INFESTED") and not state.resilient_v72:
        return replace(state, boundary=Boundary("infested death phase"))
    if state.combat_bugs_v91b and enemy.name == encounters_v91b.SUBJECT and power(enemy.powers, "ADAPTABLE"):
        return encounters_v91b.knockout(state, enemy)
    if (state.late or state.resilient_v72) and enemy.name in ("CRUSHER", "ROCKET"):
        living = [e for e in state.enemies if e.hp > 0]
        if not living:
            return replace(state, outcome="victory", queue=(), prompt=None)
        if len(living) == 1 and power(living[0].powers, "CRAB_RAGE"):
            ally = living[0]
            powers = add_power(set_power(ally.powers, "CRAB_RAGE", 0), "STRENGTH", 6)
            return replace(_update(state, ally.slot, powers=powers, block=ally.block + 99), facing=ally.slot)
        if not state.resilient_v72:
            return replace(state, boundary=Boundary("crab rage formation"))
    ordinary_death = {"SCROLL_OF_BITING", "TURRET_OPERATOR", "LIVING_SHIELD", "SLIMED_BERSERKER",
                      "OWL_MAGISTRATE", "FROG_KNIGHT", "KNOWLEDGE_DEMON", "GLOBE_HEAD"}
    modeled_v91 = state.encounters_complete_v91 and enemy.name in encounters_v91.PROFILES
    if modeled_v91:
        state = encounters_v91.death(state, enemy)
    if not state.resilient_v72 and not modeled_v91 and enemy.name not in FORMATIONS and not (state.late and enemy.name in ordinary_death):
        reason = ENCOUNTER_BOUNDARIES.get(enemy.name, f"death phase/{enemy.name}")
        return replace(state, boundary=Boundary(reason))
    if eruption := power(enemy.powers, "STEAM_ERUPTION"):
        if state.resilient_v72:
            from .end_turn import _hurt
            state = _hurt(state, eruption)
            if state.outcome or state.boundary:
                return state
        else:
            return replace(state, boundary=Boundary("steam eruption on death"))
    if not state.resilient_v72 and not state.combat_bugs_v91b and power(enemy.powers, "THORNS"):
        return replace(state, boundary=Boundary("lethal thorns ordering"))
    if any(e.hp > 0 and power(e.powers, "RAVENOUS") for e in state.enemies):
        if not state.resilient_v72:
            return replace(state, boundary=Boundary("ravenous ally death"))
        # Verified on Sts2Headless.dll: surviving Corpse Slug immediately eats the
        # dead ally, becoming Stunned this turn and gaining +RAVENOUS Strength.
        state = replace(
            state,
            enemies=tuple(
                replace(e, intents=STUN, powers=add_power(e.powers, "STRENGTH", rav))
                if e.hp > 0 and (rav := power(e.powers, "RAVENOUS"))
                else e
                for e in state.enemies
            ),
        )
    if state.resilient_v72 and enemy.name == "TEST_SUBJECT" and power(enemy.powers, "ADAPTABLE"):
        # TEST_SUBJECT has 3 phases (111 -> 212 -> 313). Hitting 0 HP with ADAPTABLE
        # stuns it for this turn and revives it at next turn start (NOT victory!).
        return _update(state, enemy.slot, hp=0, block=0, intents=STUN)
    if not state.resilient_v72 and enemy.name in ("PARAFRIGHT", "EYE_WITH_TEETH"):
        return replace(state, boundary=Boundary("illusion revival"))
    minions = {"KIN_PRIEST": "KIN_FOLLOWER", "THE_OBSCURA": "PARAFRIGHT",
               "FOGMOG": "EYE_WITH_TEETH", "OVICOPTER": "TOUGH_EGG"}
    if state.resilient_v72:
        minions = {**minions, "QUEEN": "TORCH_HEAD_AMALGAM"}
    if enemy.name in minions:
        minion = minions[enemy.name]
        state = replace(state, enemies=tuple(replace(e, hp=0) if e.name == minion else e
                                             for e in state.enemies))
    if not any(e.hp > 0 for e in state.enemies):
        if state.resilient_v72 and any(
            e.name == "TEST_SUBJECT" and power(e.powers, "ADAPTABLE") for e in state.enemies
        ):
            return state
        return replace(state, outcome="victory", queue=(), prompt=None)
    removed = {BEETLE: "SHRINK", STRANGLER: "CONSTRICT"}.get(enemy.name)
    return replace(state, powers=set_power(state.powers, removed, 0)) if removed else state


def after_damage(state, before, enemy):
    if enemy.hp == 0:
        return after_death(state, enemy)
    if state.encounters_complete_v91 and enemy.name in encounters_v91.PROFILES:
        state = encounters_v91.after_damage(state, before, enemy)
        enemy = state.enemies[enemy.slot]
    powers = enemy.powers
    if power(powers, "BURROWED") and before.block > 0 and enemy.block == 0:
        return _update(state, enemy.slot, powers=set_power(powers, "BURROWED", 0), intents=STUN)
    if enemy.hp < before.hp:
        if power(powers, "SLUMBER"):
            if state.combat_bugs_v91b and enemy.name == encounters_v91b.BEETLE:
                powers = add_power(powers, "SLUMBER", -1)
                return _update(state, enemy.slot, powers=powers,
                               intents=enemy.intents if power(powers, "SLUMBER") else STUN)
            if (state.hallway or state.resilient_v72) and enemy.name == "SLUMBERING_BEETLE" and power(powers, "SLUMBER") > 1:
                return _update(state, enemy.slot, powers=add_power(powers, "SLUMBER", -1))
            if state.resilient_v72:
                return _update(state, enemy.slot, powers=set_power(powers, "SLUMBER", 0), intents=STUN)
            return replace(state, boundary=Boundary("slumber wake on damage"))
        if (plow := power(powers, "PLOW")) and enemy.hp <= plow:
            powers = set_power(set_power(powers, "PLOW", 0), "STRENGTH", 0)
            return _update(state, enemy.slot, powers=powers, intents=STUN)
        if power(powers, "ASLEEP"):
            powers = set_power(set_power(powers, "ASLEEP", 0), "PLATING", 0)
            return _update(state, enemy.slot, powers=powers, intents=STUN)
    return state


def add_cards(state, zone, card, amount):
    return replace(state, **{zone: tuple(sorted((*getattr(state, zone), *((card,) * amount))))})


def after_attack(state, before, enemy):
    if enemy.hp <= 0:
        return state
    powers = enemy.powers
    if enemy.hp < before.hp and (flutter := power(powers, "FLUTTER")):
        if flutter == 1:
            if state.resilient_v72:
                state = _update(state, enemy.slot, powers=set_power(powers, "FLUTTER", 0), intents=STUN)
            else:
                return replace(state, boundary=Boundary("flutter stun transition"))
        else:
            state = _update(state, enemy.slot, powers=add_power(powers, "FLUTTER", -1))
    if hive := power(powers, "PERSONAL_HIVE"):
        state = add_cards(state, "draw", DAZED, hive)
    if curl := power(powers, "CURL_UP"):
        if enemy.hp == before.hp and enemy.block == before.block:
            if not state.resilient_v72:
                return replace(state, boundary=Boundary("curl up on zero damage"))
        else:
            state = _update(state, enemy.slot, block=enemy.block + curl, powers=set_power(powers, "CURL_UP", 0))
    if state.resilient_v72 and not state.encounters_complete_v91 and (skittish := power(powers, "SKITTISH")):
        # First hit each turn grants +SKITTISH Block (e.g. Act 1 Elite Phantasmal Gardener).
        if enemy.hp < before.hp or enemy.block < before.block:
            state = _update(
                state,
                enemy.slot,
                block=state.enemies[enemy.slot].block + skittish,
                powers=set_power(state.enemies[enemy.slot].powers, "SKITTISH", 0),
            )
    if not state.combat_bugs_v91b and (thorns := power(powers, "THORNS")):
        from .end_turn import _hurt

        return _hurt(state, thorns)
    return state


def player_debuff(state, name, amount):
    if power(state.powers, "ARTIFACT"):
        return replace(state, powers=add_power(state.powers, "ARTIFACT", -1))
    return replace(state, powers=add_power(state.powers, name, amount))


def _strength(state, enemy, amount):
    return _update(state, enemy.slot, powers=add_power(enemy.powers, "STRENGTH", amount))


def escape(state):
    source = next((e for e in state.enemies if e.name == INSATIABLE and e.hp > 0), None)
    if source is None or not power(source.powers, "SANDPIT"):
        return replace(state, boundary=Boundary("escape source"))
    enemies = tuple(replace(e, powers=add_power(e.powers, "SANDPIT", 1))
                    if e.slot == source.slot else e for e in state.enemies)
    return replace(state, enemies=enemies)


def before_move(state, enemy):
    if state.combat_bugs_v91b and enemy.name == encounters_v91b.BEETLE:
        return encounters_v91b.beetle_start(state, enemy)
    if state.encounters_complete_v91 and enemy.name in encounters_v91.PROFILES:
        return encounters_v91.before_move(state, enemy)
    countdown = power(enemy.powers, "SANDPIT")
    if enemy.name != INSATIABLE or countdown <= 0:
        return state
    if countdown == 1:
        return replace(state, hp=0, outcome="dead")
    enemies = tuple(replace(e, powers=add_power(e.powers, "SANDPIT", -1))
                    if e.slot == enemy.slot else e for e in state.enemies)
    return replace(state, enemies=enemies)


def after_move(state, enemy):
    """Resolve the pinned non-attack portion of a known current move."""
    kinds = {intent.kind for intent in enemy.intents if intent.damage is None}
    profile = enemy.name
    if state.combat_bugs_v91b:
        if profile == encounters_v91b.SUBJECT:
            return encounters_v91b.subject_move(state, enemy, kinds)
        if profile == encounters_v91b.BEETLE:
            return encounters_v91b.beetle_move(state, enemy, kinds)
        if profile == encounters_v91b.EGG:
            return encounters_v91b.egg_move(state, enemy, kinds)
        if profile == encounters_v91b.OVICOPTER:
            return encounters_v91b.ovicopter_move(state, enemy, kinds)
    if state.encounters_complete_v91 and profile in encounters_v91.PROFILES:
        return encounters_v91.after_move(state, enemy)
    if state.late and profile in late_encounters.PROFILES:
        return late_encounters.move(state, enemy, kinds)
    if profile.startswith("DECIMILLIPEDE_SEGMENT_"):
        if kinds == {"Buff"}:
            return _strength(state, enemy, 2)
        if kinds == {"Debuff"}:
            return player_debuff(state, "WEAK", 1)
    if profile in ("SPINY_TOAD", "TOADPOLE"):
        if kinds == {"Buff"}:
            return _update(state, enemy.slot, powers=set_power(enemy.powers, "THORNS", 5 if profile == "SPINY_TOAD" else 2))
        if power(enemy.powers, "THORNS"):
            return _update(state, enemy.slot, powers=set_power(enemy.powers, "THORNS", 0))
    if profile == "BYRDONIS" and not kinds:
        return _strength(state, enemy, power(enemy.powers, "TERRITORIAL"))
    if profile == "THIEVING_HOPPER":
        if power(enemy.powers, "ESCAPE_ARTIST") <= 1:
            return replace(state, boundary=Boundary("thieving hopper departure"))
        if "Escape" in kinds or "CardDebuff" in kinds:
            return replace(state, boundary=Boundary("thieving hopper steal or escape"))
        powers = add_power(enemy.powers, "ESCAPE_ARTIST", -1)
        if kinds == {"Buff"}:
            powers = add_power(powers, "FLUTTER", 5)
        if not kinds or kinds in ({"Buff"}, {"Stun"}):
            return _update(state, enemy.slot, powers=powers)
    if profile in ("CALCIFIED_CULTIST", "DEVOTED_SCULPTOR", "DAMP_CULTIST"):
        if kinds == {"Buff"}:
            ritual = {"CALCIFIED_CULTIST": 2, "DAMP_CULTIST": 6, "DEVOTED_SCULPTOR": 9}[profile]
            return _update(state, enemy.slot, powers=add_power(enemy.powers, "RITUAL", ritual))
        if not kinds:
            return _strength(state, enemy, power(enemy.powers, "RITUAL"))
    if profile == "SEWER_CLAM":
        plating = max(0, power(enemy.powers, "PLATING") - int(state.round > 1))
        powers = set_power(enemy.powers, "PLATING", plating)
        if kinds == {"Buff"}:
            powers = add_power(powers, "STRENGTH", 4)
        if not kinds or kinds == {"Buff"}:
            return _update(state, enemy.slot, block=plating, powers=powers)
    if profile == "SLUMBERING_BEETLE" and (kinds == {"Sleep"} or power(enemy.powers, "PLATING")):
        if state.hallway and kinds == {"Sleep"} and (slumber := power(enemy.powers, "SLUMBER")):
            plating = max(0, power(enemy.powers, "PLATING") - int(state.round > 1))
            powers = set_power(add_power(enemy.powers, "SLUMBER", -1), "PLATING", plating if slumber > 1 else 0)
            return _update(state, enemy.slot, powers=powers, block=plating)
        return replace(state, boundary=Boundary("slumber wake countdown"))
    if profile == "SLUMBERING_BEETLE" and kinds == {"Buff"}:
        return _strength(state, enemy, 2)
    if not kinds or kinds == {"Stun"}:
        return state
    if profile in ("SLUDGE_SPINNER", "TWO_TAILED_RAT", "TRACKER_RUBY_RAIDER") and kinds == {"Debuff"}:
        return player_debuff(state, "WEAK" if profile == "SLUDGE_SPINNER" else "FRAIL",
                             2 if profile == "TRACKER_RUBY_RAIDER" else 1)
    if profile == "AXE_RUBY_RAIDER" and kinds == {"Defend"}:
        return _update(state, enemy.slot, block=6)
    if profile == "SLUDGE_SPINNER" and kinds == {"Buff"}:
        return _strength(state, enemy, 3)
    if profile == "HAUNTED_SHIP" and kinds == {"Debuff", "StatusCard"}:
        return add_cards(player_debuff(state, "WEAK", 3), "discard", DAZED, 5)
    if profile == "PUNCH_CONSTRUCT" and kinds == {"Defend"}:
        return _update(state, enemy.slot, block=10)
    if profile == "PUNCH_CONSTRUCT" and kinds == {"Debuff"}:
        return player_debuff(state, "FRAIL", 1)
    if profile == "CORPSE_SLUG" and kinds == {"Debuff"}:
        return player_debuff(state, "FRAIL", 2)
    if profile == "SEAPUNK" and kinds == {"Buff", "Defend"}:
        return _strength(_update(state, enemy.slot, block=8), enemy, 2)
    if profile == "BOWLBUG_SILK" and kinds == {"Debuff"}:
        return player_debuff(state, "WEAK", 1)
    if profile == "FOGMOG" and kinds == {"Buff"}:
        return _strength(state, enemy, 1)
    if profile == "EYE_WITH_TEETH" and kinds == {"StatusCard"}:
        return add_cards(state, "discard", DAZED, 3)
    if profile == "OVICOPTER" and kinds == {"Debuff"}:
        return player_debuff(state, "VULNERABLE", 2)
    if profile == "OVICOPTER" and kinds == {"Buff"}:
        return _strength(state, enemy, 4)
    if profile == "THE_OBSCURA":
        if kinds == {"Defend"}:
            return _update(state, enemy.slot, block=7)
        if kinds == {"Buff"}:
            for living in state.enemies:
                if living.hp > 0:
                    state = _strength(state, living, 3)
            return state
    if profile == "CEREMONIAL_BEAST":
        if kinds == {"Buff"} and state.round == 1:
            return _update(state, enemy.slot, powers=add_power(enemy.powers, "PLOW", 160))
        if kinds == {"Buff"}:
            return _strength(state, enemy, 2 if power(enemy.powers, "PLOW") else 4)
        if kinds == {"Debuff"}:
            return replace(state, boundary=Boundary("ceremonial ringing affliction"))
    if profile in ("KIN_PRIEST", "KIN_FOLLOWER") and kinds == {"Buff"}:
        return _strength(state, enemy, 3)
    if profile == "KIN_PRIEST" and kinds == {"Debuff"} and state.round % 4 in (1, 2):
        return player_debuff(state, "FRAIL" if state.round % 4 == 1 else "WEAK", 1)
    if profile == "FLYCONID" and kinds == {"Debuff"}:
        return player_debuff(state, "FRAIL" if any(i.damage is not None for i in enemy.intents)
                             else "VULNERABLE", 2)
    if profile == "TUNNELER" and kinds == {"Buff", "Defend"}:
        return _update(state, enemy.slot, block=37, powers=add_power(enemy.powers, "BURROWED", 1))
    if profile == "CHOMPER" and kinds == {"StatusCard"}:
        return add_cards(state, "discard", DAZED, 3)
    if profile in ("CUBEX_CONSTRUCT", "EXOSKELETON", "VANTOM") and kinds == {"Buff"}:
        return _strength(state, enemy, 2)
    if profile == "VANTOM" and kinds == {"StatusCard"}:
        return add_cards(state, "discard", WOUND, 3)
    if profile == "BOWLBUG_EGG" and kinds == {"Defend"}:
        return _update(state, enemy.slot, block=8)
    if profile == "BOWLBUG_NECTAR" and kinds == {"Buff"}:
        return _strength(state, enemy, 16)
    if profile == "ENTOMANCER" and kinds == {"Buff"}:
        if state.combat_bugs_v91b and power(enemy.powers, "PERSONAL_HIVE") not in (1, 2):
            return _strength(state, enemy, 2)
        if power(enemy.powers, "PERSONAL_HIVE") >= 3:
            return replace(state, boundary=Boundary("entomancer late buff"))
        return _update(state, enemy.slot, powers=add_power(add_power(enemy.powers, "STRENGTH", 1),
                                                          "PERSONAL_HIVE", 1))
    if profile == "HUNTER_KILLER" and kinds == {"Debuff"}:
        return player_debuff(state, "TENDER", 1)
    if profile == "VINE_SHAMBLER" and kinds == {"CardDebuff"}:
        return replace(state, boundary=Boundary("vine entangled affliction"))
    if profile == "MYTE":
        if kinds == {"StatusCard"}:
            return add_cards(state, "draw", TOXIC, 2)
        if kinds == {"Buff"}:
            return _strength(state, enemy, 3)
    if profile == "LOUSE_PROGENITOR":
        if kinds == {"Debuff"}:
            return player_debuff(state, "FRAIL", 2)
        if kinds == {"Buff", "Defend"}:
            return _strength(_update(state, enemy.slot, block=18), enemy, 7)
    if profile == "SOUL_FYSH":
        if kinds == {"StatusCard"}:
            state = add_cards(state, "draw", BECKON, 1)
            return state if any(i.damage is not None for i in enemy.intents) else add_cards(
                state, "discard", BECKON, 1)
        if kinds == {"Buff"}:
            return _update(state, enemy.slot, powers=add_power(enemy.powers, "INTANGIBLE", 1))
        if kinds == {"Debuff"}:
            return player_debuff(state, "VULNERABLE", 3)
    if profile == "LAGAVULIN_MATRIARCH":
        if kinds == {"Sleep"} and (asleep := power(enemy.powers, "ASLEEP")):
            powers = add_power(enemy.powers, "ASLEEP", -1)
            plating = max(0, power(powers, "PLATING") - (asleep == 2)) if asleep > 1 else 0
            return _update(state, enemy.slot, block=plating, powers=set_power(powers, "PLATING", plating))
        if kinds == {"Defend"}:
            return _update(state, enemy.slot, block=14)
        if kinds == {"Buff", "Debuff"}:
            state = player_debuff(player_debuff(state, "STRENGTH", -2), "DEXTERITY", -2)
            return _strength(state, enemy, 2)
    if profile == "WATERFALL_GIANT" and kinds in ({"Buff"}, {"Buff", "Debuff"}, {"Heal", "Buff"}):
        current = power(enemy.powers, "STEAM_ERUPTION")
        hp = min(enemy.hp + 15, enemy.max_hp) if "Heal" in kinds else enemy.hp
        state = _update(state, enemy.slot, hp=hp,
                        powers=set_power(enemy.powers, "STEAM_ERUPTION", current + 3 if current else 20))
        return player_debuff(state, "WEAK", 1) if "Debuff" in kinds else state
    if enemy.name == BEETLE and kinds == {"DebuffStrong"}:
        if power(state.powers, "ARTIFACT"):
            return replace(state, powers=add_power(state.powers, "ARTIFACT", -1))
        return replace(state, powers=set_power(state.powers, "SHRINK", -1))
    if enemy.name == STRANGLER and kinds == {"Debuff"}:
        if power(state.powers, "ARTIFACT"):
            return replace(state, powers=add_power(state.powers, "ARTIFACT", -1))
        return replace(state, powers=add_power(state.powers, "CONSTRICT", 3))
    if enemy.name == STRANGLER and kinds == {"Defend"}:
        return _update(state, enemy.slot, block=5)
    if enemy.name == JAXFRUIT and kinds == {"Buff"}:
        return _update(state, enemy.slot, powers=add_power(enemy.powers, "STRENGTH", 2))
    if enemy.name == "NIBBIT" and kinds == {"Buff"}:
        return _update(state, enemy.slot, powers=add_power(enemy.powers, "STRENGTH", 3))
    if enemy.name == "NIBBIT" and kinds == {"Defend"}:
        return _update(state, enemy.slot, block=6)
    if enemy.name == "FUZZY_WURM_CRAWLER" and kinds == {"Buff"}:
        return _update(state, enemy.slot, powers=add_power(enemy.powers, "STRENGTH", 7))
    if enemy.name == "MAWLER" and kinds == {"Debuff"}:
        if power(state.powers, "ARTIFACT"):
            return replace(state, powers=add_power(state.powers, "ARTIFACT", -1))
        return replace(state, powers=add_power(state.powers, "VULNERABLE", 3))
    if enemy.name in SLIMED_COUNT and kinds == {"StatusCard"}:
        status = Variant("SLIMED", "Status", 1, "None", keywords=("Exhaust",), stats=(("cards", 1),))
        return replace(state, discard=tuple(sorted(state.discard + (status,) * SLIMED_COUNT[enemy.name])))
    if enemy.name == "WRIGGLER" and kinds in ({"Buff"}, {"Buff", "StatusCard"}):
        if "StatusCard" in kinds:
            status = Variant("INFECTION", "Status", 0, "None", keywords=("Unplayable",),
                             stats=(("damage", 3),))
            state = replace(state, discard=tuple(sorted((*state.discard, status))))
        return _update(state, enemy.slot, powers=add_power(enemy.powers, "STRENGTH", 2))
    if enemy.name == INSATIABLE and kinds == {"Buff"}:
        return _update(state, enemy.slot, powers=add_power(enemy.powers, "STRENGTH", 3))
    if enemy.name == INSATIABLE and kinds == {"Buff", "StatusCard"} and not power(enemy.powers, "SANDPIT"):
        status = Variant("FRANTIC_ESCAPE", "Status", 1, "Self")
        state = add_cards(add_cards(state, "draw", status, 3), "discard", status, 3)
        return _update(state, enemy.slot, powers=add_power(enemy.powers, "SANDPIT", 4))
    if enemy.name == PRISM and kinds == {"Defend"}:
        return _update(state, enemy.slot, block=13)
    if enemy.name == PRISM and kinds == {"Buff", "Defend"}:
        if state.combat_bugs_v91b:
            return encounters_v91b.pulsate(state, enemy)
        if state.resilient_v72:
            return _update(state, enemy.slot, block=13)
        return replace(state, boundary=Boundary("vital spark reapplies skill afflictions"))
    if state.resilient_v72:
        return _resilient_non_attack_move(state, enemy, kinds)
    return replace(state, boundary=Boundary(f"enemy intent/{enemy.name}/{'+'.join(sorted(kinds))}"))


def _resilient_non_attack_move(state, enemy, kinds):
    if "Buff" in kinds:
        state = _strength(state, enemy, 2)
    if "Defend" in kinds:
        cur = state.enemies[enemy.slot]
        state = _update(state, enemy.slot, block=cur.block + 10)
    if "Debuff" in kinds or "DebuffStrong" in kinds or "CardDebuff" in kinds:
        state = player_debuff(state, "WEAK", 1)
    if "StatusCard" in kinds:
        state = add_cards(state, "discard", DAZED, 2)
    if "Heal" in kinds:
        cur = state.enemies[enemy.slot]
        state = _update(state, enemy.slot, hp=min(cur.max_hp, cur.hp + 15))
    return state


def _update(state, slot, **changes):
    return replace(state, enemies=tuple(replace(e, **changes) if e.slot == slot else e for e in state.enemies))
