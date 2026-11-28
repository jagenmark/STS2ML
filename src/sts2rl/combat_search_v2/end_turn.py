"""Current round resolution up to the next public reveal."""
from dataclasses import replace
from . import encounters_v91, encounters_v91b, late_encounters

from .encounters import STRANGLER, STUN, after_damage, after_move, before_move, encounter_reason
from ._kernels import with_state
from .state import Boundary, Card, HAND_CAP, add_power, power, set_power
from .transitions import boundary, lose_hp, outside_hand, unpowered_block

_HAND_DAMAGE = {"BURN": 2, "WITHER": 3, "INFECTION": 3, "TOXIC": 5, "BECKON": 6}


def _lethal(state):
    if any(r.name == "LIZARD_TAIL" and not r.used for r in state.relics):
        return boundary(with_state(state, outcome=""), "automatic lizard tail")
    if any(p.name == "FAIRY_IN_A_BOTTLE" for p in state.potions):
        return boundary(with_state(state, outcome=""), "automatic fairy potion")
    return with_state(state, outcome="dead")


def _player_damage(state, hp, block, powers, amount, *, bypass=False):
    rod = (state.late or state.resilient_v72) and any(r.name == "TUNGSTEN_ROD" and not r.used for r in state.relics)
    return lose_hp(hp, block, powers, amount, bypass=bypass, reduction=int(rod))


def _hurt(state, amount, *, bypass=False):
    hp, block, powers = _player_damage(state, state.hp, state.block, state.powers, amount, bypass=bypass)
    if state.remnant_floor is not None:
        hp = max(hp, state.remnant_floor)
    if hp < state.hp and _puzzle(state):
        if not state.resilient_v72:
            return boundary(state, "centennial puzzle draw")
    state = with_state(state, hp=hp, block=block, powers=powers)
    return state if hp else _lethal(state)


def _puzzle(state):
    if state.kaiser_v63 and state.puzzle_triggered:
        return False
    return any(r.name == "CENTENNIAL_PUZZLE" and not r.used for r in state.relics)


def _hand_end(state):
    hand = state.hand
    if (not state.resilient_v72 and state.v61_rules and any(e.name == "AEONGLASS" for e in state.enemies)
            and any(c.variant.name == "WITHER" for c in hand)):
        # Increasing Intensity changes Wither's damage independently of its
        # ordinary upgrade level. The projected variant cannot distinguish it.
        return boundary(state, "aeonglass wither damage level")
    if state.card_fidelity_v91b and any(
        r.name == "STONE_CALENDAR" and not r.used and (r.status == "Active" or r.counter == 7)
        for r in state.relics
    ):
        return boundary(state, "stone calendar damage")
    if state.late:
        if not state.resilient_v72 and any(r.name == "STONE_CALENDAR" and r.counter == 7 for r in state.relics):
            return boundary(state, "stone calendar damage")
        if any("Ethereal" in c.variant.keywords for c in hand):
            if not state.resilient_v72 and any(r.name == "FORGOTTEN_SOUL" for r in state.relics) and (
                    any(c.variant.name in _HAND_DAMAGE for c in hand) or power(state.powers, "CONSTRICT")):
                return boundary(state, "forgotten soul end turn ordering")
            state = late_encounters.on_exhaust(state, sum("Ethereal" in c.variant.keywords for c in hand))
            if state.boundary or state.outcome:
                return state
    if not state.resilient_v72 and not state.block and any(r.name == "ORICHALCUM" and not r.used for r in state.relics) and any(
        r.name in ("RIPPLE_BASIN", "CLOAK_CLASP") and not r.used
        and (r.status == "Active" if r.name == "RIPPLE_BASIN" else bool(hand)) for r in state.relics
    ):
        return boundary(state, "simultaneous end-turn relic block")
    if not state.resilient_v72 and power(state.powers, "PLATING") and (any(c.variant.name in _HAND_DAMAGE for c in hand)
                                           or any(r.name == "PARRYING_SHIELD" for r in state.relics)):
        return boundary(state, "plating and hand or shield ordering")
    if not state.resilient_v72 and any(r.name == "JOSS_PAPER" for r in state.relics) and any("Ethereal" in c.variant.keywords for c in hand):
        return boundary(state, "joss paper ethereal exhaust")
    for relic in state.relics:
        if relic.used:
            continue
        if relic.name == "CLOAK_CLASP":
            state = with_state(state, block=state.block + unpowered_block(state, power(relic.stats, "block") * len(hand)))
        if relic.name == "ORICHALCUM" and not state.block:
            state = with_state(state, block=unpowered_block(state, power(relic.stats, "block")))
        if relic.name == "RIPPLE_BASIN" and relic.status == "Active":
            state = with_state(state, block=state.block + unpowered_block(state, power(relic.stats, "block")))
    for relic in state.relics:
        if relic.name != "PARRYING_SHIELD" or relic.used or state.block < power(relic.stats, "block"):
            continue
        living = [e for e in state.enemies if e.hp > 0]
        if (not state.late or len(living) != 1 or living[0].hp <= power(relic.stats, "damage")
                or any(c.variant.name in _HAND_DAMAGE or c.variant.name == "DECAY" for c in hand)
                or power(state.powers, "CONSTRICT") or power(state.powers, "DISINTEGRATION")):
            if not state.resilient_v72:
                return boundary(state, "parrying shield target")
            if not living:
                continue
            target_e = min(living, key=lambda e: (e.hp, e.slot))
            from .transitions import _damage
            state = _damage(state, target_e.slot, power(relic.stats, "damage"))
            if state.boundary or state.outcome:
                return state
            continue
        from .transitions import _damage
        state = _damage(state, living[0].slot, power(relic.stats, "damage"))
        if state.boundary or state.outcome:
            return state
    if amount := power(state.powers, "DISINTEGRATION"):
        if not state.resilient_v72 and (power(state.powers, "PLATING") or power(state.powers, "REGEN") or any(c.variant.name in _HAND_DAMAGE for c in hand)):
            return boundary(state, "disintegration ordering")
        state = _hurt(state, amount)
        if state.outcome or state.boundary:
            return state
    if regen := power(state.powers, "REGEN"):
        if not state.resilient_v72 and state.remnant_floor is not None:
            return boundary(state, "remnant heal ordering")
        if not state.resilient_v72 and (any(c.variant.name in _HAND_DAMAGE for c in hand) or power(state.powers, "CONSTRICT")):
            return boundary(state, "regen and hand damage ordering")
        state = with_state(state, hp=min(state.max_hp, state.hp + regen), powers=add_power(state.powers, "REGEN", -1))
    if not state.silent_cards_v66 and not state.resilient_v72 and power(state.powers, "PHANTOM_BLADES") and any(c.variant.name == "SHIV" for c in hand):
        return boundary(state, "phantom blades retained shiv")
    constrict = power(state.powers, "CONSTRICT")
    if constrict and any(e.name == STRANGLER and e.hp > 0 for e in state.enemies):
        if not state.resilient_v72 and power(state.powers, "PLATING"):
            return boundary(state, "plating and constrict ordering")
        state = _hurt(state, constrict)
        if state.outcome or state.boundary:
            return state
    remaining = []
    status_keep = []
    discard = list(state.discard)
    exhaust = list(state.exhaust)
    retain = power(state.powers, "WELL_LAID_PLANS") or ((state.late or state.silent_cards_v66 or state.resilient_v72) and
             (power(state.powers, "RETAIN_HAND") or any(r.name == "RUNIC_PYRAMID" for r in state.relics)))
    for c in hand:
        v = c.variant
        if state.resilient_v72 and v.name == "WITHER":
            amount = power(v.stats, "damage") or _HAND_DAMAGE["WITHER"]
        else:
            amount = 2 if (state.late or state.resilient_v72) and v.name == "DECAY" else _HAND_DAMAGE.get(v.name, 0)
        if amount:
            state = _hurt(state, amount, bypass=v.name == "BECKON")
            if state.outcome or state.boundary:
                return state
        if "Ethereal" in v.keywords:
            exhaust.append(outside_hand(v, keep_turn_flags=state.silent_cards_v67))
        elif retain or "Retain" in v.keywords or "retain_this_turn" in v.flags:
            if state.combat_bugs_v91b and v.bullet_time_free:
                c = replace(c, variant=replace(v, cost=v.free_skill_cost, free_skill_cost=-1,
                                               bullet_time_free=False))
            (status_keep if amount else remaining).append(c)
        else:
            discard.append(outside_hand(v, keep_turn_flags=state.silent_cards_v67))
    powers = _tick(state.powers, ("RETAIN_HAND",)) if (state.late or state.silent_cards_v66 or state.resilient_v72) else state.powers
    if state.silent_cards_v66:
        powers = set_power(set_power(set_power(powers, "SHADOWMELD", 0), "CORROSIVE_WAVE", 0), "NO_DRAW", 0)
        powers = _tick(powers, ("DOUBLE_DAMAGE",))
    if ritual := power(powers, "RITUAL"):
        powers = add_power(powers, "STRENGTH", ritual)
    if (state.late or state.resilient_v72) and (flex := power(powers, "FLEX_POTION")):
        powers = add_power(set_power(powers, "FLEX_POTION", 0), "STRENGTH", -flex)
    for name in ("SPEED_POTION", "ANTICIPATE"):
        if temporary := power(powers, name):
            powers = add_power(set_power(powers, name, 0), "DEXTERITY", -temporary)
    if state.silent_cards_v67:
        # PlayerCombatState.EndOfTurnCleanup clears temporary flags across all piles.
        def clean(v):
            if not v.flags:
                return v
            flags = tuple(f for f in v.flags if f != "exhaust_on_next_play" and
                          (f != "retain_this_turn" or "Retain" in v.keywords) and
                          (f != "sly_this_turn" or "Sly" in v.keywords))
            return replace(v, flags=flags) if flags != v.flags else v

        remaining = [replace(c, variant=clean(c.variant)) if c.variant.flags else c for c in remaining]
        status_keep = [replace(c, variant=clean(c.variant)) if c.variant.flags else c for c in status_keep]
        discard = [clean(v) for v in discard]
        exhaust = [clean(v) for v in exhaust]
        if any(v.flags for v in state.draw):
            state = with_state(state, draw=tuple(sorted(clean(v) for v in state.draw)))
    # End-of-turn status actions move retained cards after the ordinary hand.
    return with_state(state, hand=(*remaining, *status_keep),
                   discard=tuple(sorted(discard)), exhaust=tuple(sorted(exhaust)),
                   powers=powers, block=state.block + unpowered_block(state, power(powers, "PLATING")))


def _enemy_start(state):
    crab = state.late and any(e.name in ("CRUSHER", "ROCKET") for e in state.enemies)
    if crab:
        state = with_state(state, enemies=tuple(replace(e, block=0) if e.block else e for e in state.enemies))
    for slot in range(len(state.enemies)):
        enemy = state.enemies[slot]
        if enemy.hp <= 0:
            continue
        poison = power(enemy.powers, "POISON")
        if not poison and not enemy.block:
            continue
        carried = enemy.block if crab or power(enemy.powers, "BURROWED") else 0
        for _ in range(1 + min(max(0, poison - 1), power(state.powers, "ACCELERANT"))):
            enemy = state.enemies[slot]
            poison = power(enemy.powers, "POISON")
            hp, block, powers = lose_hp(enemy.hp, carried, enemy.powers, poison, bypass=True)
            if state.encounters_complete_v91:
                hp = encounters_v91.limit_hp_loss(enemy, hp)
            if poison:
                powers = add_power(powers, "POISON", -1)
            updated = replace(enemy, hp=hp, block=block, powers=powers)
            state = with_state(state, enemies=(*state.enemies[:slot], updated, *state.enemies[slot + 1:]))
            if hp < enemy.hp:
                state = after_damage(state, enemy, updated)
                if state.outcome or state.boundary:
                    return state
    return state


def attack_amount(state, enemy, intent):
    if state.encounters_complete_v91 and enemy.name in encounters_v91.PROFILES and state.outcome != "completed":
        return encounters_v91.current_damage(state, enemy, intent)
    # An unchanged rounded preview is exact. When the modifier changes,
    # require every base value compatible with the rounded preview to agree.
    after_weak = power(enemy.powers, "WEAK") > 0
    weak = 12 if (enemy.preview_weak or after_weak) and any(
        r.name == "PAPER_KRANE" and not r.used for r in state.relics) else 15
    before = (weak if enemy.preview_weak else 20) * (3 if state.preview_vulnerable else 2)
    after = (weak if after_weak else 20) * (
        3 if power(state.powers, "VULNERABLE") else 2)
    scale = 40
    if state.late and power(state.powers, "SURROUNDED"):
        before *= 3 if enemy.slot != state.preview_facing else 2
        after *= 3 if enemy.slot != state.facing else 2
        scale *= 2
    delta = power(enemy.powers, "STRENGTH") - enemy.preview_strength + enemy.attack_delta
    shown = intent.damage
    intangible = power(state.powers, "INTANGIBLE") > 0
    if state.kaiser_v63 and (delta or before != after or state.preview_intangible):
        # All A10 attack bases in the pinned Crusher and Rocket move graphs.
        # A rounded preview can alias several moves (especially under Intangible).
        # Accept only a unanimous post-change amount among compatible bases.
        bases = (4, 14) if enemy.name == "CRUSHER" and intent.hits == 1 else (
            (7,) if enemy.name == "CRUSHER" and intent.hits == 2 else
            (4, 20, 35) if enemy.name == "ROCKET" and intent.hits == 1 else ())
        amounts = set()
        for base in bases:
            raw = base + enemy.preview_strength
            old = max(0, raw) * before // scale
            if (min(old, 1) if state.preview_intangible else old) == shown:
                changed = max(0, raw + delta) * after // scale
                amounts.add(min(changed, 1) if intangible else changed)
        if len(amounts) == 1:
            return amounts.pop()
    if state.preview_intangible and shown == 1:
        minimum = (scale + before - 1) // before
        if intangible and max(0, minimum + delta) * after // scale >= 1:
            return 1
        return 1 if state.resilient_v72 and intangible else (max(1, shown + delta) if state.resilient_v72 else None)
    if delta == 0 and before == after and not intangible:
        return shown
    if shown == 0 and delta > 0:
        return max(0, delta) * after // scale if state.resilient_v72 else None
    minimum = (scale * shown + before - 1) // before
    maximum = (scale * (shown + 1) - 1) // before
    lo = max(0, minimum + delta) * after // scale
    hi = max(0, maximum + delta) * after // scale
    if intangible:
        lo, hi = min(lo, 1), min(hi, 1)
    return lo if lo == hi else (hi if state.resilient_v72 else None)


def _enemy_actions(state, acting_slots):
    slots = range(acting_slots)
    if state.combat_bugs_v91b and any(e.name in encounters_v91b.SEGMENTS for e in state.enemies):
        slots = sorted(slots, key=lambda slot: encounters_v91b.SEGMENTS.index(state.enemies[slot].name)
                       if state.enemies[slot].name in encounters_v91b.SEGMENTS else len(encounters_v91b.SEGMENTS))
    for slot in slots:
        enemy = state.enemies[slot]
        if enemy.hp <= 0:
            if state.combat_bugs_v91b:
                state = encounters_v91b.resolve_knockout(state, enemy)
            continue
        state = before_move(state, enemy)
        if state.outcome:
            return _lethal(state) if state.outcome == "dead" else state
        enemy = state.enemies[slot]
        modeled_v91 = state.encounters_complete_v91 and enemy.name in encounters_v91.PROFILES
        if not enemy.intents and not (modeled_v91 and enemy.name in encounters_v91.DUMMIES):
            return boundary(state, "missing enemy intent")
        hp, block, powers = state.hp, state.block, state.powers
        prior_powers = enemy.powers
        fully_blocked = False
        thorns = power(powers, "THORNS")
        unblocked_hits = 0
        for intent in enemy.intents:
            if intent.damage is None:
                if "Attack" in intent.kind or intent.kind == "DeathBlow":
                    return boundary(state, "missing attack damage")
                continue
            amount = attack_amount(state, enemy, intent)
            if amount is None or not 1 <= intent.hits <= 25:
                return boundary(state, "ambiguous attack preview")
            fully_blocked = amount > 0 and block >= amount * intent.hits
            for _ in range(intent.hits):
                before = hp
                hp, block, powers = _player_damage(state, hp, block, powers, amount)
                if state.remnant_floor is not None:
                    hp = max(hp, state.remnant_floor)
                if modeled_v91 and hp < before:
                    unblocked_hits += 1
                if state.late and hp < before and (cut := power(enemy.powers, "PAPER_CUTS")):
                    if state.max_hp <= cut:
                        return boundary(state, "paper cuts lethal max HP")
                    state = replace(state, max_hp=state.max_hp - cut)
                    hp = min(hp, state.max_hp)
                if (state.late or state.combat_bugs_v91b) and hp < before and (stabs := power(enemy.powers, "PAINFUL_STABS")):
                    from .encounters import WOUND, add_cards
                    state = add_cards(state, "discard", WOUND, stabs)
                if hp < before and _puzzle(state) and not state.resilient_v72:
                    return boundary(state, "centennial puzzle draw")
                if not hp:
                    return _lethal(with_state(state, hp=0, block=block, powers=powers))
                if thorns:
                    from .transitions import _damage

                    if not state.resilient_v72 and state.enemies[slot].hp <= thorns:
                        return boundary(state, "lethal player thorns")
                    if modeled_v91:
                        state = with_state(state, hp=hp, block=block, powers=powers)
                    state = _damage(state, slot, thorns)
                    if state.boundary or state.outcome:
                        return state
                    updated = state.enemies[slot]
                    if not state.resilient_v72 and updated.intents != enemy.intents:
                        if not (modeled_v91 and enemy.name == "TERROR_EEL" and updated.intents == STUN):
                            return boundary(state, "player thorns changed enemy move")
                    if updated.hp <= 0:
                        break
            if modeled_v91 and state.enemies[slot].hp > 0:
                state = encounters_v91.after_enemy_attack(state, enemy, unblocked_hits)
        if (hp, block, powers) != (state.hp, state.block, state.powers):
            state = with_state(state, hp=hp, block=block, powers=powers)
        if state.enemies[slot].hp <= 0:
            continue
        state = after_move(state, enemy if modeled_v91 else state.enemies[slot])
        if state.boundary or state.prompt or (modeled_v91 and state.outcome):
            return state
        enemy = state.enemies[slot]
        if (state.late or state.resilient_v72) and (demise := power(enemy.powers, "DEMISE")):
            if not state.resilient_v72 and (demise >= enemy.hp or power(enemy.powers, "INTANGIBLE")):
                return boundary(state, "demise lethal or intangible")
            dmg_d = min(1, demise) if power(enemy.powers, "INTANGIBLE") else demise
            updated = replace(enemy, hp=max(0, enemy.hp - dmg_d))
            if modeled_v91:
                updated = replace(updated, hp=encounters_v91.limit_hp_loss(enemy, updated.hp))
            state = with_state(state, enemies=(*state.enemies[:slot], updated, *state.enemies[slot + 1:]))
            state = after_damage(state, enemy, updated)
            if state.boundary or state.outcome:
                return state
            enemy = state.enemies[slot]
        powers = _tick(enemy.powers, (name for name in ("WEAK", "VULNERABLE", "INTANGIBLE")
                                      if power(prior_powers, name)))
        if state.combat_bugs_v91b and enemy.name == encounters_v91b.SUBJECT and power(powers, "NEMESIS"):
            powers = set_power(powers, "INTANGIBLE", 0 if power(prior_powers, "INTANGIBLE") else 1)
        if state.silent_cards_v66:
            powers = end_enemy_card_powers(powers)
        intents = STUN if fully_blocked and power(powers, "IMBALANCED") else enemy.intents
        if powers != enemy.powers or enemy.attack_delta or intents != enemy.intents:
            state = with_state(state, enemies=(*state.enemies[:slot], replace(enemy, powers=powers, attack_delta=0,
                                                                          intents=intents),
                                           *state.enemies[slot + 1:]))
    return state


def end_enemy_card_powers(powers):
    powers = set_power(powers, "STRANGLE", 0)
    if loss := power(powers, "PIERCING_WAIL"):
        powers = add_power(set_power(powers, "PIERCING_WAIL", 0), "STRENGTH", loss)
    return powers


def _tick(powers, durations):
    for name in durations:
        if power(powers, name) > 0:
            powers = add_power(powers, name, -1)
    return powers


def _start_player(state, prior_powers):
    durations = ("WEAK", "VULNERABLE", "FRAIL", "INTANGIBLE", "BLUR")
    powers = _tick(state.powers, (name for name in durations if power(prior_powers, name)))
    bonus_draw = power(powers, "DRAW_CARDS_NEXT_TURN")
    for name in ("BURST", "DUPLICATION", "NO_DRAW", "TAINTED", "DRAW_CARDS_NEXT_TURN"):
        powers = set_power(powers, name, 0)
    mittens = state.late and any(r.name == "TOASTY_MITTENS" for r in state.relics)
    if not state.resilient_v72 and mittens and state.v61_rules and (
        any(power(state.powers, name) for name in ("CLARITY", "DRAW_CARDS_NEXT_TURN", "BLUR"))
        or any(r.name == "HAPPY_FLOWER" or (r.name == "LETTER_OPENER" and r.counter) for r in state.relics)
    ):
        return boundary(state, "toasty mittens delayed start triggers")
    if not mittens:
        powers = _tick(powers, ("PLATING",))
    max_energy = state.max_energy
    energy = max_energy + power(powers, "ENERGY_NEXT_TURN")
    if state.late or state.silent_cards_v66 or state.resilient_v72:
        bonus_draw -= power(powers, "MIND_ROT")
        if prep := power(powers, "PREP_TIME"):
            powers = add_power(powers, "VIGOR", prep)
        if power(powers, "CHAINS_OF_BINDING"):
            state = replace(state, hand=tuple(replace(c, variant=late_encounters.unbind(c.variant)) for c in state.hand),
                            **{z: tuple(sorted(late_encounters.unbind(v) for v in getattr(state, z)))
                               for z in ("draw", "discard", "exhaust")})
        if blades := power(powers, "INFINITE_BLADES"):
            from .transitions import _shiv
            if not state.silent_cards_v66 and not state.resilient_v72 and (power(powers, "PHANTOM_BLADES") or len(state.hand) + blades + 5 >= HAND_CAP):
                return boundary(state, "infinite blades hand ordering")
            state = _shiv(state, blades)
    powers = set_power(powers, "ENERGY_NEXT_TURN", 0)
    additional_public_energy = 0
    if power(powers, "CLARITY"):
        powers = add_power(powers, "CLARITY", -1)
        bonus_draw += 1
    if power(powers, "RADIANCE"):
        powers = add_power(powers, "RADIANCE", -1)
        energy += 1
        additional_public_energy += 1
    if state.resilient_v72 and not state.combat_bugs_v91b and any(
        e.name == "TEST_SUBJECT" and e.hp == 0 and power(e.powers, "ADAPTABLE") for e in state.enemies
    ):
        # Revive TEST_SUBJECT into its verified next phase at next player-turn start
        # (Phase 1 111 -> Phase 2 212 ADAPTABLE+PAINFUL_STABS; Phase 2 212 -> Phase 3 313 INTANGIBLE+NEMESIS).
        revived = []
        for e in state.enemies:
            if e.name == "TEST_SUBJECT" and e.hp == 0 and power(e.powers, "ADAPTABLE"):
                if e.max_hp <= 150:
                    nxt_hp, nxt_powers = 212, (("ADAPTABLE", 1), ("PAINFUL_STABS", 1))
                else:
                    nxt_hp, nxt_powers = 313, (("INTANGIBLE", 1), ("NEMESIS", 1))
                revived.append(
                    replace(e, hp=nxt_hp, max_hp=nxt_hp, block=0, powers=nxt_powers, intents=(), preview_strength=0, preview_weak=False)
                )
            else:
                revived.append(e)
        state = with_state(state, enemies=tuple(revived))
    relics = []
    for relic in state.relics:
        if (state.late or state.resilient_v72) and not relic.used:
            if relic.name == "BREAD" and state.round == 1:
                max_energy += 1
                energy += 1
            if relic.name == "ICE_CREAM":
                energy += state.energy
                additional_public_energy += state.energy
            if relic.name in ("FIDDLE", "SNECKO_EYE"):
                bonus_draw += power(relic.stats, "cards")
            if relic.name in ("SHURIKEN", "KUNAI"):
                relic = replace(relic, counter=0, status="Normal")
            if relic.name == "STONE_CALENDAR":
                if relic.counter is None or relic.counter >= 6:
                    if not state.resilient_v72:
                        return boundary(state, "stone calendar activation")
                else:
                    relic = replace(relic, counter=relic.counter + 1)
            if relic.name in ("MR_STRUGGLES", "MERCURY_HOURGLASS"):
                from .transitions import _damage

                dmg = state.round + 1 if relic.name == "MR_STRUGGLES" else power(relic.stats, "damage")
                for enemy in state.enemies:
                    if enemy.hp <= 0:
                        continue
                    if not state.resilient_v72 and (enemy.hp <= dmg or power(enemy.powers, "ASLEEP")):
                        return boundary(state, "start turn damage death or wake")
                    state = _damage(state, enemy.slot, dmg)
                    if state.boundary or state.outcome:
                        return state
        if relic.name in ("HAPPY_FLOWER", "PENDULUM") and relic.counter is not None and not relic.used:
            threshold = power(relic.stats, "turns")
            if threshold <= 0:
                if not state.resilient_v72:
                    return boundary(state, "happy flower counter")
                relics.append(relic)
                continue
            counter = (relic.counter + 1) % threshold
            if not counter:
                energy += power(relic.stats, "energy")
                bonus_draw += power(relic.stats, "cards")
            relic = replace(relic, counter=counter, status="Active" if counter == threshold - 1 else "Normal")
        if not relic.used:
            if relic.name == "SEAL_OF_GOLD":
                if state.seal_gold < 3:
                    if not state.resilient_v72:
                        return boundary(state, "seal of gold insufficient funds")
                else:
                    state = replace(state, seal_gold=state.seal_gold - 3)
                    energy += power(relic.stats, "energy")
                    additional_public_energy += power(relic.stats, "energy")
            if relic.name == "CHANDELIER" and state.round == 2:
                energy += power(relic.stats, "energy")
                additional_public_energy += power(relic.stats, "energy")
            if relic.name == "POCKETWATCH":
                if ((relic.counter or 0) <= 3 if state.silent_cards_v67 else relic.status == "Active"):
                    bonus_draw += power(relic.stats, "cards")
                relic = replace(relic, counter=0, status="Active")
            if relic.name == "VELVET_CHOKER":
                relic = replace(relic, counter=0, status="Normal")
            if relic.name == "ART_OF_WAR":
                if relic.status == "Active":
                    energy += power(relic.stats, "energy")
                    additional_public_energy += power(relic.stats, "energy")
                relic = replace(relic, status="Active")
            if relic.name == "RIPPLE_BASIN":
                relic = replace(relic, status="Active")
            if (relic.name in ("KUSARIGAMA", "LETTER_OPENER", "ORNAMENTAL_FAN")
                    and not (state.melted_fan and relic.name == "ORNAMENTAL_FAN")):
                relic = replace(relic, counter=0, status="Normal")
            if relic.name == "SPARKLING_ROUGE" and state.round == 2:
                powers = add_power(powers, "STRENGTH", power(relic.stats, "strengthpower"))
                powers = add_power(powers, "DEXTERITY", power(relic.stats, "dexteritypower"))
            if relic.name == "PAELS_BLOOD" or (relic.name == "RING_OF_THE_DRAKE"
                                               and state.round < power(relic.stats, "turns")):
                bonus_draw += power(relic.stats, "cards")
            if ((relic.name == "PAELS_TEARS" and state.energy > 0)
                    or (relic.name == "CANDELABRA" and state.round == 1)):
                energy += power(relic.stats, "energy")
            if relic.name == "PAELS_FLESH":
                if state.round == 1:
                    relic = replace(relic, counter=2)
                elif state.round == 2:
                    buff = power(relic.stats, "energy")
                    max_energy += buff
                    energy += buff
                    relic = replace(relic, counter=None, status="Active")
        relics.append(relic)
    if state.late and (rampart := sum(power(e.powers, "RAMPART") for e in state.enemies if e.hp > 0)):
        state = with_state(state, enemies=tuple(replace(e, block=e.block + rampart) if e.name == "TURRET_OPERATOR"
                                            else e for e in state.enemies))
    block = state.block if power(state.powers, "BLUR") else 0
    if (state.late or state.resilient_v72) and not block:
        block = min(state.block, sum(power(r.stats, "block") for r in state.relics if r.name == "STURDY_CLAMP"))
    if state.round == 1:
        block += sum(power(r.stats, "block") for r in state.relics if r.name == "HORN_CLEAT" and not r.used)
    if state.round == 2:
        block += sum(power(r.stats, "block") for r in state.relics if r.name == "CAPTAINS_WHEEL" and not r.used)
    if state.silent_cards_v66:
        block += power(powers, "BLOCK_NEXT_TURN")
        powers = set_power(powers, "BLOCK_NEXT_TURN", 0)
        if steps := power(powers, "SHADOW_STEP"):
            powers = add_power(set_power(powers, "SHADOW_STEP", 0), "DOUBLE_DAMAGE", steps)
    hp = state.hp
    if poison := power(powers, "POISON"):
        if not state.resilient_v72 and state.remnant_floor is not None:
            return boundary(state, "remnant start turn poison")
        hp, block, powers = _player_damage(state, hp, block, powers, poison, bypass=True)
        if hp < state.hp and _puzzle(state) and not state.resilient_v72:
            return boundary(state, "centennial puzzle draw")
        powers = add_power(powers, "POISON", -1)
    if not hp:
        return _lethal(with_state(state, hp=hp, block=block, powers=powers))
    reveal = None
    outcome = "completed"
    if state.silent_cards_v66:
        bonus_draw += power(powers, "TOOLS_OF_THE_TRADE")
        if not state.resilient_v72 and power(powers, "TOOLS_OF_THE_TRADE") and (mittens or
                (len(state.hand) + min(5 + bonus_draw, len(state.draw) + len(state.discard)) <=
                 power(powers, "TOOLS_OF_THE_TRADE") and any("Sly" in v.keywords for v in
                 (*state.draw, *state.discard, *(c.variant for c in state.hand))))):
            return boundary(state, "tools automatic discard ordering")
    if state.silent_cards_v67 and state.nightmare_card and (copies := power(powers, "NIGHTMARE")):
        if not state.resilient_v72 and (len(state.hand) + copies > HAND_CAP or power(powers, "INFINITE_BLADES")):
            return boundary(state, "nightmare generated hand ordering")
        add_n = min(copies, max(0, HAND_CAP - len(state.hand)))
        generated = tuple(Card(state.next_slot + i, state.nightmare_card) for i in range(add_n))
        state = replace(state, hand=(*state.hand, *generated), next_slot=state.next_slot + add_n)
        powers = set_power(powers, "NIGHTMARE", 0)
    for name in (("NIGHTMARE",) if state.silent_cards_v66 else ("NIGHTMARE", "TOOLS_OF_THE_TRADE")):
        if hp and power(powers, name) and not state.resilient_v72:
            reveal, outcome = Boundary(f"start/{name}"), ""
            break
    if outcome == "completed":
        count = max(0, min(5 + bonus_draw, HAND_CAP - len(state.hand), len(state.draw) + len(state.discard)))
        if not state.resilient_v72 and state.late and count and power(powers, "CONFUSED") and any(
                v.name == "FRANTIC_ESCAPE" for v in (*state.draw, *state.discard)):
            return boundary(state, "confused escape cost on reveal")
        if not state.resilient_v72 and state.late and any(r.name == "TOASTY_MITTENS" for r in state.relics) and (
                len(state.hand) + count < 2 or power(powers, "INFINITE_BLADES") or power(powers, "NOXIOUS_FUMES")
                or any(r.name in ("MERCURY_HOURGLASS", "MR_STRUGGLES") for r in state.relics)):
            return boundary(state, "toasty mittens start turn ordering")
        reveal = Boundary("next turn", count, count > len(state.draw))
    tools_prompt = (state.silent_cards_v66 and outcome == "completed" and power(powers, "TOOLS_OF_THE_TRADE")
                    and len(state.hand) + reveal.count > power(powers, "TOOLS_OF_THE_TRADE"))
    if state.silent_cards_v66 and (tools_prompt or mittens):
        # The native snapshot is inside SetupPlayerTurn, before AfterSideTurnStart.
        # Pocketwatch resets its counter before the draw but refreshes its status later.
        for i, relic in enumerate(relics):
            if relic.name == "POCKETWATCH":
                relics[i] = replace(relic, status=state.relics[i].status)
        if tools_prompt:
            delayed = ("PREP_TIME", "SHADOW_STEP", "POISON", "BLUR")
            if not state.resilient_v72 and (any(power(state.powers, name) for name in delayed) or any(
                    r.name in ("HAPPY_FLOWER", "CHANDELIER", "CANDELABRA", "PAELS_FLESH", "PENDULUM",
                               "STONE_CALENDAR", "MR_STRUGGLES", "MERCURY_HOURGLASS") for r in state.relics)):
                return boundary(state, "tools start-turn hook ordering")
            for name in ("DRAW_CARDS_NEXT_TURN", "PLATING", "CLARITY"):
                powers = set_power(powers, name, power(state.powers, name))
            for i, relic in enumerate(relics):
                if relic.name == "SEAL_OF_GOLD" and not relic.used:
                    state = replace(state, seal_gold=state.seal_gold + 3)
                    energy -= power(relic.stats, "energy")
                    additional_public_energy -= power(relic.stats, "energy")
                if relic.name == "LETTER_OPENER":
                    relics[i] = state.relics[i]
    if state.silent_cards_v67 and not tools_prompt and not mittens:
        from .silent_cards import wraith_turn_start
        powers = wraith_turn_start(powers)
    if not tools_prompt and (fumes := power(powers, "NOXIOUS_FUMES")):
        from .transitions import _debuff

        for enemy in state.enemies:
            if enemy.hp > 0:
                state = _debuff(state, enemy.slot, "POISON", fumes)
                if state.boundary:
                    return state
    return with_state(state, hp=hp, block=block, powers=powers, energy=energy, max_energy=max_energy,
                   round=state.round + 1, additional_public_energy=additional_public_energy,
                   relics=tuple(relics), boundary=reveal, outcome=outcome, sloth_plays=0 if state.late else -1)


def resolve(state):
    if state.outcome or state.boundary:
        return state
    if state.silent_cards_v66 and any(v.name == "I_AM_INVINCIBLE" for v in state.draw):
        if any(v.name != "I_AM_INVINCIBLE" for v in state.draw):
            return boundary(state, "I Am Invincible on unordered draw pile")
        if len(state.draw) != 1:
            return boundary(state, "I Am Invincible autoplay listener order")
        from .state import Card, Effect, Play
        from .transitions import _drain, _queue
        v, = state.draw
        state = _drain(_queue(with_state(state, draw=(), play=(*state.play, v)),
                              Effect("play", play=Play(Card(-1, v)))))
        if state.outcome or state.boundary:
            return state
    if reason := encounter_reason(state):
        return boundary(state, reason)
    if (state.hallway and not state.combat_bugs_v91b and state.reattach_pending
            and any(e.name.startswith("DECIMILLIPEDE_SEGMENT_") for e in state.enemies)):
        return boundary(state, "segment due to reattach")
    state = _hand_end(state)
    if state.outcome or state.boundary:
        return state
    if state.encounters_complete_v91:
        state = encounters_v91.player_end(state)
    if state.hallway and power(state.powers, "TENDER"):
        powers = add_power(add_power(state.powers, "STRENGTH", state.tender_plays), "DEXTERITY", state.tender_plays)
        state = replace(state, powers=powers, tender_plays=0)
    # Summons created by enemy-side start hooks sit out this enemy turn.
    acting_slots = len(state.enemies) if state.encounters_complete_v91 or state.combat_bugs_v91b else None
    state = _enemy_start(state)
    if state.outcome or state.boundary:
        return state
    prior_powers = state.powers
    prior_enemies = state.enemies
    state = _enemy_actions(state, len(state.enemies) if acting_slots is None else acting_slots)
    if state.outcome or state.boundary or state.prompt:
        return state
    if state.encounters_complete_v91:
        state = encounters_v91.player_start(encounters_v91.reset_enemy_counters(state))
    state = _start_player(state, prior_powers)
    if state.combat_bugs_v91b and any(e.name in encounters_v91b.NEXT_INTENT_ENEMIES for e in state.enemies):
        state = encounters_v91b.refresh_intents(state, prior_enemies)
    return encounters_v91.refresh_intents(state) if state.encounters_complete_v91 else state
