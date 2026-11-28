"""Silent A10 encounter rules for the remaining v0.111.0 monsters."""

from dataclasses import dataclass, replace

from .state import Enemy, Intent, add_power, entry, power, set_power

DUMMIES = {"BATTLE_FRIEND_V1", "BATTLE_FRIEND_V2", "BATTLE_FRIEND_V3"}
SMOG = ("affliction_state", "SMOG", 1)
GREMLINS = ("SNEAKY_GREMLIN", "FAT_GREMLIN")
PLAYER_POWERS = {"SMOGGY"}
ENEMY_POWERS = {"SLOW", "SHRIEK", "VIGOR", "HARDENED_SHELL", "SKITTISH", "SUCK", "SURPRISE",
                "THIEVERY", "HEIST", "BATTLEWORN_DUMMY_TIME_LIMIT"}


@dataclass(frozen=True, slots=True)
class Rule:
    intents: tuple[Intent, ...]
    follow: str = ""
    weight: int = 1


def attack(damage, follow="", *, hits=1, effect="", kind="Attack"):
    return Rule((Intent(kind, damage, hits), *((Intent(effect),) if effect else ())), follow)


def effect(kind, follow="", *, weight=1):
    return Rule((Intent(kind),), follow, weight)


RULES = {
    "BYGONE_EFFIGY": {
        "SLEEP_MOVE": effect("Sleep", "WAKE_MOVE"),
        "WAKE_MOVE": effect("Buff", "SLASHES_MOVE"),
        "SLEEP_MOVE_2": effect("Sleep", "SLASHES_MOVE"),
        "SLASHES_MOVE": attack(15, "SLASHES_MOVE"),
    },
    "TERROR_EEL": {
        "CRASH_MOVE": attack(18, "THRASH_MOVE"),
        "THRASH_MOVE": attack(4, "CRASH_MOVE", hits=3, effect="Buff"),
        "STUN_MOVE": effect("Stun", "TERROR_MOVE"),
        "TERROR_MOVE": effect("Debuff", "CRASH_MOVE"),
    },
    "SKULKING_COLONY": {
        "ZOOM_MOVE": attack(16, "ZOOM_MOVE_2"),
        "ZOOM_MOVE_2": attack(16, "INERTIA_MOVE"),
        "INERTIA_MOVE": attack(11, "PIERCING_STABS_MOVE", effect="Buff"),
        "PIERCING_STABS_MOVE": attack(8, "ZOOM_MOVE", hits=2),
    },
    "SOUL_NEXUS": {
        "SOUL_BURN_MOVE": attack(31),
        "MAELSTROM_MOVE": attack(7, hits=4),
        "DRAIN_LIFE_MOVE": attack(19, effect="DebuffStrong"),
    },
    "PHANTASMAL_GARDENER": {
        "BITE_MOVE": attack(5, "LASH_MOVE"),
        "LASH_MOVE": attack(7, "FLAIL_MOVE"),
        "FLAIL_MOVE": attack(1, "ENLARGE_MOVE", hits=3),
        "ENLARGE_MOVE": effect("Buff", "BITE_MOVE"),
    },
    "FOSSIL_STALKER": {
        "LATCH_MOVE": attack(14),
        "TACKLE_MOVE": attack(11, effect="Debuff"),
        "LASH_MOVE": attack(4, hits=2),
    },
    "GREMLIN_MERC": {
        "GIMME_MOVE": attack(8, "DOUBLE_SMASH_MOVE", hits=2),
        "DOUBLE_SMASH_MOVE": attack(7, "HEHE_MOVE", hits=2, effect="Debuff"),
        "HEHE_MOVE": attack(9, "GIMME_MOVE", effect="Buff"),
    },
    "FAT_GREMLIN": {
        "SPAWNED_MOVE": effect("Stun", "FLEE_MOVE"),
        "FLEE_MOVE": effect("Escape"),
    },
    "SNEAKY_GREMLIN": {
        "SPAWNED_MOVE": effect("Stun", "TACKLE_MOVE"),
        "TACKLE_MOVE": attack(10, "TACKLE_MOVE"),
    },
    "LIVING_FOG": {
        "ADVANCED_GAS_MOVE": attack(9, "BLOAT_MOVE", effect="CardDebuff"),
        "BLOAT_MOVE": attack(6, "SUPER_GAS_BLAST_MOVE", effect="Summon"),
        "SUPER_GAS_BLAST_MOVE": attack(9, "BLOAT_MOVE"),
    },
    "GAS_BOMB": {"EXPLODE_MOVE": attack(9, kind="DeathBlow")},
    "MYSTERIOUS_KNIGHT": {
        "WAR_CHANT": effect("Buff"),
        "FLAIL_MOVE": attack(10, hits=2),
        "RAM_MOVE": attack(17),
    },
    "FAKE_MERCHANT_MONSTER": {
        "SWIPE_MOVE": attack(15),
        "SPEW_COINS_MOVE": attack(2, hits=8),
        "THROW_RELIC_MOVE": attack(10, effect="Debuff"),
        "ENRAGE_MOVE": effect("Buff", weight=3),
    },
    **{name: {"NOTHING_MOVE": Rule((), "NOTHING_MOVE")} for name in DUMMIES},
}
PROFILES = frozenset(RULES)
SPAWN_HP = {"SNEAKY_GREMLIN": (11, 15), "FAT_GREMLIN": (14, 18), "GAS_BOMB": (8, 8)}
STRENGTH_GAIN = {
    ("BYGONE_EFFIGY", "WAKE_MOVE"): 10, ("SKULKING_COLONY", "INERTIA_MOVE"): 4,
    ("PHANTASMAL_GARDENER", "ENLARGE_MOVE"): 3, ("GREMLIN_MERC", "HEHE_MOVE"): 2,
    ("MYSTERIOUS_KNIGHT", "WAR_CHANT"): 3, ("FAKE_MERCHANT_MONSTER", "ENRAGE_MOVE"): 2,
}
DEBUFFS = {
    ("FOSSIL_STALKER", "TACKLE_MOVE"): (("FRAIL", 1),),
    ("GREMLIN_MERC", "DOUBLE_SMASH_MOVE"): (("WEAK", 2),),
    ("LIVING_FOG", "ADVANCED_GAS_MOVE"): (("SMOGGY", 1),),
    ("FAKE_MERCHANT_MONSTER", "THROW_RELIC_MOVE"): (("FRAIL", 1),),
    ("TERROR_EEL", "TERROR_MOVE"): (("VULNERABLE", 99),),
    ("SOUL_NEXUS", "DRAIN_LIFE_MOVE"): (("VULNERABLE", 2), ("WEAK", 2)),
}


def _signature(intents):
    return tuple((i.kind, i.hits) for i in intents)


def _visible_moves(name, signature):
    return tuple(move for move, rule in RULES[name].items() if _signature(rule.intents) == signature)


def project(state, public, view):
    history = view.get("public_combat_history") or public.get("public_combat_history") or ()
    enemies = []
    for enemy in state.enemies:
        if enemy.name not in PROFILES:
            enemies.append(enemy)
            continue
        moves = _visible_moves(enemy.name, _signature(enemy.intents))
        previous = ()
        opening = None
        for turn in history[-2:]:
            row = next((row for row in turn["enemies"]
                        if entry(row["id"]) == enemy.name and row["max_hp"] == enemy.max_hp), None)
            if row is None:
                continue
            if turn["round"] == state.round:
                opening = row
            elif turn["round"] == state.round - 1:
                previous = _visible_moves(enemy.name, tuple(
                    (i["type"], i.get("hits", 1)) for i in row.get("intents") or ()))
        if enemy.name == "SKULKING_COLONY" and len(moves) == 2:
            moves = (moves[(state.round - 1) % 4 == 1],)
        if enemy.name == "BYGONE_EFFIGY" and len(moves) == 2:
            moves = (moves[state.round != 1],)
        if enemy.name == "PHANTASMAL_GARDENER" and len(moves) == 2:
            if len(previous) == 1 and RULES[enemy.name][previous[0]].follow in moves:
                moves = (RULES[enemy.name][previous[0]].follow,)
            else:
                moves = tuple(move for move in moves
                              if attack_damage(state, enemy, RULES[enemy.name][move].intents[0])
                              == enemy.intents[0].damage)
        remaining_shell = max(0, opening["hp"] - enemy.hp) if opening and power(enemy.powers, "HARDENED_SHELL") else 0
        enemies.append(replace(enemy, v91_moves=moves, v91_previous=previous,
                               shell_damage=remaining_shell,
                               skittish_used=bool(enemy.block and power(enemy.powers, "SKITTISH"))))
    greedy = any(e.name in ("GREMLIN_MERC", *GREMLINS) for e in enemies)
    return replace(state, encounters_complete_v91=True, enemies=tuple(enemies),
                   seal_gold=view["player"]["gold"] if greedy else state.seal_gold)


def carry_counters(state, previous):
    """Keep action-local counters when the host's public snapshot omits them."""
    if previous is None or (state.act, state.floor, state.round) != (previous.act, previous.floor, previous.round):
        return state
    prior = {(e.name, e.max_hp): e for e in previous.enemies if e.hp > 0}
    enemies = tuple(replace(e, slow_plays=old.slow_plays,
                            shell_damage=max(e.shell_damage, old.shell_damage),
                            skittish_used=e.skittish_used or old.skittish_used,
                            stolen_gold=old.stolen_gold)
                    if (old := prior.get((e.name, e.max_hp))) else e for e in state.enemies)
    return replace(state, enemies=enemies)


def observe_counters(state, predicted, move, public):
    view = public.get("combat_state", public)
    if view.get("round") != state.round and predicted.round == state.round:
        # A pre-reveal boundary may hide the enemy turn. Gremlin theft is the
        # only encounter counter that persists through such a reveal.
        spent = max(0, state.seal_gold - view.get("player", {}).get("gold", state.seal_gold))
        return replace(state, round=view["round"],
                       enemies=tuple(replace(e, slow_plays=0, skittish_used=False,
                                             stolen_gold=e.stolen_gold + min(spent, power(e.powers, "THIEVERY")))
                                     for e in state.enemies))
    if predicted.boundary and not predicted.outcome and move.kind == "play_card":
        from .late_encounters import untracked_plays

        card = next(c.variant for c in state.hand if c.slot == move.slot)
        enemies = []
        for e in predicted.enemies:
            if power(e.powers, "SLOW") and e.slow_plays == state.enemies[e.slot].slow_plays:
                if public.get("decision") == "combat_play":
                    count = -1 if untracked_plays(state, card) or e.slow_plays < 0 else e.slow_plays + 1
                    e = replace(e, slow_plays=count)
            enemies.append(e)
        predicted = replace(predicted, enemies=tuple(enemies))
    if (predicted.boundary and not predicted.outcome and move.kind == "use_potion"
            and any(p.slot == move.slot and p.name == "DISTILLED_CHAOS" for p in state.potions)):
        # The public pile is unordered and the native host does not export
        # Slow's display counter. Autoplay can cross draws or skip a card.
        predicted = replace(predicted, enemies=tuple(replace(e, slow_plays=-1)
                                                   if power(e.powers, "SLOW") else e for e in predicted.enemies))
    if view.get("round") == predicted.round:
        blocked = {(entry(e["id"]), e["max_hp"]) for e in view.get("enemies") or () if e.get("block")}
        return replace(predicted, enemies=tuple(replace(e, skittish_used=True)
                                               if (e.name, e.max_hp) in blocked and power(e.powers, "SKITTISH")
                                               else e for e in predicted.enemies))
    return predicted


def attack_damage(state, enemy, intent):
    weak = 20
    if power(enemy.powers, "WEAK"):
        weak = 12 if any(r.name == "PAPER_KRANE" and not r.used for r in state.relics) else 15
    vulnerable = 3 if power(state.powers, "VULNERABLE") else 2
    additive = power(enemy.powers, "STRENGTH") + power(enemy.powers, "VIGOR") + enemy.attack_delta
    amount = max(0, intent.damage + additive) * weak * vulnerable // 40
    return min(amount, 1) if power(state.powers, "INTANGIBLE") else amount


def current_damage(state, enemy, intent):
    for i, shown in enumerate(enemy.intents):
        if shown == intent:
            break
    else:
        return None
    amounts = {attack_damage(state, enemy, RULES[enemy.name][move].intents[i])
               for move in enemy.v91_moves}
    return amounts.pop() if len(amounts) == 1 else None


def expected_board(predicted, actual, expected):
    living = tuple(e for e in predicted.enemies if e.hp > 0)
    observed = tuple(e for e in actual.enemies if e.hp > 0)
    if len(living) != len(observed):
        return expected
    accepted = []
    for enemy, native, row in zip(living, observed, expected):
        if (enemy.spawn_hp_min and enemy.name == native.name and native.hp == native.max_hp
                and enemy.spawn_hp_min <= native.max_hp <= enemy.max_hp):
            row = (row[0], native.hp, native.max_hp, *row[3:])
        accepted.append(row)
    return tuple(accepted)


def next_intents(state, enemy):
    for move in enemy.v91_moves:
        rule = RULES[enemy.name][move]
        yield rule.weight, tuple(replace(i, damage=attack_damage(state, enemy, i)) if i.damage is not None else i
                                 for i in rule.intents)


def same_moves(predicted, actual):
    living = (e for e in predicted.enemies if e.hp > 0)
    observed = (e for e in actual.enemies if e.hp > 0)
    for enemy, native in zip(living, observed):
        if enemy.name not in PROFILES:
            continue
        if not any(intents == native.intents for _, intents in next_intents(predicted, enemy)):
            return False
    return True


def after_damage(state, before, enemy):
    from .encounters import STUN, _update

    if enemy.hp >= before.hp:
        return state
    if (threshold := power(enemy.powers, "SHRIEK")) and enemy.hp <= threshold:
        return _update(state, enemy.slot, powers=set_power(enemy.powers, "SHRIEK", 0),
                       intents=STUN, v91_moves=("STUN_MOVE",))
    if power(enemy.powers, "HARDENED_SHELL"):
        return _update(state, enemy.slot, shell_damage=before.shell_damage + before.hp - enemy.hp)
    return state


def limit_hp_loss(enemy, hp):
    if shell := power(enemy.powers, "HARDENED_SHELL"):
        return max(hp, enemy.hp - max(0, shell - enemy.shell_damage))
    return hp


def after_card_attack(state, first_hits):
    from .encounters import _update

    for slot, damaged in first_hits.items():
        enemy = state.enemies[slot]
        if damaged and enemy.hp > 0 and not enemy.skittish_used and (block := power(enemy.powers, "SKITTISH")):
            state = _update(state, slot, block=enemy.block + block, skittish_used=True)
    return state


def _modify_smog(state, transform):
    zones = {zone: tuple(sorted(transform(v) for v in getattr(state, zone)))
             for zone in ("draw", "discard", "exhaust")}
    return replace(state, **zones, play=tuple(transform(v) for v in state.play),
                   hand=tuple(replace(c, variant=transform(c.variant)) for c in state.hand),
                   queue=tuple(replace(e, play=replace(e.play, card=replace(
                       e.play.card, variant=transform(e.play.card.variant)))) if e.play else e for e in state.queue))


def after_play(state, play):
    enemies = tuple(replace(e, slow_plays=e.slow_plays + 1)
                    if e.hp > 0 and power(e.powers, "SLOW") and e.slow_plays >= 0 else e for e in state.enemies)
    state = replace(state, enemies=enemies)
    if play.card.variant.kind == "Skill" and power(state.powers, "SMOGGY"):
        return _modify_smog(state, lambda v: replace(v, modifier=(*v.modifier, SMOG))
                            if v.kind == "Skill" and not any(m[0] == "affliction_state" for m in v.modifier) else v)
    return state


def player_end(state):
    if power(state.powers, "SMOGGY"):
        state = _modify_smog(state, lambda v: replace(v, modifier=tuple(m for m in v.modifier if m != SMOG))
                             if SMOG in v.modifier else v)
    return reset_enemy_counters(state)


def reset_enemy_counters(state):
    return replace(state, enemies=tuple(replace(e, slow_plays=0, shell_damage=0, skittish_used=False)
                                        for e in state.enemies))


def _spawn(state, name, *, powers=()):
    lo, hi = SPAWN_HP[name]
    move = next(iter(RULES[name]))
    # Unrevealed HP is an interval. The leaf prices the upper endpoint and the
    # native check accepts any full-health observation inside the interval.
    enemy = Enemy(len(state.enemies), name, hi, hi, 0, powers, RULES[name][move].intents, 0, False,
                  v91_moves=(move,), spawn_hp_min=lo if lo != hi else 0)
    return replace(state, enemies=(*state.enemies, enemy))


def death(state, enemy):
    if enemy.name == "GREMLIN_MERC" and power(enemy.powers, "SURPRISE"):
        return _spawn(_spawn(state, "SNEAKY_GREMLIN"), "FAT_GREMLIN",
                      powers=set_power((), "HEIST", enemy.stolen_gold))
    if enemy.name == "LIVING_FOG":
        return replace(state, enemies=tuple(replace(e, hp=0) if e.name == "GAS_BOMB" else e
                                            for e in state.enemies))
    return state


def before_move(state, enemy):
    from .encounters import _update

    if enemy.name == "LIVING_FOG" and enemy.v91_moves == ("BLOAT_MOVE",):
        if sum(e.hp > 0 and e.name == "GAS_BOMB" for e in state.enemies) < 5:
            state = _spawn(state, "GAS_BOMB", powers=(("MINION", 1),))
    if enemy.name == "MYSTERIOUS_KNIGHT" and state.round > 1:
        state = _update(state, enemy.slot, powers=set_power(
            enemy.powers, "PLATING", max(0, power(enemy.powers, "PLATING") - 1)))
    return state


def after_enemy_attack(state, enemy, unblocked_hits):
    from .encounters import _update

    powers = state.enemies[enemy.slot].powers
    if power(powers, "VIGOR"):
        powers = set_power(powers, "VIGOR", 0)
    if suck := power(powers, "SUCK"):
        powers = add_power(powers, "STRENGTH", suck * unblocked_hits)
    return _update(state, enemy.slot, powers=powers) if powers != state.enemies[enemy.slot].powers else state


def _next_moves(enemy, move):
    name = enemy.name
    if follow := RULES[name][move].follow:
        return (follow,)
    if name == "SOUL_NEXUS" or (name == "FAKE_MERCHANT_MONSTER" and move != "THROW_RELIC_MOVE"):
        return tuple(candidate for candidate in RULES[name] if candidate != move)
    if name == "FAKE_MERCHANT_MONSTER":
        return ("SWIPE_MOVE", "SPEW_COINS_MOVE")
    if name in ("FOSSIL_STALKER", "MYSTERIOUS_KNIGHT"):
        forbidden = ("WAR_CHANT" if move == "WAR_CHANT" else move if enemy.v91_previous == (move,) else "")
        return tuple(candidate for candidate in RULES[name] if candidate != forbidden)
    return ()


def after_move(state, enemy):
    from .encounters import _strength, _update, after_death, player_debuff
    from .transitions import boundary

    if not enemy.v91_moves:
        return boundary(state, f"unwitnessed move/{enemy.name}")
    name = enemy.name
    move = enemy.v91_moves[0]
    next_moves = tuple(dict.fromkeys(next_move for current in enemy.v91_moves
                                     for next_move in _next_moves(enemy, current)))
    if name == "TERROR_EEL" and move != "STUN_MOVE" and state.enemies[enemy.slot].v91_moves == ("STUN_MOVE",):
        # Thorns can trigger Shriek during an attack. Finish the attack's
        # effects and preserve the newly queued stun for the next enemy turn.
        next_moves = ("STUN_MOVE",)
    if name == "GREMLIN_MERC":
        stolen = min(state.seal_gold, power(enemy.powers, "THIEVERY"))
        state = _update(replace(state, seal_gold=state.seal_gold - stolen),
                        enemy.slot, stolen_gold=enemy.stolen_gold + stolen)
    if amount := STRENGTH_GAIN.get((name, move)):
        state = _strength(state, state.enemies[enemy.slot], amount)
    for debuff, amount in DEBUFFS.get((name, move), ()):
        if debuff != "SMOGGY" or not power(state.powers, "SMOGGY"):
            state = player_debuff(state, debuff, amount)
    if move == "THRASH_MOVE":
        state = _update(state, enemy.slot, powers=add_power(state.enemies[enemy.slot].powers, "VIGOR", 6))
    if move == "EXPLODE_MOVE":
        state = _update(state, enemy.slot, hp=0)
        return after_death(state, state.enemies[enemy.slot])
    if move in ("FLEE_MOVE", "NOTHING_MOVE"):
        timer = power(enemy.powers, "BATTLEWORN_DUMMY_TIME_LIMIT")
        if timer == 1:
            # The event only grants its reward when the dummy is defeated.
            return replace(state, outcome="escaped")
        if move == "FLEE_MOVE":
            state = _update(state, enemy.slot, hp=0)
            return state if any(e.hp > 0 for e in state.enemies) else replace(state, outcome="victory")
        state = _update(state, enemy.slot, powers=add_power(enemy.powers, "BATTLEWORN_DUMMY_TIME_LIMIT", -1))
    if name == "MYSTERIOUS_KNIGHT":
        current = state.enemies[enemy.slot]
        state = _update(state, enemy.slot, block=current.block + power(current.powers, "PLATING"))
    return _update(state, enemy.slot, v91_moves=next_moves, v91_previous=enemy.v91_moves)


def player_start(state):
    enemies = sorted(state.enemies, key=lambda e: -1 if e.name == "GAS_BOMB" else 0)
    return replace(state, enemies=tuple(replace(e, slot=i) if e.slot != i else e
                                        for i, e in enumerate(enemies)))


def refresh_intents(state):
    enemies = []
    for e in state.enemies:
        if e.hp > 0 and e.name in PROFILES and len(e.v91_moves) == 1:
            _, intents = next(next_intents(state, e))
            e = replace(e, intents=intents, preview_strength=power(e.powers, "STRENGTH"),
                        preview_weak=bool(power(e.powers, "WEAK")), attack_delta=0)
        enemies.append(e)
    return replace(state, enemies=tuple(enemies), preview_vulnerable=bool(power(state.powers, "VULNERABLE")),
                   preview_intangible=bool(power(state.powers, "INTANGIBLE")))
