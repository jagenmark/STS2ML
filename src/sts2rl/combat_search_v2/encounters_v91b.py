"""Observed turn state and pinned v0.111.0 encounter transitions."""

from dataclasses import replace

from .state import Boundary, Enemy, Intent, add_power, entry, power, set_power

SEGMENTS = ("DECIMILLIPEDE_SEGMENT_FRONT", "DECIMILLIPEDE_SEGMENT_MIDDLE", "DECIMILLIPEDE_SEGMENT_BACK")
SUBJECT = "TEST_SUBJECT"
BEETLE = "SLUMBERING_BEETLE"
EGG = "TOUGH_EGG"
OVICOPTER = "OVICOPTER"
NEXT_INTENT_ENEMIES = (*SEGMENTS, SUBJECT, BEETLE, OVICOPTER, EGG)


def project(state, view, reattach_phases=()):
    state = replace(state, combat_bugs_v91b=True, reattach_pending=False,
                    combat_ascension=view.get("runtime_identity", {}).get("ascension", 10))
    live = {e.name for e in state.enemies if e.hp > 0}
    if not live.intersection(SEGMENTS) and live:
        return state
    history = view.get("public_combat_history") or ()
    opening = next((h["enemies"] for h in reversed(history) if h["round"] == state.round), None)
    opened = {entry(e["id"]): e for e in opening or ()}
    phases = dict(reattach_phases)
    phase_unknown = False
    witnessed = dict(opened)
    for turn in reversed(history):
        for row in turn["enemies"]:
            witnessed.setdefault(entry(row["id"]), row)
    names = SEGMENTS if live.intersection(SEGMENTS) else (SUBJECT,)
    enemies = list(state.enemies)
    for name in names:
        if name in live or (last := witnessed.get(name)) is None:
            continue
        powers = {entry(p["id"]).removesuffix("_POWER"): p["amount"] for p in last.get("powers") or ()}
        retained = "ADAPTABLE" if name == SUBJECT else "REATTACH"
        if not powers.get(retained):
            continue
        slot = next((e.slot for e in enemies if e.name == name), len(enemies))
        due = name != SUBJECT and name not in opened
        if name in SEGMENTS and state.draw_select_v91b_v2:
            if name in phases:
                due = phases[name]
            else:
                # The opening snapshot is taken after player-start damage.
                # A missing segment may still be waiting to take its dead move.
                due = False
                phase_unknown |= name not in opened or opened[name]["hp"] <= 0
        dead = Enemy(slot, name, 0, last["max_hp"], 0, ((retained, powers[retained]),), (), 0, False,
                     reattach_due=due)
        if slot == len(enemies):
            enemies.append(dead)
        else:
            enemies[slot] = dead
    if names == SEGMENTS and len(live.intersection(SEGMENTS)) < len(SEGMENTS):
        known = {enemy.name for enemy in enemies}
        state = replace(state, reattach_pending=phase_unknown or opening is None or not known.issuperset(SEGMENTS))
    return replace(state, enemies=tuple(enemies))


def segment_phases(state):
    if state.reattach_pending:
        return ()
    return tuple((e.name, e.reattach_due) for e in state.enemies if e.name in SEGMENTS and e.hp <= 0)


def observe_reattach(before, predicted, public):
    view = public.get("combat_state", public)
    ctx = view["context"]
    key = (ctx["act"], ctx["floor"], view["round"])
    if key[:2] != (before.act, before.floor):
        return None
    live = {entry(e["id"]): e["hp"] for e in view["enemies"] if e["hp"] > 0 and entry(e["id"]) in SEGMENTS}
    if key[-1] == before.round:
        phases = dict(segment_phases(before))
        for enemy in before.enemies:
            if enemy.name in SEGMENTS and enemy.hp > 0 and enemy.name not in live:
                phases[enemy.name] = False
        return key, tuple(phases.items())
    if (predicted.outcome == "completed" and key[-1] == predicted.round
            and live == {e.name: e.hp for e in predicted.enemies if e.name in SEGMENTS and e.hp > 0}):
        return key, segment_phases(predicted)
    return None


def knockout(state, enemy):
    from .encounters import _update

    retained = "ADAPTABLE" if enemy.name == SUBJECT else "REATTACH"
    state = _update(state, enemy.slot, powers=((retained, power(enemy.powers, retained)),), block=0,
                    intents=(), v91_moves=(), reattach_due=False)
    if enemy.name in SEGMENTS and not any(e.hp > 0 for e in state.enemies):
        return replace(state, outcome="victory", queue=(), prompt=None)
    return state


def revive_subject(state, enemy):
    tough = state.combat_ascension >= 8
    if enemy.max_hp <= 111:
        hp = 212 if tough else 200
        powers = (("ADAPTABLE", 1), ("PAINFUL_STABS", 1))
    else:
        hp = 313 if tough else 300
        # The new Nemesis listener runs at this enemy side's end.
        powers = (("INTANGIBLE", 1), ("NEMESIS", 1))
    return replace(enemy, hp=hp, max_hp=hp, powers=powers, block=0,
                   intents=(Intent("Attack", 11 if state.combat_ascension >= 9 else 10, 3),),
                   preview_strength=0, preview_weak=False, attack_delta=0)


def resolve_knockout(state, enemy):
    from .encounters import _update

    if enemy.name == SUBJECT and power(enemy.powers, "ADAPTABLE"):
        revived = revive_subject(state, enemy)
        return replace(state, enemies=(*state.enemies[:enemy.slot], revived, *state.enemies[enemy.slot + 1:]))
    if enemy.name in SEGMENTS and (heal := power(enemy.powers, "REATTACH")):
        if enemy.reattach_due and any(e.hp > 0 for e in state.enemies):
            return _update(state, enemy.slot, hp=min(enemy.max_hp, heal), reattach_due=False,
                           intents=(Intent("Attack", 6, 2),), v91_moves=("reattached",))
        return _update(state, enemy.slot, reattach_due=True)
    return state


def _tainted(card, amount):
    modifiers = tuple((kind, name, amount) if (kind, name) == ("affliction_state", "TAINTED") else (kind, name, old)
                      for kind, name, old in card.modifier)
    return replace(card, modifier=modifiers) if modifiers != card.modifier else card


def pulsate(state, enemy):
    from .encounters import _update

    increment = 3 if state.combat_ascension >= 9 else 2
    powers = add_power(enemy.powers, "VITAL_SPARK", increment)
    state = _update(state, enemy.slot, block=enemy.block + (22 if state.combat_ascension >= 8 else 20), powers=powers)
    amount = power(powers, "VITAL_SPARK")
    return replace(state, hand=tuple(replace(c, variant=_tainted(c.variant, amount)) for c in state.hand),
                   **{zone: tuple(sorted(_tainted(c, amount) for c in getattr(state, zone)))
                      for zone in ("draw", "discard", "exhaust", "play")})


def beetle_start(state, enemy):
    from .encounters import _update

    if state.round > 1 and power(enemy.powers, "PLATING"):
        return _update(state, enemy.slot, powers=add_power(enemy.powers, "PLATING", -1))
    return state


def beetle_move(state, enemy, kinds):
    from .encounters import _update

    powers = enemy.powers
    plating = power(powers, "PLATING")
    if kinds == {"Stun"} and plating:
        # CreatureCmd.Stun queues WakeUpMove. Plating remains until it executes.
        return _update(state, enemy.slot, powers=set_power(powers, "PLATING", 0))
    if kinds == {"Sleep"} and (slumber := power(powers, "SLUMBER")):
        powers = add_power(powers, "SLUMBER", -1)
        if slumber == 1:
            powers = set_power(powers, "PLATING", 0)
        return _update(state, enemy.slot, block=enemy.block + plating, powers=powers)
    if kinds == {"Buff"}:
        return _update(state, enemy.slot, powers=add_power(powers, "STRENGTH", 2))
    return state


def egg_move(state, enemy, kinds):
    from .encounters import _update

    if kinds != {"Summon"}:
        return state
    hi = 23 if state.combat_ascension >= 8 else 22
    powers = set_power((), "MINION", power(enemy.powers, "MINION"))
    return _update(state, enemy.slot, hp=hi, max_hp=hi, powers=powers, spawn_hp_min=hi - 3,
                   intents=(Intent("Attack", 5 if state.combat_ascension >= 9 else 4),),
                   preview_strength=0, preview_weak=False, attack_delta=0)


def lay_eggs(state):
    count = min(3, 5 - sum(e.hp > 0 and e.name == EGG for e in state.enemies))
    hi = 19 if state.combat_ascension >= 8 else 18
    strength = sum(not r.used for r in state.relics if r.name == "PHILOSOPHERS_STONE")
    powers = set_power((("HATCH", 1), ("MINION", 1)), "STRENGTH", strength)
    eggs = tuple(Enemy(len(state.enemies) + i, EGG, hi, hi, 0, powers,
                       (Intent("Summon"),), 0, False, spawn_hp_min=hi - 4) for i in range(count))
    return replace(state, enemies=(*state.enemies, *eggs))


def ovicopter_move(state, enemy, kinds):
    from .encounters import _strength, player_debuff

    if kinds == {"Summon"}:
        return lay_eggs(state)
    if kinds == {"Debuff"}:
        return player_debuff(state, "VULNERABLE", 2)
    if kinds == {"Buff"}:
        return _strength(state, enemy, 4 if state.combat_ascension >= 9 else 3)
    return state


def subject_move(state, enemy, kinds):
    from .encounters import _strength, add_cards, player_debuff
    from .state import Variant

    if kinds == {"Debuff"}:
        return player_debuff(state, "VULNERABLE", 1)
    if kinds == {"Buff", "StatusCard"} and enemy.max_hp >= 300:
        deadly = state.combat_ascension >= 9
        burn = Variant("BURN", "Status", 0, "None", keywords=("Unplayable",), stats=(("damage", 2),))
        return add_cards(_strength(state, enemy, 3 if deadly else 2), "discard", burn, 5 if deadly else 3)
    return state


def _preview(state, enemy, base, hits=1):
    weak = power(enemy.powers, "WEAK")
    krane = weak and any(r.name == "PAPER_KRANE" and not r.used for r in state.relics)
    amount = max(0, base + power(enemy.powers, "STRENGTH"))
    amount = amount * (12 if krane else 15 if weak else 20) * (3 if state.preview_vulnerable else 2) // 40
    return Intent("Attack", min(1, amount) if state.preview_intangible else amount, hits)


def _next_intents(state, enemy, previous):
    deadly = state.combat_ascension >= 9
    kinds = {i.kind for i in previous.intents}
    attack = next((i for i in previous.intents if i.damage is not None), None)
    if enemy.name == OVICOPTER:
        if "Debuff" in kinds:
            # GetTeammatesOf includes Ovicopter itself.
            teammates = sum(e.hp > 0 for e in state.enemies)
            return (Intent("Summon" if teammates <= 3 else "Buff"),)
        if attack:
            return (_preview(state, enemy, 8 if deadly else 7), Intent("Debuff"))
        if kinds & {"Summon", "Buff"}:
            return (_preview(state, enemy, 17 if deadly else 16),)
    if enemy.name == EGG:
        return (Intent("Summon"),) if power(enemy.powers, "HATCH") else (_preview(state, enemy, 5 if deadly else 4),)
    if enemy.name == SUBJECT:
        if enemy.max_hp != previous.max_hp:
            return (_preview(state, enemy, 11 if deadly else 10, 3),)
        if enemy.max_hp <= 111:
            if "Debuff" in kinds:
                return (_preview(state, enemy, 22 if deadly else 20),)
            return (_preview(state, enemy, 16 if deadly else 14), Intent("Debuff"))
        if enemy.max_hp < 300 and attack:
            return (_preview(state, enemy, 11 if deadly else 10, attack.hits + 1),)
        if "StatusCard" in kinds:
            return (_preview(state, enemy, 11 if deadly else 10, 3),)
        if attack and attack.hits == 3:
            return (_preview(state, enemy, 45),)
        if attack:
            return (Intent("StatusCard"), Intent("Buff"))
    if enemy.name == BEETLE:
        if power(enemy.powers, "SLUMBER"):
            return (Intent("Sleep"),)
        return (_preview(state, enemy, 18 if deadly else 16), Intent("Buff"))
    if enemy.name in SEGMENTS:
        if enemy.v91_moves == ("reattached",):
            return (_preview(state, enemy, 6 if deadly else 5, 2),)
        if "Buff" in kinds:
            return (_preview(state, enemy, 6 if deadly else 5, 2),)
        if "Debuff" in kinds:
            return (_preview(state, enemy, 7 if deadly else 6), Intent("Buff"))
        return (_preview(state, enemy, 9 if deadly else 8), Intent("Debuff"))
    return None


def refresh_intents(state, before):
    if state.outcome != "completed":
        return state
    state = replace(state, preview_vulnerable=bool(power(state.powers, "VULNERABLE")),
                    preview_intangible=bool(power(state.powers, "INTANGIBLE")))
    enemies = []
    for enemy in state.enemies:
        previous = before[enemy.slot] if enemy.slot < len(before) else enemy
        if enemy.hp > 0 and (intents := _next_intents(state, enemy, previous)) is not None:
            enemy = replace(enemy, intents=intents, preview_strength=power(enemy.powers, "STRENGTH"),
                            preview_weak=bool(power(enemy.powers, "WEAK")), attack_delta=0)
        enemies.append(enemy)
    return replace(state, enemies=tuple(enemies))


def same_board(predicted, expected, observed):
    if expected == observed:
        return True
    living = [e for e in predicted.enemies if e.hp > 0]
    if not any(e.name in (*SEGMENTS, EGG) for e in living) or len(expected) != len(observed):
        return False
    return _match_enemies(living, expected, observed)


def _match_enemies(enemies, expected, observed):
    if len(expected) != len(observed):
        return False
    unmatched = list(observed)
    for enemy, row in sorted(zip(enemies, expected, strict=True), key=lambda pair: bool(pair[0].spawn_hp_min)):
        if enemy.name == EGG and enemy.spawn_hp_min:
            match = next((other for other in unmatched if other[0] == EGG and other[1] == other[2]
                          and enemy.spawn_hp_min <= other[1] <= enemy.max_hp and row[3:] == other[3:]), None)
        else:
            match = row if row in unmatched else None
        if match is None:
            return False
        unmatched.remove(match)
    return True


def _egg_with_intents(enemy):
    return (enemy.name, enemy.hp, enemy.max_hp, enemy.block, enemy.powers, enemy.intents)


def same_moves(predicted, actual):
    living = [e for e in actual.enemies if e.hp > 0]
    by_name = {e.name: e for e in living}
    eggs = [e for e in predicted.enemies if e.hp > 0 and e.name == EGG]
    if not _match_enemies(eggs, [_egg_with_intents(e) for e in eggs],
                          [_egg_with_intents(e) for e in living if e.name == EGG]):
        return False
    for enemy in predicted.enemies:
        if enemy.hp <= 0 or enemy.name == EGG or enemy.name not in NEXT_INTENT_ENEMIES:
            continue
        other = by_name.get(enemy.name)
        if other is None:
            return False
        if enemy.v91_moves == ("reattached",):
            # A reattached segment rolls any of its three opening moves.
            deadly = predicted.combat_ascension >= 9
            options = ((_preview(predicted, enemy, 6 if deadly else 5, 2),),
                       (_preview(predicted, enemy, 7 if deadly else 6), Intent("Buff")),
                       (_preview(predicted, enemy, 9 if deadly else 8), Intent("Debuff")))
            if other.intents not in options:
                return False
        elif enemy.intents != other.intents:
            return False
    return True


def unknown_egg_hit(state, enemy, hp):
    return (replace(state, boundary=Boundary("unrevealed Ovicopter egg HP"))
            if enemy.name == EGG and enemy.spawn_hp_min and hp < enemy.hp else None)
