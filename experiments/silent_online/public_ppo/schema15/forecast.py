"""One move beyond the displayed intent, conditional on that move executing.

Rules are extracted offline from GenerateMoveStateMachine. No RNG, monster
internals, future targets or save state. Base bounds exclude combat modifiers.
"""

from .manifest import RULES
from .projection import Forecast, resolve

MACHINES = RULES["monsters"]


def legal_moves(species, history, *, complete=False, amalgam_dead=None):
    """History ends at the displayed move. None means membership is unproved."""
    machine = MACHINES.get(species)
    if not machine or not history or any(m not in machine for m in history):
        return None
    current = history[-1]
    if species == "MONSTER.QUEEN" and current in {
        "YOU_ARE_MINE_MOVE",
        "DREAD_INITIAL_MOVE",
        "BURN_BRIGHT_FOR_ME_MOVE",
    }:
        if amalgam_dead is None:
            return None
        return ("OFF_WITH_YOUR_HEAD_MOVE" if amalgam_dead else "BURN_BRIGHT_FOR_ME_MOVE",)
    branches = machine[current].get("next")
    if branches == []:
        return ()
    if not branches:
        return None
    result = []
    for move, cooldown, limit in branches:
        if cooldown and move in history[-cooldown:]:
            continue
        if limit == -1 and move in history:
            continue
        if limit > 0 and all(m == move for m in history[-limit:]):
            if len(history) >= limit:
                continue
            if not complete:
                return None
        if not complete and (limit == -1 or len(history) < cooldown):
            return None
        result.append(move)
    return tuple(sorted(set(result))) or None


def displayed(machine, enemy):
    intents = enemy.get("intents") or ()
    kinds = [i["type"].removeprefix("INTENT.").replace("_", "").lower() for i in intents]
    kinds = [
        "attack" if k == "multiattack" else "status" if k == "statuscard" else k for k in kinds
    ]
    attacks = [i for k, i in zip(kinds, intents) if k == "attack"]
    hits = [i.get("hits", 1 if "base_damage" in i else None) for i in attacks]
    base = attacks[0].get("base_damage") if attacks else None
    if not kinds or len(hits) > 1:
        return ()
    return tuple(
        name
        for name, m in machine.items()
        if [k.lower() for k in m["intent"]] == kinds
        and (not hits or hits[0] is None or m["hits"] in (None, hits[0]))
        and (
            base is None
            or hits[0] is None
            or "base" not in m
            or m["base"][0] <= base * hits[0] <= m["base"][1]
        )
    )


def forecast(state, index):
    enemy = state["enemies"][index]
    if enemy.get("is_reviving"):
        return None
    if enemy.get("hp", 1) <= 0:
        return ()
    species = resolve(enemy["id"], "MONSTER")
    machine = MACHINES.get(species, {})
    current = displayed(machine, enemy)
    if not current:
        return None
    # Match only uninterrupted, unambiguous species histories. Never match
    # by board position or by instance id across summons.
    past = []
    turn = state.get("round")
    if turn and sum(resolve(e["id"], "MONSTER") == species for e in state["enemies"]) == 1:
        for step in reversed(state.get("public_combat_history") or ()):
            # The host appends the current turn's opening as well.
            if step["round"] == state["round"]:
                continue
            if step["round"] != turn - 1:
                break
            matches = [e for e in step["enemies"] if resolve(e["id"], "MONSTER") == species]
            if len(matches) != 1 or matches[0].get("is_reviving") or matches[0].get("hp", 1) <= 0:
                break
            choices = displayed(machine, matches[0])
            if len(choices) != 1:
                break
            past.append(choices[0])
            turn -= 1
    # This species opens on FIRST and has a deterministic three-turn cycle.
    # Both acid attacks have identical public previews.
    if species == "MONSTER.FUZZY_WURM_CRAWLER" and state.get("round"):
        move = ("FIRST_ACID_GOOP", "INHALE", "ACID_GOOP")[(state["round"] - 1) % 3]
        if move not in current:
            return None
        current = (move,)
    phase = None
    if species == "MONSTER.QUEEN":
        allies = [e for e in state["enemies"] if e["id"].split(".")[-1] == "TORCH_HEAD_AMALGAM"]
        if len(allies) == 1 and not allies[0].get("is_reviving") and "hp" in allies[0]:
            phase = allies[0]["hp"] <= 0
    # A unique prior move can disambiguate identical displayed intents.
    # If the observed path contradicts a proved edge, do not trust it.
    history = tuple(reversed(past))
    for i, previous in enumerate(history):
        allowed = legal_moves(species, history[: i + 1], complete=turn == 1)
        if allowed is None:
            continue
        if i + 1 < len(history):
            if history[i + 1] not in allowed:
                return None
        else:
            current = tuple(m for m in current if m in allowed)
    sets = {
        legal_moves(species, (*history, m), complete=turn == 1, amalgam_dead=phase) for m in current
    }
    if len(sets) != 1 or None in sets:
        return None
    moves = sets.pop()
    result = []
    for move in moves:
        rule = machine[move]
        kinds = rule["intent"]
        if not kinds or "Hidden" in kinds or kinds.count("Attack") > 1:
            return None
        intent = "Attack" if "Attack" in kinds else kinds[0]
        hits = rule["hits"]
        fields = dict(certain=len(moves) == 1)
        if hits is not None and "DeathBlow" not in kinds:
            fields.update(min_hits=hits, max_hits=hits)
        if "base" in rule:
            fields.update(min_base_damage=rule["base"][0], max_base_damage=rule["base"][1])
        if not hits and hits is not None and "DeathBlow" not in kinds:
            fields.update(min_damage=0, max_damage=0)
        result.append(Forecast(move, intent, fields))
    return tuple(result)
