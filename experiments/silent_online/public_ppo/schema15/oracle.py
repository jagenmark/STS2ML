"""Independent A10 trace assertions. No actor, calculator or extracted rules imports."""

from itertools import product

if "." in __package__:
    from .. import schema14_public as public
else:
    import schema14_public as public


# Audited v0.114 GenerateMoveStateMachine successors. For deterministic cycles
# we check the observed successor directly. Only these three species branch
# in the frozen end-turn panel. Exact rolls are separate from membership.
def signature(enemy):
    return tuple(
        (i["type"], i.get("hits", 1 if i["type"] == "Attack" else 0)) for i in enemy["intents"]
    )


def branches(state, enemy):
    species = enemy["id"]
    shown = signature(enemy)
    attack = (("Attack", 1),)
    if species == "MONSTER.SLUDGE_SPINNER":
        return {attack, attack + (("Buff", 0),), attack + (("Debuff", 0),)} - {shown}
    if species == "MONSTER.SLITHERING_STRANGLER" and shown == (("Debuff", 0),):
        return {attack, attack + (("Defend", 0),)}
    if species == "MONSTER.TWIG_SLIME_M" and shown == attack:
        history = state["public_combat_history"]
        previous = [
            e
            for h in history
            if h["round"] == state["round"] - 1
            for e in h["enemies"]
            if e["id"] == species
        ]
        if len(previous) != 1:
            raise ValueError("Missing prior slime move")
        status = (("StatusCard", 0),)
        return {status} if signature(previous[0]) == attack else {status, attack}
    return None


def hand(state):
    """Exhaust physical subsets and allocations independently of the BFS.
    Only fixed, single-resolution hands with no retaliatory or changing damage.
    Neutralize affects incoming attacks but never changes our outgoing damage.
    """
    cards = [c for c in state["hand"] if c["can_play"]]
    # At zero energy, with only Escape Plan, either a Strike (zero
    # Block) or a Defend (positive Block) can be on top. No other play
    # can remove this ambiguity, even when the draw costs zero.
    if (
        len(cards) == 1
        and cards[0]["id"] == "CARD.ESCAPE_PLAN"
        and not state["energy"]
        and {"CARD.STRIKE_SILENT", "CARD.DEFEND_SILENT"} <= {c["id"] for c in state["draw_pile"]}
    ):
        yield "calc.hand_max_block", None, False
    if any(
        c["id"]
        not in (
            "CARD.STRIKE_SILENT",
            "CARD.DEFEND_SILENT",
            "CARD.NEUTRALIZE",
            "CARD.DEFLECT",
            "CARD.SHIV",
        )
        for c in cards
    ):
        return
    enemies = state["enemies"]
    if any(
        p["id"] in {"POWER.SLOW_POWER", "POWER.THORNS_POWER"}
        for e in enemies
        for p in (e["powers"] or [])
    ):
        return
    choices = []
    for c in cards:
        options = [(0, 0, None, 0)]
        if c["type"] == "Attack":
            if not c.get("damage_by_target"):
                return
            options += [
                (c["cost"], 0, v["target_index"], v["damage"]) for v in c["damage_by_target"]
            ]
        else:
            options.append((c["cost"], c["stats"]["block"], None, 0))
        choices.append(options)
    max_block = max_kills = 0
    for plan in product(*choices):
        if sum(v[0] for v in plan) > state["energy"]:
            continue
        max_block = max(max_block, sum(v[1] for v in plan))
        max_kills = max(
            max_kills,
            sum(
                sum(n for _, _, j, n in plan if j == e["index"]) >= e["hp"] + e["block"]
                for e in enemies
            ),
        )
    coupled = any(c["type"] == "Attack" for c in cards) and len(cards) > 1
    yield "calc.hand_max_block", max_block, coupled
    yield "calc.hand_max_kills", max_kills, coupled
    yield "calc.hand_can_kill_all", max_kills == len(enemies), coupled


def execute_witness(row, path):
    """Replay fixed-hand kill plans using only host commands and target previews."""
    s = row["state"]
    energy = s["energy"]
    # This independent oracle proves only fixed previews and ordinary Block.
    # Reject anything that can change the next payment, target set or damage.
    if any(
        p.get("visible", True)
        and p["id"]
        not in {
            "POWER.SHRINK_POWER",
            "POWER.STRENGTH_POWER",
            "POWER.WEAK_POWER",
        }
        for p in s.get("player_powers") or ()
    ):
        return False
    enemies = []
    indices = []
    for i, enemy in enumerate(s["enemies"]):
        if enemy.get("is_reviving") or enemy.get("is_secondary"):
            return False
        if enemy["hp"] <= 0:
            continue
        if any(
            p.get("visible", True) and p["id"] not in {"POWER.STRENGTH_POWER", "POWER.WEAK_POWER"}
            for p in enemy.get("powers") or ()
        ):
            return False
        try:
            indices.append(public._index(enemy, i))
        except ValueError:
            return False
        enemies.append(enemy)
    if not enemies or len(set(indices)) != len(indices):
        return False
    life = [e["hp"] + e.get("block", 0) for e in enemies]
    legal = {
        (a["args"]["card_index"], a["args"].get("target_index"))
        for a in row["teacher"]["actions"]
        if a["kind"] == "play_card"
    }
    remaining = {}
    for i, card in enumerate(s["hand"]):
        if not card.get("can_play"):
            continue
        try:
            index = public._index(card, i)
        except ValueError:
            return False
        if index in remaining or card.get("pre_waiver_cost", card.get("cost")) != card.get("cost"):
            return False
        remaining[index] = card
    for step in path:
        if not any(life) or not 0 <= step.cost <= energy or step.hits != 1 or step.repeats != 1:
            return False
        if (
            step.potion
            or step.stars
            or step.energy
            or step.x
            or any(step.grant)
            or step.replay
            or step.shivs
            or step.remove_block
        ):
            return False
        target = None
        if step.targets:
            if len(step.targets) != 1 or not 0 <= step.targets[0] < len(life):
                return False
            j = step.targets[0]
            if not life[j] or not enemies[j].get("targetable", True):
                return False
            target = indices[j]
        for index, card in remaining.items():
            if (
                (index, target) not in legal
                or card["id"] != step.key
                or card.get("cost") != step.cost
            ):
                continue
            if card["id"] not in {
                "CARD.STRIKE_SILENT",
                "CARD.NEUTRALIZE",
                "CARD.SHIV",
                "CARD.DEFEND_SILENT",
                "CARD.DEFLECT",
            }:
                continue
            if card["type"] == "Attack":
                if (
                    step.axis != 1
                    or target is None
                    or card.get("target_type", "AnyEnemy") != "AnyEnemy"
                ):
                    continue
                damage = next(
                    (
                        p.get("damage")
                        for p in card.get("damage_by_target") or ()
                        if p.get("target_index") == target
                    ),
                    None,
                )
                if damage is None or step.amounts != (damage,):
                    continue
                life[j] = max(0, life[j] - damage)
            elif (
                step.axis
                or step.targets
                or step.amounts
                or step.block != (card.get("stats") or {}).get("block", 0)
            ):
                continue
            energy -= card["cost"]
            del remaining[index]
            break
        else:
            return False
    return not any(life)


def claims(row):
    s, t = row["state"], row["after"]
    cmd = row["teacher"]["actions"][row["pick"]]
    verb = cmd["kind"]
    if s["decision"] == "combat_play":
        for field, value, coupled in hand(s):
            yield "hand", field, value, coupled
    if verb == "end_turn":
        hp = t["player"]["hp"]
        yield "end_turn", "calc.hp_after", hp, False
        yield "end_turn", "calc.hp_loss", s["player"]["hp"] - hp, False
        yield "end_turn", "calc.lethal", hp == 0, False
        if t["decision"] != "combat_play":
            return
        if any(c["id"] == "RELIC.PARRYING_SHIELD" for c in s["player"]["relics"]):
            # One 5-damage attacker at 2 HP and two non-attacking targets
            # over 6 HP. Either 0 or 1 hits, but 10 Block covers both.
            attacker, *others = s["enemies"]
            if not (
                s["player"]["block"] >= 10
                and attacker["hp"] == 2
                and attacker["intents"][0]["damage"] == 5
                and len(others) == 2
                and all(e["hp"] > 6 and not e["intends_attack"] for e in others)
                and [e["id"] for e in others] == [e["id"] for e in t["enemies"]]
            ):
                raise ValueError("Different Parrying Shield branches")
            for name in ("incoming_hits", "incoming_damage"):
                yield "end_turn", "calc." + name, None, False
            yield "end_turn", "calc.unblocked_damage", 0, False
            return
        # On this frozen panel of surviving transitions, there is no
        # avoidance or HP prevention. Cross-check damage against the host.
        attacks = [i for e in s["enemies"] for i in e["intents"] if "damage" in i]
        hits = sum(i.get("hits", 1) for i in attacks)
        damage = sum(i["damage"] * i.get("hits", 1) for i in attacks)
        loss = s["player"]["hp"] - hp
        if max(0, damage - s["player"]["block"]) != loss:
            raise ValueError("Unreviewed damage trigger")
        yield "end_turn", "calc.unblocked_damage", loss, False
        yield "end_turn", "calc.incoming_damage", damage, False
        yield "end_turn", "calc.incoming_hits", hits, False
        if len(s["enemies"]) != len(t["enemies"]):
            raise ValueError("Cannot align summons")
        for i, (before, after) in enumerate(zip(s["enemies"], t["enemies"], strict=True)):
            if before["id"] != after["id"]:
                raise ValueError("Reordered enemies")
            observed = signature(after)
            allowed = branches(s, before) or {observed}
            if observed not in allowed:
                raise ValueError("Transition outside independent branch set")
            yield "forecast", f"set.{i}", sorted(allowed), False
            yield "forecast", f"certain.{i}", observed if len(allowed) == 1 else None, False
            for intent in after["intents"]:
                if "base_damage" in intent:
                    yield (
                        "forecast",
                        f"base.{i}",
                        [observed, intent["base_damage"] * intent.get("hits", 1)],
                        False,
                    )
    elif verb == "play_card":
        next_board = t.get("combat_state") or t
        if "energy" not in next_board:
            return
        yield "action", "calc.energy_now", next_board["energy"], False
        card = s["hand"][cmd["args"]["card_index"]]
        if card["id"] == "CARD.ESCAPE_PLAN":
            if {c["type"] == "Skill" for c in s["draw_pile"]} != {True, False}:
                raise ValueError("Escape Plan Block publicly decidable")
            yield "action", "calc.block_gained", None, False
        else:
            yield (
                "action",
                "calc.block_gained",
                next_board["player"]["block"] - s["player"]["block"],
                False,
            )
        yield (
            "action",
            "calc.aoe_kills_count",
            len(s["enemies"]) - len(next_board["enemies"]),
            False,
        )
        if "target_index" in cmd["args"] and len(s["enemies"]) == len(next_board["enemies"]):
            # For a surviving target there is no overkill ambiguity.
            j = cmd["args"]["target_index"]
            a, b = s["enemies"][j], next_board["enemies"][j]
            yield "action", "calc.damage", a["hp"] + a["block"] - b["hp"] - b["block"], False
    elif verb == "select_card_reward":
        yield "macro", "deck.size", t["player"]["deck_size"] - s["player"]["deck_size"], False
    elif verb == "select_cards":
        source = row["source"]
        if source["purpose"] == "discard":
            yield (
                "macro",
                "selection.hand_delta",
                len(t["hand"]) - len(s["combat_state"]["hand"]),
                False,
            )
        elif source["purpose"] in ("remove", "transform"):
            yield (
                "macro",
                "selection.deck_delta",
                t["player"]["deck_size"] - s["player"]["deck_size"],
                False,
            )
            if source["id"] == "RELIC.NEW_LEAF":
                yield "macro", "replacement_identity", None, False
