"""Phase 1B opt-in projection. Use project(..., calculate=True, facts=Facts(...))."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from .dispatch import replace
from . import calc_combat as combat, calc_macro, selection
from .forecast import forecast
from .manifest import CATALOG, public, VOCAB
from .projection import Hooks, calc_fields, enrich
from .routes import Memory
from .static_prior import variant


@dataclass(frozen=True)
class Facts:
    """Verified public replay facts. Never populate these from private save state.

    Without an override the decoded host enemy list is in combat execution
    order. Pass None for an unverified order, or an explicit sequence of
    visible enemy indices when the host rows have been permuted.
    """

    memory: Memory | None = None
    boss: bool = False
    night_terrors: bool = False
    mimicked: bool = False
    attack_order: tuple[int, ...] | None = ()
    hp_hooks: tuple[str, ...] | None = None
    hp_losses: tuple[int, ...] | None = None
    status_order: tuple[int, ...] | None = None
    # AttackIntent.GetSingleDamage uses ModifyDamageHookType.All.
    intent_stage: str = "capped"
    search: object | None = None


def calculator_hooks(state, source, facts=None, fast=None):
    facts = facts or Facts()
    if state["decision"] == "card_select":
        source = selection.provenance(state, source)

    def calculate(decision):
        if state["decision"] == "combat_play":
            return calculate_combat(decision, state, facts, fast)
        return calc_macro.calculate(decision, state, source, facts, fast)

    return Hooks(forecast, calculate), source


def scalar(x):
    if type(x) not in (int, float) or int(x) != x:
        raise ValueError("Expected integral combat quantity")
    return int(x)


def values(row):
    fields = row.fields
    for child in row.children:
        if child.role == "overflow":
            fields.update(child.fields)
    return fields


def powers(rows):
    amounts = Counter()
    for r in rows:
        if r.role in ("player_power", "enemy_power"):
            if "amount" not in r.fields:
                raise combat.Unknown("power_amount")
            amounts[r.identity.split(".")[-1].removesuffix("_POWER").lower()] += scalar(
                r.fields["amount"]
            )
    return amounts


def body(row, **attrs):
    f = row.fields
    if "hp" not in f:
        raise combat.Unknown("hp")
    amounts = powers(row.children)
    for key in (
        "buffer",
        "intangible",
        "slippery",
        "poison",
        "accelerant",
        "regen",
        "doom",
        "plating",
        "thorns",
        "strangle",
        "artifact",
        "weak",
        "vulnerable",
        "strength",
        "frail",
        "dexterity",
        "accuracy",
    ):
        attrs[key] = amounts[key]
    attrs["flame"] = amounts["flame_barrier"]
    attrs["hard"] = amounts["hard_to_kill"] or None
    attrs["revives"] = bool(amounts["stock"] or amounts["surprise"])
    if amounts["hardened_shell"]:
        shell = next(r for r in row.children if r.identity == "POWER.HARDENED_SHELL_POWER")
        if "display_amount" not in shell.fields:
            raise combat.Unknown("shell_history")
        attrs.update(shell=shell.fields["display_amount"], shell_max=amounts["hardened_shell"])
    if "poison" in f and not amounts["poison"]:
        attrs["poison"] = f["poison"]
    return combat.Body(
        scalar(f["hp"]), scalar(f.get("block", 0)), scalar(f.get("max_hp", 0)), **attrs
    )


def player_body(board, facts):
    row = next(r for r in board if r.role == "player")
    relics = {r.identity: r for r in board if r.role == "relic"}
    wuppy = 0
    if "RELIC.WUPPY" in relics:
        fields = values(relics["RELIC.WUPPY"])
        wuppy = fields.get("vars.currenthp", fields.get("counter"))
        if wuppy is None:
            raise combat.Unknown("wuppy_hp")
    pet = next((body(r) for r in board if r.role == "osty" and r.fields.get("alive", True)), None)
    order = []
    if "RELIC.TUNGSTEN_ROD" in relics:
        order.append("rod")
    if "RELIC.BEATING_REMNANT" in relics:
        order.append("remnant")
    if powers(row.children)["intangible"]:
        order.insert(0, "intangible")
    if facts.hp_hooks is not None:
        if Counter(facts.hp_hooks) != Counter(order):
            raise ValueError("Inconsistent HP hooks")
        order = facts.hp_hooks
    elif "remnant" in order and "rod" in order:
        raise combat.Unknown("hook_order")
    remaining = combat.remaining_cap(facts.hp_losses or (), complete=facts.hp_losses is not None)
    return (
        body(
            row,
            wuppy=scalar(wuppy),
            osty=pet,
            hooks=tuple(order),
            remnant=remaining,
            orichalcum="RELIC.ORICHALCUM" in relics,
            paper_phrog="RELIC.PAPER_PHROG" in relics,
            paper_krane="RELIC.PAPER_KRANE" in relics,
        ),
        powers(row.children),
        relics,
    )


def stream(row, stage):
    hits = []
    for intent in sorted(
        (c for c in row.children if c.role == "intent"), key=lambda c: c.fields["rank"]
    ):
        if intent.identity in ("INTENT.UNKNOWN", "INTENT.DEATH_BLOW"):
            hits.append(combat.Hit(0, "unknown_intent"))
            continue
        if intent.identity not in ("INTENT.ATTACK", "INTENT.MULTI_ATTACK"):
            continue
        f = intent.fields
        if "damage" not in f or ("hits" not in f and intent.identity == "INTENT.MULTI_ATTACK"):
            hits.append(combat.Hit(0, "missing_hits"))
            continue
        amount, n = scalar(f["damage"]), scalar(f.get("hits", 1))
        if n < 1 or f.get("total_damage", amount * n) != amount * n:
            raise ValueError("Inconsistent incoming hit total")
        hits.extend([combat.Hit(amount, stage, f.get("base_damage"))] * n)
    if not hits and (
        row.fields.get("intends_attack")
        or (
            "intends_attack" not in row.fields and not any(c.role == "intent" for c in row.children)
        )
    ):
        hits.append(combat.Hit(0, "missing_intent"))
    return tuple(hits)


# A catalog identity alone is not proof that the transition is modeled.
# Separate action-only dependencies so they cannot suppress ending now.
SUPPORTED_POWERS = frozenset(
    """BUFFER INTANGIBLE SLIPPERY POISON ACCELERANT REGEN DOOM
    PLATING THORNS STRANGLE ARTIFACT WEAK VULNERABLE STRENGTH FRAIL DEXTERITY ACCURACY
    FLAME_BARRIER HARD_TO_KILL STOCK HARDENED_SHELL FREE_SKILL FREE_ATTACK FREE_POWER
    BURST VIGOR SURPRISE""".split()
)
SUPPORTED_RELICS = frozenset(
    """WUPPY TUNGSTEN_ROD BEATING_REMNANT ORICHALCUM
    VELVET_CHOKER PEN_NIB NUNCHAKU HAPPY_FLOWER CHEMICAL_X AKABEKO""".split()
)
END_HOOKS = (
    "ModifyHpLost",
    "ModifyDamageCap",
    "BeforeDamageReceived",
    "AfterDamageReceived",
    "AfterDamageGiven",
    "ModifyPreBlockDamageTarget",
    "ModifyUnblockedDamageTarget",
    "ShouldDie",
    "BeforeDeath",
    "AfterDeath",
    "AfterBlock",
    "ShouldClearBlock",
    "BeforeSideTurn",
    "AfterSideTurn",
    "ShouldTakeExtraTurn",
    "AfterPlayerTurnStart",
    "AfterCurrentHpChanged",
)
PLAY_HOOKS = (
    "ModifyDamage",
    "ModifyBlock",
    "ModifyCardPlayCount",
    "AfterCardPlayed",
    "BeforeCardPlayed",
    "ModifyPowerAmount",
    "AfterPowerAmountChanged",
    "ShouldPlay",
    "TryModifyEnergyCost",
    "AfterEnergySpent",
    "ModifyXValue",
)


def unmodeled_hooks(board):
    for root in board:
        for r in (root, *root.children):
            if r.role not in {"relic", "player_power", "enemy_power"}:
                continue
            name = r.identity.split(".")[-1]
            if (
                name in SUPPORTED_RELICS
                if r.role == "relic"
                else name.removesuffix("_POWER") in SUPPORTED_POWERS
            ):
                continue
            if r.identity not in CATALOG:
                raise combat.Unknown("unreviewed_hook")
            # Current costs and target previews already include these modifiers.
            # Mask dependencies where an applier can die before a later hit.
            if r.role == "player_power" and name == "TANGLED_POWER":
                continue
            if r.role == "player_power" and name == "SHRINK_POWER":
                if sum(x.role == "enemy" for x in board) != 1:
                    yield "shrink_applier"
                continue
            if r.role == "enemy_power" and name == "SLOW_POWER":
                yield "changing_slow"
                continue
            if name in {"DEBILITATE_POWER", "CRUELTY_POWER"}:
                raise combat.Unknown("modifier." + r.identity)
            for h in CATALOG[r.identity].get("hooks", ()):
                if h.startswith(END_HOOKS):
                    raise combat.Unknown("end_hook." + r.identity)
                if h.startswith(PLAY_HOOKS):
                    yield "action_hook." + r.identity


def snapshot(board, state, facts):
    player, p, relics = player_body(board, facts)
    if any("hp" not in r.fields for r in board if r.role == "enemy"):
        raise combat.Unknown("enemy_hp")
    indices = [
        i
        for i, r in enumerate(board)
        if r.role == "enemy" and r.fields.get("hp", 0) > 0 and not r.fields.get("is_reviving")
    ]
    if facts.attack_order:
        offsets = {
            public._index(raw, i): i + 1
            for i, raw in enumerate(state["enemies"])
            if i + 1 in indices
        }
        if (
            len(set(facts.attack_order)) != len(indices)
            or len(facts.attack_order) != len(indices)
            or set(offsets) != set(facts.attack_order)
        ):
            raise ValueError("Invalid execution order")
        indices = [offsets[i] for i in facts.attack_order]

    def counter(key, threshold):
        if key not in relics:
            return None
        f = values(relics[key])
        if f.get("rule.threshold", threshold) != threshold:
            raise ValueError("Inconsistent counter threshold")
        if "rule.remaining" in f:
            remaining = scalar(f["rule.remaining"])
            if not 1 <= remaining <= threshold:
                raise combat.Unknown("counter_range")
            return remaining
        if "counter" in f:
            counter = scalar(f["counter"])
            if not 0 <= counter < threshold and key != "RELIC.VELVET_CHOKER":
                raise combat.Unknown("counter_range")
            return threshold - counter
        return None

    ticks = {}
    hand = [r for r in board if r.role == "hand"]
    for i, (r, raw) in enumerate(zip(hand, state["hand"], strict=True)):
        idx = public._index(raw, i)
        if r.identity == "CARD.REGRET":
            ticks[idx] = (-1, True)
        elif r.identity in {
            "CARD.BURN",
            "CARD.DECAY",
            "CARD.WITHER",
            "CARD.INFECTION",
            "CARD.TOXIC",
            "CARD.BECKON",
            "CARD.BAD_LUCK",
        }:
            unblocked = r.identity in {"CARD.BECKON", "CARD.BAD_LUCK"}
            stat = "hploss" if unblocked else "damage"
            if r.identity == "CARD.WITHER" and "stats.damage" not in values(r):
                raise combat.Unknown("wither_damage")
            ticks[idx] = (
                scalar(
                    values(r).get(
                        "stats." + stat, variant(r.identity, r.prior.level)["stats"][stat]
                    )
                ),
                unblocked,
            )
    if facts.status_order is not None:
        if set(facts.status_order) != ticks.keys() or len(facts.status_order) != len(ticks):
            raise ValueError("Invalid status order")
        ticks = [ticks[k] for k in facts.status_order]
    elif len(set(ticks.values())) > 1 and (
        player.buffer or player.slippery or player.hooks or player.hard or player.shell is not None
    ):
        raise combat.Unknown("status_order")
    else:
        ticks = sorted(ticks.values())
    ctx = board[0].fields
    cap = counter("RELIC.VELVET_CHOKER", 6)
    fight = combat.Fight(
        player,
        tuple(body(board[j]) for j in indices),
        tuple(stream(board[j], facts.intent_stage) for j in indices),
        energy=scalar(ctx.get("energy", 0)),
        stars=scalar(ctx.get("stars", 0)),
        free=(p["free_skill"], p["free_attack"], p["free_power"]),
        burst=p["burst"],
        vigor=p["vigor"],
        nib=counter("RELIC.PEN_NIB", 10),
        nunchaku=counter("RELIC.NUNCHAKU", 10),
        flower=counter("RELIC.HAPPY_FLOWER", 3),
        order_known=facts.attack_order is not None,
        status_ticks=tuple(ticks),
        hand_size=len(state["hand"]),
        fan_of_knives=bool(p["fan_of_knives"]),
        plays_left=None if cap is None else max(cap, 0),
    )
    return fight, indices, relics


# Catalog mechanisms that are sufficient to resolve a complete play. New
# operations must supply ordering and live preview semantics before admission.
OPS = {
    **{
        key[5:]: "damage" if key.startswith("CARD.STRIKE_") else "block"
        for key, m in CATALOG.items()
        if key.startswith(("CARD.STRIKE_", "CARD.DEFEND_")) and m["rarity"] == "Basic"
    },
    "DEFLECT": "block",
    "PREPARED": "draw discard",
    "ESCAPE_PLAN": "conditional_draw",
    "DASH": "block damage",
    "DAGGER_SPRAY": "damage",
    "NEUTRALIZE": "damage weak",
    "LEG_SWEEP": "block weak",
    "DEADLY_POISON": "poison",
    "POISONED_STAB": "damage poison",
    "CLOAK_AND_DAGGER": "block shivs",
    "BLADE_DANCE": "shivs",
    "ADRENALINE": "energy draw",
    "OUTMANEUVER": "next",
    "BACKFLIP": "block draw",
    "ACROBATICS": "draw discard",
    "SURVIVOR": "block discard",
    "SHIV": "damage",
    "BURST": "burst",
    "MALAISE": "malaise",
    "SKEWER": "damage skewer",
    "DINGY_DAGGER": "damage",
    "EXPOSE": "strip vulnerable",
    "STRANGLE": "damage strangle",
    "POUNCE": "damage free_skill",
    "SYNTHESIS": "damage free_power",
    "UNRELENTING": "damage free_attack",
    "FOOTWORK": "dexterity",
    "CALTROPS": "thorns",
    "FINESSE": "block draw",
    "FIRE_POTION": "damage",
    "BLOCK_POTION": "block",
    "ENERGY_POTION": "energy",
    "POISON_POTION": "poison",
    "WEAK_POTION": "weak",
}


def operation(row, target, indices, fight, relics):
    name = row.identity.split(".")[1]
    if name not in OPS:
        raise combat.Unknown("unresolved_operation")
    if any(c.role == "deck_modifier" for c in row.children):
        raise combat.Unknown("modified_card")
    ops = OPS[name].split()
    potion = row.role == "potion"
    model = CATALOG[row.identity]
    axis = 0 if potion else ("Skill", "Attack", "Power").index(model["type"])
    f = values(row)
    v = variant(row.identity, row.prior.level)
    stats = dict(v.get("stats", {}))
    stats.update({k.split(".")[1]: x for k, x in f.items() if k.startswith(("vars.", "stats."))})
    if f.get("stars_x"):
        raise combat.Unknown("star_x")
    cost = 0 if potion else scalar(f.get("pre_waiver_cost", f.get("payable_cost", v["cost"])))
    if fight.free[axis] and not potion and "pre_waiver_cost" not in f and v["cost"] and not v["x"]:
        raise combat.Unknown("pre_waiver_cost")
    if model.get("target") == "AllEnemies" or (name == "SHIV" and fight.fan_of_knives):
        targets = tuple(range(len(indices)))
    elif target >= 0:
        targets = (indices.index(target),)
    else:
        targets = ()
    previews = {p.target: p.fields for p in row.children if p.role == "preview"}
    repeat = previews.get(target, {}).get("play_count", f.get("play_count", 1))
    if fight.burst and axis == 0 and not potion and "play_count" in (previews.get(target, {}) | f):
        repeat -= 1
        if repeat < 1:
            raise combat.Unknown("play_count")
    hits = scalar(stats.get("calculatedhits", stats.get("hitcount", 1)))
    bonus = 2 * int("RELIC.CHEMICAL_X" in relics)
    amounts = []
    preview = False
    if "damage" in ops:
        if not targets:
            raise combat.Unknown("target")
        if "RELIC.PEN_NIB" in relics and fight.nib is None:
            raise combat.Unknown("pen_nib_counter")
        target_data = [previews.get(indices[j], {}) for j in targets]
        preview = all("damage" in x for x in target_data)
        if not preview and any("damage" in x for x in target_data):
            raise combat.Unknown("partial_target_preview")
        for data in target_data:
            if "repeat" in data or f.get("repeat") is not None:
                raise combat.Unknown("repeat_units")
            if preview:
                amount = scalar(data["damage"])
            elif "calculateddamage" in stats and not potion:
                raise combat.Unknown("calculated_damage_units")
            elif not potion and VOCAB["stats_mode:displayed"] in row.tags and "stats.damage" in f:
                if "base_stats.damage" not in f:
                    raise combat.Unknown("damage_stage")
                amount = scalar(f["base_stats.damage"])
            elif "damage" in stats:
                amount = scalar(stats["damage"])
            else:
                raise combat.Unknown("damage_preview")
            n = fight.energy + bonus if "skewer" in ops else hits
            if "hits" in data and data["hits"] != n:
                raise ValueError("Conflicting hit count")
            if data.get("total_damage", amount * n) != amount * n:
                raise ValueError("Inconsistent resolution total")
            amounts.append(amount)
    statuses = []
    for attr in ("weak", "poison", "vulnerable", "strangle"):
        if attr in ops:
            statuses.append((attr, scalar(stats["power" if "strip" in ops else attr + "power"])))
    block_preview = "calculatedblock" in stats or (
        VOCAB["stats_mode:displayed"] in row.tags and "stats.block" in f
    )
    return combat.Play(
        cost,
        axis,
        block=scalar(stats.get("calculatedblock", stats.get("block", 0))) if "block" in ops else 0,
        block_base="block" in ops and not potion and not block_preview,
        block_basis=fight.player.dexterity if block_preview else None,
        grant=tuple(int(k in ops) for k in ("free_skill", "free_attack", "free_power")),
        thorns=scalar(stats["thornspower"]) if "thorns" in ops else 0,
        dexterity=scalar(stats["dexteritypower"]) if "dexterity" in ops else 0,
        targets=targets,
        amounts=tuple(amounts),
        hits=hits,
        repeats=repeat,
        energy=scalar(stats["energy"]) if "energy" in ops else 0,
        next_energy=scalar(stats["energy"]) if "next" in ops else 0,
        stars=max(0, scalar(f.get("star_cost", 0))),
        replay=scalar(stats["skills"]) if "burst" in ops else 0,
        statuses=tuple(statuses),
        x=next((op for op in ops if op in ("skewer", "malaise")), ""),
        bonus=bonus + int("malaise" in ops and row.prior.level > 0),
        draw=scalar(stats["cards"]) if "draw" in ops else int("conditional_draw" in ops),
        discard=scalar(stats["cards"]) if name == "PREPARED" else int("discard" in ops),
        shivs=scalar(stats["cards"]) if "shivs" in ops else 0,
        remove_block="strip" in ops,
        strip_artifact="strip" in ops,
        preview=preview,
        basis=tuple(combat.basis(fight, i) for i in targets),
        potion=potion,
        key=row.identity,
    )


def annotated(row, fields, reasons, hp):
    return replace(
        calc_fields(row, dict(fields, valid=not reasons), current_hp=hp),
        reasons=tuple(sorted(set(reasons))),
    )


def calculate_combat(decision, state, facts, fast=None):
    annotate = fast.annotated if fast else annotated
    board = list(decision.board)
    menu = list(decision.menu)
    try:
        if fast:
            unsupported, fight, indices, relics, player_powers, hand = fast.snapshot(
                board, state, facts
            )
        else:
            unsupported = sorted(set(unmodeled_hooks(board)))
            fight, indices, relics = snapshot(board, state, facts)
            player_powers = powers(next(r for r in board if r.role == "player").children)
    except combat.Unknown as exc:
        board[0] = annotate(board[0], {}, [str(exc)], None)
        return replace(
            decision,
            board=tuple(board),
            menu=tuple(annotate(r, {}, [str(exc)], None) for r in menu),
        )
    hp = fight.player.hp
    simple = fast and fast.simple(fight)
    try:
        poisoned = fight.enemies if simple else combat.start_enemy_turn(fight)[1]
        if not poisoned and indices:
            raise combat.Unknown("terminal_before_poison")
        for k, enemy in zip(indices, poisoned, strict=True):
            board[k] = (fast.poison if fast else enrich)(
                board[k], dict(hp_after_poison=enemy.hp, poison_kills_eot=not enemy.hp)
            )
    except combat.Unknown as exc:
        for k in indices:
            board[k] = replace(board[k], reasons=(str(exc),))
    base = {}
    reasons = set()
    try:
        base = fast.end(fight) if simple else end_projection(fight, hp)
    except combat.Unknown as exc:
        reasons.add(str(exc))
    groups = defaultdict(list)
    duplicates = {}
    misses = set()
    slow = "changing_slow" in unsupported
    if slow:
        unsupported.remove("changing_slow")
        misses.add("changing_slow")
    for i, (r, (a, b)) in enumerate(zip(menu, decision.refs, strict=True)):
        if r.role == "end_turn":
            menu[i] = annotate(r, base, reasons, hp)
            continue
        if r.role == "discard_potion":
            menu[i] = (
                fast.discard(r) if fast else calc_macro.attach(r, "shop", dict(potion_delta=-1))
            )
            continue
        fields = {}
        why = []
        try:
            if unsupported:
                raise combat.Unknown(unsupported[0])
            if (
                "RELIC.NUNCHAKU" in relics
                and fight.nunchaku is None
                and CATALOG[board[a].identity].get("type") == "Attack"
            ):
                raise combat.Unknown("nunchaku_counter")
            op = (fast.operation if simple else operation)(board[a], b, indices, fight, relics)
            if player_powers["shrink"] and ((op.amounts and not op.preview) or op.shivs):
                raise combat.Unknown("shrink_preview")
            if player_powers["tangled"] and op.shivs:
                raise combat.Unknown("generated_cost")
            # Slow increments after each card. Only the first resolution
            # has a verified multiplier, so do not feed it into a later plan.
            if slow and op.amounts and (not op.preview or op.repeats != 1 or op.hits != 1):
                raise combat.Unknown("changing_slow")
            if r.role == "play_card" and not slow:
                groups[a].append(op)
            if simple and (prior := duplicates.get((id(r), op))) is not None:
                menu[i] = prior
                continue
            if simple and (direct := fast.outcome(fight, op, base)) is not None:
                fields, why = direct
                if why and r.role == "play_card":
                    misses.update(why)
                menu[i] = annotate(r, fields, why, hp)
                duplicates[id(r), op] = menu[i]
                continue
            step = combat.play(fight, op)
            if step is None:
                raise combat.Unknown("resource_contract")
            after, fields = step
            if op.replay or any(op.grant):
                axis = 0 if op.replay else op.grant.index(1)
                fields["eligible_followups"] = sum(
                    j != a
                    and c.role == "hand"
                    and CATALOG.get(c.identity, {}).get("type")
                    == ("Skill", "Attack", "Power")[axis]
                    for j, c in enumerate(board)
                )
                if op.replay:
                    fields["replay_expires_eot"] = True
            if op.discard:
                raise combat.Unknown("discard_choice")
            if op.draw:
                if op.key == "CARD.ESCAPE_PLAN":
                    fields.pop("block_gained", None)
                raise combat.Unknown("hidden_draw")
            fields.update(end_projection(after, hp))
            if base:
                fields["action_saves_hp"] = base["hp_loss"] - fields["hp_loss"]
                fields["action_stops_damage"] = base["incoming_damage"] - fields["incoming_damage"]
            else:
                why.extend(reasons)
        except combat.Unknown as exc:
            why.append(str(exc))
            if r.role == "play_card":
                misses.add(str(exc))
        menu[i] = annotate(r, fields, why, hp)
    if fast:
        playable, blocked = hand
    else:
        playable = sum(r.role == "hand" and bool(r.fields.get("can_play")) for r in board)
        blocked = (
            r
            for r in board
            if r.role == "hand"
            and not r.fields.get("can_play")
            and not r.fields.get("is_unplayable")
        )
    if any(
        r.identity in CATALOG and "Unplayable" not in variant(r.identity, r.prior.level)["keywords"]
        for r in blocked
    ) and any(v.energy or any(v.grant) for vs in groups.values() for v in vs):
        misses.add("future_legality")
    if "RELIC.NUNCHAKU" in relics and fight.nunchaku is None:
        misses.add("nunchaku_counter")
    if "RELIC.VELVET_CHOKER" in relics and fight.plays_left is None:
        misses.add("play_cap")
        groups.clear()
    search = (facts.search or combat.coupled_search)(fight, groups.values(), unknown=misses)
    fields = dict(
        base,
        **search.fields,
        living=len(indices),
        attacking=sum(map(bool, fight.intents)),
        playable=playable,
        search_nodes=search.nodes,
        exhausted="search_cap" in search.reasons,
    )
    # Independent additive marginals survive search exhaustion. Damage is
    # additive only when no target can die and no prevention can change.
    variants = [v for vs in groups.values() for v in vs]
    if (
        not misses
        and all(
            not (
                v.energy
                or v.x
                or v.replay
                or v.stars
                or v.statuses
                or v.repeats != 1
                or v.shivs
                or v.draw
                or v.discard
                or v.hp_cost
                or v.dexterity
                or v.thorns
                or any(v.grant)
            )
            for v in variants
        )
        and not (
            fight.burst
            or fight.plays_left is not None
            or fight.nunchaku
            or fight.nib
            or fight.vigor
            or any(e.thorns or e.flame or e.strangle for e in fight.enemies)
        )
        # Without exhaustion or unknowns the fixed-cost BFS already explored
        # every affordable prefix, including all independent additive maxima.
        and not (
            simple
            and not search.reasons
            and all(fast.fixed(fight, v) is not None for v in variants)
        )
    ):
        independent = [
            [
                replace(
                    v,
                    block=max(0, v.block + fight.player.dexterity)
                    * (3 if fight.player.frail else 4)
                    // 4,
                    block_base=False,
                )
                if v.block_base
                else v
                for v in group
            ]
            for group in groups.values()
        ]
        block, damage = combat.additive_dp(independent, fight.energy, fight.free)
        if (
            not any(v.amounts for v in variants)
            or all(e.hp > damage and not e.intangible for e in fight.enemies)
            and all(v.preview for v in variants if v.amounts)
        ):
            fields.update(hand_max_block=block, hand_max_damage=damage)
    board[0] = annotate(board[0], fields, reasons.union(search.reasons), hp)
    return replace(decision, board=tuple(board), menu=tuple(menu))


def end_projection(fight, hp):
    values = combat.end_turn(fight).fields(hp)
    if fight.flower is not None:
        values["next_turn_energy_bonus"] = fight.next_energy + int(fight.flower == 1)
    return values
