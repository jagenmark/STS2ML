"""Versioned public combat projection. Only this module reads the observation."""
from dataclasses import dataclass, field, replace

SCHEMA = 1
HAND_CAP = 10
Powers = tuple[tuple[str, int], ...]
CARD_STATS = (
    "afterimagepower", "block", "blur", "bufferpower", "cards", "damage", "energy",
    "poisonpower", "repeat", "skills", "strengthloss", "vulnerablepower", "weakpower",
)
RESILIENT_CARD_STATS = (
    *CARD_STATS,
    "calculatedblock", "calculateddamage", "calculatedhits", "dexteritypower", "hits",
    "strengthpower", "thornspower",
)
POTION_STATS = (
    "Block", "Cards", "Damage", "DexterityPower", "Energy", "IntangiblePower",
    "PlatingPower", "PoisonPower", "StrengthPower", "ThornsPower", "VulnerablePower", "WeakPower",
)
RELIC_STATS = ("Block", "Cards", "Damage", "DexterityPower", "Energy", "ExtraDamage", "StrengthPower", "Turns")


class Unsupported(ValueError):
    """The projection or a transition lacks a qualified public rule."""


def entry(value):
    return value.split(".", 1)[-1]


def integer(value):
    if type(value) not in (int, float) or int(value) != value:
        raise Unsupported("nonintegral public value")
    return int(value)


def numbers(values, keys):
    values = values or {}
    return tuple((name.lower(), integer(values[name])) for name in keys if name in values)


def power(powers, name):
    for key, value in powers:
        if key == name:
            return value
    return 0


def set_power(powers, name, value):
    if not value and not power(powers, name):
        return powers
    return tuple(sorted((*((key, n) for key, n in powers if key != name),
                         *(((name, value),) if value else ()))))


def add_power(powers, name, amount):
    return set_power(powers, name, power(powers, name) + amount)


@dataclass(frozen=True, slots=True, order=True)
class Variant:
    name: str
    kind: str
    cost: int
    target: str
    upgrade: int = 0
    keywords: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    modifier: tuple[tuple[str, str, int], ...] = ()
    stats: Powers = ()
    free_skill_cost: int = -1
    bullet_time_free: bool = False
    # Native hand stats are resolved previews. Pile stats are unmodified base values.
    stats_are_preview: bool = field(default=False, repr=False)
    damage_by_target: tuple[tuple[int, int, int], ...] = field(default=(), repr=False)
    pending_sly_slot: int = field(default=-1, repr=False)
    block_preview: tuple[int, ...] = field(default=(), repr=False)
    attack_preview: tuple[int, ...] = field(default=(), repr=False)
    target_previews: tuple[tuple[int, ...], ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class Card:
    slot: int
    variant: Variant


@dataclass(frozen=True, slots=True)
class Potion:
    slot: int
    name: str
    target: str
    usable: bool
    stats: Powers = ()


@dataclass(frozen=True, slots=True)
class Relic:
    name: str
    counter: int | None
    used: bool
    stats: Powers = ()
    status: str = "Normal"
    stacks: int = 1


@dataclass(frozen=True, slots=True)
class Intent:
    kind: str
    damage: int | None = None
    hits: int = 1


@dataclass(frozen=True, slots=True)
class Enemy:
    slot: int
    name: str
    hp: int
    max_hp: int
    block: int
    powers: Powers
    intents: tuple[Intent, ...]
    # Root modifiers identify the meaning of the rounded public attack preview.
    preview_strength: int
    preview_weak: bool
    attack_delta: int = 0
    v91_moves: tuple[str, ...] = ()
    v91_previous: tuple[str, ...] = ()
    slow_plays: int = 0
    shell_damage: int = 0
    skittish_used: bool = False
    stolen_gold: int = 0
    spawn_hp_min: int = 0
    reattach_due: bool = False


@dataclass(frozen=True, slots=True)
class Play:
    card: Card
    target: int = -1
    x: int = 0
    replay: bool = False


@dataclass(frozen=True, slots=True)
class Effect:
    kind: str
    amount: int = 0
    play: Play | None = None
    slots: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Prompt:
    operation: str
    candidates: tuple[int, ...]
    minimum: int
    maximum: int


@dataclass(frozen=True, slots=True)
class DrawEffect:
    source: str
    skill_block: Variant | None = None
    retain: bool = False


@dataclass(frozen=True, slots=True)
class Boundary:
    reason: str
    count: int = 0
    shuffle: bool = False
    draw_effect: DrawEffect | None = None


@dataclass(frozen=True, slots=True)
class Move:
    kind: str
    slot: int = -1
    target: int = -1
    selection: tuple[int, ...] = ()


END_TURN = Move("end_turn")


@dataclass(frozen=True, slots=True)
class State:
    hp: int
    max_hp: int
    block: int
    energy: int
    max_energy: int
    round: int
    act: int
    room: str
    powers: Powers
    enemies: tuple[Enemy, ...]
    hand: tuple[Card, ...]
    draw: tuple[Variant, ...] = ()
    discard: tuple[Variant, ...] = ()
    exhaust: tuple[Variant, ...] = ()
    play: tuple[Variant, ...] = ()
    potions: tuple[Potion, ...] = ()
    relics: tuple[Relic, ...] = ()
    next_slot: int = 0
    preview_vulnerable: bool = False
    preview_intangible: bool = False
    prompt: Prompt | None = None
    queue: tuple[Effect, ...] = ()
    boundary: Boundary | None = None
    outcome: str = ""  # victory, dead, completed, or escaped
    spent: int = 0
    schema: int = SCHEMA
    floor: int = 0
    seal_gold: int = 0
    additional_public_energy: int = 0
    late: bool = False
    facing: int = -1
    preview_facing: int = -1
    sloth_plays: int = -1
    right_hand_return: bool = False
    bound_used: bool = False
    aeon_plays: int = -1
    curse_number: int = -1
    curse_options: tuple = ()
    tender_plays: int = -1
    reattach_pending: bool = True
    remnant_floor: int | None = None
    v61_rules: bool = False
    kaiser_v63: bool = False
    puzzle_triggered: bool = False
    melted_fan: bool = False
    silent_cards_v66: bool = False
    silent_cards_v67: bool = False
    attacks_this_turn: int = -1
    discards_this_turn: int = -1
    draws_this_combat: int = -1
    shivs_this_turn: int = -1
    nightmare_card: Variant | None = None
    melted_slots: tuple[tuple[int, Relic], ...] = ()
    resilient_v72: bool = False
    spent_cost: float = 0.0
    encounters_complete_v91: bool = False
    combat_bugs_v91b: bool = False
    combat_ascension: int = 10
    card_fidelity_v91b: bool = False
    draw_select_v91b_v2: bool = False

    @property
    def hallway(self):
        return self.late and self.act == 2 and self.room in ("Monster", "Elite")


@dataclass(frozen=True, slots=True)
class Projection:
    state: State
    hand_indices: tuple[int, ...]
    enemy_indices: tuple[int, ...]
    potion_indices: tuple[int, ...]
    prompt_indices: tuple[int, ...]
    playable: tuple[bool, ...]
    # Kept outside the state hash used for continuation deduplication.
    formation: tuple[str, ...]


def _resilient_numbers(values, keys):
    values = values or {}
    out = []
    for name in keys:
        if name in values:
            val = values[name]
            if type(val) in (int, float) and int(val) == val:
                out.append((name.lower(), int(val)))
    return tuple(out)


def block_preview(powers, relics):
    vambrace = any(r.name == "VAMBRACE" and r.status == "Active" and not r.used for r in relics)
    return (power(powers, "DEXTERITY"), bool(power(powers, "FRAIL")), power(powers, "SHADOWMELD"), vambrace)


def attack_preview(powers, relics):
    return (
        *(power(powers, name) for name in ("STRENGTH", "WEAK", "SHRINK", "TRACKING", "DOUBLE_DAMAGE",
                                          "VIGOR", "GIGANTIFICATION")),
        any(r.name == "PEN_NIB" and r.counter == 9 and not r.used for r in relics),
        any(r.name == "AKABEKO" and r.status == "Active" and not r.used for r in relics),
    )


def target_preview(enemy):
    return (enemy.slow_plays, *(power(enemy.powers, name) for name in (
        "VULNERABLE", "WEAK", "SOAR", "FLUTTER", "INTANGIBLE",
    )))


def _with_preview_context(variant, block, attack, targets):
    keys = {name for name, _ in variant.stats}
    changes = {}
    if keys & {"block", "calculatedblock"}:
        changes["block_preview"] = block
    if variant.damage_by_target or keys & {"damage", "calculateddamage"}:
        changes.update(attack_preview=attack, target_previews=targets)
    return replace(variant, **changes) if changes else variant


def _variant(card, *, pile=False, resilient=False, card_fidelity=False, living_slots=()):
    flags = tuple(key for key in ("costs_x", "stars_x", "exhaust_on_next_play",
                                  "retain_this_turn", "sly_this_turn") if card.get(key))
    star = integer(card.get("star_cost", -1))
    if star > 0:
        flags += ("star_cost",)
    modifiers = []
    for key in ("enchantment_state", "affliction_state"):
        if modifier := card.get(key):
            modifiers.append((key, entry(modifier["id"]), integer(modifier.get("amount", 0))))
    for key in ("enchantment", "affliction"):
        if card.get(key) and not card.get(f"{key}_state"):
            modifiers.append((key, "unqualified", 0))
    stats = (
        numbers(card.get("stats"), CARD_STATS)
        if pile
        else (_resilient_numbers(card.get("stats"), RESILIENT_CARD_STATS) if resilient else ())
    )
    preview = card_fidelity and not pile and resilient
    damage_by_target = tuple(
        (living_slots[index], integer(row["damage"]), integer(row.get("repeat", 1)))
        for row in card.get("damage_by_target") or ()
        if "damage" in row and 0 <= (index := integer(row["target_index"])) < len(living_slots)
    ) if preview else ()
    return Variant(entry(card["id"]), card["type"], integer(card["cost"]), card["target_type"],
                   integer(card.get("upgrades", 0)), tuple(sorted(card.get("keywords") or ())),
                   flags, tuple(modifiers), stats, stats_are_preview=preview, damage_by_target=damage_by_target)


def _powers(rows):
    # The host's list order can be relevant to hooks. The qualified subset uses
    # explicit priorities, and disallows duplicate owners with indistinct IDs.
    result = tuple(sorted((entry(row["id"]).removesuffix("_POWER"), integer(row["amount"]))
                          for row in rows or ()))
    if len({name for name, _ in result}) != len(result):
        raise Unsupported("duplicate power")
    return result


def _indices(rows):
    indices = tuple(integer(row["index"]) for row in rows)
    if len(set(indices)) != len(indices):
        raise Unsupported("duplicate physical index")
    return indices


def project(public, *, late_prompts=False, silent_cards_v66=False, silent_cards_v67=False, melted_relics=(),
            resilient_v72=False, encounters_complete_v91=False, combat_bugs_v91b=False,
            card_fidelity_v91b=False, draw_select_v91b_v2=False, reattach_phases=()):
    """Read explicit fields only, with stable local slots and unordered piles."""
    silent_cards_v66 = silent_cards_v66 or silent_cards_v67
    decision = public["decision"]
    is_prompt = decision == "card_select"
    if is_prompt and public.get("in_combat"):
        view = public["combat_state"]
    elif decision == "combat_play":
        view = public
    else:
        raise Unsupported("decision")
    if view.get("observation_version") != 2 or view.get("pile_order") != "unordered":
        raise Unsupported("observation schema")
    if view.get("orbs") and not resilient_v72:
        raise Unsupported("active orb")
    if (view.get("osty") or {}).get("alive") and not resilient_v72:
        raise Unsupported("living Osty")
    player, ctx = view["player"], view["context"]
    hand = view["hand"]
    if len(hand) > HAND_CAP:
        raise Unsupported("hand capacity")
    enemy_rows = view["enemies"]
    enemies = []
    for slot, row in enumerate(enemy_rows):
        powers = _powers(row.get("powers"))
        intents = tuple(Intent(intent["type"], integer(intent["damage"]) if "damage" in intent
                               else None, integer(intent.get("hits", 1)))
                        for intent in row.get("intents") or ())
        enemies.append(Enemy(slot, entry(row["id"]), integer(row["hp"]), integer(row["max_hp"]),
                             integer(row.get("block", 0)), powers, intents,
                             power(powers, "STRENGTH"), power(powers, "WEAK") > 0))
    piles = []
    for key in ("draw", "discard", "exhaust", "play"):
        zone = tuple(sorted(_variant(card, pile=True) for card in view[f"{key}_pile"]))
        if integer(view.get(f"{key}_pile_count", len(zone))) != len(zone):
            raise Unsupported(f"{key} pile count")
        piles.append(zone)
    potion_rows = player["potions"]
    _res_potions = (
        "FLEX_POTION", "REGEN_POTION", "CUNNING_POTION", "POWDERED_DEMISE",
        "FYSH_OIL", "FORTIFIER", "POTION_SHAPED_ROCK", "POTION_OF_BINDING",
        "LUCKY_TONIC", "MAZALETHS_GIFT", "SHACKLING_POTION", "RADIANT_TINCTURE",
        "CLARITY", "CURE_ALL", "SHIP_IN_A_BOTTLE", "AMBERGRIS", "FRUIT_JUICE", "FOUL_POTION",
    )
    potions = tuple(Potion(slot, entry(p["id"]), p["target_type"], p["can_use"],
                           _resilient_numbers(
                               p.get("vars"),
                               (*POTION_STATS, "Repeat", "RegenPower", "Demise", "BufferPower",
                                "RitualPower", "RadiancePower", "ClarityPower", "HealPercent", "MaxHp"),
                           )
                           if resilient_v72 and entry(p["id"]) in _res_potions
                           else numbers(p.get("vars"), (*POTION_STATS, "Repeat") if (late_prompts or silent_cards_v66 or resilient_v72) and
                                        entry(p["id"]) == "STABLE_SERUM" else POTION_STATS))
                    for slot, p in enumerate(potion_rows))
    relics = tuple(Relic(entry(r["id"]), integer(r["counter"]) if r.get("counter") is not None else None,
                         bool(r.get("is_used_up")),
                         (_resilient_numbers(r.get("vars"), RELIC_STATS) if resilient_v72 else numbers(r.get("vars"), RELIC_STATS)),
                         r.get("status", "Normal"),
                         integer(r.get("stack_count", 1))) for r in player.get("relics", ()))
    powers = _powers(view.get("player_powers"))
    living_slots = tuple(e.slot for e in enemies if e.hp > 0) if card_fidelity_v91b else ()
    state = State(integer(player["hp"]), integer(player["max_hp"]), integer(player.get("block", 0)),
                  integer(view["energy"]), integer(view["max_energy"]), integer(view["round"]),
                  integer(ctx["act"]), ctx["room_type"], powers, tuple(enemies),
                  tuple(Card(i, _variant(card, resilient=resilient_v72, card_fidelity=card_fidelity_v91b,
                                         living_slots=living_slots)) for i, card in enumerate(hand)),
                  *piles, potions, relics, len(hand), power(powers, "VULNERABLE") > 0,
                  power(powers, "INTANGIBLE") > 0, floor=integer(ctx.get("floor", 0)),
                  seal_gold=integer(player["gold"]) if any(r.name == "SEAL_OF_GOLD" for r in relics) else 0,
                  resilient_v72=resilient_v72, card_fidelity_v91b=card_fidelity_v91b,
                  draw_select_v91b_v2=draw_select_v91b_v2)
    if silent_cards_v67 and melted_relics:
        # CombatState omits melted relics from hooks. Keep their exported counters
        # separately so the native oracle still checks every physical relic slot.
        melted = tuple((i, r) for i, r in enumerate(relics) if r.name in melted_relics)
        if len({r.name for _, r in melted}) != len(melted):
            raise Unsupported("ambiguous melted relic copy")
        state = replace(state, relics=tuple(r for r in relics if r.name not in melted_relics), melted_slots=melted)
    if silent_cards_v66:
        from .silent_cards import history_counts
        state = replace(state, silent_cards_v66=True, silent_cards_v67=silent_cards_v67, **history_counts(hand, state))
    if encounters_complete_v91:
        from . import encounters_v91

        if any(e.name in encounters_v91.PROFILES for e in state.enemies):
            state = encounters_v91.project(state, public, view)
    if combat_bugs_v91b:
        from . import encounters_v91b

        witness_view = view
        if draw_select_v91b_v2 and is_prompt and not view.get("public_combat_history"):
            witness_view = {**view, "public_combat_history": public.get("public_combat_history")}
        state = encounters_v91b.project(state, witness_view, reattach_phases)
    if card_fidelity_v91b and draw_select_v91b_v2 and resilient_v72:
        context = (block_preview(powers, state.relics), attack_preview(powers, state.relics),
                   tuple(target_preview(e) for e in state.enemies))
        state = replace(state, hand=tuple(Card(c.slot, _with_preview_context(c.variant, *context)) for c in state.hand))
    prompt_indices = ()
    if late_prompts and not combat_bugs_v91b and state.act == 2 and state.room == "Elite" and any(
            e.name.startswith("DECIMILLIPEDE_SEGMENT_") for e in enemies):
        history = view.get("public_combat_history") or ()
        # A segment which was alive at this turn's public opening can miss
        # its first move. An earlier knockout might already be due to revive.
        names = {e.name for e in enemies if e.hp > 0}
        if history and history[-1].get("round") == state.round:
            names = {entry(e["id"]) for e in history[-1]["enemies"] if e["hp"] > 0}
        state = replace(state, reattach_pending=names != {
            "DECIMILLIPEDE_SEGMENT_FRONT", "DECIMILLIPEDE_SEGMENT_MIDDLE", "DECIMILLIPEDE_SEGMENT_BACK"})
    if late_prompts and tuple(e.name for e in enemies) == ("KNOWLEDGE_DEMON",):
        history = view.get("public_combat_history") or ()
        if ([h.get("round") for h in history] == list(range(1, state.round + 1))
                and all(len(h["enemies"]) == 1 and h["enemies"][0]["id"] == "MONSTER.KNOWLEDGE_DEMON"
                        for h in history)):
            prior = [h["enemies"][0]["intents"] for h in history[:-1]]
            if all(not any(i["type"] == "Stun" for i in intents) for intents in prior):
                state = replace(state, curse_number=sum(intents == [{"type": "Debuff"}] for intents in prior))
    if is_prompt:
        state, prompt_indices = _public_prompt(public, state, late_prompts)
    return Projection(state, _indices(hand), _indices(enemy_rows), _indices(potion_rows), prompt_indices,
                      tuple(card["can_play"] for card in hand),
                      tuple(e.name for e in enemies))


def _public_prompt(public, state, late_prompts=False):
    source = public.get("selection_source") or {}
    card = entry(source.get("id", ""))
    if (late_prompts and source == {"kind": "end_turn"} and len(state.enemies) == 1
            and state.enemies[0].name == "KNOWLEDGE_DEMON" and not state.play
            and public.get("min_select") == public.get("max_select") == 1):
        from .late_encounters import curse_options
        rows = public["cards"]
        for ordinal in range(3):
            options = curse_options(ordinal)
            if len(rows) == 2 and all(entry(row["id"]) == name and
                (row.get("stats") or {}).get(name.lower().replace("_", "") + "power") == amount
                for (name, amount), row in zip(options, rows)):
                return replace(state, prompt=Prompt("KNOWLEDGE_CURSE", (0, 1), 1, 1),
                               curse_number=ordinal, curse_options=options), _indices(rows)
    mittens = (late_prompts and state.round > 1 and source == {"kind": "end_turn"} and not state.play
               and any(r.name == "TOASTY_MITTENS" for r in state.relics)
               and public.get("min_select") == public.get("max_select") == 1)
    tools = (state.silent_cards_v66 and source == {"kind": "end_turn"} and not state.play
             and power(state.powers, "TOOLS_OF_THE_TRADE") and state.round > 1
             and public.get("min_select") == public.get("max_select") == power(state.powers, "TOOLS_OF_THE_TRADE"))
    if tools and mittens:
        raise Unsupported("ambiguous start turn selection")
    if tools:
        card = "TOOLS_OF_THE_TRADE"
    elif mittens:
        card = "TOASTY_MITTENS"
    elif source.get("kind") != "play_card" or (card not in ("SURVIVOR", "ACROBATICS", "PREPARED", "DAGGER_THROW")
                                              and not ((late_prompts or state.silent_cards_v66) and card == "HIDDEN_DAGGERS")
                                              and not (state.silent_cards_v66 and card == "HAND_TRICK")
                                              and not (state.silent_cards_v67 and card == "NIGHTMARE")):
        raise Unsupported("selection operation")
    if not mittens and not tools and (len(state.play) != 1 or state.play[0].name != card):
        raise Unsupported("selection continuation")
    rows = public["cards"]
    candidates = state.hand
    if card == "HAND_TRICK":
        from .silent_cards import hand_trick_slots
        slots = hand_trick_slots(state)
        candidates = tuple(c for c in state.hand if c.slot in slots)
    if len(rows) != len(candidates) or any(
        entry(row["id"]) != c.variant.name or bool(row.get("upgraded")) != bool(c.variant.upgrade)
        for row, c in zip(rows, candidates)
    ):
        raise Unsupported("selection mapping")
    lo, hi = integer(public["min_select"]), integer(public["max_select"])
    if not 0 <= lo <= hi <= len(rows):
        raise Unsupported("selection bounds")
    return replace(state, prompt=Prompt(card, tuple(c.slot for c in candidates), lo, hi)), _indices(rows)


def root_move(projected, kind, args):
    """Translate stamped native arguments without reading stamps or action IDs."""
    target = -1
    if "target_index" in args:
        position = projected.enemy_indices.index(args["target_index"])
        target = tuple(e.slot for e in projected.state.enemies if e.hp > 0)[position]
    if kind == "play_card":
        slot = projected.state.hand[projected.hand_indices.index(args["card_index"])].slot
        return Move(kind, slot, target)
    if kind == "use_potion":
        slot = projected.state.potions[projected.potion_indices.index(args["potion_index"])].slot
        return Move(kind, slot, target)
    if kind in ("select_cards", "skip_select"):
        indices = tuple(map(int, args["indices"].split(","))) if kind == "select_cards" else ()
        return Move("select_cards", selection=tuple(
            projected.state.prompt.candidates[projected.prompt_indices.index(i)] for i in indices))
    if kind == "end_turn":
        return END_TURN
    raise Unsupported("root action")
