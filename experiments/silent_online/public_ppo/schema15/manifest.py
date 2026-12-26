"""Closed public domains and page layouts for the v5 CPU control."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

from . import routes

if "." in __package__:
    from .. import schema14_public as public, schema14_event_rules as events
else:
    import schema14_public as public
    import schema14_event_rules as events

HERE = Path(__file__).parent
VOCAB_SIZE, ID_DIM, LIVE_DIM = 4096, 64, 128
GAME = "179030d0ea0026883465f6ab9dd6c3f2393871a7e96592ea6d9ec0b505ed40f0"


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


EXECUTION_FILES = (
    "search.cpp",
    "forest.h",
    "native.cpp",
    "native_stage.h",
    "native_projection.h",
    "route_kernel.h",
    "schema15_native.cpp",
    "fast_search.py",
    "accelerated.py",
    "native_actor.py",
    "native_build.py",
    "overlap_collect.py",
    "packed_batch.py",
    "model.py",
    "export.py",
    "packed_model.py",
    "packed_credit.py",
    "packed_learner.py",
    "overlap_runner.py",
)


def execution_fingerprint(folder=HERE):
    """Hash named sources with normalized newlines, independent of checkout path."""
    return digest(
        {
            name: hashlib.sha256((folder / name).read_text(encoding="utf8").encode()).hexdigest()
            for name in EXECUTION_FILES
        }
    )


def read(file):
    return json.loads(file.read_bytes())


BASE = read(HERE.parent / "schema10_ids.json")
PATCH = read(HERE.parent / "schema10_ids_v0114.json")
CONTENT = read(HERE.parent / "schema14_vocab_content.json")
EXPORT = read(HERE / "catalog.json")
CATALOG = EXPORT["models"]
RULES = read(HERE / "rules.json")
REGISTRY = frozenset(BASE["models"] + PATCH["append_models"] + CONTENT["extra_models"])
if (
    len(REGISTRY) != 1805
    or PATCH["game_sha256"] != GAME
    or EXPORT["game"] != GAME
    or digest(RULES) != "5933545b94b606d38a944d3bb2faaea4d651f7ed58be2f8cdfc6a79c671c0d64"
    or digest(EXPORT) != "217138fb5878e6b55c80a1e564690752e5f4d2609f752e703fbe167c989bf699"
    or digest([BASE, PATCH, CONTENT])
    != "4fec714307fab23f0c724bd6b5896aa3dd0ab7a89c7e9657a57af510d79da31c"
):
    raise ValueError("Wrong v0.114.0 catalog")
IDENTITIES = (
    REGISTRY
    | set(CATALOG)
    | {
        family.upper() + "." + name
        for family in ("enchantment", "affliction", "orb", "intent")
        for name in CONTENT[family + "s"]
    }
    | {"INTENT.MULTI_ATTACK", "INTENT.STATUS_CARD"}
)

PILES = public._PILES
CARDS = (
    "hand",
    "deck",
    "reward",
    "selectable",
    "shop_card",
    "deck_pool_item",
    "bundle_card",
    "known_draw",
    *PILES,
)
ROLES = (
    *CARDS,
    *"""context player osty player_power enemy_power enemy past_enemy intent enemy_forecast
deck_pool deck_modifier potion relic shop_potion shop_relic orb history map map_node edge root
option alternative bundle event_gain_item event_lose_item binding preview overflow prior""".split(),
)
VERBS = tuple(sorted([*BASE["actions"], "choose_card_reward_alternative"]))
REFERENCES = {
    "play_card": ("hand", (None, "enemy")),
    "use_potion": ("potion", (None, "enemy")),
    "discard_potion": ("potion", (None,)),
    "select_card_reward": ("reward", (None,)),
    "choose_card_reward_alternative": ("alternative", (None,)),
    "select_cards": ("selectable", (None, "selectable")),
    "include_card": ("selectable", (None,)),
    "omit_card": ("selectable", (None,)),
    "select_bundle": ("bundle", (None,)),
    "select_map_node": ("map", (None,)),
    "choose_option": ("option", (None, "relic", "potion")),
    **{"buy_" + kind: ("shop_" + kind, (None,)) for kind in ("potion", "card", "relic")},
    **{
        kind: (None, (None,))
        for kind in ("end_turn", "skip_card_reward", "skip_select", "leave_room", "remove_card")
    },
}
if set(REFERENCES) != set(VERBS):
    raise ValueError("Missing legal reference contract")
PURPOSES = """remove smith upgrade enchant transform duplicate discard combat_upgrade retain copy_next_turn
put_on_draw exhaust autoplay grant_sly grant_ethereal free_this_combat modify_cost_replay fetch_to_hand
choose_add choose_effect""".split()
ITEM_VARS = {}
for family, names in {
    "CARD": "card card1 card2 cursetitle weapontitle shieldtitle resistcurse birdcard toriccard randomcard curse",
    "RELIC": "wingstitle drinkrelicname relicname randomrelic toprelicnew toprelicowned middlerelicnew middlerelicowned bottomrelicnew bottomrelicowned relic",
    "POTION": "potion drinkrandompotion",
    "ENCHANTMENT": "enchantment enchantment1 enchantment2 enchantment3 snakeenchantment enchantmentname",
}.items():
    ITEM_VARS.update(dict.fromkeys(names.split(), family))
RELATIONS = (
    "boss",
    "second_boss",
    "map_boss",
    "source",
    "target",
    "initial_option",
    "selection.enchantment",
    "enchantment",
    "affliction",
    "event",
    "gain",
    "loss",
    *("vars." + k for k in ITEM_VARS),
)
ROOMS = "Ancient Boss Elite Event Map Monster RestSite Shop Treasure Unknown".split()
ENUMS = {
    "curse_persistence": ["permanent_removable"],
    "decision": public._PHASES,
    "phase": public._PHASES,
    "kind": VERBS,
    "room_type": ROOMS,
    "act_name": CONTENT["acts"],
    "name": CONTENT["characters"],
    "type": set(ROOMS + "Attack Skill Power Status Curse Quest Token None ?".split()),
    "target_type": "Self AnyEnemy AnyPlayer None All AllEnemies RandomEnemy TargetedNoCreature AllAllies AnyAlly".split(),
    "rarity": "? None Basic Common Uncommon Rare Ancient Event Special Status Curse Token Quest".split(),
    "status": "Normal Active Disabled Inactive UsedUp".split(),
    "stats_mode": ["base", "displayed", "enhanced"],
    "rule.unit": ["attack_played", "player_turn_started"],
    "rule.effect": ["gain_energy", "attack_damage_multiplier"],
    "option_id": "CLONE COOK DIG EVOLVE HATCH HEAL KINDLE LIFT MEND RESTORE SMITH REMOVE_CARD RECALL REROLL SACRIFICE POTION_KEEP POTION_REPLACE".split(),
    "text_key": [*CONTENT["options"], "PROCEED"],
    "membership": ["selected", "undecided", "cursor"],
    "selection_purpose": [*PURPOSES, "unknown"],
    "selector_entry": tuple(RULES["selectors"]),
    "selection.kind": ["unknown", *PURPOSES],
    "move": EXPORT["moves"],
    "eligibility": [
        "remove",
        "upgrade",
        "downgrade",
        "transform",
        "starter",
        "strike",
        "defend",
        *CONTENT["enchantments"],
    ],
    "dish": [
        "",
        "Caviar",
        "Clam Roll",
        "Fried Eel",
        "Golden Fysh",
        "Jelly Liver",
        "Seapunk Salad",
        "Spicy Snappy",
        "Suspicious Condiment",
    ],
}
for prefix in ("keywords", "added_keywords", "removed_keywords"):
    ENUMS[prefix] = [s.title() for s in CONTENT["keywords"]]
for key in ("currentdishtitle", "lastdishtitle"):
    ENUMS["vars." + key] = ENUMS["dish"]
for key in ("BATH_ROBES", "BATH_TOWEL", "BONE_TEA", "EMBER_TEA", "TEA_OF_DISCOURTESY"):
    ENUMS["vars." + key.lower().replace("_", "") + "description"] = [
        key + ".description",
        key + ".eventDescription",
    ]


def scale(path):
    k = path.rsplit(".", 1)[-1]
    if (
        k.startswith(("is_", "can_", "has_", "eligibility_upgraded", "eligibility_enchanted"))
        or k.endswith(("_ratio", "_fraction", "_valid", "_x"))
        or k in FLAGS
    ):
        return 1
    if (
        "gold" in k
        or k in ("price", "card_removal_cost")
        or (path.startswith("vars.") and k.endswith("cost"))
    ):
        return 300
    if any(w in k for w in ("energy", "cost", "stars")):
        return 5
    if any(w in k for w in ("hp", "damage", "block", "heal", "poison", "stack", "power")) or k in (
        "floor",
        "amount",
        "display_amount",
    ):
        return 50
    return 10


FLAGS = set(
    """targetable alive intends_attack visible on_sale show_counter exhaust_on_next_play
retain_this_turn sly_this_turn from_event selected enabled current visited certain
poison_kills_eot lethal is_unplayable free_by_waiver""".split()
)
DESIGNATED = {
    **dict.fromkeys(CARDS, "payable_cost"),
    **dict.fromkeys(("shop_card", "shop_relic", "shop_potion"), "price"),
    "context": "energy",
}
FLAG_NAMES = ("is_zero", "is_free_by_waiver", "is_x", "is_unplayable", "is_absent")


def variables(families):
    return {
        name
        for key, model in CATALOG.items()
        if key.partition(".")[0] in families
        for v in model.get("variants", [model])
        for name in v.get("stats", {})
    }


CARD_VARS = variables({"CARD"}) | public._VARS
EQUIP_VARS = variables({"POTION", "RELIC", "POWER"}) | public._VARS
MOD_VARS = variables({"ENCHANTMENT", "AFFLICTION"}) | {
    "amount",
    "counter",
    "cards",
    "energy",
    "strengthpower",
    "poisonpower",
    "turns",
    "replay",
    "times",
}
EVENT_VARS = (
    public._VARS
    | set(EXPORT["event_vars"])
    | {
        token.split("$")[1].lower()
        for rules in events.RULES.values()
        for rule in rules.values()
        for token in rule.split()
        if "$" in token
    }
)
# Preserve every previously qualified slot when adding Ancient gift variables.
GIFT_FIELDS = {
    "vars." + token.split("$")[1].lower()
    for rule in events.GIFTS.values()
    for token in rule.split()
    if "$" in token and token.split("$")[1].lower() not in EVENT_VARS
}
HEALTH = "hp max_hp hp_fraction block"
PROGRESS = "selected_count remaining_min remaining_max undecided_count"
COST = "pre_waiver_cost payable_cost charges_granted charges_consumed free_by_waiver"
PREVIEW = (
    "damage base_damage total_damage hits repeat status_count play_count block hp_after is_lethal"
)
EQUIP = "price is_stocked on_sale can_use can_discard can_procure show_counter counter is_used_up stack_count rule.threshold rule.remaining rule.effect_amount"
PRIMARY = {}


def assign(roles, fields):
    for role in roles:
        PRIMARY[role] = set(fields.split())


assign(
    CARDS,
    COST
    + """ count upgrades max_upgrades nominal_cost displayed_cost star_cost stars_x costs_x
can_play is_stocked on_sale price exhaust_on_next_play retain_this_turn sly_this_turn is_removable
is_unremovable is_ethereal_curse is_innate_curse is_temporary_curse combats draw_rank cost_modifier
free_skill free_atk free_pwr upgrade.cost upgrade.before_cost repeat is_unplayable play_count eligibility_cost eligibility_upgraded eligibility_enchanted""",
)
assign(
    ["context"],
    PROGRESS
    + """ act floor round energy max_energy stars max_stars orb_slots draw_pile_count
discard_pile_count exhaust_pile_count play_pile_count min_select max_select can_skip can_leave
gold_earned card_removal_cost card_removal_available from_event selection.amount""",
)
assign(["player"], HEALTH + " gold deck_size potion_capacity potion_occupancy")
assign(["osty"], HEALTH + " alive")
assign(
    ["enemy", "past_enemy"],
    HEALTH
    + " age round form is_secondary is_reviving intends_attack targetable effective_hp poison incoming_damage incoming_hits forecast_valid hp_after_poison poison_kills_eot",
)
assign(["player_power", "enemy_power"], "amount display_amount counter show_counter")
assign(["intent", "preview"], PREVIEW + " rank")
assign(
    ["enemy_forecast"],
    "certain min_hits max_hits min_damage max_damage min_base_damage max_base_damage",
)
assign(["prior"], "reserved")
assign(["deck_pool"], "count upgraded_copies level_sum")
assign(["deck_modifier"], "amount count counter show_counter")
assign(["relic", "potion", "shop_potion", "shop_relic"], EQUIP)
assign(["history"], "age round row col")
assign(["orb"], "passive evoke evoke_rank")
assign(
    ["map", "map_node", "edge", "root"],
    "row col current visited paths_to_boss min_elites_on_path max_elites_on_path min_monsters_before_elite before_elite.neither before_elite.shop before_elite.rest before_elite.shop_rest",
)
assign(["option", "alternative", "bundle"], "is_enabled is_locked count missing_item")
assign(
    ["binding", "event_gain_item", "event_lose_item"],
    "upgrades amount quantity count copies buffs strength draw discard replay compatible replace stackable temporary_cost cost_delta energy_now",
)
assign(VERBS, PROGRESS + " " + COST + " " + PREVIEW + " price preview_damage is_skip is_leave")
GROUPS = {role: {"main": names} for role, names in PRIMARY.items()}
for role in CARDS:
    for group in ("stats", "upgrade.stats", "upgrade.before_stats", "base_stats", "enhanced_stats"):
        GROUPS[role][group] = {group + "." + k for k in CARD_VARS}
for role in (
    "potion",
    "relic",
    "shop_relic",
    "shop_potion",
    "player_power",
    "enemy_power",
    "deck_modifier",
    "option",
    "binding",
):
    names = MOD_VARS if role == "deck_modifier" else EVENT_VARS if role == "option" else EQUIP_VARS
    fields = {"vars." + name for name in names}
    if role == "deck_modifier":
        GROUPS[role]["main"].update(fields)
    else:
        GROUPS[role]["vars"] = fields

GROUPS["option"]["main"].update(GIFT_FIELDS)

# Phase 1B may extend these closed domains before freezing its rules.
CALC_FIELDS = """incoming_hits incoming_damage unblocked_damage hp_loss hp_loss_ratio lethal hp_after
action_stops_damage action_saves_hp hand_max_block hand_max_damage hand_max_kills hand_can_full_block
hand_can_kill_all hand_min_hp_loss hand_can_survive hand_can_kill_and_survive aoe_kills_count
energy_now energy_next_turn block_gained block_removed artifact_spent poison weak vulnerable
strength dexterity draw discard shivs_created valid damage play_count charges_granted charges_consumed
replay_granted hand_can_block_and_kill search_nodes exhausted living attacking playable
next_turn_energy_bonus strangle thorns eligible_followups replay_expires_eot""".split()
for role in ("context", "enemy", "hand", "option", *VERBS):
    GROUPS[role]["calc"] = {"calc." + k for k in CALC_FIELDS}


def extra_group(roles, name, keys):
    for role in roles:
        GROUPS[role][name] = {name + "." + k for k in keys}


extra_group(("map", "select_map_node"), "route", routes.FIELDS)
extra_group(("map", "select_map_node"), "odds", routes.ROOMS)
extra_group(("select_map_node",), "before_elite", routes.PREFIX)
EVENT_CATS = {"enchant", "pool", "target", "type", "rarity"}
EVENT_TERMS = [
    t.split("=", 1)
    for rules in (*events.RULES.values(), events.GIFTS)
    for rule in rules.values()
    for t in rule.split()
]
for key in EVENT_CATS:
    ENUMS["event." + key] = sorted({v for k, v in EVENT_TERMS if k == key and "$" not in v})
extra_group(
    ("option",),
    "event",
    ({k for k, v in EVENT_TERMS} - EVENT_CATS)
    | set(
        """offer ancient missing leave gold_delta_displayed gold_delta_effective gold_after
            gold_share effective_heal hp_after max_hp_after empty_slots overflow curses bound
            lose_potion displayed_upgrades base_damage block""".split()
    ),
)
HISTOGRAM = "attack skill power cost_x cost_0 cost_1 cost_2 cost_3 cost_4plus upgraded".split()
for group in ("target", "downgrade"):
    extra_group(
        ("option",),
        "event." + group,
        [*HISTOGRAM, "eligible", "enchanted", "basic", "removable_curse"],
    )
extra_group(
    ("context", "select_bundle", "select_card_reward", "skip_card_reward", "buy_card"),
    "deck",
    [
        *HISTOGRAM,
        *"""size upgrade_fraction curse status draw block discard poison shivs
            shiv_payoff aoe weak vulnerable artifact_strip energy zero_cost retain exhaust scaling
            copies_upgraded copies_base""".split(),
    ],
)
extra_group(
    ("select_cards", "include_card", "skip_select", "omit_card"),
    "selection",
    [
        *PURPOSES,
        *"""strength hand_delta deck_delta net_curse_delta net_status_delta
            transform_yields_curse transform_yields_status transform_yields_colorless
            transform_yields_own_class transform_yields_off_class transform_yields_fixed_card
            transform_upgrades_basic_to_cur transform_result_upgraded loses_upgrade_levels
            loses_enchantment copies next_copies upgrade_delta cost_delta damage_delta block_delta
            amount_before amount_after stacks_existing_enchantment replaces_existing_enchantment
            energy_now energy_next_turn draw replay buffs temporary_cost from_draw from_discard""".split(),
    ],
)
extra_group(
    ("option",),
    "rest",
    """actual nominal actual_fraction nominal_fraction marginal
            marginal_fraction upcoming max_hp_delta potion_rewards card_rewards upgradeable
            upgrade_fraction remaining strength dig cook kindle evolve restore hatch clone mend""".split(),
)
extra_group(
    (
        "shop_potion",
        "buy_card",
        "buy_relic",
        "buy_potion",
        "discard_potion",
        "remove_card",
        "use_potion",
    ),
    "shop",
    """on_sale gold_after gold_after_ratio removal_available removal_affordable
            empty_slots can_procure overflow frees_slot_for_affordable_shop_potion potion_delta
            relic_delta""".split(),
)


@dataclass(frozen=True)
class Layout:
    layout_id: int
    role: str
    group: str
    page: int
    fields: tuple[str, ...]
    scales: tuple[int, ...]
    designated: str | None


def layouts(width=128):
    if width not in (128, 160):
        raise ValueError("Unsupported numeric width")
    capacity = 40 if width == 128 else 51
    result = []
    for role, groups in sorted(GROUPS.items()):
        for group, names in sorted(groups.items()):
            ordered = sorted(names)
            if role == "option" and group == "main":
                ordered = sorted(names - GIFT_FIELDS) + sorted(GIFT_FIELDS)
            for i in range(0, len(names), capacity):
                fields = tuple(ordered[i : i + capacity])
                designated = DESIGNATED.get(role) if group == "main" and i == 0 else None
                if designated and designated not in fields:
                    raise ValueError("Flag field must be on the primary page")
                result.append(
                    Layout(
                        len(result),
                        role,
                        group,
                        i // capacity,
                        fields,
                        tuple(map(scale, fields)) + (1,) * (capacity - len(fields)),
                        designated,
                    )
                )
    return tuple(result)


@lru_cache(maxsize=2)
def schema(width=128):
    catalog = layouts(width)
    main = {layout.role: layout for layout in catalog if layout.group == "main" and not layout.page}
    fields = {
        (layout.role, k): (layout, j) for layout in catalog for j, k in enumerate(layout.fields)
    }
    if len(fields) != sum(len(layout.fields) for layout in catalog) or len(catalog) > 65536:
        raise ValueError("Layout collision or overflow")
    return catalog, main, fields


LAYOUTS, MAIN, FIELD_INDEX = schema(128)


def field_catalog(width=128):
    """Enumerable audit table. Null is absence, including when a page is omitted."""
    for (role, path), (layout, slot) in schema(width)[2].items():
        source = path.split(".", 1)[0]
        if source == "upgrade":
            source = "after_upgrade"
        if path == "price":
            source = "cost"
        if path == "payable_cost":
            source = "card_cost" if role == "shop_card" else "cost"
        s = layout.scales[slot]
        unit = {
            1: "flag_or_ratio",
            5: "energy_or_stars",
            10: "count",
            50: "combat_or_floor",
            300: "gold",
        }[s]
        yield dict(
            role=role,
            source=source,
            path=path,
            group=layout.group,
            page=layout.page,
            layout_id=layout.layout_id,
            slot=slot,
            scale=s,
            unit=unit,
            null="absent",
            type="number" if s != 1 or path.endswith(("_ratio", "_fraction")) else "flag",
        )


KEYWORDS = tuple(k.title() for k in CONTENT["keywords"])
INLINE = (
    """cost damage block hits multi_hit x valid_next cost_delta damage_delta block_delta
fine pristine draw discard shivs shiv_payoff energy_now energy_next
duration
strength_gain strength_loss dexterity_gain dexterity_loss burst scaling""".split()
    + list(KEYWORDS)
)
for category in ("type", "target", "rarity", "stack"):
    INLINE.extend(
        category + "." + v for v in sorted({m[category] for m in CATALOG.values() if category in m})
    )


def pages():
    yield "main", INLINE
    yield "effects", ["artifact_strip", "vulnerable"]
    yield (
        "counter",
        "threshold attack_played player_turn_started gain_energy attack_damage_multiplier".split(),
    )
    yield "keywords", [prefix + k for prefix in ("add.", "remove.") for k in KEYWORDS]
    yield (
        "mechanisms",
        sorted({w for m in CATALOG.values() for w in m.get("mentions", ())} | {"burst", "scry"}),
    )
    for name, keys in (
        ("stats", variables({"CARD", "POWER", "POTION", "RELIC"})),
        ("delta", variables({"CARD"})),
        ("hooks", {w for m in CATALOG.values() for w in m.get("hooks", ())}),
    ):
        keys = sorted(keys)
        for i in range(0, len(keys), 64):
            yield f"{name}.{i // 64}", keys[i : i + 64]


STATIC_GROUPS = {name: tuple(names) for name, names in pages()}
if any(len(keys) > 64 or len(keys) != len(set(keys)) for keys in STATIC_GROUPS.values()):
    raise ValueError("Invalid static field layout")


def vocabulary():

    tags = set()
    for kind, values in (
        ("role", ROLES),
        ("verb", VERBS),
        ("id", IDENTITIES),
        ("relation", RELATIONS),
        ("static", STATIC_GROUPS),
        ("page", {f"{layout.group}.{layout.page}" for layout in LAYOUTS}),
        *ENUMS.items(),
    ):
        tags.update(f"{kind}:{v}" for v in values)
    if len(tags) >= VOCAB_SIZE:
        raise ValueError("Vocabulary exhausted")
    return MappingProxyType({key: i for i, key in enumerate(sorted(tags), 1)})


@lru_cache(maxsize=1)
def manifest_hash():
    from .static_prior import static_hash

    files = [
        HERE / name
        for name in ("manifest.py", "static_prior.py", "projection.py", "staging.py", "extract.ps1")
    ]
    files.extend(
        [
            HERE.parent / name
            for name in ("schema14_event_rules.py", "schema14_public.py", "schema14_actions.py")
        ]
    )
    return digest(
        dict(
            version=5,
            game=GAME,
            registry=digest([BASE, PATCH, CONTENT]),
            export=digest(EXPORT),
            code=[hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest() for p in files],
            vocab=dict(VOCAB),
            layouts=[vars(layout) for layout in LAYOUTS],
            static=static_hash(),
            calc={
                name: hashlib.sha256((HERE / name).read_text(encoding="utf8").encode()).hexdigest()
                for name in (
                    "calc.py",
                    "calc_combat.py",
                    "calc_macro.py",
                    "forecast.py",
                    "routes.py",
                    "selection.py",
                    "rules.json",
                    "extract_rules.py",
                )
            },
        )
    )


VOCAB = vocabulary()
