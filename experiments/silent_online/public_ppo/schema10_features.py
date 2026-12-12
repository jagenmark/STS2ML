"""Versioned schema 10 records, owner pooling and public command history."""

import json
import math
import struct
from collections import Counter, deque
from copy import deepcopy
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from entity import code
from schema10_effects import Effects, entry, sly, upgrades
from settings import PATCH_RUNTIME


VOCAB_FILE = Path(__file__).with_name("schema10_ids.json")
BASE_VOCAB = json.loads(VOCAB_FILE.read_bytes())
PATCH_VOCAB = json.loads(VOCAB_FILE.with_name("schema10_ids_v0114.json").read_bytes()) if PATCH_RUNTIME else None
if PATCH_VOCAB and PATCH_VOCAB["base_version"] != BASE_VOCAB["version"]:
    raise ValueError("Schema 10 patch vocabulary requires its original base version")
VOCAB = BASE_VOCAB if PATCH_VOCAB is None else {
    **BASE_VOCAB, "version": PATCH_VOCAB["version"], "game_sha256": PATCH_VOCAB["game_sha256"],
    "models": [*BASE_VOCAB["models"], *PATCH_VOCAB["append_models"]],
}
ID_VERSION = VOCAB["version"]
HISTORY_LIMIT = 16
PHASES = ("combat_play", "card_select", "card_reward", "map_select", "shop",
          "rest_site", "event_choice", "bundle_select", "game_over")
PILES = ("draw_pile", "discard_pile", "exhaust_pile", "play_pile")
ROOMS = ("Monster", "Elite", "Shop", "RestSite", "Treasure", "Unknown", "Boss", "Event", "Ancient")
ODDS_ROOMS = ("Monster", "Shop", "Treasure", "Event")
ROLES = (
    "global", "player", "hand", "enemy", "intent", "enemy_power", "player_power",
    "selectable", "equipment", "relic", "potion", "deck", "deck_card", "pile_card",
    "macro", "selection_source", "macro_choice", "potion_slot", "enemy_state",
    *PILES,
    "map_route", "hallway_odds", "elite_odds", "event_odds",
)


def registry(labels):
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate schema 10 ID")
    return {label: i for i, label in enumerate(labels, 1)}


# The row order is frozen. A different ordering requires a new ID version.
BASE_ROLE_NAMES = tuple(dict.fromkeys((*BASE_VOCAB["audit_roles"], *ROLES))) + tuple(
    f"{use}/{name}" for use, names in (
        ("phase", PHASES), ("action", VOCAB["actions"]), ("history", VOCAB["actions"]),
    ) for name in names
)
ROLE_IDS = registry(BASE_ROLE_NAMES + tuple(PATCH_VOCAB["append_roles"] if PATCH_VOCAB else ()))
MODEL_IDS = registry(VOCAB["models"])

TYPED = tuple(dict.fromkeys("""
    hp max_hp block hp_fraction gold energy max_energy round index target_index
    cost costs_x star_cost stars_x upgrades max_upgrades can_play retain exhaust ethereal sly on_sale
    damage calculateddamage calculatedblock repeat hits total_damage amount display_amount
    counter is_used_up stack_count price can_use physical_slot power_count intent_count intends_attack
    cards draw discard poisonpower shivs shivs_into_hand energy_gain energy_spend energy_after
    next_turn_energy_gain poison_applied
    poison_before_attack accelerant_gain shivs_consumed sly_available block_gain preview_damage
    net_damage enemy_hp_after enemy_block_after lethal player_block_after player_hp_after player_hp_loss
    incoming_damage uncertain draw_unknown discard_end_turn attacks_this_turn discards_this_turn
    draws_this_combat shivs_this_turn deck_size act floor min_select max_select can_skip gold_earned
    card_removal_cost card_removal_available group_probability act1_normal_rooms act3_normal_rooms
    row col distance_shop distance_rest distance_elite paths_to_boss shop_blocked
    slow_plays stolen_gold shell_damage age upgrade_slots
    role_block role_attack role_draw role_poison role_shiv role_power role_weak role_junk role_escapes
    role_zero role_mean_cost
    min_elites_on_path max_elites_on_path max_rests_on_path rest_before_first_elite
    probability is_stocked
""".split() + [f"room_{room}" for room in ROOMS] + [f"odds_{room}" for room in ODDS_ROOMS]))
SKETCH = 24
FIELDS = 1 + len(TYPED) + SKETCH
FIELD_INDEX = {name: i for i, name in enumerate(TYPED, 1)}
RECORD = struct.Struct(f"<HH{FIELDS}f")
DTYPE = np.dtype([("ids", "<u2", 2), ("fields", "<f4", FIELDS)])
HEADER = struct.Struct("<BHH")  # combat domain, token count, command count
OMIT = frozenset(("description", "name", "damage_by_target", "intents", "powers"))


def combat_domain(state):
    return state["decision"] == "combat_play" or (
        state["decision"] == "card_select" and bool(state.get("combat_state"))
    )


def transform(value):
    return math.copysign(1 + math.asinh(abs(value)), value) if value else 1.0


def sketch(out, path, value, offset=1 + len(TYPED)):
    if isinstance(value, dict):
        for key, child in value.items():
            sketch(out, path + "/" + key, child, offset)
    elif isinstance(value, (list, tuple)):
        for child in value:
            sketch(out, path + "/*", child, offset)
    elif value is not None:
        numeric = isinstance(value, (int, float))
        sig = code(path + ("=#" if numeric else "=" + str(value)))
        out[offset + sig % SKETCH] += (1 if sig & 256 else -1) * (
            transform(value) if numeric else 1.0
        )


def model_id(payload):
    ident = payload.get("id")
    if ident in MODEL_IDS:
        return MODEL_IDS[ident]
    if isinstance(ident, str) and ident.partition(".")[0] in (
        "CARD", "MONSTER", "POTION", "RELIC", "POWER", "ENCOUNTER", "EVENT",
    ):
        raise ValueError(f"Model {ident} is absent from schema 10 vocabulary v{ID_VERSION}")
    return 0


def fields(payload):
    features = [0.0] * FIELDS
    features[0] = math.log1p(payload.get("count", 0))
    for key, value in payload.items():
        if key in FIELD_INDEX and isinstance(value, (int, float)):
            features[FIELD_INDEX[key]] = transform(value)
        elif key != "count" and (key != "id" or value not in MODEL_IDS):
            sketch(features, key, value)
    return features


def freeze(value):
    if isinstance(value, dict):
        return frozenset((key, freeze(child)) for key, child in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(map(freeze, value))
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite schema 10 feature")
    return value


def unfreeze(value):
    if isinstance(value, frozenset):
        # Match the old JSON round trip's lexical accumulation order.
        return {key: unfreeze(child) for key, child in sorted(value)}
    if isinstance(value, tuple):
        return [unfreeze(child) for child in value]
    return value


@lru_cache(maxsize=16384)
def record_from_key(role, key):
    return record(role, unfreeze(key))


def cached_record(role, payload):
    return record_from_key(role, freeze(payload))


def record(role, payload):
    return RECORD.pack(ROLE_IDS[role], model_id(payload), *fields(payload))


def model_payload(item):
    payload = {k: v for k, v in item.items() if k not in OMIT and k not in ("stats", "vars")}
    for key in ("stats", "vars"):
        for name, value in (item.get(key) or {}).items():
            payload.setdefault(name.lower(), value)
    if item.get("max_hp") and "hp" in item:
        payload["hp_fraction"] = item["hp"] / item["max_hp"]
    if str(item.get("id", "")).startswith("CARD."):
        keywords = item.get("keywords") or ()
        payload.update(
            upgrades=upgrades(item),
            sly=bool(sly(item)), retain=bool("Retain" in keywords or item.get("retain_this_turn")),
            exhaust=bool("Exhaust" in keywords or item.get("exhaust_on_next_play")),
            ethereal="Ethereal" in keywords,
        )
    return payload


def model_record(role, item):
    return cached_record(role, model_payload(item))


def intent_record(intent):
    if "damage" in intent:
        hits = intent.get("hits", 1)
        intent = dict(intent, hits=hits, total_damage=intent.get("total_damage", intent["damage"] * hits))
    return model_record("intent", intent)


def shop_item(item, family):
    if "id" not in item:
        name = item.get("name")
        ident = VOCAB["shop_titles"][family].get(name)
        if ident is not None:
            item = dict(item, id=ident)
        elif item.get("is_stocked") is not False or name != "?.title":
            raise ValueError(f"Unresolved schema 10 shop {family} title: {name!r}")
    if family == "CARD":
        return dict(item, price=item.get("price", item.get("cost")), cost=item.get("card_cost"))
    return dict(item, price=item.get("price", item.get("cost")))


@lru_cache(maxsize=16384)
def history_record(kind, key, age):
    return record_from_key(f"history/{kind}", key | {("age", age)})


class CommandHistory:
    def __init__(self, saved=None):
        self._commands = deque(maxlen=HISTORY_LIMIT)
        self._packed = None
        for kind, item in saved or ():
            self._append(kind, deepcopy(item))

    def _append(self, kind, item):
        key = freeze({k: v for k, v in item.items() if k != "age"})
        self._commands.append((kind, item, key))
        self._packed = None

    @property
    def commands(self):
        return self.export()

    def observe(self, state, command):
        kind, args = command["action"], command["args"]
        item = {"phase": state["decision"], **args}
        view = state.get("combat_state") or state
        if kind == "play_card":
            item["id"] = next(c["id"] for c in view["hand"] if c["index"] == args["card_index"])
        elif "card_index" in args:
            card = next(c for c in state["cards"] if c["index"] == args["card_index"])
            item["id"] = shop_item(card, "CARD").get("id") if kind == "buy_card" else card.get("id")
        elif "potion_index" in args:
            owner = state if kind == "buy_potion" else view["player"]
            potion = next(p for p in owner["potions"] if p["index"] == args["potion_index"])
            item["id"] = shop_item(potion, "POTION").get("id") if kind == "buy_potion" else potion.get("id")
        elif "relic_index" in args:
            relic = next(r for r in state["relics"] if r["index"] == args["relic_index"])
            item["id"] = shop_item(relic, "RELIC").get("id")
        item["round"] = view.get("round")
        self._append(kind, item)

    def export(self):
        return [[kind, deepcopy(item)] for kind, item, _ in self._commands]

    def packed(self):
        if self._packed is None:
            length = len(self._commands)
            self._packed = b"".join(history_record(kind, key, length - i)
                                    for i, (kind, _, key) in enumerate(self._commands))
        return self._packed


PILE_ROLES = ("block", "attack", "draw", "poison", "shiv", "power", "weak", "junk")
HAND_ROLES = ("block", "attack", "weak", "power", "draw", "zero", "escapes", "junk", "mean_cost")
card_group_key = partial(json.dumps, separators=(",", ":"))


@lru_cache(maxsize=16)
def _role_keys(names):
    return tuple(f"role_{name}" for name in names)


def role_values(names, values):
    return dict(zip(_role_keys(names), values, strict=True))


def deck_payload(deck):
    # Same functional categories as the v92 pile role counters, applied to public deck cards.
    from sts2rl.combat_search_v2._feature_kernels import pile_role_counts
    from types import SimpleNamespace

    roles, escapes = pile_role_counts(
        SimpleNamespace(name=entry(c), kind=c.get("type")) for c in deck
    )
    return dict(count=len(deck), upgrade_slots=sum(c.get("upgrades", 0) for c in deck),
                role_escapes=escapes, **role_values(PILE_ROLES, roles))


def equipment_group(player, encode, encode_model):
    relics, potions = player.get("relics") or (), player.get("potions") or ()
    slots = {idx: slot for slot, idx in enumerate(player.get("potion_slots", ())) if idx != -1}
    return [encode("equipment", {"count": len(relics) + len(potions), "slots": len(player.get("potion_slots", ())) }),
                   *(encode_model("relic", r) for r in relics),
                   *(encode_model("potion", dict(p, physical_slot=slots.get(p["index"]))) for p in potions)]


def board_groups(state, routes, *, codec=None, selection=None, models=None):
    encode = record if codec is None else codec.record
    encode_model = models.record if models is not None else (model_record if codec is None else codec.model_record)
    encode_intent = intent_record if codec is None else codec.intent_record
    if models is None:
        encode_deck = deck_group if codec is None else codec.deck_group
        encode_pile = pile_cards if codec is None else codec.pile_cards
    board = state.get("combat_state") or state
    player = board["player"]
    signals = state.get("root_signals") or {}
    context = board.get("context") or {}
    phase = state["decision"]
    global_fields = {
        k: board[k] for k in ("round", "energy", "max_energy", "stars", "max_stars", "orbs", "osty")
        if k in board
    }
    hand_roles = role_values(HAND_ROLES, signals["hand_roles"]) if "hand_roles" in signals else {}
    groups = [[encode(f"phase/{phase}", {
        **context, **global_fields, **signals.get("counts", {}), **hand_roles,
        "root_supported": "unsupported" not in signals,
    })]]
    player_powers = board.get("player_powers") or ()
    groups.append([encode("player", {
        **model_payload({k: player[k] for k in ("hp", "max_hp", "block", "gold", "deck_size") if k in player}),
        "player_class": player.get("name"), "power_count": len(player_powers),
    }), *(encode_model("player_power", p) for p in player_powers)])
    cards = {}
    targets = {}
    for role, items in (("hand", board.get("hand") or ()), ("selectable", state.get("cards") or ())):
        for card in items:
            cards[role, card["index"]] = len(groups)
            if phase == "shop":
                card = shop_item(card, "CARD")
            if selection and role == "selectable":
                card = dict(card, **selection)
            groups.append([encode_model(role, card)])
    enemy_signals = {item["slot"]: item for item in signals.get("enemies", ())}
    for slot, enemy in enumerate(board.get("enemies", ())):
        targets[enemy["index"]] = len(groups)
        intents, active = enemy.get("intents") or (), enemy.get("powers") or ()
        stat = enemy_signals.get(slot, {})
        groups.append([
            encode("enemy", dict(model_payload(enemy), power_count=len(active), intent_count=len(intents), **stat)),
            *map(encode_intent, intents),
            *(encode_model("enemy_power", p) for p in active),
        ])
    for pile in PILES:
        items = board.get(pile)
        if items is None:
            continue
        summary = {"count": len(items)}
        if (role_counts := signals.get("pile_roles", {}).get(pile.removesuffix("_pile"))) is not None:
            roles, escapes = role_counts
            summary.update(role_values(PILE_ROLES, roles), role_escapes=escapes)
        packed = encode_pile(card_group_key(items)) if models is None else models.group(pile, items)
        groups.append(encode(pile, summary) + packed)
    deck = player.get("deck") or ()
    groups.append(encode_deck(card_group_key(deck)) if models is None else models.group("deck", deck))
    if not hasattr(models, "equipment"):
        groups.append(equipment_group(player, encode, encode_model))
    else:
        groups.append(models.equipment(player))
    macro = state.get("macro_context", {})
    summary = dict(macro)
    if codec is not None and "public_odds" in summary:
        summary["public_odds"] = {key: value for key, value in macro["public_odds"].items()
                                  if key not in ("hallway_odds", "elite_odds", "event_odds")}
    boss = (state.get("map_boss") or {}).get("id") or (context.get("boss") or {}).get("id")
    if boss:
        summary.update(boss_id=boss, id=f"ENCOUNTER.{boss}")
    summary.update({k: state[k] for k in (
        "act", "floor", "event_name", "min_select", "max_select", "can_skip", "gold_earned",
        "card_removal_cost", "card_removal_available", "subset_progress", "from_event",
    ) if k in state})
    options = [opt for key in ("options", "choices", "bundles") for opt in state.get(key) or ()]
    source = state.get("selection_source") or {}
    group = [encode("macro", dict(summary, count=len(options), **(selection or {})))]
    if event_id := state.get("event_id"):
        group.append(encode("event", {"id": event_id}))
    if source:
        group.append(encode("selection_source", source))
    group.extend(encode("macro_choice", option_payload(opt)) for opt in options)
    for (row, col), route in routes.items():
        group.append(encode("map_route", dict(route, row=row, col=col)))
    for role, family in (("hallway_odds", "ENCOUNTER"), ("elite_odds", "ENCOUNTER"), ("event_odds", "EVENT")):
        for ident, probability in (macro.get("public_odds", {}).get(role) or {}).items():
            group.append(encode(role, dict(id=f"{family}.{ident}", probability=probability)))
    if phase == "shop":
        group.extend(encode_model("macro_choice", shop_item(item, family)) for key, family in
                     (("relics", "RELIC"), ("potions", "POTION")) for item in state.get(key) or ())
    groups.append(group)
    return groups, cards, targets


@lru_cache(maxsize=2048)
def deck_summary_cached(signature):
    return deck_payload([dict(id=i, type=k, upgrades=u) for i, k, u in signature])


def deck_summary(deck):
    return deck_summary_cached(tuple((c["id"], c.get("type"), c.get("upgrades", 0)) for c in deck))


@lru_cache(maxsize=512)
def deck_group(key):
    # Keep the raw JSON key cheap on hits. On misses, use the actual packed fields
    # so changes to names or descriptions reuse the same bytes.
    deck = json.loads(key)
    return packed_deck(freeze(deck_summary(deck)), tuple(freeze(model_payload(card)) for card in deck))


@lru_cache(maxsize=512)
def packed_deck(summary, cards):
    return record_from_key("deck", summary) + b"".join(
        record_from_key("deck_card", card) for card in cards
    )


@lru_cache(maxsize=1024)
def pile_cards(key):
    return b"".join(model_record("pile_card", card) for card in json.loads(key))


def option_payload(option):
    if not isinstance(option, dict):
        return {"option": option}
    payload = {k: v for k, v in option.items() if k not in ("description", "children")}
    if option.get("description"):
        payload["description"] = str(option["description"])[:512]
    return payload


def route_descendants(coords, nodes, memo):
    if coords in memo:
        return memo[coords]
    node = nodes[coords]
    reached = {coords}
    room = node["type"]
    if room == "Boss":
        result = reached, 1, 0, 0, 0, False
    else:
        continuations = []
        for child in node.get("children") or ():
            point = (child["row"], child["col"])
            if point in nodes and point[0] > coords[0]:
                places, count, minimum, maximum, rests, early_rest = route_descendants(point, nodes, memo)
                reached.update(places)
                if count:
                    continuations.append((count, minimum, maximum, rests, early_rest))
        if continuations:
            counts, minimums, maximums, rests, early_rests = zip(*continuations, strict=True)
            elite, rest = room == "Elite", room == "RestSite"
            result = (reached, sum(counts), min(minimums) + elite, max(maximums) + elite,
                      max(rests) + rest, rest or (not elite and any(early_rests)))
        else:
            result = reached, 0, 0, 0, 0, False
    memo[coords] = result
    return result


def map_routes(state):
    """Aggregate visible forward paths. A rest-only path also permits an early rest."""
    nodes = {(n["row"], n["col"]): n for row in state.get("map_rows", ()) for n in row}
    if "map_boss" not in state and not nodes:
        return {}
    if boss := state.get("map_boss"):
        nodes[boss["row"], boss["col"]] = boss
    choices = state.get("choices") or ()
    for choice in choices:
        coords = choice["row"], choice["col"]
        if coords in nodes:
            continue
        if choice["type"] == "Boss":
            # The second boss can be a legal choice outside the exported grid.
            nodes[coords] = choice
        if choice["row"] == 0 and choice["type"] == "Ancient":
            # GetFullMap omits the starting point. The map generator links it to row 1.
            children = [n for n in choices if n["row"] == 1]
            if not children:
                children = [dict(row=row, col=col) for row, col in nodes if row == 1]
            nodes[coords] = dict(choice, children=children)

    memo = {}
    routes = {}
    for choice in choices:
        coords = (choice["row"], choice["col"])
        if coords not in nodes:
            continue
        reached, paths, min_elites, max_elites, max_rests, early_rest = route_descendants(coords, nodes, memo)
        rooms = Counter(nodes[key]["type"] for key in reached)
        result = {f"room_{room}": rooms[room] for room in ROOMS}
        result.update(
            paths_to_boss=paths, min_elites_on_path=min_elites, max_elites_on_path=max_elites,
            max_rests_on_path=max_rests, rest_before_first_elite=early_rest,
        )
        for key, room in (("shop", "Shop"), ("rest", "RestSite"), ("elite", "Elite")):
            distance = [row - coords[0] for row, col in reached if nodes[row, col]["type"] == room]
            if distance:
                result[f"distance_{key}"] = min(distance)
        routes[coords] = result
    return routes


ADDRESS = struct.Struct("<hh")


def encode_board(state, actions, bounds, *, codec=None, models=None):
    routes = map_routes(state)
    groups, cards, targets = (board_groups(state, routes) if codec is None
                              else codec.board_groups(state, routes) if models is None
                              else codec.board_groups(state, routes, models))
    effect_type = Effects if codec is None else codec.Effects
    effects = effect_type(state) if combat_domain(state) or any(a.kind == "use_potion" for a in actions) else None
    history = state.get("observed_history")
    encode = record if codec is None else codec.record
    encode_model = model_record if codec is None else codec.model_record
    payload_for_model = model_payload if codec is None else codec.model_payload
    if models is not None:
        encode_model = models.record
        payload_for_model = models.payload
        hand = {card["index"]: card for card in state.get("hand") or ()}
    if (frame := getattr(codec, "board_frame", None)) is not None:
        raw = frame(combat_domain(state), groups, history)
    else:
        if codec is None:
            prefix = history.packed() if history else b""
        else:
            prefix, latest = codec.pack_history(history)
            if latest:
                groups.append(latest)
        record_size = RECORD.size if codec is None else codec.RECORD.size
        packed = [group if isinstance(group, bytes) else b"".join(group) for group in groups]
        header = HEADER.pack(combat_domain(state), len(groups), len(prefix) // record_size)
        counts = struct.pack(f"<{len(groups)}H", *(len(group) // record_size for group in packed))
        raw = b"".join((header, counts, prefix, *packed))
    docs = []
    selection = codec.selection_fields(state) if codec is not None and state["decision"] == "card_select" else None
    for action, bound in zip(actions, bounds, strict=True):
        kind, args = action.kind, action.args
        for key in ("card", "potion", "relic", "option"):
            if key in bound:
                primary = bound[key]
                break
        else:
            primary = {}
        if models is not None and kind == "play_card":
            # Candidate binding may omit the per-target previews, which model_payload also omits.
            primary = hand.get(args.get("card_index"), primary)
        if kind in ("buy_card", "buy_potion", "buy_relic"):
            primary = shop_item(primary, kind.removeprefix("buy_").upper())
        if not primary and isinstance(primary, dict):
            payload = {}
        elif kind == "choose_option":
            payload = option_payload(primary)
        else:
            payload = payload_for_model(primary)
            if models is not None:
                payload = payload.copy()
        if "price" in bound or "physical_slot" in bound:
            payload.update({k: v for k, v in bound.items() if k in ("price", "physical_slot")})
        if kind == "select_map_node":
            prior = bound.get("unknown_room_prior") or {}
            payload.update(option_payload(bound["node"]))
            payload.update(routes.get((args["row"], args["col"]), {}))
            payload.update({f"odds_{k}": v for k, v in (prior.get("odds") or {}).items()})
            if "shop_blocked" in prior:
                payload["shop_blocked"] = prior["shop_blocked"]
        if "bundle" in bound:
            payload["bundle"] = option_payload(bound["bundle"])
        if effects:
            payload.update(effects.action(kind, bound))
        if "target_rule" in bound:
            payload["target_rule"] = bound["target_rule"]
        if selection:
            payload.update(selection)
        chosen = bound.get("selected") or ()
        associated = chosen or (bound.get("bundle") or {}).get("cards", ())
        role = "hand" if kind == "play_card" else "selectable"
        card_index = args.get("card_index", chosen[0]["index"] if len(chosen) == 1 else -1)
        refs = ADDRESS.pack(cards.get((role, card_index), -1), targets.get(args.get("target_index"), -1))
        payload["count"] = len(associated)
        doc = refs + encode(f"action/{kind}", payload)
        if associated:
            doc += b"".join(encode_model("bound/selected", c) for c in associated)
        docs.append(doc)
    return raw, docs


def sizes(raw):
    return HEADER.unpack_from(raw)


def decode(raw, *, dtype=DTYPE):
    domain, count, history_count = sizes(raw)
    offset = HEADER.size + count * 2
    groups = np.frombuffer(raw, "<u2", count=count, offset=HEADER.size)
    history = np.frombuffer(raw, dtype, count=history_count, offset=offset)
    board = np.frombuffer(raw, dtype, offset=offset + history_count * dtype.itemsize)
    return domain, groups, history, board


def decoded_rows(rows, *, dtype=DTYPE):
    from sparse_wire import SparseBoard

    for raw, choices, prior, *_ in rows:
        refs = [ADDRESS.unpack_from(doc) for doc in choices]
        candidates = [np.frombuffer(doc, dtype, offset=ADDRESS.size) for doc in choices]
        decoded = raw.decode(dtype) if isinstance(raw, SparseBoard) else decode(raw, dtype=dtype)
        yield (*decoded, refs, candidates, prior)


def collate(rows, *, decoded=False, dtype=DTYPE, board_fields=np.concatenate):
    if not decoded:
        rows = list(decoded_rows(rows, dtype=dtype))
    combat, counts, past, boards, refs, choices, priors = zip(*rows, strict=True)
    groups = np.concatenate(counts).astype(np.int64)
    # Split the wire records directly. The GPU learner can concatenate the
    # large float payload straight into its pinned transfer buffer.
    ids = np.concatenate([board["ids"] for board in boards], dtype=np.int64)
    fields = board_fields([board["fields"] for board in boards])
    board_index = np.zeros((len(rows), max(map(len, counts))), np.int64)
    board_mask = np.zeros(board_index.shape, bool)
    history = np.zeros((len(rows), max(1, max(map(len, past)))), dtype)
    history_mask = np.zeros(history.shape, bool)
    prior = np.full((len(rows), max(map(len, choices))), -1e6, np.float32)
    candidate_index = np.zeros(prior.shape, np.int64)
    addresses = []
    board_start = choice_start = 0
    for i, (count, hist, ref, candidates, p) in enumerate(zip(counts, past, refs, choices, priors, strict=True)):
        n, h, k = len(count), len(hist), len(p)
        board_index[i, :n] = np.arange(board_start, board_start + n)
        board_mask[i, :n] = True
        board_start += n
        history[i, :h] = hist
        history_mask[i, :h] = True
        prior[i, :k] = p
        candidate_index[i, :k] = np.arange(choice_start, choice_start + k)
        choice_start += k
        addresses.extend((i, *r) for r in ref)
    flat = [c for candidates in choices for c in candidates]
    candidate_groups = np.fromiter(map(len, flat), np.int64, len(flat))
    candidates = np.concatenate(flat)
    valid = prior > -1e6
    return (
        ids, fields, offsets(groups),
        board_index, board_mask, history["ids"].astype(np.int64), history["fields"].copy(),
        history_mask, candidates["ids"].astype(np.int64), candidates["fields"].copy(),
        offsets(candidate_groups), np.asarray(addresses), candidate_index, valid,
        np.asarray(combat, bool), prior,
    )


def offsets(counts):
    return np.concatenate(([0], np.cumsum(counts)))
