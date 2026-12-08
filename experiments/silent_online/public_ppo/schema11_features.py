"""Schema 11 records and board pooling layout."""

import math
import re
import struct
import sys
from copy import deepcopy
from functools import lru_cache, partial
from threading import local

import numpy as np

import schema10_features as base
from schema10_effects import DISCARD_CARDS, Effects as Effects10, entry


SELECTION_KINDS = ("unknown", "smith", "remove", "discard", "retain", "transform", "duplicate", "enchant")
# Public enchantment model IDs in the v0.114 catalog.
ENCHANTMENTS = frozenset("""
    ADROIT CLONE CORRUPTED DEPRECATED_ENCHANTMENT GLAM GOOPY IMBUED INKY INSTINCT
    MOCK_FREE_ENCHANTMENT MOMENTUM NIMBLE PERFECT_FIT ROYALLY_APPROVED SHARP SLITHER
    SLUMBERING_ESSENCE SOULS_POWER SOWN SPIRAL STEADY SWIFT TEZCATARAS_EMBER VIGOROUS
""".split())
# These card/potion commands open the corresponding selection in v0.114.
DISCARD_COMMANDS = frozenset({
    ("play_card", f"CARD.{name}") for name in
    (*DISCARD_CARDS, "THE_HERMIT")
}) | {("use_potion", "POTION.GAMBLERS_BREW")}
RETAIN_COMMANDS = {("play_card", "CARD.SNAP")}
PREVIEW_STATS = {
    "cost": ("cost",), "damage": ("damage",), "block": ("block",),
    "poison": ("poison", "poisonpower"), "dexterity": ("dexterity", "dexteritypower"),
    "weak": ("weak", "weakpower"), "vulnerable": ("vulnerable", "vulnerablepower"),
    "strength": ("strength", "strengthpower"), "draw": ("draw",), "discard": ("discard",),
    "energy": ("energy",), "repeat": ("repeat",), "hits": ("hits",),
    "shivs": ("shivs",), "calculateddamage": ("calculateddamage",),
    "calculatedblock": ("calculatedblock",), "ostydamage": ("ostydamage",),
}
KEYWORDS = ("Exhaust", "Ethereal", "Innate", "Unplayable", "Retain", "Sly", "Eternal")
X_UPGRADE = re.compile(r"X\{IfUpgraded:show:([+-]\d+)\}")
UPGRADED_VARIANT = re.compile(r"\{IfUpgraded:show:([^{}|+]+)\+\|\1\}")
TYPED = (*base.TYPED, "retain_this_turn", "sly_this_turn", "has_preview",
         "delta_x_bonus", "upgrade_changes_rule", "upgrades_card_variant", "changed_dynamic_vars",
         "delta_dynamic_total", "delta_dynamic_positive", "delta_dynamic_negative",
         "selection_enchantment_amount",
         *(f"selection_{kind}" for kind in SELECTION_KINDS),
         *(f"selection_enchantment_{name}" for name in sorted(ENCHANTMENTS)),
         *(f"delta_{name}" for name in PREVIEW_STATS),
         *(f"{change}_{keyword.lower()}" for change in ("added", "removed") for keyword in KEYWORDS))
FIELD_INDEX = {name: i for i, name in enumerate(TYPED, 1)}
SKETCH_OFFSET = 1 + len(TYPED)
# Keep the existing feature and sketch indices for older Schema 11 weights.
FIELD_INDEX["delta_cards"] = SKETCH_OFFSET + base.SKETCH
FIELDS = FIELD_INDEX["delta_cards"] + 1
RECORD = struct.Struct(f"<HH{FIELDS}f")
DTYPE = np.dtype([("ids", "<u2", 2), ("fields", "<f4", FIELDS)])
ROLE_IDS = {**base.ROLE_IDS, "pile_attention": len(base.ROLE_IDS) + 1}
MODEL_IDS, ID_VERSION = base.MODEL_IDS, base.ID_VERSION
ATTENTION_ROLES = ("deck", "draw_pile", "discard_pile", "player")
PILE_ATTENTION = {ROLE_IDS[role]: i + 1 for i, role in enumerate(ATTENTION_ROLES[:3])}
SUMMARY = ROLE_IDS["pile_attention"]
SPLIT_POOLS = {
    ROLE_IDS["enemy"]: (ROLE_IDS["intent"],),
    ROLE_IDS["equipment"]: (ROLE_IDS["relic"],),
    ROLE_IDS["macro"]: tuple(ROLE_IDS[name] for name in ("hallway_odds", "elite_odds", "event_odds")),
}
POOL_QUERIES = np.zeros(max(ROLE_IDS.values()) + 1, dtype=np.int64)
POOL_QUERIES[ROLE_IDS["player"]] = len(ATTENTION_ROLES)
for role, query in PILE_ATTENTION.items():
    POOL_QUERIES[role] = query
SECOND_POOL = np.zeros((len(POOL_QUERIES), len(POOL_QUERIES)), dtype=bool)
for role, first in SPLIT_POOLS.items():
    SECOND_POOL[role] = True
    SECOND_POOL[role, list(first)] = False
decode = partial(base.decode, dtype=DTYPE)
decoded_rows = partial(base.decoded_rows, dtype=DTYPE)
sizes = base.sizes


def selection_context(state):
    if state.get("decision") != "card_select":
        return "unknown", {}
    previous = state.get("previous_choice")
    if previous:
        command, _, bound = previous
        if command == "remove_card":
            return "remove", {}
        if command == "choose_option":
            option = bound.get("option", {}).get("option_id")
            if option == "SMITH":
                return "smith", {}
            if option == "REMOVE_CARD":
                return "remove", {}
    native = (state.get("card_selection") or {}).get("kind")
    kind = native if native in SELECTION_KINDS else "unknown"
    if not base.combat_domain(state) or kind in ("smith", "remove", "enchant"):
        return kind, {}
    source = state.get("selection_source") or {}
    issuer = source.get("kind"), source.get("id")
    if issuer[0] not in ("play_card", "use_potion", "end_turn"):
        return kind, {}
    source_kind = "unknown"
    if issuer in DISCARD_COMMANDS:
        source_kind = "discard"
    elif issuer in RETAIN_COMMANDS:
        source_kind = "retain"
    if kind != "unknown" and source_kind != "unknown" and kind != source_kind:
        return kind, {}
    if previous:
        command, _, bound = previous
        if issuer != (command, (bound.get("card") or bound.get("potion") or {}).get("id")):
            return kind, {}
    elif kind == "unknown" or kind != source_kind:
        return kind, {}
    return source_kind if kind == "unknown" else kind, source


def selection_kind(state):
    return selection_context(state)[0]


def selection_fields(state):
    kind = selection_kind(state)
    fields = {f"selection_{kind}": True}
    if kind == "enchant":
        native = state.get("card_selection") or {}
        if ident := native.get("enchantment_id"):
            enchantment = ident.rsplit(".", 1)[-1]
            if enchantment in ENCHANTMENTS:
                fields[f"selection_enchantment_{enchantment}"] = True
            else:
                fields["selection_enchantment_id"] = ident
            fields["selection_enchantment_amount"] = native.get("amount")
        else:
            previous = state.get("previous_choice")
            if previous and previous[0] == "choose_option":
                bound = previous[2]
                option = bound.get("option") or {}
                fields["selection_event"] = bound.get("event_id")
                fields["selection_option"] = option.get("option_id") or option.get("text_key")
    return fields


def model_payload(item):
    payload = base.model_payload(item)
    if "after_upgrade" not in item:
        return payload
    preview = payload.pop("after_upgrade", None)
    payload["has_preview"] = bool(preview)
    if not preview:
        return payload
    raw_after = preview.get("stats")
    before = tuple((k, base.freeze(v)) for k, v in (preview.get("before_stats", item.get("stats")) or {}).items())
    after = None if raw_after is None else tuple((k, base.freeze(v)) for k, v in raw_after.items())
    payload.update(upgrade_deltas(
        before, after, preview.get("before_cost", item.get("cost")), preview.get("cost"),
        preview.get("description") or "", tuple(preview.get("added_keywords") or ()),
        tuple(preview.get("removed_keywords") or ()),
        (item.get("enchantment_state") or {}).get("id") == "ENCHANTMENT.STEADY",
    ))
    return payload


@lru_cache(maxsize=4096)
def upgrade_deltas(raw_before, raw_after, before_cost, after_cost, description, added, removed, steady):
    payload = {}
    before = {k.lower(): v for k, v in raw_before}
    after = {k.lower(): v for k, v in raw_after or ()}
    changes = [after.get(name, 0) - before.get(name, 0) for name in sorted(before.keys() | after.keys())
               if isinstance(before.get(name, 0), (int, float)) and isinstance(after.get(name, 0), (int, float))]
    if raw_after is not None or not before:
        payload.update(changed_dynamic_vars=sum(delta != 0 for delta in changes),
                       delta_dynamic_total=sum(changes),
                       delta_dynamic_positive=sum(delta for delta in changes if delta > 0),
                       delta_dynamic_negative=sum(delta for delta in changes if delta < 0))
    # Some v0.114 upgrades branch on IsUpgraded in OnPlay and leave DynamicVars unchanged.
    # Read the structured localization markup without adding prose to the sketch.
    payload["upgrade_changes_rule"] = "{IfUpgraded:" in description
    payload["upgrades_card_variant"] = bool(UPGRADED_VARIANT.search(description))
    if match := X_UPGRADE.search(description):
        payload["delta_x_bonus"] = int(match[1])
    before["cost"], after["cost"] = before_cost, after_cost
    for stat, names in (*PREVIEW_STATS.items(), ("cards", ("cards",))):
        old = next((before[n] for n in names if n in before), None)
        new = next((after[n] for n in names if n in after), None)
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            payload[f"delta_{stat}"] = new - old
        elif isinstance(new, (int, float)) and old is None:
            payload[f"delta_{stat}"] = new
        elif isinstance(old, (int, float)) and stat != "cost" and after.keys() - {"cost"}:
            payload[f"delta_{stat}"] = -old
    for change, changed in (("added", added), ("removed", removed)):
        if change == "removed" and steady:
            changed = tuple(word for word in changed if word != "Retain")
        payload.update({f"{change}_{word.lower()}": True for word in KEYWORDS if word in changed})
    return payload


SKETCH_OMIT = {"after_upgrade", "description"}


def sketch(features, path, value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key not in SKETCH_OMIT:
                sketch(features, path + "/" + key, child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            sketch(features, path + "/*", child)
    else:
        base.sketch(features, path, value, SKETCH_OFFSET)


def record(role, payload):
    features = [0.0] * FIELDS
    features[0] = math.log1p(payload.get("count", 0))
    for key, value in payload.items():
        if key in FIELD_INDEX and isinstance(value, (int, float)):
            features[FIELD_INDEX[key]] = base.transform(value)
        elif key not in SKETCH_OMIT and key != "count" and (key != "id" or value not in MODEL_IDS):
            sketch(features, key, value)
    return RECORD.pack(ROLE_IDS[role], base.model_id(payload), *features)


@lru_cache(maxsize=16384)
def cached_record(role, key):
    return record(role, base.unfreeze(key))


def model_record(role, item):
    return cached_record(role, base.freeze(model_payload(item)))


def intent_record(intent):
    if "damage" in intent:
        hits = intent.get("hits", 1)
        intent = dict(intent, hits=hits, total_damage=intent.get("total_damage", intent["damage"] * hits))
    return model_record("intent", intent)


_card_groups = local()


def distinct_stats(card):
    # Dict equality ignores field order. Case-insensitive aliases use source order.
    preview = card.get("after_upgrade") or {}
    for stats in (card.get("stats"), card.get("vars"), preview.get("before_stats"), preview.get("stats")):
        if stats and len(stats) != len({name.lower() for name in stats}):
            return False
    return True


class Models:
    """Share normalized public cards between this board and its candidate documents."""

    def __init__(self):
        self.payloads = {}
        if not hasattr(_card_groups, "recent"):
            _card_groups.recent = {}
        self.groups = _card_groups.recent

    def payload(self, item):
        key = id(item)
        if key not in self.payloads:
            self.payloads[key] = (item, model_payload(item))
        return self.payloads[key][1]

    def record(self, role, item):
        return cached_record(role, base.freeze(self.payload(item)))

    def group(self, name, cards):
        previous = self.groups.get(name)
        if previous is not None and cards == previous[0]:
            return previous[1]
        role = "deck_card" if name == "deck" else "pile_card"
        packed = b"".join(model_record(role, card) for card in cards)
        if name == "deck":
            packed = record("deck", base.deck_summary(cards)) + packed
        if cards and all(map(distinct_stats, cards)):
            self.groups[name] = (deepcopy(cards), packed)
        return packed


class Effects(Effects10):
    def selection_discard_source(self):
        kind, source = selection_context(self.state)
        return entry(source) if kind == "discard" else None

    def end_turn(self):
        out = super().end_turn()
        if self.retains_hand() and "draw" in out:
            kept = sum("Ethereal" not in (card.get("keywords") or ())
                       for card in self.board.get("hand", ()))
            out["draw"] = min(out["draw"], max(0, 10 - kept - out["shivs"]))
            out["draw_unknown"] = bool(out["draw"])
        return out


def board_groups(state, routes, models=None):
    selection = selection_fields(state) if state["decision"] == "card_select" else None
    _, source = selection_context(state)
    if (state.get("selection_source") or {}) != source:
        state = dict(state, selection_source=source)
    groups, cards, targets = base.board_groups(state, routes, codec=sys.modules[__name__], selection=selection,
                                               models=Models() if models is None else models)
    board = []
    links = []
    summary = record("pile_attention", {})
    for group in groups:
        links.append(len(board))
        board.append(group)
        if isinstance(group, bytes) and len(group) > RECORD.size:
            if struct.unpack_from("<H", group)[0] in PILE_ATTENTION:
                board.append(summary)
    return board, {k: links[v] for k, v in cards.items()}, {k: links[v] for k, v in targets.items()}


@lru_cache(maxsize=16384)
def history_record(kind, key, age):
    return cached_record(f"history/{kind}", key | {("age", age)})


class CommandHistory(base.CommandHistory):
    def packed11(self):
        length = len(self._commands)
        if not length:
            return b"", b""
        records = [history_record(kind, key, length - i) for i, (kind, _, key) in enumerate(self._commands)]
        return b"".join(records[:-1]), records[-1]


def pack_history(history):
    if history is None:
        return b"", b""
    if not isinstance(history, CommandHistory):
        history = CommandHistory(history.export())
    return history.packed11()


def encode_board(state, actions, bounds):
    return base.encode_board(state, actions, bounds, codec=sys.modules[__name__], models=Models())


def pooling_plan(roles, groups):
    """Map embedded records to child pools, then child pools to board tokens."""
    roots = groups[:-1]
    root_roles = roles[roots]
    root_mask = root_roles != SUMMARY
    tokens = np.repeat(np.arange(len(roots)), np.diff(groups))
    rows = np.arange(len(roles))
    child = rows != roots[tokens]
    tokens, rows = tokens[child], rows[child]
    columns = SECOND_POOL[root_roles[tokens], roles[rows]]
    summary = np.r_[~root_mask[1:], False][tokens] if len(roots) else np.empty(0, bool)
    keys = np.concatenate((2 * tokens + columns, 2 * (tokens[summary] + 1)))
    rows = np.concatenate((rows, rows[summary]))
    # Preserve the original child order inside each pool and the pool order inside each token.
    order = np.argsort(keys, kind="stable")
    sizes = np.bincount(keys, minlength=2 * len(roots))
    active = sizes != 0
    pools = np.zeros_like(sizes)
    pools[active] = np.arange(1, active.sum() + 1)

    queries = np.zeros_like(roots)
    queries[root_roles == ROLE_IDS["player"]] = len(ATTENTION_ROLES)
    summaries = np.flatnonzero(~root_mask)
    queries[summaries] = POOL_QUERIES[root_roles[summaries - 1]]
    # Pool zero is a dummy with a zeroed result, so missing pools always use index zero.
    counts = np.r_[1, sizes[active]]
    pool_queries = np.r_[0, np.repeat(queries, 2)[active]]
    return (roots.copy(), root_mask, np.r_[0, rows[order]], base.offsets(counts),
            np.repeat(np.arange(len(counts)), counts), np.repeat(pool_queries, counts), pools.reshape(-1, 2))


def collate(rows, *, decoded=False):
    arrays = base.collate(rows, decoded=decoded, dtype=DTYPE)
    return (*arrays, *pooling_plan(arrays[0][:, 0], arrays[2]))
