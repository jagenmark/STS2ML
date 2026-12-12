"""Append-only Schema 12 observations on the Schema 11 token layout."""

import marshal
import os
import struct
import sys
from functools import lru_cache, partial
from threading import local
from types import SimpleNamespace

import numpy as np

import schema10_features as base
import schema11_features as previous
from public_odds import patch_monster_rule, patch_odds
from schema10_effects import entry, upgrades
from schema12_effects import Effects, segments
from schema11_features import (
    ATTENTION_ROLES, ID_VERSION, MODEL_IDS, PILE_ATTENTION, ROLE_IDS, selection_fields,
)


SECOND_BOSSES = ("AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS")
ADDED_TYPED = (
    "current_x_bonus", "is_curse", "unplayable", "skills", "status_count",
    "poison_lethal", "second_boss_id", *(f"second_boss_{boss}" for boss in SECOND_BOSSES),
    "skills_in_hand", "playable_skills", "is_reviving", "targetable",
    "schema12_target_index", "reviving_segments",
)
TYPED = (*previous.TYPED, "delta_cards", *ADDED_TYPED)
FIELD_INDEX = {**previous.FIELD_INDEX, **{name: i for i, name in enumerate(ADDED_TYPED, previous.FIELDS)}}
FIELDS = previous.FIELDS + len(ADDED_TYPED)
# Store preview differences separately. Their projection reuses the weights of
# the corresponding S11 fields, with a trainable mix initialized to zero on conversion.
CORRECTED_FIELDS = (
    "hits", "preview_damage", "net_damage", "enemy_hp_after", "enemy_block_after", "lethal",
    "poison_applied", "poison_before_attack", "discard", "sly", "energy_gain", "energy_after",
    "draw", "draw_unknown", "block_gain", "player_block_after", "player_hp_after", "player_hp_loss",
    "incoming_damage", "uncertain", "shivs", "discard_end_turn",
    "probability",
)
CORRECTION_INDICES = tuple(previous.FIELD_INDEX[key] for key in CORRECTED_FIELDS) + tuple(
    range(previous.SKETCH_OFFSET, previous.SKETCH_OFFSET + base.SKETCH)
)
WIRE_FIELDS = FIELDS + len(CORRECTION_INDICES)
RECORD = struct.Struct(f"<HH{WIRE_FIELDS}f")
SUFFIX = struct.Struct(f"<{len(ADDED_TYPED)}f")
CORRECTION = struct.Struct(f"<{len(CORRECTION_INDICES)}f")
_EMPTY_CORRECTION = bytes(CORRECTION.size)
_EMPTY_SUFFIX = bytes(SUFFIX.size)
_EXTRA_INDEX = {key: i for i, key in enumerate(ADDED_TYPED)}
_AGE_OFFSET = struct.calcsize("<HH") + 4 * FIELD_INDEX["age"]
_AGES = tuple(struct.pack("<f", base.transform(i)) for i in range(base.HISTORY_LIMIT + 1))
DTYPE = np.dtype([("ids", "<u2", 2), ("fields", "<f4", WIRE_FIELDS)])
decode = partial(base.decode, dtype=DTYPE)
decoded_rows = partial(base.decoded_rows, dtype=DTYPE)
sizes = base.sizes


def unplayable(card):
    return "Unplayable" in (card.get("keywords") or ())


def model_payload(item):
    payload = previous.model_payload(item)
    if "is_reviving" in item:
        payload.update(is_reviving=item["is_reviving"], targetable=item["targetable"])
    if str(item.get("id", "")).startswith("CARD."):
        payload.update(is_curse=item.get("type") == "Curse", unplayable=unplayable(item))
        # These v0.114 cards add one to resolved X when currently upgraded.
        if entry(item) in ("MALAISE", "CASCADE"):
            payload["current_x_bonus"] = int(upgrades(item) > 0)
    return payload


_repeated = local()
_REUSED_ROLES = frozenset((
    "macro", "player", "equipment", "enemy", "action/select_cards", "action/use_potion",
    "pile_attention", *base.PILES,
))


_key_encoder = None
_freeze = base.freeze


def _cache_key(value):
    # Both codecs retain dict insertion order and distinguish integers,
    # floats and booleans. Lists and tuples are equivalent in the sketch
    # and model canonicalization. Keep out-of-range integers on marshal.
    if _key_encoder is not None:
        try:
            return _key_encoder(value)
        except (TypeError, ValueError, OverflowError):
            return (marshal.dumps(value, 2),)
    return marshal.dumps(value, 2)


def _reuse(role, payload, encode):
    # These are JSON-like public fields. Preserve insertion order (including
    # nested fields) and numeric types: both can matter to the sketch. Use
    # the complete bytes as a short-lived key, never deserialize them.
    try:
        cache = _repeated.records
    except AttributeError:
        _repeated.records = cache = {}
    key = encode, role, _cache_key(payload)
    if (packed := cache.get(key)) is None:
        packed = encode(role, payload)
        if len(cache) >= 1024:
            cache.clear()
        cache[key] = packed
    return packed


def record(role, payload, event_odds=None):
    if role in _REUSED_ROLES:
        return _reuse(role, payload, _record)
    return _record(role, payload, event_odds)


def _record(role, payload, event_odds=None):
    overrides = payload.get("_schema12_overrides")
    if role == "event_odds" and event_odds is not None:
        probability = event_odds.get(payload["id"].removeprefix("EVENT."), 0.0)
        if probability != payload["probability"]:
            overrides = {"probability": probability}
    if role.endswith("/choose_card_reward_alternative"):
        role = role.replace("choose_card_reward_alternative", "choose_option")
    if role == "enemy" and "target_index" in payload:
        payload = dict(payload)
        payload.setdefault("schema12_target_index", payload.pop("target_index"))
    # Burst's dynamic var was already hashed in Schema 11. Keep that hash and
    # expose its value again on the typed axis. Other new fields skip the sketch.
    legacy = payload
    extra = None
    for key, value in payload.items():
        index = _EXTRA_INDEX.get(key)
        if index is not None:
            if extra is None:
                extra = [0.0] * len(ADDED_TYPED)
            if isinstance(value, (int, float)):
                extra[index] = base.transform(value)
            if key == "skills":
                continue
        elif key != "schema12_final_boss_cleared" and not key.startswith("_schema12_"):
            continue
        if legacy is payload:
            legacy = payload.copy()
        del legacy[key]
    if boss := payload.get("second_boss_id"):
        extra[FIELD_INDEX["second_boss_id"] - previous.FIELDS] = 1.0
        if boss in SECOND_BOSSES:
            extra[FIELD_INDEX[f"second_boss_{boss}"] - previous.FIELDS] = 1.0
    inherited = previous.record(role, legacy)
    corrections = _EMPTY_CORRECTION
    if overrides:
        revised = legacy.copy()
        for key, value in overrides.items():
            if value is None:
                revised.pop(key, None)
            else:
                revised[key] = value
        old_fields = previous.RECORD.unpack(inherited)[2:]
        new_fields = previous.RECORD.unpack(previous.record(role, revised))[2:]
        corrections = CORRECTION.pack(*(new_fields[i] - old_fields[i] for i in CORRECTION_INDICES))
    return inherited + (_EMPTY_SUFFIX if extra is None else SUFFIX.pack(*extra)) + corrections


# The learner uses a different interpreter and reads the already packed wire.
_record_python = _record
_model_payload_python = model_payload
_native = None
_unfreeze = base.unfreeze
if (sys.version_info[:2] == (3, 14) and os.getenv("PUBLIC_MODEL_SCHEMA") == "13"
        and os.getenv("PUBLIC_SCHEMA13_FASTWIRE") == "1"):
    from importlib import import_module

    for name in ("_schema12_wire_v4", "_schema12_wire_v3", "_schema12_wire_v2", "_schema12_wire"):
        try:
            module = import_module(name)
            if name == "_schema12_wire_v4":
                from pathlib import Path

                try:
                    from _schema12_build import source_digest

                    expected = source_digest(Path(__file__).parent)
                except (FileNotFoundError, ModuleNotFoundError):
                    continue
                if getattr(module, "SOURCE_SHA256", None) != expected:
                    continue
            _native = module
            break
        except ModuleNotFoundError as exc:
            if exc.name != name or name == "_schema12_wire":
                raise
    _record = _native.pack
    if hasattr(_native, "freeze"):
        from response_wire import load_msgspec
        from settings import OUTPUT

        _freeze = _native.freeze
        if (package := load_msgspec(OUTPUT.parent / "public-ppo-schema13-wire-deps")) is not None:
            _key_encoder = package.msgpack.encode
    if hasattr(_native, "board_frame"):
        _unfreeze = _native.unfreeze
        model_payload = partial(_native.model_payload, model_payload)


@lru_cache(maxsize=16384)
def cached_record(role, key):
    return record(role, _unfreeze(key))


def model_record(role, item):
    return cached_record(role, _freeze(model_payload(item)))


def intent_record(intent):
    if "base_damage" in intent:
        intent = {key: value for key, value in intent.items() if key != "base_damage"}
    if "damage" in intent:
        hits = intent.get("hits", 1)
        intent = dict(intent, hits=hits, total_damage=intent.get("total_damage", intent["damage"] * hits))
    return _reuse("intent", intent, model_record)


_card_groups = local()


class Models:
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
        if role != "hand":
            return _reuse(role, item, model_record)
        cache = self.groups.setdefault("hand", {})
        # Per-target previews are bound separately and omitted by model_payload.
        keyed = item
        if "damage_by_target" in item:
            keyed = item.copy()
            del keyed["damage_by_target"]
        key = _cache_key(keyed)
        if (hit := cache.get(key)) is not None:
            return hit
        # The card's action normally follows immediately. Share its model
        # payload within this decision and retain only bytes across frames.
        payload = model_payload(item)
        self.payloads[id(item)] = item, payload
        packed = cached_record(role, _freeze(payload))
        if len(cache) >= 512:
            cache.clear()
        cache[key] = packed
        return packed

    def equipment(self, player):
        key = _cache_key((player.get("relics"), player.get("potions"), player.get("potion_slots")))
        cache = self.groups.setdefault("equipment", {})
        if (cached := cache.get(key)) is not None:
            return cached
        packed = b"".join(base.equipment_group(player, record, self.record))
        if len(cache) >= 8:
            del cache[next(iter(cache))]
        cache[key] = packed
        return packed

    def group(self, name, cards):
        if not cards and name != "deck":
            return b""
        key = _cache_key(cards)
        cache = self.groups.get(name)
        if cache is None:
            self.groups[name] = cache = {}
        if (cached := cache.get(key)) is not None:
            return cached
        role = "deck_card" if name == "deck" else "pile_card"
        packed = b"".join(self.record(role, card) for card in cards)
        if name == "deck":
            packed = record("deck", base.deck_summary(cards)) + packed
        if cards:
            # A thread can see interleaved decks and piles from four lanes.
            # Keep immutable keys and bytes only, never references to live cards.
            if len(cache) >= 4:
                del cache[next(iter(cache))]
            cache[key] = packed
        return packed


def skill_counts(board):
    skills = [card for card in board.get("hand") or () if card.get("type") == "Skill"]
    return {
        "skills_in_hand": len(skills),
        "playable_skills": sum(bool(card.get("can_play")) for card in skills),
    }


def live_enemy_view(state, *, history=True):
    # Reviving enemies belong to the combat rules. Summarize them on the
    # phase token to preserve the trainable S11 attention and pooling layout.
    view = state
    keys = ("enemies", "public_combat_history", "combat_state") if history else ("enemies", "combat_state")
    for key in keys:
        if not (value := state.get(key)):
            continue
        if key == "enemies":
            filtered = [enemy for enemy in value if not enemy.get("is_reviving")]
            if len(filtered) == len(value):
                continue
        elif key == "combat_state":
            filtered = live_enemy_view(value, history=history)
            if filtered is value:
                continue
        else:
            filtered = [live_enemy_view(row) for row in value]
            if all(a is b for a, b in zip(value, filtered, strict=True)):
                continue
        if view is state:
            view = state.copy()
        view[key] = filtered
    return view


_summary = record("pile_attention", {})


def board_groups(state, routes, models=None):
    selection = selection_fields(state) if state["decision"] == "card_select" else None
    _, source = previous.selection_context(state)
    if (state.get("selection_source") or {}) != source:
        state = dict(state, selection_source=source)
    combat = state.get("combat_state") or state
    if "hand" in combat:
        signals = state.get("root_signals") or {}
        counts = {**signals.get("counts", {}), **skill_counts(combat)}
        reviving = [enemy for enemy in combat["enemies"] if enemy.get("is_reviving")]
        if reviving:
            counts.update(is_reviving=len(reviving),
                          reviving_segments=sum(segments(enemy, {}) for enemy in reviving))
        state = dict(state, root_signals=dict(signals, counts=counts))
    state = live_enemy_view(state, history=False)
    codec = sys.modules[__name__]
    if (macro := state.get("macro_context")) and (odds := macro.get("public_odds")):
        current = macro.get("_schema12_public_odds") or patch_odds(odds)
        if current is not odds:
            summary = {k: v for k, v in current.items() if k not in ("hallway_odds", "elite_odds", "event_odds")}
            if "event_odds" in current:
                event_odds = current["event_odds"]
                inherited = odds.get("event_odds") or {}
                summary["added_event_odds"] = {k: v for k, v in event_odds.items() if k not in inherited}
                codec = SimpleNamespace(record=partial(record, event_odds=event_odds), intent_record=intent_record)
            state = dict(state, macro_context=dict(macro, _schema12_overrides={"public_odds": summary}))
    groups, cards, targets = base.board_groups(state, routes, codec=codec,
                                               selection=selection, models=Models() if models is None else models)
    board, links = [], []
    summary = _summary
    for group in groups:
        links.append(len(board))
        board.append(group)
        if isinstance(group, bytes) and len(group) > RECORD.size and struct.unpack_from("<H", group)[0] in PILE_ATTENTION:
            board.append(summary)
    return board, {key: links[i] for key, i in cards.items()}, {key: links[i] for key, i in targets.items()}


class CommandHistory(previous.CommandHistory):
    def packed12(self):
        # Age occupies a dedicated float, outside the sketch. Reuse the same
        # encoded command across successive decisions instead of caching up
        # to HISTORY_LIMIT copies of its payload under different ages.
        n = len(self._commands)
        if not n:
            return b"", b""
        records = [cached_record(f"history/{kind}", key) for kind, _, key in self._commands]
        prefix = bytearray().join(records[:-1])
        for i in range(n - 1):
            offset = i * RECORD.size + _AGE_OFFSET
            prefix[offset:offset + 4] = _AGES[n - i]
        latest = records[-1]
        return bytes(prefix), latest[:_AGE_OFFSET] + _AGES[1] + latest[_AGE_OFFSET + 4:]


def pack_history(history):
    if not isinstance(history, CommandHistory):
        history = CommandHistory(history.export() if history is not None else None)
    return history.packed12()


class PreviewCorrections:
    def __init__(self, state):
        live = live_enemy_view(state, history=False)
        self.inherited = previous.Effects(live)
        self.current = Effects(state, self.inherited if live is state else None)
        # Reattachment can change lethal inside the base play. Keep both
        # passes for those encounters and for filtered enemy views.
        self.share_play = live is state and not any(
            segments(enemy, powers) for enemy, powers in self.current.targets.values()
        )

    def action(self, kind, bound):
        original = bound
        shared = False
        if kind == "play_card":
            card = bound["card"]
            previews = card.get("damage_by_target") or ()
            hit = bound.get("damage_on_target") or {}
            if "schema12_legacy_repeat" in hit or any("schema12_legacy_repeat" in p for p in previews):
                def legacy_repeat(row):
                    return dict(row, repeat=row["schema12_legacy_repeat"]) if "schema12_legacy_repeat" in row else row

                original = {**bound, "card": dict(card, damage_by_target=[legacy_repeat(p) for p in previews])}
                if hit:
                    original["damage_on_target"] = legacy_repeat(hit)
            elif self.share_play and entry(card) != "DISMANTLE":
                shared = True
        if shared:
            out = {}
            corrected = self.current.action(kind, bound, inherited=out)
        else:
            out = self.inherited.action(kind, original)
            corrected = self.current.action(kind, bound)
        comparable = dict(out, poison_lethal=corrected["poison_lethal"]) if "poison_lethal" in corrected else out
        delta = {}
        if comparable != corrected:
            delta = {key: corrected.get(key) for key in out.keys() | corrected.keys()
                     if key != "poison_lethal" and out.get(key) != corrected.get(key)}
        if (rule := bound.get("target_rule")) and (updated := patch_monster_rule(rule)) is not rule:
            delta["target_rule"] = updated
        if delta:
            out["_schema12_overrides"] = delta
        if "poison_lethal" in corrected:
            out["poison_lethal"] = corrected["poison_lethal"]
        return out


_CODEC = SimpleNamespace(Effects=PreviewCorrections, RECORD=RECORD, record=record, model_record=model_record,
                         model_payload=model_payload, board_groups=board_groups, pack_history=pack_history,
                         selection_fields=selection_fields)


def _board_frame(combat, groups, history):
    if not isinstance(history, CommandHistory):
        history = CommandHistory(history.export() if history is not None else None)
    return _native.board_frame(combat, groups, history._commands, cached_record, RECORD.size, _AGE_OFFSET, _AGES)


if hasattr(_native, "board_frame"):
    _CODEC.board_frame = _board_frame


_actor_models = Models
if hasattr(_native, "PreviewCorrections"):
    _CODEC.Effects = _native.PreviewCorrections
    _actor_models = _native.Models


def encode_board(state, actions, bounds):
    return base.encode_board(state, actions, bounds, codec=_CODEC, models=_actor_models())


def collate(rows, *, decoded=False, board_fields=np.concatenate):
    arrays = base.collate(rows, decoded=decoded, dtype=DTYPE, board_fields=board_fields)
    return (*arrays, *previous.pooling_plan(arrays[0][:, 0], arrays[2]))
