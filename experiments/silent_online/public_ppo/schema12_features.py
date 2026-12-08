"""Append-only Schema 12 observations on the Schema 11 token layout."""

import struct
import sys
from copy import deepcopy
from functools import lru_cache, partial
from threading import local

import numpy as np

import schema10_features as base
import schema11_features as previous
from schema10_effects import before_attack, damage_after, entry, poison_hits, upgrades
from schema11_features import (
    ATTENTION_ROLES, ID_VERSION, MODEL_IDS, PILE_ATTENTION, ROLE_IDS, selection_fields,
)


SECOND_BOSSES = ("AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS")
ADDED_TYPED = (
    "current_x_bonus", "is_curse", "unplayable", "skills", "status_count",
    "poison_lethal", "second_boss_id", *(f"second_boss_{boss}" for boss in SECOND_BOSSES),
    "skills_in_hand", "playable_skills",
)
TYPED = (*previous.TYPED, "delta_cards", *ADDED_TYPED)
FIELD_INDEX = {**previous.FIELD_INDEX, **{name: i for i, name in enumerate(ADDED_TYPED, previous.FIELDS)}}
FIELDS = previous.FIELDS + len(ADDED_TYPED)
RECORD = struct.Struct(f"<HH{FIELDS}f")
SUFFIX = struct.Struct(f"<{len(ADDED_TYPED)}f")
DTYPE = np.dtype([("ids", "<u2", 2), ("fields", "<f4", FIELDS)])
decode = partial(base.decode, dtype=DTYPE)
decoded_rows = partial(base.decoded_rows, dtype=DTYPE)
sizes = base.sizes


def unplayable(card):
    return "Unplayable" in (card.get("keywords") or ())


def model_payload(item):
    payload = previous.model_payload(item)
    if str(item.get("id", "")).startswith("CARD."):
        payload.update(is_curse=item.get("type") == "Curse", unplayable=unplayable(item))
        # These v0.114 cards add one to resolved X when currently upgraded.
        if entry(item) in ("MALAISE", "CASCADE"):
            payload["current_x_bonus"] = int(upgrades(item) > 0)
    return payload


def record(role, payload):
    # Burst's dynamic var was already hashed in Schema 11. Keep that hash and
    # expose its value again on the typed axis. Other new fields skip the sketch.
    legacy = {key: value for key, value in payload.items() if key not in ADDED_TYPED or key == "skills"}
    extra = [0.0] * len(ADDED_TYPED)
    for key in ADDED_TYPED:
        value = payload.get(key)
        if isinstance(value, (int, float)):
            extra[FIELD_INDEX[key] - previous.FIELDS] = base.transform(value)
    if boss := payload.get("second_boss_id"):
        extra[FIELD_INDEX["second_boss_id"] - previous.FIELDS] = 1.0
        if boss in SECOND_BOSSES:
            extra[FIELD_INDEX[f"second_boss_{boss}"] - previous.FIELDS] = 1.0
    return previous.record(role, legacy) + SUFFIX.pack(*extra)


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
        return cached_record(role, base.freeze(self.payload(item)))

    def group(self, name, cards):
        if (cached := self.groups.get(name)) is not None and cards == cached[0]:
            return cached[1]
        role = "deck_card" if name == "deck" else "pile_card"
        packed = b"".join(model_record(role, card) for card in cards)
        if name == "deck":
            packed = record("deck", base.deck_summary(cards)) + packed
        if cards and all(map(previous.distinct_stats, cards)):
            self.groups[name] = (deepcopy(cards), packed)
        return packed


def skill_counts(board):
    skills = [card for card in board.get("hand") or () if card.get("type") == "Skill"]
    return {
        "skills_in_hand": len(skills),
        "playable_skills": sum(bool(card.get("can_play")) for card in skills),
    }


class Effects(previous.Effects):
    def action(self, kind, bound):
        out = super().action(kind, bound)
        if kind in ("play_card", "use_potion"):
            out.setdefault("poison_lethal", False)
        return out

    def poison_kills(self, idx, preview, applied, *, resolved=False, early_tick=False):
        enemy, active = self.targets[idx]
        if "ADAPTABLE" in active:
            return False
        hp, _, remaining = damage_after(enemy["hp"], enemy["block"], *preview, active)
        poison = max(0, active.get("POISON", 0))
        if resolved or not active.get("ARTIFACT"):
            poison += applied
        if not hp or not poison:
            return False
        accelerant = self.active.get("ACCELERANT", 0)
        if early_tick:
            ticks = poison_hits(poison, accelerant)
            hp, _, remaining = damage_after(hp, 0, poison, ticks, remaining, poison=True)
            poison -= ticks
        return before_attack(hp, poison, accelerant, remaining) == 0

    def target_effect(self, out, ids, previews, applied_poison, *, resolved_poison=False):
        super().target_effect(out, ids, previews, applied_poison, resolved_poison=resolved_poison)
        out["poison_lethal"] = any(
            self.poison_kills(idx, previews.get(idx, (0, 0)), applied_poison, resolved=resolved_poison)
            for idx in ids
        )

    def play(self, card, target, resolved_preview=None):
        out = super().play(card, target, resolved_preview)
        if entry(card) == "OUTBREAK":
            # Outbreak triggers poison immediately and any remaining stacks
            # tick again at the start of the enemy turn.
            applied = (card.get("stats") or {}).get("poisonpower", 9 + 3 * upgrades(card))
            out["poison_lethal"] = any(self.poison_kills(idx, (0, 0), applied, early_tick=True)
                                       for idx in self.targets)
        return out

    def potion(self, potion, target):
        out = super().potion(potion, target)
        if target and entry(potion) == "POISON_POTION":
            stats = {key.lower(): value for key, value in (potion.get("vars") or {}).items()}
            applied = stats.get("poisonpower", 6) + self.relic_var("SNECKO_SKULL", "PoisonPower", 1)
            out["poison_lethal"] = self.poison_kills(target["index"], (0, 0), applied)
        return out


def board_groups(state, routes, models=None):
    selection = selection_fields(state) if state["decision"] == "card_select" else None
    _, source = previous.selection_context(state)
    if (state.get("selection_source") or {}) != source:
        state = dict(state, selection_source=source)
    combat = state.get("combat_state") or state
    if "hand" in combat:
        signals = state.get("root_signals") or {}
        counts = {**signals.get("counts", {}), **skill_counts(combat)}
        state = dict(state, root_signals=dict(signals, counts=counts))
    groups, cards, targets = base.board_groups(state, routes, codec=sys.modules[__name__],
                                               selection=selection, models=Models() if models is None else models)
    board, links = [], []
    summary = record("pile_attention", {})
    for group in groups:
        links.append(len(board))
        board.append(group)
        if isinstance(group, bytes) and len(group) > RECORD.size and struct.unpack_from("<H", group)[0] in PILE_ATTENTION:
            board.append(summary)
    return board, {key: links[i] for key, i in cards.items()}, {key: links[i] for key, i in targets.items()}


class CommandHistory(previous.CommandHistory):
    def packed12(self):
        records = [cached_record(f"history/{kind}", key | {("age", len(self._commands) - i)})
                   for i, (kind, _, key) in enumerate(self._commands)]
        return b"".join(records[:-1]), records[-1] if records else b""


def pack_history(history):
    if not isinstance(history, CommandHistory):
        history = CommandHistory(history.export() if history is not None else None)
    return history.packed12()


def encode_board(state, actions, bounds):
    return base.encode_board(state, actions, bounds, codec=sys.modules[__name__], models=Models())


def collate(rows, *, decoded=False):
    arrays = base.collate(rows, decoded=decoded, dtype=DTYPE)
    return (*arrays, *previous.pooling_plan(arrays[0][:, 0], arrays[2]))
