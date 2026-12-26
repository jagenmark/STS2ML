"""Explicit player-visible feature projection for macro decision records.

Only the keys read in this module enter the network. In particular, run/decision
IDs, seeds, source, game version, metadata, chosen actions, and outcomes are not
features. Labels are returned separately. Fit a Vocabulary on the training split
only; validation/test entities then map to UNK instead of changing the model.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from .schema import MAX_CANDIDATES, MAX_ENTITIES

PAD = "<PAD>"
UNK = "<UNK>"
MAX_STATE_TOKENS = MAX_ENTITIES
MAX_ACTIONS = MAX_CANDIDATES
NUMERIC_SCALES = (
    ("ascension", 10.0),
    ("act", 3.0),
    ("floor", 60.0),
    ("hp", 100.0),
    ("max_hp", 100.0),
    ("gold", 1000.0),
)
NUMERIC_DIM = 2 * len(NUMERIC_SCALES) + 3 + 2
STATE_FEATURE_DIM = 2
ACTION_FEATURE_DIM = 4


def _token(namespace: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{namespace} must be a nonempty string")
    return f"{namespace}:{value}"


def _entity_token(entity_id: Any) -> str:
    # The type embedding distinguishes cards, relics and potions; sharing this
    # namespace ties action entities to the identical observed game identifier.
    return _token("entity", entity_id)


def _record_tokens(record: Mapping[str, Any]) -> Iterable[str]:
    observation = record["observation"]
    yield _token("character", observation["character"])
    yield _token("decision", observation["decision_type"])
    for card in observation.get("deck", []):
        yield _entity_token(card["id"])
    for key in ("relics", "potions"):
        for entity_id in observation.get(key, []):
            yield _entity_token(entity_id)
    for action in record["candidates"]:
        yield _token("action_kind", action["kind"])
        if action.get("entity_id") is not None:
            yield _entity_token(action["entity_id"])


@dataclass
class Vocabulary:
    """Stable token vocabulary, serialized as an ordered list with PAD/UNK first."""

    tokens: Sequence[str]
    token_to_id: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.tokens = tuple(self.tokens)
        if len(self.tokens) < 2 or self.tokens[:2] != (PAD, UNK):
            raise ValueError("Vocabulary must reserve index 0 for PAD and 1 for UNK")
        if any(not isinstance(token, str) for token in self.tokens):
            raise ValueError("Vocabulary tokens must be strings")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Vocabulary tokens must be unique")
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}

    @classmethod
    def build(cls, records: Iterable[Mapping[str, Any]]) -> Vocabulary:
        observed = {token for record in records for token in _record_tokens(record)}
        return cls((PAD, UNK, *sorted(observed)))

    def encode(self, token: str) -> int:
        return self.token_to_id.get(token, 1)

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def size(self) -> int:
        return len(self)

    def to_dict(self) -> dict[str, Any]:
        return {"version": 1, "tokens": list(self.tokens)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Vocabulary:
        if payload.get("version") != 1:
            raise ValueError("Unsupported vocabulary version")
        return cls(payload["tokens"])


def _number_pair(value: Any, scale: float, name: str) -> list[float]:
    if value is None:
        return [0.0, 0.0]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number or null")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number or null")
    return [float(value) / scale, 1.0]


def _numeric(observation: Mapping[str, Any]) -> list[float]:
    values = [
        feature
        for name, scale in NUMERIC_SCALES
        for feature in _number_pair(observation.get(name), scale, name)
    ]
    values.extend(
        len(observation.get(name, [])) / scale
        for name, scale in (("deck", 50.0), ("relics", 25.0), ("potions", 5.0))
    )
    hp, max_hp = observation.get("hp"), observation.get("max_hp")
    if hp is None or max_hp is None or max_hp <= 0:
        values.extend((0.0, 0.0))
    else:
        values.extend((float(hp) / float(max_hp), 1.0))
    return values


def _padded(
    values: list[int] | list[float], mask: torch.Tensor, dtype: torch.dtype, *features: int
) -> torch.Tensor:
    """Pack real entries in row order, allocating padding only in the output tensor."""
    packed = torch.tensor(values, dtype=dtype).view(-1, *features)
    if len(packed) == mask.numel():
        return packed.view(*mask.shape, *features)
    result = packed.new_zeros((*mask.shape, *features))
    result[mask] = packed
    return result


def collate_records(
    records: Sequence[Mapping[str, Any]],
    vocab: Vocabulary,
    device: torch.device | str = "cpu",
    *,
    max_state_tokens: int = MAX_STATE_TOKENS,
    max_actions: int = MAX_ACTIONS,
) -> dict[str, torch.Tensor]:
    """Batch records without truncation or inclusion of non-feature fields.

    ``state_mask`` / ``action_mask`` are True for real entities / legal candidates.
    Actions are candidate-relative, so labels are indices into this batch's padded
    candidate lists, never a global action vocabulary. Missing policy labels use
    target -1 and policy_mask=False. Missing outcome labels use a zero placeholder
    and value_mask=False; they must never be treated as defeats.
    """
    if not records:
        raise ValueError("Cannot collate an empty batch")
    if max_state_tokens < 1 or max_actions < 1:
        raise ValueError("Batch limits must be positive")
    state_lengths = [
        sum(len(record["observation"].get(key, [])) for key in ("deck", "relics", "potions"))
        for record in records
    ]
    action_lengths = [len(record["candidates"]) for record in records]
    if max(state_lengths) > max_state_tokens:
        raise ValueError(f"State has more than {max_state_tokens} entities; truncation is disabled")
    if min(action_lengths) < 1 or max(action_lengths) > max_actions:
        raise ValueError(f"Each record needs 1..{max_actions} candidate actions")
    state_size, action_size = max(1, max(state_lengths)), max(action_lengths)
    state_tokens, state_types, state_features = [], [], []
    context_tokens, numeric = [], []
    action_tokens, action_kinds, action_features = [], [], []
    policy_targets, value_targets, value_mask = [], [], []
    for record in records:
        observation = record["observation"]
        context_tokens.append(
            [
                vocab.encode(_token("character", observation["character"])),
                vocab.encode(_token("decision", observation["decision_type"])),
            ]
        )
        numeric.append(_numeric(observation))
        entities = [
            (card["id"], 1, _number_pair(card.get("upgrades"), 3.0, "upgrades"))
            for card in observation.get("deck", [])
        ]
        for key, entity_type in (("relics", 2), ("potions", 3)):
            entities.extend((entity_id, entity_type, [0.0, 0.0]) for entity_id in observation.get(key, []))
        for entity_id, entity_type, features in entities:
            state_tokens.append(vocab.encode(_entity_token(entity_id)))
            state_types.append(entity_type)
            state_features.extend(features)
        action_ids = []
        for action in record["candidates"]:
            action_id = action["action_id"]
            if not isinstance(action_id, str) or not action_id:
                raise ValueError("Each candidate action_id must be a nonempty string")
            action_ids.append(action_id)
            entity_id = action.get("entity_id")
            action_tokens.append(0 if entity_id is None else vocab.encode(_entity_token(entity_id)))
            action_kinds.append(vocab.encode(_token("action_kind", action["kind"])))
            action_features.extend(_number_pair(action.get("upgrades"), 3.0, "action.upgrades"))
            action_features.extend(_number_pair(action.get("price"), 100.0, "action.price"))
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("Candidate action IDs must be unique within a decision")
        chosen = record.get("chosen_action_id")
        if chosen is not None and chosen not in action_ids:
            raise ValueError("Chosen action is not among the candidate actions")
        policy_targets.append(-1 if chosen is None else action_ids.index(chosen))
        outcome = record.get("outcome")
        if outcome is not None:
            _number_pair(outcome, 1.0, "outcome")
            if not 0.0 <= outcome <= 1.0:
                raise ValueError("Outcome must be in [0, 1] or null")
        value_targets.append(0.0 if outcome is None else float(outcome))
        value_mask.append(outcome is not None)

    state_mask = torch.arange(state_size) < torch.tensor(state_lengths)[:, None]
    action_mask = torch.arange(action_size) < torch.tensor(action_lengths)[:, None]
    policy = torch.tensor(policy_targets, dtype=torch.long)
    dtype = torch.get_default_dtype()
    batch = {
        "state_tokens": _padded(state_tokens, state_mask, torch.long),
        "state_types": _padded(state_types, state_mask, torch.long),
        "state_features": _padded(state_features, state_mask, dtype, STATE_FEATURE_DIM),
        "state_mask": state_mask,
        "context_tokens": torch.tensor(context_tokens, dtype=torch.long),
        "numeric": torch.tensor(numeric, dtype=dtype),
        "action_tokens": _padded(action_tokens, action_mask, torch.long),
        "action_kinds": _padded(action_kinds, action_mask, torch.long),
        "action_features": _padded(action_features, action_mask, dtype, ACTION_FEATURE_DIM),
        "action_mask": action_mask,
        "policy_targets": policy,
        "policy_mask": policy != -1,
        "value_targets": torch.tensor(value_targets, dtype=dtype),
        "value_mask": torch.tensor(value_mask, dtype=torch.bool),
    }
    return {key: tensor.to(device=device) for key, tensor in batch.items()}
