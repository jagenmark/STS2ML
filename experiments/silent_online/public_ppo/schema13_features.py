"""Schema 12 wire observations with a sparse, candidate-conditioned deck read plan."""

import numpy as np

import schema12_features as wire
from policy_options import ACTIVE
from schema12_features import (
    DTYPE, ID_VERSION, MODEL_IDS, RECORD, ROLE_IDS, WIRE_FIELDS as FIELDS,
    decode, decoded_rows, record, sizes,
)


TILE = 16
DECK_ROLES = ("deck_card", "phase/card_reward", "phase/shop", "phase/rest_site",
              "phase/card_select", "phase/map_select")
if "extended_deck" in ACTIVE:
    DECK_ROLES += ("phase/event_choice", "phase/bundle_select")
PHASE_IDS = frozenset(ROLE_IDS[name] for name in DECK_ROLES[1:])


class CommandHistory(wire.CommandHistory):
    def _append(self, kind, item):
        if "unordered_rewards" in ACTIVE and item.get("phase") == "card_reward" and "card_index" in item:
            item = dict(item)
            del item["card_index"]  # The card ID has already been resolved.
        super()._append(kind, item)


class _RewardModels(wire.Models):
    """Keep host indices for binding only, including the selectable group address."""

    def __init__(self, cards):
        super().__init__()
        self.offers = {id(card): {k: v for k, v in card.items() if k != "index"} for card in cards}

    def payload(self, item):
        return super().payload(self.offers.get(id(item), item))

    def record(self, role, item):
        return super().record(role, self.offers.get(id(item), item))


def encode_board(state, actions, bounds):
    if "unordered_rewards" in ACTIVE and state["decision"] == "card_reward":
        return wire.base.encode_board(state, actions, bounds, codec=wire._CODEC,
                                      models=_RewardModels(state.get("cards") or ()))
    raw, docs = wire.encode_board(state, actions, bounds)
    if state["decision"] == "combat_play" and (
            "hand_damage" in ACTIVE or "end_turn_projection" in ACTIVE or "turn_hp_fraction" in ACTIVE):
        from combat_observations import augment
        return augment(raw, docs, state, actions, ACTIVE)
    return raw, docs


def collate(rows, *, decoded=False, board_fields=np.concatenate):
    arrays = wire.collate(rows, decoded=decoded, board_fields=board_fields)
    return deck_plan(arrays)


def deck_plan(arrays):
    ids, _, groups, board_index, board_mask = arrays[:5]
    refs, choice_index, valid, combat = arrays[11:15]
    roles = ids[:, 0]
    counts = valid.sum(1)
    eligible = np.flatnonzero(~combat & (counts >= 2))
    # Keep the original indexing semantics for nonstandard layouts and avoid
    # the fixed cost of batched gathers for small actor requests.
    if (len(eligible) < 12 or board_mask.ndim != 2 or board_mask.shape != board_index.shape
            or valid.ndim != 2 or valid.shape != choice_index.shape
            or board_mask.dtype != bool or valid.dtype != bool or groups.ndim != 1
            or roles.ndim != 1 or combat.shape != (len(valid),)
            or groups.dtype != np.int64 or board_index.dtype != np.int64
            or choice_index.dtype != np.int64):
        return _deck_plan_scalar(arrays, eligible)

    mask = board_mask[eligible]
    if not mask.any(1).all():
        return _deck_plan_scalar(arrays, eligible)  # Missing first root raises as before.
    first = board_index[eligible, mask.argmax(1)]
    rows = eligible[np.isin(roles[groups[first]], tuple(PHASE_IDS))]
    if not len(rows):
        return _deck_plan_scalar(arrays, ())

    # Traverse only unmasked roots, preserving row, group and child order.
    row, col = np.nonzero(board_mask[rows])
    roots = board_index[rows[row], col]
    deck = roles[groups[roots]] == ROLE_IDS["deck"]
    roots = roots[deck]
    starts = groups[roots] + 1
    lengths = np.maximum(groups[roots + 1] - starts, 0)
    children = _ranges(starts, lengths)
    cards = roles[children] == ROLE_IDS["deck_card"]
    deck_rows = children[cards]
    sizes = np.bincount(np.repeat(row[deck], lengths)[cards], minlength=len(rows))
    rows = rows[sizes > 0]
    sizes = sizes[sizes > 0]
    deck_map = np.zeros((len(rows), sizes.max(initial=0)), np.int64)
    deck_map[np.arange(deck_map.shape[1]) < sizes[:, None]] = np.arange(1, len(deck_rows) + 1)

    # Each deck starts on a tile boundary. Zero is reserved for padding in
    # the residual lookup, even when the first legal candidate has index 0.
    counts = counts[rows]
    ntiles = (counts + TILE - 1) // TILE
    owners = np.repeat(np.arange(len(rows), dtype=np.int64), ntiles)
    tiles = np.zeros(len(owners) * TILE, np.int64)
    positions = _ranges((ntiles.cumsum() - ntiles) * TILE, counts)
    legal = choice_index[rows][valid[rows]]
    tiles[positions] = legal
    residual_index = np.zeros(len(refs), np.int64)
    residual_index[legal] = positions + 1
    return (*arrays, deck_rows, deck_map, owners, tiles.reshape(-1, TILE), residual_index)


def _ranges(starts, lengths):
    """Concatenate consecutive index ranges without a Python loop."""
    offsets = lengths.cumsum() - lengths
    return np.arange(lengths.sum(), dtype=np.int64) + np.repeat(starts - offsets, lengths)


def _deck_plan_scalar(arrays, eligible):
    ids, _, groups, board_index, board_mask = arrays[:5]
    refs, choice_index, valid = arrays[11:14]
    roles = ids[:, 0]
    decks, tiles, owners = [], [], []
    residual_index = np.zeros(len(refs), np.int64)
    for i in eligible:
        roots = board_index[i, board_mask[i]]
        if roles[groups[roots[0]]] not in PHASE_IDS:
            continue
        cards = []
        for g in roots[roles[groups[roots]] == ROLE_IDS["deck"]]:
            children = np.arange(groups[g] + 1, groups[g + 1])
            cards.extend(children[roles[children] == ROLE_IDS["deck_card"]])
        if not cards:
            continue
        owner = len(decks)
        decks.append(cards)
        legal = choice_index[i, valid[i]]
        start = TILE * len(tiles)
        residual_index[legal] = np.arange(start + 1, start + len(legal) + 1)
        padded = np.pad(legal, (0, -len(legal) % TILE)).reshape(-1, TILE)
        owners.extend([owner] * len(padded))
        tiles.extend(padded)
    deck_map = np.zeros((len(decks), max(map(len, decks), default=0)), np.int64)
    offset = 1
    for i, deck in enumerate(decks):
        deck_map[i, :len(deck)] = np.arange(offset, offset + len(deck))
        offset += len(deck)
    deck_rows = np.asarray([row for deck in decks for row in deck], np.int64)
    return (*arrays, deck_rows, deck_map, np.asarray(owners, np.int64),
            np.asarray(tiles, np.int64).reshape(-1, TILE), residual_index)
