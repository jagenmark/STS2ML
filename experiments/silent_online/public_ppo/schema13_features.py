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
    decks, tiles, owners = [], [], []
    residual_index = np.zeros(len(refs), np.int64)
    for i in np.flatnonzero(~combat & (valid.sum(1) >= 2)):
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
