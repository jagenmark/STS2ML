"""Differential checks for batched and scalar Schema 13 deck reads."""

import numpy as np
import pytest

import schema13_features as features
from schema10_features import ADDRESS, HEADER


def menu(groups, choices, *, combat=False, masked=()):
    records = np.zeros(sum(map(len, groups)), features.DTYPE)
    records["ids"][:, 0] = [features.ROLE_IDS[role] for group in groups for role in group]
    sizes = np.asarray(list(map(len, groups)), "<u2")
    raw = HEADER.pack(combat, len(groups), 0) + sizes.tobytes() + records.tobytes()
    doc = ADDRESS.pack(-1, -1) + features.record("action/choose_option", {})
    prior = np.zeros(choices, np.float32)
    prior[list(masked)] = -1e6
    return raw, [doc] * choices, prior


def check_plan(arrays):
    valid, combat = arrays[13:15]
    eligible = np.flatnonzero(~combat & (valid.sum(1) >= 2))
    expected = features._deck_plan_scalar(arrays, eligible)
    actual = features.deck_plan(arrays)
    for a, b in zip(actual[-5:], expected[-5:], strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_ragged_deck_plan():
    rng = np.random.default_rng(413)
    groups = [["phase/shop"], ["deck", "deck_card", "player"], ["deck", "deck_card"], ["player"]]
    rows = [menu(groups, n) for n in (1, 2, 15, 16, 17, 31, 32, 33, 1024)]
    for _ in range(64):
        n = rng.integers(2, 50)
        phase = rng.choice(["phase/card_reward", "phase/shop", "phase/combat_play", "phase/event_choice"])
        decks = [["deck"] + ["deck_card"] * rng.integers(12) for _ in range(rng.integers(4))]
        rows.append(menu([[phase], *decks], n, combat=rng.random() < .25,
                         masked=np.flatnonzero(rng.random(n) < .3)))
    arrays = features.wire.collate(rows)
    check_plan(arrays)
    # Gaps before and between valid roots, duplicate groups and repeated legal indices.
    board, mask = arrays[3:5]
    board[1] = [-1, board[1, 0], board[1, 1], board[1, 1]]
    mask[1] = [False, True, True, True]
    mask[2, 1] = False
    board[2, 1] = len(arrays[2])
    arrays[12][1:3, :2] = 0
    check_plan(arrays)


def test_sparse_reordered_deck_plan():
    from sparse_gather import AVAILABLE, SparseBatch

    if not AVAILABLE:
        pytest.skip("Needs the minibatch gather extension")
    rows = [menu([["phase/shop"], ["deck"] + ["deck_card"] * n], n + 2, masked=(1,))
            for n in (0, 3, 15, 16, 40)]
    indices = [4, 1, 0, 2, 1, 3] * 4
    expected = features.collate([rows[i] for i in indices])
    actual = SparseBatch(rows).collate(indices, transfer=True)
    for a, b in zip(actual[-5:], expected[-5:], strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("phase,deck", [("shop", ["deck"]), ("combat_play", ["deck", "deck_card"])])
def test_empty_deck_plan(phase, deck):
    row = menu([["phase/" + phase], deck], 3)
    for n in (1, 11, 12, 32):
        check_plan(features.wire.collate([row] * n))


def test_malformed_deck_plan():
    arrays = list(features.wire.collate([menu([["phase/shop"], ["deck", "deck_card"]], 3)] * 16))
    for field in (4, 13):
        malformed = arrays.copy()
        malformed[field] = arrays[field][:, :-1]
        with pytest.raises(IndexError):
            features.deck_plan(malformed)
    arrays[4][3] = False
    with pytest.raises(IndexError):
        features.deck_plan(arrays)
