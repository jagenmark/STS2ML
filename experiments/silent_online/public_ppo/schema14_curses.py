"""Offline opt-in extension of the ARCH-15 public projection."""
import hashlib
import json

from schema14_public import _PILES, _card
from schema14_sequencing import encode as sequence_encode, vocabulary as baseline


MARKER = json.dumps(["str", "curse_persistence", "permanent_removable"])


def vocabulary():
    vocab, info = baseline()
    if len(vocab) != 25826 or MARKER in vocab:
        raise ValueError("Expected the frozen ARCH-15 vocabulary")
    vocab[MARKER] = len(vocab)
    digest = hashlib.sha256(json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode())
    info.update(curse_persistence="v1", vocab_sha256=digest.hexdigest(), size=len(vocab))
    return vocab, info


def enrich(state, public, menu):
    """Use fresh ARCH-15 rows. Only the optional removal veto needs raw cards."""
    board = state.get("combat_state") or state
    offers = state.get("cards") or ()
    sources = {"deck": board["player"].get("deck") or (), "hand": board.get("hand") or (),
               "known_draw": state.get("known_draw", board.get("known_draw")) or (),
               "selectable": offers, "reward": offers, "shop_card": offers}
    # These roles retain input order even with non-contiguous host indices.
    cards = {role: iter(items) for role, items in sources.items()}
    for row in public["records"]:
        role = row["role"]
        if role in cards:
            if next(cards[role]).get("is_removable") is False:
                continue
        elif role not in _PILES:
            continue
        if str(row.get("type")).casefold() != "curse":
            continue
        # The host lowercases DynamicVars names. Guilty exports Combats
        # (5 - CombatsSeen), including zero at expiry. Exhaust is not Ethereal.
        if "stats.combats" in row or any(
                k.casefold() in ("keywords.ethereal", "keywords.eternal") for k in row):
            continue
        # Piles are grouped and sorted. Abstain on a mixed group rather
        # than infer which copy was removable from a hidden pile index.
        if role in _PILES and any(c.get("is_removable") is False and
                                  dict(_card(c), role=role, count=row["count"]) == row
                                  for c in board[role]):
            continue
        row["curse_persistence"] = "permanent_removable"
    return public, menu


def encode(state, actions):
    return enrich(state, *sequence_encode(state, actions))
