"""Opt-in public combat estimates on the Schema 13 wire.

Each enemy gets its own hand budget. A separate child record describes the
result of immediately ending after one legal action. No score or mask changes.
"""

import struct

from schema10_features import ADDRESS, HEADER, transform
from schema12_features import FIELD_INDEX, record

_FLOAT = struct.Struct("<f")
_ROOT = ADDRESS.size + struct.calcsize("<HH")
_FRACTION = _ROOT + 4 * FIELD_INDEX["hp_fraction"]
_UNCERTAIN = _ROOT + 4 * FIELD_INDEX["uncertain"]


def hand_tokens(state):
    from hand_damage import estimate_hand

    estimates = estimate_hand(state)
    for enemy in state["enemies"]:
        guess = estimates.get(enemy["index"])
        if guess is None:
            continue
        yield record("enemy_state", dict(
            id=enemy["id"], target_index=guess.target_index,
            preview_damage=guess.max_direct_preview, net_damage=guess.direct_hp_loss,
            enemy_hp_after=guess.hp_left, enemy_block_after=guess.block_left,
            energy_spend=guess.energy_spent, star_cost=guess.stars_spent,
            lethal=guess.estimated_lethal, uncertain=bool(guess.warnings),
        ))


def turn_token(projection):
    # Missing floats are omitted. An observed zero is a different encoded value.
    payload = dict(uncertain=projection.uncertain, hp=projection.hp_before)
    for name, value in (
        ("player_hp_after", projection.final_hp), ("player_hp_loss", projection.final_loss),
        ("player_block_after", projection.immediate_block), ("amount", projection.hp_saved),
    ):
        if value is not None:
            payload[name] = value
    return record("global", payload)


def add_fraction(doc, projection, maximum):
    """Keep the original candidate pooling, immediate preview and all child tokens."""
    if projection.final_hp is None or not maximum or maximum <= 0:
        return doc
    if _FLOAT.unpack_from(doc, _FRACTION)[0] != 0:
        raise ValueError("Combat action already carries hp_fraction")
    out = bytearray(doc)
    _FLOAT.pack_into(out, _FRACTION, transform(projection.final_hp / maximum))
    if projection.uncertain:
        _FLOAT.pack_into(out, _UNCERTAIN, transform(True))
    return bytes(out)


def augment(raw, docs, state, actions, options):
    tokens = list(hand_tokens(state)) if "hand_damage" in options else []
    if "end_turn_projection" in options or "turn_hp_fraction" in options:
        from end_turn_projection import project_end_turn

        forecast = project_end_turn(state, actions)
        pairs = zip(docs, forecast.choices, strict=True)
        if "turn_hp_fraction" in options:
            maximum = state["player"].get("max_hp")
            docs = [add_fraction(doc, projection, maximum) for doc, projection in pairs]
        else:
            tokens.append(turn_token(forecast.end_now))
            docs = [doc + turn_token(projection) for doc, projection in pairs]
    if tokens:
        domain, groups, history = HEADER.unpack_from(raw)
        offset = HEADER.size + groups * 2
        raw = b"".join((HEADER.pack(domain, groups + len(tokens), history), raw[HEADER.size:offset],
                        b"\x01\x00" * len(tokens), raw[offset:], *tokens))
    return raw, docs
