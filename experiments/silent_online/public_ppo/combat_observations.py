"""Opt-in public combat estimates on the Schema 13 wire.

Each enemy gets its own hand budget. A separate child record describes the
result of immediately ending after one legal action. No score or mask changes.
"""

from schema10_features import HEADER
from schema12_features import record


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


def augment(raw, docs, state, actions, options):
    tokens = list(hand_tokens(state)) if "hand_damage" in options else []
    if "end_turn_projection" in options:
        from end_turn_projection import project_end_turn

        forecast = project_end_turn(state, actions)
        tokens.append(turn_token(forecast.end_now))
        docs = [doc + turn_token(projection) for doc, projection in zip(docs, forecast.choices, strict=True)]
    if tokens:
        domain, groups, history = HEADER.unpack_from(raw)
        offset = HEADER.size + groups * 2
        raw = b"".join((HEADER.pack(domain, groups + len(tokens), history), raw[HEADER.size:offset],
                        b"\x01\x00" * len(tokens), raw[offset:], *tokens))
    return raw, docs
