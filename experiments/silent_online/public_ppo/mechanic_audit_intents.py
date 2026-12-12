"""Optional ARCH-10 observation experiment. No changes to Schema 13 records or actors."""

import math

import numpy as np

import numeric
import schema13_features as schema
from schema10_features import transform
from schema12_features import FIELD_INDEX, intent_record


def encode_with_intents(state, actions, *, enabled=False):
    """Return the standard encoder result and optionally (present, base damage) per board row.

    The side array is for offline measurement only. Intent rows follow their live owner
    in the public wire, including during nested combat selections. Never infer base damage
    from the displayed total, assume that missing means zero, or traverse history.
    """
    encoded = numeric.encode(state, actions, schema=13)
    if not enabled:
        return encoded, None

    _, counts, _, rows = schema.decode(encoded[0])
    extra = np.zeros((len(rows), 2), dtype=np.float32)
    board = state.get("combat_state") or state
    live = [e for e in board.get("enemies", ()) if not e.get("is_reviving")]
    starts = np.cumsum(counts, dtype=np.int64) - counts
    owners = [i for i in starts if rows[i]["ids"][0] == schema.ROLE_IDS["enemy"]]
    if len({e["index"] for e in live}) != len(live):
        raise ValueError("Ambiguous enemy indices")
    for start, enemy in zip(owners, live, strict=True):
        if (rows[start]["ids"][1] != schema.MODEL_IDS[enemy["id"]]
                or rows[start]["fields"][FIELD_INDEX["index"]] != np.float32(transform(enemy["index"]))):
            raise ValueError("Unexpected enemy order")
        for i, intent in enumerate(enemy.get("intents") or (), start + 1):
            if rows[i].tobytes() != intent_record(intent):
                raise ValueError("Unexpected intent order")
            if "base_damage" in intent:
                value = intent["base_damage"]
                if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 3.4e38:
                    raise ValueError("Invalid public base damage")
                extra[i] = 1, value
    return encoded, extra
