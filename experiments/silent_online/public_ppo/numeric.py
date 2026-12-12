"""Lossless public decision documents and segmented chunk network input."""

import json
from importlib import import_module
import numpy as np
from public_cache import reuse_public
from policy_options import ACTIVE

import os
SCHEMA = int(os.environ.get('PUBLIC_MODEL_SCHEMA', '9'))
if SCHEMA not in (7, 8, 9, 10, 11, 12, 13):
    raise ValueError(f'Unsupported public model schema {SCHEMA}')
CHUNK = 64
WIDTH = 64

# Only fields emitted by the public decision host are admitted. Unknown root
# fields require review before a host upgrade can enter a training dataset.
PUBLIC = set(
    """type decision context event_id event_name description options player in_combat runtime_identity
round energy max_energy hand enemies player_powers draw_pile_count discard_pile_count observation_version
draw_pile discard_pile exhaust_pile play_pile pile_order exhaust_pile_count public_combat_history
act1_search_support cards min_select max_select prompt selection_source combat_state can_skip can_leave gold_earned
choices act act_name floor relics potions card_removal_cost card_removal_available bundles act_list
root_signals observed_history macro_context orbs orb_slots osty stars max_stars map_rows from_event previous_choice subset_progress""".split()
)


def wire(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


_repeated_wire = reuse_public(wire)


def indexed(items, index):
    matches = [item for item in items if item["index"] == index]
    if len(matches) != 1:
        raise ValueError(("invalid entity binding", index))
    return matches[0]


def candidate_fields(state, action):
    kind, args = action.kind, action.args
    bound = {}
    if "card_index" in args:
        items = state["hand" if kind == "play_card" else "cards"]
        bound["card"] = indexed(items, args["card_index"])
    if "target_index" in args:
        bound["target"] = indexed(state["enemies"], args["target_index"])
        previews = bound.get("card", {}).get("damage_by_target")
        if "card" in bound:
            bound["card"] = bound["card"].copy()
            bound["card"].pop("damage_by_target", None)
        for damage in previews or ():
            if damage["target_index"] == args["target_index"]:
                bound["damage_on_target"] = damage
    if "potion_index" in args:
        owner = state if kind == "buy_potion" else state["player"]
        bound["potion"] = indexed(owner["potions"], args["potion_index"])
        if owner is state["player"] and "potion_slots" in owner:
            bound["physical_slot"] = owner["potion_slots"].index(args["potion_index"])
    if "relic_index" in args:
        bound["relic"] = indexed(state["relics"], args["relic_index"])
    if "option_index" in args:
        bound["option"] = indexed(state["options"], args["option_index"])
        if "deck_index" in args:
            i = args["deck_index"]
            bound["selected"] = [dict(state["player"]["deck"][i], index=i)]
    if kind == "choose_card_reward_alternative":
        bound["option"] = {"option_id": args["option_id"]}
    if "bundle_index" in args:
        bound["bundle"] = state["bundles"][args["bundle_index"]]
    if "indices" in args:
        bound["selected"] = [indexed(state["cards"], int(i)) for i in args["indices"].split(",")]
    if kind == "select_map_node":
        (bound["node"],) = [
            n for n in state["choices"] if all(n[k] == args[k] for k in ("row", "col"))
        ]
        if "map_rows" in state:
            row, col = args["row"], args["col"]
            matches = [node for level in state["map_rows"] for node in level
                       if node["row"] == row and node["col"] == col]
            if len(matches) > 1:
                raise ValueError("Ambiguous map coordinates")
            bound["map_node"] = matches[0] if matches else None
    if kind == "remove_card":
        bound["price"] = state["card_removal_cost"]
    if SCHEMA >= 8:
        odds = state.get("macro_context", {}).get("public_odds", {})
        if "target" in bound:
            for rule in odds.get("monster_rules", []):
                if rule.get("id") == bound["target"]["id"].removeprefix("MONSTER."):
                    bound["target_rule"] = rule
        if kind == "select_map_node":
            for entry in odds.get("unknown_choices", []):
                if all(entry[k] == args[k] for k in ("row","col")):
                    bound["unknown_room_prior"] = entry
    return bound


def candidate(state, action):
    return wire([action.kind, action.args, candidate_fields(state, action)])


def visible_powers(rows):
    if rows is None:
        return None
    return [p for p in rows if p.get("visible", True)] or None


def visible_enemies(rows):
    return [dict(e, powers=visible_powers(e["powers"])) if "powers" in e else e for e in rows]


def public_board(state, *, pile_key=None):
    if pile_key is None:
        pile_key = _repeated_wire
    state = dict(state)
    if "player_powers" in state:
        state["player_powers"] = visible_powers(state["player_powers"])
    if "enemies" in state:
        state["enemies"] = visible_enemies(state["enemies"])
    if state.get("public_combat_history"):
        state["public_combat_history"] = [
            dict(turn, enemies=visible_enemies(turn["enemies"]))
            for turn in state["public_combat_history"]
        ]
    if state.get("combat_state"):
        state["combat_state"] = public_board(state["combat_state"], pile_key=pile_key)
    if "draw_pile" in state and state.get("pile_order") != "unordered":
        raise ValueError("Unreviewed pile visibility")
    if state.get("pile_order") == "unordered":
        for key in ("draw_pile", "discard_pile", "exhaust_pile", "play_pile"):
            state[key] = sorted(state[key], key=pile_key)
    return state


def encode(state, actions, *, include_teacher=False, share_history=False, canonical=False, schema=None):
    """Online and offline production entry. Reconstruct old snapshots by replay."""
    schema = SCHEMA if schema is None else schema
    required = {"observed_history", "macro_context", "root_signals"}
    if state["decision"] == "map_select":
        required.add("map_rows")
        if schema >= 10:
            required.add("map_boss")
    if state["decision"] == "card_select":
        required.add("previous_choice")
    missing = required - state.keys()
    if missing:
        raise ValueError(f"Missing decision context {sorted(missing)}; replay the archived prefix")
    for board in (state, state.get("combat_state")):
        if not board:
            continue
        player = board["player"]
        if "potion_slots" not in player:
            raise ValueError("Physical potion slots missing; replay with the schema 7 host")
        slots = [idx for idx in player["potion_slots"] if idx != -1]
        if slots != [p["index"] for p in player["potions"]]:
            raise ValueError("Potion slot map does not match native command indices")
        enemies = list(board.get("enemies", ()))
        for turn in board.get("public_combat_history") or ():
            enemies.extend(turn["enemies"])
        owners = [board.get("player_powers"), *(e.get("powers") for e in enemies)]
        for powers in owners:
            for power in powers or ():
                if "visible" not in power or power["visible"] and "display_amount" not in power:
                    raise ValueError(
                        "Power visibility or icon amount missing; replay the archived prefix"
                    )
    return encode_fields(
        state, actions, include_teacher=include_teacher, share_history=share_history, canonical=canonical,
        schema=schema,
    )


def encode_fields(state, actions, *, include_teacher=False, share_history=False, canonical=False, schema=None):
    schema = SCHEMA if schema is None else schema
    extra = {"map_boss"} if schema >= 10 else set()
    if schema >= 11:
        extra.add("card_selection")
    if schema >= 12:
        extra.add("reward_alternatives")
    if "act3_boss1_cleared" in state:
        # Episode credit uses this host signal outside the policy observation.
        state = dict(state)
        del state["act3_boss1_cleared"]
    unknown = state.keys() - PUBLIC - extra
    if unknown:
        raise ValueError(f"Unreviewed observation fields: {sorted(unknown)}")
    if not canonical:
        state = public_board(state)
    if schema >= 10:
        bind = None
        if schema == SCHEMA == 13:
            from schema12_features import _native
            bind = getattr(_native, "bind", None)
        if bind is None:
            bounds = [candidate_fields(state, a) for a in actions]
            unique = {_repeated_wire([a.kind, a.args]) for a in actions}
        else:
            bounds, unique = bind(state, actions, _repeated_wire)
    else:
        choices = [candidate(state, a) for a in actions]
        unique = set(choices)
    if len(unique) != len(actions):
        raise ValueError("Duplicate candidate binding")
    no_type = schema == 13 and "no_type_prior" in ACTIVE
    no_position = schema == 13 and ("no_position_prior" in ACTIVE or (
        "unordered_rewards" in ACTIVE and state["decision"] == "card_reward"
    ))
    kind_prior = {} if no_type else {"play_card": 1.2, "end_turn": -1.2, "use_potion": -0.15}
    position_cost = 0.0 if no_position else 0.015
    prior = np.array([kind_prior.get(a.kind, 0.0) - position_cost * j
                      for j, a in enumerate(actions)], np.float32)
    if schema >= 10:
        features = import_module(f"schema{schema}_features")
        board, docs = features.encode_board(state, actions, bounds)
        return board, docs, prior, None
    if schema >= 8:
        from entity import document, action_document, EntityHistory, PackedBoard
        if canonical:
            state = dict(state)
        history = state.pop("observed_history", None)
        if isinstance(history, EntityHistory):
            past = history.prefix() if schema == 9 and share_history else bytes(history.log)
        elif history is None:
            past = b""
        else:
            nodes, steps = history
            decoded = []
            for item in nodes:
                if isinstance(item, list):
                    item = ({k: decoded[i] for k, i in item[1:]} if item[0] == "object"
                            else [decoded[i] for i in item[1:]])
                decoded.append(item)
            replay = EntityHistory()
            for board, cmd in steps:
                replay.observe(decoded[board], decoded[cmd])
            past = bytes(replay.log)
        if schema == 9:
            from attention import encode_board
            board, docs = encode_board(state, actions, choices)
            raw = (
                PackedBoard(past, board)
                if isinstance(past, tuple)
                else len(past).to_bytes(4, "little") + past + board
            )
            return raw, docs, prior, None
        return len(past).to_bytes(4, "little") + past + document(state), [action_document(c) for c in choices], prior, None
    return wire(state), choices, prior, None


def pack(docs):
    return np.frombuffer(b"".join(docs), np.uint8), np.cumsum([0, *map(len, docs)])


def unpack(data, offsets):
    buf = memoryview(data)
    return [bytes(buf[a:b]) for a, b in zip(offsets, offsets[1:])]


def chunk_layout(rows):
    # Each document remains recoverable before the first learned layer.
    docs = [r[0] for r in rows] + [doc for r in rows for doc in r[1]]
    sizes = np.array([(len(d) + CHUNK - 1) // CHUNK for d in docs])
    blocks = b"".join(d.ljust(int(n) * CHUNK, b"\0") for d, n in zip(docs, sizes))
    bytes_ = np.frombuffer(blocks, np.uint8).reshape(-1, CHUNK)
    owners = np.repeat(np.arange(len(docs)), sizes)
    n = len(rows)
    prior = np.full((n, max(len(r[1]) for r in rows)), -1e6, np.float32)
    indexes = np.zeros(prior.shape, np.int64)
    first = n
    for i, r in enumerate(rows):
        count = len(r[1])
        indexes[i, :count] = np.arange(first, first + count)
        prior[i, :count] = r[2]
        first += count
    return bytes_, owners, sizes, indexes, prior


def positions(count):
    pos = np.arange(count, dtype=np.int64).astype(np.float32)[:, None]
    phase = pos * np.array([1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003], np.float32)
    return np.concatenate((np.sin(phase), np.cos(phase)), axis=1)


def collate(rows):
    bytes_, owners, sizes, indexes, prior = chunk_layout(rows)
    starts = np.cumsum(sizes) - sizes
    pos = np.arange(len(owners)) - starts[owners]
    features = np.concatenate((bytes_.astype(np.float32) / 128, positions(max(sizes))[pos]), axis=1)
    return features, owners, sizes.astype(np.float32), indexes, prior


def infer_np(w, rows, *, with_value=False, paired_value=False, all_values=False, borrow=False):
    if int(w.get("schema", 0)) != SCHEMA:
        raise ValueError("Legacy checkpoint requires the frozen v1 actor")
    if SCHEMA >= 10:
        model = import_module(f"schema{SCHEMA}_model")
        return model.infer(w, rows, with_value=with_value, all_values=all_values, borrow=borrow)
    if SCHEMA >= 8:
        from entity import infer
        return infer(w, rows, with_value=with_value)
    x, owners, sizes, indexes, prior = collate(rows)
    hidden = np.tanh(x @ w["chunk"] + w["bias"])
    summed = np.add.reduceat(
        hidden, (np.cumsum(sizes, dtype=np.int64) - sizes.astype(np.int64)), axis=0
    )
    docs = summed / sizes[:, None]
    ctx = np.tanh(docs[: len(rows)] @ w["state"])
    logits = ((docs[indexes] @ w["action"]) * ctx[:, None]).sum(-1) + prior
    return (logits, ctx @ w["value"] + w["value_bias"]) if with_value else logits

