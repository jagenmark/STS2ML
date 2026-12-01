"""Schema 9 board attention and physical entity addresses in candidate documents."""

import struct
import numpy as np
from entity import PackedBoard, DTYPE, EMPTY_HISTORY, action_document, entities, record, layout

ADDRESS = struct.Struct("<ii")


def encode_board(board, actions, choices):
    slots = {}
    chunks = []
    for (role, ordinal), attr in entities(board):
        if role in ("hand", "cards", "enemies") and isinstance(board[role], list) and board[role]:
            item = board[role][ordinal]
            if isinstance(item, dict) and "index" in item:
                slots[role, item["index"]] = len(chunks)
        chunks.append(record((role, ordinal), attr))
    docs = []
    for action, choice in zip(actions, choices, strict=True):
        args = action.args
        zone = "hand" if action.kind == "play_card" else "cards"
        card = slots[zone, args["card_index"]] if "card_index" in args else -1
        target = slots["enemies", args["target_index"]] if "target_index" in args else -1
        docs.append(ADDRESS.pack(card, target) + action_document(choice))
    return b"".join(chunks), docs


def split(rows):
    boards, bindings, rest = [], [], []
    for raw, actions, prior, *_ in rows:
        if isinstance(raw, PackedBoard):
            boards.append(np.frombuffer(raw.board, DTYPE))
            state = raw.blocks
        else:
            end = 4 + int.from_bytes(raw[:4], "little")
            boards.append(np.frombuffer(raw, DTYPE, offset=end))
            state = raw[:end] + EMPTY_HISTORY
        bindings.append(np.asarray([ADDRESS.unpack_from(a) for a in actions], np.int64))
        rest.append((state, [a[ADDRESS.size :] for a in actions], prior))
    return boards, bindings, rest


def pad(boards, bindings, choices):
    shape = (len(boards), max(map(len, boards)))
    records = np.zeros(shape, DTYPE)
    mask = np.zeros(shape, bool)
    address = np.full((len(boards), choices, 2), -1, np.int64)
    for i, (board, binding) in enumerate(zip(boards, bindings)):
        records[i, : len(board)] = board
        mask[i, : len(board)] = True
        address[i, : len(binding)] = binding
    return records["ids"].astype(np.int64), records["features"].copy(), mask, address


def collate(rows):
    boards, bindings, rest = split(rows)
    base = layout(rest)
    return (*base, *pad(boards, bindings, base[-1].shape[1]))


def norm(x):
    centered = x - x.mean(-1, keepdims=True)
    return centered / np.sqrt((centered * centered).mean(-1, keepdims=True) + 1e-5)


def context(w, ids, fields, mask):
    h = np.tanh(w["role"][ids[..., 0]] + w["identity"][ids[..., 1]] + fields @ w["fields"])
    for i in range(3):
        q, k, v = np.split(norm(h) @ w[f"qkv{i}"], 3, axis=-1)
        scores = (q @ k.swapaxes(-1, -2)) * (h.shape[-1] ** -0.5)
        scores = np.where(mask[:, None, :], scores, -np.inf)
        exp = np.exp(scores - scores.max(-1, keepdims=True))
        h += ((exp / exp.sum(-1, keepdims=True)) @ v) @ w[f"out{i}"]
        h += np.maximum(norm(h) @ w[f"up{i}"], 0) @ w[f"down{i}"]
    return norm(h)
