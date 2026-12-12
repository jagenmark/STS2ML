"""Bounded public-decision handoff from a Schema 13 actor to a CPU searcher.

The private pre-room save is only an engine input. A learner receives the
encoded public decision, an action pair and teacher probabilities, never the
save, commands, seed, sampled worlds, opponent order or terminal outcome.
"""

import base64
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean, stdev
import zlib

import numpy as np


FORMAT = 1
RELIC_STATUS = {"Normal": 0, "Active": 1, "Disabled": 2}  # v0.114.0 RelicStatus
MAX_LABEL_AGE = 32
MAX_QUEUE_AGE = 3
MAX_LABELS = 64


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def row_digest(row):
    board, docs, prior = row[:3]
    h = hashlib.sha256()
    for data in (board, *docs, np.asarray(prior, dtype="<f4").tobytes()):
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest()


def publish(path, data):
    """Single writer per slot. Never block an actor on an occupied reader."""
    tmp = path.with_suffix(".tmp")
    try:
        # Preserve the order of public fields for native encoding.
        tmp.write_bytes(zlib.compress(json.dumps(data, allow_nan=False, ensure_ascii=False,
                                               separators=(",", ":")).encode("utf-8"), 1))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_slot(path):
    wire = path.read_bytes()
    decoder = zlib.decompressobj()
    payload = decoder.decompress(wire, 16 * 1024 * 1024)
    if decoder.unused_data or not decoder.eof:
        raise ValueError("Invalid or oversized feedback slot")
    data = json.loads(payload)
    if not isinstance(data, dict) or data["format"] != FORMAT:
        raise ValueError("Incompatible feedback slot")
    return data


def episode_info(ep):
    return dict(steps=ep.steps, act=ep.act, floors=ep.floors.copy(), act1_name=ep.act1_name,
                bosses=sorted(ep.bosses), act3_boss1_paid=ep.act3_boss1_paid,
                act3_boss1_pending=ep.act3_boss1_pending)


def room_prefix(save, history):
    """Match the actual room entry, including prompts between map and combat."""
    start = save["commands"]
    if not start or start[0].get("action") != "select_map_node":
        raise ValueError("No map transition")
    # Never go back past another map decision, even for an identical node
    # in an earlier act. The host independently verifies the resulting root.
    for i in reversed(range(len(history))):
        if history[i].get("action") == "select_map_node":
            if history[i:i + len(start)] == start:
                return history[i:]
            break
    raise ValueError("Map prefix does not describe the current fight")


def package(game, row, ep, save, prefix, generation):
    from rollout import snapshot_memory

    if (game.phase != "combat_play" or not row[0][0] or len(row[1]) < 2 or ep.replayed
            or getattr(ep, "source", ep.seed) != ep.seed
            or (game._state.get("act1_search_support") or {}).get("draw_knowledge_risks")):
        return None
    relics = save.get("map_relics")
    if relics is None or any(len(r) != 2 or r[1] not in RELIC_STATUS for r in relics):
        # The PIMC host cannot restore the extra melted Letter Opener counter.
        return None
    if save["specification"]["seed"] != ep.seed or not prefix or prefix[:len(save["commands"])] != save["commands"]:
        raise ValueError("Mismatched replay source")
    actions = [(a.kind, a.args) for a in game._pending[1]]
    memory = snapshot_memory(game)
    return dict(format=FORMAT, generation=generation, episode=episode_info(ep),
                digest=hashlib.sha256(canonical([game._public_input, actions, memory])).hexdigest(),
                row_digest=row_digest(row), actions=actions, memory=memory, observation=game._state,
                save=save["continue_save"], relics=relics, prefix=prefix)


class Offer:
    """At most one offer per actor per generation, with an independent RNG."""

    def __init__(self, path, actor, lanes, horizon, generation):
        rng = Random(f"feedback-{actor}-{generation}")
        self.lane, self.start = rng.randrange(lanes), rng.randrange(horizon)
        self.generation = generation
        self.path = Path(path) / f"offer-{actor:02d}.z"
        self.status = "none"

    def observe(self, lane, index, game, row, ep):
        if lane != self.lane or index < self.start or self.status != "none":
            return
        candidate = getattr(ep, "replay_candidate", None)
        if not candidate or game.phase != "combat_play" or len(row[1]) < 2:
            return
        save = candidate["game"]
        if "continue_save" not in save:
            return
        try:
            prefix = room_prefix(save, game._game.history)
            job = package(game, row, ep, save, prefix, self.generation)
            if job is not None:
                publish(self.path, job)
                self.status = "offered"
        except (OSError, KeyError, IndexError, TypeError, ValueError, zlib.error):
            # Failure loses the optional search example, never the PPO action.
            self.status = "dropped"


def checkpoint_body(job):
    raw = zlib.decompress(base64.b64decode(job["save"], validate=True)).decode("utf-8-sig")
    relics = [dict(Id=ident, Status=RELIC_STATUS[status]) for ident, status in job["relics"]]
    return dict(Save=raw, Relics=[relics])


def encode_target(job, row, probabilities, evidence, teacher, teacher_sha):
    board, choices, prior = row[:3]
    if row_digest(row) != job["row_digest"]:
        raise ValueError("Stale public row")
    return dict(format=FORMAT, digest=job["digest"], row_digest=job["row_digest"],
                generation=job["generation"], teacher=teacher, teacher_sha=teacher_sha,
                board=base64.b64encode(board).decode("ascii"),
                choices=[base64.b64encode(c).decode("ascii") for c in choices],
                prior=np.asarray(prior).tolist(), probabilities=np.asarray(probabilities).tolist(),
                evidence={k: evidence[k] for k in ("reason", "winner", "baseline", "screen", "gain",
                                                   "se", "margin", "worlds")})


def decode_target(data):
    row = (base64.b64decode(data["board"], validate=True),
           [base64.b64decode(c, validate=True) for c in data["choices"]],
           np.asarray(data["prior"], dtype=np.float32))
    probs = np.asarray(data["probabilities"], dtype=np.float32)
    size = len(row[1])
    e = data["evidence"]
    pair = e["winner"], e["baseline"]
    differences = e["worlds"]
    if (len(differences) != 4 or not all(math.isfinite(x) for x in differences)
            or not math.isfinite(e["screen"]) or e["screen"] < .005
            or not math.isclose(e["gain"], fmean(differences))
            or not math.isclose(e["se"], stdev(differences) / 2)
            or not math.isclose(e["margin"], e["gain"] - e["se"])):
        raise ValueError("Invalid confirmation evidence")
    if (data["format"] != FORMAT or not row[0] or row[0][0] != 1 or row_digest(row) != data["row_digest"]
            or len(set(pair)) != 2 or any(type(i) is not int or not 0 <= i < size for i in pair)
            or row[2].shape != (size,) or not np.isfinite(row[2]).all()
            or probs.shape != (size,) or not np.isfinite(probs).all()
            or np.any(probs < 0) or not np.isclose(probs.sum(), 1)
            or np.any(probs[row[2] <= -1e6] != 0) or min(probs[list(pair)]) <= 0
            or probs[e["baseline"]] != probs.max() or not all(row[1])
            or not np.isfinite(e["margin"]) or e["margin"] < .005 or e["reason"] != "confirmed"):
        raise ValueError("Invalid pair supervision")
    return row, probs, pair, e["margin"]
