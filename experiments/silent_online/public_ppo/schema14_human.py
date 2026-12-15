"""HUM-02. Explicit isolated Collector adapter. No host or dataset on import."""
from copy import deepcopy
from dataclasses import replace
import json

from schema14_env import _Fast18b, _canonical
from schema14_practice import Practice, _first_decision, enemies, health
from schema14_private import from_initial_save

PATCH = "v0.114.0"


def _name(value):
    return isinstance(value, str) and value and value.strip() == value


def _card(card):
    return (isinstance(card, dict) and set(card) == {"id", "upgrades"} and _name(card.get("id"))
            and type(card.get("upgrades")) is int and card["upgrades"] >= 0)


def _validate(row):
    if (not isinstance(row, dict) or row.get("schema") != "human-deck-v1"
            or row.get("verified") is not True or row.get("issues") != []
            or not _name(row.get("run_id")) or row.get("patch") != PATCH
            or row.get("character", "SILENT") not in ("SILENT", "CHARACTER.SILENT")
            or type(row.get("ascension", 10)) is not int or row.get("ascension", 10) != 10
            or any(type(row.get(k)) is not int for k in ("act", "floor", "hp", "max_hp"))
            or not 1 <= row["act"] <= 3 or row["floor"] < 0
            or not 0 < row["hp"] <= row["max_hp"]
            or not isinstance(row.get("deck"), list) or not row["deck"]
            or not all(map(_card, row["deck"]))
            or any(not isinstance(row.get(k), list) or not all(map(_name, row[k]))
                   for k in ("potions", "relics"))):
        raise ValueError("Incompatible human-deck-v1 snapshot")
    return row["run_id"], row["act"], row["floor"]


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def read_snapshots(lines):
    """Accept one compatible patch per file. No filtering, imputation or deduplication."""
    rows = {}
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line, object_pairs_hook=_unique)
            json.dumps(row, allow_nan=False)
            key = _validate(row)
            if key in rows:
                raise ValueError("Ambiguous run/act/floor")
            rows[key] = row
        except ValueError as exc:
            raise ValueError(f"Invalid human snapshot on line {number}") from exc
    if not rows:
        raise ValueError("Empty human corpus")
    return rows


def _joint(row):
    return [row["act"], row["floor"], row["hp"], row["max_hp"],
            [[c["id"], c["upgrades"]] for c in row["deck"]], row["relics"], row["potions"]]


def _opening(env, row, proof):
    # The last choice bridges the map snapshot and an independently recorded opening.
    if not isinstance(proof, dict) or not proof.get("choices"):
        raise ValueError("Missing complete S14 replay")
    digest, index = proof["choices"][-1]
    anchor = env.restore(dict(proof, choices=proof["choices"][:-1], digest=digest))
    s = anchor.state
    if (s["decision"] != "map_select" or type(index) is not int
            or not 0 <= index < len(anchor.actions)
            or anchor.actions[index].kind != "select_map_node"):
        raise ValueError("Expected a direct map entry")
    p = s["player"]
    observed = dict(s["context"], hp=p["hp"], max_hp=p["max_hp"], deck=p["deck"],
                    relics=[r["id"] for r in p["relics"]], potions=[v["id"] for v in p["potions"]])
    if len(p["deck"]) != p["deck_size"] or _canonical(_joint(observed)) != _canonical(_joint(row)):
        raise ValueError("Human map state mismatch")
    frame = env.step(anchor.actions[index])
    room = frame.state["context"].get("room_type")
    if (_canonical(env.snapshot()) != _canonical(proof) or frame.done
            or not _first_decision(frame.state, True)
            or room not in ("Monster", "Elite", "Boss")
            or row.get("room", room.lower()) != room.lower()):
        raise ValueError("Unverified combat opening")
    return frame


class HumanPractice:
    """Attach only to a new dedicated collector. Repeat full passes in source order."""
    transition = Practice.transition

    def __init__(self, collector, snapshots, proofs):
        if (collector.practice is not None or collector.capture_private or collector._trajectory
                or collector._frame is not None or getattr(collector, "overlap_restore", False)):
            raise ValueError("Expected an unused isolated synchronous collector")
        host = collector.env._host
        if isinstance(host, _Fast18b) and not host._options["combat_v2"]:
            raise ValueError("Human replay requires combat-v2")
        if not snapshots or snapshots.keys() != proofs.keys():
            raise ValueError("Require one replay per snapshot")
        self.pairs = []
        seen = set()
        for key, row in snapshots.items():
            proof = proofs[key]
            if (_validate(row) != key or not isinstance(proof, dict) or not proof.get("choices")
                    or not _name(proof.get("digest")) or proof["digest"] in seen):
                raise ValueError("Invalid or repeated replay")
            seen.add(proof["digest"])
            self.pairs.append(deepcopy((row, proof)))
        self.c = collector
        self.active = None
        self.rows = self.rejected = 0
        collector.practice = self

    def draw(self):
        c = self.c
        if self.active is not None or c._step:
            raise RuntimeError("Unfinished human fight")
        frame = _opening(c.env, *self.pairs[c._trajectory % len(self.pairs)])
        hp, maximum = health(frame.state)
        self.active = dict(hp=hp, maximum=maximum, opening=enemies(frame.state),
                           boss=frame.state["context"]["room_type"] == "Boss")
        c._record = from_initial_save(None, lane=c.lane, trajectory=c._trajectory,
                                      vocab=c.private_vocab)
        # Rebase only the local step clock. Retain the replayed simulator and history.
        env = c.env
        env._choices = []
        env.frame = c._frame = replace(frame, steps=0, reward=0.)
        env._digest = env._fingerprint(env.frame)
        return True

    def checkpoint(self):
        raise RuntimeError("Isolated human streams cannot publish resume checkpoints")

    def restore(self, *args):
        raise RuntimeError("Human streams require a fresh isolated collector")
