"""S14-06 private episode records for offline CPU fixtures, never actor inputs.

Source audit (v0.114.0): RunSimulator.SaveCheckpoint serializes RunManager.ToSave.
rollout.capture_continue_save stores the JSON compressed with zlib and base64.
Two continue_save entries in the first MiB of local boundary-24596.json (save
schema 22, Acts 1 and 3) had all three acts[].rooms, including ordered normal,
elite and event lists, Ancient and boss IDs. Second boss was null in Acts 1–2.
These are candidate lists, not guarantees about which rooms will be visited.
Neither sample establishes initial availability or invariance under actions.
Both are mid-run and intentionally rejected as sources for an episode record.

Only supply an independently verified, pre-decision snapshot to from_initial_save.
History checks reject obvious late saves but cannot prove capture timing. Freeze
once per trajectory, reuse on cuts and replay, and never query RNG. Until the
initial export is audited pass None, which records all fields as missing. Hidden
draw order has no audited source here. No host code or live capture is enabled.
"""

from dataclasses import dataclass
from hashlib import sha256
import re


VERSION = 1
# Each field has a stable slot range independent of missing fields or other acts.
_FIELDS = ("normal_encounter_ids", "elite_encounter_ids", "event_ids",
           "ancient_id", "boss_id", "second_boss_id")
_VISITS = ("normal_encounters_visited", "elite_encounters_visited",
           "events_visited", "boss_encounters_visited")
_CAPACITY = 64
SLOTS = 3 * len(_FIELDS) * _CAPACITY
_PATHS = tuple(f"acts[{i}].rooms.{key}" for i in range(3) for key in _FIELDS)


def _identity(lane, trajectory):
    if any(type(n) is not int or n < 0 for n in (lane, trajectory)):
        raise ValueError("Invalid private lane or trajectory")
    return lane, trajectory


def _vocabulary(vocab):
    """Use a separate frozen, sorted list of content names. Reserve 0 for padding."""
    if not isinstance(vocab, (list, tuple)):
        raise ValueError("Expected a sequence of private names in ID order")
    names = tuple(vocab)
    if (any(not isinstance(s, str) or not re.fullmatch(r"(EVENT|ENCOUNTER)\.[A-Z0-9_]+", s)
            for s in names) or names != tuple(sorted(set(names)))):
        raise ValueError("Expected sorted unique private content names")
    return {name: i for i, name in enumerate(names, 1)}, sha256("\n".join(names).encode()).hexdigest()


def _initial_rooms(save):
    if save is None:
        return [{}, {}, {}]
    if (not isinstance(save, dict) or save.get("schema_version") != 22
            or save.get("current_act_index") != 0 or save.get("visited_map_coords") != []
            or not isinstance(save.get("map_point_history"), list)
            or any(save["map_point_history"]) or save.get("events_seen") != []):
        raise ValueError("Expected a schema 22 initial save before the first choice")
    acts = save.get("acts")
    if not isinstance(acts, list) or len(acts) != 3:
        raise ValueError("Expected three acts in initial save")
    for act in acts:
        if not isinstance(act, dict) or not isinstance(act.get("rooms", {}), dict):
            raise ValueError("Invalid act rooms")
        if "rooms" in act and any(act["rooms"].get(k) != 0 for k in _VISITS):
            raise ValueError("Missing or nonzero initial room visit counters")
    return [act.get("rooms", {}) for act in acts]


@dataclass(frozen=True)
class PrivateRecord:
    """Immutable episode sidecar. Only inputs() crosses into learner Observation."""

    lane: int
    trajectory: int
    vocab_hash: str
    future_ids: tuple[int, ...]
    future_slots: tuple[int, ...]
    missing: tuple[str, ...]

    def inputs(self, *, lane, trajectory):
        if _identity(lane, trajectory) != (self.lane, self.trajectory):
            raise ValueError("Mismatched private trajectory")
        return dict(future_ids=self.future_ids, future_slots=self.future_slots)

    def checkpoint(self):
        return dict(version=VERSION, lane=self.lane, trajectory=self.trajectory,
                    vocab_hash=self.vocab_hash, future_ids=list(self.future_ids),
                    future_slots=list(self.future_slots), missing=list(self.missing))


def _validate(record, vocab):
    """Reject malformed or stale records, including holes in ordered lists."""
    if (not record.missing or record.missing[-1] != "draw_order"
            or tuple(p for p in _PATHS if p in record.missing) != record.missing[:-1]):
        raise ValueError("Invalid private missing fields")
    if len(record.future_ids) != len(record.future_slots):
        raise ValueError("Misaligned private records")
    previous = -1
    present = set()
    for item, slot in zip(record.future_ids, record.future_slots, strict=True):
        if (type(item) is not int or not 1 <= item <= len(vocab)
                or type(slot) is not int or not previous < slot < SLOTS):
            raise ValueError("Invalid private ID or slot")
        field, index = divmod(slot, _CAPACITY)
        key = _FIELDS[field % len(_FIELDS)]
        prefix = "EVENT." if key in ("event_ids", "ancient_id") else "ENCOUNTER."
        if (_PATHS[field] in record.missing or not vocab[item - 1].startswith(prefix)
                or index and (slot != previous + 1 or not key.endswith("_ids"))):
            raise ValueError("Inconsistent private field")
        present.add(_PATHS[field])
        previous = slot
    # Lists may be present but empty. Each scalar needs one slot or a missing marker.
    if any(path.endswith("_id") and path not in present and path not in record.missing
           for path in _PATHS):
        raise ValueError("Unmarked missing private ID")
    return record


def from_initial_save(save, *, lane, trajectory, vocab):
    """Project only allowed rooms fields. Size ValueBranch with len(vocab)+1 and SLOTS."""
    _identity(lane, trajectory)
    lookup, digest = _vocabulary(vocab)
    ids, slots, missing = [], [], []
    for act, rooms in enumerate(_initial_rooms(save)):
        for i, key in enumerate(_FIELDS):
            field = act * len(_FIELDS) + i
            if key not in rooms or rooms[key] is None:
                missing.append(_PATHS[field])
                continue
            items = rooms[key] if key.endswith("_ids") else [rooms[key]]
            if not isinstance(items, list) or len(items) > _CAPACITY:
                raise ValueError(f"Invalid or oversized private field {_PATHS[field]}")
            for j, name in enumerate(items):
                if not isinstance(name, str) or name not in lookup:
                    raise ValueError(f"Unknown private content at {_PATHS[field]}")
                ids.append(lookup[name])
                slots.append(field * _CAPACITY + j)
    missing.append("draw_order")
    return _validate(PrivateRecord(lane, trajectory, digest, tuple(ids), tuple(slots),
                                   tuple(missing)), vocab)


def restore(data, *, lane, trajectory, vocab):
    """Restore a JSON checkpoint against the learner's frozen private vocabulary."""
    _, digest = _vocabulary(vocab)
    keys = {"version", "lane", "trajectory", "vocab_hash", "future_ids", "future_slots", "missing"}
    if (not isinstance(data, dict) or data.keys() != keys
            or type(data["version"]) is not int or data["version"] != VERSION
            or data["vocab_hash"] != digest
            or _identity(data["lane"], data["trajectory"]) != _identity(lane, trajectory)
            or any(not isinstance(data[k], list) for k in ("future_ids", "future_slots", "missing"))):
        raise ValueError("Incompatible private checkpoint")
    return _validate(PrivateRecord(lane, trajectory, digest, tuple(data["future_ids"]),
                                   tuple(data["future_slots"]), tuple(data["missing"])), vocab)
