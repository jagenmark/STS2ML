"""S14-06 private episode records. Only the learner receives IDs and slots.

Static fast18b audit (v0.114.0, schema 22). TrainingSupport.TrainingRestore
must start a fresh run without history or an encounter override. In
RunSimulator.StartRun, RunManager.GenerateRooms precedes Launch and EnterAct.
ActModel.GenerateRooms uses UpFront for encounter lists, events, Ancient and
boss. RunManager also selects the A10 second boss. RunManager.ToSave visits
every act. ActModel.ToSave and RoomSet.ToSave copy ordered model IDs. Later
event validity checks, visit counts and hooks can change which rooms occur.
Never condition the record on a later visit or a realized event.

EnterAct automatically enters Neow. SaveCheckpoint with inline_save rolls
back the visited coordinate for an event but leaves the map history entry.
Validate this shape in addition to the pre-entry fixture. Only the lane can
enforce capture before the first command. Pass lane.initial_save() right after
reset, discard the raw save, and reuse the immutable record for cuts and
replay. On resume restore the sidecar instead of recapturing it. Use None for
explicitly disabled capture. Draw order is unavailable. See test_schema14_host.py for
initial-save round trips and paired checks of observed trajectories.
"""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from types import MappingProxyType


VERSION = 1
SAVE_SCHEMA = 22
_GAME = "179030d0ea0026883465f6ab9dd6c3f2393871a7e96592ea6d9ec0b505ed40f0"
_HOST = "ef0c04f65c3b5217bf8f48d54ea1cef7a4e33ff5bcd7dd9ba0f43f66b6e7f774"
_VOCAB = "b9a0d07302ec9a65d0293e0e73de558ea2ee56237c7e499c6b84fddc2fb2fd88"
# Each field has a stable slot range independent of missing fields or other acts.
_FIELDS = ("normal_encounter_ids", "elite_encounter_ids", "event_ids",
           "ancient_id", "boss_id", "second_boss_id")
_VISITS = ("normal_encounters_visited", "elite_encounters_visited",
           "events_visited", "boss_encounters_visited")
_CAPACITY = 64
SLOTS = 3 * len(_FIELDS) * _CAPACITY
_PATHS = tuple(f"acts[{i}].rooms.{key}" for i in range(3) for key in _FIELDS)
_VOCAB_CACHE = None


def _identity(lane, trajectory):
    if any(type(n) is not int or n < 0 for n in (lane, trajectory)):
        raise ValueError("Invalid private lane or trajectory")
    return lane, trajectory


def _vocabulary(vocab):
    """Use a separate frozen, sorted list of content names. Reserve 0 for padding."""
    global _VOCAB_CACHE
    # Keep one strong reference and read the key and result from the same snapshot.
    cached = _VOCAB_CACHE
    if cached is not None and vocab is cached[0]:
        return cached[1]
    if not isinstance(vocab, (list, tuple)):
        raise ValueError("Expected a sequence of private names in ID order")
    names = tuple(vocab)
    if (any(not isinstance(s, str) or not re.fullmatch(r"(EVENT|ENCOUNTER)\.[A-Z0-9_]+", s)
            for s in names) or names != tuple(sorted(set(names)))):
        raise ValueError("Expected sorted unique private content names")
    lookup = {name: i for i, name in enumerate(names, 1)}
    digest = sha256("\n".join(names).encode()).hexdigest()
    if type(vocab) is tuple and all(type(name) is str for name in names):
        result = MappingProxyType(lookup), digest
        _VOCAB_CACHE = vocab, result
        return result
    return lookup, digest


def build_private_vocab(runtime, *, combat_v2=False):
    """Freeze model names from fast18b's English title keys, independent of runs.

    Check manifest identity, game library and table bytes here. The launcher
    checks the host. Only top-level titles identify models, never option
    text. Unknown save IDs fail at extraction without growing the vocabulary.
    """
    root = Path(runtime)
    expected = _HOST
    if combat_v2:
        from schema14_env import _COMBAT_SHA
        expected = _COMBAT_SHA
    manifest = json.loads((root / "runtime.json").read_bytes())
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if (not isinstance(files, dict) or manifest.get("patch") != "v0.114.0"
            or manifest.get("inline_save") != 1
            or files.get("lib/sts2.dll") != _GAME
            or manifest.get("schema14_combat", 0) != int(combat_v2)
            or files.get("src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll") != expected):
        raise ValueError("Expected the pinned fast18b runtime manifest")
    with (root / "lib/sts2.dll").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != _GAME:
            raise ValueError("Private save game library mismatch")
    names = set()
    for table, prefix in (("ancients", "EVENT"), ("events", "EVENT"), ("encounters", "ENCOUNTER")):
        path = f"localization_eng/{table}.json"
        raw = (root / path).read_bytes()
        if sha256(raw).hexdigest() != files.get(path):
            raise ValueError(f"Private vocabulary table mismatch: {path}")
        for key in json.loads(raw):
            name, _, field = key.partition(".")
            if field == "title":
                names.add(f"{prefix}.{name}")
    vocab = tuple(sorted(names))
    if _vocabulary(vocab)[1] != _VOCAB:
        raise ValueError("Unexpected private vocabulary hash")
    return vocab


def _initial_neow(save):
    """Recognize only a single unplayed Ancient room after save rollback."""
    history = save.get("map_point_history")
    if history == [] or history == [[]]:
        return False
    if (not isinstance(history, list) or len(history) != 1
            or not isinstance(history[0], list) or len(history[0]) != 1
            or not isinstance(history[0][0], dict)):
        raise ValueError("Unexpected initial map history")
    point = history[0][0]
    stats = point.get("player_stats")
    extra = save.get("extra_fields")
    if (not isinstance(extra, dict) or extra.get("started_with_neow") is not True
            or save.get("pre_finished_room") is not None
            or point.get("map_point_type") != "ancient"
            or point.get("rooms") != [dict(model_id="EVENT.NEOW", room_type="event", turns_taken=0)]
            or not isinstance(stats, list) or len(stats) != 1 or not isinstance(stats[0], dict)
            or any(v for k, v in stats[0].items() if "choice" in k)):
        raise ValueError("Expected the unplayed starting Neow event")
    return True


def _initial_rooms(save):
    if save is None:
        return [{}, {}, {}]
    if (not isinstance(save, dict) or type(save.get("schema_version")) is not int
            or save["schema_version"] != SAVE_SCHEMA or type(save.get("current_act_index")) is not int
            or save["current_act_index"] != 0
            or save.get("num_reloads", 0) != 0):
        raise ValueError("Expected a schema 22 initial save before the first choice")
    neow = _initial_neow(save)
    # fast18b omits empty collections at automatic Neow entry. Permit
    # omission only after the history and untouched event have been verified.
    for field in ("visited_map_coords", "events_seen"):
        if save.get(field, [] if neow else None) != []:
            raise ValueError("Unexpected visit before the first choice")
    acts = save.get("acts")
    if not isinstance(acts, list) or len(acts) != 3:
        raise ValueError("Expected three acts in initial save")
    for i, act in enumerate(acts):
        if not isinstance(act, dict) or not isinstance(act.get("rooms", {}), dict):
            raise ValueError("Invalid act rooms")
        rooms = act.get("rooms")
        if neow and i == 0 and (rooms is None or rooms.get("ancient_id") != "EVENT.NEOW"):
            raise ValueError("Inconsistent initial Ancient")
        if rooms is not None:
            for key in _VISITS:
                expected = int(neow and i == 0 and key == "events_visited")
                if type(rooms.get(key)) is not int or rooms[key] != expected:
                    raise ValueError("Missing or unexpected initial visit counter")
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
