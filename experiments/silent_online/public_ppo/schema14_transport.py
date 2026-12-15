"""S14-02 shared-memory handoff of one complete learner shard.

    with publish(rows, manifest=key, behavior_version=v) as descriptor:
        # Send only this JSON dictionary. Wait for the reader's acknowledgement.
        copied = read(descriptor, manifest=key, behavior_version=v)

The publisher alone unlinks and closes the mapping, including on exceptions.
Windows retains the name until the last handle closes. Readers copy the bytes
and close before decoding. A successful read survives publisher exit. A reader
must never rely on reopening after acknowledgement. Use related multiprocessing
children on POSIX before Python 3.13 (shared resource tracker).

Version 1 uses one zlib stream of UTF-8 JSON lines, one Decision per line.
Each observation separates public records, local legal commands and private
IDs/slots. No model contexts, command classes, tensors or simulator handles
cross the boundary. The trusted control channel carries SHA-256 over metadata
and compressed bytes. This detects corruption. The descriptor must come from
a trusted publisher.

nbytes is the exact mapping request, raw_bytes the uncompressed wire size.
Windows may round the mapping up to a page. Budget separately for decoded
Python objects and the reader's compressed and uncompressed copies. Split
large collections at terminal/cut boundaries before the 256 MiB shard limit.
For planning, 1,024 decisions averaging 10 KiB of JSON require 10 MiB raw
plus any extra cut observation. Compression depends on record repetition.
Use test_reward_shard_size with pytest -s for a reproducible example.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import math
from multiprocessing.shared_memory import SharedMemory
import re
import secrets
import sys
import zlib

from schema14_rows import decision_mode
from schema14_learner import Decision, Observation, _validate


VERSION = 1
_LIMIT = 256 << 20


@dataclass(frozen=True)
class Binding:
    """Learner-side description of an action in its original local order."""

    kind: str
    args: dict


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value < 2**63


def _fields(obj, *names):
    if type(obj) is not dict or obj.keys() != set(names):
        raise ValueError(f"Expected exactly {names}")


def _records(records):
    if type(records) is not list or not records:
        raise ValueError("Missing public or action records")
    for record in records:
        if type(record) is not dict or not record:
            raise ValueError("Invalid feature record")
        for key, value in record.items():
            if (type(key) is not str or not key or key in {"future_ids", "future_slots", "private"}
                    or type(value) not in (str, bool, int, float)
                    or (type(value) is float and not math.isfinite(value))):
                raise ValueError("Expected finite public scalar features")


def _binding(command):
    if isinstance(command, dict):
        _fields(command, "kind", "args")
        kind, args = command["kind"], command["args"]
    elif hasattr(command, "kind") and hasattr(command, "args"):
        kind, args = command.kind, command.args
    else:
        raise ValueError("Missing command kind or args")
    if (type(kind) is not str or not kind or type(args) is not dict
            or any(type(k) is not str or type(v) not in (int, str) for k, v in args.items())):
        raise ValueError("Invalid command binding")
    return Binding(kind, args)


def _check_observation(obs):
    if not isinstance(obs, Observation) or not all(
            _integer(i) for i in (obs.lane, obs.trajectory, obs.step)):
        raise ValueError("Invalid observation identity")
    public, menu = obs.public, obs.actions
    _fields(public, "records", "refs", "macro", *(["mode"] if "mode" in public else []))
    decision_mode(public)
    _fields(menu, "records", "refs", "bindings")
    _records(public["records"])
    _records(menu["records"])
    if type(public["macro"]) is not bool or type(public["refs"]) is not dict:
        raise ValueError("Invalid public metadata")
    size = len(public["records"])
    for key, i in public["refs"].items():
        if (type(key) is not tuple or len(key) < 2 or type(key[0]) is not str
                or any(type(x) not in (int, str) for x in key[1:])
                or not _integer(i) or i >= size):
            raise ValueError("Invalid public reference")
    if any(type(menu[key]) not in (list, tuple) for key in ("refs", "bindings")):
        raise ValueError("Expected action reference and binding sequences")
    for record, pair, command in zip(menu["records"], menu["refs"], menu["bindings"], strict=True):
        if (type(pair) not in (list, tuple) or len(pair) != 2
                or any(not _integer(i, -1) or i >= size for i in pair)):
            raise ValueError("Invalid local candidate references")
        binding = _binding(command)
        if record.get("kind", binding.kind) != binding.kind:
            raise ValueError("Command does not match action record")
    if (type(obs.future_ids) is not tuple or type(obs.future_slots) is not tuple
            or len(obs.future_ids) != len(obs.future_slots)
            or not all(_integer(i) for i in obs.future_ids + obs.future_slots)):
        raise ValueError("Invalid private IDs or slots")


def _check_rows(rows, version):
    if type(rows) is not list or not rows:
        raise ValueError("Expected a nonempty Decision list")
    for row in rows:
        if (not isinstance(row, Decision) or not _integer(row.behavior_version)
                or type(row.terminal) is not bool
                or type(row.behavior_logp) not in (float, int)
                or type(row.reward) not in (float, int)):
            raise ValueError("Invalid decision metadata")
        _check_observation(row.observation)
        if row.cut_successor is not None:
            _check_observation(row.cut_successor)
    # Share the learner's checks for log probabilities, rewards, selected
    # indices, version, trajectory continuity, termination and cut identity.
    _validate(rows, version)


def _pack(obs):
    public, menu = obs.public, obs.actions
    return dict(identity=[obs.lane, obs.trajectory, obs.step],
                public=dict(public, refs=list(public["refs"].items())),
                actions=dict(menu, bindings=[vars(_binding(b)) for b in menu["bindings"]]),
                private=[obs.future_ids, obs.future_slots])


def _array(value):
    if type(value) is not list:
        raise ValueError("Expected JSON array")
    return value


def _unpack(data):
    _fields(data, "identity", "public", "actions", "private")
    public, menu = data["public"], data["actions"]
    _fields(public, "records", "refs", "macro", *(["mode"] if "mode" in public else []))
    decision_mode(public)
    _fields(menu, "records", "refs", "bindings")
    refs = {tuple(_array(key)): i for key, i in _array(public["refs"])}
    if len(refs) != len(public["refs"]):
        raise ValueError("Duplicate public reference")
    ids, slots = _array(data["private"])
    lane, trajectory, step = _array(data["identity"])
    return Observation(lane, trajectory, step, dict(public, refs=refs),
                       dict(menu, refs=[tuple(_array(pair)) for pair in _array(menu["refs"])],
                            bindings=[_binding(b) for b in _array(menu["bindings"])]),
                       tuple(_array(ids)), tuple(_array(slots)))


def _json(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _encode(rows):
    stream = zlib.compressobj(level=1)
    payload = bytearray()
    size = 0
    for row in rows:
        line = _json([_pack(row.observation), row.action, row.behavior_version, row.behavior_logp,
                      row.reward, row.terminal, _pack(row.cut_successor) if row.cut_successor else None])
        size += len(line) + 1
        if size > _LIMIT:
            raise ValueError("Split oversized collection at a segment boundary")
        payload.extend(stream.compress(line + b"\n"))
    payload.extend(stream.flush())
    return payload, size


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _decode(payload, raw_bytes):
    stream = zlib.decompressobj()
    raw = stream.decompress(payload, raw_bytes + 1)
    if len(raw) != raw_bytes or not stream.eof or stream.unused_data or not raw.endswith(b"\n"):
        raise ValueError("Invalid shared stream length")
    rows = []
    for line in io.BytesIO(raw):
        obs, action, version, logp, reward, terminal, cut = _array(
            json.loads(line.decode(), object_pairs_hook=_unique))
        rows.append(Decision(_unpack(obs), action, version, logp, reward, terminal,
                             None if cut is None else _unpack(cut)))
    return rows


def _metadata(manifest, behavior_version):
    if type(manifest) is not str or not manifest or not _integer(behavior_version):
        raise ValueError("Invalid manifest or behavior version")
    return dict(schema=14, version=VERSION, manifest=manifest, behavior_version=behavior_version)


def _digest(metadata, payload):
    digest = hashlib.sha256(_json(sorted(metadata.items())))
    digest.update(payload)
    return digest.hexdigest()


@contextmanager
def publish(rows, *, manifest, behavior_version):
    """Own a new mapping until every intended reader has acknowledged the copy."""
    metadata = _metadata(manifest, behavior_version)
    _check_rows(rows, behavior_version)
    payload, size = _encode(rows)
    name = "s14_" + secrets.token_hex(12)
    metadata.update(name=name, rows=len(rows), nbytes=len(payload), raw_bytes=size)
    descriptor = dict(metadata, sha256=_digest(metadata, payload))
    shm = SharedMemory(name=name, create=True, size=len(payload))
    try:
        shm.buf[:len(payload)] = payload
        del payload
        yield descriptor
    finally:
        try:
            shm.unlink()
        finally:
            shm.close()


def read(descriptor, *, manifest, behavior_version):
    """Return independent validated learner rows. A reader never unlinks."""
    expected = _metadata(manifest, behavior_version)
    _fields(descriptor, *expected, "rows", "name", "nbytes", "raw_bytes", "sha256")
    meta = descriptor.copy()
    checksum = meta.pop("sha256")
    if any(type(meta[k]) is not type(v) or meta[k] != v for k, v in expected.items()):
        raise ValueError("Incompatible schema, transport version, manifest or behavior version")
    if (type(meta["name"]) is not str or not re.fullmatch("s14_[0-9a-f]{24}", meta["name"])
            or type(checksum) is not str or not re.fullmatch("[0-9a-f]{64}", checksum)
            or not all(_integer(meta[k], 1) for k in ("rows", "nbytes", "raw_bytes"))
            or meta["raw_bytes"] > _LIMIT or meta["nbytes"] > _LIMIT + (1 << 20)):
        raise ValueError("Invalid shared memory descriptor")
    options = {"track": False} if sys.version_info >= (3, 13) else {}
    shm = SharedMemory(name=meta["name"], **options)
    try:
        if shm.size < meta["nbytes"]:
            raise ValueError("Truncated shared mapping")
        payload = bytes(shm.buf[:meta["nbytes"]])
    finally:
        shm.close()
    if _digest(meta, payload) != checksum:
        raise ValueError("Shared memory checksum mismatch")
    try:
        rows = _decode(payload, meta["raw_bytes"])
        if len(rows) != meta["rows"]:
            raise ValueError("Unexpected decision count")
        _check_rows(rows, behavior_version)
    except (TypeError, AttributeError, OverflowError, RecursionError, zlib.error) as error:
        raise ValueError("Malformed decision shard") from error
    return rows
