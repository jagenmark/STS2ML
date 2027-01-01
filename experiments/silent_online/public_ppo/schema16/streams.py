"""Versioned S16 envelopes around unmodified S15 collector streams."""

from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np

from . import offline
from .base import manifest
from .observation import contract

VERSION = "schema16.scratch-stream.v1"


@dataclass(frozen=True)
class Cursor:
    """Worker handoff from a verified checkpoint. Pin the lane and generation together."""

    generation: int
    lane: int
    migrated: bool
    data: dict
    sha256: str

    @classmethod
    def verified(cls, generation, lane, migrated, data):
        return cls(generation, lane, migrated, data, digest([generation, lane, migrated, data]))

    def unpack(self, lane):
        if (
            type(self.generation) is not int or self.generation < 1
            or type(self.lane) is not int or type(lane) is not int or not 0 <= lane < 24
            or lane != self.lane or type(self.migrated) is not bool
            or digest([self.generation, self.lane, self.migrated, self.data]) != self.sha256
            or self.data["last_version"] not in (self.generation - 1, self.generation - 2)
        ):
            raise ValueError("Stale, reordered or damaged S16 cursor")
        return self.data


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _verify(data):
    if not isinstance(data, dict) or data.get("sha256") != digest(
        {k: v for k, v in data.items() if k != "sha256"}
    ):
        raise ValueError("Invalid collector stream checksum")


def legacy(base, lane):
    _verify(base)
    if (
        base.get("schema") != 15 or base.get("format") != 1
        or base.get("manifest") != manifest.manifest_hash()
        or type(base.get("lane")) is not int or base["lane"] != lane
        or base.get("seed") != 141 + lane or base.get("capture_private") is not True
        or type(base.get("trajectory")) is not int or base["trajectory"] < 0
        or type(base.get("step")) is not int or base["step"] < 0
        or (base["active"] is None) != (base["step"] == 0)
        or type(base.get("last_version")) is not int or base["last_version"] < 0
    ):
        raise ValueError("Unrecognized S15 scratch stream")
    rng = np.random.PCG64(0)
    rng.state = base["rng"]
    if digest(rng.state) != digest(base["rng"]):
        raise ValueError("Incompatible collector RNG")
    return base


def wrap(base, proof):
    data = dict(
        schema=16, format=VERSION, manifest=contract(), lane=base["lane"],
        last_version=base["last_version"], base=base, public=proof,
    )
    return dict(data, sha256=digest(data))


def unwrap(stream, lane):
    _verify(stream)
    if (
        set(stream) != {"schema", "format", "manifest", "lane", "last_version", "base", "public", "sha256"}
        or stream["schema"] != 16 or stream["format"] != VERSION
        or stream["manifest"] != contract() or type(stream["lane"]) is not int
        or stream["lane"] != lane or type(stream["last_version"]) is not int
    ):
        raise ValueError("Incompatible S16 stream")
    base = legacy(stream["base"], lane)
    proof = stream["public"]
    if base["last_version"] != stream["last_version"] or (proof is None) != (base["active"] is None):
        raise ValueError("S16 stream lost its boundary or version")
    if proof is not None and (
        not isinstance(proof, dict) or set(proof) != {"version", "contract", "steps"}
        or proof["version"] != offline.TRACE_VERSION or proof["contract"] != contract()
        or not isinstance(proof["steps"], list) or len(proof["steps"]) < base["step"] + 1
        or any(type(h) is not str or not re.fullmatch("[0-9a-f]{64}", h) for h in proof["steps"])
    ):
        raise ValueError("Missing or invalid public replay trail")
    return base
