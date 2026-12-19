"""Private, one-use labels carried inside the CRC-protected lane shard.

Only the N sampled decisions own targets. Cut successors are bootstrap
observations and must never consume a row or shift the following lane.
"""
import base64

import numpy as np

from schema14_rows import decision_mode


# Keep the JSON stream header small and avoid Python floats on the learner.
_ROW = np.dtype([("trajectory", "<i8"), ("step", "<i4"), ("terminal", "u1"),
                 ("mode", "u1"), ("action", "<i4"), ("targets", "<f4", (12,))])
_KEYS = ("trajectory", "step", "terminal", "mode", "action")


def pack_targets(lane, version, rows, trace):
    """Preserve the original pre-dispatch positions and the sampled actions."""
    n = len(rows)
    block = np.empty(n, dtype=_ROW)
    for name in ("trajectory", "step", "terminal", "mode", "targets"):
        values = np.asarray(trace[name])
        if values.shape != block[name].shape:
            raise ValueError(f"Incorrect auxiliary {name} row count")
        if name == "targets":
            if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
                raise ValueError("Invalid auxiliary target values")
        elif name == "terminal":
            if values.dtype.kind != "b":
                raise ValueError("Invalid auxiliary terminal flag")
        elif (values.dtype.kind not in "iu" or np.any(values < 0)
              or np.any(values > (1 if name == "mode" else np.iinfo(block[name].dtype).max))):
            raise ValueError(f"Invalid auxiliary {name}")
        block[name] = values
    block["action"] = [row.action for row in rows]
    return dict(format=1, lane=lane, version=version, data=base64.b64encode(block).decode("ascii"))


def _columns(rows, version):
    from schema14_shard import FlatBatch

    n = len(rows)
    if isinstance(rows, FlatBatch):
        if rows.behavior_version != version:
            raise ValueError("Wrong auxiliary behavior version")
        return {k: getattr(rows, k)[:n] for k in ("lane", *_KEYS)}
    if any(row.behavior_version != version for row in rows):
        raise ValueError("Mixed auxiliary behavior versions")
    cols = {k: np.array([getattr(row.observation, k) for row in rows])
            for k in ("lane", "trajectory", "step")}
    cols.update(terminal=np.array([row.terminal for row in rows]),
                action=np.array([row.action for row in rows]),
                mode=np.array([decision_mode(row.observation.public) for row in rows]))
    return cols


def take_targets(rows, streams, version):
    """Validate all lane receipts before detaching any of them from the streams."""
    n = len(rows)
    cols = _columns(rows, version)
    targets = np.empty((n, 12), dtype=np.float32)
    if not n or set(streams) != set(np.unique(cols["lane"])):
        raise ValueError("Missing or unexpected auxiliary lanes")
    for lane, stream in streams.items():
        payload = stream.get("aux234")
        if (type(payload) is not dict or payload.get("format") != 1
                or stream.get("lane") != lane or payload.get("lane") != lane
                or stream.get("last_version") != version or payload.get("version") != version
                or type(payload.get("data")) is not str):
            raise ValueError("Missing or stale auxiliary lane receipt")
        indices = np.flatnonzero(cols["lane"] == lane)
        raw = base64.b64decode(payload["data"], validate=True)
        if len(raw) != len(indices) * _ROW.itemsize:
            raise ValueError("Incorrect auxiliary lane size")
        block = np.frombuffer(raw, dtype=_ROW)
        for key in _KEYS:
            if not np.array_equal(block[key], cols[key][indices]):
                raise ValueError(f"Misaligned auxiliary {key}")
        targets[indices] = block["targets"]
    # AuxUpdate validates the numeric domains and masks before any optimizer work.
    for stream in streams.values():
        del stream["aux234"]
    return targets
