"""Published PPO dependencies shared by the supervisor and offline checks."""

import json
import stat

from pipeline_state import ACTORS, boundary_weights, sha


def linked(path):
    """Include NTFS junctions on Python 3.11 as well as newer workers."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def boundary_files(folder, generation):
    return (
        folder / f"boundary-{generation}.json",
        folder / f"v{generation:03d}.npz",
        folder / f"opt-{generation}.pt",
    )


def dependencies(folder, generation, data):
    """Include the behavior policy only for a lagged publication. Marker last."""
    marker, current, optimizer = boundary_files(folder, generation)
    if "weights" in data and not isinstance(data["weights"], dict):
        raise ValueError("Invalid checkpoint weight pins")
    previous = (folder / f"v{generation - 1:03d}.npz",) if "weights" in data else ()
    return (folder / "protocol.json", current, optimizer, *previous, marker)


def publication_metadata(folder, generation):
    """Retain the protocol in effect before any later in-place migration."""
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8-sig"))
    return dict(protocol_snapshot=protocol, optimizer_sha256=sha(folder / f"opt-{generation}.pt"))


def check_copy_protocol(protocol, data):
    runtime = (data.get("seed_replay_state") or {}).get("runtime")
    if (not isinstance(protocol, dict) or data.get("protocol_snapshot", protocol) != protocol
            or runtime and runtime != [protocol.get("host"), protocol.get("runtime_sha256")]):
        raise ValueError("Checkpoint protocol differs from publication, review migration before copying")


def check_publication(data, generation):
    marks = data.get("marks")
    if (type(data.get("version")) is not int or data["version"] != generation
            or not isinstance(marks, list) or not marks or marks[-1] != generation
            or any(type(mark) is not int or not 0 <= mark <= generation for mark in marks)
            or not isinstance(data.get("actors"), list) or len(data["actors"]) != ACTORS):
        raise ValueError(f"Incomplete checkpoint at generation {generation}")
    if "weights" in data and not isinstance(data["weights"], dict):
        raise ValueError("Invalid checkpoint weight pins")
    if ("optimizer_sha256" in data) != ("protocol_snapshot" in data):
        raise ValueError("Incomplete publication metadata")


def check_boundary(folder, generation, *, data=None):
    marker, weights, optimizer = boundary_files(folder, generation)
    if data is None:
        data = json.loads(marker.read_text(encoding="utf-8-sig"))
    check_publication(data, generation)
    if not all(p.is_file() and p.stat().st_size for p in (weights, optimizer)):
        raise ValueError(f"Incomplete checkpoint at generation {generation} in {folder}")
    boundary_weights(folder, data, generation)
    if "optimizer_sha256" in data and sha(optimizer) != data["optimizer_sha256"]:
        raise ValueError(f"Invalid checkpoint optimizer SHA at generation {generation}")
    return data
