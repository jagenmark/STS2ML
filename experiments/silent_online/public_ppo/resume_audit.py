"""Read-only integrity and CPU optimizer checks for recent Schema 13 saves.

A missing pinned predecessor never counts as an exact continuation. The
current model can still be checked independently for a proposed new branch.
No commands go to an actor, learner or supervisor.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from pipeline_state import ACTORS, LANES, EpisodeSteps, boundary_weights, sha
from policy_pilot import MAIN, read


def check_pins(folder, boundary, generation):
    pins = boundary.get("weights")
    if (boundary["version"] != generation or boundary["marks"][-1] != generation
            or not isinstance(pins, dict) or set(pins) != {"current", "previous"}):
        raise ValueError("Expected a published lagged boundary")
    present = {}
    for key, v in (("current", generation), ("previous", generation-1)):
        item = pins[key]
        digest = item["sha256"]
        if item["version"] != v or len(digest) != 64 or set(digest)-set("0123456789abcdef"):
            raise ValueError(f"Invalid {key} weight identity")
        path = folder / f"v{v:03d}.npz"
        present[key] = path.is_file()
        if not present[key]:
            if key == "current" or path.exists() or path.is_symlink():
                raise ValueError(f"Missing or invalid {key} weights")
        elif sha(path) != digest:
            raise ValueError(f"Wrong {key} weights")
    if present["previous"]:
        boundary_weights(folder, boundary, generation)
    return present


def check_lanes(boundary, seen):
    """Match saved engine positions against the learner's last decisions."""
    actors = boundary["actors"]
    if len(actors) != ACTORS or any(len(a["lanes"]) != 2 or len(a["ordinal"]) != 2 for a in actors):
        raise ValueError("Invalid lane grouping")
    lanes = [(x, y) for a in actors for x, y in zip(a["lanes"], a["ordinal"], strict=True)]
    positions = []
    for i, ((lane, ordinal), last) in enumerate(zip(lanes, seen.last, strict=True)):
        if not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError("Invalid episode ordinal")
        if last is None:
            if ordinal or lane:
                raise ValueError("No previous decision for a used lane")
            continue
        index, step = last
        if index != (ordinal-1)*LANES+i:
            raise ValueError(f"Wrong next seed on lane {i}")
        if lane is None:
            continue
        ep = lane["ep"]
        if (EpisodeSteps.index(ep["seed"]), ep["steps"]) != (index, step):
            raise ValueError(f"Saved position disagrees with optimizer on lane {i}")
        if ("fork" in lane) == ("continue_save" in lane):
            raise ValueError("Missing or ambiguous replay state")
        rng = np.random.default_rng(0)
        rng.bit_generator.state = ep["rng"]
        positions.append((ep["steps"], bool(ep.get("replayed")), "continue_save" in lane))
    return dict(lanes=len(lanes), open=len(positions), replay=sum(x[1] for x in positions),
                save_backed=sum(x[2] for x in positions), longest=max((x[0] for x in positions), default=0))


def moments(optimizer):
    """Check that the loaded moments fit their parameters, even without taking a step."""
    import torch

    steps = []
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state.get(p, {})
            for key in ("exp_avg", "exp_avg_sq"):
                value = state.get(key)
                if (value is None or value.shape != p.shape or not torch.isfinite(value).all()
                        or key == "exp_avg_sq" and (value < 0).any()):
                    raise ValueError(f"Invalid Adam buffer {key}")
            n = float(state["step"])
            if not n.is_integer() or n <= 0:
                raise ValueError("Invalid Adam step")
            steps.append(int(n))
    if not steps:
        raise ValueError("No Adam state")
    return dict(parameters=len(steps), steps=[min(steps), max(steps)])


def inspect_state(folder, generation, boundary):
    import torch
    from online_prefight import setup_head
    from ppo_learner import adam_optimizer
    from schema10_torch import EMA
    from schema13_torch import Net13
    from service import load

    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("Run in the CPU-only Torch environment")
    saved = torch.load(folder/f"opt-{generation}.pt", map_location="cpu", weights_only=True)
    with np.load(folder/f"v{generation:03d}.npz", allow_pickle=False) as archive:
        weights = dict(archive)
    if saved["generation"] != generation or saved["decisions"] < generation*LANES or saved["decisions"] % LANES:
        raise ValueError("Mismatched optimizer generation")
    model = Net13(256, 8, layers=4)
    load(model, weights)
    ema = EMA(model, weights)
    if ema.steps != saved["ema_steps"] or "prefight" not in saved or "prefight_adam" not in saved:
        raise ValueError("Missing pre-fight state or mismatched EMA")
    opt = adam_optimizer(model.parameters(), saved["adam"])
    setup_head(model, opt, saved)
    for param in (*model.parameters(), *ema.shadow.values(), *opt.prefight.parameters()):
        if not torch.isfinite(param).all():
            raise ValueError("Non-finite model")
    np.random.default_rng(0).bit_generator.state = saved["numpy"]
    torch.Generator(device="cpu").set_state(saved["cpu"])
    gpu = saved["gpu"]
    if not isinstance(gpu, torch.Tensor) or gpu.dtype != torch.uint8 or not gpu.numel():
        raise ValueError("Missing saved GPU RNG state")
    lanes = check_lanes(boundary, EpisodeSteps.restore(saved))
    return dict(decisions=saved["decisions"], learning_rate=opt.param_groups[0]["lr"], ema_steps=ema.steps,
                adam=moments(opt), prefight=moments(opt.prefight_adam), gpu_rng_bytes=gpu.numel(), **lanes)


def check_metadata(boundary, optimizer_hash, protocol):
    """Old markers only pin the runtime via the seed replay pool."""
    pinned = "optimizer_sha256" in boundary
    if pinned and boundary["optimizer_sha256"] != optimizer_hash:
        raise ValueError("Wrong pinned optimizer digest")
    archived = boundary["seed_replay_state"]["runtime"]
    if not isinstance(archived, list) or len(archived) != 2 or any(not x for x in archived):
        raise ValueError("Missing recorded replay runtime")
    snapshot = boundary.get("protocol_snapshot")
    if "protocol_snapshot" in boundary:
        if (not isinstance(snapshot, dict) or [snapshot["host"], snapshot["runtime_sha256"]] != archived
                or any(snapshot[k] != boundary[k] for k in ("encounter_replay", "seed_replay"))):
            raise ValueError("Inconsistent historical protocol")
    return dict(optimizer_pinned=pinned, recorded_replay_runtime=archived,
                same_runtime=archived == [protocol["host"], protocol["runtime_sha256"]],
                same_replay_settings=all(boundary[k] == protocol[k] for k in ("encounter_replay", "seed_replay")),
                same_protocol=None if snapshot is None else snapshot == protocol)


def inspect_checkpoint(folder, version, protocol):
    marker, optimizer = folder/f"boundary-{version}.json", folder/f"opt-{version}.pt"
    raw = marker.read_bytes()
    marker_hash = sha256(raw).hexdigest()
    data = json.loads(raw)
    del raw
    found = check_pins(folder, data, version)
    optimizer_hash = sha(optimizer)
    metadata = check_metadata(data, optimizer_hash, protocol)
    state = inspect_state(folder, version, data)
    return dict(version=version, marker=marker_hash, optimizer=optimizer_hash, weights=data["weights"],
                present=found, cpu_restore=state, **metadata)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument("versions", nargs="+", type=int)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--require-complete", action="store_true", help="Fail if any previous file is absent")
    args = cli.parse_args()
    if (args.out.suffix != ".json" or args.out.exists() or args.out.resolve().is_relative_to(MAIN.parent)
            or args.out.resolve().is_relative_to(args.train.resolve()) or len(set(args.versions)) != len(args.versions)):
        cli.error("Use distinct versions and a new private report outside training")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol = read(args.train/"protocol.json")
    if protocol["schema"] != 13:
        cli.error("Expected Schema 13")
    records = [inspect_checkpoint(args.train, v, protocol) for v in args.versions]
    encoded = json.dumps(dict(protocol=sha(args.train/"protocol.json"), records=records), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(encoded+"\n")
    if args.require_complete and any(not r["present"]["previous"] for r in records):
        cli.error("A required previous weight file is absent")
