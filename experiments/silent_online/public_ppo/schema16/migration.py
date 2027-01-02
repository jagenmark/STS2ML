"""An explicit, offline-only bridge from a *verified copy* of a scratch publication.

The published S15 receipt must be pinned by the caller. S15's own restore
validates all compatibility, integrity, cursor and curriculum rules first.
The new format is deliberately not a checkpoint accepted by either live runner.
"""

from contextlib import contextmanager
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from . import model
from .base import manifest
from .observation import contract

if "." in __package__:
    from ..schema15 import overlap_runner as runner
    from ..schema15.native_actor import DLL
    from ..schema15.packed_learner import ScratchLearner
else:
    from schema15 import overlap_runner as runner
    from schema15.native_actor import DLL
    from schema15.packed_learner import ScratchLearner

VERSION = "schema16.offline-scratch-migration.v2"
SHAPE = (4, 256, 768)
MICRO = 512
_COMPONENTS = ("raw", "ema", "ema5m", "optimizer", "controller", "rng", "streams", "bank")
_PROTOCOLS = ("protocol.json", "protocol-practice.json")


def execution():
    here = Path(__file__).parent
    files = [p for p in here.iterdir() if p.suffix in (".py", ".cpp", ".h", ".json")
             and not p.name.startswith("test_")]
    # S15's execution fingerprint predates several transport and practice
    # components. Bind those here without touching its compatibility policy.
    files.extend(manifest.HERE / name for name in (
        "memo_records.h", "mix.py", "stream_forest.py", "block_transfer.py",
        "packed_forest.py", "combat_projection.py", "row_cache.py", "bundle.py",
        "routes.py", "projection.py", "static_prior.py", "staging.py", "dispatch.py",
        "distill_collect.py", "gpu_benchmark.py",
    ))
    files.extend(manifest.HERE.parent / name for name in (
        "schema14_collect.py", "schema14_curriculum.py", "schema14_bank.py",
        "schema14_gap.py", "schema14_practice.py", "schema14_private.py", "schema14_save.py",
        "schema14_env.py", "schema14_sequence_lane.py", "schema14_aux_labels.py",
        "schema14_aux_wire.py", "schema14_credit.py", "schema14_human_pool.py",
        "schema14_selection.py", "schema14_event_probe.py", "schema14_actions.py",
        "schema14_workers.py", "schema14_calc.py", "schema14_public.py", "schema14_event_rules.py",
    ))
    return manifest.digest(
        dict(
            base=manifest.execution_fingerprint(),
            native=runner.digest(DLL),
            sources={
                (path.relative_to(here.parent) if path.parent == here else path.relative_to(manifest.HERE.parent)).as_posix():
                hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
                for path in files
            },
            training=runner.training_sources(),
        )
    )


# Prior execution hashes from behavior-preserving shallow-copy speedups in
# schema14_env.py / schema14_practice.py (PRs #26-#57) that remain checkpoint-compatible.
COMPATIBLE_EXECUTIONS = frozenset(
    {
        "297274607a0e14888bfb73103ada63bb6889c5b9eb994ca953fb5b0c16f6e218",
    }
)


def compatible_executions():
    """Return the current execution fingerprint plus verified behavior-preserving predecessors."""
    return COMPATIBLE_EXECUTIONS | {execution()}


def _offline(path):
    resolved = Path(path).resolve(strict=True)
    if resolved.is_relative_to(runner.bundle.ROOT.resolve()) or any(
        part.lower().startswith("public-ppo-schema") for part in resolved.parts
    ):
        raise ValueError("Offline copies outside artifact and live trees only")
    return resolved


def _child(folder, name):
    candidate = _offline(folder / name)
    if candidate.parent != folder or not candidate.is_file():
        raise ValueError("Unexpected checkpoint path")
    return candidate


@contextmanager
def _scratch(lanes):
    # The unmodified S15 Bank checks these when restoring solver markers.
    # This applies to this offline process only and is restored on exceptions.
    names = ("BANK", "HUMAN", "GAP", "GROUP_CACHE", "NATIVE_BF16")
    env = {"STS2_S14_" + k: os.environ.get("STS2_S14_" + k) for k in names}
    with torch.random.fork_rng(devices=[]):
        try:
            runner.configure_curriculum(lanes)
            yield
        finally:
            for k, v in env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def _geometry(c, pin):
    settings = c.get("scratch")
    clock = c.get("clock", {})
    version = clock.get("version")
    if not isinstance(settings, dict) or type(version) is not int or version < 0:
        raise ValueError("Missing or invalid scratch geometry")
    # Re-check compatibility at archive load too. An original receipt must
    # still be acceptable under the pinned S15 resume policy.
    executions = {
        manifest.execution_fingerprint()
    } | runner.COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS
    for boundary, old in (
        (3072, runner.PRE_SCRATCH02_EXECUTION),
        (4608, runner.PRE_SCRATCH03_EXECUTION),
        (6144, runner.PRE_SCRATCH04_EXECUTION),
        (7168, runner.PRE_SCRATCH05_EXECUTION),
    ):
        if version <= boundary:
            executions.add(old)
    if (
        c["schema"] != 15
        or c["format"] != 1
        or c["shape"] != list(SHAPE)
        or c["optimizer"] != "normuon"
        or c["kickstart"]
        or c["micro"] != MICRO
        or c.get("fading") is not None
        or not runner.compatible_sources(c, pin, True)
        or c.get("execution_fingerprint") not in executions
        or c.get("native") not in ({runner.digest(DLL)} | runner.COMPATIBLE_RESUME_NATIVE_DIGESTS)
        or c["manifest"] != manifest.manifest_hash()
        or c["bundle"] != runner.bundle.SIGNATURE
    ):
        raise ValueError("Only pinned S15 scratch geometry is supported")
    return dict(
        effective_rows=settings.get("initial_rows", settings["effective_rows"]),
        practice_lanes=settings["practice_lanes"],
    )


def _make(geometry, *, extended):
    factory = model.PackedModel if extended else model.packed.PackedSchema15Model
    learner = ScratchLearner(factory(SHAPE, bf16=True), **geometry)
    ema = {k: t.clone() for k, t in learner.ema5m.items()}
    return learner, ema


def _names(learner):
    names = {p: name for name, p in learner.model.named_parameters()}
    result = []
    for group, serialized in zip(
        learner.optimizer.param_groups, learner.optimizer.state_dict()["param_groups"], strict=True
    ):
        result.append(
            dict(zip((names[p] for p in group["params"]), serialized["params"], strict=True))
        )
    if set(result[0]) & set(result[1]) or set(result[0]) | set(result[1]) != set(names.values()):
        raise ValueError("Optimizer parameter coverage changed")
    return result


def _check_slots(learner, steps, *, adapter_steps=0):
    optimizer = learner.optimizer
    adapters = {p for name, p in learner.model.named_parameters() if name in model.MODEL_NEW}
    if not steps:
        if optimizer.state:
            raise ValueError("Unexpected optimizer history at initialization")
        return
    if set(optimizer.state) != set(learner.model.parameters()):
        raise ValueError("Missing or orphan optimizer history")
    for gi, group in enumerate(optimizer.param_groups):
        for i, p in enumerate(group["params"]):
            s = optimizer.state[p]
            if s["step"] != (adapter_steps if p in adapters else steps):
                raise ValueError("Optimizer parameter step differs")
            if gi == 0:
                shapes = dict(exp_avg=p.shape, exp_avg_sq=p.shape)
                if not isinstance(s["step"], torch.Tensor) or s["step"].ndim:
                    raise ValueError("Unexpected Adam step")
            else:
                split = group["splits"][i]
                rows, width = p.size(0) // split, p.size(1)
                shapes = dict(
                    momentum=p.shape,
                    variance=(split, rows, 1) if rows >= width else (split, 1, width),
                )
            if set(s) != {"step", *shapes} or any(
                s[k].shape != shape or s[k].dtype != p.dtype for k, shape in shapes.items()
            ):
                raise ValueError("Incompatible optimizer moment")


def _optimizer(src, dst, *, reverse=False):
    """Match parameters by full name. Inserting an actor module shifts critic
    and auxiliary Adam IDs, even though no old tensor changed.
    """
    left, right = _names(src), _names(dst)
    old = src.optimizer.state_dict()
    groups, state = [], {}
    parameters = dict(dst.model.named_parameters())
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        source, target = (b, a) if reverse else (a, b)
        if tuple(k for k in target if k not in model.MODEL_NEW) != tuple(source) or (
            set(target) - set(source) != (set(model.MODEL_NEW) if i == 0 else set())
        ):
            raise ValueError("Unexpected optimizer group reassignment")
        groups.append(dict(old["param_groups"][i], params=list(b.values())))
        if not old["state"]:
            continue
        for key, index in b.items():
            if key in a:
                state[index] = old["state"][a[key]]
            else:
                template = old["state"][next(iter(a.values()))]
                state[index] = dict(
                    step=torch.zeros_like(template["step"]),
                    exp_avg=torch.zeros_like(parameters[key]),
                    exp_avg_sq=torch.zeros_like(parameters[key]),
                )
    return dict(state=state, param_groups=groups)


def _extend(old, ema, geometry):
    new, shadow = _make(geometry, extended=True)
    model.lift(new.model, old.model.state_dict())
    with torch.no_grad():
        for dst, src in ((shadow, ema), (new.ema5m, old.ema5m)):
            if set(dst) - set(model.MODEL_NEW) != set(src):
                raise ValueError("EMA keys differ")
            for key, value in src.items():
                dst[key].copy_(value)
    new.optimizer.load_state_dict(_optimizer(old, new))
    new.controller.load_state_dict(old.controller.state_dict())
    return new, shadow


def _base_only(state):
    if not set(model.MODEL_NEW) <= state.keys() or any(
        torch.count_nonzero(state[k]) for k in model.MODEL_NEW
    ):
        raise ValueError("Adapter is not at migration step zero")
    return type(state)((k, v) for k, v in state.items() if k not in model.MODEL_NEW)


def _verify(new, ema, old, source):
    """Prove the inverse projection reconstructs every original component hash."""
    state = runner.components(new, ema)
    # Validate the original clock on the reconstructed S15 optimizer. The
    # new Adam parameters have independent bias correction from step zero.
    inherited = _optimizer(new, old, reverse=True)
    old.optimizer.load_state_dict(inherited)
    old.controller.load_state_dict(state["controller"])
    clock = runner.clocks(old, MICRO)
    if clock != source["clock"]:
        raise ValueError("Migrated clock differs")
    _check_slots(new, clock["optimizer_steps"])
    for name in model.MODEL_NEW:
        slots = new.optimizer.state.get(dict(new.model.named_parameters())[name], {})
        if any(torch.count_nonzero(v) for k, v in slots.items() if k != "step"):
            raise ValueError("Expected zero initial adapter moments")
    original = {k: _base_only(state[k]) for k in ("raw", "ema", "ema5m")}
    original.update(optimizer=inherited, controller=state["controller"])
    if {k: runner.state_fingerprint(v) for k, v in original.items()} != source["hashes"]:
        raise ValueError("An inherited S15 component changed")


def _hashes(payload):
    return {k: runner.state_fingerprint(payload[k]) for k in _COMPONENTS}


def _save(path, payload):
    receipt = path.with_suffix(".json")
    if path.exists() or receipt.exists():
        raise FileExistsError(path)
    with path.open("xb") as file:
        torch.save(payload, file)
        file.flush()
        os.fsync(file.fileno())
    record = dict(
        contract=payload["contract"], bytes=path.stat().st_size, sha256=runner.digest(path)
    )
    with receipt.open("x", encoding="utf-8") as file:
        json.dump(record, file, sort_keys=True, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())
    return runner.digest(receipt)


def convert(source, output, *, expected_receipt):
    """Read a pinned latest publication from an offline copy. Never update latest."""
    source = _offline(source)
    output = _offline(output)
    if (
        not source.is_dir()
        or not output.is_dir()
        or source.is_relative_to(output)
        or output.is_relative_to(source)
    ):
        raise ValueError("Use distinct non-overlapping source and output directories")
    latest = _child(source, "latest.json")
    pointer = json.loads(latest.read_bytes())
    version = pointer["version"]
    if type(version) is not int or version < 0:
        raise ValueError("Bad checkpoint version")
    path = _child(source, f"v{version}.pt")
    receipt = _child(source, f"v{version}.json")
    if not expected_receipt == pointer["receipt"] == runner.digest(receipt):
        raise ValueError("Unpinned source receipt")
    raw_receipt = receipt.read_bytes()
    info = json.loads(raw_receipt)
    c = info["contract"]
    if info["bytes"] != path.stat().st_size or info["sha256"] != runner.digest(path):
        raise ValueError("Invalid source checkpoint digest")
    geometry = _geometry(c, expected_receipt)
    if c["clock"]["version"] != version:
        raise ValueError("Source clock and publication disagree")
    protocols = {k: _child(source, k).read_bytes() for k in _PROTOCOLS if (source / k).is_file()}
    with _scratch(geometry["practice_lanes"]):
        old, ema = _make(geometry, extended=False)
        _, _, proof = runner.restore(source, SHAPE, MICRO, old, ema)
        if proof["clock"] != c["clock"] or proof["hashes"] != c["hashes"]:
            raise ValueError("Original S15 restore proof differs")
        _check_slots(old, c["clock"]["optimizer_steps"])
        original = torch.load(path, map_location="cpu", weights_only=True)
        if (
            set(original) != {*_COMPONENTS, "contract"}
            or original["contract"] != c
            or not torch.equal(original["rng"], torch.get_rng_state())
            or json.loads(latest.read_bytes()) != pointer
            or runner.digest(path) != info["sha256"]
            or runner.digest(receipt) != expected_receipt
            or protocols
            != {k: _child(source, k).read_bytes() for k in _PROTOCOLS if (source / k).is_file()}
        ):
            raise ValueError("Source changed during migration")
        opaque = {k: original[k] for k in ("rng", "streams", "bank")}
        del original
        new, shadow = _extend(old, ema, geometry)
        _verify(new, shadow, old, c)
        payload = dict(runner.components(new, shadow), **opaque)
        meta = dict(
            schema=16,
            format=VERSION,
            manifest=contract(),
            execution=execution(),
            clock=c["clock"],
            source=expected_receipt,
            hashes=_hashes(payload),
            protocols={k: hashlib.sha256(v).hexdigest() for k, v in protocols.items()},
        )
        payload.update(contract=meta, source_receipt=raw_receipt, protocols=protocols)
        destination = output / f"v{version}.s16.pt"
        digest = _save(destination, payload)
    return destination, digest


@dataclass
class Restored:
    learner: ScratchLearner
    ema: dict
    rng: torch.Tensor
    streams: str
    bank: str
    contract: dict
    source_receipt: bytes
    protocols: dict
    receipt: str
    published: str | None = None

    def actor(self, track):
        """Return an independent CPU actor for one explicit, verified track."""
        tracks = {
            "raw": self.learner.model.state_dict(),
            "ema": self.ema,
            "ema5m": self.learner.ema5m,
        }
        if track not in tracks:
            raise ValueError("Expected raw, ema or ema5m")
        source = tracks[track]
        if runner.state_fingerprint(source) != self.contract["hashes"][track]:
            raise ValueError("Selected weights differ from the verified archive")
        with torch.device("meta"):
            actor = model.Actor(SHAPE, bf16=True)
        actor.load_state_dict(
            {k[6:]: t.detach().to(device="cpu", copy=True)
             for k, t in source.items() if k.startswith("actor.")},
            strict=True, assign=True,
        )
        return actor.requires_grad_(False).eval()


def restore(path, *, expected_receipt):
    """Validate a migrated archive on CPU. Return RNG state without installing it."""
    path = _offline(path)
    receipt = _child(path.parent, path.with_suffix(".json").name)
    if runner.digest(receipt) != expected_receipt:
        raise ValueError("Invalid S16 receipt")
    info = json.loads(receipt.read_bytes())
    if runner.digest(path) != info["sha256"] or path.stat().st_size != info["bytes"]:
        raise ValueError("Invalid S16 archive digest")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    meta = payload["contract"]
    protocols = payload["protocols"]
    if (
        set(payload) != {*_COMPONENTS, "contract", "source_receipt", "protocols"}
        or meta != info["contract"]
        or meta["schema"] != 16
        or meta["format"] != VERSION
        or meta["manifest"] != contract()
        or meta["execution"] != execution()
        or hashlib.sha256(payload["source_receipt"]).hexdigest() != meta["source"]
        or not set(protocols) <= set(_PROTOCOLS)
        or {k: hashlib.sha256(v).hexdigest() for k, v in protocols.items()} != meta["protocols"]
        or _hashes(payload) != meta["hashes"]
    ):
        raise ValueError("S16 archive contract or component hash differs")
    c = json.loads(payload["source_receipt"])["contract"]
    geometry = _geometry(c, meta["source"])
    clock = c["clock"]
    if meta["clock"] != clock:
        raise ValueError("S16 source clock mismatch")
    with _scratch(geometry["practice_lanes"]):
        old, _ = _make(geometry, extended=False)
        new, ema = _make(geometry, extended=True)
        new.model.load_state_dict(payload["raw"], strict=True)
        new.optimizer.load_state_dict(payload["optimizer"])
        new.controller.load_state_dict(payload["controller"])
        for dst, src in ((ema, payload["ema"]), (new.ema5m, payload["ema5m"])):
            if set(dst) != set(src):
                raise ValueError("Missing EMA tensor")
            for name in dst:
                dst[name].copy_(src[name])
        restored = dict(payload, **runner.components(new, ema))
        if _hashes(restored) != meta["hashes"]:
            raise ValueError("Restored S16 components differ")
        _verify(new, ema, old, c)
        torch.Generator(device="cpu").set_state(payload["rng"])
        streams = {int(k): v for k, v in json.loads(payload["streams"]).items()}
        version = clock["version"]
        if set(streams) != set(range(24 if version else 0)) or any(
            data["lane"] != i for i, data in streams.items()
        ):
            raise ValueError("Missing or reordered streams")
        with tempfile.TemporaryDirectory(prefix="s16-protocol-") as folder:
            for key, data in protocols.items():
                (Path(folder) / key).write_bytes(data)
            runner.restore_scratch_bank(
                Path(folder), new, c, json.loads(payload["bank"]), streams, version
            )
    return Restored(
        new, ema, payload["rng"], payload["streams"], payload["bank"], meta,
        payload["source_receipt"], protocols, expected_receipt,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert or verify an offline CPU S16 archive")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser(
        "convert", help="use a verified S15 copy and a separate output directory"
    )
    create.add_argument("source", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument(
        "--receipt", required=True, help="trusted SHA-256 of the S15 vN.json receipt"
    )
    check = commands.add_parser("verify", help="reload an existing offline S16 archive on CPU")
    check.add_argument("archive", type=Path)
    check.add_argument(
        "--receipt", required=True, help="trusted SHA-256 of the S16 vN.s16.json receipt"
    )
    args = parser.parse_args(argv)
    if len(args.receipt) != 64 or set(args.receipt) - set("0123456789abcdef"):
        parser.error("Expected a lowercase SHA-256 receipt digest")
    if args.command == "convert":
        path, digest = convert(args.source, args.output, expected_receipt=args.receipt)
    else:
        path, digest = args.archive, args.receipt
    result = restore(path, expected_receipt=digest)
    print(
        json.dumps(
            dict(
                archive=str(path.resolve()),
                receipt=digest,
                format=VERSION,
                manifest=result.contract["manifest"],
                source=result.contract["source"],
                clock=result.contract["clock"],
            ),
            allow_nan=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
