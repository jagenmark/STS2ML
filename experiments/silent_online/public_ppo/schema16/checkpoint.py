"""Exclusive, offline S16 scratch publications after training has advanced.

This format cannot be mistaken for an S15 checkpoint or the zero-only
migration archive. A new receipt commits the raw weights, both EMAs, Hybrid
state, auxiliary controller, RNGs, streams, bank and original protocol bytes.
The caller owns storage, device selection and any future launcher gates.
"""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import torch

from . import forest, migration as m, model, native, public_codec, streams

if "." in __package__:
    from ..schema15 import normuon, overlap_collect as oc
    from ..schema15.live import scratch_protocol
else:
    from schema15 import normuon, overlap_collect as oc
    from schema15.live import scratch_protocol

runner = m.runner
VERSION = "schema16.trained-scratch.v1"
LATEST = "latest.s16.json"
HOST = "6968e390ce9878f4a6ef9a7d7990f6b2687126f0057a2b45be4f1644c2994f57"


@dataclass(frozen=True)
class Runtime:
    library: native.Library
    bundle: Path

    def identity(self):
        path = self.library.verify()
        host = m._offline(self.bundle)
        if not host.is_dir() or runner.bundle.seq.fingerprint(host) != HOST:
            raise ValueError("Unverified S16 public reward host")
        runtime = dict(
            host=HOST, native=runner.digest(path), abi=native.ABI, encoder=forest.encoder_digest()
        )
        codec = public_codec.configured()
        if codec is not None:
            runtime["public_codec"] = runner.digest(codec.verify())
        return runtime


def _clock(learner, version):
    rate = learner.rate_for_update(version)
    return dict(
        version=version, policy_updates=version, warmups=0,
        optimizer_steps=learner.optimizer_steps_at(version, runner.ROWS),
        lr=rate, normuon_lr=rate, aux_ramp=min(1, version / 64),
    )


def clocks(learner, source):
    """Adam's two new slots start at zero. All inherited steps stay cumulative."""
    settings = m._geometry(source, source.pin)
    old = source["clock"]
    origin = old["version"]
    state = learner.controller.state_dict()
    version = state["completed"]
    if (
        not isinstance(learner, m.ScratchLearner) or not isinstance(learner.model, model.PackedModel)
        or type(version) is not int or version <= origin or learner.version != version
        or learner.kickstart or learner.warmed or learner.kind != "normuon"
        or learner.temperature != 1.0 or learner.anchor is not None
        or getattr(learner, "fading", None) is not None
        or learner.shuffle_chunk != 8
        or learner.effective_rows != settings["effective_rows"]
        or learner.practice_lanes != settings["practice_lanes"]
        or source["scratch"] != runner.scratch_geometry(learner, origin, learner.practice_lanes)
        or old != _clock(learner, origin)
        or state["controller"]["microbatches"] * m.MICRO != version * 2 * runner.ROWS
    ):
        raise ValueError("Invalid S16 scratch clock, geometry or source")
    clock = _clock(learner, version)
    steps = clock["optimizer_steps"]
    offset = old["optimizer_steps"]
    delta = steps - offset
    opt = learner.optimizer
    if type(opt) is not normuon.Hybrid or len(opt.param_groups) != 2 or delta <= 0:
        raise ValueError("Expected the S16 Hybrid optimizer")
    adam, hidden = opt.param_groups
    expected_adam, expected_hidden = normuon.partition(learner.model)
    if (
        opt.adam.param_groups[0] is not adam or opt.adam.state is not opt.state
        or list(map(id, adam["params"])) != list(map(id, expected_adam))
        or list(map(id, hidden["params"])) != list(map(id, expected_hidden))
        or hidden["splits"] != list(expected_hidden.values())
        or any(g["lr"] != clock["lr"] for g in (adam, hidden))
        or set(adam) != {*opt.adam.defaults, "params"}
        or any(adam[k] != v for k, v in opt.adam.defaults.items() if k != "lr")
        or set(hidden) != {"params", "splits", "lr", "beta", "lr_scale", "rms_matched"}
        or adam.get("eps") != 1e-5 or adam.get("betas") != (0.9, 0.999)
        or adam.get("weight_decay") != 0
        or any(adam.get(k) for k in ("amsgrad", "maximize", "differentiable", "capturable"))
        or hidden.get("beta") != 0.8 or hidden.get("rms_matched") is not True
        or hidden.get("lr_scale") != learner.LR / 5e-5
        or not set(model.MODEL_NEW) <= m._names(learner)[0].keys()
    ):
        raise ValueError("Invalid S16 optimizer settings or partition")
    m._check_slots(learner, steps, adapter_steps=delta)
    for group, key in ((adam, "exp_avg_sq"), (hidden, "variance")):
        for p in group["params"]:
            slot = opt.state[p]
            if (
                (key == "variance" and type(slot["step"]) is not int)
                or (key == "exp_avg_sq" and slot["step"].dtype != torch.float32)
                or (slot[key] < 0).any()
            ):
                raise ValueError("Invalid optimizer clock or negative second moment")
    return dict(clock, adapter_origin=offset, adapter_steps=delta)


class _VerifiedSource(dict):
    def __init__(self, receipt, pin):
        if not isinstance(receipt, bytes) or hashlib.sha256(receipt).hexdigest() != pin:
            raise ValueError("S16 publication origin changed")
        super().__init__(json.loads(receipt)["contract"])
        self.pin = pin
        m._geometry(self, pin)


def _hex(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate_lane(base, lane, version, vocab_hash, private, private_hash, practice_lanes):
    from schema14_env import _snapshot_version
    from schema14_private import restore
    import schema14_curriculum as curriculum
    import schema14_gap as gap
    import schema14_practice as practice
    from schema14_selection import SELECTOR

    if (
        base["last_version"] not in (version - 1, version - 2)
        or base["vocab_hash"] != vocab_hash or base["private_hash"] != private_hash
        or ("practice" in base) != bool(practice_lanes) or "source_menu" in base
    ):
        raise ValueError("Stale behavior, vocabulary or curriculum")
    active = base["active"]
    start, visit = base["event_start"], base["event_visit"]
    if (
        type(start) is not int or not 0 <= start <= base["last_version"] + 2
        or (visit is not None and (
            type(visit) is not list or len(visit) != 4 or type(visit[3]) is not str
            or any(type(n) is not int or n < 0 for n in visit[:3])
        ))
    ):
        raise ValueError("Invalid S16 collector event schedule")
    expected_seed = f"S14_TRAIN_{141 + lane}_{lane}_{base['trajectory']}"
    if active is not None:
        if set(active) != {"private", "env", "menu"} or not _hex(active["menu"]):
            raise ValueError("Missing or invalid active boundary")
        restore(active["private"], lane=lane, trajectory=base["trajectory"], vocab=private)
        snapshot = active["env"]
        _snapshot_version(snapshot)
        if (
            not _hex(snapshot["digest"]) or len(snapshot["choices"]) != base["step"]
            or any(not _hex(h) or type(i) is not int or i < 0 for h, i in snapshot["choices"])
        ):
            raise ValueError("Invalid lane command transcript")
    if not practice_lanes:
        if active is not None and snapshot["seed"] != expected_seed:
            raise ValueError("Unexpected fresh-game seed")
        return
    p = base["practice"]
    reserved = lane in curriculum.LANES
    entry = p["active"]
    if (
        p.get("bank") != curriculum.VERSION or p.get("rule") != practice.RULE
        or p.get("openings") != practice.OPENINGS or p.get("selector") != SELECTOR
        or ("gap" in p) != reserved or ("history" in p) != reserved or p["queue"]
        or (entry is not None and (not reserved or active is None or entry["seed"] != active["env"]["seed"]))
    ):
        raise ValueError("Unverified S16 practice stream or solver marker")
    if reserved:
        g = p["gap"]
        if (
            set(g) != {"version", "debt", "targeted", "seed"}
            or g["version"] != gap.current_version()
            or type(g["targeted"]) is not bool
            or (g["targeted"] and not gap._valid_target(entry, g["version"]))
            or (g["seed"] is not None and (
                not gap.training(g["seed"]) or entry is not None or p["fresh"] is not None
                or active is None or active["env"]["seed"] != g["seed"]
            ))
        ):
            raise ValueError("Incompatible S16 solver stream")
        if gap.restore_debt(g["version"], g["debt"]) != g["debt"]:
            raise ValueError("Unexpected change to S16 solver debt")
        if g["seed"] is not None:
            expected_seed = g["seed"]
    if entry is None and active is not None and snapshot["seed"] != expected_seed:
        raise ValueError("Fresh and seed replay identities disagree")


def _validate_bank(state, private):
    """Unpack every retained ticket, including entries not selected by Bank.remember."""
    from schema14_bank import CAPACITY, MAX_USES, category, unpack
    from schema14_curriculum import valid_shell
    from schema14_gap import training
    from schema14_private import restore

    def opening(payload):
        entry, save = unpack(payload)
        seed, group = entry["seed"], entry["group"]
        if (
            not _hex(entry["digest"]) or not training(seed)
            or len(group) != 5 or group[0] not in (1, 2, 3)
            or group[1] not in ("Monster", "Elite", "Boss")
            or entry["boss"] is not (group[1] == "Boss")
            or (group[2] not in (1, 2) if entry["boss"] and group[0] == 3 else group[2] != 0)
            or not entry["prefix"] or (save is None and category(entry) != 3)
        ):
            raise ValueError("Invalid S16 bank opening")
        _, _, _, lane, trajectory = seed.split("_")
        restore(entry["private"], lane=int(lane), trajectory=int(trajectory), vocab=private)
        if save is not None:
            if (
                save.seed != seed or save.command != entry["prefix"][-1]
                or type(save.position) is not int or save.position + 1 != len(entry["prefix"])
            ):
                raise ValueError("S16 opening and saved map disagree")
            data = json.loads(save.text)
            player, = data["players"]
            if (
                data["schema_version"] != 22 or data["ascension"] != 10
                or data["rng"]["seed"] != seed or data["current_act_index"] != group[0] - 1
                or player["character_id"] != "CHARACTER.SILENT"
                or [r[0] for r in save.relics] != [r["id"] for r in player.get("relics", [])]
            ):
                raise ValueError("Wrong S16 saved map identity")
        return entry, save

    replayed = state["replayed"]
    if (
        len(replayed) > 512 or len(set(replayed)) != len(replayed)
        or not all(training(seed) for seed in replayed)
    ):
        raise ValueError("Invalid S16 bank replay history")
    counts = [0] * len(CAPACITY)
    for key, row in state["entries"]:
        entry, _ = opening(row["payload"])
        kind = category(entry)
        counts[kind] += 1
        if (
            entry["digest"] != key or entry["seed"] != row["seed"] or entry["group"] != row["group"]
            or type(row["kind"]) is not int or row["kind"] != kind
            or type(row["uses"]) is not int or not 0 <= row["uses"] < MAX_USES[kind]
            or type(row["born"]) is not int or not 0 <= state["generation"] - row["born"] < 128
            or counts[kind] > CAPACITY[kind]
        ):
            raise ValueError("Invalid S16 bank ticket or use count")
    for group, payload in state["shells"]:
        entry, save = opening(payload)
        if group != entry["group"][:3] or group[2] == 2 or not valid_shell(save):
            raise ValueError("Invalid S16 curriculum map shell")


def _cursor(learner, payload, *, migrated=False):
    """Validate all lane envelopes and the entire bank under the pinned protocol."""
    import schema14_gap as gap

    meta = payload["contract"]
    version = meta["clock"]["version"]
    lanes = learner.practice_lanes
    settings = runner.scratch_geometry(learner, version, lanes)
    if meta["scratch"] != settings:
        raise ValueError("S16 scratch protocol geometry changed")
    protocols = payload["protocols"]
    if not set(protocols) <= set(m._PROTOCOLS) or "protocol.json" not in protocols:
        raise ValueError("Invalid S16 protocol files")
    initial = json.loads(protocols["protocol.json"])
    if initial not in (scratch_protocol(learner.effective_rows, x) for x in {0, lanes}):
        raise ValueError("Wrong initial scratch protocol")
    if "protocol-practice.json" in protocols and (
        lanes != 6 or json.loads(protocols["protocol-practice.json"])
        != scratch_protocol(learner.effective_rows, lanes)
    ):
        raise ValueError("Wrong practice protocol")
    raw = json.loads(payload["streams"])
    count = 0 if migrated and version == 0 else 24
    if set(raw) != {str(i) for i in range(count)}:
        raise ValueError("Wrong number of S16 streams")
    outer = {i: raw[str(i)] for i in range(count)}
    decode = streams.legacy if migrated else streams.unwrap
    bases = {i: decode(s, i) for i, s in outer.items()}
    if bases and len({s["last_version"] for s in bases.values()}) != 1:
        raise ValueError("Mixed S16 behavior versions")
    vocab_hash = streams.digest(dict(oc.vocabulary()[0]))
    private = tuple(oc.build_private_vocab(oc._COMBAT_RUNTIME, combat_v2=True))
    private_hash = streams.digest(private)
    for i, base in bases.items():
        _validate_lane(base, i, version, vocab_hash, private, private_hash, lanes)
    state = json.loads(payload["bank"])
    if lanes and (not gap.enabled() or state.get("gap") != gap.current_version()):
        raise ValueError("Missing or stale solver bank marker")
    with tempfile.TemporaryDirectory(prefix="s16-verify-protocol-") as directory:
        for key, data in protocols.items():
            (Path(directory) / key).write_bytes(data)
        bank = runner.restore_scratch_bank(Path(directory), learner, meta, state, bases, version)
    if streams.digest(bank.checkpoint()) != streams.digest(state):
        raise ValueError("S16 bank changed during recovery")
    if lanes:
        _validate_bank(state, private)
    return bank, outer


def _metadata(learner, source, payload, runtime, lineage, *, execution=None):
    clock = clocks(learner, source)
    if (
        not isinstance(lineage, dict) or set(lineage) != {"migration", "parent", "version"}
        or not _hex(lineage["migration"]) or not _hex(lineage["parent"])
        or type(lineage["version"]) is not int
        or not source["clock"]["version"] <= lineage["version"] < clock["version"]
        or (lineage["version"] == source["clock"]["version"])
        != (lineage["parent"] == lineage["migration"])
    ):
        raise ValueError("Invalid S16 publication lineage")
    expected = {k for k in payload["raw"] if not k.startswith("aux_heads.")}
    for key in ("ema", "ema5m"):
        if set(payload[key]) != expected or any(
            t.shape != payload["raw"][k].shape or t.dtype != payload["raw"][k].dtype
            for k, t in payload[key].items()
        ):
            raise ValueError("Incomplete S16 EMA")
    torch.Generator(device="cpu").set_state(payload["rng"])
    return dict(
        schema=16, format=VERSION, shape=list(m.SHAPE), micro=m.MICRO, optimizer="normuon",
        manifest=m.contract(), execution=m.execution() if execution is None else execution, runtime=runtime.identity(),
        source=source.pin, clock=clock, lineage=lineage,
        scratch=runner.scratch_geometry(learner, clock["version"], learner.practice_lanes),
        hashes=m._hashes(payload),
        protocols={k: hashlib.sha256(v).hexdigest() for k, v in payload["protocols"].items()},
    )


def _directory(folder):
    folder = m._offline(folder)
    if not folder.is_dir() or (folder / "latest.json").exists():
        raise ValueError("Use a separate S16 checkpoint directory")
    return folder


def _name(version):
    if type(version) is not int or version < 1:
        raise ValueError("Invalid trained version")
    return f"trained-v{version}.s16.pt"


def _files(folder, version, expected_receipt):
    path = m._child(folder, _name(version))
    receipt = m._child(folder, path.with_suffix(".json").name)
    if not _hex(expected_receipt) or runner.digest(receipt) != expected_receipt:
        raise ValueError("Unpinned trained receipt")
    info = json.loads(receipt.read_bytes())
    if (
        info["contract"]["clock"]["version"] != version
        or info["bytes"] != path.stat().st_size or info["sha256"] != runner.digest(path)
    ):
        raise ValueError("Trained checkpoint digest or version changed")
    return path, info["contract"]


def _latest(folder, expected_receipt):
    path = m._child(folder, LATEST)
    pointer = json.loads(path.read_bytes())
    if (
        set(pointer) != {"version", "receipt"} or not _hex(expected_receipt)
        or pointer["receipt"] != expected_receipt
    ):
        raise ValueError("Unexpected S16 latest receipt")
    return pointer["version"]


@contextmanager
def _exclusive(folder):
    """Release on process exit even if an interrupted publisher cannot run finally."""
    if os.name == "nt":
        fd = os.open(
            folder / ".s16-publication",
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY,
        )
    else:
        import fcntl
        fd = os.open(folder, os.O_RDONLY)
    try:
        if os.name != "nt":
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _link_once(source, destination):
    """An orphan can only be reused when the regenerated bytes match exactly."""
    try:
        os.link(source, destination)
    except FileExistsError:
        if (
            destination.is_symlink() or not destination.is_file()
            or source.stat().st_size != destination.stat().st_size
            or runner.digest(source) != runner.digest(destination)
        ):
            raise


def publish(folder, restored, groups, runtime, *, expected_previous=None):
    """Write a new immutable pair, then switch the separate S16 pointer."""
    folder = _directory(folder)
    learner = restored.learner
    version = learner.version
    previous = restored.contract
    source = _VerifiedSource(restored.source_receipt, previous["source"])
    if (
        previous["format"] not in (VERSION, m.VERSION) or previous["manifest"] != m.contract()
        or previous["execution"] not in m.compatible_executions()
        or groups.bank.generation != version or set(groups.streams) != set(range(24))
        or isinstance(groups.bank, runner.FreshBank) != (learner.practice_lanes == 0)
    ):
        raise ValueError("Invalid S16 publication lineage, generation or streams")
    path = folder / _name(version)
    receipt = path.with_suffix(".json")
    pointer = folder / LATEST
    root = restored.receipt if previous["format"] == m.VERSION else previous["lineage"]["migration"]
    if pointer.exists() and restored.published and _latest(folder, restored.published) == version:
        raise FileExistsError(path)
    if expected_previous != restored.published or pointer.exists() != bool(expected_previous):
        raise ValueError("Unexpected S16 latest receipt")
    prior = None
    if expected_previous is None:
        if previous["format"] != m.VERSION:
            raise ValueError("A trained publication cannot start a second lineage")
        lineage = dict(migration=root, parent=root, version=source["clock"]["version"])
    else:
        v = _latest(folder, expected_previous)
        _, prior = _files(folder, v, expected_previous)
        if (
            v >= version or prior["format"] != VERSION or prior["source"] != previous["source"]
            or prior["execution"] not in m.compatible_executions() or prior["lineage"]["migration"] != root
            or prior["protocols"] != previous["protocols"]
        ):
            raise ValueError("S16 publication would fork or rewind the lineage")
        lineage = dict(migration=root, parent=expected_previous, version=v)
    with m._scratch(learner.practice_lanes):
        payload = dict(
            runner.components(learner, restored.ema),
            streams=json.dumps(groups.streams, allow_nan=False, separators=(",", ":")),
            bank=json.dumps(groups.bank.checkpoint(), allow_nan=False, separators=(",", ":")),
            rng=torch.get_rng_state(), source_receipt=restored.source_receipt,
            protocols=restored.protocols,
        )
        meta = _metadata(learner, source, payload, runtime, lineage)
        if meta["protocols"] != previous["protocols"] or (
            prior is not None and prior["runtime"] != meta["runtime"]
        ):
            raise ValueError("Updated protocol or runtime requires separate approval")
        payload["contract"] = meta
        _cursor(learner, payload)
    with _exclusive(folder), tempfile.TemporaryDirectory(dir=folder, prefix="s16-write-") as tmp:
        if pointer.exists() != bool(expected_previous) or (
            expected_previous and _latest(folder, expected_previous) != lineage["version"]
        ):
            raise ValueError("Concurrent change to S16 latest receipt")
        temporary = Path(tmp) / path.name
        pin = m._save(temporary, payload)
        record = Path(tmp) / LATEST
        with record.open("x", encoding="utf-8") as file:
            json.dump(dict(version=version, receipt=pin), file)
            file.flush()
            os.fsync(file.fileno())
        # Atomic, exclusive file creation. Never replace a checkpoint or receipt.
        _link_once(temporary, path)
        _link_once(temporary.with_suffix(".json"), receipt)
        _files(folder, version, pin)
        record.replace(pointer)
        restored.published = pin
    return path, pin


def _reconstruct(payload, geometry, device):
    packed = model.PackedModel(m.SHAPE, bf16=True).to(device)
    learner = m.ScratchLearner(packed, **geometry)
    learner.model.load_state_dict(payload["raw"], strict=True)
    learner.optimizer.load_state_dict(payload["optimizer"])
    learner.controller.load_state_dict(payload["controller"])
    if set(learner.ema5m) != set(payload["ema5m"]):
        raise ValueError("Incomplete S16 short EMA")
    if set(learner.ema5m) != set(payload["ema"]):
        raise ValueError("Incomplete S16 long EMA")
    # Migration creates both shadows with the very same parameter-name
    # objects. Keep that identity and order after reload too. torch.save
    # memoizes strings, so new key objects would change the bytes of an
    # otherwise identical retry after a crash before pointer publication.
    ema = {k: payload["ema"][k].to(device, copy=True) for k in learner.ema5m}
    for key, dst in learner.ema5m.items():
        dst.copy_(payload["ema5m"][key])
    return learner, ema


def materialize(restored, *, device):
    """Make an independent learner from a verified CPU migration on the caller's device.

    Construct the model before binding optimizer parameters. Inherited slots
    and both EMAs follow the model, while Adam's scalar clocks stay on CPU.
    No streams are consumed and this does not install a global RNG state.
    """
    meta = restored.contract
    source = _VerifiedSource(restored.source_receipt, meta["source"])
    geometry = m._geometry(source, source.pin)
    payload = dict(
        runner.components(restored.learner, restored.ema),
        streams=restored.streams, bank=restored.bank, rng=restored.rng,
    )
    if (
        meta["format"] != m.VERSION or meta["execution"] not in m.compatible_executions()
        or meta["manifest"] != m.contract() or meta["clock"] != source["clock"]
        or not _hex(restored.receipt) or restored.published is not None
        or {k: hashlib.sha256(v).hexdigest() for k, v in restored.protocols.items()} != meta["protocols"]
        or m._hashes(payload) != meta["hashes"]
    ):
        raise ValueError("Expected an unchanged S16 step-zero migration")
    # Optimizer.load_state_dict can reuse tensors when the source and target
    # devices match. Never allow a later update to modify the verified copy.
    with m._scratch(geometry["practice_lanes"]):
        payload["optimizer"] = deepcopy(payload["optimizer"])
        payload["controller"] = deepcopy(payload["controller"])
        learner, ema = _reconstruct(payload, geometry, device)
        m._check_slots(learner, meta["clock"]["optimizer_steps"])
        if m._hashes(dict(payload, **runner.components(learner, ema))) != meta["hashes"]:
            raise ValueError("Device handoff changed an S16 component")
    return replace(
        restored, learner=learner, ema=ema, rng=restored.rng.clone(),
        contract=deepcopy(meta), protocols=dict(restored.protocols),
    )


def restore(folder, runtime, *, expected_receipt, device="cpu"):
    """Read the pinned latest publication without changing global RNG or environment."""
    folder = _directory(folder)
    version = _latest(folder, expected_receipt)
    path, meta = _files(folder, version, expected_receipt)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        set(payload) != {*m._COMPONENTS, "contract", "source_receipt", "protocols"}
        or meta != payload["contract"] or meta["format"] != VERSION
        or meta["execution"] not in m.compatible_executions() or meta["manifest"] != m.contract()
        or m._hashes(payload) != meta["hashes"]
    ):
        raise ValueError("Trained S16 archive or component hash changed")
    source = _VerifiedSource(payload["source_receipt"], meta["source"])
    geometry = m._geometry(source, source.pin)
    with m._scratch(geometry["practice_lanes"]):
        learner, ema = _reconstruct(payload, geometry, device)
        reconstructed = dict(payload, **runner.components(learner, ema))
        checks = _metadata(learner, source, reconstructed, runtime, meta["lineage"], execution=meta["execution"])
        if streams.digest(checks) != streams.digest(meta):
            raise ValueError("Trained S16 restore changed a component or its contract")
        _cursor(learner, payload)
    if _latest(folder, expected_receipt) != version or _files(folder, version, expected_receipt)[1] != meta:
        raise ValueError("Publication changed during S16 recovery")
    return m.Restored(
        learner, ema, payload["rng"], payload["streams"], payload["bank"], meta,
        payload["source_receipt"], payload["protocols"], expected_receipt, expected_receipt,
    )


def reopen(restored):
    """Revalidate the original curriculum and complete lane set before handoff."""
    meta = restored.contract
    migrated = meta["format"] == m.VERSION
    if migrated:
        source = _VerifiedSource(restored.source_receipt, meta["source"])
        if source["clock"] != meta["clock"]:
            raise ValueError("S16 migration clock changed")
        meta = dict(meta, scratch=source["scratch"])
    payload = dict(
        contract=meta, bank=restored.bank, streams=restored.streams, protocols=restored.protocols
    )
    if (
        meta["format"] not in (m.VERSION, VERSION) or meta["execution"] not in m.compatible_executions()
        or meta["manifest"] != m.contract() or meta["clock"]["version"] != restored.learner.version
        or hashlib.sha256(restored.source_receipt).hexdigest() != meta["source"]
        or any(runner.state_fingerprint(payload[k]) != meta["hashes"][k] for k in ("streams", "bank"))
        or {k: hashlib.sha256(v).hexdigest() for k, v in restored.protocols.items()} != meta["protocols"]
    ):
        raise ValueError("Modified S16 cursor")
    with m._scratch(restored.learner.practice_lanes):
        return _cursor(restored.learner, payload, migrated=migrated)


def cursors(restored):
    """Supply torch-free per-worker inputs from a step-zero or trained archive."""
    bank, lanes = reopen(restored)
    migrated = restored.contract["format"] == m.VERSION
    return bank, {
        i: streams.Cursor.verified(bank.generation, i, migrated, data)
        for i, data in lanes.items()
    }


def install_rng(restored):
    """Explicit continuation boundary. Verification alone never installs RNG state."""
    if runner.state_fingerprint(restored.rng) != restored.contract["hashes"]["rng"]:
        raise ValueError("Modified S16 RNG")
    torch.set_rng_state(restored.rng)
