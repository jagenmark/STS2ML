"""Replayable CPU step-zero gate for a converted copy and a public decision slice.

The two models use the same path for each comparison. Reference, packed and
ABI 1 reductions need not round the same way as one another. Only S15 vs S16
on the *same* path is an equality claim.
"""

import hashlib
import json

import numpy as np
import torch

from . import inference, migration, model, offline

VERSION = "schema16.offline-parity.v1"


def _original(folder, receipt, version):
    folder = migration._offline(folder)
    path = migration._child(folder, f"v{version}.pt")
    raw = migration._child(folder, f"v{version}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt:
        raise ValueError("S15 comparison receipt differs from the migration source")
    info = json.loads(raw)
    if path.stat().st_size != info["bytes"] or migration.runner.digest(path) != info["sha256"]:
        raise ValueError("S15 comparison archive differs")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    contract = info["contract"]
    if checkpoint["contract"] != contract or contract["clock"]["version"] != version:
        raise ValueError("S15 comparison contract differs")
    for key in ("raw", "ema", "ema5m"):
        if migration.runner.state_fingerprint(checkpoint[key]) != contract["hashes"][key]:
            raise ValueError(f"S15 comparison track differs for {key}")
    return checkpoint


def _equal(left, right, name, legal=None):
    if left.dtype != right.dtype or not torch.equal(left, right):
        raise ValueError(f"Different {name} at migration step zero")
    if not torch.isfinite(left if legal is None else left[legal]).all():
        raise ValueError(f"Nonfinite {name} at migration step zero")


def _policies(left, right, label, legal=None):
    for field in ("logits", "probabilities", "features", "context"):
        _equal(
            getattr(left, field),
            getattr(right, field),
            label + "." + field,
            legal if field == "logits" else None,
        )


def _values(left, right, label):
    for field, a, b in zip(("value", "continuation"), left, right, strict=True):
        _equal(a, b, label + "." + field)


@torch.no_grad()
def step_zero(restored, source, decisions, *, native=False, private=None, auxiliary=None):
    """Compare raw and both EMA tracks, returning a public, JSON-safe report.

    Supply a bounded batch of verified public decisions. Optional S15 critic
    and probe fixtures are passed only to their original consumers. Nothing
    is written, started or installed. A requested native check must run.
    """
    sample = tuple(d.validate() for d in decisions)
    if not sample or type(native) is not bool:
        raise ValueError("Expected public decisions and an explicit native flag")
    meta = restored.contract
    if (
        meta["format"] != migration.VERSION
        or meta["manifest"] != offline.contract()
        or meta["execution"] != migration.execution()
    ):
        raise ValueError("Outdated migration contract")
    original = _original(source, meta["source"], meta["clock"]["version"])
    if original["contract"]["clock"] != meta["clock"]:
        raise ValueError("Migration clock changed")
    actual = dict(
        raw=restored.learner.model.state_dict(), ema=restored.ema, ema5m=restored.learner.ema5m
    )
    bases = [d.base for d in sample]
    options = dict(private=private, aux=auxiliary)
    before = model.staging.collate(bases, **options)
    after = model.collate(sample, **options)
    for field in ("legal", "refs", "mode", "event_bias"):
        _equal(getattr(before.public, field), getattr(after.public, field), "packed." + field)
    with torch.device("meta"):
        old = model.packed.PackedSchema15Model(migration.SHAPE, bf16=True)
        new = model.PackedModel(migration.SHAPE, bf16=True)
    for track, state in actual.items():
        if migration.runner.state_fingerprint(state) != meta["hashes"][track]:
            raise ValueError(f"Modified S16 track {track}")
        baseline_hash = original["contract"]["hashes"][track]
        if migration.runner.state_fingerprint(migration._base_only(state)) != baseline_hash:
            raise ValueError(f"Modified inherited weights for {track}")
        if track == "ema":
            # S15 explicitly excludes auxiliary probes from both EMA tracks.
            del old.aux_heads, new.aux_heads
        old.load_state_dict(original[track], strict=True, assign=True)
        new.load_state_dict(state, strict=True, assign=True)
        a, x = model.reference.Model.forward(old, bases, private=private)
        b, y = model.reference.Model.forward(new, sample, private=private)
        for i, (p, q) in enumerate(zip(a, b, strict=True)):
            _policies(p, q, f"{track}.reference.{i}")
        _values(x, y, track + ".reference")
        a, x = old(before)
        b, y = new(after)
        _policies(a, b, track + ".packed", before.public.legal)
        _values(x, y, track + ".packed")
        if track == "raw" and auxiliary is not None:
            scale = torch.ones(6)
            probes = zip(
                old.auxiliary(a, before, scale), new.auxiliary(b, after, scale), strict=True
            )
            for i, (p, q) in enumerate(probes):
                _equal(p, q, f"raw.probe.{i}")
        blob = inference.export.export_actor(old.actor, bf16=True)
        if inference.export_zero(new.actor) != blob:
            raise ValueError(f"ABI 1 weights differ for {track}")
        if native:
            left = inference.native_actor.NativeActor(blob).predict(bases)
            right = inference.Frozen(new.actor, native=True).predict(sample)
            for field in ("legal", "logits", "probabilities"):
                if not np.array_equal(getattr(left, field), getattr(right, field)):
                    raise ValueError(f"ABI 1 prediction differs for {track}.{field}")
    public = hashlib.sha256("".join(offline.fingerprint(d) for d in sample).encode()).hexdigest()
    return dict(
        version=VERSION,
        manifest=meta["manifest"],
        source=meta["source"],
        clock=meta["clock"]["version"],
        public=public,
        tracks=list(actual),
        macro=sum(d.macro for d in sample),
        combat=sum(not d.macro for d in sample),
        legal=sum(len(d.base.menu) for d in sample),
        native=native,
        abi_bytes=True,
        reference=True,
        packed=True,
        private_critic=private is not None,
        probes=auxiliary is not None,
    )
