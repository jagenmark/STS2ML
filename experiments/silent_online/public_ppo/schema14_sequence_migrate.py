"""ARCH-15 private CPU rehearsal only. Never publish or rewrite a source checkpoint."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile

import torch

from schema14_collect import _digest
from schema14_macro import vocabulary as baseline
from schema14_main import (MODE_DLL, MODE_MANIFEST, SEQUENCE_MANIFEST, OUT,
                           PHASE_THREE_POLISH, checkpoint_plan, configure_stage)
from schema14_sequence_bundle import SIGNATURE
from schema14_mode_migrate import identity, verify
from schema14_pipeline import Pipeline, Plan, Shape, _factory
from schema14_sequencing import vocabulary
from schema14_training import _vocab_digest
from schema14_value import value_spec


KEY = "actor.trunk.feature.weight"


def _extend(training, contract, new_size, *, aux234=False):
    """Copy the five growing tensors. All other state is borrowed read-only."""
    vocab = contract["vocab"]
    with torch.device("meta"):
        learner = _factory(vocab, len(contract["private_vocab"]), Shape(),
                           mode_emb=True, hl_gauss=True)
        if aux234:
            from schema14_aux_heads import AuxHeads
            learner.aux_heads = AuxHeads(learner.actor.trunk.width)
        parameters = dict(learner.named_parameters())

    def pad(tensor):
        return torch.cat((tensor, tensor.new_zeros(new_size - len(vocab), tensor.shape[1])))

    result = dict(training)
    for branch in ("raw", "ema", "behavior"):
        expected = parameters
        key = KEY
        if branch == "behavior":
            expected = {name.removeprefix("actor."): p for name, p in parameters.items()
                        if name.startswith("actor.")}
            key = KEY.removeprefix("actor.")
        data = training[branch]
        if (list(data) != list(expected) or any(
                data[name].shape != p.shape or data[name].dtype != p.dtype
                or not torch.isfinite(data[name]).all() for name, p in expected.items())):
            raise ValueError(f"Unexpected {branch} parameters")
        result[branch] = dict(data)
        result[branch][key] = pad(data[key])

    opt = training["optimizer"]
    group, = opt["param_groups"]
    moments = dict(opt["state"])
    index = list(parameters).index(KEY)
    if (group["params"] != list(range(len(parameters))) or group.get("amsgrad")
            or "param_names" in group or moments.keys() != set(group["params"])):
        raise ValueError("Invalid Adam layout")
    for i, p in enumerate(parameters.values()):
        entry = moments[i]
        if (set(entry) != {"step", "exp_avg", "exp_avg_sq"} or entry["step"].ndim != 0
                or not 0 < entry["step"].item() <= training["optimizer_steps"]
                or not float(entry["step"].item()).is_integer()
                or any(entry[k].shape != p.shape or entry[k].dtype != p.dtype
                       or not torch.isfinite(entry[k]).all() for k in ("exp_avg", "exp_avg_sq"))
                or (entry["exp_avg_sq"] < 0).any()):
            raise ValueError(f"Invalid Adam state {i}")
    old = moments[index]
    moments[index] = dict(old, exp_avg=pad(old["exp_avg"]), exp_avg_sq=pad(old["exp_avg_sq"]))
    result["optimizer"] = dict(opt, state=moments)
    return result


def _streams(training, contract, manifest, vocab, *, source_menu="arch14"):
    before, after = _digest(contract["vocab"]), _digest(vocab)
    private = _digest(contract["private_vocab"])
    streams = {}
    if set(training["streams"]) != set(range(contract["lanes"])):
        raise ValueError("Incomplete lanes")
    for lane, data in training["streams"].items():
        row = dict(data)
        if (row.pop("sha256") != _digest(row) or row["manifest"] != training["manifest"]
                or row["vocab_hash"] != before or row["private_hash"] != private
                or row["lane"] != lane or row["seed"] != contract["seed"] + lane
                or row["last_version"] != training["version"] - 2 or "source_menu" in row
                or not row["capture_private"] or "practice" not in row):
            raise ValueError(f"Unexpected source stream {lane}")
        # First restore must verify the old public menu before adding any terms.
        # Never change an environment prefix, practice ticket or private record.
        row.update(manifest=manifest, vocab_hash=after)
        if row["active"] is not None:
            row["source_menu"] = source_menu
        streams[lane] = dict(row, sha256=_digest(row))
    return streams


def change(state):
    c, t = state["contract"], state["training"]
    old, info = baseline()
    if (identity(c) != MODE_MANIFEST or t["manifest"] != MODE_MANIFEST
            or t["version"] <= PHASE_THREE_POLISH or t["stage"] != 2 or t["value_head"] != value_spec()
            or t["plan"] != asdict(checkpoint_plan(Plan(**c["plan"]), MODE_MANIFEST, t["version"]))
            or c["runtime"]["public"] != info or c["vocab"] != old or t["vocab"] != old
            or t["vocab_digest"] != _vocab_digest(MODE_MANIFEST, old)
            or hashlib.sha256(MODE_DLL.read_bytes()).hexdigest() != c["dll"]):
        raise ValueError("Expected complete post-polish ARCH-14 source")
    new, meta = vocabulary()
    if not old.items() <= new.items() or len(new) != len(old) + 32:
        raise ValueError("Existing vocabulary changed")
    # Keep the hashed launch plan and the effective post-polish plan distinct.
    target = dict(c, vocab=new, runtime=dict(c["runtime"], public=meta, sequence_bundle=SIGNATURE))
    manifest = identity(target)
    if manifest != SEQUENCE_MANIFEST:
        raise ValueError("Unexpected sequencing contract")
    result = _extend(t, c, len(new))
    result.update(manifest=manifest, vocab=new, vocab_digest=_vocab_digest(manifest, new),
                  streams=_streams(t, c, manifest, new))
    return dict(contract=target, training=result)


def reload(path, state):
    c, t = state["contract"], state["training"]
    pipeline = Pipeline(c["lanes"], dll=MODE_DLL, vocab=c["vocab"], seed=c["seed"],
                        private_vocab=c["private_vocab"], capture_private=True,
                        plan=Plan(**c["plan"]), runtime_id=c["runtime"], remote=True,
                        mode_emb=True, hl_gauss=True, resume=path)
    configure_stage(pipeline.run)
    verify(t, pipeline.run.checkpoint())
    return pipeline


def migrate(source, destination):
    source, destination = source.resolve(strict=True), destination.resolve()
    if any(OUT.resolve() in path.parents for path in (source, destination)):
        raise ValueError("Use a private source copy and destination outside main")
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
    if source.stem != f"v{state['training']['version']}":
        raise ValueError("Source filename/version mismatch")
    converted = change(state)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        path = Path(folder) / "candidate.pt"
        torch.save(converted, path)
        reload(path, converted)
        destination.hardlink_to(path)
    t = converted["training"]
    return dict(version=t["version"], steps=t["optimizer_steps"], lanes=len(t["streams"]),
                manifest=t["manifest"], terms=len(t["vocab"]), moments=len(t["optimizer"]["state"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(migrate(args.source, args.destination)))
