"""Convert an offline ARCH-14 scalar copy to HL-Gauss. No publication or host."""
import argparse
from pathlib import Path
import tempfile
import os

import torch

from schema14_collect import _digest
from schema14_main import MODE_DLL, MODE_MANIFEST, OUT, configure_stage
from schema14_mode_migrate import identity, verify
from schema14_pipeline import Pipeline, Plan, Shape, _factory
from schema14_value import HEADS, LIFT_SIGMA, centers, value_spec


def lift(weight, bias):
    """Sample a Gaussian centered at the old scalar output, up to a shared logit."""
    c = centers()
    slopes = (c - c.mean()) / LIFT_SIGMA**2
    # Subtracting the same affine function from all bins reduces cancellation.
    return slopes[:, None] * weight, slopes * (bias - .5 * (c + c.mean()))


def convert(training, factory):
    """Return a new CPU training mapping. Unchanged tensors are borrowed read-only."""
    if "value_head" in training:
        raise ValueError("Expected a scalar source")
    with torch.device("meta"):
        old = dict(factory(hl_gauss=False).named_parameters())
        new = dict(factory(hl_gauss=True).named_parameters())
    replaced = {f"critic.{head}.2.{part}" for head in HEADS for part in ("weight", "bias")}
    if list(old) != list(new) or {k for k in old if old[k].shape != new[k].shape} != replaced:
        raise ValueError("Unexpected value parameter layout")
    result = dict(training, value_head=value_spec())
    for branch in ("raw", "ema", "behavior"):
        state = training[branch]
        expected = ({k.removeprefix("actor."): p for k, p in old.items()
                     if k.startswith("actor.")} if branch == "behavior" else old)
        if list(state) != list(expected) or any(
                state[k].shape != p.shape or state[k].dtype != p.dtype
                or not torch.isfinite(state[k]).all() for k, p in expected.items()):
            raise ValueError(f"Unexpected {branch} parameters")
        if branch != "behavior":
            out = result[branch] = dict(state)
            for head in HEADS:
                w, b = (f"critic.{head}.2.{part}" for part in ("weight", "bias"))
                out[w], out[b] = lift(state[w], state[b])
                if not torch.isfinite(out[w]).all() or not torch.isfinite(out[b]).all():
                    raise ValueError("Nonfinite lifted parameters")

    opt = training["optimizer"]
    group, = opt["param_groups"]
    if (group["params"] != list(range(len(old))) or "param_names" in group
            or not opt["state"].keys() <= set(group["params"]) or group.get("amsgrad")):
        raise ValueError("Unexpected Adam parameter IDs or mode")
    kept = {}
    for i, (name, p) in enumerate(old.items()):
        if i not in opt["state"]:
            continue  # Lazy state for unused parameters.
        entry = opt["state"][i]
        if (set(entry) != {"step", "exp_avg", "exp_avg_sq"} or entry["step"].ndim != 0
                or not 0 < entry["step"].item() <= training["optimizer_steps"]
                or any(entry[k].shape != p.shape or entry[k].dtype != p.dtype
                       or not torch.isfinite(entry[k]).all() for k in ("exp_avg", "exp_avg_sq"))
                or (entry["exp_avg_sq"] < 0).any()):
            raise ValueError(f"Unexpected Adam state for {name}")
        if name not in replaced:
            kept[i] = entry
    result["optimizer"] = dict(opt, state=kept)
    return result


def migrate(source, destination, *, dll=MODE_DLL, manifest=MODE_MANIFEST):
    """Read only a staged copy. Verify a disk round trip before exclusive install."""
    for path in (source, destination):
        if any(part.casefold() == OUT.name.casefold() for part in path.resolve().parts):
            raise ValueError("Use offline paths outside the active run")
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    c, t = state["contract"], state["training"]
    if (set(state) != {"contract", "training"} or identity(c) != manifest
            or t["manifest"] != manifest or t["vocab"] != c["vocab"]
            or source.name != f"v{t['version']}.pt" or not c["shape"]["mode_emb"]):
        raise ValueError("Unexpected ARCH-14 source or version")
    vocab_hash, private_hash = _digest(c["vocab"]), _digest(c["private_vocab"])
    for lane, stream in t["streams"].items():
        if (stream["sha256"] != _digest({k: v for k, v in stream.items() if k != "sha256"})
                or stream["lane"] != lane or stream["manifest"] != manifest
                or stream["vocab_hash"] != vocab_hash or stream["private_hash"] != private_hash
                or stream["seed"] != c["seed"] + lane or stream["capture_private"] != c["capture_private"]):
            raise ValueError(f"Invalid source stream {lane}")
    shape = Shape(**{k: v for k, v in c["shape"].items() if k != "mode_emb"})
    converted = convert(t, lambda **kw: _factory(c["vocab"], len(c["private_vocab"]), shape, True, **kw))
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            torch.save(dict(contract=c, training=converted), f)
            f.flush()
            os.fsync(f.fileno())
        copy = Pipeline(c["lanes"], remote=True, dll=dll, vocab=c["vocab"], seed=c["seed"],
                        private_vocab=c["private_vocab"], capture_private=c["capture_private"],
                        plan=Plan(**c["plan"]), shape=shape, runtime_id=c["runtime"],
                        mode_emb=True, hl_gauss=True, resume=tmp)
        if manifest == MODE_MANIFEST:
            configure_stage(copy.run)
        verify(converted, copy.run.checkpoint())
        os.link(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)
    return copy.run.version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print("Verified offline HL-Gauss v", migrate(args.source, args.destination), sep="")
