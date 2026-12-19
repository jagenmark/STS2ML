"""Stage the ARCH-15 + AUX-02 transition from a private copy and verify exact reload."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import torch

from schema14_aux_training import Auxiliary
from schema14_main import MODE_DLL, OUT, configure_stage
from schema14_mode_migrate import verify
from schema14_pipeline import Pipeline, Plan
from schema14_sequence_migrate import change, reload


def add_forecasts(pipeline, training):
    """The previous Adam moments and public behavior must survive the new heads."""
    run = pipeline.run
    if run.aux234 or "aux234" in training:
        raise ValueError("Already upgraded")
    run.aux = Auxiliary(run, True)
    new = run.checkpoint()
    if new["aux234"]["controller"]["microbatches"] != 0:
        raise ValueError("Unexpected initial sampler position")
    for name in ("raw", "ema"):
        old = {k: v for k, v in new[name].items() if not k.startswith("aux_heads.")}
        verify(training[name], old)
        if len(new[name]) != len(old) + 12:
            raise ValueError("Missing forecast parameters")
    before, = training["optimizer"]["param_groups"]
    after, = new["optimizer"]["param_groups"]
    if len(after["params"]) != len(before["params"]) + 12:
        raise ValueError("Unexpected optimizer size")
    verify(before, dict(after, params=after["params"][:-12]))
    verify(training["optimizer"]["state"], new["optimizer"]["state"])
    for key, value in training.items():
        if key not in ("raw", "ema", "optimizer"):
            verify(value, new[key])
    return new


def restore(path, contract):
    p = Pipeline(contract["lanes"], dll=MODE_DLL, vocab=contract["vocab"], seed=contract["seed"],
                 private_vocab=contract["private_vocab"], capture_private=True,
                 plan=Plan(**contract["plan"]), runtime_id=contract["runtime"], remote=True,
                 mode_emb=True, hl_gauss=True, resume=path, aux234=True)
    configure_stage(p.run)
    return p


def stage(source, destination):
    from schema14_main import SEQUENCE_MANIFEST
    source, destination = source.resolve(strict=True), destination.resolve()
    if any(OUT.resolve() in path.parents for path in (source, destination)):
        raise ValueError("Stage outside the live run")
    if destination.exists():
        raise FileExistsError(destination)
    saved = torch.load(source, mmap=True, map_location="cpu", weights_only=True)
    version = saved["training"]["version"]
    if source.name != f"v{version}.pt" or version % 16:
        raise ValueError("Expected a complete source publication on the 16 grid")
    converted = change(saved)
    if converted["training"]["manifest"] != SEQUENCE_MANIFEST:
        raise ValueError("Wrong deployment contract")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        intermediate = Path(tmp) / "sequence.pt"
        torch.save(converted, intermediate)
        p = reload(intermediate, converted)
        expected = add_forecasts(p, converted["training"])
        path = Path(tmp) / "verified.pt"
        p.save(path)
        del p
        with zipfile.ZipFile(path) as z:
            if len(z.namelist()) != 530 or not z.getinfo("archive/data.pkl").file_size or z.testzip():
                raise ValueError("Unexpected initial archive layout")
        restored = restore(path, converted["contract"])
        verify(expected, restored.run.checkpoint())
        destination.hardlink_to(path)
    return dict(version=version, manifest=SEQUENCE_MANIFEST, terms=len(expected["vocab"]),
                steps=expected["optimizer_steps"], lanes=len(expected["streams"]),
                moments=len(expected["optimizer"]["state"]), objectives=expected["aux234"]["enabled"],
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(stage(args.source, args.destination)))
