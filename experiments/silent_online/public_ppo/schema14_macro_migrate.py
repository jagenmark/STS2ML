"""Offline, non-overwriting combat-v2 to routes-rest-odds-v1 conversion."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from schema14_collect import _digest
from schema14_macro import vocabulary
from schema14_main import COMBAT_MANIFEST, MACRO_MANIFEST, DLL, OUT, configure_stage
from schema14_pipeline import Pipeline
from schema14_training import Plan, _vocab_digest


def change(state):
    c, t = state["contract"], state["training"]
    old = c["vocab"]
    if (hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() != COMBAT_MANIFEST
            or t["manifest"] != COMBAT_MANIFEST or t["vocab"] != old
            or t["vocab_digest"] != _vocab_digest(COMBAT_MANIFEST, old)
            or set(t["streams"]) != set(range(24))):
        raise ValueError("Expected a complete combat-v2 checkpoint")
    vocab, info = vocabulary()
    if any(vocab.get(k) != i for k, i in old.items()):
        raise ValueError("Legacy ID changed")
    c["runtime"]["public"] = info
    c["vocab"] = vocab
    if hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() != MACRO_MANIFEST:
        raise ValueError("Unexpected destination contract")
    t.update(vocab=vocab, manifest=MACRO_MANIFEST, vocab_digest=_vocab_digest(MACRO_MANIFEST, vocab))
    def extend(data, name):
        w = data[name]
        if w.shape != (len(old), c["shape"]["width"]):
            raise ValueError("Wrong embedding or optimizer layout")
        data[name] = torch.cat((w, w.new_zeros(len(vocab)-len(old), w.shape[1])))
    for branch in ("raw", "ema", "behavior"):
        extend(t[branch], ("actor." if branch != "behavior" else "")+"trunk.feature.weight")
    moments = t["optimizer"]["state"]
    found = [m for m in moments.values() if m["exp_avg"].shape == t["raw"]["actor.trunk.feature.weight"][:len(old)].shape]
    if len(found) != 1:
        raise ValueError("Ambiguous embedding optimizer state")
    for key in ("exp_avg", "exp_avg_sq"):
        extend(found[0], key)
    old_hash = _digest(old)
    for i, stream in t["streams"].items():
        if (stream.pop("sha256") != _digest(stream) or stream["lane"] != i
                or stream["manifest"] != COMBAT_MANIFEST or stream["vocab_hash"] != old_hash):
            raise ValueError("Unexpected source stream")
        stream.update(vocab_hash=info["vocab_sha256"], manifest=MACRO_MANIFEST, source_menu="combat-v2")
        stream["sha256"] = _digest(stream)
    return state


def migrate(source, destination):
    if OUT.resolve() in destination.resolve().parents:
        raise ValueError("Stage outside the active run")
    state = change(torch.load(source, map_location="cpu", mmap=True, weights_only=True))
    c, t = state["contract"], state["training"]
    with destination.open("xb") as f:
        torch.save(state, f)
    copy = Pipeline(24, dll=DLL, vocab=c["vocab"], seed=c["seed"], private_vocab=c["private_vocab"],
                    capture_private=True, plan=Plan(**c["plan"]), runtime_id=c["runtime"],
                    remote=True, resume=destination)
    configure_stage(copy.run)
    print(json.dumps(dict(version=t["version"], manifest=copy.manifest, decisions=t["decisions"],
                          streams=len(copy.run.streams), terms=len(c["vocab"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    migrate(args.source, args.destination)
