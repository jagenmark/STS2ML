"""Offline one-time ARCH-13 to two-mode conversion. Never write into a live run."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from schema14_collect import _digest
from schema14_main import DLL, MACRO_MANIFEST, MODE_DLL, MODE_MANIFEST, OUT, configure_stage
from schema14_pipeline import Pipeline, Shape, _factory
from schema14_training import Plan, _vocab_digest

KEY = "actor.trunk.mode_emb.weight"


def identity(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()


def extend(training, vocab, private_size, shape):
    """Match Adam entries by the old and new factories' registered parameter names."""
    with torch.device("meta"):
        old = dict(_factory(vocab, private_size, shape).named_parameters())
        new = dict(_factory(vocab, private_size, shape, True).named_parameters())
    if list(old) != [n for n in new if n != KEY] or new[KEY].shape != (2, shape.width):
        raise ValueError("Unexpected parameter order")
    for branch in ("raw", "ema", "behavior"):
        state = training[branch]
        names = {n.removeprefix("actor."): p for n, p in old.items()
                 if n.startswith("actor.")} if branch == "behavior" else old
        if list(state) != list(names) or any(
                state[n].shape != p.shape or state[n].dtype != p.dtype for n, p in names.items()):
            raise ValueError(f"Unexpected {branch} state layout")
        key = KEY.removeprefix("actor.") if branch == "behavior" else KEY
        state[key] = torch.zeros(2, shape.width)
        # Keep state_dict iteration consistent with the new factory, too.
        order = ([n.removeprefix("actor.") for n in new if n.startswith("actor.")]
                 if branch == "behavior" else new)
        training[branch] = {n: state[n] for n in order}

    opt = training["optimizer"]
    group, = opt["param_groups"]
    moments = opt["state"]
    if (group["params"] != list(range(len(old))) or "param_names" in group
            or not moments.keys() <= set(group["params"])):
        raise ValueError("Unexpected Adam parameter IDs")
    destinations = {name: i for i, name in enumerate(new)}
    remapped = {}
    for i, (name, p) in enumerate(old.items()):
        if i not in moments:
            continue  # Adam initializes an unused parameter lazily.
        entry = moments[i]
        if (set(entry) != {"step", "exp_avg", "exp_avg_sq"} or entry["step"].numel() != 1
                or any(entry[k].shape != p.shape or entry[k].dtype != p.dtype
                       for k in ("exp_avg", "exp_avg_sq"))):
            raise ValueError(f"Unexpected Adam state for {name}")
        remapped[destinations[name]] = entry
    group["params"] = list(range(len(new)))
    opt["state"] = remapped


def change(state):
    c, t = state["contract"], state["training"]
    vocab = c["vocab"]
    if (identity(c) != MACRO_MANIFEST or t["manifest"] != MACRO_MANIFEST
            or hashlib.sha256(DLL.read_bytes()).hexdigest() != c["dll"]
            or t["vocab"] != vocab or t["vocab_digest"] != _vocab_digest(MACRO_MANIFEST, vocab)
            or set(t["streams"]) != set(range(24)) or t["stage"] != 1):
        raise ValueError("Expected complete ARCH-13 phase 2 source")
    shape = Shape(**c["shape"])
    c["shape"]["mode_emb"] = True
    c["dll"] = hashlib.sha256(MODE_DLL.read_bytes()).hexdigest()
    if identity(c) != MODE_MANIFEST:
        raise ValueError("Unexpected mode embedding destination")
    extend(t, vocab, len(c["private_vocab"]), shape)
    t.update(manifest=MODE_MANIFEST, vocab_digest=_vocab_digest(MODE_MANIFEST, vocab))
    vocab_hash = _digest(vocab)
    for i, stream in t["streams"].items():
        if (stream.pop("sha256") != _digest(stream) or stream["lane"] != i
                or stream["manifest"] != MACRO_MANIFEST or stream["vocab_hash"] != vocab_hash):
            raise ValueError(f"Unexpected source stream {i}")
        stream["manifest"] = MODE_MANIFEST
        stream["sha256"] = _digest(stream)
    return state


def verify(expected, actual):
    """Exact CPU round trip, including nested stream state, queues and Adam steps."""
    if isinstance(expected, torch.Tensor):
        if expected.dtype != actual.dtype or not torch.equal(expected, actual):
            raise ValueError("Tensor changed on resume")
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError("Fields changed on resume")
        for key in expected:
            verify(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected):
            raise ValueError("Sequence changed on resume")
        for item, other in zip(expected, actual, strict=True):
            verify(item, other)
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError("Metadata changed on resume")


def migrate(source, destination):
    if OUT.resolve() in destination.resolve().parents:
        raise ValueError("Stage outside the active run")
    state = change(torch.load(source, map_location="cpu", mmap=True, weights_only=True))
    c, t = state["contract"], state["training"]
    if source.stem != f"v{t['version']}":
        raise ValueError("Checkpoint version mismatch")
    with destination.open("xb") as f:
        torch.save(state, f)
    copy = Pipeline(24, dll=MODE_DLL, vocab=c["vocab"], seed=c["seed"], private_vocab=c["private_vocab"],
                    capture_private=True, plan=Plan(**c["plan"]), runtime_id=c["runtime"],
                    remote=True, mode_emb=True, resume=destination)
    configure_stage(copy.run)
    verify(t, copy.run.checkpoint())
    print(json.dumps(dict(version=t["version"], manifest=copy.manifest, decisions=t["decisions"],
                          streams=len(copy.run.streams), steps=t["optimizer_steps"],
                          moments=len(t["optimizer"]["state"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    migrate(args.source, args.destination)
