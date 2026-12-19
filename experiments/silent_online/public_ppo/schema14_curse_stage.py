"""Verify a private curse conversion on CPU with the deployed 24-stream replay."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import torch

from schema14_cpu import configure
from schema14_curse_migrate import change
from schema14_curses import encode, MARKER
from schema14_env import legal_actions
from schema14_heads import PublicPolicy
from schema14_main import MODE_DLL, OUT, ROOT
from schema14_mode_migrate import verify
from schema14_model import PublicTrunk
from schema14_native import NativeActor, checked_bf16
from schema14_packed import Encoder
from schema14_sequence_aux import restore
from schema14_sequence_replay import replay
from schema14_sequencing import encode as baseline


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_logits(source, converted, path):
    bf16 = checked_bf16()
    if not bf16:
        raise RuntimeError("The native BF16 actor is required")
    actors, encoders = [], []
    for state in (source, converted):
        c, t = state["contract"], state["training"]
        with torch.device("meta"):
            trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
            policy = PublicPolicy(trunk.width)
        actors.append([NativeActor(dll, trunk, policy, behavior=t["behavior"])
                       for dll in (MODE_DLL, bf16)])
        encoder = Encoder(c["vocab"])
        configure(encoder, c["vocab"], ROOT / "artifacts/perf06-s14-20261216-opt4-mode")
        encoders.append(encoder)

    def compare(before, after):
        for old, new in zip(*actors, strict=True):
            left, right = old._score_encoded(before), new._score_encoded(after)
            if not np.isfinite(left).all() or not np.array_equal(left, right):
                raise ValueError("Nonfinite or divergent native logits")

    # Always exercise the new ID, even when no inherited menu contains a curse.
    cards = [dict(id="CARD.SHAME", type="Curse"), dict(id="CARD.STRIKE_SILENT", type="Attack")]
    state = dict(decision="card_select", card_selection=dict(kind="remove"), player=dict(hp=31, deck=cards),
                 min_select=1, max_select=1, cards=cards)
    actions = legal_actions(state)
    before = encoders[0](*baseline(state, actions))
    after = encoders[1](*encode(state, actions))
    if converted["contract"]["vocab"][MARKER] not in after["public_ids"]:
        raise ValueError("Missing compiled curse token")
    compare(before, after)

    def check_menu(collector, batch):
        _, old, _ = collector._observe(encoders[0], source_menu="arch15")
        compare(old, batch)

    result = replay(path, deployed=True, check_menu=check_menu)
    return dict(result, fp32_max_delta=0, bf16_max_delta=0)


def stage(source, destination):
    source, destination = source.resolve(strict=True), destination.resolve()
    if torch.version.cuda or torch.version.hip or any(
            OUT.resolve() in f.parents for f in (source, destination)):
        raise ValueError("Require private paths and CPU Torch")
    if destination.exists():
        raise FileExistsError(destination)
    saved = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
    version = saved["training"]["version"]
    if version % 16 or source.name != f"v{version}.pt":
        raise ValueError("Unexpected source boundary")
    converted = change(saved)
    t = converted["training"]
    verify(saved["training"]["aux234"], t["aux234"])
    if not t["aux234"]["controller"]["microbatches"]:
        raise ValueError("Expected an active sampler")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "candidate.pt"
        with path.open("xb") as file:
            torch.save(converted, file)
        with zipfile.ZipFile(path) as archive:
            if len(archive.namelist()) != 566 or not archive.getinfo("archive/data.pkl").file_size or archive.testzip():
                raise ValueError("Unexpected checkpoint archive")
        restored = restore(path, converted["contract"])
        verify(t, restored.run.checkpoint())
        del restored
        result = check_logits(saved, converted, path)
        destination.hardlink_to(path)
    return dict(version=version, manifest=t["manifest"], terms=len(t["vocab"]), steps=t["optimizer_steps"],
                moments=len(t["optimizer"]["state"]), objectives=t["aux234"]["enabled"],
                source_sha256=digest(source), sha256=digest(destination), **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(stage(args.source, args.destination), allow_nan=False))
