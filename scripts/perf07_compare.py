"""Fingerprint archived public decisions through one frozen CPU actor and packer."""
import argparse
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

from perf06_bench import CONTROL, PIN, PPO, cpu, digest, frozen_rows, setup


def snapshot(path, torch):
    from schema14_heads import PublicPolicy
    from schema14_model import PublicTrunk
    from schema14_native import NativeActor
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    train, contract = state["training"], state["contract"]
    if (digest(CONTROL) != PIN or contract["dll"] != PIN or train["stage"] != 1
            or train["version"] != train["behavior_version"] + 1):
        raise ValueError("Unexpected frozen phase 2 actor")
    vocab = contract["vocab"]
    with torch.device("meta"):
        trunk = PublicTrunk(len(vocab), **contract["shape"])
        policy = PublicPolicy(trunk.width)
    return NativeActor(CONTROL, trunk, policy, behavior=train["behavior"]), vocab, train["behavior_version"]


def sample(actor, encoder, version, lane, guard):
    import numpy as np
    from schema14_collect import _sample
    from schema14_packed import compact
    from schema14_shard import encode

    guard()
    rows, source = frozen_rows(lane)
    rng = np.random.default_rng(614)
    logit_hash, choices, inputs = (hashlib.sha256() for _ in range(3))
    packed = []
    logits = forced = 0
    gc.collect()
    for i, row in enumerate(rows):
        if not i % 64:
            guard()
        obs = row.observation
        if len(obs.actions["bindings"]) == 1:
            batch, scores = encoder.training_single(actor, encoder, obs.public, obs.actions)
            forced += 1
        else:
            batch, scores = actor.encode_and_score(encoder, obs.public, obs.actions)
            logits += len(scores)
        index, logp = _sample(scores, rng)
        choices.update(f"{index}:{logp.hex()}\n".encode())
        logit_hash.update(scores.tobytes())
        for key in sorted(batch):
            arr = batch[key]
            inputs.update(repr((key, arr.dtype.str, arr.shape)).encode())
            inputs.update(arr.tobytes())
        saved = compact(obs, batch, flat=encoder._last_flat)
        cut = row.cut_successor
        if cut is not None:
            cut = compact(cut, encoder(cut.public, cut.actions), flat=encoder._last_flat)
        packed.append(replace(row, observation=saved, action=index, behavior_version=version,
                              behavior_logp=logp, cut_successor=cut))
    data = encode(packed, dict(lane=lane, last_version=version, manifest="frozen"))
    return dict(lane=lane, fixture_sha256=source, decisions=len(rows), logits=logits,
                forced=forced, logits_sha256=logit_hash.hexdigest(), inputs_sha256=inputs.hexdigest(),
                sampling_sha256=choices.hexdigest(), shard_sha256=hashlib.sha256(data).hexdigest(),
                final_rng_sha256=hashlib.sha256(json.dumps(rng.bit_generator.state).encode()).hexdigest())


def main(args):
    check, _ = setup()

    def guard(*, initial=False):
        _, free, commit, disk = check()
        # Reserve up to 768 MiB for CPU Torch and the checked fixture after admission.
        allowance = 0 if initial else .75
        if free < 7 - allowance or commit < 11 - allowance or disk < 18:
            raise RuntimeError("Defer this optional CPU comparison")

    guard(initial=True)
    sys.path.insert(0, str(args.source.resolve(strict=True)))
    import schema14_cpu
    from schema14_packed import Encoder
    torch = cpu()
    actor, vocab, version = snapshot(args.checkpoint, torch)
    guard()
    encoder = Encoder(vocab)
    schema14_cpu.configure(encoder, vocab, args.bundle, single=True)
    started = time.monotonic()
    samples = [sample(actor, encoder, version, lane, guard) for lane in args.lanes]
    guard()
    print(json.dumps(dict(bundle=args.bundle.name,
                          behavior_version=version, samples=samples, elapsed=time.monotonic()-started)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--source", type=Path, default=PPO)
    parser.add_argument("--lanes", type=int, nargs="+", default=[0, 4, 17])
    arguments = parser.parse_args()
    main(arguments)
