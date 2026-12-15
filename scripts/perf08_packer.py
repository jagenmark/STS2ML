"""One CPU arm on 586 local frozen menus, without Torch, game hosts or live mappings."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from perf06_workers import MAIN, ROOT, resources


PPO = ROOT / "experiments/silent_online/public_ppo"
BUNDLES = {
    "opt3": ("perf06-s14-20261214-opt3", "62916d91fd3418384f54",
             "32f34771450acaadee9520a7f346694c6d1978db3f8049a1c7b6ea2901ef0bd4"),
    "opt4": ("perf06-s14-20261215-opt4", "cd8264c7087d722818af",
             "7797032fe746bc01d9915d4e10194f4fc3b1024f7d9fdaafae5f8cf1911787e0"),
}


def measure(arm):
    import psutil
    from schema14_memory import Windows
    if Path(sys.prefix).resolve() != (ROOT/".venv/cpu").resolve():
        raise RuntimeError("Run from .venv/cpu")
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p.cpu_affinity([max(p.cpu_affinity())])
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    sid, *_ = resources()
    owner = (MAIN/"supervisor.pid").read_bytes()
    sampler = Windows()

    def guard():
        current, ram, commit, disk = resources()
        if (current != sid or (MAIN/"supervisor.pid").read_bytes() != owner
                or ram < 6.5 or commit < 11 or disk < 18 or "torch" in sys.modules):
            raise RuntimeError("Yield to the current training workload")

    def usage():
        _, _, ws, private = sampler.processes()[p.pid]
        return dict(private_ws=ws, private_commit=private,
                    peak_private_commit=p.memory_info().peak_pagefile)

    guard()
    sys.path.insert(0, str(PPO))
    import pytest
    import schema14_cpu as cpu
    from schema14_packed import Encoder, compact
    from schema14_rows import Observation, Decision
    from schema14_shard import encode
    from schema14_vocab import build_public_vocab
    from test_schema14_integration import archived_menus

    name, expected, binary_sha = BUNDLES[arm]
    directory = MAIN.parent / name
    # In this standalone process compare the archived binary only to its own
    # retained five source files, with independent fixed source and binary IDs.
    cpu.HERE = (directory/"source").resolve(strict=True)
    tag, binary = cpu.check_bundle(directory)
    if tag != "_schema14_cpu_"+expected or hashlib.sha256(binary.read_bytes()).hexdigest() != binary_sha:
        raise ValueError("Unrecognized CPU bundle")
    vocab = build_public_vocab()
    encoder = Encoder(vocab)
    cpu.configure(encoder, vocab, directory, single=True)
    with pytest.MonkeyPatch.context() as patch:
        frozen = [(json.dumps(state, allow_nan=False), actions)
                  for state, actions in archived_menus(patch)]
    if len(frozen) != 586:
        raise ValueError("Missing menus")
    guard()
    gc.set_threshold(1048576, *gc.get_threshold()[1:])
    gc.collect()
    before = usage()
    lanes = ([], [], [])
    then = time.perf_counter()
    for i in range(6144):
        if i % 128 == 0:
            guard()
        raw, actions = frozen[i % len(frozen)]
        state = json.loads(raw)
        public = encoder.compiled.encode_public(state)
        menu = encoder.encode_actions(state, actions, public)
        packed = encoder(public, menu)
        lane, step = i % 3, i // 3
        obs = Observation(lane, 0, step, public, menu, (), ())
        obs = compact(obs, packed, flat=encoder._last_flat)
        lanes[lane].append(Decision(obs, 0, 7, -0.5, 0.0, terminal=step == 2047))
    elapsed = time.perf_counter() - then
    held = usage()
    digest = hashlib.sha256()
    for i, rows in enumerate(lanes):
        guard()
        digest.update(encode(rows, dict(lane=i, last_version=7, manifest="frozen")))
        rows.clear()
    recovered = gc.collect()
    guard()
    return dict(arm=arm, source=tag, decisions=6144, menus=len(frozen), digest=digest.hexdigest(),
                before=before, held=held, after=usage(), unreachable=recovered,
                encode_seconds=round(elapsed, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=BUNDLES)
    parser.add_argument("--expect", help="Require a matching control digest")
    args = parser.parse_args()
    result = measure(args.arm)
    if args.expect and result["digest"] != args.expect:
        raise ValueError("Mismatched shard bytes")
    print(json.dumps(result, separators=(",", ":")))
