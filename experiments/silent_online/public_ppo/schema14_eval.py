"""Evaluate the latest published EMA on paired held-out full games, CPU only."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from contextlib import closing

from schema14_main import OUT, DLL, COMBAT_MANIFEST, guard, published_contract


def budget():
    if not (OUT.parent / "s14-cpu.lock").exists():
        raise RuntimeError("Training inactive")
    free = guard()
    if (OUT / "STOP").exists() or free["ram"] < 5 or free["commit"] < 9 or free["disk"] < 16:
        raise RuntimeError(f"Yield to main training: {free}")


def choose(logits, mode, rng):
    import numpy as np
    from schema14_collect import _sample
    if mode == "sampled":
        return _sample(logits, rng)[0]
    if mode != "greedy" or not np.isfinite(logits).all():
        raise ValueError("Invalid policy or logits")
    return int(np.argmax(logits))


def evaluate(n):
    budget()
    status = json.loads((OUT / "watch-state.json").read_text(encoding="utf-8-sig"))
    if status["status"] != "healthy" or time.time() - (OUT / "watch-state.json").stat().st_mtime > 90:
        raise RuntimeError("Training under recovery")
    import numpy as np
    import torch
    from schema14_model import PublicTrunk
    from schema14_heads import PublicPolicy
    from schema14_native import NativeActor
    from schema14_env import Lane
    from schema14_actions import encode_actions
    from schema14_public import encode_public
    from schema14_packed import Encoder
    torch.set_num_threads(1)
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("Use the CPU environment")
    train = OUT / "train"
    latest = json.loads((train / "latest.json").read_bytes())
    version = latest["version"]
    if published_contract(train, latest) != COMBAT_MANIFEST:
        raise ValueError("Require combat v2")
    saved = torch.load(train / f"v{version}.pt", map_location="cpu", weights_only=True)
    c, t = saved["contract"], saved["training"]
    if (hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() != COMBAT_MANIFEST
            or t["version"] != version or t["manifest"] != COMBAT_MANIFEST or t["vocab"] != c["vocab"]
            or hashlib.sha256(DLL.read_bytes()).hexdigest() != c["dll"]):
        raise ValueError("Checkpoint mismatch")
    with torch.device("meta"):
        trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
        policy = PublicPolicy(trunk.width)
    weights = {k.removeprefix("actor."): v for k, v in t["ema"].items() if k.startswith("actor.")}
    actor = NativeActor(DLL, trunk, policy, behavior=weights)
    encoder = Encoder(c["vocab"])
    report = dict(schema=14, checkpoint=f"v{version}", manifest=COMBAT_MANIFEST,
                  act_list="seeded", half_life=t["plan"]["half_life"], decisions=t["decisions"],
                  weights="ema", games=n, sampled=[], greedy=[])
    from schema14_report import Trace, publish, value_reader
    critic = value_reader(c,t)
    panels = {"sampled":[], "greedy":[]}
    del t, saved
    print(version, report["half_life"], flush=True)
    budget()
    with tempfile.TemporaryDirectory() as folder, closing(Lane.fast18b(Path(folder), combat_v2=True)) as lane:
        for i in range(n):
            seed = f"S14_EVAL_{i:07d}"
            for mode in ("sampled", "greedy"):
                budget()
                rng = np.random.default_rng(14000000+i)
                frame = lane.reset(seed)
                trace = Trace(seed)
                while not frame.done:
                    if frame.steps % 128 == 0:
                        budget()
                    project = encoder.compiled.encode_public if encoder.compiled else encode_public
                    public = project(frame.state, pile_record=lane.pile_record)
                    menu = encode_actions(frame.state, frame.actions, public)
                    value = None
                    if public["macro"]:
                        with torch.no_grad():
                            result = actor.forward(encoder(public, menu))
                            logits = result["logits"]
                            value = critic.public_values(torch.from_numpy(result["context"]), torch.tensor([True]))[0].item()
                    else:
                        _, logits = actor.encode_and_score(encoder, public, menu)
                    picked = choose(logits,mode,rng)
                    before = frame
                    frame = lane.step(frame.actions[picked])
                    trace.step(before,picked,frame.state,logits,value)
                panels[mode].append(trace.finish(lane))
                report[mode].append(panels[mode][-1][0])
            if i % 16 == 0:
                print(i+1, flush=True)
    report["timestamp"] = time.time()
    report["summary"] = {m: dict(wins=sum(x["win"] for x in report[m]),
                                  mean_floor=sum(x["floor"] for x in report[m])/n,
                                  caps=sum(x["step_limit"] for x in report[m]))
                         for m in ("sampled", "greedy")}
    publish(report, panels, OUT if n == 192 else OUT / "paired-evals" / "smoke")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=192)
    args = parser.parse_args()
    if args.pairs <= 0:
        parser.error("Expected positive pairs")
    dest = OUT / "paired-evals"
    dest.mkdir(exist_ok=True)
    lock = os.open(dest / "cpu.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        result = evaluate(args.pairs)
        path = dest / f"{result['checkpoint']}-{args.pairs}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(path)
        print(result["summary"])
    finally:
        os.close(lock)
