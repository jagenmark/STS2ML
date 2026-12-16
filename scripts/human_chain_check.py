"""Verify first-boss replacement, both chain stages and private replay on one CPU."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import time

import psutil
from perf06_helper import check_other_jobs
from schema14_bank import unpack
from schema14_curriculum import bank_practice
from schema14_env import Lane, _COMBAT_RUNTIME
from schema14_human_pool import live_pool, replacement_report
from schema14_main import MODE_MANIFEST, actor_dll, guard
from schema14_private import build_private_vocab
from schema14_save import SaveCache


def main():
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    root = Path("artifacts/human-decks")
    run = Path("artifacts/public-ppo-schema14-v114-main")
    tag = json.loads((run/"watch-state.json").read_bytes())["tag"]
    start = time.monotonic()

    def check():
        w = json.loads((run/"watch-state.json").read_bytes())
        free = guard()
        if (w["tag"] != tag or w["status"] != "healthy" or (run/"STOP").exists()
                or (run/"paired-evals/cpu.lock").exists() or time.monotonic()-start > 55
                or free["ram"] < 5.5 or free["commit"] < 9 or free["disk"] < 17):
            raise RuntimeError("Yield to main")

    check()
    check_other_jobs()
    import torch
    from schema14_ema_archive import load_ema
    from schema14_heads import PublicPolicy
    from schema14_model import PublicTrunk
    from schema14_native import NativeActor
    from schema14_packed import Encoder
    from schema14_actions import encode_actions
    from schema14_public import encode_public
    torch.set_num_threads(1)
    assert not torch.version.cuda and not torch.version.hip
    saved = load_ema(run/"ema-archive/v14592.pt")
    t, c = saved["training"], saved["contract"]
    assert t["manifest"] == MODE_MANIFEST
    with torch.device("meta"):
        trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
        policy = PublicPolicy(trunk.width)
    weights = {k.removeprefix("actor."): v for k,v in t["ema"].items() if k.startswith("actor.")}
    actor = NativeActor(actor_dll(MODE_MANIFEST), trunk, policy, behavior=weights)
    encoder = Encoder(c["vocab"])
    payload, = [p for g,p in json.loads((root/"shells-v11712.json").read_bytes()) if g == [3,"Boss",1]]
    original, _ = unpack(payload)
    vocab = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    check()
    with tempfile.TemporaryDirectory() as work, closing(Lane.fast18b(
            work, combat_v2=True, save_bundle=Path("artifacts/perf06-map1").resolve(),
            audit=True, desktop=True)) as lane:
        for i in range(6):
            report = replacement_report(live_pool(root, i, reset=True))
            collector = SimpleNamespace(env=lane, lane=i, _trajectory=0, private_vocab=vocab)
            practice = bank_practice()(collector, [], report, openings=True, cache=SaveCache())
            for gen in range(4):
                check()
                report.chain_generation = gen
                report.reset_batch([(original["digest"],3,payload,"uniform",None,0,0,0)]*32)
                while report.plan:
                    entry = practice.take()
                    if "human_source" in entry:
                        break
                if "human_source" not in entry:
                    continue
                assert entry["chain"] and practice.start(entry)
                restored = set()
                for step in range(512):
                    if step % 8 == 0:
                        check()
                    stage = 1 if practice.second is None else 2
                    if stage not in restored and step >= 2:
                        snap = lane.snapshot()
                        audit = lane._host.request(dict(cmd="perf06_audit"))
                        boundary = json.loads(json.dumps(practice.checkpoint()))
                        assert practice.restore(boundary, snap)
                        assert audit["type"] == "private_audit" and audit == lane._host.request(dict(cmd="perf06_audit"))
                        restored.add(stage)
                    frame = collector._frame
                    public = encode_public(frame.state)
                    public["mode"] = 0
                    menu = encode_actions(frame.state, frame.actions, public)
                    _, logits = actor.encode_and_score(encoder,public,menu)
                    collector._frame = practice.transition(frame,lane.step(frame.actions[int(logits.argmax())]))
                    if not practice.active:
                        break
                assert not practice.active
                print(i,gen,step+1,restored,collector._frame.reward,flush=True)
                if restored == {1,2}:
                    return
        raise RuntimeError("No second boss verified")


if __name__ == "__main__":
    main()
