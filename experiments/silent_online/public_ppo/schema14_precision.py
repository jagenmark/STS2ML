"""Private paired projection benchmark on a single unpublished sample."""
from copy import deepcopy
import hashlib
import json
import os
import sys
import tempfile
import time

from schema14_main import ROOT, OUT, DLL, COMBAT_MANIFEST, configure_stage, guard


def benchmark(stop_sha):
    def check():
        if hashlib.sha256((OUT / "STOP").read_bytes()).hexdigest() != stop_sha:
            raise RuntimeError("Maintenance ownership changed")
        return guard()

    print(check(), flush=True)
    import torch
    from schema14_pipeline import Plan, fast18b_pipeline, FrozenBehavior
    from schema14_practice import RULE
    from schema14_selection import SELECTOR
    from schema14_packed import prefetch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train = OUT / "train"
    start = json.loads((train / "latest.json").read_bytes())["version"]
    os.environ.update(STS2_S14_SELECTOR=SELECTOR, STS2_S14_PRACTICE=RULE, STS2_S14_RESTORE="1")
    with tempfile.TemporaryDirectory(dir=OUT) as folder, fast18b_pipeline(
            folder, lane_count=24, groups=8, guard=check, dll=DLL, seed=141,
            plan=Plan(micro_rows=256, half_life=10_000_000), device="cuda",
            capture_private=True, resume=train / f"v{start}.pt", combat_v2=True) as p:
        assert p.manifest == COMBAT_MANIFEST and p.run.version == start
        print("ready", start, flush=True)
        rollout, _, _ = configure_stage(p.run)
        rows, streams, _ = p._collect(FrozenBehavior.from_training(DLL, p.run),
                                      rollout // p.contract["lanes"])
        print("collected", len(rows), sum(s.get("practice_counts", (0,))[0] for s in streams.values()), flush=True)
        obs = [r.observation for r in rows]
        acts = torch.tensor([r.action for r in rows])
        splits = torch.arange(len(obs)).split(256)
        maxima = [0.] * 4
        def mode(run, enabled):
            for block in run.learner.actor.trunk.blocks:
                block.bf16 = enabled

        with torch.no_grad():
            for tensors in prefetch(obs, acts, splits, p.run.device):
                outputs = []
                for enabled in (False, True):
                    mode(p.run, enabled)
                    checks = []
                    logits, v, c = p.run.learner._prepared(tensors, checks)
                    assert all(checks) and all(t.dtype == torch.float32 for t in (logits, v, c))
                    outputs.append((logits, logits.softmax(-1), v, c))
                for i, (a, b) in enumerate(zip(*outputs)):
                    assert torch.equal(a.isfinite(), b.isfinite())
                    maxima[i] = max(maxima[i], (a-b).masked_fill(~a.isfinite(), 0).abs().max().item())
        print("max absolute difference (logits, probability, value, continuation)", maxima, flush=True)
        for enabled in (False, True, True, False):
            check()
            run = deepcopy(p.run)
            mode(run, enabled)
            torch.cuda.synchronize()
            t = time.perf_counter()
            metrics = run.update(rows, guard=check)
            torch.cuda.synchronize()
            print("bf16", enabled, time.perf_counter()-t, metrics["loss"], metrics["peak_grad_norm"], flush=True)
            del run


if __name__ == "__main__":
    lock = os.open(ROOT / "artifacts/s14-cpu.lock",
                   os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        benchmark(sys.argv[1])
    finally:
        os.close(lock)
