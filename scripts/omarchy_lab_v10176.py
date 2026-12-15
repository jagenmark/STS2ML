"""Reproduce the v10176 index-zero combat receipts in the Omarchy checkout.

Run from repository root with its CPU environment and the verified local public
snapshot. Requires the campaign worker lock to be free. Reruns skip saved arms.
"""

import hashlib
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts/pimc_campaign"))
import campaign as c
import value12_expand as ex
import search
from campaign import BASE, ROOT, BUNDLE, runner, require

os.environ.update(runner.THREAD_ENV)


class Guard(ex.Control):
    def update(self, **kw):
        self.state.update(kw)


with runner.lock(BASE), tempfile.TemporaryDirectory(dir=ROOT) as temp:
    g = Guard()
    g.check()
    ver = "v10176"
    folder = BASE / "snapshots" / ver
    meta = runner.read(folder / "snapshot.json")
    orig = runner.read(BUNDLE / "snapshot.json")
    path = folder / "ema.npz"
    require(
        meta["checkpoint"] == ver
        and meta["shape"] == orig["shape"]
        and meta["weights"] == "ema"
        and meta["sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
        == "5e35fe76cdfab8226409d36690fb93436c18a0f00512bd603c28dc530ecfeea9",
        "Wrong release",
    )
    require(all(meta["vocab"][k] == i for k, i in orig["vocab"].items()), "Changed combat token")
    ref = runner.plan("schema14", BUNDLE)
    factory = runner.verified_adapter(BUNDLE, ref, Path(temp), g.check, 1)
    panel = runner.read_world(ROOT / "panel.json")
    s = c.Study(
        g,
        factory,
        panel,
        ref | dict(model="Silent A10 EMA " + ver, release=meta["sha256"], scope="combat-only"),
    )
    print(s.results, flush=True)
    import adapter, torch, numpy as np

    torch.set_num_threads(1)
    with factory() as (s.live, s.planner):
        with np.load(path, allow_pickle=False) as z:
            weights = {k: torch.from_numpy(z[k]) for k in z}
        require(
            all(t.dtype == torch.float32 and t.isfinite().all() for t in weights.values()),
            "Invalid weights",
        )
        for lane in (s.planner, *s.planner.partners):
            p = lane.policy
            p.trunk = adapter.PublicTrunk(len(meta["vocab"]), **meta["shape"]).eval()
            for prefix, model in [("trunk.", p.trunk), ("policy.", p.policy)]:
                model.load_state_dict(
                    {k.removeprefix(prefix): t for k, t in weights.items() if k.startswith(prefix)}
                )
            p.actor = adapter.NativeActor(
                adapter.components()[0] / "actor.so", p.trunk, p.policy, behavior=weights
            )
            p.cache.clear()
        require(s.live.policy is s.planner.policy, "Wrong actor")
        for w in sorted(panel, key=lambda w: "DECIMILLIPEDE" not in w["enemy"]):
            g.check()
            c.bind(s.live, s.planner, w)
            c.opening(s.live, w, c.seeds(w, 0)[0])
            s.live.policy.score(s.live.lane.frame, compare=True)
            for arm in (
                ["greedy", "sampled", "1x", "4x"]
                if "DECIMILLIPEDE" in w["enemy"]
                else ["greedy", "sampled"]
            ):
                r = s.arm(
                    w, 0, arm, c.controls if arm in ["greedy", "sampled"] else search.evaluate
                )
                print(w["enemy"], arm, r["hp"], r["left"], flush=True)
        for arm in ["1x", "4x"]:
            for w in panel:
                s.arm(w, 0, arm, search.evaluate)
        print("complete", len(s.rows), flush=True)
