"""Run two short, private CPU rollouts with and without the cap diagnostics.

Use a separate process. The 12-decision limit is local to this test. No
supervisor, optimizer, live rollout file or accelerator is involved.
"""

import argparse
from contextlib import closing, nullcontext
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from decision_panel import ready
from policy_pilot import MAIN, digest, write


def collect(folder, weights, clone, *, details):
    import numpy as np
    import ppo_actor as actor
    from pipeline_state import Rollout
    from ppo_timed import TimedActor, write_episode_receipts

    class Smoke(TimedActor):
        lanes = 2

    folder.mkdir()
    with (patch.object(actor, "MAX_EPISODE", 12), patch.object(actor, "HORIZON", 12),
          nullcontext() if details else patch.object(actor, "capped_combat", return_value=None),
          closing(Smoke(0, folder, folder, save_replay_host=clone)) as worker):
        worker.panel = []
        end = worker.collect(1, weights, rollout=Rollout(1, 0, "a" * 64))
    stream = StringIO()
    write_episode_receipts(stream, 1, [{"episodes": end}])
    episodes = sorted(map(json.loads, stream.getvalue().splitlines()), key=lambda e: e["seed"])
    if len(episodes) != 2 or any(e["status"] != "step_limit" or e["steps"] != 12
                                 or e["step_limit_context"]["commands"] != 12 for e in episodes):
        raise ValueError("Expected two capped episodes")
    shard, = folder.glob("g001-actor*.npz")
    with np.load(shard, allow_pickle=False) as data:
        ends = np.flatnonzero(data["step_limit"]).tolist()
        if (ends != [11, 23] or any(k.startswith("step_limit_context") for k in data.files)
                or not all((data[k][ends] == 0).all() for k in ("next_v", "next_macro_v"))
                or not all(data[k][ends].all() for k in ("done", "cut"))
                or not np.allclose(data["reward"][ends], -1, rtol=0, atol=1e-7)):
            raise ValueError("Unexpected cap targets or training fields")
    # Include every stored array, including its type and shape. Ignore zip timestamps.
    with ZipFile(shard) as archive:
        fields = {k: sha256(archive.read(k)).hexdigest() for k in sorted(archive.namelist())}
    return episodes, ends, fields


def run(args):
    from pimc_eval import build_clone_host, lower_priority
    from ppo_actor import MAX_EPISODE, SCHEMA, evaluation_weights
    from ppo_timed import verify_runtime
    from rollout import PATCH_RUNTIME, host

    lower_priority()
    path = args.out.resolve()
    if (path.is_relative_to(MAIN.parent) or path.exists() or path.suffix != ".json"
            or MAX_EPISODE != 3000 or SCHEMA != 13 or PATCH_RUNTIME is None
            or os.getenv("PUBLIC_PREFIGHT_HEAD") != "1" or os.getenv("PUBLIC_COMMIT_SMITH") != "1"):
        raise ValueError("Use a new private report path and the Schema 13 pre-fight actor with committed smith")
    path.parent.mkdir(parents=True, exist_ok=True)

    def guard():
        if not ready(path.parent, args.min_gib):
            raise InterruptedError("Not enough memory or stopped")

    guard()
    ck = digest(args.checkpoint)
    runtime = verify_runtime(PATCH_RUNTIME)
    weights = evaluation_weights(args.checkpoint, "raw")
    with TemporaryDirectory() as work:
        root = Path(work)
        clone = build_clone_host(root, host, runtime=PATCH_RUNTIME)
        guard()
        old, old_ends, old_fields = collect(root / "old", weights, clone, details=False)
        guard()
        new, ends, fields = collect(root / "new", weights, clone, details=True)
    for before, after in zip(old, new, strict=True):
        ctx = after["step_limit_context"].copy()
        board = ctx.pop("combat")
        if (not board["encounter"] or not board["enemies"] or not board["cards"]
                or before != dict(after, step_limit_context=ctx)):
            raise ValueError("Unexpected receipt change or missing combat diagnosis")
    if old_fields != fields or old_ends != ends or ck != digest(args.checkpoint):
        raise ValueError("Mismatched rollout data or changed checkpoint")
    write(path, dict(only_for_test=True, cap=12, positions=ends, episodes=new, runtime=runtime["runtime_sha256"],
                     actor=digest(Path(os.environ["PUBLIC_SCHEMA13_DLL"])), checkpoint=ck,
                     identical_fields=len(fields), fields_sha256=sha256(json.dumps(fields).encode()).hexdigest(),
                     code=digest(Path(__file__))))
    print(f"{len(fields)} identical arrays, cap positions {ends}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--min-gib", type=float, default=6.4)
    run(cli.parse_args())
