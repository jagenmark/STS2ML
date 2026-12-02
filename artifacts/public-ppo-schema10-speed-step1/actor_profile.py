"""Exclusive wall-time measurements on each of the 24 actor lanes."""

from collections import Counter
from functools import wraps
import json
import shutil
from threading import get_ident
from time import perf_counter
from unittest.mock import patch


def profile_worker(index, folder, pipe, panel, resumed):
    import ppo_actor
    import ppo_timed
    import rollout
    import schema10_model

    original = ppo_timed.worker
    actor = ppo_timed.TimedActor
    timings = {}
    calls = {}

    def measure(fn, category):
        @wraps(fn)
        def timed(*args, **kwargs):
            thread = get_ident()
            counts = calls.setdefault(thread, Counter())
            times = timings.setdefault(thread, Counter())
            before = sum(times.values())
            start = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                times[category] += perf_counter() - start - (sum(times.values()) - before)
                counts[category] += 1
        return timed

    class ProfiledActor(actor):
        def collect(self, version, weights):
            timings.clear()
            calls.clear()
            start = perf_counter()
            result = super().collect(version, weights)
            record = dict(version=version, actor=index, seconds=perf_counter() - start,
                          lane_seconds=sum(timings.values(), Counter()),
                          calls=sum(calls.values(), Counter()))
            with (folder.parent / f"profile-actor{index:02}.jsonl").open("a") as log:
                print(json.dumps(record), file=log)
            if version == 1755:
                dest = f"g{version}-actor{index:02}.npz"
                shutil.copyfile(folder / dest, folder.parent / "shards" / dest)
            return result

    with (
        patch.object(ppo_timed, "TimedActor", ProfiledActor),
        patch.object(rollout.PrivateSession, "_request", measure(rollout.PrivateSession._request, "host_ipc")),
        patch.object(rollout.Rollout, "features", measure(rollout.Rollout.features, "encode")),
        patch.object(ppo_actor, "infer_np", measure(ppo_actor.infer_np, "numpy")),
        patch.object(schema10_model, "collate", measure(schema10_model.collate, "collate")),
    ):
        return original(index, folder, pipe, panel, resumed)
