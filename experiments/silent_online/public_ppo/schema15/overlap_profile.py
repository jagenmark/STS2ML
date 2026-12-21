"""Opt-in per-group wall clocks. Install only in a dedicated diagnostic worker."""

from collections import Counter
import cProfile
import gc
import json
import os
from time import perf_counter_ns as now
from unittest.mock import patch

import psutil

from . import overlap_collect as oc


def Profile(stack, lanes, conn, path):
    """Keep the original group profile unless the isolated audit opts in."""
    if os.getenv("S15_PROFILE_AUDIT") == "1":
        from .collection_probe import AuditProfile

        return AuditProfile(stack, lanes, conn, path)
    return GroupProfile(stack, lanes, conn, path)


class GroupProfile:
    def __init__(self, stack, lanes, conn, path):
        self.path = path
        self.hosts = [psutil.Process(c.env._host._proc.pid) for c in lanes.values()]
        self.times = Counter()
        self.calls = Counter()
        self.stride = int(os.getenv("S15_PROFILE_STRIDE", "0"))
        self.sample = cProfile.Profile() if self.stride else None
        self.index = 0

        def hook(owner, method, name, request=None):
            fn = getattr(owner, method)

            def timed(*args, **kwargs):
                if name == "send":
                    request["cmd"] = args[0].get("action") or args[0]["cmd"]
                start = now()
                result = fn(*args, **kwargs)
                elapsed = now() - start
                self.times[name] += elapsed
                self.calls[name] += 1
                if name == "receive_decode":
                    key = "rpc_" + request.get("cmd", "other")
                    self.times[key] += elapsed
                    self.calls[key] += 1
                return result

            stack.enter_context(patch.object(owner, method, timed))

        original = oc.project

        def project(*args, **kwargs):
            dispatch = kwargs.pop("on_projected", None)

            def boundary():
                nonlocal mid, projected
                projected = now()
                if dispatch:
                    dispatch()
                mid = now()

            start = mid = projected = now()
            self.index += 1
            if self.sample and self.index % self.stride == 0:
                result = self.sample.runcall(original, *args, **kwargs, on_projected=boundary)
            else:
                result = original(*args, **kwargs, on_projected=boundary)
            self.times["calc"] += now() - mid
            self.times["projection"] += projected - start
            return result

        stack.enter_context(patch.object(oc, "project", project))
        for c in lanes.values():
            h = c.env._host
            request = {}
            hook(h, "_send", "send", request)
            hook(h, "_receive", "receive_decode", request)
            hook(h._wire, "choice", "decode")
        hook(oc.Lane, "_publish", "frame")
        hook(oc.Staged, "accelerated", "pack")
        hook(oc.ForestBlock, "__init__", "forest")
        hook(oc.Shards, "add", "shard")
        hook(oc.ScoreQueue, "wait", "score_wait")
        hook(conn, "send", "ipc")
        hook(oc, "summarize", "summary")
        gc.callbacks.append(self.gc)
        stack.callback(gc.callbacks.remove, self.gc)

    def gc(self, phase, info):
        if phase == "start":
            self.gc_start = now()
        else:
            self.times["gc"] += now() - self.gc_start
            self.calls["gc"] += 1

    def host_seconds(self):
        return sum(sum(p.cpu_times()[:2]) for p in self.hosts)

    def begin(self):
        self.times.clear()
        self.calls.clear()
        self.cpu = self.host_seconds()
        self.start = now()

    def finish(self, generation, rows, barrier):
        wall = now() - self.start
        self.times["barrier"] = barrier
        self.times["loop_other"] = wall - sum(
            t
            for key, t in self.times.items()
            if key not in ("gc", "inference", "decode") and not key.startswith("rpc_")
        )
        self.times["host_cpu"] = (self.host_seconds() - self.cpu) * 1e9
        result = dict(
            generation=generation,
            rows=rows,
            seconds=wall / 1e9,
            us_per_row={k: v / (rows * 1000) for k, v in self.times.items()},
            calls=self.calls,
            private=psutil.Process().memory_info().private,
        )
        with self.path.open("a", encoding="utf8") as f:
            print(json.dumps(result), file=f)
        if self.sample:
            self.sample.dump_stats(str(self.path.with_suffix(".prof")))
