"""Exclusive Python timings, measured on the production training actor."""

from collections import Counter
from functools import wraps
import json
import queue
from threading import get_ident
from time import perf_counter
from unittest.mock import patch


def profile_worker(worker):
    @wraps(worker)
    def wrapped(index, folder, pipe, panel, resumed):
        import ppo_actor
        import ppo_timed
        import rollout
        import schema10_features
        is_native = __import__("os").getenv("PUBLIC_SCHEMA10_INFERENCE") == "native"
        if is_native:
            import schema10_native

        actor = ppo_timed.TimedActor
        timings = {}

        def measure(fn, category):
            @wraps(fn)
            def timed(*args, **kwargs):
                counts = timings.setdefault(get_ident(), Counter())
                before = sum(counts.values())
                start = perf_counter()
                try:
                    return fn(*args, **kwargs)
                finally:
                    counts[category] += perf_counter() - start - (sum(counts.values()) - before)
            return timed

        decode = measure(json.loads, "json_loads")

        def read(session):
            try:
                line = session.responses.get(timeout=session.timeout)
            except queue.Empty:
                raise TimeoutError("Native RPC deadline exceeded") from None
            if line is None:
                raise rollout.native.NativeError("Native stdout closed")
            return decode(line)

        class ProfiledActor(actor):
            def collect(self, *args, **kwargs):
                timings.clear()
                start = perf_counter()
                result = super().collect(*args, **kwargs)
                record = dict(version=args[0], actor=index, seconds=perf_counter() - start,
                              lane_seconds=sum(timings.values(), Counter()))
                with (folder.parent / f"profile-actor{index:02}.jsonl").open("a") as log:
                    print(json.dumps(record), file=log)
                return result

        session = rollout.PrivateSession
        if is_native:
            dll = schema10_native.library()
            dll.schema10_forward = measure(dll.schema10_forward, "c_forward")

        with (
            patch.object(ppo_timed, "TimedActor", ProfiledActor),
            patch.object(session, "_request", measure(session._request, "host_ipc_other")),
            patch.object(session, "_read", read),
            patch.object(rollout.native, "digest", measure(rollout.native.digest, "digest")),
            patch.object(rollout.Rollout, "features", measure(rollout.Rollout.features, "encode")),
            patch.object(ppo_actor, "infer_np", measure(ppo_actor.infer_np, "infer_total")),
            patch.object(schema10_features, "board_groups", measure(schema10_features.board_groups, "board_groups")),
            patch.object(schema10_features, "encode_board", measure(schema10_features.encode_board, "encode_board")),
        ):
            return worker(index, folder, pipe, panel, resumed)

    return wrapped
