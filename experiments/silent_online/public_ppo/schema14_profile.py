"""Opt-in PERF-06 timings for one local Schema 14 run. No game inputs are recorded.

Discard collection 1 (startup), record collections 2 through 15. Worker hooks
are scoped to the otherwise single-threaded, spawned worker, never the learner.
Times in ns. Do not sum inclusive and nested intervals or the overlapping jobs.
"""
from collections import Counter
from contextlib import contextmanager, ExitStack
import gc
import json
from time import perf_counter_ns as now, process_time_ns


def reserve(directory):
    from schema14_cpu import private_dir
    output = private_dir(directory) / "profile"
    try:
        output.mkdir()
    except FileExistsError:
        # A supervisor can recycle a segment with the same environment.
        # Consume this request only once, even after an interrupted sample.
        if output.is_dir():
            return None
        raise
    return output


def active(seq):
    return 2 <= seq <= 15


class Times:
    def __init__(self, path, seq, group, version, count):
        self.path = path / f"{group}-{seq:02}.json"
        self.elapsed, self.calls = Counter(), Counter()
        self.data = dict(group=group, sequence=seq, version=version, count=count,
                         elapsed=self.elapsed, calls=self.calls)
        self.cpu = process_time_ns()
        self.data["start"] = now()

    def observe(self, label, duration):
        self.calls[label] += 1
        self.elapsed[label] += duration

    def timed(self, label, fn):
        def measured(*args, **kwargs):
            start = now()
            result = fn(*args, **kwargs)
            self.observe(label, now() - start)
            return result
        return measured

    def finish(self):
        self.data.update(end=now(), process_cpu=process_time_ns() - self.cpu)
        with self.path.open("x", encoding="utf-8") as file:
            json.dump(self.data, file, allow_nan=False, separators=(",", ":"))

    def receiver(self, receive):
        arrivals = self.data["arrivals"] = []

        def measured(conn, item, seq, indices, behavior, count, **kwargs):
            start = now()
            result = receive(conn, item, seq, indices, behavior, count, **kwargs)
            end = now()
            arrivals.append(dict(group=indices[0], start=start, end=end, size=sum(item[2])))
            self.observe("receive_decode", end-start)
            return result
        return measured


def _swap(stack, obj, key, value):
    # Restore exactly, including attributes normally provided on the class.
    if key in vars(obj):
        stack.callback(setattr, obj, key, getattr(obj, key))
    else:
        stack.callback(delattr, obj, key)
    setattr(obj, key, value)


def _host(stack, times, host, lane):
    from psutil import NoSuchProcess, Process

    proc = Process(host._proc.pid)

    def engine_cpu():
        try:
            usage = proc.cpu_times()
        except NoSuchProcess:
            # A verified host replacement can retire this PID mid-sample.
            info["retired"] = True
            return info["cpu_start"]
        return round((usage.user + usage.system) * 1e9)

    info = dict(lane=lane, pid=host._proc.pid, cpu_start=0,
                prefix_commands=0, prefix_cpu=0, prefix_calls=0, save_cpu=0, capture_cpu=0)
    info["cpu_start"] = engine_cpu()
    times.data["hosts"].append(info)
    send, receive = host._send, host._receive
    pending = None

    def start(payload):
        nonlocal pending
        history = payload.get("history") if payload["cmd"] == "training_restore" else None
        kind = "prefix" if history else "reset" if payload["cmd"] == "training_restore" else "other"
        if payload["cmd"] == "save_restore":
            kind = "save"
        elif payload["cmd"] == "write_continue_save" and payload.get("capture_melted_counters"):
            kind = "capture"
        cpu = engine_cpu() if kind in ("prefix", "save", "capture") else 0
        t = now()
        result = send(payload)
        done = now()
        times.observe(kind + "_send", done - t)
        pending = kind, done, cpu
        if history:
            info["prefix_commands"] += len(history)
        return result

    def complete(*args, **kwargs):
        nonlocal pending
        kind, sent, cpu = pending
        t = now()
        result = receive(*args, **kwargs)
        done = now()
        times.observe(kind + "_receive", done - t)
        if kind in ("prefix", "save", "capture"):
            info[kind + "_cpu"] += engine_cpu() - cpu
            times.observe(kind + "_intervening", t - sent)
            if kind == "prefix":
                info["prefix_calls"] += 1
        info["last_receive"] = done
        pending = None
        return result

    _swap(stack, host, "_send", start)
    _swap(stack, host, "_receive", complete)
    if host._reader is None:
        pipe = host._proc.stdout
        read = pipe.readline

        def readline(*args, **kwargs):
            t = now()
            line = read(*args, **kwargs)
            times.observe(pending[0] + "_pipe", now() - t)
            return line

        _swap(stack, pipe, "readline", readline)
    return lambda: info.update(cpu=engine_cpu() - info.pop("cpu_start"))


@contextmanager
def worker(path, seq, lanes, count, encoder, behavior):
    import schema14_collect as collect
    import schema14_env as env
    import schema14_workers as workers

    times = Times(path, seq, min(lanes), behavior.version, count)
    times.data["candidate"] = hasattr(encoder, "encode_actions")
    times.data["single"] = hasattr(encoder, "training_single")
    times.data["hosts"] = []
    cache = getattr(lanes[min(lanes)].practice, "cache", None)
    if cache is not None:
        before = cache.stats.copy()
    with ExitStack() as stack:
        def watch(obj, attr, label):
            _swap(stack, obj, attr, times.timed(label, getattr(obj, attr)))

        def collection(phase, info):
            if phase == "start":
                started[0] = now()
            elif started[0]:
                times.observe(f"gc_{info['generation']}", now() - started[0])

        started = [0]
        gc.callbacks.append(collection)
        stack.callback(gc.callbacks.remove, collection)
        done = [_host(stack, times, lane.env._host, i) for i, lane in lanes.items()]
        watch(encoder.compiled, "encode_public", "public")
        watch(encoder if hasattr(encoder, "encode_actions") else collect, "encode_actions", "actions")
        watch(type(encoder), "__call__", "matrix")
        # A compiled queue binds the DLL pointer directly. Never replace
        # that pointer with a Python timer in an overlapped measurement.
        import os
        if os.getenv("STS2_S14_OVERLAP_NATIVE") != "1":
            watch(behavior.actor._dll, "schema14_single", "native")
        else:
            times.data["overlap_native"] = True
        if times.data["single"]:
            watch(encoder, "training_single", "single")
        watch(collect, "_sample", "sampling")
        watch(env.Lane, "_fingerprint", "fingerprint")
        watch(env, "legal_actions", "legal")
        watch(collect.Collector, "checkpoint", "checkpoint")
        watch(workers, "encode", "shard")
        times.data["ready"] = now()
        yield times
        if cache is not None:
            times.data["saves"] = dict(cache.stats - before)
            times.data["saves"]["peak_text_bytes"] = cache.stats["peak_text_bytes"]
        for finish in done:
            finish()
    times.finish()
