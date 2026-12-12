"""Optional PIMC search processes. Each game and its native workspace stay on one lane."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
import json
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
import traceback


def validate(budget, processes):
    if not 1 <= processes <= budget.lanes:
        raise ValueError("Choose between one search process and the number of lanes")
    if processes > 1 and (budget.batch_size != 1 or not budget.stream_lanes or budget.beam_depth):
        raise ValueError("Multiple search processes require streaming lanes, batch size 1 and no beam")


def _merge_choices(target, incoming):
    """Merge only paths in the same root's public greedy-choice tree."""
    pending = [(target, incoming)]
    while pending:
        known, fresh = pending.pop()
        for key, branch in fresh.items():
            previous = known.get(key)
            if previous is None:
                known[key] = branch
            elif previous[0] != branch[0]:
                raise ValueError("PIMC processes disagreed on a shared public prefix")
            else:
                pending.append((previous[1], branch[1]))


def _send_error(pipe, error):
    detail = traceback.format_exc()
    try:
        # Distinguish a failed clone from an invariant violation. The latter must
        # fail the comparison even if the parent normally skips failed clones.
        try:
            from rollout import native
        except ImportError:
            pipe.send(("error", detail))
            return
        if isinstance(error, native.NativeError):
            pipe.send(("clone", str(error)))
        elif isinstance(error, json.JSONDecodeError):
            pipe.send(("decode", (error.msg, error.doc, error.pos)))
        elif isinstance(error, TimeoutError):
            pipe.send(("timeout", str(error)))
        else:
            pipe.send(("error", detail))
    except OSError:
        pass


def _lane(pipe, lane, inference, warmup_ms):
    from pimc_v2 import Profile, resume

    inference = copy(inference)
    profile = inference.profile = lane.profile = Profile()
    root = None
    try:
        pipe.send(("ready", warmup_ms))
        while True:
            incoming, job, horizon, prefixes, trace = pipe.recv()
            if incoming is not None:
                root = incoming
                lane.cached_root = None
            profile.samples.clear()
            path = lane.rollout(root, *job, horizon, trace, prefixes=prefixes)
            response = None
            while True:
                done, result = resume(path, response)
                if done:
                    break
                response, = inference.run([result])
            pipe.send(("score", (result, prefixes, dict(profile.samples), trace)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        _send_error(pipe, error)
    finally:
        pipe.close()


def _group(pipes, checkpoint, budget, directory, priority):
    # The parent has already pinned the runtime, private actor DLL and schema
    # before spawning. Inherit those choices, including custom --actor-dll.
    worker = None
    try:
        from pimc_v2 import Worker
        if priority == "below_normal":
            from pimc_eval import lower_priority
            lower_priority()
        worker = Worker(checkpoint, replace(budget, lanes=len(pipes)), directory, priority)
        lanes = worker.search_lanes()
        with ThreadPoolExecutor(max_workers=len(pipes)) as executor:
            startup = worker.profile.samples["lane_warmup_ms"]
            futures = [executor.submit(_lane, pipe, lane, worker.inference, elapsed)
                       for pipe, lane, elapsed in zip(pipes, lanes, startup, strict=True)]
            for future in futures:
                future.result()
    except Exception as error:
        for pipe in pipes:
            _send_error(pipe, error)
    finally:
        for pipe in pipes:
            pipe.close()
        if worker is not None:
            worker.close()


def _receive(pipe, expected):
    try:
        kind, payload = pipe.recv()
    except (EOFError, OSError) as exc:
        raise RuntimeError("PIMC search process closed its pipe") from exc
    if kind == expected:
        return payload
    if kind == "clone":
        from rollout import native
        raise native.NativeError(payload)
    if kind == "timeout":
        raise TimeoutError(payload)
    if kind == "decode":
        raise json.JSONDecodeError(*payload)
    raise RuntimeError(f"PIMC search process failed ({kind}): {payload}")


class ProcessLanes:
    """Assign whole rollouts to whichever isolated lane becomes ready next."""

    def __init__(self, checkpoint, budget, directory, priority, processes):
        validate(budget, processes)
        self.pipes = []
        self.processes = []
        self.warmup_ms = []
        ctx = get_context("spawn")
        groups = []
        try:
            size, extra = divmod(budget.lanes, processes)
            for index in range(processes):
                folder = Path(directory) / f"search-{index}"
                folder.mkdir(parents=True, exist_ok=True)
                count = size + int(index < extra)
                parents, children = zip(*(ctx.Pipe() for _ in range(count)), strict=True)
                groups.append(parents)
                self.pipes.extend(parents)
                child = ctx.Process(target=_group, args=(children, checkpoint, budget, folder, priority))
                try:
                    child.start()
                    self.processes.append(child)
                finally:
                    for pipe in children:
                        pipe.close()
            # Distribute short stages across groups even with uneven sizes.
            self.pipes = [group[i] for i in range(len(groups[0])) for group in groups if i < len(group)]
            for pipe in self.pipes:
                if not pipe.poll(120):
                    raise TimeoutError("PIMC search process did not warm up")
                self.warmup_ms.append(_receive(pipe, "ready"))
        except BaseException:
            self.close()
            raise

    def close(self):
        # On failure there can be other rollouts in flight. Drop all endpoints
        # before joining so their replies cannot block or enter another search.
        for pipe in self.pipes:
            pipe.close()
        self.pipes.clear()
        for child in self.processes:
            child.join()
            child.close()
        self.processes.clear()

    def evaluate(self, root, jobs, budget, profile, prefixes, loaded, traces):
        if not self.pipes:
            raise RuntimeError("PIMC process group has already been closed")
        # The root feature row may hold a borrowed view and no lane reads it.
        export = replace(root, row=None)
        scores = [None] * len(jobs)
        pending = iter(enumerate(jobs))
        active = {}

        def submit(pipe):
            item = next(pending, None)
            if item is None:
                return
            index, job = item
            pipe.send((None if pipe in loaded else export, job, budget, prefixes, [] if traces is not None else None))
            loaded.add(pipe)
            active[pipe] = index

        try:
            for pipe in self.pipes:
                submit(pipe)
            while active:
                ready = wait(list(active), timeout=120)
                if not ready:
                    raise TimeoutError("PIMC processes did not return a rollout")
                for pipe in ready:
                    index = active.pop(pipe)
                    score, choices, samples, trace = _receive(pipe, "score")
                    scores[index] = score
                    _merge_choices(prefixes, choices)
                    submit(pipe)
                    for name, values in samples.items():
                        profile.samples[name].extend(values)
                    if traces is not None:
                        traces.setdefault(jobs[index], []).extend(trace)
        except BaseException:
            self.close()
            raise
        return scores
