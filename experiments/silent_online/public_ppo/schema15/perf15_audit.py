"""Private route-only, 24-lane redundancy probes. No change to production dispatch."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from time import perf_counter_ns

from . import collection_audit as audit
from . import collection_probe as probe
from . import overlap_collect as oc
from . import overlap_profile
from . import overlap_runner as runner
from .collection_probe import Overlay, replace
from .manifest import HERE
from .projection import PILES
from .route_odds import RouteRows

# A generation is the concurrent collector, not the input to the current learner.
MODES = ("off",) * 4 + (
    "off",
    "time",
    "reuse",
    "off",
    "detail",
    "cache",
    "time",
    "off",
    "reuse",
    "alloc",
    "time",
    "off",
    "cache",
    "detail",
    "off",
)


def inputs(staged):
    x = staged.input
    history = int((staged.nodes["kind"] >= 3).sum()) - x.menu
    return x.records, x.priors, x.board, x.menu, history


def sections(student, state):
    """Conservative whole-section candidates for avoiding repeated key construction."""
    cache, player = student.cache, state["player"]
    encode = cache.encode
    addr = cache.addresses
    parts = {
        "deck_pool_item": player.get("deck") or (),
        "hand": state.get("hand") or (),
        **{role: state.get(role) or () for role in PILES},
        "inventory": (
            player.get("potions"),
            player.get("potion_slots"),
            player.get("relics"),
            len(state.get("enemies") or ()),
        ),
        "enemy": state.get("enemies") or (),
        "past_rows": state.get("public_combat_history") or (),
    }
    return {k: (None if k in ("past_rows", "enemy") else addr, encode(v)) for k, v in parts.items()}


class Profile(probe.AuditProfile):
    def begin(self):
        super().begin()
        if self.mode == "reuse":
            from .perf15_reuse import Reuse

            self.measure = Reuse()
            observe = oc.Student._observe
            hist, counts = Counter(), Counter()
            previous, groups = {}, Counter()
            self.result.update(shapes=hist, jobs=counts, sections=groups)

            def observed(student, *args, **kwargs):
                result = observe(student, *args, **kwargs)
                job = result[1]
                if job is not None:
                    _, position, d, staged = job
                    counts["total"] += 1
                    if staged is None:
                        counts["forced"] += 1
                    else:
                        hist[",".join(map(str, inputs(staged)))] += 1
                    # Vary the burst offset across generations, hold all 24 lanes.
                    offset = 128 if self.index == 6 else 640
                    if offset <= position % 1024 < offset + 128:
                        state = student._frame.state
                        key = (student._trajectory, student._step, position)
                        earlier = previous.pop(student.lane, None)
                        if state["decision"] == "combat_play" and not state.get("combat_state"):
                            current = sections(student, state)
                            if earlier and earlier[0] == (key[0], key[1] - 1, key[2] - 1):
                                groups["adjacent"] += 1
                                for name, value in current.items():
                                    groups[name] += int(value == earlier[1][name])
                                groups["all"] += int(current == earlier[1])
                            previous[student.lane] = key, current
                        self.measure.observe(
                            student.lane,
                            d,
                            staged,
                            trajectory=student._trajectory,
                            step=student._step,
                            phase=state["decision"],
                            position=position,
                            turn=state.get("round"),
                        )
                return result

            replace(self.hooks, oc.Student, "_observe", observed)
        elif self.mode == "cache":
            from .perf15_cache import install

            self.measure = install(self.hooks)
        elif self.mode == "detail":
            # Parent's off mode disabled native timing. Restore it for this window.
            self.hooks.close()
            self.timed()
            self.details()

    def finish(self, generation, rows, barrier):
        if self.mode in ("reuse", "cache"):
            self.result[self.mode] = self.measure.report()
            self.measure = None
        super().finish(generation, rows, barrier)

    def allocations(self):
        import schema14_collect
        from schema14_aux_labels import Trace

        super().allocations()
        for owner, attr, key, offset in (
            (schema14_collect, "Decision", "decision_row", 41),
            (oc, "Observation", "observation", 39),
            (Trace, "raw", "trace_raw", 63),
            (Trace, "after", "trace_after", 81),
        ):
            replace(
                self.hooks, owner, attr, self.alloc.wrap(getattr(owner, attr), key, 128, offset)
            )
        for lane in self.lanes.values():
            wire = lane.env._host._wire
            replace(self.hooks, wire, "choice", self.alloc.wrap(wire.choice, "decode", 128, 99))

    def timed(self):
        super().timed()
        import schema14_collect
        import schema14_private

        def hook(owner, method, label):
            replace(self.hooks, owner, method, self.clock.wrap(getattr(owner, method), label))

        for owner, method, label in (
            (schema14_collect, "Decision", "decision_row"),
            (oc, "Observation", "observation"),
            (schema14_private.PrivateRecord, "inputs", "private_inputs"),
            (oc.Lane, "_decision", "public_state"),
            (oc.FastRows, "summaries", "routes"),
        ):
            hook(owner, method, label)
        for lane in self.lanes.values():
            h = lane.env._host
            replace(
                self.hooks,
                h,
                "_rows",
                Overlay(h._rows, consume=self.clock.wrap(h._rows.consume, "row_consume")),
            )

        # The scorer thread is created on Scorer construction and drained at close.
        init, close = oc.Scorer.__init__, oc.Scorer.close
        threads = self.process.threads
        ids = set()

        def start(scorer, *args):
            before = {t.id for t in threads()}
            init(scorer, *args)
            ids.update(t.id for t in threads() if t.id not in before)

        def finish(scorer):
            entries = [t.user_time + t.system_time for t in threads() if t.id in ids]
            if len(entries) == 1:
                self.result["actor_cpu_s"] = entries[0]
            return close(scorer)

        replace(self.hooks, oc.Scorer, "__init__", start)
        replace(self.hooks, oc.Scorer, "close", finish)
        wait = oc.ScoreQueue.wait
        waits = Counter()
        self.result["wait_10us"] = waits

        def drain(queue):
            if queue.pending is None:
                return wait(queue)
            before = perf_counter_ns()
            result = wait(queue)
            waits[(perf_counter_ns() - before) // 10_000] += 1
            return result

        replace(self.hooks, oc.ScoreQueue, "wait", drain)

    def details(self):
        # Split projection by family, keeping the innermost elapsed time exclusive.
        clock = self.clock
        cls = oc.FastRows
        for method in (
            "context",
            "enemy",
            "hand",
            "history",
            "past_rows",
            "player",
            "pool",
            "combat_menu",
            "validate",
        ):
            original = getattr(cls, method)

            def measured(*a, fn=original, key=method, **kw):
                if clock.current in (
                    "combat_projection",
                    "other_projection",
                    "combat_post",
                    "other_post",
                ):
                    name = clock.current + "/" + key
                    return clock.wrap(fn, name)(*a, **kw)
                return fn(*a, **kw)

            replace(self.hooks, cls, method, measured)
        projectors = cls.projectors

        def build(cache, refs):
            get, pile = projectors(cache, refs)

            def one(raw, role, *args, **kwargs):
                return clock.wrap(get, clock.current + "/" + role)(raw, role, *args, **kwargs)

            def many(cards, role, refs):
                return clock.wrap(pile, clock.current + "/" + role)(cards, role, refs)

            return one, many

        replace(self.hooks, cls, "projectors", build)
        # Production binds the same checked host encoder to an episode on creation.
        for lane in self.lanes.values():
            original = lane.encode_actions
            wrapped = clock.wrap(original, "host_encoder")
            replace(self.hooks, lane, "encode_actions", wrapped)
            cache = getattr(lane, "cache", None)
            if cache is not None:
                replace(self.hooks, cache, "encode_actions", wrapped)
            self.hooks.callback(restore_encoder, lane, original)


def restore_encoder(lane, original):
    # A reset during this generation may have constructed a new FastRows.
    if getattr(lane, "cache", None) is not None:
        lane.cache.encode_actions = original


def worker(*args):
    with ExitStack() as stack:
        replace(stack, oc, "FastRows", RouteRows)
        replace(stack, probe, "MODES", MODES)
        replace(stack, overlap_profile, "Profile", Profile)
        oc.worker(*args)


def launch(name):
    if HERE.resolve().parent.parent != runner.ROOT.resolve() or not hasattr(
        oc.kernels(), "route_odds"
    ):
        raise ValueError("Stage a private native odds build first")
    if hasattr(oc.kernels(), "combat_project"):
        raise ValueError("Use the route-only binary")
    folder = audit.destination(runner.ROOT, name)
    code = ["perf15_audit.py", "perf15_reuse.py", "perf15_cache.py"]
    hashes = {k: hashlib.sha256((HERE / k).read_bytes()).hexdigest() for k in code}
    with ExitStack() as stack:
        replace(stack, runner, "worker", worker)
        replace(stack, audit, "MODES", MODES)
        audit.launch(name)
    if hashes != {k: hashlib.sha256((HERE / k).read_bytes()).hexdigest() for k in code}:
        raise ValueError("Probe source changed")
    (folder / "audit.json").write_text(
        json.dumps(dict(modes=MODES, sha256=hashes)), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    launch(parser.parse_args().name)
