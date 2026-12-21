"""Replay pinned public trajectories through Python and native route projections on CPU."""

from collections import Counter
from hashlib import sha256
import json
import struct
from unittest.mock import patch

import numpy as np

from schema14_collect import _sample
from schema14_env import _canonical, _codec
from . import coverage_gate, kickstart, routes
from . import overlap_collect
from .accelerated import FastRows, kernels
from .calc import Facts
from .fast_search import Native
from .manifest import execution_fingerprint
from .native_actor import NativeActor, Staged
from .overlap_collect import project_student, student_event
from .trace import SEEDS
from .route_odds import RouteRows


def check_fields(expected, actual, location):
    if tuple(expected) != tuple(actual):
        raise ValueError(f"Different route order at {location}")
    for root, values in expected.items():
        if tuple(values) != tuple(actual[root]):
            raise ValueError(f"Different route fields at {location}, {root}")
        for field, a in values.items():
            b = actual[root][field]
            if (
                type(a) is not type(b)
                or a != b
                or (isinstance(a, float) and struct.pack("<d", a) != struct.pack("<d", b))
            ):
                raise ValueError(f"{location}, {root}, {field} differs: {a!r} vs {b!r}")


class Reference(FastRows):
    def summaries(self, roots, memory):
        return routes.summaries(self.graph, roots, memory)


class Checked(RouteRows):
    def summaries(self, roots, memory):
        expected = routes.summaries(self.graph, roots, memory)
        previous = self.topology
        with (
            patch.object(routes, "summaries", wraps=routes.summaries) as fallback,
            patch.object(self.native, "route_odds", wraps=self.native.route_odds) as kernel,
        ):
            actual = super().summaries(roots, memory)
        check_fields(expected, actual, self.location)
        graph = _canonical(tuple(self.graph.items()))
        self.calls.append((graph, tuple(roots), memory, fallback.called))
        if memory.odds is not None:
            if fallback.called or not kernel.called:
                raise ValueError(f"Known odds bypassed the native path at {self.location}")
            self.route_counts["known_odds"] += 1
            self.route_counts["topology_reused"] += int(previous is self.topology)
            self.route_counts["suffix_hits"] += self.route_hits
            self.route_counts["suffix_misses"] += self.route_misses
            self.route_counts["fully_reused"] += int(self.route_misses == 0)
        self.route_counts["nodes"] += len(self.graph)
        self.route_counts["roots"] += len(roots)
        self.route_counts["fields"] += sum(map(len, actual.values()))
        self.route_counts["odds_fields"] += sum(
            name.startswith("odds.") for row in actual.values() for name in row
        )
        return actual


def histograms(calls):
    return dict(
        dispatch=Counter("python" if fallback else "native" for _, _, _, fallback in calls),
        baseline_eligibility=Counter(
            "native" if m.fire is not None and m.odds is None and not m.event_only else "python"
            for _, _, m, _ in calls
        ),
        nodes=Counter(len(json.loads(g)) for g, _, _, _ in calls),
        roots=Counter(len(r) for _, r, _, _ in calls),
        calls_per_graph=Counter(Counter(g for g, _, _, _ in calls).values()),
        calls_per_memory=Counter(Counter(m for _, _, m, _ in calls).values()),
        calls_per_graph_memory=Counter(Counter((g, m) for g, _, m, _ in calls).values()),
        calls_per_graph_roots_memory=Counter(Counter((g, r, m) for g, r, m, _ in calls).values()),
    )


def actor_from_student():
    import torch
    from .overlap_runner import SHAPES, snapshot
    from .packed_model import PackedSchema15Model

    torch.set_num_threads(1)
    model = PackedSchema15Model(SHAPES[1], bf16=True)
    kickstart.initialize(model, kickstart.STUDENT)
    return NativeActor(snapshot(model, SHAPES[1], 0))


def replay(combat=False):
    """Teacher picks advance the trace. Matched independent PCG64 draws test the policy."""
    rows = coverage_gate.panel()
    actor = actor_from_student()
    if not actor.bf16:
        raise ValueError("Expected the pinned BF16 actor")
    counts = Counter()
    calls = []
    transcript = sha256()
    if combat:
        from .combat_projection import project as fused
    for lane, seed in enumerate(SEEDS):
        history = routes.RouteHistory()
        caches = Reference(_codec().json.encode), Checked(_codec().json.encode)
        caches[1].route_counts = counts
        caches[1].calls = calls
        rngs = [np.random.default_rng(141 + lane) for _ in caches]
        previous = None
        search = Native(solve=kernels().solve)
        for step, row in enumerate(r for r in rows if r["seed"] == seed):
            location = seed, step
            caches[1].location = location
            if row["teacher"]["steps"] != step or (step and row["key"] != previous):
                raise ValueError(f"Broken trace at {location}")
            state = row["teacher"]["state"]
            phase = state["decision"]
            if phase != "combat_play":
                history.observe(state)
            facts = Facts(search=search)
            if phase in ("map_select", "rest_site"):
                facts = Facts(search=search, memory=history.memory, boss=history.boss)
            if phase == "map_select":
                counts["map_menus"] += 1
                counts["forced_maps"] += int(len(row["actions"]) == 1)
            view = student_event(row["state"]) if phase == "event_choice" else row["state"]
            pair = []
            for cache, rng in zip(caches, rngs, strict=True):
                project = fused if combat and cache is caches[1] else overlap_collect.project
                with patch.object(overlap_collect, "project", project):
                    decision = project_student(
                        view,
                        row["actions"],
                        selection_source=row["source"],
                        calculate=True,
                        facts=facts,
                        cache=cache,
                    )
                if any(a is not b for a, b in zip(decision.bindings, row["actions"], strict=True)):
                    raise ValueError(f"Binding identity changed at {location}")
                packed = Staged.accelerated(decision, cache)
                data = tuple(a.tobytes() for a in packed.arrays)
                scores = actor.predict([packed])
                logits = scores.logits[0]
                if not scores.legal.all() or not np.isfinite(logits).all():
                    raise ValueError(f"Invalid actor output at {location}")
                pick, logp = _sample(logits, rng)
                pair.append(
                    (
                        decision,
                        data,
                        logits.tobytes(),
                        struct.pack("<id", pick, logp),
                        _canonical(rng.bit_generator.state),
                    )
                )
            if pair[0] != pair[1]:
                raise ValueError(
                    f"Projection, staging, logits, action or RNG changed at {location}"
                )
            for value in (*pair[0][1], *pair[0][2:]):
                transcript.update(struct.pack("<Q", len(value)))
                transcript.update(value)
            counts["decisions"] += 1
            counts["logits"] += len(logits)
            history.advance(state, row["actions"][row["pick"]], row["after"])
            previous = row["after_key"]
    if (
        counts["decisions"] != 405
        or counts["map_menus"] != 23
        or counts["known_odds"] != 23
        or counts["odds_fields"] != 152
    ):
        raise ValueError(f"Incomplete public map coverage {counts}")
    return dict(
        corpus=coverage_gate.CORPUS,
        combat=combat,
        student=kickstart.SHA256,
        execution_fingerprint=execution_fingerprint(),
        seeds=SEEDS,
        counts=counts,
        histograms=histograms(calls),
        transcript_sha256=transcript.hexdigest(),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combat", action="store_true")
    print(json.dumps(replay(parser.parse_args().combat), indent=2))
