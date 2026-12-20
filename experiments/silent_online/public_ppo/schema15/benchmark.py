"""Warm, single-threaded CPU qualification on the hash-locked host panel."""

from math import ceil
from .calc_combat import coupled_search
from statistics import fmean
from time import perf_counter_ns

from schema14_calc import vocabulary
from schema14_cpu import ART as RUNTIME, configure
from schema14_env import _canonical, _codec
from schema14_macro import MapMemory
from schema14_packed import Encoder
from schema14_sequence_lane import project as extensions

from .coverage_gate import guard, panel, CORPUS, ORACLE
from .projection import project
from .staging import stage
from .fast_search import Native
from .calc import Facts
from .manifest import execution_fingerprint
from .accelerated import FastRows, HERE, kernels
from .dispatch import current


class Control:
    def __init__(self):
        vocab, _ = vocabulary()
        self.encoder = Encoder(vocab)
        configure(self.encoder, vocab, RUNTIME / "perf06-s14-20261216-opt4-mode")
        self.memory = MapMemory()

    def sequence_state(self, state):
        return self.preview

    event_state = sequence_state

    def __call__(self, row):
        state = row["teacher"]["state"]
        self.preview = row["state"]
        if not row["teacher"]["steps"]:
            self.memory = MapMemory()
        encoder = self.encoder
        start = perf_counter_ns()
        public = encoder.compiled.encode_public(state)
        public["mode"] = 1
        menu = encoder.encode_actions(state, row["actions"], public)
        projected = perf_counter_ns()
        if public["macro"]:
            menu = self.memory.project(state, public, menu)
        public, menu = extensions(self, state, public, menu, curses=True, events=True, calc=True)
        enriched = perf_counter_ns()
        batch = encoder(public, menu)
        stop = perf_counter_ns()
        if tuple(menu["bindings"]) != row["actions"] or not batch:
            raise ValueError("Control menu drift")
        self.memory.advance(state, row["actions"][row["pick"]], row["after"])
        return public["macro"], len(public["records"]), (start, projected, enriched, stop)


def student(row, *, cache=None, facts=None):
    times = []

    def boundary():
        times.append(perf_counter_ns())

    start = perf_counter_ns()
    d = project(
        row["state"],
        row["actions"],
        selection_source=row["source"],
        calculate=True,
        on_projected=boundary,
        cache=cache,
        facts=facts,
    )
    enriched = perf_counter_ns()
    # Sparse values and validity plus immutable identity tags, links and ownership in d.
    if hasattr(cache, "pack_decision"):
        batch = cache.pack_decision(d)
    else:
        pack = cache.pack if cache else stage
        batch = pack(r.live for root in (*d.board, *d.menu) for r in root.walk())
    stop = perf_counter_ns()
    if tuple(d.bindings) != row["actions"] or not batch.layouts:
        raise ValueError("Student menu drift")
    return d.macro, len(d.board), (start, *times, enriched, stop)


def stats(samples):
    result = {}
    for name, macro in (("combat", False), ("macro", True), ("overall", None)):
        subset = [(n, t) for m, n, t in samples if macro is None or macro == m]
        durations = [
            ((b - a) / 1000, (c - b) / 1000, (d - c) / 1000, (d - a) / 1000)
            for _, (a, b, c, d) in subset
        ]
        summary = result[name] = dict(
            n=len(subset),
            board_mean=fmean(n for n, _ in subset),
            board_max=max(n for n, _ in subset),
        )
        for stage_name, values in zip(
            ("projection", "calc", "packing", "total"), zip(*durations), strict=True
        ):
            summary[stage_name] = dict(
                mean=fmean(values), p99=sorted(values)[ceil(0.99 * len(values)) - 1]
            )
    return result


def qualify(rows, fast):
    """Compare every typed field, reason, witness, expansion count and CSR byte."""

    def checked(fight, cards, **kwargs):
        cards = tuple(cards)
        actual = fast(fight, cards, **kwargs)
        token = current.set(None)
        try:
            expected = coupled_search(fight, cards, **kwargs)
        finally:
            current.reset(token)
        if expected != actual:
            raise ValueError(f"Native search mismatch at {row['key']}")
        return actual

    fanout = forced = 0
    encode = Control().encoder.encode_actions
    templates = {}
    for i, row in enumerate(rows):
        if i % 64 == 0:
            guard()
        if not row["teacher"]["steps"]:
            cache = FastRows(_codec().json.encode, encode, templates=templates)
        args = row["state"], row["actions"]
        options = dict(selection_source=row["source"], calculate=True)
        reference = project(*args, **options)
        candidate = project(*args, **options, cache=cache, facts=Facts(search=checked))
        if len(row["actions"]) == 1:
            forced += 1
            for path in ({}, {"cache": cache, "facts": Facts(search=checked)}):
                try:
                    project(row["state"], (), **options, **path)
                except ValueError:
                    pass
                else:
                    raise ValueError(f"Missing forced action accepted at {row['key']}")
        fanout += sum(
            sum(c.role == "enemy_forecast" for c in e.children) > 1
            for e in candidate.board
            if e.role == "enemy"
        )
        if reference != candidate:
            raise ValueError(f"Projection mismatch at {row['key']}")
        live = []
        for left, right in zip(
            (*reference.board, *reference.menu), (*candidate.board, *candidate.menu), strict=True
        ):
            for a, b in zip(left.walk(), right.walk(), strict=True):
                # Dataclass equality alone equates 1, True and 1.0.
                for (_, x), (_, y) in zip(a.live.pairs, b.live.pairs, strict=True):
                    if type(x) is not type(y) or (type(x) is float and x.hex() != y.hex()):
                        raise ValueError(f"Live scalar mismatch at {row['key']}")
                live.append(a.live)
        a, b = stage(live), cache.pack_decision(candidate)
        if a != b or any(
            getattr(a, k).tobytes() != getattr(b, k).tobytes()
            for k in ("offsets", "layouts", "masks", "ordinals", "values")
        ):
            raise ValueError(f"Packing mismatch at {row['key']}")
    if not fast.hits:
        raise ValueError("No native coverage")
    return dict(
        execution_fingerprint=execution_fingerprint(),
        decisions=len(rows),
        native=fast.hits,
        fallback=fast.fallback,
        fanout=fanout,
        forced=forced,
    )


def benchmark(rows, fast, repeats=3):
    def optimized(row):
        return student(row, cache=cache, facts=facts)

    facts = Facts(search=fast)
    runs = {"control": Control(), "student": optimized, "reference": student}
    samples = {name: [] for name in runs}
    for repeat in range(repeats + 1):
        templates = {}
        for i, row in enumerate(rows):
            if i % 64 == 0:
                guard()
            if not row["teacher"]["steps"]:
                cache = FastRows(
                    _codec().json.encode,
                    runs["control"].encoder.encode_actions,
                    templates=templates,
                )
            pair = [fn(row) for fn in runs.values()]
            if pair[0][0] != pair[1][0] or pair[1][:2] != pair[2][:2]:
                raise ValueError("Domain mismatch")
            if repeat:
                for values, sample in zip(samples.values(), pair, strict=True):
                    values.append(sample)
    report = {k: stats(v) for k, v in samples.items()}
    ratio = report["student"]["combat"]["board_mean"] / report["control"]["combat"]["board_mean"]
    overall = report["student"]["overall"]
    return dict(
        report,
        ratio=ratio,
        corpus=CORPUS,
        oracle=ORACLE,
        panel=dict(
            decisions=len(rows),
            warmup_passes=1,
            timed_passes=repeats,
            forced=sum(len(r["actions"]) == 1 for r in rows),
            max_menu=max(len(r["actions"]) for r in rows),
        ),
        passed=dict(
            board=ratio <= 1.25,
            calc=overall["calc"]["mean"] <= 300,
            mean=overall["total"]["mean"] <= 750,
            p99=overall["total"]["p99"] <= 2000,
        ),
    )


if __name__ == "__main__":
    rows = panel()
    fast = Native(solve=kernels().solve)
    parity = qualify(rows, fast)
    report = benchmark(rows, fast)
    report["parity"] = parity
    print(report)
    (HERE / "benchmark.json").write_bytes(_canonical(report))
