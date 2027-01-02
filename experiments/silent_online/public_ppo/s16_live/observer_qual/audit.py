"""Direct non-interference boundary audit (Collection15 audit15)."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import random
from time import perf_counter_ns
from types import SimpleNamespace

from . import tap, wire as w


def vector(a) -> str:
    import numpy as np

    x = np.ascontiguousarray(a)
    w.need(not x.dtype.hasobject, "opaque array")
    h = hashlib.sha256(w.encode([x.dtype.str, list(x.shape)]))
    h.update(x.tobytes())
    return h.hexdigest()


def checked(snapshot, call) -> dict:
    before = snapshot()
    start = perf_counter_ns()
    records = call()
    elapsed = perf_counter_ns() - start
    after = snapshot()
    w.need(
        before == after,
        "observer changed " + str([k for k in before if before[k] != after.get(k)]),
    )
    return dict(before=before, after=after, records=records, elapsed_ns=elapsed)


def detached(batch, values):
    """Deep-copy and freeze batch metadata + selected logp so the observer holds zero live refs."""
    import numpy as np

    def frozen(a):
        return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)

    rows = {}
    for i, r in batch.lanes.items():
        row = dict(practice=r["practice"], replay=r["replay"])
        if i >= 6:
            b = r["stream"]["base"]
            row["stream"] = dict(
                base={k: b[k] for k in ("lane", "seed", "trajectory", "step", "last_version")}
            )
            row["episodes"] = [
                {k: e[k] for k in ("lane", "offset", "trajectory", "steps", "win", "step_limit", "status")}
                | {k: e.get(k) for k in ("practice", "seed_replay")}
                for e in r["episodes"]
            ]
            for k in ("terminal", "logp", "macro"):
                row[k] = frozen(r[k])
        rows[i] = row
    return (
        SimpleNamespace(
            generation=batch.generation,
            version=batch.version,
            count=batch.count,
            metrics=dict(gap_seed_rows=batch.metrics["gap_seed_rows"]),
            lanes=rows,
            _capture12=batch._capture12,
        ),
        frozen(values),
    )


class Audit:
    def __init__(self, root, on: bool, v: int, cursors: dict, pin: str):
        self.root = w.directory(root)
        self.on = on
        self.v = v
        self.pin = pin
        self.session = None
        self.origin = []
        for i in range(6, 24):
            c = cursors[i]
            w.need(c.generation == v, "cursor version")
            b = c.unpack(i)["base"]
            w.need(b["lane"] == i and b["seed"] == 141 + i, "lane")
            self.origin.append([b["trajectory"], b["step"]])

    def bind(self, batch, actor: bytes, start: int) -> str:
        begin = perf_counter_ns()
        pin = w.digest(actor)
        batch._capture12 = (pin, perf_counter_ns() - begin, len(actor), start)
        return pin

    def capture(self, batch, values) -> dict[str, str]:
        g = batch.generation
        if self.session is None:
            w.need(g == self.v, "late start")
            # Exercise only the first three calls of a prospective 64-generation plan.
            plan = w.plan_ok(
                dict(
                    format="s16.gradient.12",
                    version=g,
                    count=64,
                    origin=self.origin,
                    actor=batch._capture12[0],
                    phase="pilot",
                    identity=self.pin,
                    protocol=w.digest(b"private-s16-prefix15"),
                    schedule=dict(start=g, lengths=[64]),
                )
            )
            self.session = tap.Session(self.root, w.put(self.root / "plan.json", plan))
        self.session.capture(g, batch, values)
        out = {"plan.json": self.session.pin}
        for k, cap in (("p", w.FP), ("h", w.HP), ("c", w.CP)):
            fname = w.name(g, k)
            raw = (self.root / fname).read_bytes()
            w.need(0 < len(raw) <= cap, "record cap")
            out[fname] = w.digest(raw)
        return out

    @contextmanager
    def around(self, batch, learner, ema, actor: str, run, win_mod, t):
        import numpy as np

        target_attr = "_targets" if hasattr(win_mod, "_targets") else "targets"
        state_fn = win_mod.extract_state if hasattr(win_mod, "extract_state") else win_mod.state
        previous = getattr(win_mod, target_attr)
        g = batch.generation
        pins: list[str] = []

        def intercept(*args, **kw):
            result = previous(*args, **kw)
            w.need(not pins and batch._capture12[0] == actor and learner.version == g, "observer boundary")
            fp = run.state_fingerprint
            values = result.detach().cpu().numpy()[:, 4]
            selected = vector(values)

            def snapshot():
                alg, keys, pos, has, cache = np.random.get_state()
                rows = []
                for i in range(24):
                    r = batch.lanes[i]
                    rows.append([r["practice"], r["replay"]])
                    if i >= 6:
                        rows[-1].extend(
                            [
                                r["episodes"],
                                r["stream"]["sha256"],
                                *[vector(r[k]) for k in ("logp", "macro", "terminal")],
                            ]
                        )
                return dict(
                    model=fp(learner.model.state_dict()),
                    optimizer=fp(learner.optimizer.state_dict()),
                    win=fp(state_fn(learner)),
                    ema=fp(ema),
                    ema5m=fp(learner.ema5m),
                    rng=fp([t.get_rng_state(), t.cuda.get_rng_state()]),
                    python=w.fingerprint(random.getstate()),
                    numpy=w.fingerprint([alg, vector(keys), pos, has, cache]),
                    batch=w.fingerprint([rows, batch.metrics["gap_seed_rows"], batch._capture12]),
                    predictions=vector(args[0].detach().cpu().numpy()),
                    labels=vector(result.detach().cpu().numpy()),
                    selected=vector(values),
                )

            def observe():
                if not self.on:
                    return {}
                return self.capture(*detached(batch, values))

            record = checked(snapshot, observe)
            pins.append(
                w.put(
                    self.root / f"audit{g}.json",
                    dict(record, g=g, enabled=self.on, selected=selected, actor=actor),
                    16384,
                )
            )
            return result

        setattr(win_mod, target_attr, intercept)
        try:
            yield pins
            w.need(len(pins) == 1 and getattr(win_mod, target_attr) is intercept, "missing audit")
        finally:
            setattr(win_mod, target_attr, previous)
