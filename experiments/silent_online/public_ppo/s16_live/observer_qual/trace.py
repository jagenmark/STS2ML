"""Read-only worker, bank, target, and win-head tracing for paired S16 qualification.

Faithful port of collection13-pair/worker13b.py + collection14w/{trace13.py, aa14.py}
targeting s16_live.workers and s16_live.win_head without modifying production files.
NOTE: Keep top-level imports torch-free so spawned CPU workers never import torch.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np

from . import wire as w
from .audit import vector


def _require(condition: bool, msg: str = "Unaligned worker trace") -> None:
    if not condition:
        raise ValueError(msg)


def _encode(x) -> bytes:
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def _feed(h, x) -> None:
    data = _encode(x)
    h.update(struct.pack("<Q", len(data)))
    h.update(data)


def _patch(stack: ExitStack, obj, key: str, value) -> None:
    if key in vars(obj):
        stack.callback(setattr, obj, key, getattr(obj, key))
    else:
        stack.callback(delattr, obj, key)
    setattr(obj, key, value)


def _replace(stack: ExitStack, module, key: str, func) -> None:
    stack.callback(setattr, module, key, getattr(module, key))
    setattr(module, key, func)


def install_worker_trace(workers_mod, root: Path, group: int) -> None:
    """Wrap s16_live.workers._collect_group to hash menus, commands, draws, logits and tickets."""
    import schema14_collect as base

    root = Path(root)
    _require(root.is_absolute() and root.is_dir() and not hasattr(workers_mod, "_paired13"))
    workers_mod._paired13 = True
    collect = workers_mod._collect_group

    def wrapped(lanes, report, shards, behavior, cancel, **kw):
        g = kw["generation"]
        _require(set(lanes) == set(range(group, 24, 8)) and kw["count"] == 4096)
        hashes = {
            i: {
                k: sha256()
                for k in (
                    "menus",
                    "commands",
                    "draws",
                    "forced",
                    "native_logp",
                    "transitions",
                    "tickets",
                )
            }
            for i in lanes
        }
        ticket_pin = sha256(_encode(kw["tickets"])).hexdigest()
        rngs = {id(c._rng): i for i, c in lanes.items()}
        envs = {id(c.env): i for i, c in lanes.items()}
        practices = {id(c.practice): i for i, c in lanes.items()}
        _require(len(rngs) == len(envs) == len(practices) == 3)
        pending = {}
        counts = dict.fromkeys(lanes, 0)
        chosen = {i: [] for i in lanes}
        logged = {i: [] for i in lanes}
        for i, c in lanes.items():
            _require(c.pending_collection.__func__.__globals__["_sample"] is base._sample)
            _feed(hashes[i]["draws"], c._rng.bit_generator.state)
        original_offer = workers_mod.SamplePanel.offer
        original_sample = base._sample

        def offer(panel, domain, key, decision, logits):
            i, pos = key
            _require(i not in pending and counts[i] == pos)
            bindings = decision.base.bindings
            _require(len(bindings) == len(logits) > 0)
            _feed(
                hashes[i]["menus"],
                [pos, bool(domain), lanes[i].env._digest, [(a.kind, a.args) for a in bindings]],
            )
            pending[i] = [bindings, None, False]
            return original_offer(panel, domain, key, decision, logits)

        def sample(logits, rng):
            i = rngs[id(rng)]
            record = pending[i]
            _require(record[1] is None)
            draws = []

            class One:
                def random(self):
                    x = rng.random()
                    draws.append(x)
                    return x

            action, logp = original_sample(logits, One())
            _require(len(draws) == 1 and 0 <= action < len(record[0]) == len(logits))
            record[1] = record[0][action]
            h = hashes[i]
            h["native_logp"].update(struct.pack("<Id", len(logits), logp))
            h["native_logp"].update(np.asarray(logits, dtype="<f8").tobytes())
            h["draws"].update(struct.pack("<dI", draws[0], action))
            h["forced"].update(bytes([len(logits) == 1]))
            chosen[i].append(action)
            logged[i].append(logp)
            return action, logp

        def dispatch_factory(old):
            def dispatch(env, action, *args, **kwargs):
                i = envs[id(env)]
                if not kwargs.get("_verified_unmodified", False):
                    _feed(
                        hashes[i]["commands"],
                        ["replay", counts[i], env._digest, action.kind, action.args],
                    )
                    return old(env, action, *args, **kwargs)
                rec = pending[i]
                _require(action is rec[1] and not rec[2])
                rec[2] = True
                _feed(hashes[i]["commands"], [counts[i], action.kind, action.args])
                return old(env, action, *args, **kwargs)

            return dispatch

        def take_factory(old):
            def take(obj, *args, **kwargs):
                entry = old(obj, *args, **kwargs)
                i = practices[id(obj)]
                _feed(
                    hashes[i]["tickets"],
                    [
                        counts[i],
                        entry.get("digest") if entry else None,
                        getattr(obj, "replay_seed", None),
                        bool(entry),
                    ],
                )
                return entry

            return take

        def transition_factory(old):
            def transition(obj, before, frame):
                i = practices[id(obj)]
                _require(pending.pop(i)[2])
                env_digest = lanes[i].env._digest
                data = [
                    counts[i],
                    env_digest,
                    frame.steps,
                    frame.reward,
                    frame.done,
                    frame.won,
                    frame.step_limit,
                ]
                result = old(obj, before, frame)
                _feed(
                    hashes[i]["transitions"],
                    data
                    + [
                        result.steps,
                        result.reward,
                        result.done,
                        result.won,
                        result.step_limit,
                    ],
                )
                counts[i] += 1
                return result

            return transition

        with ExitStack() as stack:
            _patch(stack, workers_mod.SamplePanel, "offer", offer)
            _patch(stack, base, "_sample", sample)
            for objects, name, factory in (
                (envs, "pending_step", dispatch_factory),
                (practices, "transition", transition_factory),
                (practices, "take", take_factory),
            ):
                types = {type(c.env if objects is envs else c.practice) for c in lanes.values()}
                previous = {cls: getattr(cls, name) for cls in types}
                for cls, old in previous.items():
                    _patch(stack, cls, name, factory(old))
            result, panel = collect(lanes, report, shards, behavior, cancel, **kw)
        _require(not pending and set(result) == set(lanes))
        rows = {}
        for i, r in result.items():
            _require(
                counts[i] == 4096
                and np.array_equal(r["choice"], chosen[i])
                and np.array_equal(r["logp"], np.asarray(logged[i], np.float32))
            )
            end = lanes[i]._rng.bit_generator.state
            _require(end == r["stream"]["base"]["rng"])
            rows[str(i)] = dict(
                {k: h.hexdigest() for k, h in hashes[i].items()},
                sampler_end=sha256(_encode(end)).hexdigest(),
                stream=r["stream"]["sha256"],
            )
        data = _encode(dict(g=g, group=group, version=behavior.version, plan=ticket_pin, rows=rows)) + b"\n"
        _require(len(data) < 16384)
        with (root / f"w{g}_{group}.json").open("xb") as f:
            _require(f.write(data) == len(data))
        return result, panel

    workers_mod._collect_group = wrapped


def _traced_worker_main(trace_root, conn, cancel, folder, group, states, library, bundle, rt_dir):
    from s16_live import workers as workers_mod
    from s16_live.config import ensure_import_paths

    ensure_import_paths()
    install_worker_trace(workers_mod, trace_root, group)
    return workers_mod._worker_main(conn, cancel, folder, group, states, library, bundle, rt_dir)


@contextmanager
def traced_worker_groups(folder: Path, monitor, bank, cursors: dict, runtime, rt_dir: Path, trace_root: Path):
    """Spawn 8 traced worker groups using s16_live.workers without altering production files."""
    from s16_live.config import ensure_import_paths

    ensure_import_paths()
    from schema15 import overlap_runner as run
    from schema16.learner import Groups

    folder.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    runtime.identity()
    peers = {}
    try:
        for group_id in range(8):
            monitor.check()
            parent, child = ctx.Pipe()
            states = {lane: cursors[lane] for lane in range(group_id, 24, 8)}
            proc = ctx.Process(
                target=_traced_worker_main,
                args=(
                    trace_root,
                    child,
                    monitor.cancel,
                    folder,
                    group_id,
                    states,
                    runtime.library,
                    runtime.bundle,
                    rt_dir,
                ),
            )
            try:
                proc.start()
            finally:
                child.close()
            peers[parent] = (group_id, proc)
        running = Groups(peers, monitor, bank)
        for _, msg in running.receive():
            if msg != "ready":
                raise RuntimeError(f"Worker startup failed: {msg}")
        yield running
    finally:
        run.Groups.__exit__(SimpleNamespace(monitor=monitor, procs=peers))


def _digest_obj(obj) -> str:
    h = sha256()
    for part in json.JSONEncoder(allow_nan=False, separators=(",", ":")).iterencode(obj):
        h.update(part.encode("ascii"))
    return h.hexdigest()


def _bank_parts(bank) -> dict:
    z = bank.checkpoint()
    order = [k for k, _ in z["entries"]]
    return dict(
        whole=_digest_obj(z),
        components={k: _digest_obj(x) for k, x in z.items()},
        entry_order=_digest_obj(order),
        entry_set=_digest_obj(sorted(order)),
        replay_set=_digest_obj(sorted(z["replayed"])),
        shell_keys=_digest_obj([s[0] for s in z["shells"]]),
    )


class Record:
    def __init__(self, trace: Trace, b, learner, ema, impl, win_mod):
        self.impl = impl
        self.win_mod = win_mod
        self.g = g = b.generation
        self.version = b.version
        self.steps: list[list[int]] = []
        self.root = trace.root
        self.win_steps: list = []
        self.win_before = self.win_state(learner)
        self.state: dict = {}
        self.attached = False
        w.need(
            learner.version == g
            and b.count == 4096
            and set(b.lanes) == set(range(24))
            and set(b.blocks) == {(i, j) for i in range(24) for j in range(0, 4096, 1024)},
            "trace geometry",
        )
        rows = {}
        plans = []
        for group in range(8):
            f = trace.root / f"w{g}_{group}.json"
            w.need(0 < f.stat().st_size < 16384, "worker record size")
            doc = w.read(f, w.digest(f.read_bytes()), 16384)
            w.keys(doc, "g group version plan rows")
            w.need(
                doc["g"] == g
                and doc["group"] == group
                and doc["version"] == b.version
                and w.pin(doc["plan"])
                and set(doc["rows"]) == {str(i) for i in range(group, 24, 8)},
                "worker provenance",
            )
            plans.append(doc["plan"])
            for i, r in doc["rows"].items():
                w.keys(
                    r,
                    "menus commands draws forced native_logp transitions tickets sampler_end stream",
                )
                w.need(
                    all(map(w.pin, r.values())) and r["stream"] == b.lanes[int(i)]["stream"]["sha256"],
                    "worker stream",
                )
                rows[int(i)] = r
        for key in (
            "commands",
            "menus",
            "draws",
            "forced",
            "native_logp",
            "transitions",
            "sampler_end",
            "tickets",
        ):
            self.state[key] = w.fingerprint([rows[i][key] for i in range(24)])
        self.state["tickets"] = w.fingerprint([plans, self.state["tickets"]])
        self.state["streams"] = w.fingerprint([rows[i]["stream"] for i in range(24)])
        self.state["terminals"] = w.fingerprint(
            [[vector(b.lanes[i]["terminal"]), b.lanes[i]["episodes"]] for i in range(24)]
        )
        self.state["behavior_logp"] = vector(b.join("logp"))
        self.state["transitions"] = w.fingerprint(
            [
                self.state["transitions"],
                *[vector(b.join(k)) for k in ("choice", "reward", "macro", "aux")],
                [vector(b.lanes[i]["private"]) for i in range(24)],
            ]
        )
        blocks = []
        for key, (h, size, crc) in sorted(b.blocks.items()):
            view = h.buf[:size]
            try:
                blocks.append([list(key), size, crc, w.digest(view)])
            finally:
                view.release()
        self.state["forest"] = w.fingerprint(blocks)

    def win_state(self, learner) -> dict:
        win = self.win_mod
        saved = win.extract_state(learner)
        branch = learner.win20
        win._check_clock(learner.version, branch.steps, branch.skipped)
        return dict(
            version=learner.version,
            steps=branch.steps,
            skipped=branch.skipped,
            head=w.fingerprint({k: vector(v.numpy()) for k, v in saved["head"].items()}),
            optimizer=w.fingerprint(
                {
                    n: {k: vector(v.numpy()) for k, v in row.items()}
                    for n, row in saved["optimizer"]["slots"].items()
                }
            ),
        )

    def bind(self, stack: ExitStack) -> None:
        impl = self.impl
        mix = impl.mix
        win = self.win_mod
        w.need(win.STEPS_PER_UPDATE == 24 and win.WIN_START_VERSION == 11392, "win_head control path")
        old_attach, old_epochs = mix.attach, mix.epochs
        old_step = win._step
        old_targets = win._targets

        def win_step(learner, batches, targets, **kw):
            i = len(self.win_steps)
            branch = learner.win20
            pre = (branch.steps, branch.skipped)
            w.need(len(self.steps) == i + 1 and len(batches) == len(targets) == 16, "win batch")
            pin = vector(np.concatenate([v.detach().cpu().numpy() for v in targets]))
            result = old_step(learner, batches, targets, **kw)
            d = (branch.steps - pre[0], branch.skipped - pre[1])
            w.need(d == ((1, 0) if result[0] else (0, 1)), "win clock delta")
            self.win_steps.append([pin, branch.steps, branch.skipped])
            return result

        def targets(*args, **kwargs):
            w.need("labels" not in self.state, "duplicate labels")
            result = old_targets(*args, **kwargs)
            data = result.detach().cpu().numpy()
            w.need(
                data.shape == (98304, 6) and vector(data[:, 0]) == self.state["behavior_logp"],
                "behavior label mismatch",
            )
            self.state["labels"] = vector(data)
            self.column = vector(data[:, 4])
            self.before = vector(args[0][:98304, 0].detach().cpu().numpy())
            w.need(self.before == self.column, "selected logp mismatch")
            self.state["selected_column"] = self.column
            return result

        def attach(training, labels, perm):
            w.need(
                not self.attached and vector(labels.detach().cpu().numpy()) == self.state["labels"],
                "changed labels",
            )
            self.attached = True
            self.order = vector(perm.detach().cpu().numpy())
            return old_attach(training, labels, perm)

        def epochs(*args, **kw):
            for ids in old_epochs(*args, **kw):
                self.steps.append(list(ids))
                yield ids

        _replace(stack, win, "_step", win_step)
        _replace(stack, win, "_targets", targets)
        _replace(stack, mix, "attach", attach)
        _replace(stack, mix, "epochs", epochs)

    def close(self, learner, ema) -> None:
        w.need(self.attached and len(self.steps) == 24 and learner.version == self.g + 1, "update count")
        w.need(len(self.win_steps) == 24, "win count")
        w.put(
            self.root / f"win{self.g}.json",
            dict(
                g=self.g,
                before=self.win_before,
                schedule=self.win_steps,
                after=self.win_state(learner),
            ),
            16384,
        )
        self.state["permutation"] = w.fingerprint([self.order, self.steps])
        impl = self.impl
        fp = impl.runner.state_fingerprint
        t = impl.torch
        self.state.update(
            optimizer=fp(learner.optimizer.state_dict()),
            controller=fp(learner.controller.state_dict()),
            raw=fp(learner.model.state_dict()),
            ema=fp(ema),
            ema5m=fp(learner.ema5m),
            rng=fp([t.get_rng_state(), t.cuda.get_rng_state()]),
        )

    def finish(self, bank_pin: str, publication_sha: str | None) -> dict:
        w.need(
            "raw" in self.state
            and w.pin(bank_pin)
            and (publication_sha is None or w.pin(publication_sha)),
            "unfinished step",
        )
        return dict(
            self.state,
            bank=bank_pin,
            publication=self.state["raw"] if publication_sha is None else publication_sha,
        )


class Trace:
    """Full A/A + target-pass + bank + win-head tracer (Collection14w aa14.Trace)."""

    def __init__(self, root: Path):
        self.root = w.directory(root)
        self.waiting = None

    @contextmanager
    def watch(self, bank):
        old = bank.finish

        def finish(reports, plans):
            g = bank.generation
            w.need(self.waiting is None and set(reports) == set(range(8)), "bank sequence")
            info = dict(
                g=g,
                arrival=list(reports),
                prior=_bank_parts(bank),
                reports={str(i): {k: _digest_obj(v) for k, v in r.items()} for i, r in reports.items()},
                plans={str(i): [[_digest_obj(x) for x in t] for t in plan] for i, plan in plans.items()},
            )
            suffix = []
            for i, r in reports.items():
                index = {t[0]: t for t in plans.get(i, ())}
                for key in r["used"]:
                    t = index[key]
                    if t[8] == "seed":
                        suffix.append([i, _digest_obj(t[9])])
            info["suffix"] = suffix
            result = old(reports, plans)
            w.need(bank.generation == g + 1, "bank advancement")
            self.waiting = info
            return result

        with ExitStack() as stack:
            _patch(stack, bank, "finish", finish)
            yield

    def bank(self, bank) -> str:
        info = self.waiting
        w.need(info is not None and bank.generation == info["g"] + 1, "missing bank trace")
        self.waiting = None
        info["post"] = _bank_parts(bank)
        w.put(self.root / f"bank{info['g']}.json", info, 2 << 20)
        return info["post"]["whole"]

    @contextmanager
    def step(self, batch, learner, ema, win_mod):
        from schema15 import block_transfer as bt
        from schema16 import learner as impl

        rec = Record(self, batch, learner, ema, impl, win_mod)
        inputs, outputs, ids = [], [], []
        g = batch.generation
        move = bt.Transfers.move
        batches = impl.training_batches
        forward = impl.ppo.target_pass

        def transfer(pool, obj):
            hashes = []

            def record_tensor(t):
                hashes.append(vector(t.numpy()))
                return t

            bt.tree(obj, record_tensor)
            inputs.append(w.fingerprint(hashes))
            return move(pool, obj)

        def ordered(*args, **kw):
            for ix, part in batches(*args, **kw):
                ids.append(ix.copy())
                yield ix, part

        def target(*args, **kw):
            out = forward(*args, **kw)
            outputs.append(out.detach().cpu().numpy().copy())
            return out

        with ExitStack() as stack:
            rec.bind(stack)
            wrapped = win_mod._targets
            complete: list[int] = []

            def labels(*args, **kw):
                before = args[0].detach().cpu().numpy()
                w.need(
                    len(ids) == 192 and len(inputs) == 192 and len(outputs) in (192, 193),
                    "unexpected micro geometry",
                )
                ix = np.concatenate(ids)
                packed = np.concatenate(outputs[:192])
                w.need(
                    np.array_equal(before[ix], packed)
                    and np.array_equal(
                        before[len(ix) :],
                        outputs[-1] if len(outputs) == 193 else packed[:0],
                    ),
                    "scatter divergence",
                )
                result = wrapped(*args, **kw)
                raw = packed.astype("<f4", copy=False).tobytes()
                w.need(packed.dtype == np.float32 and len(raw) == 98304 * 12, "numeric evidence")
                with (self.root / f"target{g}.bin").open("xb") as f:
                    w.need(f.write(raw) == len(raw), "short trace")
                info = dict(
                    g=g,
                    transfers=inputs,
                    ids=list(map(vector, ids)),
                    micro=[[vector(x[:, j]) for j in range(3)] for x in outputs],
                    scatter=[vector(before[:, j]) for j in range(3)],
                    labels=[vector(x) for x in result.detach().cpu().numpy().T],
                    raw=sha256(raw).hexdigest(),
                )
                w.put(self.root / f"target{g}.json", info, 256 << 10)
                complete.append(g)
                return result

            for obj, key, fn in (
                (bt.Transfers, "move", transfer),
                (impl, "training_batches", ordered),
                (impl.ppo, "target_pass", target),
                (win_mod, "_targets", labels),
            ):
                _replace(stack, obj, key, fn)
            yield rec
            w.need(complete == [g], "missing target capture")
        rec.close(learner, ema)
