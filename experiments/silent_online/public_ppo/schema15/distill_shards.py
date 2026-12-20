"""Immutable Phase 3 data contract. All descendants inherit their fresh seed's split.

Each consecutive group of 20 fresh seeds has one validation lineage. The sizing
stream has its own namespace. Evaluation panels never use either namespace.
Shards contain only sparse public trees, original commands, critic-only integer
sidecars and FP32 labels. Static priors are reconstructed by catalog key.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import re
import shutil
import zlib

import numpy as np
from schema14_env import Action, _SNAPSHOT
from schema14_ema_archive import _install

from . import bundle
from .manifest import GAME, digest, manifest_hash, execution_fingerprint
from .projection import Decision, Record
from .staging import Sparse
from .static_prior import priors

ROOT = bundle.ROOT / "s15-phase3"
FORMAT = "s15-kickstart-v1"
DEFAULT = "4x256x768"
GIB = 2**30
CENTERS = np.arange(56, dtype=np.float32) * 0.25 - 3.875


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reserve(folder, amount=0):
    if shutil.disk_usage(folder).free < 15 * GIB + amount:
        raise RuntimeError("Phase 3 would breach the 15 GiB disk guard")


def publish(path, data):
    reserve(path.parent, len(data))
    _install(path, lambda f: f.write(data))


def write_json(path, obj):
    publish(path, json.dumps(obj, sort_keys=True, allow_nan=False, indent=2).encode())


def read(path):
    return json.loads(path.read_bytes())


def seed_manifest():
    sizes = dict(block1=192, block2=192, safety=192, monitoring=192, final=1024)
    return dict(
        format=FORMAT,
        excluded="All S14_EVAL_* seeds. Only the two fresh namespaces below are admissible.",
        fresh="S15_{SIZE|FIT}_{i:08d}, 0 <= i < 100000000",
        split="i % 20 == 0 is validation. Boss descendants retain the original seed and digest.",
        rng="PCG64 [1532096, episode], one T=1 draw per menu including forced decisions",
        panels={
            key: [f"S15_{key.upper()}_{i:07d}" for i in range(size)] for key, size in sizes.items()
        },
    )


def split(seed, lineage, stream):
    match = re.fullmatch(r"S15_(FIT|SIZE)_([0-9]{8})", seed)
    if not match or match[1] != stream or lineage != seed:
        raise ValueError("Reserved seed or cross-lineage opening")
    return "validation" if int(match[2]) % 20 == 0 else "train"


def freeze_seeds(root):
    path = root / "seeds.json"
    if not path.exists():
        write_json(path, seed_manifest())
    if read(path) != seed_manifest():
        raise ValueError("Seed manifest changed")
    return sha(path)


@lru_cache(maxsize=1)
def contract():
    return dict(
        format=FORMAT,
        game=GAME,
        manifest=manifest_hash(),
        menu=_SNAPSHOT,
        execution_fingerprint=execution_fingerprint(),
        bundle=bundle.NAME,
        signature=bundle.SIGNATURE,
        codec="primitive-pickle5-zlib-f32le",
        seeds=digest(seed_manifest()),
        collector=sha(Path(__file__).with_name("distill_collect.py")),
        shards=sha(Path(__file__)),
    )


def weights(teachers, macro):
    domain = "macro" if macro else "combat"
    hashes = [t["hash"] for t in teachers]
    if len(set(hashes)) != len(hashes) or any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
        raise ValueError("Invalid teacher identities")
    w = np.asarray(
        [t["weight"][domain] if isinstance(t["weight"], dict) else t["weight"] for t in teachers],
        dtype=np.float64,
    )
    if not (w > 0).all() or not math.isclose(w.sum(), 1, abs_tol=1e-8):
        raise ValueError("Teacher weights must be positive and sum to one per domain")
    return w


def header(teachers, stream, part):
    for macro in (True, False):
        weights(teachers, macro)
    if part not in ("train", "validation") or stream not in ("SIZE", "FIT"):
        raise ValueError("Invalid partition")
    return dict(contract=contract(), teachers=teachers, stream=stream, split=part)


def command(a):
    return a.kind, a.args


@dataclass(frozen=True)
class Row:
    decision: Decision
    seed: str
    lineage: str
    episode: int
    step: int
    opening: str | None
    teacher_id: int
    choice: int
    logp: np.ndarray
    public: np.ndarray
    private: tuple = ()
    probs: np.ndarray | None = None
    privileged: np.ndarray | None = None

    def validate(self, h):
        d = self.decision.validate()
        if (
            split(self.seed, self.lineage, h["stream"]) != h["split"]
            or self.episode < 0
            or self.step < 0
            or not 0 <= self.teacher_id < len(h["teachers"])
            or not 0 <= self.choice < len(d.menu)
            or d.mode != int(self.opening is None)
            or (not d.mode and (d.macro or not re.fullmatch("[a-f0-9]{64}", self.opening)))
        ):
            raise ValueError("Invalid source, mode or action")
        n = 1 if d.macro else 2
        fields = [(self.logp, (len(d.menu),)), (self.public, (n,))]
        if self.private:
            ids, slots = self.private
            if (
                not ids
                or len(ids) != len(slots)
                or not all(0 < i < 168 for i in ids)
                or tuple(sorted(set(slots))) != tuple(slots)
                or not 0 <= slots[0] <= slots[-1] < 1152
            ):
                raise ValueError("Invalid private inputs")
            fields.extend([(self.probs, (n, 56)), (self.privileged, (n,))])
        elif self.probs is not None or self.privileged is not None:
            raise ValueError("Privileged labels without sidecar")
        if any(
            x is None or x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all()
            for x, shape in fields
        ):
            raise ValueError("Invalid FP32 targets")
        if abs(np.logaddexp.reduce(self.logp.astype(float))) > 2e-5:
            raise ValueError("Unnormalized teacher policy")
        if self.private and (
            (self.probs < 0).any()
            or not np.allclose(self.probs.sum(1), 1)
            or not np.allclose(self.probs @ CENTERS, self.privileged, atol=3e-6)
        ):
            raise ValueError("Invalid privileged probabilities or expectation")
        return self


def ensemble(rows, h):
    """The first row identifies the behavior teacher. Contributors follow header order."""
    first = rows[0]
    w = weights(h["teachers"], first.decision.macro)
    if sorted(r.teacher_id for r in rows) != list(range(len(w))):
        raise ValueError("Missing or repeated contributor")
    for r in rows:
        r.validate(h)
        if (
            r.decision != first.decision
            or r.private != first.private
            or (r.seed, r.episode, r.step, r.opening, r.choice)
            != (first.seed, first.episode, first.step, first.opening, first.choice)
        ):
            raise ValueError("Teacher menu or observation mismatch")
    w = w[[r.teacher_id for r in rows]]

    def mean(key):
        return np.average([getattr(r, key) for r in rows], axis=0, weights=w).astype("f")

    logp = np.logaddexp.reduce(np.log(w)[:, None] + np.stack([r.logp for r in rows]), axis=0)
    return replace(
        first,
        logp=logp.astype("f"),
        public=mean("public"),
        probs=mean("probs") if first.private else None,
        privileged=mean("privileged") if first.private else None,
    ).validate(h)


class _Primitives(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Objects are forbidden in Phase 3 shards")


def encode(rows, h):
    """Intern the trees bottom-up. Owner-local references stay on the decision."""
    nodes, samples, sidecars = {}, [], {}

    def node(r):
        key = (
            r.role,
            r.tags,
            r.live.layout_id,
            r.live.pairs,
            r.live.mask,
            r.prior.key if r.prior else None,
            tuple(map(node, r.children)),
            r.relation,
            r.target,
            r.reasons,
        )
        return nodes.setdefault(key, len(nodes))

    for r in rows:
        d = r.validate(h).decision
        labels = [r.logp, r.public]
        if r.private:
            labels.extend((r.probs.ravel(), r.privileged))
        samples.append(
            (
                tuple(map(node, d.board)),
                tuple(map(node, d.menu)),
                d.refs,
                tuple(map(command, d.bindings)),
                d.macro,
                d.event_bias,
                d.mode,
                r.seed,
                r.lineage,
                r.episode,
                r.step,
                r.opening,
                r.teacher_id,
                r.choice,
                sidecars.setdefault(r.private, len(sidecars)),
                np.concatenate(labels).astype("<f4", copy=False).tobytes(),
            )
        )
    if not samples:
        raise ValueError("Empty shard")
    raw = pickle.dumps((h, tuple(nodes), tuple(sidecars), samples), protocol=5)
    body = zlib.compress(raw, 6)
    return hashlib.sha256(body).digest() + body


def decode(data, expected):
    if hashlib.sha256(data[32:]).digest() != data[:32]:
        raise ValueError("Shard checksum failed")
    h, nodes, sidecars, samples = _Primitives(io.BytesIO(zlib.decompress(data[32:]))).load()
    if h != expected or h["contract"] != contract():
        raise ValueError("Shard header mismatch")
    records = []
    for role, tags, layout, pairs, mask, key, children, relation, target, reasons in nodes:
        prior = None
        if key:
            (prior,) = (p for p in priors(*key[:2]) if p.key == key)
        records.append(
            Record(
                role,
                tags,
                Sparse(layout, pairs, mask),
                prior,
                tuple(records[j] for j in children),
                relation,
                target,
                reasons,
            )
        )
    for board, menu, refs, actions, macro, bias, mode, *source, index, buf in samples:
        d = Decision(
            tuple(records[j] for j in board),
            tuple(records[j] for j in menu),
            refs,
            tuple(Action(*a) for a in actions),
            macro,
            bias,
            mode,
        )
        n, m = 1 if macro else 2, len(menu)
        x = np.frombuffer(buf, "<f4")
        private = sidecars[index]
        if len(x) != m + n * (58 if private else 1):
            raise ValueError("Wrong label stride")
        yield Row(
            d,
            *source,
            x[:m],
            x[m : m + n],
            private,
            x[m + n : -n].reshape(n, 56) if private else None,
            x[-n:] if private else None,
        ).validate(h)


def save_shard(folder, h, number, rows):
    name = f"{h['split']}-{number:06d}.s15"
    data = encode(rows, h)
    publish(folder / name, data)
    return dict(name=name, rows=len(rows), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def load_shard(folder, h, item):
    data = (folder / item["name"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("Shard index checksum failed")
    rows = list(decode(data, h))
    if len(rows) != item["rows"]:
        raise ValueError("Shard count changed")
    return rows


def estimate(items):
    rate = sum(i["bytes"] for i in items) / sum(i["rows"] for i in items)
    return dict(bytes_per_row=rate, gib_5m=rate * 5e6 / GIB, gib_10m=rate * 1e7 / GIB)
