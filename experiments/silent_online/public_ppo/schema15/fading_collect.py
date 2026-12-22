"""Frozen Phase 3 public actor publication and choice-only labels for KICK-01."""

from contextlib import contextmanager
import json
from time import perf_counter

import numpy as np
from schema14_collect import FrozenBehavior, _digest
from schema14_event_probe import transfer_gain
from schema14_main import CALC_MANIFEST, actor_dll
from schema14_workers import _load, _panel

from .calc_macro import filter_rest
from .dual_menu import align
from .kickstart import STUDENT, SHA256
from .overlap_collect import Control

HASH = "9c78e0529e5380aed6384eca7d30486ba6d9cefd174cb2c61504cc984d01db72"
VERSION = 32096
HORIZON = 128
TEACHER = STUDENT.parents[1] / "teacher" / f"v{VERSION}.pt"


def active(generation):
    # The bank counts collected batches, independently of behavior lag.
    return 2 <= generation < HORIZON + 1


@contextmanager
def publication():
    import torch
    from .distill_collect import Teacher
    from .overlap_runner import digest

    if digest(STUDENT) != SHA256 or digest(TEACHER) != HASH:
        raise ValueError("Kickstart input digest mismatch")
    with torch.random.fork_rng(devices=[]):
        student = torch.load(STUDENT, map_location="cpu", weights_only=True, mmap=True)
        if student["teachers"] != [dict(hash=HASH, weight=1.0)]:
            raise ValueError("Phase 3 teacher mismatch")
        frozen = Teacher(TEACHER)
        behavior = FrozenBehavior(
            frozen.actor, VERSION, CALC_MANIFEST, _digest(frozen.contract["vocab"])
        )
        del student, frozen
    with _panel(behavior) as descriptor:
        yield descriptor


def open_actor(descriptor, lanes):
    c = next(iter(lanes.values()))
    if descriptor[3] != VERSION:
        raise ValueError("Unexpected teacher version")
    return _load(
        descriptor,
        actor_dll(CALC_MANIFEST),
        len(c.vocab),
        (256, 4, 4, 512),
        CALC_MANIFEST,
        c._identity["vocab_hash"],
    )


class EmptyRecord:
    def inputs(self, **kwargs):
        return dict(future_ids=(), future_slots=())


class Labels:
    def __init__(self, teacher, encoder, student):
        self.actor, self.encoder = teacher.actor, encoder
        self.control = Control(
            student.env,
            lane=student.lane,
            seed=1532096,
            vocab=student.vocab,
            manifest=CALC_MANIFEST,
        )
        self.control._record = EmptyRecord()
        self.control._gain = transfer_gain(VERSION, 30096)
        self.widths, self.logs = [], []
        self.eligible = [0, 0]
        self.seconds = self.inference = 0.0
        self.fresh = 0

    def observe(self, student, d):
        if len(self.widths) != student.position:
            raise ValueError("Lost teacher row")
        fresh = student.practice.active is None and student.practice.replay_seed is None
        self.fresh += fresh
        if not fresh or len(d.menu) < 2:
            self.widths.append(0)
            return
        start = perf_counter()
        domain = int(d.macro)
        self.eligible[domain] += 1
        c = self.control
        c._step, c._frame = student._step, student._frame
        try:
            obs, batch, _ = c._observe(self.encoder)
            frame = c._frame
            align(filter_rest(frame.state, frame.actions), obs, batch, d, student.cache.local, 1)
            t = perf_counter()
            # Native S14 emits unbiased scores. S15 adds this bias inside packed_model.
            z = self.actor.forward(batch)["logits"] + np.asarray(d.event_bias, dtype="f")
            z -= z.max()
            logp = z - np.log(np.exp(z).sum())
            if z.shape != (len(d.menu),) or not np.isfinite(logp).all():
                raise ValueError("Nonfinite teacher or wrong menu")
            self.logs.append(logp)
            self.widths.append(len(z))
            end = perf_counter()
            self.inference += end - t
            self.seconds += end - start
        except Exception as exc:
            raise ValueError(
                "Teacher failure "
                + json.dumps(
                    dict(
                        lane=student.lane,
                        trajectory=student._trajectory,
                        step=c._step,
                        eligible=self.eligible,
                        labelled=len(self.logs),
                        failures=1,
                        decision=c._frame.state["decision"],
                    )
                )
            ) from exc

    def finish(self, count):
        if len(self.widths) != count or len(self.logs) != sum(self.eligible):
            raise ValueError("Incomplete teacher coverage")
        return dict(
            widths=np.asarray(self.widths, "i"),
            logp=np.concatenate(self.logs) if self.logs else np.empty(0, "f"),
            eligible=self.eligible,
            fresh=self.fresh,
            labelled=len(self.logs),
            inference_s=self.inference,
            label_s=self.seconds,
            failures=0,
        )


def pack(labels, start, menus):
    """Match the packed student rectangle. Unlabelled rows are entirely -inf."""
    import torch

    widths = labels["widths"]
    w = widths[start : start + len(menus)]
    if not np.all((w == 0) | ((w > 1) & (w == menus))):
        raise ValueError("Misaligned teacher mask")
    out = np.full((len(w), int(max(menus))), -np.inf, "f")
    index = int(widths[:start].sum())
    out[np.arange(out.shape[1]) < w[:, None]] = labels["logp"][index : index + w.sum()]
    return torch.from_numpy(out)
