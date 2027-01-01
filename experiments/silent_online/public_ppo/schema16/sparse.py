"""Sparse public S16 columns shared by the CPU actor and the learner transport."""

from dataclasses import dataclass
from itertools import chain

import numpy as np

from .observation import ACTION_INDEX, CONTEXT_INDEX


@dataclass(frozen=True)
class Sparse:
    """One context followed by the legal actions. Presence is implicit in each index."""

    offsets: np.ndarray
    index: np.ndarray
    values: np.ndarray

    @classmethod
    def encode(cls, decision):
        d = decision.validate()
        if not d.macro:
            return None
        rows = (d.context, *d.actions)
        lengths = np.fromiter(map(len, rows), dtype=np.int32, count=len(rows))
        offsets = np.empty(len(rows) + 1, np.int32)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        count = int(offsets[-1])
        ids = np.fromiter(
            chain(
                map(CONTEXT_INDEX.__getitem__, d.context),
                map(ACTION_INDEX.__getitem__, chain.from_iterable(d.actions)),
            ),
            dtype=np.uint16,
            count=count,
        )
        values = np.fromiter(
            chain.from_iterable(row.values() for row in rows), dtype=np.float32, count=count
        )
        np.arcsinh(values, out=values)
        values *= 0.25
        # A replay receipt canonicalizes dictionary keys. Give the FP32
        # reduction the same order even after reconstruction in a new process.
        width = max(len(CONTEXT_INDEX), len(ACTION_INDEX))
        order = np.argsort(np.repeat(np.arange(len(rows)) * width, lengths) + ids)
        return cls(offsets, ids[order], values[order])
