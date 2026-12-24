"""Checked public-only transfers and shared immutable training sidecars.

Coalesces per-block CPU tensors into 256-byte-aligned leased pinned host slots
and streams them over a single reused GPU copy stream with non-timing fences.
Private IDs and labels never share backing allocations with public tensors.
"""

from collections import deque
from dataclasses import fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .manifest import LAYOUTS
from .packed_batch import PackedBatch


class Bounds:
    """Validate public CSR and span offsets on CPU before GPU upload. No GPU reads."""

    def __init__(self, path=None):
        self.path = path
        self.snapshot = {}

    def check(self, b, where):
        s = b.sparse
        offsets = s.offsets.numpy()
        sizes = np.array(
            [
                len(s.layout_id),
                len(s.flags),
                s.ordinals.numel(),
                s.values.numel(),
                b.board.total,
                b.memory.total,
                b.menu.total,
                len(b.macro),
            ],
            np.int64,
        )
        spreads = (b.board, b.memory, b.menu)
        if self.path is not None:
            self.snapshot[where + "_sizes"] = sizes
            self.snapshot[where + "_csr"] = offsets.copy()
            for name, span in zip(("board", "memory", "menu"), spreads, strict=True):
                self.snapshot[where + "_" + name] = span.offsets.numpy().copy()
        if (
            any(
                t.ndim != 1 or t.dtype != dtype
                for t, dtype in (
                    (s.layout_id, torch.uint16),
                    (s.flags, torch.uint8),
                    (s.ordinals, torch.uint8),
                    (s.values, torch.float32),
                )
            )
            or (
                s.rows is not None
                and (
                    s.rows.ndim != 1
                    or s.rows.dtype != torch.int32
                    or s.rows.numel() != s.values.numel()
                )
            )
            or offsets.dtype != np.int32
            or offsets.shape != (len(s.layout_id) + 1,)
            or len(s.layout_id) != len(s.flags)
            or offsets[0] != 0
            or offsets[-1] != s.values.numel()
            or s.ordinals.numel() != s.values.numel()
            or np.any(offsets[1:] < offsets[:-1])
            or np.diff(offsets).max(initial=0) > 40
            or s.layout_id.numpy().max(initial=0) >= len(LAYOUTS)
            or s.ordinals.numpy().max(initial=0) >= 40
        ):
            raise ValueError(f"{where} invalid public CSR")
        n = len(b.macro)
        for span in spreads:
            o = span.offsets.numpy()
            if (
                o.dtype != np.int32
                or o.shape != (n + 1,)
                or o[0]
                or o[-1] != span.total
                or span.total != len(span.slots)
                or span.slots.ndim != 1
                or span.slots.dtype != torch.long
                or span.valid.dtype != torch.bool
                or span.valid.ndim != 2
                or span.valid.size(0) != n
                or np.any(o[1:] < o[:-1])
                or np.diff(o).max(initial=0) > span.valid.size(1)
            ):
                raise ValueError(f"{where} invalid segment offsets")
        if (
            b.memory.total + n != b.board.total
            or len(b.board_order) != b.board.total
            or b.menu.total != len(b.actions)
            or not np.array_equal(
                b.board.offsets.numpy() - b.memory.offsets.numpy(),
                np.arange(n + 1, dtype=np.int32),
            )
        ):
            raise ValueError(f"{where} invalid board or menu expansion")
        return b

    def failure(self):
        if self.path is not None and self.snapshot:
            with Path(self.path).open("xb") as f:
                np.savez_compressed(f, **self.snapshot)


def tree(x, fn):
    if isinstance(x, torch.Tensor):
        return fn(x)
    if type(x) is tuple:
        return tuple(tree(y, fn) for y in x)
    if hasattr(x, "__dataclass_fields__"):
        return type(x)(*(tree(getattr(x, f.name), fn) for f in fields(x)))
    return x


class Slot:
    """A timing-disabled fence guards only DMA source reuse, never model completion."""

    def __init__(self):
        self.host = None
        self.fence = None

    def retire(self):
        if self.fence is not None:
            self.fence.synchronize()
            self.fence = None

    def reserve(self, n, cuda):
        self.retire()
        if self.host is None or self.host.numel() < n:
            capacity = (n + 1048575) // 1048576 * 1048576
            self.host = torch.empty(capacity, dtype=torch.uint8, pin_memory=cuda)
        return self.host[:n]


@lru_cache(maxsize=1)
def _copy_stream(index):
    # The caching allocator owns per-stream pools. Reuse this process-local
    # stream across update boundaries instead of stranding an arena each time.
    return torch.cuda.Stream(device=index)


class Transfers:
    """One leased host buffer per copy in flight. Device storage belongs to views."""

    def __init__(self, device, *, prefetch=False):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        if prefetch and not self.cuda:
            raise ValueError("A separate copy stream requires a GPU")
        self.copy = (
            _copy_stream(
                self.device.index if self.device.index is not None else torch.cuda.current_device()
            )
            if prefetch
            else None
        )
        self.consumer = torch.cuda.current_stream(self.device) if prefetch else None
        self.completed = deque()
        self.slots = deque((Slot(), Slot()))
        self.transfers = self.bytes = self.peak_host = 0

    def next_block(self):
        if self.copy is None:
            return
        if not self.slots or self.consumer != torch.cuda.current_stream(self.device):
            raise RuntimeError("Missing or changed target stream")
        if self.transfers:
            # At most two target forwards can be outstanding. All training
            # views stay live across both epochs, even after this block retires.
            done = torch.cuda.Event(enable_timing=False)
            done.record(self.consumer)
            self.completed.append(done)
            if len(self.completed) >= 2:
                self.completed.popleft().synchronize()

    def close(self):
        for slot in self.slots:
            slot.retire()
        self.slots.clear()
        while self.completed:
            self.completed.popleft().synchronize()

    def move(self, obj):
        if not self.slots:
            raise RuntimeError("Closed transfer pool")
        parts = []
        size = 0

        def add(t):
            nonlocal size
            if t.device.type != "cpu" or t.requires_grad or t.layout != torch.strided:
                raise ValueError("Expected immutable strided CPU input")
            n = t.numel() * t.element_size()
            parts.append((t, size, n))
            size = (size + n + 255) & -256
            return t

        tree(obj, add)
        if not size:
            return tree(obj, lambda t: t.to(self.device, copy=True))
        slot = self.slots[0]
        self.slots.rotate(-1)
        host = slot.reserve(size, self.cuda)
        target = host.numpy()
        for t, offset, n in parts:
            if n:
                target[offset : offset + n] = t.contiguous().numpy().reshape(-1).view(np.uint8)
                # The last use of this host slot may have held private IDs or
                # labels. Never transmit stale bytes, even as alignment gaps.
                if n % 256:
                    target[offset + n : offset + ((n + 255) & -256)] = 0
        if self.copy is not None:
            if self.consumer != torch.cuda.current_stream(self.device):
                raise RuntimeError("Unregistered consumer stream")
            with torch.cuda.stream(self.copy):
                device = host.to(self.device, non_blocking=True, copy=True)
                slot.fence = torch.cuda.Event(enable_timing=False)
                slot.fence.record(self.copy)
            # DMA completion protects the pinned source. record_stream protects
            # the destination until the last consumer stream kernel completes.
            self.consumer.wait_event(slot.fence)
            device.record_stream(self.consumer)
        else:
            device = host.to(self.device, non_blocking=self.cuda, copy=True)
            if self.cuda:
                slot.fence = torch.cuda.Event(enable_timing=False)
                slot.fence.record(torch.cuda.current_stream(self.device))
        self.peak_host = max(
            self.peak_host, sum(s.host.numel() for s in self.slots if s.host is not None)
        )
        self.transfers += 1
        self.bytes += size
        parts_it = iter(parts)

        def view(t):
            src, offset, n = next(parts_it)
            if t is not src or offset % t.element_size():
                raise RuntimeError("Reordered or misaligned transfer")
            if n == 0:
                return torch.empty(t.shape, dtype=t.dtype, device=self.device)
            return device.narrow(0, offset, n).view(t.dtype).reshape(t.shape)

        return tree(obj, view)


def pack_micro(block, r, j, target, micro, pool, bounds, key):
    """Pack and transfer training/target micro-slices in two coalesced DMA copies."""
    pool.next_block()
    sl = slice(j, j + target)
    if target % micro != 0 or len(block.mode) != target:
        raise ValueError("Wrong block geometry")
    choices = torch.from_numpy(r["choice"][sl])
    aux = torch.from_numpy(r["aux"][sl])
    private = tuple(torch.from_numpy(x[sl]).long() for x in r["private"])
    if (
        choices.dtype != torch.long
        or choices.shape != (target,)
        or aux.shape != (target, 12)
        or aux.dtype != torch.float32
        or len(private) != 2
        or any(t.ndim != 2 or len(t) != target for t in private)
        or private[0].shape != private[1].shape
    ):
        raise ValueError("Wrong sidecar dimensions")
    starts = range(0, target, micro)
    anchors = tuple(None for _ in starts)
    if "teacher" in r:
        from .fading_collect import pack as pack_labels

        anchors = tuple(pack_labels(r["teacher"], j + k, block.menus[k : k + micro]) for k in starts)
    parts = tuple(
        bounds.check(block.public(k, k + micro), f"{key}_micro{k}") for k in starts
    )
    # Keep private data, labels and training-only arrays out of public backing
    # allocations. Both slices stay device-resident for target_pass and both epochs.
    choices, private, aux, anchors = pool.move((choices, private, aux, anchors))
    parts = pool.move(parts)
    train = []
    for k, p, anchor in zip(starts, parts, anchors, strict=True):
        sub = slice(k, k + micro)
        train.append(
            PackedBatch(
                p,
                choices[sub],
                tuple(x[sub] for x in private),
                aux[sub],
                None,
                anchor,
            )
        )
    return train
