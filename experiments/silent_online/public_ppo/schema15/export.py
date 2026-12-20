"""Schema 15 actor-only native ABI 1, little endian, row-major.

Header is followed by fixed-size directory entries, the aligned payload and a
32-byte SHA256 of all preceding bytes. Offsets are absolute file positions.
Entries contain ASCII name, type (1 FP32, 2 BF16), rank, rows, columns (one
for vectors), offset and byte length. Flag bit zero enables BF16 operands.
max_items records the flat selection limit. The scale table is [layouts,40].
"""

import hashlib
import sys
from functools import lru_cache
from struct import Struct

import torch

from .manifest import VOCAB_SIZE, manifest_hash
from .model import SHAPES, Actor, OperandLinear
from .packed_batch import scale_table
from .static_prior import static_hash

MAGIC = b"S15ACTR\0"
ABI = 1
ENDIAN = 0x01020304
HEADER = Struct("<8s16I32s32s")
ENTRY = Struct("<64s4I2Q")


def _aligned(size):
    return (size + 63) & ~63


@lru_cache(maxsize=6)
def _layout(shape, bf16):
    if shape not in SHAPES or type(bf16) is not bool or sys.byteorder != "little":
        raise ValueError("Unsupported actor ABI")
    layers, width, ffn = shape
    with torch.device("meta"):
        template = Actor(shape)
    reduced = {
        name + ".weight" for name, m in template.named_modules() if isinstance(m, OperandLinear)
    }
    state = dict(template.state_dict(), scales=scale_table("cpu"))
    size = _aligned(HEADER.size + ENTRY.size * len(state))
    header = bytearray(
        HEADER.pack(
            MAGIC,
            ABI,
            ENDIAN,
            size,
            width,
            layers,
            width // 64,
            64,
            ffn,
            128,
            128,
            128,
            VOCAB_SIZE,
            1024,
            4 * width,
            int(bf16),
            len(state),
            bytes.fromhex(manifest_hash()),
            bytes.fromhex(static_hash()),
        )
    )
    offset = size
    entries = {}
    for name, t in sorted(state.items()):
        dtype = torch.bfloat16 if bf16 and name in reduced else torch.float32
        length = t.numel() * dtype.itemsize
        header.extend(
            ENTRY.pack(
                name.encode("ascii"),
                2 if dtype == torch.bfloat16 else 1,
                t.ndim,
                t.size(0),
                t.size(1) if t.ndim == 2 else 1,
                offset,
                length,
            )
        )
        entries[name] = (t.shape, dtype, offset, length)
        offset = _aligned(offset + length)
    return bytes(header).ljust(size, b"\0"), entries, offset


def _bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


@torch.no_grad()
def export_actor(actor: Actor, *, bf16=False):
    shape = (len(actor.blocks), actor.cls.size(1), actor.blocks[0].fc1.out_features)
    header, entries, size = _layout(shape, bf16)
    state = dict(actor.state_dict(), scales=scale_table("cpu"))
    if state.keys() != entries.keys():
        raise ValueError("Actor keys do not match ABI")
    data = bytearray(size)
    data[: len(header)] = header
    for name, (dims, dtype, offset, length) in entries.items():
        t = state[name].cpu()
        if t.shape != dims or t.dtype != torch.float32:
            raise ValueError(f"Bad actor tensor {name}")
        packed = t.to(dtype)
        if not torch.isfinite(packed).all():
            raise ValueError(f"Nonfinite export {name}")
        data[offset : offset + length] = _bytes(packed)
    data.extend(hashlib.sha256(data).digest())
    return bytes(data)


def load_actor(data: bytes):
    if len(data) < HEADER.size + 32:
        raise ValueError("Truncated actor")
    fields = HEADER.unpack_from(data)
    shape = (fields[5], fields[4], fields[8])
    bf16 = bool(fields[15])
    header, entries, size = _layout(shape, bf16)
    # Compare against a canonical directory, never allocate by untrusted sizes.
    body = memoryview(data)[:-32]
    if len(body) != size or body[: len(header)] != header:
        raise ValueError("Actor ABI, manifest or tensor directory mismatch")
    if hashlib.sha256(body).digest() != data[-32:]:
        raise ValueError("Actor checksum mismatch")
    state = {}
    for name, (dims, dtype, offset, length) in entries.items():
        raw = body[offset : offset + length]
        if name == "scales":
            if raw != _bytes(scale_table("cpu")):
                raise ValueError("Invalid scale table")
            continue
        t = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(dims).float()
        if not torch.isfinite(t).all():
            raise ValueError(f"Nonfinite tensor {name}")
        state[name] = t
    with torch.device("meta"):
        actor = Actor(shape, bf16=bf16)
    actor.load_state_dict(state, strict=True, assign=True)
    return actor.eval()
