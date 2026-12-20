"""Per-slice CSR payload. Only staging rounds live integers to binary32."""

from array import array
from dataclasses import dataclass
import math
from struct import pack, unpack

from .manifest import schema, LIVE_DIM


def fp32(x):
    try:
        y = unpack("<f", pack("<f", x))[0]
    except (OverflowError, TypeError) as exc:
        raise ValueError("Invalid live value") from exc
    if not math.isfinite(y):
        raise ValueError("Nonfinite live value")
    return y


def flags(layout, values):
    key = layout.designated
    if not key:
        return 0
    if key not in values:
        return 16
    bits = int(values[key] == 0)
    if key == "payable_cost":
        bits |= (
            2 * bool(values.get("free_by_waiver"))
            | 4 * bool(values.get("costs_x"))
            | 8 * bool(values.get("is_unplayable"))
        )
    return bits


@dataclass(frozen=True)
class Sparse:
    layout_id: int
    pairs: tuple[tuple[int, int | float], ...]
    mask: int = 0


@dataclass
class CSR:
    offsets: array
    layouts: array
    masks: array
    ordinals: array
    values: array
    width: int = LIVE_DIM

    @property
    def payload_bytes(self):
        return sum(
            len(x) * x.itemsize for x in (self.layouts, self.masks, self.ordinals, self.values)
        )

    def validate(self):
        layouts = schema(self.width)[0]
        arrays = (self.offsets, self.layouts, self.masks, self.ordinals, self.values)
        if tuple(a.typecode for a in arrays) != tuple("IHBBf") or tuple(
            a.itemsize for a in arrays
        ) != (4, 2, 1, 1, 4):
            raise ValueError("Invalid CSR types")
        if (
            len(self.offsets) != len(self.layouts) + 1
            or len(self.masks) != len(self.layouts)
            or self.offsets[0]
            or self.offsets[-1] != len(self.values)
            or len(self.values) != len(self.ordinals)
        ):
            raise ValueError("Invalid CSR spans")
        for r, lid in enumerate(self.layouts):
            a, b = self.offsets[r : r + 2]
            if not a <= b <= len(self.values) or lid >= len(layouts):
                raise ValueError("Invalid CSR offset or layout")
            layout = layouts[lid]
            mask = self.masks[r]
            if (
                mask > 16
                or (not layout.designated and mask)
                or (layout.designated in ("energy", "price") and mask not in (0, 1, 16))
            ):
                raise ValueError("Invalid CSR flags")
            last = -1
            designated = None
            for i in range(a, b):
                j = self.ordinals[i]
                if not last < j < len(layout.fields) or not math.isfinite(self.values[i]):
                    raise ValueError("Invalid CSR field")
                last = j
                if layout.fields[j] == layout.designated:
                    designated = self.values[i]
            if layout.designated and (
                (designated is None) != (mask == 16) or (designated == 0) != bool(mask & 1)
            ):
                raise ValueError("Inconsistent CSR flags")


def stage(rows, *, width=LIVE_DIM):
    layouts = schema(width)[0]
    out = CSR(array("I", [0]), array("H"), array("B"), array("B"), array("f"), width)
    for row in rows:
        if (
            type(row.layout_id) is not int
            or type(row.mask) is not int
            or not 0 <= row.layout_id < len(layouts)
            or not 0 <= row.mask <= 16
        ):
            raise ValueError("Invalid layout or flags")
        out.layouts.append(row.layout_id)
        out.masks.append(row.mask)
        for j, value in row.pairs:
            if type(j) is not int or not 0 <= j < len(layouts[row.layout_id].scales):
                raise ValueError("Invalid ordinal")
            out.ordinals.append(j)
            out.values.append(fp32(value))
        out.offsets.append(len(out.values))
    out.validate()
    return out


def scatter(batch, *, saturation=None):
    """Allocate exactly the rows in this slice. Optional Counter records saturated paths."""
    batch.validate()
    layouts = schema(batch.width)[0]
    flag_base = 120 if batch.width == 128 else 153
    result = []
    for r, lid in enumerate(batch.layouts):
        row = array("f", [0]) * batch.width
        layout = layouts[lid]
        for i in range(batch.offsets[r], batch.offsets[r + 1]):
            j, x = batch.ordinals[i], batch.values[i]
            linear = x / layout.scales[j]
            if saturation is not None and abs(linear) > 4:
                saturation[layout.role, layout.fields[j]] += 1
            row[3 * j] = 1
            row[3 * j + 1] = max(-4, min(4, linear))
            row[3 * j + 2] = math.copysign(math.log1p(abs(x)) / 8, x)
        for bit in range(5):
            row[flag_base + bit] = (batch.masks[r] >> bit) & 1
        result.append(row)
    return result
