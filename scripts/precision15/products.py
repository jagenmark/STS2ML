"""FP8 tensorwise scaled products with explicit cost for casts and transposes."""
from statistics import median
import random
from time import perf_counter

import torch
from torch.nn import functional as F

E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2
F32, BF = torch.float32, torch.bfloat16


def encode(x, fmt=E4):
    lo, hi = torch.aminmax(x)
    scale = torch.maximum(-lo, hi).clamp_min(1.e-12) / torch.finfo(fmt).max
    return (x * scale.reciprocal()).to(fmt), scale.reshape(1)


def product(a, b, mode):
    """Both arguments represent row-major matrices. The right operand is transposed."""
    x, sx = a
    y, sy = b
    api, out = mode
    if api == "legacy":
        z = torch._scaled_mm(x, y.t(), scale_a=sx, scale_b=sy, out_dtype=out)
    else:
        recipe = F.ScalingType.TensorWise
        z = F.scaled_mm(x, y.t(), sx, recipe, sy, recipe, output_dtype=out)
    return z.float()


def transposed(a):
    x, scale = a
    return x.t().contiguous(), scale


def errors(a, b):
    a, b = a.detach().flatten().float(), b.detach().flatten().float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Nonfinite probe output")
    return dict(relative_l2=float(torch.linalg.vector_norm(a-b) / torch.linalg.vector_norm(a)),
                cosine=float(F.cosine_similarity(a, b, dim=0)))


def probe():
    x = torch.randn(512, 256, device="cuda")
    w = torch.randn(768, 256, device="cuda") * .02
    modes = []
    results = []
    for api in ("legacy", "functional"):
        for out in (F32, BF):
            mode = (api, out)
            for fmt in (E4, E5):
                row = dict(api=api, out=str(out), left=str(fmt))
                try:
                    a, b = encode(x, fmt), encode(w)
                    y = product(a, b, mode)
                    expected = (a[0].float()*a[1]) @ (b[0].float()*b[1]).t()
                    row.update(errors(expected, y))
                    if row["relative_l2"] > (0.005 if out == BF else 0.0005):
                        raise ValueError("Scaled MM failed dequantized reference")
                    modes.append((mode, fmt))
                except (RuntimeError, ValueError, AttributeError, NotImplementedError) as exc:
                    row["error"] = str(exc)[:650]
                print("probe", row, flush=True)
                results.append(row)
    available = sorted([mode for mode, fmt in modes if fmt == E4], key=lambda v: v[1] != F32)
    if not available:
        return results, None, None
    mode = available[0]
    return results, mode, E5 if (mode, E5) in modes else E4


def timing(cases, guard, *, repeat=20, rounds=7):
    """Median synchronized wall time per call. Interleave cases to limit clock bias."""
    def measure(f, n):
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (perf_counter()-start)*1000/n

    for f in cases.values():
        measure(f, 4)
    samples = {key: [] for key in cases}
    rng = random.Random(1803)
    for _ in range(rounds):
        guard()
        order = list(cases)
        rng.shuffle(order)
        for key in order:
            samples[key].append(measure(cases[key], repeat))
    return {k: dict(ms=median(v), samples_ms=v) for k, v in samples.items()}


def bf(x, w):
    return torch.mm(x, w, out_dtype=F32)


def screen(m, k, n, mode, grad_fmt, guard):
    x = torch.randn(m, k, device="cuda")
    w = torch.randn(n, k, device="cuda") * .03
    g = torch.randn(m, n, device="cuda") * .001
    xb, wb, gb = (t.bfloat16() for t in (x, w, g))
    a, b, dy = encode(x), encode(w), encode(g, grad_fmt)
    bt, at, dyt = map(transposed, (b, a, dy))

    def baseline():
        xx, gg = x.bfloat16(), g.bfloat16()
        return bf(xx, wb.t()), bf(gg, wb), bf(gg.t(), xx)

    def dynamic():
        xx, gg = encode(x), encode(g, grad_fmt)
        return (product(xx, b, mode), product(gg, bt, mode),
                product(transposed(gg), transposed(xx), mode))

    ops = ("forward", "input_grad", "weight_grad")
    err = {key: errors(u, v) for key, u, v in zip(ops, baseline(), dynamic(), strict=True)}
    timings = timing({
        "bf16_forward": lambda: bf(xb, wb.t()),
        "fp8_forward": lambda: product(a, b, mode),
        "bf16_input_grad": lambda: bf(gb, wb),
        "fp8_input_grad": lambda: product(dy, bt, mode),
        "bf16_weight_grad": lambda: bf(gb.t(), xb),
        "fp8_weight_grad": lambda: product(dyt, at, mode),
        "bf16_cast_forward": lambda: bf(x.bfloat16(), wb.t()),
        "fp8_cast_forward": lambda: product(encode(x), b, mode),
        "bf16_triplet": baseline, "fp8_triplet": dynamic,
    }, guard)
    print("GEMM", m, k, n, {key: round(t["ms"], 4) for key,t in timings.items()}, flush=True)
    return dict(shape=[m,k,n], timings=timings, errors=err)


class FP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, packed, mode, grad_fmt):
        a = encode(x)
        ctx.save_for_backward(*a, *packed[1])
        ctx.mode = mode
        ctx.grad_fmt = grad_fmt
        return product(a, packed[0], mode)

    @staticmethod
    def backward(ctx, grad):
        x, sx, wt, sw = ctx.saved_tensors
        g = encode(grad.contiguous(), ctx.grad_fmt)
        dx = product(g, (wt, sw), ctx.mode)
        dw = product(transposed(g), transposed((x,sx)), ctx.mode)
        return dx, dw, None, None, None
