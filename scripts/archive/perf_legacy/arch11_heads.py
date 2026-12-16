"""Price domain-selected heads on saved public activations. One guarded block per CLI call."""

import argparse
import ctypes as C
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
from unittest.mock import patch

import arch11_cost as cost
import arch11_native as native


def build():
    native.guard()
    if native.sha(native.BLAS.read_bytes()) != native.BLAS_SHA:
        raise ValueError("Check OpenBLAS archive")
    folder = Path(tempfile.mkdtemp(prefix="arch11-heads-", dir=native.ART))
    output = folder / "heads.dll"
    subprocess.run([native.TOOLS / "bin/gcc.exe", "-std=c17", "-O3", "-march=x86-64-v3",
                    "-fno-math-errno", "-Wall", "-Wextra", "-Werror", "-s", "-I", native.TOOLS / "include",
                    "-shared", "-static", "-Wl,--no-insert-timestamp,--image-base,0x1d8ca0000", "-o", output,
                    Path(__file__).with_suffix(".c").resolve(), native.BLAS],
                   cwd=folder, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS, timeout=30, check=True)
    lib = C.CDLL(str(output))
    lib.arch11_init.restype = None
    lib.arch11_init()
    lib.arch11_run.argtypes = [C.c_int] * 5 + [C.c_void_p] * 7
    lib.arch11_run.restype = C.c_int
    return lib, native.sha(output.read_bytes())


def extract(w, plan, heads, guard):
    """Tap the exact 1,024 policy features and global 256 vector before the S13 GEMMs."""
    import numpy as np
    import schema13_model as model

    class Tap(np.ndarray):
        __array_priority__ = 100

        def __rmatmul__(self, mat):
            captured.append(mat.copy())
            return mat @ np.asarray(self)

    taps = dict(w, policy_in=w["policy_in"].view(Tap), value=w["value"].view(Tap))
    cand, contexts, domains, counts, masks = [], [], [], [], []
    with patch.object(model, "configuration", return_value=(256, heads)):
        for start in range(0, len(plan), 8):
            if start % 32 == 0:
                guard()
            group = plan[start:start + 8]
            rows = [r for batch in group for r in batch]
            captured = []
            model.infer_numpy(taps, rows, all_values=True)
            macro, combat, context = captured
            pos = [0, 0]
            current = 0
            for batch in group:
                masks.append((sum(int(r[0][0]) << i for i, r in enumerate(batch)), len(batch)))
                for domain, feats in enumerate((macro, combat)):
                    indices = [i for i, r in enumerate(batch) if r[0][0] == domain]
                    n = sum(len(batch[i][1]) for i in indices)
                    if n:
                        cand.append(feats[pos[domain]:pos[domain]+n])
                        counts.append((domain, n))
                        pos[domain] += n
                        domains.append((domain, context[[current+i for i in indices]]))
                current += len(batch)
                contexts.append(context[current-len(batch):current])
            if pos != [len(macro), len(combat)] or current != len(context):
                raise ValueError("Incorrect feature grouping")
    return np.concatenate(cand), counts, np.concatenate(contexts), masks, domains


def expectation(logits, low, high):
    import numpy as np
    p = np.exp(logits - logits.max(-1, keepdims=True))
    c = low + (np.arange(logits.shape[-1]) + .5) * (high - low) / logits.shape[-1]
    return (p @ c) / p.sum(-1)


def task(lib, x, plan, weights, hidden, outputs):
    import numpy as np
    plan = np.ascontiguousarray(plan, dtype=np.int32)
    width = x.shape[1]
    arrays = [np.ascontiguousarray(v, dtype=np.float32) for v in (x, *weights)]
    x, a, b, c, d = arrays
    if (plan.shape != (len(plan), 2) or plan[:, 1].sum() != len(x)
            or x.ndim != 2 or not (1 <= plan[:, 1].min() <= plan[:, 1].max() <= 64)):
        raise ValueError("Invalid input shape")
    shapes = [(2, width, hidden), (2, hidden), (2, hidden, outputs), (2, outputs)]
    if not hidden:
        shapes = [(118, 256), (118,), (1,), (1,)]
    if [v.shape for v in arrays[1:]] != shapes:
        raise ValueError("Invalid matrix shapes")
    out = np.empty((len(x), 2) if outputs == 2 or not hidden else (len(x),), dtype=np.float32)
    args = [len(plan), len(x), width, hidden, outputs, plan.ctypes.data, *(v.ctypes.data for v in arrays),
            out.ctypes.data]

    def run(owners=(plan, arrays, out)):
        if not lib.arch11_run(*args):
            raise ValueError("Invalid head batch")

    run()
    # Validate all control rows and a stratified sample for the scalar erf path.
    if hidden:
        ref = np.empty_like(out)
        domain = np.repeat(plan[:, 0], plan[:, 1])
        for k in (0, 1):
            mask = domain == k
            if not mask.any():
                continue
            h = x[mask] @ a[k] + b[k]
            if hidden == 128:
                h = h.clip(min=0)
            else:
                # The validation sample spans both domains. Timing covers all rows.
                ids = np.flatnonzero(mask)
                take = ids[::max(1, len(ids) // 32)]
                mask = take
                h = x[take] @ a[k] + b[k]
                h = .5 * h * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
            z = h @ c[k] + d[k]
            ref[mask] = expectation(z, -2.5, 8.) if outputs == 128 else z.squeeze(-1) if outputs == 1 else z
            np.testing.assert_allclose(out[mask], ref[mask], atol=2e-5, rtol=2e-5)
    else:
        z = (x @ a.T + b).reshape(len(x), 2, 59)
        value = expectation(z, -2., 14.)
        combat = [bool(m & (1 << j)) for m, n in plan for j in range(n)]
        np.testing.assert_allclose(out, np.stack((value[:, 0], np.where(combat, value[:, 1], value[:, 0])), 1),
                                   atol=2e-5, rtol=2e-5)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite score")
    return run


def prepare(lib, w, inputs):
    import numpy as np
    cand, counts, ctx, masks, domains = inputs
    rng = np.random.default_rng(cost.SEED + 99)

    def mlp(x, blocks, hidden, outputs):
        width = x.shape[1]
        shapes = [(2, width, hidden), (2, hidden), (2, hidden, outputs), (2, outputs)]
        weights = [rng.standard_normal(shape, dtype=np.float32) / np.float32(math.sqrt(size))
                   for shape, size in zip(shapes, [width, width, hidden, hidden], strict=True)]
        return task(lib, x, blocks, weights, hidden, outputs)

    base = [w["policy_in"], w["policy_bias"], w["policy_out"][..., None], w["policy_offset"][:, None]]
    dummy = np.zeros(1, np.float32)
    tasks = dict(policy128=task(lib, cand, counts, base, 128, 1), policy512=mlp(cand, counts, 512, 1),
                 current_value=task(lib, ctx, masks, [w["value"], w["value_bias"], dummy, dummy], 0, 2))
    blocks = [(int(k), len(z)) for k, z in domains]
    selected = np.concatenate([z for k, z in domains])
    # A synthetic second input exists only inside this diagnostic value branch.
    value = np.concatenate((selected, rng.standard_normal(selected.shape, dtype=np.float32)), 1)
    tasks["scalar"] = mlp(value, blocks, 512, 1)
    tasks["hl128"] = mlp(value, blocks, 512, 128)
    # Price continuation on combat rows separately as a conservative extra call.
    combat = np.repeat([k == 1 for k, n in blocks], [n for k, n in blocks])
    extra = [(0, n) for k, n in blocks if k == 1]
    tasks["extra_scalar"] = mlp(value[combat], extra, 512, 1)
    tasks["extra_hl128"] = mlp(value[combat], extra, 512, 128)
    tasks["aux"] = mlp(value, [(0, n) for _, n in masks], 512, 2)
    tasks["phi"] = mlp(ctx, [(0, n) for _, n in masks], 256, 1)
    return tasks


def measure(tasks, guard):
    read = cost.thread_cycles()
    samples = {key: [] for key in tasks}
    for run in tasks.values():
        run()
    for i in range(6):
        guard()
        for key in list(tasks)[::1 if i % 2 == 0 else -1]:
            c, t = read(), time.perf_counter_ns()
            tasks[key]()
            us, cycles = (time.perf_counter_ns() - t) / 1000, read() - c
            samples[key].append((cycles / 512, us / 512))
    return {k: dict(cycles=round(statistics.median(c for c, t in v), 3),
                    wall_us=round(statistics.median(t for c, t in v), 3),
                    cycles_range=[round(f(c for c, t in v), 2) for f in (min, max)])
            for k, v in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", choices=("silent", "small"))
    args = parser.parse_args()
    native.setup()
    folder = args.folder.resolve(strict=True)
    if folder.parent != native.ART or not folder.name.startswith("arch11-shape-"):
        parser.error("Use a private build directory")
    target = folder / f"heads-{args.model}.json"
    if target.exists():
        raise FileExistsError(target)
    samples = []

    def guard():
        sample = native.guard()
        if samples and samples[0][0] != sample[0]:
            raise RuntimeError("Training segment changed")
        samples.append(sample)

    guard()
    lib, digest = build()
    rows = cost.frozen_rows()
    spec = cost.SHAPES[args.model]
    weights, _ = spec.make_weights(cost.SEED)
    inputs = extract(weights, cost.batches(rows, True), spec.heads, guard)
    guard()
    result = measure(prepare(lib, weights, inputs), guard)
    guard()
    evidence = dict(model=args.model, sha256=digest, segment=samples[0][0], decisions=len(rows),
                    counts=[sum(n for k, n in inputs[1] if k == d) for d in (0, 1)],
                    minimum_gib=[round(min(v), 3) for v in zip(*(s[1:] for s in samples))], heads=result)
    with target.open("x", encoding="utf-8") as file:
        json.dump(evidence, file, indent=2, allow_nan=False)
    print(args.model, {k: round(v["cycles"]) for k, v in result.items()}, evidence["minimum_gib"])


if __name__ == "__main__":
    main()
