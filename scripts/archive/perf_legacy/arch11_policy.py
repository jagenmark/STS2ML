"""Public-only 512-GELU policies. Only the historical pair copies the public context."""

import argparse
import ctypes as C
from functools import partial
import json
import math
from pathlib import Path
import time

import arch11_cost as cost
import arch11_deck as deck
import arch11_heads as heads
import arch11_native as native

FFN = {"small": 512, "silent": 1024, "ffn512": 512, "ffn768": 768}
ABI = {"small": 0x0A111200, "silent": 0x0A111400, "ffn512": 0x0A112200, "ffn768": 0x0A112300}
BASE = {"small": "0x1d9ca0000", "silent": "0x1daca0000", "ffn512": "0x1dbca0000", "ffn768": "0x1dcca0000"}
PIN = {"ffn512": "eea724208ee90226057a151d1b85e55c0abc2bf30f1b2ce99ec4944cafbd1ecd",
       "ffn768": "ef66cc535f1d0b0839c3cd1f77bf9a463ee725d15562d548b803c9e868e97b03",
       "small": "411f295301806b145933a25de4dc8ef85a003dc0ae0724f5d58fa3691d6acbc9",
       "silent": "72a18d6749d1b64924f4da7ed73ddf29326cab899a8fae2a571ffb7725e26654"}


def policy_source(name, key):
    ffn = FFN[key]
    legacy = key in ("small", "silent")
    src = native.private_source(name, ffn=ffn)
    if name == "schema10_actor.c":
        i = src.index("        macro[b] = dot(ctx, weights[VALUE]")
        j = src.index("        row_start[b]", i)
        export = """        if (!actor->public_context)
            return 1;
        memcpy(actor->public_context + b * width, ctx, width * sizeof(float));
""" if legacy else ""
        src = src[:i] + export + "        values[b] = macro[b] = 0.f;\n" + src[j:]
        if legacy:
            src = src.replace("    int cache_embeddings;", "    int cache_embeddings;\n    float *public_context;")
        src = src.replace("policy = width / 2;", "policy = 2 * width;")
        src = src.replace("count >= 56 &&", "count >= 14 &&")
        src = src.replace("(x > 0.0f ? x : 0.0f) * out[k]",
                          "(.5f * x * (1.f + erff(x * .7071067811865475f))) * out[k]")
    elif name == "schema12_actor.c":
        # Remove the entire 2 x 59 decoder. ABI slots for values are zeros.
        src = (src[:src.index("static float expected_value")] +
               src[src.index("API int schema12_forward"):src.index("    if (error)")] +
               "    return error;\n}\n")
    elif name == "schema13_actor.c":
        old = {512: "0x000D0001", 768: "0x0A110300", 1024: f"0x{native.ABI:08X}"}[ffn]
        src = src.replace(old, f"0x{ABI[key]:08X}")
        if legacy:
            src += "\nAPI void arch11_bind(Actor *a, float *ctx) { a->public_context = ctx; }\n"
    elif name == "schema13_shared_panels.h":
        old = f"STS2ML-arch11-x{ffn // 256}-" if ffn != 512 else "STS2ML-s13-v1-"
        src = src.replace(old, f"STS2ML-arch11-p-{key}-")
    return src


def build(key):
    path = native.build(actor_source=partial(policy_source, key=key), basename=f"policy_{key}",
                        base=BASE[key])
    if native.sha(path.read_bytes()) != PIN[key]:
        raise ValueError(f"Review private compiler output {path}")
    lib = native.wide_library(path, ABI[key])
    if hasattr(lib, "arch11_bind") != (key in ("small", "silent")):
        raise ValueError("Unexpected context ABI")
    return dict(path=path.relative_to(native.ROOT).as_posix(), sha256=native.sha(path.read_bytes()))


def actor(folder, key, reader=False, *, spec=None):
    import numpy as np
    import schema13_native as n13

    manifest = json.loads((folder / f"policy-build-{key}.json").read_text())
    path = (native.ROOT / manifest["path"]).resolve(strict=True)
    if (path.parent.parent != native.ART or not path.parent.name.startswith("arch11-shape-")
            or path.name != f"policy_{key}.dll" or native.sha(path.read_bytes()) != PIN[key]
            or manifest["sha256"] != PIN[key]):
        raise ValueError("Review private policy DLL")
    lib = native.wide_library(path, ABI[key])
    spec = spec or cost.SHAPES[key]
    if spec.ffn != FFN[key]:
        raise ValueError("FFN and private DLL must agree")
    w, expected = spec.make_weights(cost.SEED)
    rng = np.random.default_rng(cost.SEED + 99)
    for k, shape, width in (("policy_in", (2, 1024, 512), 1024), ("policy_bias", (2, 512), 1024),
                            ("policy_out", (2, 512), 512), ("policy_offset", (2,), 512)):
        w[k] = rng.standard_normal(shape, dtype=np.float32) / np.float32(math.sqrt(width))
        expected[k] = shape
    # Reading either critic array would contaminate the zero placeholders.
    w["value"].fill(np.nan)
    w["value_bias"].fill(np.nan)
    work = n13.NativeForward(lib, (256, spec.heads, spec.layers), expected)
    work.context = None
    if hasattr(lib, "arch11_bind"):
        work.context = np.empty((lib.max_batch, 256), dtype=np.float32)
        lib.arch11_bind.argtypes, lib.arch11_bind.restype = [C.c_void_p, C.c_void_p], None
        lib.arch11_bind(work.handle, work.context.ctypes.data)
    work.bind(w, expected)
    if work.panel_status != ("reader" if reader else "publisher"):
        raise ValueError("Unexpected panel status")
    return work


def check(work, data, spec, guard):
    import numpy as np

    plan = cost.batches(data, True)
    ref, _ = spec.make_weights(cost.SEED)
    x, counts, ctx, _, _ = heads.extract(ref, plan, spec.heads, guard)
    w = work.weights
    # Check all domain rows. The archive has no within-menu padding.
    domain = np.repeat([k for k, n in counts], [n for k, n in counts])
    scores = np.empty(len(domain))
    for k in (0, 1):
        ids = np.flatnonzero(domain == k)
        for start in range(0, len(ids), 192):
            guard()
            take = ids[start:start + 192]
            h = x[take] @ w["policy_in"][k] + w["policy_bias"][k]
            gelu = .5 * h * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
            scores[take] = gelu @ w["policy_out"][k] + w["policy_offset"][k]

    def p(v):
        exp = np.exp(v.astype(np.float64) - v.max())
        return exp / exp.sum()

    ci, bi, err, delta, logit = 0, 0, 0., 0., 0.
    for i, batch in enumerate(plan):
        if i % 48 == 0:
            guard()
        logits, values, macro = cost.forward(work, batch)
        if not np.isfinite(logits).all() or np.any(values != 0) or np.any(macro != 0):
            raise ValueError("Unexpected private or non-finite output")
        if work.context is not None:
            context = work.context[:len(batch)]
            if not np.isfinite(context).all():
                raise ValueError("Non-finite diagnostic context")
            delta = max(delta, float(np.max(np.abs(context - ctx[bi:bi+len(batch)]))))
        for k in (0, 1):
            for j, row in enumerate(batch):
                if row[0][0] != k:
                    continue
                count = len(row[1])
                expected = scores[ci:ci+count] + row[2]
                if (not np.isfinite(expected).all() or np.any(row[2] <= -1e6)
                        or np.any(logits[j, count:] > -1e6) or np.any(logits[j, :count] <= -1e6)):
                    raise ValueError("Mismatch in legal set")
                err = max(err, float(np.max(np.abs(p(logits[j, :count]) - p(expected)))))
                logit = max(logit, float(np.max(np.abs(logits[j, :count] - expected))))
                ci += count
        bi += len(batch)
    if ci != len(x) or bi != 512 or err > 2e-5 or delta > 2e-5:
        raise ValueError(f"Unexpected mismatch {ci} {bi} {err} {delta}")
    return dict(rows=bi, choices=ci, max_prob=err, max_logit=logit,
                max_context=delta if work.context is not None else None)


def run(folder, mode, choice, layout):
    start = time.time()
    samples = []

    def guard():
        v = native.guard()
        if samples and v[0] != samples[0][0]:
            raise RuntimeError("Training segment changed")
        samples.append(v)

    guard()
    if mode == "build":
        return build(choice)
    rows = cost.frozen_rows()
    variants, _, _ = deck.layouts(rows)
    if mode == "check":
        result = check(actor(folder, choice), variants[layout], cost.SHAPES[choice], guard)
    else:
        spec = cost.SHAPES["s13"]
        actors = {"s13-pooled": spec.actor(cost.library(spec, folder), cost.SEED)}
        plans = {"s13-pooled": cost.batches(rows, mode == "mix")}
        for key in deck.MODELS:
            for name in deck.LAYOUTS:
                guard()
                receipt = json.loads((folder / f"policy-check-{key}-{name}.json").read_text())
                if receipt["rows"] != 512 or receipt["choices"] != 2642:
                    raise ValueError("Check all public policy rows")
                label = f"{key}-{name}"
                actors[label] = actor(folder, key, reader=name != "pooled")
                plans[label] = cost.batches(variants[name], mode == "mix")
        result = dict(results=cost.paired(actors, plans, choice, guard,
                                          cost.layout_info(rows)[1] if mode == "one" else None))
    guard()
    result["meta"] = dict(segment=samples[0][0], cpu=native.psutil.Process().cpu_affinity(), start=start,
                          duration=round(time.time() - start, 3),
                          minimum_gib=[round(min(v), 3) for v in zip(*(s[1:] for s in samples))])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("build", "check", "one", "mix"))
    parser.add_argument("choice", choices=(*deck.MODELS, "a", "b"))
    parser.add_argument("layout", nargs="?", choices=deck.LAYOUTS)
    args = parser.parse_args()
    native.setup()
    folder = args.folder.resolve(strict=True)
    if folder.parent != native.ART or not folder.name.startswith("arch11-shape-"):
        parser.error("Use a private build directory")
    if ((args.choice in deck.MODELS) != (args.mode in ("build", "check"))
            or bool(args.layout) != (args.mode == "check")):
        parser.error("Build a model, check a model and layout, or time all in order a or b")
    suffix = "-" + args.layout if args.layout else ""
    target = folder / f"policy-{args.mode}-{args.choice}{suffix}.json"
    if target.exists():
        raise FileExistsError(target)
    result = run(folder, args.mode, args.choice, args.layout)
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(target.name, result.get("meta"))
    if "results" in result:
        print({k: round(v["sum_cycles"] / 512e6, 3) for k, v in result["results"].items()})
    else:
        print({k: v for k, v in result.items() if k != "meta"})


if __name__ == "__main__":
    main()
