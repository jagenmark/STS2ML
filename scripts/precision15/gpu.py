"""Exclusive read-only ROCm probe. No optimizer, training data writes or new rollouts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
from pathlib import Path
import random
from statistics import median
import sys
import threading
from time import perf_counter
from unittest.mock import patch

from common import PIN, check_window, decisions, fidelity, model, np, save
from actor import actors
from schema15.native_actor import Prepared
from schema15.s15_main import exclusive


def batch512(rows):
    """Reuse the frozen panel in order. Select the last row to align the encoder's K."""
    from schema15.packed_batch import collate

    staged = Prepared(rows).rows
    order = [i % len(rows) for i in range(511)]
    total = sum(staged[i].input.board for i in order)
    order.append(next(i for i, r in enumerate(staged) if (total + r.input.board) % 16 == 0))
    items = [rows[i] for i in order]
    b = collate(items).public
    if b.board.total % 16:
        raise ValueError("Unaligned encoder")
    return b, np.array([bool(d.macro) for d in items])


@contextmanager
def precision(m, scope, mode, grad_fmt):
    from schema15 import packed_model as pm
    from products import FP8, encode, transposed

    project = pm.project
    cache = {}
    layers = []
    for name, layer in m.actor.named_modules():
        if not (getattr(layer, "bf16", False) and hasattr(layer, "weight")):
            continue
        if name.startswith("blocks.") and (scope == "trunk" or
                (scope == "ffn" and name.endswith(("fc1", "fc2")))):
            w = encode(layer.weight.detach())
            cache[layer] = w, transposed(w)
        else:
            layer._bf16_w = layer.weight.detach().bfloat16()
            layers.append(layer)
    if len(cache) != {"bf16": 0, "ffn": 8, "trunk": 16}[scope]:
        raise ValueError("Projection coverage mismatch")

    def mixed(layer, x):
        if layer in cache:
            return FP8.apply(x, layer.weight, cache[layer], mode, grad_fmt) + layer.bias
        return project(layer, x)

    try:
        with patch.object(pm, "project", mixed):
            yield
    finally:
        for layer in layers:
            layer._bf16_w = None


def policy_probe(m, b, macro, mode, grad_fmt, guard):
    """Use a fixed zero-sum vector on each legal menu to check the policy Jacobian."""
    import torch
    from products import errors, timing

    dense = b.sparse.scatter()
    v = torch.randn(b.legal.shape, device="cuda").masked_fill(~b.legal, 0)
    v = (v - v.sum(1, True) / b.legal.sum(1, True)).masked_fill(~b.legal, 0) / len(v)

    @torch.no_grad()
    def infer():
        return m.policy(b, dense).logits

    def step():
        m.zero_grad(set_to_none=True)
        logits = m.policy(b, dense).logits
        logits.backward(v)
        return logits.detach()

    def grad():
        return torch.cat([p.grad.flatten() for p in m.actor.parameters() if p.grad is not None])

    with precision(m, "bf16", mode, grad_fmt):
        ref = step().cpu().numpy()
        ref_grad = grad()
        step()
        control = errors(ref_grad, grad())
    out = {"bf16_repeat": control, "rows": len(v), "board": b.board.total, "menu": b.menu.total}
    for scope in (["bf16", "ffn", "trunk"] if mode else ["bf16"]):
        with precision(m, scope, mode, grad_fmt):
            scores = step().cpu().numpy()
            result = dict(fidelity=fidelity(ref, scores, macro), gradients=errors(ref_grad, grad()))
            result["timing"] = timing({"forward": infer, "forward_backward": step},
                                      guard, repeat=10, rounds=7)
            out[scope] = result
            print("policy", scope, result["fidelity"]["all"], result["gradients"],
                  {k: v["ms"] for k, v in result["timing"].items()}, flush=True)
    return out, step


def combined(path, models, rows, m, step, mode, grad_fmt, guard):
    """Overlap eight CPU actor streams with a fixed count of policy forward/backward passes."""
    import torch
    batch = Prepared(rows)
    workers = 8
    ready = threading.Barrier(workers + 1, timeout=60)
    start = threading.Barrier(workers + 1, timeout=60)
    done = threading.Barrier(workers + 1, timeout=60)
    pairs = [("bf16", "bf16"), ("ffn", "bf16"), ("all", "bf16")]
    if mode:
        pairs += [("bf16", "trunk"), ("all", "trunk"), ("ffn", "ffn")]
    order = []
    rng = random.Random(1804)
    for i in range(6):
        rng.shuffle(pairs)
        order.extend((i, *p) for p in pairs)
    samples = {f"{a}_{b}": [] for a,b in pairs}
    # Choose the number of GPU passes once, independent of the tested precisions.
    with precision(m, "bf16", mode, grad_fmt):
        step()
        torch.cuda.synchronize()
        t = perf_counter()
        for _ in range(10):
            step()
        torch.cuda.synchronize()
        repeat = max(1, min(160, round(4.0 / (perf_counter()-t))))

    def lane(idx):
        offset = len(rows)*idx//workers
        seq = Prepared(batch.rows[offset:] + batch.rows[:offset])
        funcs = {k: obj.bind(seq).run for k, obj in models.items()}
        for _, name, _ in order:
            ready.wait()
            start.wait()
            funcs[name]()
            done.wait()

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(lane, i) for i in range(workers)]
        try:
            for i, cpu, gpu in order:
                guard()
                ready.wait()
                with precision(m, gpu, mode, grad_fmt):
                    torch.cuda.synchronize()
                    t0 = perf_counter()
                    start.wait()
                    for _ in range(repeat):
                        step()
                    torch.cuda.synchronize()
                    gpu_s = perf_counter()-t0
                    done.wait()
                    total = perf_counter()-t0
                if i:
                    samples[f"{cpu}_{gpu}"].append(dict(wall_s=total, gpu_s=gpu_s))
            for f in futures:
                f.result()
        finally:
            for barrier in (ready, start, done):
                barrier.abort()
    summary = {k: median(s["wall_s"] for s in v) for k,v in samples.items()}
    print("combined", repeat, summary, flush=True)
    save(path / "combined.json", dict(gpu_passes=repeat, cpu_menus=workers*len(rows),
                                      median_wall_s=summary, samples=samples))


def run(path, native_root):
    import torch
    from products import probe, screen
    from schema15.gpu_benchmark import Guard

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Expected ROCm")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "")
    if "gfx1201" not in str(arch) and "9070 XT" not in props.name:
        raise RuntimeError(f"Unexpected device {props}")
    torch.manual_seed(1805)
    torch.set_num_threads(1)
    budget = Guard(device)

    def guard():
        check_window()
        budget.check()

    info = dict(device=props.name, arch=arch, torch=str(torch.__version__),
                hip=torch.version.hip, checkpoint=PIN)
    print(info, flush=True)
    results, mode, fmt = probe() if "--bf16-only" not in sys.argv else ([], None, None)
    save(path / "support.json", dict(info, probes=results, chosen=str(mode), grad=str(fmt)))
    if mode and "--policy-only" not in sys.argv:
        for k, n in [(256,768), (768,256), (256,256)]:
            guard()
            result = screen(18688, k, n, mode, fmt, guard)
            save(path / f"gemm-{k}-{n}.json", result)
    gc.collect()
    torch.cuda.empty_cache()
    guard()
    rows = decisions()
    m = model()
    models = actors(native_root, m, ["bf16", "ffn", "all"])
    b, macro = batch512(rows)
    m.to(device)
    b = b_to_device(b, device)
    guard()
    stats, step = policy_probe(m, b, macro, mode, fmt, guard)
    save(path / "policy.json", stats)
    combined(path, models, rows, m, step, mode, fmt, guard)
    guard()
    save(path / "resources.json", budget.result())


def b_to_device(b, device):
    from schema15.packed_batch import _move
    return _move(b, device)


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        rows = decisions()
        b, _ = batch512(rows)
        with precision(model(), "bf16", None, None):
            print(b.board.total, b.menu.total)
    else:
        check_window()
        with exclusive():
            root = Path(sys.argv[1]).resolve()
            out = root / sys.argv[2]
            out.mkdir()
            run(out, root)
