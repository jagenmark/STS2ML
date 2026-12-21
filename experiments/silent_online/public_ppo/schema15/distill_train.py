"""Streaming Phase 3 offline fit. Optimization and validation use separate seed lineages."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
import gc
import io
from itertools import islice
import json
import math
import multiprocessing
from pathlib import Path
import pickle
import random
import shutil
from time import perf_counter

import numpy as np
import torch

from . import distill_shards as ds
from .export import export_actor, load_actor
from .model import SHAPES
from .native_actor import NativeActor
from .packed_batch import collate
from .packed_forest import PublicForest
from .packed_model import PackedSchema15Model
from .trace import guard

DOMAINS = ("combat", "macro")
HEADS = ("value_combat", "value_macro", "continuation_combat")
SHAPES_BY_NAME = {"x".join(map(str, s)): s for s in SHAPES}
SEED = 1532096


def counts(rows):
    # Two policy counts, three public counts and three privileged counts.
    n = np.zeros(8, np.int64)
    for r in rows:
        m = int(r.decision.macro)
        n[m] += int(len(r.logp) > 1)
        n[2 + m] += 1
        n[4] += 1 - m
        if r.private:
            n[5 + m] += 1
            n[7] += 1 - m
    return n


def pack(rows, device, *, validate=True, forest=False):
    n = len(rows)
    width = max((len(r.private[0]) for r in rows if r.private), default=0)
    private = np.zeros((2, n, width), np.int64)
    logp = np.zeros((n, max(len(r.logp) for r in rows)), np.float32)
    public = np.zeros((n, 2), np.float32)
    privileged = np.zeros_like(public)
    probs = np.zeros((n, 2, 56), np.float32)
    for i, r in enumerate(rows):
        logp[i, : len(r.logp)] = r.logp
        public[i, : len(r.public)] = r.public
        if r.private:
            private[:, i, : len(r.private[0])] = r.private
            probs[i, : len(r.probs)] = r.probs
            privileged[i, : len(r.privileged)] = r.privileged
    decisions = [r.decision for r in rows]
    sidecars = dict(
        choices=[r.choice for r in rows],
        private=tuple(torch.from_numpy(private)),
    )
    batch = (
        PublicForest(decisions).slice(range(n), **sidecars)
        if forest
        else collate(decisions, validate=validate, **sidecars)
    )
    labels = tuple(torch.from_numpy(a) for a in (logp, public, probs, privileged))
    return transfer(batch, labels, device)


def transfer(batch, labels, device):
    if device == "cpu":
        return batch, labels
    return batch.to(device), tuple(x.to(device, non_blocking=True) for x in labels)


def terms(model, batch, labels):
    policy, z = model(batch)
    b = batch.public
    # Public means use exactly zero private features, even after fut_out learns.
    zero = model.critic(policy.context, b.macro)
    return sums(
        policy.logits,
        torch.stack(z, 1),
        torch.stack(zero, 1),
        model.critic.centers,
        b.legal,
        b.macro,
        batch.private[0].ne(0).any(1),
        labels,
    )


def sums(logits, z, zero, centers, legal, macro, valid, labels):
    """Return additive FP32 statistics. No microbatch means or padded log(0) products."""
    lt, public, probs, privileged = labels
    ls = logits.float().masked_fill(~legal, -torch.inf).log_softmax(-1).masked_fill(~legal, 0)
    p = lt.exp().masked_fill(~legal, 0)
    choice = legal.sum(1) > 1
    domains = torch.stack((~macro, macro), 1) & choice[:, None]
    ce = (domains * -(p * ls).sum(1, keepdim=True)).sum(0)
    entropy = (domains * -(p * lt).sum(1, keepdim=True)).sum(0)
    masks = torch.stack((~macro, macro, ~macro), 1)

    def heads(x, private):
        mask = masks & valid[:, None] if private else masks
        return (x[:, [0, 0, 1]] * mask).sum(0)

    lz = z.float().log_softmax(-1)
    priv_ce = heads(-(probs * lz).sum(-1), True)
    priv_h = heads(-torch.special.xlogy(probs, probs).sum(-1), True)
    public_sq = heads(((zero.float().softmax(-1) @ centers) - public).square(), False)
    priv_sq = heads(((lz.exp() @ centers) - privileged).square(), True)
    return torch.cat((ce, entropy, priv_ce, priv_h, public_sq, priv_sq))


def objective(t, n, value_weight=0.1):
    """Normalize each microbatch contribution by the entire effective step."""

    def head_mean(values, sizes):
        coefficients = (sizes > 0) / np.maximum(sizes, 1) / max(1, np.count_nonzero(sizes))
        return values @ values.new_tensor(coefficients)

    kl = t[:2] - t[2:4]
    policy = (kl[0] + 2 * kl[1]) / max(1, int(n[0] + 2 * n[1]))
    return (
        policy
        + value_weight * head_mean(t[4:7], n[5:])
        + value_weight * head_mean(t[10:13], n[2:5])
    )


def learning_rate(step, total, lr, min_lr, warmup_steps, schedule):
    """One-based optimizer steps across all passes, including each short final batch."""
    if step <= warmup_steps:
        return lr * step / warmup_steps
    if schedule == "constant" or total == 1:
        return lr
    start = max(1, warmup_steps)
    progress = (step - start) / (total - start)
    return min_lr + (lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2


def report(t, n):
    if not np.isfinite(t).all():
        raise ValueError("Nonfinite validation")
    policy, values = {}, {}
    for i, name in enumerate(DOMAINS):
        count = int(n[i])
        policy[name] = dict(
            count=count,
            kl=float(t[i] - t[i + 2]) / count if count else None,
            ce=float(t[i]) / count if count else None,
            entropy=float(t[i + 2]) / count if count else None,
        )
    for j, kind in enumerate(("public", "privileged")):
        values[kind] = {}
        for i, name in enumerate(HEADS):
            count = int(n[2 + j * 3 + i])
            cell = dict(count=count, rmse=math.sqrt(t[10 + j * 3 + i] / count) if count else None)
            if j:
                cell.update(
                    ce=float(t[4 + i]) / count if count else None,
                    kl=float(t[4 + i] - t[7 + i]) / count if count else None,
                )
            values[kind][name] = cell
    ok = all(c["count"] and c["rmse"] <= 0.25 for head in values.values() for c in head.values())
    both = all(c["count"] for c in policy.values())
    score = sum(c["kl"] for c in policy.values()) / 2 if both else None
    return dict(
        policy=policy,
        values=values,
        value_gate=ok,
        mean_kl=score,
        passed=ok and both and all(c["kl"] <= 0.05 for c in policy.values()),
    )


def prefetch(folder, header, items):
    """Overlap one verified decode with GPU work. Keep shuffling on the consumer."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for item in items:
            previous = pending
            pending = pool.submit(ds.load_shard, folder, header, item)
            if previous is not None:
                yield previous.result()
        if pending is not None:
            yield pending.result()


def batches(folder, index, part, size, epoch, *, plan=False):
    """Shuffle either real rows or lightweight addresses with the same RNG stream."""
    items = list(index["items"][part])
    rng = random.Random(SEED + epoch)
    if part == "train":
        rng.shuffle(items)

    h = ds.header(index["teachers"], "FIT", part)

    def stream():
        shards = (
            ([(item, i) for i in range(item["rows"])] for item in items)
            if plan
            else prefetch(folder, h, items)
        )
        for rows in shards:
            if part == "train":
                rng.shuffle(rows)
            if not plan:
                check_openings(rows, index.get("openings", {}))
            yield from rows

    it = stream()
    while rows := list(islice(it, size)):
        if part == "train":
            rng.shuffle(rows)
        yield rows


def check_openings(rows, openings):
    for row in rows:
        if row.opening is not None and openings.get(row.opening) != row.seed:
            raise ValueError("Unregistered opening lineage")


def prepare(rows, micro):
    return counts(rows), [
        pack(rows[i : i + micro], "cpu", forest=True) for i in range(0, len(rows), micro)
    ]


def init_worker(folder, index_sha):
    global registered
    path = folder / "index.json"
    if ds.sha(path) != index_sha:
        raise ValueError("Shard manifest changed before worker startup")
    registered = ds.read(path).get("openings", {})
    torch.set_num_threads(1)
    # Most decoded objects die as soon as the batch is packed. Avoid scanning
    # large, still-live trees on each generation-zero collection.
    gc.set_threshold(100000, 10, 10)


def prepare_job(folder, header, plan, micro):
    """Verify whole shards, including boundary shards shared by successive steps."""
    shards = {}
    rows = []
    for item, i in plan:
        name = item["name"]
        if name not in shards:
            shards[name] = ds.load_shard(folder, header, item)
            check_openings(shards[name], registered)
        rows.append(shards[name][i])
    # Send one contiguous message per step. Avoid Windows shared-storage handles
    # for hundreds of small tensors, including unsupported legacy uint16 storage.
    buf = io.BytesIO()
    writer = pickle.Pickler(buf, protocol=5)
    writer.dispatch_table = {torch.Tensor: lambda x: (torch.from_numpy, (x.numpy(),))}
    writer.dump(prepare(rows, micro))
    return buf.getvalue()


def prepared(folder, index, part, size, epoch, micro, pool, workers):
    plans = batches(folder, index, part, size, epoch, plan=pool is not None)
    if pool is None:
        for rows in plans:
            yield prepare(rows, micro)
        return
    header = ds.header(index["teachers"], "FIT", part)
    pending = deque()
    try:
        for plan in plans:
            pending.append(pool.submit(prepare_job, folder, header, plan, micro))
            if len(pending) >= 2 * workers:
                yield pickle.loads(pending.popleft().result())
        while pending:
            yield pickle.loads(pending.popleft().result())
    finally:
        for job in pending:
            job.cancel()


def step(model, optimizer, prepared_batch, device, value_weight=0.1):
    n, slices = prepared_batch
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for batch, labels in slices:
        t = terms(model, *transfer(batch, labels, device))
        loss = objective(t, n, value_weight)
        loss.backward()
        total = total + loss.detach()
    if not torch.isfinite(total):
        raise ValueError("Nonfinite distillation loss")
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    optimizer.step()
    return float(total)


@torch.no_grad()
def validate(model, folder, index, micro, device, pool=None, workers=0):
    model.eval()
    totals = np.zeros(16)
    n = np.zeros(8, np.int64)
    stream = prepared(folder, index, "validation", micro, 0, micro, pool, workers)
    for i, (sizes, slices) in enumerate(stream):
        if i % 64 == 0:
            training_guard(folder.parent, device)
        totals += terms(model, *transfer(*slices[0], device)).cpu().numpy()
        n += sizes
    return report(totals, n)


@torch.no_grad()
def smoke(data, decisions, bf16):
    reference = load_actor(data)
    native = NativeActor(data)
    if native.bf16 != bf16:
        raise ValueError("Native precision mismatch")
    for decision in decisions:
        expected = reference(decision).probabilities.numpy()
        pred = native.predict([decision])
        if not pred.legal.all() or not np.isfinite(pred.logits).all():
            raise ValueError("Invalid native export")
        np.testing.assert_allclose(
            pred.probabilities[0], expected, atol=0.001 if bf16 else 2e-5, rtol=0
        )


def export(folder, path, result, decisions):
    model = PackedSchema15Model(SHAPES_BY_NAME[result["shape"]])
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
    paths = [path]
    for name in ("fp32", "bf16"):
        data = export_actor(model.actor, bf16=name == "bf16")
        smoke(data, decisions, name == "bf16")
        out = folder / f"actor-{name}.bin"
        ds.publish(out, data)
        paths.append(out)
    backup = folder / "rollback"
    backup.mkdir()
    hashes = {}
    for p in paths:
        hashes[p.name] = ds.sha(p)
        shutil.copyfile(p, backup / p.name)
        if ds.sha(backup / p.name) != hashes[p.name]:
            raise ValueError("Rollback copy mismatch")
    result.update(files=hashes, checkpoint=path.name)
    ds.write_json(backup / "selected.json", result)
    ds.write_json(folder / "selected.json", result)


def training_guard(root, device):
    guard()
    if (root / "STOP").exists() or (
        device == "cuda"
        and not (ds.bundle.ROOT / "public-ppo-schema14-v114-main" / "STOP").is_file()
    ):
        raise InterruptedError("Phase 3 stopped or Schema 14 no longer paused")


def student_path(root, shape, name):
    if name is None:
        name = "student-" + shape
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Expected a student subdirectory name")
    return root / name


def train(
    root,
    *,
    shape=ds.DEFAULT,
    device="cpu",
    passes=3,
    effective=4096,
    micro=128,
    lr=1e-4,
    min_lr=5e-5,
    warmup_steps=0,
    schedule="constant",
    value_weight=0.1,
    out_dir=None,
    export_best=False,
    workers=None,
    benchmark_steps=0,
):
    if workers is None:
        workers = 6 if device == "cuda" else 0
    if (
        min(passes, micro, effective) < 1
        or min(workers, benchmark_steps, warmup_steps, min_lr, value_weight) < 0
        or not all(math.isfinite(x) for x in (lr, min_lr, value_weight))
        or lr <= 0
        or schedule not in ("constant", "cosine")
        or (schedule == "cosine" and min_lr > lr)
    ):
        raise ValueError("Invalid distillation configuration")
    training_guard(root, device)
    ds.reserve(root, ds.GIB)
    torch.set_num_threads(1)
    if device == "cuda":
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("Exclusive ROCm learner required")
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(SEED)
    folder = root / "fit"
    index = ds.read(folder / "index.json")
    files = index["items"]["train"] + index["items"]["validation"]
    if (
        index["contract"] != ds.contract()
        or index["stream"] != "FIT"
        or ds.sha(root / "seeds.json") != index["seeds"]
        or ds.read(root / "seeds.json") != ds.seed_manifest()
        or len({i["name"] for i in files}) != len(files)
        or any(i["rows"] <= 0 for i in files)
        or sum(i["rows"] for i in files) != index["stats"]["rows"]
        or not all(index["items"][k] for k in ("train", "validation"))
    ):
        raise ValueError("Unverified dataset")
    train_rows = sum(i["rows"] for i in index["items"]["train"])
    total = passes * math.ceil(train_rows / effective)
    if warmup_steps > total or benchmark_steps > math.ceil(train_rows / effective):
        raise ValueError("Warmup exceeds training or benchmark exceeds one pass")
    out = student_path(root, shape, out_dir)
    out.mkdir()
    model = PackedSchema15Model(SHAPES_BY_NAME[shape], bf16=device == "cuda").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    config = dict(
        shape=shape,
        contract=ds.contract(),
        trainer=ds.sha(Path(__file__)),
        seeds=index["seeds"],
        teachers=index["teachers"],
        index=ds.sha(folder / "index.json"),
        micro=micro,
        effective=effective,
        seed=SEED,
        bf16=device == "cuda",
        lr=lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        schedule=schedule,
        value_weight=value_weight,
        export_best=export_best,
        passes=passes,
        total_steps=total,
        workers=workers,
        clip=0.5,
    )
    executor = (
        ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(folder, config["index"]),
        )
        if workers
        else nullcontext()
    )
    with executor as pool:
        return fit(model, optimizer, folder, index, out, config, device, pool, benchmark_steps)


def fit(model, optimizer, folder, index, out, config, device, pool, benchmark_steps):
    workers, micro = config["workers"], config["micro"]
    best = None
    steps = 0
    seen = 0
    start = last = perf_counter()
    waiting = 0.0
    for epoch in range(1, config["passes"] + 1):
        model.train()
        stream = prepared(folder, index, "train", config["effective"], epoch, micro, pool, workers)
        for batch in stream:
            if benchmark_steps:
                waiting += perf_counter() - last
            training_guard(folder.parent, device)
            steps += 1
            rate = learning_rate(
                steps,
                config["total_steps"],
                config["lr"],
                config["min_lr"],
                config["warmup_steps"],
                config["schedule"],
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            loss = step(model, optimizer, batch, device, config["value_weight"])
            if benchmark_steps:
                seen += int(batch[0][2] + batch[0][3])
                if device == "cuda":
                    torch.cuda.synchronize()
                last = perf_counter()
                if steps == 1:
                    warm, first, waiting = last, seen, 0.0
                if steps == benchmark_steps:
                    end = perf_counter()
                    result = dict(
                        steps=steps,
                        rows=seen,
                        seconds=end - start,
                        rows_per_second=seen / (end - start),
                        loss=loss,
                    )
                    if steps > 1:
                        result.update(
                            warm_rows_per_second=(seen - first) / (end - warm),
                            warm_input_wait_seconds=waiting,
                            first_step_seconds=warm - start,
                        )
                    print(json.dumps(result), flush=True)
                    ds.write_json(out / "benchmark.json", result)
                    return result
            if steps % 50 == 0:
                print(dict(epoch=epoch, steps=steps, loss=loss, lr=rate), flush=True)
        metrics = validate(model, folder, index, micro, device, pool, workers)
        if ds.sha(folder / "index.json") != config["index"]:
            raise ValueError("Shard manifest changed during fit")
        result = dict(**config, epoch=epoch, steps=steps, metrics=metrics)
        print(json.dumps(result, allow_nan=False), flush=True)
        path = out / f"pass-{epoch}.pt"
        ds.reserve(out, 256 * 2**20)
        _save(
            path,
            dict(
                **result,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                torch_rng=torch.get_rng_state(),
            ),
        )
        result["resume_sha256"] = ds.sha(path)
        ds.write_json(path.with_suffix(".json"), result)
        score = metrics["mean_kl"]
        eligible = config["export_best"] or metrics["value_gate"]
        if eligible and score is not None and (best is None or score < best[0]):
            best = score, path, result
    if best is None:
        raise RuntimeError("No pass satisfies all value gates and both domain counts")
    _, path, result = best
    if ds.sha(path) != result["resume_sha256"]:
        raise ValueError("Selected resume checkpoint changed")
    probes = {}
    for batch in batches(folder, index, "validation", micro, 0):
        for row in batch:
            if len(row.logp) > 1:
                probes.setdefault(row.decision.macro, row.decision)
        if len(probes) == 2:
            break
    if len(probes) != 2:
        raise ValueError("Missing validation choice for native smoke check")
    export(out, path, result, tuple(probes.values()))
    return result


def _save(path, checkpoint):
    from schema14_ema_archive import _install

    _install(path, lambda f: torch.save(checkpoint, f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ds.ROOT)
    parser.add_argument("--shape", choices=SHAPES_BY_NAME, default=ds.DEFAULT)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--micro", type=int, default=128)
    parser.add_argument("--effective", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--value-weight", type=float, default=0.1)
    parser.add_argument("--out-dir", help="New student subdirectory name under root")
    parser.add_argument(
        "--export-best",
        action="store_true",
        help="Export lowest mean KL for diagnostic games even if gates fail",
    )
    parser.add_argument("--workers", type=int, help="CPU packing processes (ROCm 6, CPU 0)")
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=0,
        help="Stop after N optimizer steps without checkpoint or export",
    )
    parser.add_argument("--exclusive-rocm", action="store_true")
    args = parser.parse_args()
    options = vars(args).copy()
    device = "cuda" if options.pop("exclusive_rocm") else "cpu"
    result = train(device=device, **options)
    if not args.benchmark_steps and not args.export_best and not result["metrics"]["passed"]:
        raise SystemExit("Offline gates failed. Do not screen.")


if __name__ == "__main__":
    main()
