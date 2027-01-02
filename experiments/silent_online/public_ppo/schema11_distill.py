"""Collect frozen Schema 10 EMA decisions and train a Schema 11 PPO warm start."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from time import perf_counter
import zlib

import settings  # set BLAS threads before importing NumPy
import numpy as np


def collect_shard(path, teacher_path, decisions, validation, seed, act_list, worker):
    from numeric import SCHEMA, pack, wire
    from ppo_actor import MAX_EPISODE, distribution, evaluation_weights
    from ppo_timed import verify_runtime
    from rollout import Rollout, native
    from schema10_model import checkpoint_configuration, infer
    from schema10_features import sizes as teacher_sizes
    from schema11_features import sizes as student_sizes

    if SCHEMA != 11 or not settings.PATCH_RUNTIME:
        raise ValueError("Collection requires Schema 11 and its v0.114 runtime")
    runtime = verify_runtime(settings.PATCH_RUNTIME)
    teacher = evaluation_weights(teacher_path, "ema")
    if int(teacher["schema"]) != 10:
        raise ValueError("Distillation requires a frozen Schema 10 EMA teacher")
    checkpoint_configuration(teacher)
    rng = np.random.default_rng(np.random.SeedSequence([seed, worker]))
    lengths = []
    act1_runs = Counter()
    act1_decisions = Counter()
    host_errors = 0
    reported = 0
    with closing(sqlite3.connect(path)) as db, tempfile.TemporaryDirectory() as work:
        db.executescript("""
            CREATE TABLE metadata (json TEXT NOT NULL);
            CREATE TABLE decisions (
                id INTEGER PRIMARY KEY, split TEXT NOT NULL, run TEXT NOT NULL, step INTEGER NOT NULL,
                actions BLOB NOT NULL, board BLOB NOT NULL, candidates BLOB NOT NULL, offsets BLOB NOT NULL,
                prior BLOB NOT NULL, mask BLOB NOT NULL, policy BLOB NOT NULL,
                value REAL NOT NULL, combat INTEGER NOT NULL, macro_value REAL,
                UNIQUE(run, step)
            );
        """)
        db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(dict(
            teacher=str(teacher_path), teacher_ema_steps=int(teacher["ema_steps"]), seed=seed, decisions=decisions,
            validation=validation, id_version=int(teacher["id_version"]), act_list=act_list, **runtime,
        )),))
        game = Rollout(Path(work) / "host", act_list=act_list)
        try:
            for split, remaining in (("train", decisions - validation), ("validation", validation)):
                episode = 0
                while remaining:
                    run = f"PPO11_DISTILL_{seed}_{split}_{episode}" + (f"_W{worker}" if worker else "")
                    game.reset(run)
                    act1 = game.act_name
                    act1_runs[act1] += 1
                    for step in range(min(remaining, MAX_EPISODE)):
                        if game.phase == "game_over":
                            break
                        ticket, student_row, teacher_row = game.features(include_teacher=False, schema10_pair=True)
                        board, docs, prior, _ = student_row
                        combat, tokens11, _ = student_sizes(board)
                        teacher_combat, tokens10, _ = teacher_sizes(teacher_row[0])
                        if (not np.array_equal(prior, teacher_row[2]) or combat != teacher_combat
                                or len(docs) != len(teacher_row[1])):
                            raise ValueError("Teacher and student decision binding diverged")
                        choices = [(action.kind, action.args) for action in game._pending[1]]
                        mask = prior > -1e6
                        logits, value, macro_value = infer(teacher, [teacher_row], all_values=True, borrow=True)
                        policy = np.zeros(len(prior), np.float64)
                        policy[mask] = distribution(logits[0, mask])
                        data, offsets = pack(docs)
                        action = int(rng.choice(len(prior), p=policy))
                        state = game._state
                        try:
                            game.step(ticket, action)
                        except (native.NativeError, TimeoutError) as error:
                            host_errors += 1
                            print(f"{run} step {step}, {act1}, {state.get('event_id')}, "
                                  f"{choices[action]}: {error}", flush=True)
                            if host_errors > 40:
                                raise RuntimeError(f"Collector {worker} reached its host error limit") from error
                            game.close()
                            game = Rollout(Path(work) / f"host-{host_errors}", act_list=act_list)
                            break
                        db.execute("""
                            INSERT INTO decisions (
                                split, run, step, actions, board, candidates, offsets, prior, mask, policy,
                                value, combat, macro_value
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (split, run, step, wire(choices), zlib.compress(board, 1), zlib.compress(data, 1),
                              offsets.astype("<i8").tobytes(), prior.astype("<f4", copy=False).tobytes(),
                              mask.tobytes(), policy.astype("<f4").tobytes(), float(value[0]),
                              combat, float(macro_value[0]) if combat else None))
                        lengths.append((tokens10, tokens11))
                        act1_decisions[act1] += 1
                        remaining -= 1
                    episode += 1
                    db.commit()
                    if len(lengths) // 5000 > reported // 5000 or len(lengths) == decisions:
                        print(f"Collector {worker}: {len(lengths)}/{decisions} decisions", flush=True)
                        reported = len(lengths)
        finally:
            game.close()
        db.execute("CREATE INDEX decisions_split ON decisions(split)")
        db.commit()
    return lengths, act1_runs, act1_decisions, host_errors


def collect(path, teacher_path, decisions, seed, validation_fraction, *, act_list=None, workers=1):
    from rollout import PATCH_RUNTIME

    started = perf_counter()
    act_list = settings.act_list_mode(act_list)
    if not PATCH_RUNTIME:
        raise ValueError("Collection requires the v0.114 runtime")
    if decisions < 2 or not 0 < validation_fraction < 1 or workers < 1:
        raise ValueError("Collection requires at least two decisions, a validation fraction in (0, 1), and workers")
    validation = max(1, min(decisions - 1, round(decisions * validation_fraction)))
    workers = min(workers, validation, decisions - validation)
    if workers == 1:
        results = [collect_shard(path, teacher_path, decisions, validation, seed, act_list, 0)]
    else:
        with tempfile.TemporaryDirectory(dir=path.parent) as temp, ProcessPoolExecutor(workers) as pool:
            shards = [Path(temp) / f"decisions-{worker}.sqlite3" for worker in range(workers)]
            futures = []
            for worker, shard in enumerate(shards):
                train_rows = (decisions - validation + worker) // workers
                validation_rows = (validation + worker) // workers
                futures.append(pool.submit(collect_shard, shard, teacher_path, train_rows + validation_rows,
                                           validation_rows, seed, act_list, worker))
            results = [future.result() for future in futures]
            shards[0].replace(path)
            with closing(sqlite3.connect(path)) as db:
                for shard in shards[1:]:
                    db.execute("ATTACH DATABASE ? AS shard", (str(shard),))
                    with db:
                        db.execute("""
                            INSERT INTO decisions (
                                split, run, step, actions, board, candidates, offsets, prior, mask, policy,
                                value, combat, macro_value
                            )
                            SELECT split, run, step, actions, board, candidates, offsets, prior, mask, policy,
                                   value, combat, macro_value
                            FROM shard.decisions ORDER BY id
                        """)
                    db.execute("DETACH DATABASE shard")
    lengths = np.concatenate([result[0] for result in results])
    act1_runs = sum((result[1] for result in results), Counter())
    act1_decisions = sum((result[2] for result in results), Counter())
    coverage = dict(decisions=decisions, validation=validation, act_list=act_list,
                    act1_runs=act1_runs, act1_decisions=act1_decisions,
                    host_errors=sum(result[3] for result in results),
                    mean_tokens=lengths.mean(0).tolist(), p95_tokens=np.percentile(lengths, 95, axis=0).tolist(),
                    seconds=perf_counter() - started)
    with closing(sqlite3.connect(path)) as db, db:
        raw, = db.execute("SELECT json FROM metadata").fetchone()
        db.execute("UPDATE metadata SET json=?", (json.dumps({**json.loads(raw), **coverage}),))
    return coverage


def batches(db, split, size, rng=None):
    if size <= 0:
        raise ValueError("Batch size must be positive")
    select = "SELECT board, candidates, offsets, prior, mask, policy, value, combat, macro_value FROM decisions"
    if rng is None:
        with closing(db.execute(f"{select} WHERE split=? ORDER BY id", (split,))) as cursor:
            # sqlite3 converts fetchmany's argument to a signed C int.
            while records := cursor.fetchmany(min(size, 2**31 - 1)):
                yield _decode_batch(records)
        return

    ids = np.asarray([i for (i,) in db.execute("SELECT id FROM decisions WHERE split=? ORDER BY id", (split,))])
    rng.shuffle(ids)
    for start in range(0, len(ids), size):
        indexes = ids[start:start + size].tolist()
        query = ",".join("?" * len(indexes))
        records = db.execute(f"{select} WHERE id IN ({query}) ORDER BY id", indexes).fetchall()
        yield _decode_batch(records)


def _decode_batch(records):
    from numeric import unpack

    rows, values, combat, macro = [], [], [], []
    width = max(len(row[3]) // 4 for row in records)
    labels = np.zeros((len(records), width), dtype="<f4")
    masks = np.zeros((len(records), width), dtype=bool)
    for i, (board, docs, offsets, prior, mask, policy, value, active, secondary) in enumerate(records):
        docs = unpack(zlib.decompress(docs), np.frombuffer(offsets, "<i8"))
        rows.append((zlib.decompress(board), docs, np.frombuffer(prior, "<f4")))
        p = np.frombuffer(policy, "<f4")
        valid = np.frombuffer(mask, bool)
        # Preserve np.pad's rejection of negative padding, even for empty destinations.
        if p.size > width or valid.size > width:
            raise ValueError("index can't contain negative values")
        labels[i, :p.size] = p
        masks[i, :valid.size] = valid
        values.append(value)
        combat.append(bool(active))
        macro.append(secondary if active else 0.0)
    return (rows, labels, masks, np.asarray(values, np.float32),
            np.asarray(combat), np.asarray(macro, np.float32))


def fit(path, checkpoint_path, *, width, layers, epochs, batch_size, seed, device="cpu"):
    import torch
    from schema10_torch import EMA
    from schema11_features import ID_VERSION, collate
    from schema11_model import metadata
    from schema11_torch import Net11

    if epochs < 1 or not 1 <= batch_size <= 512:
        raise ValueError("Expected positive epochs and a batch size between 1 and 512")
    if device == "cuda" and not (torch.version.hip and "9070 XT" in torch.cuda.get_device_name(0)):
        raise ValueError("CUDA distillation requires an RX 9070 XT with ROCm")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    net = Net11(width, width // 32, layers=layers).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4, eps=1e-5)
    rng = np.random.default_rng(seed)
    report = []

    def tensor(array):
        return torch.as_tensor(array, device=device)

    def run_epoch(db, split, training):
        totals = torch.zeros((2, 4), dtype=torch.float64, device=device)
        net.train(training)
        with torch.set_grad_enabled(training):
            for batch, (rows, labels, masks, values, domains, macro) in enumerate(
                batches(db, split, batch_size, rng if training else None), 1
            ):
                arrays = collate(rows)
                if not np.array_equal(masks, arrays[13]) or not np.array_equal(domains, arrays[14]):
                    raise ValueError("Distillation targets do not match the student board or mask")
                inputs = tuple(map(tensor, arrays))
                logits, value, macro_value = net(*inputs, all_values=True)
                mask, active = inputs[13:15]
                p = tensor(labels)
                logp = logits.masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0)
                kl = (torch.xlogy(p, p) - p * logp).sum(-1)
                mse = (value - tensor(values)).square()
                macro_mse = (macro_value - tensor(macro)).square() * active
                if training:
                    loss = (kl + 0.5 * mse + 0.5 * macro_mse).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    metrics = torch.stack((torch.ones_like(kl), kl, mse, macro_mse), 1).double()
                    totals[0] += (metrics * ~active[:, None]).sum(0)
                    totals[1] += (metrics * active[:, None]).sum(0)
                if batch % 250 == 0:
                    print(f"{split}: {batch} batches", flush=True)
        summary = {}
        for name, (count, kl, mse, macro) in zip(("macro", "combat"), totals.tolist(), strict=True):
            summary[name] = dict(rows=int(count), kl=kl / count if count else None,
                                 value_mse=mse / count if count else None)
            if name == "combat":
                summary[name]["macro_value_mse"] = macro / count if count else None
        return summary

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        (raw,) = db.execute("SELECT json FROM metadata").fetchone()
        source = json.loads(raw)
        if source["id_version"] != ID_VERSION:
            raise ValueError("Distillation dataset vocabulary does not match the runtime")
        stats = dict(db.execute("SELECT split, count(*) FROM decisions GROUP BY split"))
        if (stats != {"train": source["decisions"] - source["validation"], "validation": source["validation"]}
                or db.execute("SELECT run FROM decisions GROUP BY run HAVING count(DISTINCT split)>1").fetchone()):
            raise ValueError("Incomplete distillation dataset or run split")
        for epoch in range(epochs):
            started = perf_counter()
            result = dict(epoch=epoch + 1, train=run_epoch(db, "train", True),
                          validation=run_epoch(db, "validation", False), seconds=perf_counter() - started)
            print(json.dumps(result, allow_nan=False), flush=True)
            report.append(result)
    # PPO starts with this exact student, EMA at step zero and an empty Adam state.
    raw, shadow = EMA(net).export_pair(net)
    temp = checkpoint_path.with_suffix(".tmp.npz")
    np.savez(temp, schema=np.array(11), act_list=np.array(source.get("act_list", "default")),
             **metadata(net.width, net.heads, net.layers), **raw, **shadow)
    temp.replace(checkpoint_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--dataset", type=Path, help="Reuse a previously collected dataset")
    parser.add_argument("--collect-only", action="store_true", help="Collect using the actor Python without fitting")
    parser.add_argument("--decisions", type=int, default=200_000)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, choices=(128, 192, 256), default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3112026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--act-list", choices=settings.ACT_LISTS)
    parser.add_argument("--workers", type=int, default=1, help="CPU processes for decision collection")
    args = parser.parse_args()
    if bool(args.teacher) == bool(args.dataset):
        parser.error("Choose either --teacher to collect or --dataset to reuse")
    if args.collect_only and not args.teacher:
        parser.error("--collect-only requires --teacher")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    act_list = settings.act_list_mode(args.act_list)
    os.environ["PUBLIC_MODEL_SCHEMA"] = "11"
    os.environ["PUBLIC_PATCH_RUNTIME"] = str(args.runtime.resolve())
    os.environ["PUBLIC_ACT_LIST"] = act_list
    settings.PATCH_RUNTIME = args.runtime.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = args.dataset or args.output / "decisions.sqlite3"
    started = perf_counter()
    result = {}
    if args.teacher:
        result["collection"] = collect(dataset, args.teacher, args.decisions, args.seed, args.validation_fraction,
                                       act_list=act_list, workers=args.workers)
        print(json.dumps(result["collection"]), flush=True)
    with closing(sqlite3.connect(dataset.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        raw, = db.execute("SELECT json FROM metadata").fetchone()
        source = json.loads(raw)
    result.update(teacher=source["teacher"], act_list=source.get("act_list", "default"),
                  dataset=str(dataset.resolve()), teacher_ema_steps=source["teacher_ema_steps"],
                  collection_runtime_sha256=source["runtime_sha256"])
    if "collection" not in result and "act1_runs" in source:
        result["collection"] = {key: source[key] for key in ("decisions", "validation", "act_list", "act1_runs",
                                                           "act1_decisions", "host_errors", "mean_tokens",
                                                           "p95_tokens", "seconds")}
    if args.act_list and args.act_list != result["act_list"]:
        parser.error("--act-list conflicts with the dataset")
    if not args.collect_only:
        result.update(device=args.device, layers=args.layers, width=args.width, heads=args.width // 32)
        fitting = perf_counter()
        result["epochs"] = fit(dataset, args.output / "student.npz", width=args.width, layers=args.layers,
                               epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, device=args.device)
        result["fit_seconds"] = perf_counter() - fitting
    result["seconds"] = (perf_counter() - started
                         + (result.get("collection", {}).get("seconds", 0) if args.dataset else 0))
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
