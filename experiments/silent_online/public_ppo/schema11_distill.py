"""Collect frozen Schema 10 EMA decisions and train a Schema 11 PPO warm start."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import zlib

import settings  # set BLAS threads before importing NumPy
import numpy as np


def collect(path, teacher_path, decisions, seed, validation_fraction):
    from numeric import SCHEMA, pack, wire
    from ppo_actor import MAX_EPISODE, distribution, evaluation_weights
    from ppo_timed import verify_runtime
    from rollout import Rollout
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
    if decisions < 2 or not 0 < validation_fraction < 1:
        raise ValueError("Collection requires at least two decisions and a validation fraction in (0, 1)")
    validation = max(1, min(decisions - 1, round(decisions * validation_fraction)))
    rng = np.random.default_rng(seed)
    lengths = []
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
            validation=validation, id_version=int(teacher["id_version"]), **runtime,
        )),))
        game = Rollout(Path(work) / "host")
        try:
            for split, remaining in (("train", decisions - validation), ("validation", validation)):
                episode = 0
                while remaining:
                    run = f"PPO11_DISTILL_{seed}_{split}_{episode}"
                    game.reset(run)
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
                        remaining -= 1
                        game.step(ticket, int(rng.choice(len(prior), p=policy)))
                    episode += 1
                    db.commit()
        finally:
            game.close()
        db.execute("CREATE INDEX decisions_split ON decisions(split)")
        db.commit()
    lengths = np.asarray(lengths)
    return {"decisions": decisions, "validation": validation,
            "mean_tokens": lengths.mean(0).tolist(), "p95_tokens": np.percentile(lengths, 95, axis=0).tolist()}


def batches(db, split, size, rng=None):
    from numeric import unpack

    ids = np.asarray([i for (i,) in db.execute("SELECT id FROM decisions WHERE split=? ORDER BY id", (split,))])
    if rng is not None:
        rng.shuffle(ids)
    for start in range(0, len(ids), size):
        indexes = ids[start:start + size].tolist()
        query = ",".join("?" * len(indexes))
        records = db.execute(f"""
            SELECT board, candidates, offsets, prior, mask, policy, value, combat, macro_value
            FROM decisions WHERE id IN ({query}) ORDER BY id
        """, indexes).fetchall()
        rows, labels, masks, values, combat, macro = [], [], [], [], [], []
        width = max(len(row[3]) // 4 for row in records)
        for board, docs, offsets, prior, mask, policy, value, active, secondary in records:
            docs = unpack(zlib.decompress(docs), np.frombuffer(offsets, "<i8"))
            rows.append((zlib.decompress(board), docs, np.frombuffer(prior, "<f4")))
            p = np.frombuffer(policy, "<f4")
            valid = np.frombuffer(mask, bool)
            labels.append(np.pad(p, (0, width - p.size)))
            masks.append(np.pad(valid, (0, width - valid.size)))
            values.append(value)
            combat.append(bool(active))
            macro.append(secondary if active else 0.0)
        yield (rows, np.asarray(labels), np.asarray(masks), np.asarray(values, np.float32),
               np.asarray(combat), np.asarray(macro, np.float32))


def fit(path, checkpoint_path, *, width, layers, epochs, batch_size, seed, device="cpu"):
    import torch
    from schema10_torch import EMA
    from schema11_features import ID_VERSION, collate
    from schema11_model import metadata
    from schema11_torch import Net11

    if epochs < 1 or not 1 <= batch_size <= 512:
        raise ValueError("Expected positive epochs and a batch size between 1 and 512")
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
            for rows, labels, masks, values, domains, macro in batches(db, split, batch_size, rng if training else None):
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
            result = dict(epoch=epoch + 1, train=run_epoch(db, "train", True),
                          validation=run_epoch(db, "validation", False))
            print(json.dumps(result, allow_nan=False), flush=True)
            report.append(result)
    # PPO starts with this exact student, EMA at step zero and an empty Adam state.
    raw, shadow = EMA(net).export_pair(net)
    temp = checkpoint_path.with_suffix(".tmp.npz")
    np.savez(temp, schema=np.array(11), **metadata(net.width, net.heads, net.layers), **raw, **shadow)
    temp.replace(checkpoint_path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--dataset", type=Path, help="Reuse a previously collected dataset")
    parser.add_argument("--decisions", type=int, default=200_000)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, choices=(128, 192, 256), default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3112026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if bool(args.teacher) == bool(args.dataset):
        parser.error("Choose either --teacher to collect or --dataset to reuse")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    os.environ["PUBLIC_MODEL_SCHEMA"] = "11"
    os.environ["PUBLIC_PATCH_RUNTIME"] = str(args.runtime.resolve())
    settings.PATCH_RUNTIME = args.runtime.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = args.dataset or args.output / "decisions.sqlite3"
    result = {}
    if args.teacher:
        result["collection"] = collect(dataset, args.teacher, args.decisions, args.seed, args.validation_fraction)
        print(json.dumps(result["collection"]), flush=True)
    result["epochs"] = fit(dataset, args.output / "student.npz", width=args.width, layers=args.layers,
                           epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, device=args.device)
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
