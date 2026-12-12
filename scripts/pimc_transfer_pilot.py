"""Screen search gating and replay transfer on the frozen Silent boss pilot.

Run with the CPU Torch environment. Each row represents one archived search
opportunity. This does not roll forward new games or estimate win probability.
"""

import argparse
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np

if __package__:
    from .pimc_heldout_worlds import PILOT, trial
else:
    from pimc_heldout_worlds import PILOT, trial


@dataclass
class Sample:
    seed: str
    stage: str
    baseline: int
    challenger: int
    probabilities: np.ndarray
    screen: float
    heldout: float
    value: float = 0.
    macro: float = 0.
    turn: int = 0
    action: str = ""


def samples(db, split):
    rows = []
    for seed, stage, policy, evidence, value, macro, actions in db.execute(
        "SELECT run,stage,original_policy,evidence,value,macro_value,actions FROM decisions WHERE split=? ORDER BY id",
        (split,)
    ):
        e = json.loads(evidence)
        t = trial(seed, e)
        p = np.frombuffer(policy, "<f8")
        if not np.isclose(p.sum(), 1) or not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("Invalid archived probabilities")
        rows.append(Sample(seed, stage, e["baseline"], t.challenger, p, t.screen, t.heldout,
                           value, macro, e["round"], json.loads(actions)[e["baseline"]][0]))
    return rows


def paired_ci(samples, values):
    seeds = sorted({s.seed for s in samples})
    ix = {s: i for i, s in enumerate(seeds)}
    data = np.zeros((len(seeds), 2))
    for sample, value in zip(samples, values, strict=True):
        data[ix[sample.seed]] += [value, 1]
    counts = np.random.default_rng(413).multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=4000)
    sums, roots = (counts @ data).T
    return dict(mean=float(np.mean(values)), ci95=np.quantile(sums / roots, [.025, .975]).tolist())


def opportunity_inputs(rows):
    """Only public information available after sampling but before the first search world."""
    data = []
    for r in rows:
        p = r.probabilities
        top, runner = np.sort(p)[-2:][::-1]
        entropy = -np.sum(p * np.log(p.clip(1e-30)))
        selected = p[r.baseline]
        data.append([entropy, top, top - runner, selected, top - selected, len(p),
                     r.stage == "act3_boss2", r.turn, r.value, r.macro, abs(r.macro - r.value),
                     r.action == "end_turn", r.action == "use_potion"])
    return np.array(data, dtype=float)


def opportunity(train, rows, threshold):
    """Regularized prediction of the gain from spending one search on a decision."""
    x, z = opportunity_inputs(train), opportunity_inputs(rows)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    x, z = (x - center) / scale, (z - center) / scale
    y = np.array([s.heldout if s.screen >= threshold else 0. for s in train])
    coef = np.linalg.solve(x.T @ x + .1 * len(x) * np.eye(x.shape[1]), x.T @ (y - y.mean()))
    return y.mean() + z @ coef


def gates(rows, threshold, train=None):
    # Rank by pre-search information only. All controls spend the same
    # number of roots, though root-specific action counts and time can vary.
    n = len(rows)
    k = n // 2
    gains = np.array([s.heldout if s.screen >= threshold else 0. for s in rows])
    random = gains * (k / n)
    scores = {
        "entropy": [-np.sum(p * np.log(p.clip(1e-30))) for p in (s.probabilities for s in rows)],
        "close_top_two": [np.diff(np.sort(s.probabilities)[-2:])[0] * -1 for s in rows],
        "unlikely_sample": [1. - s.probabilities[s.baseline] for s in rows],
    }
    if train:
        scores["predicted_gain"] = opportunity(train, rows, threshold)
    results = {}
    for name, score in scores.items():
        selected = np.argsort(-np.array(score), kind="stable")[:k]
        gross = np.zeros(n)
        gross[selected] = gains[selected]
        results[name] = dict(per_root=float(gross.mean()), vs_random=paired_ci(rows, gross - random))
    return dict(roots=n, selected=k, matched_random=float(random.mean()), all=float(gains.mean()), rules=results)


def features(net, db, rows, split):
    """Exact change in combat log odds for a change in the final linear weights."""
    import torch
    from schema11_distill import batches
    from schema13_features import collate

    out = []
    start = 0
    for batch, _, masks, _, active, _ in batches(db, split, 32):
        n = len(batch)
        chunk = rows[start:start + n]
        start += n
        arrays = collate(batch)
        if not active.all() or not np.array_equal(arrays[13], masks):
            raise ValueError("Expected the original combat slate")
        scores, _ = net(*map(torch.from_numpy, arrays))
        p = scores.detach().double().softmax(-1).numpy()
        for probs, row in zip(p, chunk, strict=True):
            np.testing.assert_allclose(probs[:len(row.probabilities)], row.probabilities, atol=3e-5, rtol=0)
        ix = torch.arange(n)
        delta = scores[ix, [s.challenger for s in chunk]] - scores[ix, [s.baseline for s in chunk]]
        grad, = torch.autograd.grad(delta, net.policy_out, grad_outputs=torch.eye(n), is_grads_batched=True)
        out.append(grad[:, 1].detach().numpy())
    if start != len(rows):
        raise ValueError("Incomplete feature extraction")
    return np.concatenate(out).astype(np.float64)


def transfer(train, x, valid, z):
    # Learn a direction in policy_out. Normalize all candidates to the same
    # RMS movement in log odds on the full training split. No validation fit.
    y = np.clip([s.heldout for s in train], -.25, .25)
    k = len(train) // 4
    def replay(indices):
        direction = x[indices].T @ y[indices]
        scale = np.sqrt(np.mean((x @ direction)**2))
        shift = .1 * (z @ direction) / max(scale, 1e-12)
        return pair_effect(valid, shift)

    rng = np.random.default_rng(17408)
    random = np.mean([replay(rng.choice(len(train), k, replace=False)) for _ in range(64)], axis=0)
    # Rank by consistency with other runs. A run's own labels are completely
    # removed from the reference direction used to score its examples.
    influence = agreement(x, y, [s.seed for s in train])
    methods = {
        "screen_gain": np.array([s.screen for s in train]),
        "absolute_confirmed": np.abs(y),
        "cross_seed_agreement": influence,
    }
    results = {}
    for name, scores in methods.items():
        selected = np.argsort(-scores, kind="stable")[:k]
        effect = replay(selected)
        results[name] = dict(seeds=len({train[i].seed for i in selected}),
                             per_root=float(effect.mean()), vs_random=paired_ci(valid, effect - random))
    return dict(train=len(train), selected=k, validation=len(valid),
                matched_random=float(random.mean()), methods=results)


def agreement(x, y, seeds):
    gradients = x * np.asarray(y)[:, None]
    unique, ix = np.unique(seeds, return_inverse=True)
    by_seed = np.zeros((len(unique), x.shape[1]))
    np.add.at(by_seed, ix, gradients)
    outside = by_seed.sum(0) - by_seed[ix]
    return np.sum(gradients * outside, axis=1)


def pair_effect(rows, shift):
    # Redistribute only the two compared actions' original joint mass.
    # The other actions were not necessarily scored in independent worlds.
    a = np.array([s.probabilities[s.baseline] for s in rows])
    b = np.array([s.probabilities[s.challenger] for s in rows])
    new_b = b * np.exp(np.clip(shift, -30, 30))
    moved = (a + b) * new_b / (a + new_b) - b
    return moved * np.array([s.heldout for s in rows])


def analyze(folder):
    import torch
    from schema13_model import load_weights
    from schema13_torch import Net13

    torch.set_num_threads(1)
    manifest = (folder / "manifest.json").read_bytes()
    cfg = json.loads(manifest)
    checkpoint = folder / "original.npz"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != cfg["checkpoint_sha256"]:
        raise ValueError("Unexpected checkpoint")
    with np.load(checkpoint) as f:
        weights = load_weights(f, ema=True)
    net = Net13(cfg["width"], cfg["heads"], layers=cfg["layers"])
    net.load_state_dict({k: torch.from_numpy(weights[k]) for k in net.state_dict()})
    net.requires_grad_(False)
    net.policy_out.requires_grad_(True)
    data = {}
    for key in ("train", "validation"):
        uri = (folder / f"{key}.sqlite3").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            if db.execute("SELECT * FROM metadata").fetchall() != [(hashlib.sha256(manifest).hexdigest(), key)]:
                raise ValueError("Split identity mismatch")
            rows = samples(db, key)
            data[key] = rows, features(net, db, rows, key)
    (train, x), (valid, z) = data.values()
    if {s.seed for s in train} & {s.seed for s in valid}:
        raise ValueError("Overlapping runs")
    return dict(checkpoint=cfg["checkpoint_sha256"], validation_runs=len({s.seed for s in valid}),
                gates=gates(valid, cfg["budget"]["min_switch_gain"], train), replay=transfer(train, x, valid, z))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=PILOT)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"))
    os.environ["PUBLIC_MODEL_SCHEMA"] = "13"
    os.environ["PUBLIC_PATCH_RUNTIME"] = json.loads((args.folder / "manifest.json").read_bytes())["runtime"]
    print(json.dumps(analyze(args.folder), indent=2, allow_nan=False))
