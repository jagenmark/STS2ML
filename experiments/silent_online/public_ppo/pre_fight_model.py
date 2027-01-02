"""Fit the offline map-time predictor using CPU Python and pre_fight_probe receipts.

Run pre_fight_model.py OUTPUT to fit, save model.pt and write report.json.
Use OUTPUT --map-state MAP.json --room Elite to score a saved public map view.
Missing public odds yield null. The predictor never receives the actual
encounter at map time. conditional_on_id scores use the realized identity to
diagnose matchup modeling. map_mixture uses only the odds available at entry.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FightModel(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.index = {name: i for i, name in enumerate(names)}
        self.network = nn.Sequential(nn.Linear(len(names), 48), nn.Tanh(), nn.Linear(48, 2))

    def inputs(self, features, encounter=None):
        x = torch.zeros(len(self.index))
        for key, value in features.items():
            if key in self.index:
                x[self.index[key]] = value
        key = "enemy:" + str(encounter)
        if key in self.index:
            x[self.index[key]] = 1
        return x

    def forward(self, x):
        risk, hp_change = self.network(x).unbind(-1)
        hp = x[..., self.index["hp"]] * 80 + hp_change * 16
        cap = x[..., self.index["max_hp"]] * 80
        return risk, hp.clamp_min(0).minimum(cap)


_FIGHT_INPUTS = FightModel.inputs


def _can_batch_inputs(model):
    if (type(model) is not FightModel or FightModel.inputs is not _FIGHT_INPUTS or "inputs" in vars(model)
            or type(model.index) is not dict or torch.get_default_dtype() != torch.float32
            or torch.get_default_device().type != "cpu"):
        return False
    weight = next(model.parameters(), None)
    return (weight is not None and weight.device.type == "cpu" and weight.dtype == torch.float32
            and weight.ndim == 2 and weight.shape[1] == len(model.index))


def _write_features(row, index, features):
    for key, value in features.items():
        # Keep Torch's conversion and error behavior for unusual scalars. All
        # integers in this range are exact in NumPy's intermediate double.
        if type(key) is not str or type(value) not in (int, float) or not -2**53 <= value <= 2**53:
            return False
        if key in index:
            row[index[key]] = value
    return True


def _forecast_inputs(model, features, ids):
    """Share map features across the built-in CPU model's encounter rows."""
    def stacked():
        return torch.stack([model.inputs(features, i) for i in ids])

    if type(features) is not dict or not _can_batch_inputs(model) or any(type(i) is not str for i in ids):
        return stacked()
    batch = np.zeros((len(ids), len(model.index)), dtype=np.float32)
    if not _write_features(batch[0], model.index, features):
        return stacked()
    batch[1:] = batch[0]
    for row, ident in enumerate(ids):
        key = "enemy:" + ident
        if key in model.index:
            batch[row, model.index[key]] = 1
    return torch.from_numpy(batch)


def _fit_inputs(model, rows, use_id=None):
    """Encode receipts in order. The matched baseline omits the encounter argument."""
    def stacked():
        if use_id is None:
            return torch.stack([model.inputs(r["features"]) for r in rows])
        return torch.stack([model.inputs(r["features"], r["encounter"] if use_id else None) for r in rows])

    if (type(rows) is not list or not rows or (use_id is not None and type(use_id) is not bool)
            or not _can_batch_inputs(model)):
        return stacked()
    index = model.index
    batch = np.zeros((len(rows), len(index)), dtype=np.float32)
    for row, record in zip(batch, rows):
        if type(record) is not dict or type(record["features"]) is not dict:
            return stacked()
        if not _write_features(row, index, record["features"]):
            return stacked()
        ident = record["encounter"] if use_id else "None"
        if type(ident) is not str:
            return stacked()
        key = "enemy:" + ident
        if key in index:
            row[index[key]] = 1
    return torch.from_numpy(batch)


@torch.no_grad()
def forecast(model, features, odds):
    """Mix public encounter odds at the map decision. HP is conditional on surviving."""
    if not odds:
        return None
    ids = [i for i, p in odds.items() if p > 0]
    weights = torch.tensor([odds[i] for i in ids], dtype=torch.float32)
    if not ids or min(odds.values()) < 0 or abs(weights.sum().item() - 1) > 1e-4:
        raise ValueError("Invalid encounter distribution")
    logits, hp = model(_forecast_inputs(model, features, ids))
    risk = logits.sigmoid()
    survival = weights * (1 - risk)
    encounters = {ident: dict(probability=odds[ident], death_probability=float(risk[i]),
                              survivor_hp=float(hp[i]), seen_in_training="enemy:" + ident in model.index)
                  for i, ident in enumerate(ids)}
    return dict(death_probability=float(weights @ risk),
                survivor_hp=float(survival @ hp / survival.sum()) if survival.sum() else None,
                known_encounter_mass=sum(odds[i] for i in ids if "enemy:" + i in model.index),
                encounters=encounters)


def metrics(prob, hp, rows):
    dead = torch.tensor([r["dead"] for r in rows], dtype=torch.bool)
    actual = torch.tensor([r["hp_out"] for r in rows])
    return dict(fights=len(rows), deaths=int(dead.sum()),
                brier=float((prob - dead.float()).square().mean()),
                survivor_hp_mae=float((hp[~dead] - actual[~dead]).abs().mean()) if (~dead).any() else None)


def paired_intervals(rows, baseline, prediction):
    """Cluster by seed, since one surviving run can contribute many fights."""
    seeds = sorted({r["seed"] for r in rows})
    positions = {s: i for i, s in enumerate(seeds)}
    totals = np.zeros((len(seeds), 4))
    for i, row in enumerate(rows):
        dead = int(row["dead"])
        pd, ph = (float(a[i]) for a in prediction)
        bd, bh = (float(a[i]) for a in baseline)
        hp_delta = abs(ph - row["hp_out"]) - abs(bh - row["hp_out"])
        totals[positions[row["seed"]]] += (
            (pd - dead)**2 - (bd - dead)**2, 1, hp_delta * (1 - dead), 1 - dead)
    rng = np.random.default_rng(216)
    sums = np.empty((2000, 4))
    # Batch whole resamples to bound the gather without changing draw or reduction order.
    chunk = max(1, 65_536 // len(seeds)) if seeds else len(sums)
    for start in range(0, len(sums), chunk):
        out = sums[start:start + chunk]
        out[:] = totals[rng.integers(len(seeds), size=(len(out), len(seeds)))].sum(axis=1)

    def interval(column):
        valid = sums[:, column + 1] > 0
        if valid.any():
            return np.quantile(sums[valid, column] / sums[valid, column + 1], [.025, .975]).tolist()
    return dict(brier_delta=interval(0), survivor_hp_mae_delta=interval(2))


def fit(directory):
    torch.set_num_threads(1)
    train, test = [], []
    seeds = [0, 0]
    skips = Counter()
    for path in sorted(directory.glob("seed-*.json")):
        data = json.loads(path.read_bytes())
        skips.update(data["skips"])
        held = int(data["seed"].split("_")[-1]) % 4 == 0
        (test if held else train).extend(dict(r, seed=data["seed"]) for r in data["rows"])
        seeds[held] += 1
    if not train or not test or {r["dead"] for r in train} != {True, False}:
        raise ValueError("Need training deaths, survivors, and held-out seeds")
    names = sorted({k for r in train for k in r["features"]} | {"enemy:" + r["encounter"] for r in train})
    target = torch.tensor([r["hp_out"] for r in train])
    dead = torch.tensor([r["dead"] for r in train], dtype=torch.bool)
    report = dict(train_seeds=seeds[0], test_seeds=seeds[1], train_fights=len(train),
                  train_deaths=int(dead.sum()), excluded=dict(skips),
                  checkpoint=json.loads((directory / "checkpoint.json").read_bytes()))
    report["test_odds_missing"] = sum(not r["odds"] for r in test)
    report["test_realized_id_zero_prior"] = sum(1 for r in test if r["odds"]
                                                and not r["odds"].get(r["encounter"]))
    for use_id in (False, True):
        torch.manual_seed(1941)
        model = FightModel(names)
        xs = _fit_inputs(model, train, use_id)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
        for _ in range(80):
            logits, hp = model(xs)
            loss = F.binary_cross_entropy_with_logits(logits, dead.float())
            loss = loss + F.smooth_l1_loss(hp[~dead] / 16, target[~dead] / 16)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            x = _fit_inputs(model, test, use_id)
            logits, hp = model(x)
            report["conditional_on_id" if use_id else "room_baseline"] = metrics(logits.sigmoid(), hp, test)
            rows = [r for r in test if r["odds"]]
            if rows:
                if use_id:
                    predictions = [forecast(model, r["features"], r["odds"]) for r in rows]
                    prob = torch.tensor([p["death_probability"] for p in predictions])
                    hp = torch.tensor([p["survivor_hp"] for p in predictions])
                else:
                    logits, hp = model(_fit_inputs(model, rows))
                    prob = logits.sigmoid()
                report["map_mixture" if use_id else "matched_room_baseline"] = metrics(prob, hp, rows)
                if use_id:
                    report["map_paired_seed_95pct"] = paired_intervals(rows, baseline, (prob, hp))
                else:
                    baseline = prob, hp
        if use_id:
            torch.save(dict(names=names, weights=model.state_dict(), checkpoint=report["checkpoint"]),
                       directory / "model.pt")
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def load_model(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = FightModel(data["names"])
    model.load_state_dict(data["weights"])
    return model.eval()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--map-state", type=Path, help="Predict from an encoded-public-view JSON (before node selection)")
    cli.add_argument("--room", choices=("Elite", "Monster"), default="Elite")
    args = cli.parse_args()
    if args.map_state:
        from pre_fight_probe import ROOMS, map_features
        state = json.loads(args.map_state.read_bytes())
        state = state.get("state", state)
        if state.get("decision") != "map_select":
            cli.error("A map_select observation with macro_context is required")
        macro = state["macro_context"]
        odds = macro.get("_schema12_public_odds") or macro.get("public_odds", {})
        result = forecast(load_model(args.directory / "model.pt"), map_features(state, args.room),
                          odds.get(ROOMS[args.room]))
    else:
        result = fit(args.directory)
    print(json.dumps(result, indent=2))
