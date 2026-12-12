"""ARCH-09 frozen card offers. No simulation, checkpoint writes or fitting."""

import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path

import strategy_cases as cases
import strategy_history as history
import strategy_probe as probe
from strategy_cases import require


ARCHIVES = {
    21293: "87d980bef2503ab6b641d5d04167ddcae80cfabfe9e66f2c77ac545a8795ee21",
    20630: "677f47a4cb5b67068861e5757b00ca34232f6ad58439611b149325305cf55f7b",
    19903: "211778114ac310ddb1f99db82104b3926f977259190ca3265f59b3629a64a884",
}
ORDERS = tuple(permutations(range(3)))
EPS = 1e-5


def independent_offers():
    old, _, _ = history.natural_panel(history.identities()[1])
    seen = {row[-1] for row in old}
    cases.sources()  # Check the slice identities before using their seed metadata.
    with cases.ARCHIVE.open("rb") as stream:
        for start, size, _ in cases.PANEL["slices"].values():
            stream.seek(start)
            seen.add(json.loads(stream.read(size))["seed"])
    require(len(seen) == 85, "Changed ARCH-08 exclusions")
    for version, digest in ARCHIVES.items():
        data = (history.RUN / f"ema-eval/v{version}/macro-states.json").read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, "Changed offer archive")
        for item in json.loads(data):
            state, seed = item["state"], item["seed"]
            if seed in seen or state["decision"] != "card_reward":
                continue
            ctx = state["context"]
            require(ctx["act"] == item["act"] and item["phase"] == state["decision"], "Archive metadata")
            if (ctx["act"] not in (1, 2) or ctx["room_type"] == "Boss" or state.get("in_combat")
                    or state.get("reward_alternatives") or not state.get("can_skip")
                    or len(state["cards"]) != 3 or len({c["id"] for c in state["cards"]}) != 3):
                continue
            seen.add(seed)
            yield version, state


def contrasts(state, donors):
    """Original, edited HP, starter swap and both edits. Keep the public menu fixed."""
    p = state["player"]
    ceiling = p["max_hp"] - p.get("schema12_enemy_hp_loss", 0)
    require(ceiling > 1, "No feasible HP contrast")
    hp = max(1, round(ceiling * (.25 if p["hp"] > ceiling / 2 else .85)))
    updates = dict(hp=hp)
    if "schema12_end_combat_hp" in p:
        updates["schema12_end_combat_hp"] = hp / p["max_hp"]
    states = [state, dict(state, player=dict(p, **updates))]
    for i, card in enumerate(p["deck"]):
        donor = donors.get(card["id"])
        if (donor and not card.get("enchantment")
                and all(card[k] == donor[k] for k in ("cost", "type", "upgrades"))):
            deck = p["deck"].copy()
            deck[i] = donor
            states += [dict(s, player=dict(s["player"], deck=deck)) for s in states]
            break
    return states


def encode_grid(states):
    import numpy as np
    keys, _ = cases.bindings(states[0])
    require(len(keys) == 4 and keys[-1] == "skip", "Require three cards and skip")
    rows, undo = [], []
    for order in ORDERS:
        for state in states:
            cards = [dict(state["cards"][i], index=j) for j, i in enumerate(order)]
            names, _, row = cases.encode(dict(state, cards=cards))
            require(names == [keys[i] for i in order] + ["skip"], "Changed binding")
            # No type prior applies to these two action kinds.
            require(np.array_equal(row[2], np.array([-.015 * i for i in range(4)], np.float32)),
                    "Unexpected prior or masked choice")
            rows.append(row)
            undo.append([names.index(k) for k in keys])
        group = rows[-len(states):]
        require(len({r[0] for r in group}) == len(states) and all(r[1] == group[0][1] for r in group),
                "Edit collapsed or changed candidate documents")
    return rows, np.asarray(undo)


def probabilities(z):
    import numpy as np
    return np.stack([probe.distribution(row.astype(np.float64)) for row in z])


def movement(z):
    """One unit per root. Each non-original display is compared to the same original."""
    import numpy as np
    p = probabilities(z)
    tv = np.abs(p[1:] - p[0]).sum(1) / 2
    tops = p.argmax(1)
    return dict(flip=bool(np.any(tops != tops[0])), skip_flip=bool(np.any((tops == 3) != (tops[0] == 3))),
                max_tv=float(tv.max()))


def margin(z, focus):
    return z[:, focus].astype("float64") - z[:, 3]


def sensitivity(trace, undo, focus, cells):
    import numpy as np
    direct, attention = [], []
    for i, inv in enumerate(undo):
        t = trace[i]
        require(np.array_equal(t["choices"], np.arange(4) + 4 * i), "Unexpected legal choice map")
        require((t["attention"] >= 0).all() and (abs(t["attention"].sum(1) - 1) < EPS).all(),
                "Invalid attention mass")
        direct.append(t["direct"][inv])
        attention.append(t["attention"][inv[focus]])
    m = margin(np.stack(direct), focus).reshape(len(ORDERS), cells)
    attn = np.stack(attention).reshape(len(ORDERS), cells, -1)
    require(np.isfinite(m).all() and np.isfinite(attn).all(), "Invalid deck read")
    delta = m[:, 1] - m[:, 0]
    change = np.abs(attn[:, 1] - attn[:, 0]).max(-1)
    info = dict(hp_abs=float(abs(delta[0])), attention_abs=float(change[0]),
                both_all=bool(((abs(delta) > EPS) & (change > EPS)).all()),
                hp_consistent=bool((delta > EPS).all() or (delta < -EPS).all()))
    if cells == 4:
        effect = m[:, 3] - m[:, 2] - delta
        info.update(interaction_abs=float(abs(effect[0])),
                    interaction_consistent=bool((effect > EPS).all() or (effect < -EPS).all()))
    return info


def reversal_error(scores, values):
    import numpy as np
    require(np.isfinite(scores).all() and np.isfinite(values).all(), "Nonfinite presentation control")
    normal, reverse = np.split(scores, 2)
    v, w = np.split(values, 2)
    error = float(max(abs(normal - reverse[:, ::-1]).max(), abs(v - w).max()))
    require(error < EPS, "Whole candidate reversal")
    return error


def fixed_read(z, trace, undo, cells):
    """Exploratory decomposition. Keep each action's original direct contribution in every display."""
    import numpy as np
    reads = np.stack([trace[i]["direct"][undo[i]] for i in range(0, len(undo), cells)])
    fixed = z.astype(np.float64) + (reads[0].astype(np.float64) - reads)
    stats = movement(fixed)
    stats["flip_survives"] = stats["flip"] and movement(z)["flip"]
    stats["max_direct_change"] = float(abs(reads - reads[0]).max())
    return stats


class Policies:
    """Intact Schema 13 and two equal-size DeckNet probes with no optimizer."""

    def __init__(self, path, digest, ema):
        import numpy as np
        import torch
        import schema13_model as model
        from prior_withdrawal import BASE, read
        from schema13_torch import Net13
        from schema14_deck import DeckNet

        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, "Changed policy")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                require(read(archive) == BASE and int(archive["ema_steps"]) > 0, "Unexpected priors or EMA")
                self.weights = model.load_weights(archive, ema=ema)
                self.arms = {s: DeckNet(archive, ema=ema, source=s) for s in ("context", "candidate")}
        self.base = Net13(256, 8, layers=4).requires_grad_(False)
        self.base.load_state_dict({k: torch.from_numpy(self.weights[k]) for k in self.base.state_dict()})
        for arm in self.arms.values():
            arm.requires_grad_(False)
            arm.gate.requires_grad_(True)
        self.matrix = torch.tensor(np.random.default_rng(34).normal(0, .05, (256, 32)), dtype=torch.float32)

    def evaluate(self, rows, undo, focus=None):
        import numpy as np
        import torch
        from schema13_features import collate
        from schema13_model import infer_numpy

        cells = len(rows) // len(ORDERS)
        original = rows[::cells]
        controls = [(b, d[::-1], p[::-1]) for b, d, p in original]
        controls += [(b, d, np.zeros_like(p)) for b, d, p in original]
        base = infer_numpy(self.weights, rows, all_values=True)
        args = tuple(map(torch.from_numpy, collate(rows)))
        expected = self.base(*args, training_heads="prefight")
        require(args[13].all() and all(torch.isfinite(x).all() for x in expected)
                and all(np.isfinite(x).all() for x in base), "Invalid control")
        aligned = np.take_along_axis(base[0], undo, axis=1)
        z = aligned[::cells]
        if focus is None:
            focus = int(z[0, :3].argmax())
        # Compare whole-row reversal within an identically shaped batch.
        scores, values = infer_numpy(self.weights, original + controls, with_value=True)
        normal, _, withdrawn = np.split(scores, 3)
        diff = reversal_error(scores[:12], values[:12])
        require(np.isfinite(withdrawn).all() and np.array_equal(normal.argmax(1), base[0][::cells].argmax(1)),
                "Invalid withdrawn logits or batch sensitivity")
        no_pos = np.take_along_axis(withdrawn, undo[::cells], axis=1)
        full = margin(aligned, focus).reshape(len(ORDERS), cells)
        hp = full[:, 1] - full[:, 0]
        record = dict(baseline=movement(z), no_position=movement(no_pos), reversal_error=diff,
                      backend_critic_error=float(abs(base[1] - expected[1].numpy()).max()),
                      prior_changed_top=bool(no_pos[0].argmax() != z[0].argmax()))
        record["baseline"].update(hp_abs=float(abs(hp[0])),
                                  hp_consistent=bool((hp > EPS).all() or (hp < -EPS).all()),
                                  skip=bool(z[0].argmax() == 3),
                                  close=bool(abs(full[0, 0]) <= 1))
        if cells == 4:
            cross = full[:, 3] - full[:, 2] - hp
            record["baseline"].update(interaction_abs=float(abs(cross[0])),
                                      interaction_consistent=bool((cross > EPS).all() or (cross < -EPS).all()))
        predictions = {"baseline": z}
        for name, net in self.arms.items():
            with torch.no_grad():
                net.gate.zero_()
            trace = {}
            neutral = net.infer_numpy(rows, all_values=True, trace=trace)
            require(all(np.array_equal(x, y) for x, y in zip(neutral, base, strict=True)), "NumPy zero gate")
            actual = net(*args, training_heads="prefight")
            require(all(torch.equal(x, y) for x, y in zip(actual, expected, strict=True)), "Torch zero gate")
            gaps = actual[0][:, focus] - actual[0][:, 3]
            grad, = torch.autograd.grad(gaps[0], net.gate, retain_graph=True)
            contrast, = torch.autograd.grad(gaps[1] - gaps[0], net.gate)
            require(torch.isfinite(grad).all() and torch.isfinite(contrast).all(), "Bad gradient")
            if name == "context":
                record["zero"] = sensitivity(trace, undo, focus, cells)
                record["fixed_read"] = fixed_read(z, trace, undo, cells)
            trace = {}
            with torch.no_grad():
                net.gate.copy_(self.matrix)
                out = net.infer_numpy(rows, all_values=True, trace=trace)
                other = net(*args, all_values=True)
            require(all(np.array_equal(x, y) for x, y in zip(out[1:], base[1:], strict=True))
                    and all(torch.equal(x, y) for x, y in zip(other[1:], expected[1:3], strict=True))
                    and np.isfinite(out[0]).all() and torch.isfinite(other[0]).all(), "Invalid active gate")
            arm = sensitivity(trace, undo, focus, cells)
            active = np.take_along_axis(out[0], undo, axis=1)[::cells]
            predictions[name] = active
            reversal = reversal_error(*net.infer_numpy(original + controls[:6], with_value=True))
            arm.update(movement(active), gradient=float(grad.norm()), hp_gradient=float(contrast.norm()),
                       reversal_error=reversal,
                       top_change=bool(z[0].argmax() != active[0].argmax()),
                       max_logit_shift=float(abs(active - z).max()),
                       backend_p_error=float(abs(probabilities(out[0]) - probabilities(other[0].numpy())).max()))
            record[name] = arm
        return record, predictions, focus


def summary(records):
    import numpy as np
    result = dict(offers=len(records), max_reversal_error=max(r["reversal_error"] for r in records),
                  max_backend_critic_error=max(r["backend_critic_error"] for r in records),
                  flips_with_and_without_position=sum(r["baseline"]["flip"] and r["no_position"]["flip"]
                                                      for r in records),
                  prior_changed_top=sum(r["prior_changed_top"] for r in records))
    for arm in ("baseline", "no_position", "fixed_read", "zero", "candidate", "context"):
        rows = [r[arm] for r in records]
        result[arm] = stats = {}
        for key in sorted(set().union(*rows)):
            values = [r[key] for r in rows if key in r]
            if type(values[0]) is bool:
                stats[key] = sum(values)
            else:
                stats[key] = dict(median=float(np.median(values)), max=max(values))
                if key.endswith("gradient"):
                    stats[key]["min"] = min(values)
    return result


def run(capture=None):
    import numpy as np
    import torch

    checkpoint = history.RUN / "train/v21618.npz"
    digest = history.identities()[0][21618]
    models = {k: Policies(checkpoint, digest, k == "ema") for k in ("ema", "raw")}
    cards = {c["id"]: c for c in cases.sources()["cards"]["player"]["deck"]}
    donors = {"CARD.STRIKE_SILENT": cards["CARD.DAGGER_THROW"], "CARD.DEFEND_SILENT": cards["CARD.CLOAK_AND_DAGGER"]}
    report = dict(protocol="ARCH-09/offers-v1", numpy=np.__version__, torch=torch.__version__,
                  v21618=digest, archives=ARCHIVES, deck_out_norm={
                      k: float(m.base.deck_out.norm()) for k, m in models.items()})
    sources, acts = Counter(), Counter()
    seen = set()
    rows_hash = hashlib.sha256()
    scores = {k: [] for k in models}
    swaps = 0

    def score(state):
        nonlocal swaps
        states = contrasts(state, donors)
        swaps += len(states) == 4
        rows, undo = encode_grid(states)
        for row in rows:
            rows_hash.update(bytes.fromhex(probe.digest_row(row)))
        key = probe.digest_row(rows[0])
        require(key not in seen, "Duplicate input")
        seen.add(key)
        focus = None
        predictions = {}
        for mode, model in models.items():
            item, predictions[mode], focus = model.evaluate(rows, undo, focus)
            scores[mode].append(item)
        return predictions

    for version, state in independent_offers():
        sources[version] += 1
        acts[state["context"]["act"]] += 1
        score(state)
    require(sources == {21293: 25, 20630: 17, 19903: 13}, "Changed sample")
    report.update(sources=dict(sources), acts=dict(acts), swaps=swaps, grid_sha256=rows_hash.hexdigest(),
                  all={k: summary(v) for k, v in scores.items()},
                  v21293={k: summary(v[:sources[21293]]) for k, v in scores.items()})
    if capture:
        from schema14_pairing import paired_report
        start = len(seen)
        report["paired"] = paired_report(capture, score)
        report["paired"]["probes"] = {k: summary(v[start:]) for k, v in scores.items()}
        report["combined_grid_sha256"] = rows_hash.hexdigest()
    return report


if __name__ == "__main__":
    probe.offline_process()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture", type=Path, help="Local verified prefix file from schema14_pairing.py")
    args = parser.parse_args()
    result = json.dumps(history.compact(run(args.capture)), allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(result + "\n")
