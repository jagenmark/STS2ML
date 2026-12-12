"""ARCH-08 strategy follow-up. Summarize the private CPU score cache, no game access."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

from strategy_recovery_inputs import (EARLIER, EARLIER_MODELS, MACRO, MAIN, PRIVATE,
                                      REFERENCE, ROOT, STOCK, check, private_path)


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes
        if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 64):
            raise ctypes.WinError()
    else:
        os.nice(10)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np


PANEL = "de3cf6970843bc1c4d4d799848fe0d35e12d40502c78cb0202d4470ba15e9605"
OLD_PANEL = "e6e66b8ce116b4b69b166326ee1b900e4366ab33f3695bf705a9f5d6314121a3"
MASK = ROOT / "experiments/silent_online/public_ppo/poison_card_mask_v114.json"
POISON = frozenset(json.loads(MASK.read_bytes())["blocked_card_ids"])
PRIMARY = ("early_skip", "remove_card", "buy_any", "route_Elite")
PAIRS = ((0, 1), (1, 2), (1, 3))
SEED, DRAWS = 21618, 10_000
REFERENCE_REPORT = ROOT / "docs/evidence/strategy-recovery-v21618.json"


def softmax(z):
    x = z.astype(float)
    masses = np.exp(x - x.max(-1, keepdims=True))
    return masses / masses.sum(-1, keepdims=True)


def difference(p):
    return np.stack([p[..., b]-p[..., a] for a, b in PAIRS], axis=-1)


def eligible_groups(row):
    """Only score an option where it exists. Group the physical nodes of a room type."""
    phase, kinds = row["phase"], row["kinds"]
    if phase == "card_reward":
        skip = kinds.index("skip_card_reward")
        yield "skip", [skip]
        if row["act"] <= 2:
            yield "early_skip", [skip]
            if row["room"] != "Boss":
                yield "early_nonboss_skip", [skip]
        poison = [j for j, card in enumerate(row["labels"]) if card in POISON]
        if poison:
            yield "poison_offer", poison
            yield "skip_with_poison", [skip]
        else:
            yield "skip_without_poison", [skip]
        for j, k in enumerate(kinds):
            if k == "select_card_reward":
                yield row["labels"][j], [j]
    elif phase == "map_select":
        rooms = row["labels"]
        if len(set(rooms)) > 1:
            for room in sorted(set(rooms)):
                yield "route_"+room, [i for i, t in enumerate(rooms) if t == room]
            if "Elite" in rooms and "Monster" in rooms:
                yield "elite_with_monster", [i for i, t in enumerate(rooms) if t == "Elite"]
    elif phase == "shop":
        buy = [i for i, t in enumerate(kinds) if t in STOCK]
        if buy:
            yield "buy_any", buy
            yield "leave_with_stock", [kinds.index("leave_room")]
        for other in ("buy_potion", "buy_relic"):
            if "buy_card" in kinds and other in kinds:
                for kind in ("buy_card", other):
                    yield other+"_and_card/"+kind, [i for i, k in enumerate(kinds) if k == kind]
        for kind in sorted(set(kinds)):
            yield kind, [i for i, k in enumerate(kinds) if k == kind]


def first_sites(rows):
    seen, keep = set(), []
    for r in rows:
        key = (r["seed"], r["act"], r["floor"], r["phase"])
        keep.append(key not in seen)
        seen.add(key)
    return np.array(keep)


def panel_arrays(archive, earlier=False):
    meta = json.loads(str(archive["metadata"]))
    rows = json.loads(str(archive["menus"]))
    expected = json.loads(REFERENCE.read_bytes())["menus"]["models"]
    if earlier:
        pins = json.loads(EARLIER.read_bytes())["archives"]
        sources = {str(v): pins[str(v)]["states"] for v in EARLIER_MODELS}
        hashes = {k: expected[k]["sha256"] for k in MAIN}
        hashes.update({f"main-{v}": sha for v, sha in EARLIER_MODELS.items()})
        names = [k+"/ema" for k in MAIN]
    else:
        sources = {str(v): h for v, h in MACRO.items()}
        hashes = {k: v["sha256"] for k, v in expected.items()}
        names = sorted(expected, key=lambda x: ("mainAB".index(x.split("-")[0]), int(x.split("-")[1])))
        names = [name+"/"+mode for mode in ("ema", "raw") for name in names]
    check(meta["input_sha256"] == (OLD_PANEL if earlier else PANEL)
          and meta["archive"] == sources and meta["weights"] == hashes, "Wrong panel or weights")
    # Add fixed offsets in FP32 before the temperature-one FP64 softmax.
    prior = archive["prior"]
    plain = np.array([archive[name] for name in names])
    core = [names.index(name+"/ema") for name in MAIN]
    rotated = np.array([archive[name+"/ema/rotated"] for name in MAIN])
    scores = np.concatenate((plain + prior, plain[core], rotated))
    check(scores.shape == (len(names)+8, sum(len(r["labels"]) for r in rows))
          and np.isfinite(scores).all(), "Malformed cache")
    idx = dict(policy=core, learned=list(range(len(names), len(names)+4)),
               rotated=list(range(len(names)+4, len(names)+8)))
    if not earlier:
        idx["raw"] = [names.index(name+"/raw") for name in MAIN]
    decisions, targets, ref = [], [], []
    cursor = 0
    for i, row in enumerate(rows):
        n = len(row["labels"])
        logits = scores[:, cursor:cursor+n]
        cursor += n
        prob = softmax(logits)
        if row["phase"] == "target":
            targets.append(target_summary(row, prob, idx, names))
            continue
        if "duplicate_of" in row:
            check(0 <= row["duplicate_of"] < i, "Unknown duplicate")
            continue
        if (row["source"] == 18583 and row["phase"] == "card_reward"
                and row["act"] <= 2 and row["room"] != "Boss"):
            ref.append(prob[:len(names), row["kinds"].index("skip_card_reward")])
        decisions.append((row, prob))
    check(len(decisions) == meta["unique"] and len(targets) == (0 if earlier else 2), "Missing panel rows")
    if earlier:
        return meta, names, idx, decisions, targets
    check(len(ref) == 49, "Missing archived reference offers")
    ref_error = max(abs(p-expected[name][mode][-1])
                    for p, (name, mode) in zip(np.mean(ref, axis=0), [k.split("/") for k in names], strict=True))
    check(ref_error < 1e-5, f"Original offer probabilities changed by {ref_error}")
    meta["reference_skip_max_error"] = float(ref_error)
    return meta, names, idx, decisions, targets


def target_summary(row, prob, idx, names):
    labels = row["labels"]
    classes = ("CARD.STRIKE_SILENT", "CARD.DEFEND_SILENT", "cancel")
    cols = [[i for i, label in enumerate(labels) if label == k] for k in classes]
    cols.append([i for i, label in enumerate(labels) if label not in classes])
    return dict(ordinal=row["ordinal"], act=row["act"], hp=[row["hp"], row["maximum"]],
                counts=list(map(len, cols)),
                timeline=np.stack([prob[:len(names), js].sum(-1) for js in cols], axis=-1),
                probability={k: np.stack([prob[jj][:, js].sum(-1) for js in cols], axis=-1)
                             for k, jj in idx.items() if k != "rotated"})


def cluster_draws(ids, draws=DRAWS):
    n = len(set(ids))
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=draws)


def intervals(delta, owner, draws):
    """Resample the same seed index in every comparison. Keep per-menu weighting."""
    n = draws.shape[1]
    totals = np.zeros((n, delta.shape[1]))
    np.add.at(totals, owner, delta)
    games = draws @ np.bincount(owner, minlength=n)
    check(games.min() > 0, "Empty resampled cell")
    return (draws @ totals) / games[:, None]


def bands(groups, seeds):
    _, ids = np.unique(seeds, return_inverse=True)
    draws = cluster_draws(seeds)
    boot, centers = {}, {}
    for key, (sample, x) in groups.items():
        delta = difference(x)
        centers[key] = delta.mean(0)
        boot[key] = intervals(delta, ids[sample], draws)
    error = np.column_stack([abs(boot[k]-centers[k]) for k in PRIMARY])
    half = np.quantile(error.max(axis=1), .95)
    return half, {k: np.quantile(v, [.025, .975], axis=0).T for k, v in boot.items()}


def qualifies(d, radius, controls, seeds):
    return bool(seeds >= 20 and np.all(abs(d) >= .03) and np.all(abs(d) > radius)
                and d[0]*d[1] < 0 and d[0]*d[2] < 0
                and all(np.all(d*alt > 0) for alt in controls))


def reversals(values):
    """Count menus moving back in both arms by at least three points each way."""
    move = difference(values)
    back = (move[:, 0]*move[:, 1] < 0) & (move[:, 0]*move[:, 2] < 0)
    large = back & (abs(move) >= .03).all(axis=1)
    return dict(down_up_up=int((large & (move[:, 0] < 0)).sum()),
                up_down_down=int((large & (move[:, 0] > 0)).sum()),
                median_delta=np.median(move, axis=0))


def primary_rows(rows, panels):
    """Small anonymized inputs for a standalone check of all twelve EMA changes."""
    columns = ["cluster", "act", "hp", "max_hp", "source", "ordinal", "probabilities"]
    _, clusters = np.unique([r["seed"] for r in rows], return_inverse=True)
    samples = {}
    for key in PRIMARY:
        indices, probabilities = panels[key]
        samples[key] = [[clusters[i], rows[i]["act"], rows[i]["hp"], rows[i]["maximum"],
                         rows[i]["source"], rows[i]["ordinal"], p]
                        for i, p in zip(indices, probabilities, strict=True)]
    return dict(columns=columns, samples=samples)


def check_public(report):
    """Rebuild the means and simultaneous intervals from public rows, including unused seeds."""
    groups = {}
    for name in PRIMARY:
        rows = report["paired"]["samples"][name]
        ids = np.asarray([r[0] for r in rows])
        values = np.asarray([r[-1] for r in rows])
        reference = report["summaries"][name]
        check(len(ids) == reference["n"] and len(set(ids)) == reference["seeds"]
              and ids.min() >= 0 and ids.max() < report["seeds"], "Bad cluster counts")
        check(values.shape == (len(ids), 4) and np.all((0 <= values) & (values <= 1)), "Bad probabilities")
        np.testing.assert_allclose(values.mean(0), reference["policy"], atol=2e-8, rtol=0)
        groups[name] = ids, values
    radius, _ = bands(groups, np.arange(report["seeds"]))
    check(abs(radius-report["radius95"]) < 2e-8, "Unexpected simultaneous band")
    passed = []
    for key, (_, values) in groups.items():
        rec = report["summaries"][key]
        d = difference(values.mean(0))
        np.testing.assert_allclose(np.column_stack((d-radius, d+radius)),
                                   rec["simultaneous95"], atol=2e-8, rtol=0)
        controls = [np.array(rec["delta"][k]) for k in ("learned", "rotated")]
        controls.append(difference(np.asarray(rec["by_group"]["one_per_site"]["policy"])))
        if qualifies(d, radius, controls, rec["seeds"]):
            passed.append(key)
    check(passed == report["selected"], "Unexpected decision")
    return passed


def slices(rows):
    hp = np.array([r["hp"]/r["maximum"] for r in rows])
    masks = {"low": hp < 1/3, "middle": (hp >= 1/3) & (hp < 2/3), "high": hp >= 2/3}
    for key in ("act", "source"):
        labels = np.array([r[key] for r in rows])
        for k in sorted(set(labels)):
            masks[key+str(k)] = labels == k
    return masks


def summarize(decisions, names, idx, earlier=False):
    rows = [r for r, p in decisions]
    seeds = np.array([r["seed"] for r in rows])
    site = first_sites(rows)
    groups = defaultdict(list)
    for i, (row, prob) in enumerate(decisions):
        for label, js in eligible_groups(row):
            mass = prob[:, js].sum(-1)
            groups[label].append((i, mass))
            if label == "poison_offer" and len(js) < len(row["labels"])-1:
                # Normalize over take actions directly even when skip is near certain.
                cards = [j for j, k in enumerate(row["kinds"]) if k == "select_card_reward"]
                groups["poison_given_take"].append((i, mass/prob[:, cards].sum(-1)))

    totals, panels = {}, {}
    for label, sample in groups.items():
        indices, values = zip(*sample)
        selected = np.array(indices)
        nseed = len(set(seeds[selected]))
        if label.startswith("CARD.") and (nseed < 10 or earlier and label not in
                                         {"CARD.PIERCING_WAIL", "CARD.DEADLY_POISON",
                                          "CARD.POISONED_STAB", "CARD.SNAKEBITE"}):
            continue
        x = np.array(values)
        effects = {k: difference(x[:, jj].mean(0)) for k, jj in idx.items()}
        rec = dict(n=len(selected), seeds=nseed, policy=x[:, idx["policy"]].mean(0), delta=effects)
        totals[label] = rec
        if nseed >= 20:
            panels[label] = (selected, x[:, idx["policy"]])
        if not earlier:
            rec["timeline"] = x[:, :len(names)].mean(0)
        if not label.startswith("CARD."):
            rec["reversals"] = reversals(x[:, idx["policy"]])
            if nseed > 1:
                d = difference(x[:, idx["policy"]])
                omitted = [d[seeds[selected] != seed].mean(0) for seed in set(seeds[selected])]
                rec["leave_seed_out_range"] = np.stack((np.min(omitted, axis=0), np.max(omitted, axis=0)))
            rec["by_group"] = {}
            masks = slices([rows[i] for i in selected])
            masks["one_per_site"] = site[selected]
            for name, mask in masks.items():
                if mask.any():
                    rec["by_group"][name] = dict(n=int(mask.sum()), seeds=len(set(seeds[selected[mask]])),
                                                  policy=x[mask][:, idx["policy"]].mean(0))
    check(set(PRIMARY) <= set(panels), "Insufficient seeds in a primary contrast")
    radius, pointwise = bands(panels, seeds)
    for k, interval in pointwise.items():
        totals[k]["pointwise95"] = interval
    if earlier:
        return dict(seeds=len(set(seeds)), one_per_site=int(site.sum()), summaries=totals)
    for k in PRIMARY:
        rec = totals[k]
        d = rec["delta"]["policy"]
        rec["simultaneous95"] = np.column_stack((d-radius, d+radius))
        controls = [rec["delta"][c] for c in ("learned", "rotated")]
        controls.append(difference(rec["by_group"]["one_per_site"]["policy"]))
        rec["passes"] = qualifies(d, radius, controls, rec["seeds"])
    return dict(seeds=len(set(seeds)), one_per_site=int(site.sum()), radius95=radius,
                primary=list(PRIMARY), selected=[k for k in PRIMARY if totals[k]["passes"]],
                paired=primary_rows(rows, panels), summaries=totals)


def movement(sample, idx):
    """Keep every candidate in the distribution even when a family has several copies."""
    changes, prior, order, cases = [], [], [], []
    for r, prob in sample:
        p = prob[idx["policy"]]
        learned = prob[idx["learned"]]
        rotated = prob[idx["rotated"]]
        top = p.argmax(1)
        stable = (top == learned.argmax(1)) & (top == rotated.argmax(1))
        returned = top[0] != top[1] and top[0] == top[2] == top[3]
        if returned and stable.all():
            # Retain every such example. Indices distinguish nodes of the same room type.
            cases.append(dict(source=r["source"], ordinal=r["ordinal"], act=r["act"],
                              floor=r["floor"], hp=[r["hp"], r["maximum"]], gold=r["gold"],
                              labels=r["labels"], top=top, policy=p))
        changes.append(dict(
            tv=[abs(p[a]-p[b]).sum()/2 for a, b in PAIRS],
            flip=[top[a] != top[b] for a, b in PAIRS],
            stable_flip=[top[a] != top[b] and stable[a] and stable[b] for a, b in PAIRS],
            both_return=returned))
        prior.append((abs(p-learned).sum(1)/2, top != learned.argmax(1)))
        order.append((abs(learned-rotated).sum(1)/2, learned.argmax(1) != rotated.argmax(1)))

    def sensitivity(data):
        tv, switches = zip(*data)
        return dict(tv=np.mean(tv, axis=0), flips=np.sum(switches, axis=0))

    metrics = {k: np.sum([row[k] for row in changes], axis=0) for k in changes[0]}
    metrics["tv"] /= len(sample)
    return dict(n=len(sample), seeds=len({r["seed"] for r, _ in sample}), **metrics,
                stable_return=len(cases), stable_cases=cases,
                prior=sensitivity(prior), order=sensitivity(order))


def card_changes(sample, idx):
    """Distinguish changes in card ranking from crossing the skip threshold."""
    pairs = [Counter() for _ in PAIRS]
    for r, prob in sample:
        skip = r["kinds"].index("skip_card_reward")
        p = prob[idx["policy"]]
        cards = np.delete(p, skip, axis=1)
        top = p.argmax(1)
        for out, (a, b) in zip(pairs, PAIRS):
            if top[a] != top[b]:
                out["to_skip" if top[b] == skip else "from_skip" if top[a] == skip else "swap"] += 1
            if cards[a].argmax() != cards[b].argmax():
                out["different_best_card"] += 1
    return [dict(rec) for rec in pairs]


def compact(value):
    if isinstance(value, np.ndarray):
        return compact(value.tolist())
    if isinstance(value, np.generic):
        return compact(value.item())
    if isinstance(value, dict):
        return {key: compact(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [compact(v) for v in value]
    if isinstance(value, float):
        return round(value, 8)
    return value


def read_scores(path, earlier=False):
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        with np.load(f, allow_pickle=False) as archive:
            return sha, *panel_arrays(archive, earlier)


def report(path, earlier_path):
    sha, meta, names, idx, decisions, targets = read_scores(path)
    groups = {tag: [(r, p) for r, p in decisions if r["phase"] == tag]
              for tag in ("card_reward", "shop", "map_select")}
    measures = summarize(decisions, names, idx)
    earlier_sha, checks, keys, indices, earlier, _ = read_scores(earlier_path, earlier=True)
    overlap = {r["seed"] for r, _ in decisions} & {r["seed"] for r, _ in earlier}
    extra = dict(cache_sha256=earlier_sha, controls=checks, shared_seeds=len(overlap),
                 **summarize(earlier, keys, indices, earlier=True))
    return compact(dict(plan="0807c9e", cache_sha256=sha, controls=meta, draw_seed=SEED, draws=DRAWS,
                        models=MAIN, pairs=PAIRS, timeline_names=names,
                        movement={k: movement(sample, idx) for k, sample in groups.items()},
                        card_choices=card_changes(groups["card_reward"], idx),
                        target_columns=["strike", "defend", "cancel", "other"],
                        removal_cases=targets, poison_ids=sorted(POISON), earlier_exploratory=extra, **measures))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", nargs="?", help="Existing score filename in the private ARCH-08 directory")
    cli.add_argument("earlier", nargs="?", help="Earlier archive sensitivity cache in the same folder")
    cli.add_argument("--out", help="New JSON filename there, otherwise verify the committed report")
    args = cli.parse_args()
    if not any((args.cache, args.earlier, args.out)):
        print("Reproduced the twelve changes and simultaneous bands. Selected",
              check_public(json.loads(REFERENCE_REPORT.read_bytes())))
        raise SystemExit
    if not (args.cache and args.earlier):
        cli.error("Supply both cache names or no arguments")
    check(all(Path(name).name == name and name.endswith(".npz") for name in (args.cache, args.earlier)),
          "Invalid cache name")
    result = report(PRIVATE / args.cache, PRIVATE / args.earlier)
    if args.out:
        out = private_path(args.out)
        check(out.suffix == ".json", "Expected JSON")
        with out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
        print(out, out.stat().st_size)
    else:
        check(result == json.loads(REFERENCE_REPORT.read_bytes()), "Report mismatch")
        print("Matched the committed ARCH-08 strategy report.")
