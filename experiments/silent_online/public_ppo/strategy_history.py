"""ARCH-08 historical preference audit. Offline NumPy only, with published file identities."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import fmean

import strategy_probe as probe
from strategy_cases import REPO, cases, encode, require, sources


EVIDENCE = REPO / "docs/evidence"
RUN = REPO / "artifacts/public-ppo-schema13-v114-main"
LAB = REPO / "artifacts/schema13-pilots/run-trend-v205xx/checkpoints"
VERSIONS = (18583, 19903, 20096, 20224, 20352, 20480, 21617, 21618)
MODES = ("raw", "ema")
PAIRS = ((19903, 21618), (18583, 19903), (20096, 20352), (20224, 20480), (21617, 21618))
METRICS = ("policy_margin", "focus_p", "reference_p", "macro_value", "learned_margin",
           "without_deck_margin", "index_margin_shift", "index_tv", "top", "no_prior_top", "row_order_error")


def identities():
    matched = json.loads((EVIDENCE / "decision-matched-raw-v20570.json").read_bytes())
    timeline = json.loads((EVIDENCE / "critic-timeline-v21618.json").read_bytes())
    end = timeline["snapshots"][-1]
    require(end["first"] == 21617 and len(end["hashes"]) == 2, "Unexpected timeline")
    hashes = {int(v): h for v, h in matched["weights"].items()}
    hashes[18583] = timeline["fixture"]["ema"]
    hashes.update(zip((21617, 21618), end["hashes"], strict=True))
    return {v: hashes[v] for v in VERSIONS}, timeline["fixture"]["macro"]


def fixed_panel():
    reference = json.loads((EVIDENCE / "strategy-encoding-v1.json").read_bytes())
    panel = []
    for case in cases(sources()):
        info, rows = probe.prepare(case)
        require(json.loads(json.dumps(info)) == reference["cases"][case.name],
                f"Changed input, order or binding for {case.name}")
        panel.append((case, rows))
    require(len(panel) == len(reference["cases"]), "Incomplete strategy panel")
    return panel


def natural_panel(expected):
    """Select all non-forced ordinary drafts and routes before each act's boss."""
    data = (RUN / "ema-eval/v18583/macro-states.json").read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "Wrong public macro archive")
    rows, rotations, skipped = [], {}, Counter()
    digest = hashlib.sha256()
    for item in json.loads(data):
        state = item["state"]
        phase, ctx = state["decision"], state["context"]
        require(phase == item["phase"] and ctx["act"] == item["act"], "Wrong archive metadata")
        if phase not in ("card_reward", "map_select"):
            skipped[phase] += 1
            continue
        if ctx["room_type"] == "Boss" or (phase == "map_select" and
                                          any(n["type"] == "Boss" for n in state["choices"])):
            skipped["boss"] += 1
            continue
        if state.get("reward_alternatives") or state.get("in_combat"):
            skipped["special_menu"] += 1
            continue
        if phase == "card_reward":
            ids = [card["id"] for card in state["cards"]]
            if not state.get("can_skip") or len(set(ids)) != len(ids):
                skipped["no_skip_or_duplicate"] += 1
                continue
        elif len(state["choices"]) < 2:
            skipped["forced_map"] += 1
            continue
        keys, _, row = encode(state)
        digest.update(bytes.fromhex(probe.digest_row(row)))
        if phase == "card_reward":
            rotated, _, other = encode(state, rotate=True)
            require(sorted(keys) == sorted(rotated), "Changed offer set")
            rotations[len(rows)] = ([rotated.index(k) for k in keys], other)
            digest.update(bytes.fromhex(probe.digest_row(other)))
        rows.append((ctx["act"], phase, keys, row, item["base_macro_value"], item["seed"]))
    require(rows, "No natural decisions")
    return rows, rotations, dict(archive_sha256=expected, input_sha256=digest.hexdigest(), selected=len(rows),
                                seeds=len({r[-1] for r in rows}), skipped=dict(skipped))


def natural_scores(weights, rows):
    import numpy as np
    from schema13_model import infer_numpy

    results = []
    for _, _, keys, row, _, _ in rows:
        scores, value = infer_numpy(weights, [row], with_value=True)
        z = scores[0, :len(keys)]
        require(len(z) == len(keys) and np.isfinite(z).all() and np.isfinite(value[0]), "Invalid output")
        results.append((probe.distribution(z.astype(np.float64)), float(value[0])))
    return results


def draft_controls(weights, rows, rotations):
    """Re-score without offsets, in the original order and with cyclically rotated card indices."""
    import numpy as np
    from schema13_model import infer_numpy

    def unadjusted(row):
        board, docs, prior = row
        scores = infer_numpy(weights, [(board, docs, np.zeros_like(prior))])
        return probe.distribution(scores[0].astype(np.float64))

    controls = {}
    for i, (undo, rotated) in rotations.items():
        controls[i] = unadjusted(rows[i][3]), unadjusted(rotated)[undo]
    return controls


def skip_summary(rows, models):
    stats = {}
    for name, last in (("acts12", 2), ("all", 3)):
        sample = [(i, keys.index("skip"), seed) for i, (act, phase, keys, _, _, seed) in enumerate(rows)
                  if phase == "card_reward" and act <= last]
        if not sample:
            continue
        values = {}
        for key, (predictions, controls) in models.items():
            cells = [(predictions[i][0], *controls[i], j) for i, j, _ in sample]
            values[key] = dict(
                skip=fmean(p[j] for p, _, _, j in cells),
                no_prior_skip=fmean(q[j] for _, q, _, j in cells),
                rotated_no_prior_skip=fmean(r[j] for _, _, r, j in cells),
                prior_top_changes=sum(int(p.argmax() != q.argmax()) for p, q, _, _ in cells),
                rotation_top_changes=sum(int(q.argmax() != r.argmax()) for _, q, r, _ in cells),
                rotation_tv=fmean(abs(q - r).sum() / 2 for _, q, r, _ in cells))
        stats[name] = dict(n=len(sample), seeds=len({s for _, _, s in sample}), models=values)
    return stats


def natural_changes(rows, earlier, later):
    """Keep the original menu intact, including every alternative in the softmax."""
    groups = defaultdict(list)
    for (act, phase, keys, _, _, seed), (p, v), (q, w) in zip(rows, earlier, later, strict=True):
        draft = phase == "card_reward"
        labels = [f"act{act}/" + ("skip" if draft else "map")]
        if draft:
            labels += [k for k in ("CARD.FINISHER", "CARD.REFLEX") if k in keys]
        elif any(k.endswith(":Shop") for k in keys) and any(k.endswith(":Elite") for k in keys):
            labels.append("shop_with_elite")
        for label in labels:
            indices = [i for i, key in enumerate(keys) if key == label or
                       (label.endswith("/skip") and key == "skip") or
                       (label == "shop_with_elite" and key.endswith(":Shop"))]
            groups[label].append((seed, float(abs(q - p).sum() / 2), int(q.argmax() != p.argmax()),
                                  w - v, float(p[indices].sum()), float(q[indices].sum())))
    summary = {}
    for label, sample in groups.items():
        seeds, tv, changes, dv, before, after = zip(*sample)
        stats = dict(n=len(tv), seeds=len(set(seeds)), tv=fmean(tv), changed=sum(changes), value_delta=fmean(dv))
        if not label.endswith("/map"):
            stats.update(p_before=fmean(before), p_after=fmean(after))
        summary[label] = stats
    return summary


def fixed_scores(weights, panel):
    result = {}
    for case, rows in panel:
        keys = rows["base"][0]
        scores = probe.score_case(case, rows, weights, None)
        compact = {}
        for label, cell in scores["cells"].items():
            p = cell["policy_p"]
            cell.update(focus_p=p[keys.index(case.focus)], reference_p=p[keys.index(case.reference)])
            compact[label] = [cell.get(k) for k in METRICS]
        result[case.name] = compact
    return result


def compare_fixed(a, b):
    """Effects are on the full-precision values before display rounding."""
    deltas = {}
    for name in a:
        delta = {}
        for key in ("policy_margin", "focus_p", "macro_value"):
            idx = METRICS.index(key)
            diff = {cell: b[name][cell][idx] - row[idx] for cell, row in a[name].items()}
            delta[key] = dict(base=diff["base"], **probe.effects(diff))
        deltas[name] = delta
    return deltas


def run():
    import numpy as np
    from policy_options import ACTIVE
    from prior_withdrawal import BASE, read
    from schema13_model import load_weights

    hashes, macro_sha = identities()
    panel = fixed_panel()
    rows, rotations, natural = natural_panel(macro_sha)
    report = dict(panel="ARCH-08/v1", labels="preference only", numpy=np.__version__, policy_options=ACTIVE,
                  prior_scales=BASE, sha256=hashes, cell_columns=METRICS, fixed={}, natural=natural, comparisons={})
    predictions, controls = {}, {}
    for v, digest in hashes.items():
        filename = f"v{v}.npz"
        path = RUN / "train" / filename
        if not path.exists():
            path = LAB / filename
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"Wrong v{v} weights")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                require(read(archive) == BASE and int(archive["ema_steps"]) > 0, f"Wrong priors or EMA v{v}")
                for mode in MODES:
                    weights = load_weights(archive, ema=mode == "ema")
                    key = f"v{v}/{mode}"
                    report["fixed"][key] = fixed_scores(weights, panel)
                    predictions[key] = natural_scores(weights, rows)
                    if v in (19903, 21618):
                        controls[key] = (predictions[key], draft_controls(weights, rows, rotations))
                    del weights
    err = max(abs(v - row[4]) for (_, v), row in zip(predictions["v18583/ema"], rows, strict=True))
    require(err <= 1e-5, f"v18583 EMA failed archived value reproduction: {err}")
    natural["max_ema_value_error"] = err
    natural["endpoint_controls"] = skip_summary(rows, controls)
    for a, b in PAIRS:
        for mode in MODES:
            left, right = f"v{a}/{mode}", f"v{b}/{mode}"
            report["comparisons"][f"{a}-{b}/{mode}"] = dict(
                fixed=compare_fixed(report["fixed"][left], report["fixed"][right]),
                natural=natural_changes(rows, predictions[left], predictions[right]))
    return report


def compact(data):
    # Limit precision in the stored tables. All contrasts and checks use the original precision.
    if isinstance(data, dict):
        return {k: compact(v) for k, v in data.items()}
    if isinstance(data, list):
        return [compact(v) for v in data]
    if isinstance(data, float):
        return float(f"{data:.9g}")
    return data


if __name__ == "__main__":
    probe.offline_process()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    result = parser.parse_args()
    text = json.dumps(compact(run()), allow_nan=False, indent=2)
    with result.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(text + "\n")
