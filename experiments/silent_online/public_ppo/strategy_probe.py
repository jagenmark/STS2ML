"""ARCH-08 offline Schema 13 diagnostics. No checkpoint arguments means encoding audit only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from strategy_cases import ARCHIVE, HERE, MANIFEST, PANEL, SOURCE, cases, encode, require, sources


def offline_process():
    """Only configure this CLI's process, before importing NumPy or model modules."""
    if sys.platform == "win32":
        import ctypes
        if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40):
            raise ctypes.WinError()
    else:
        os.nice(10)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    # The encoder uses the presence of PATCH_RUNTIME to select the v0.114 vocabulary.
    # This source directory is deliberately not an installed host.
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_COMMIT_SMITH="1", PUBLIC_SCHEMA13_FASTWIRE="0",
                      PUBLIC_PATCH_RUNTIME=str(HERE / "patch-v0114"))
    sys.path.insert(0, str(SOURCE))


def digest_row(row):
    h = hashlib.sha256()
    for part in (row[0], *row[1], row[2].tobytes()):
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return h.hexdigest()


def prepare(case):
    rows = {}
    identities = {}
    reindexed = {}
    require(list(case.states) == (["base", "x"] if case.collision else ["base", "x", "y", "xy"]),
            f"Missing or misordered cells for {case.name}")
    for key, state in case.states.items():
        keys, actions, row = encode(state)
        require(case.focus in keys and case.reference in keys and case.focus != case.reference,
                f"Missing contrast in {case.name}")
        bindings = [(k, a.kind, a.args) for k, a in zip(keys, actions, strict=True)]
        if key == "base":
            original, base = bindings, row
        require(bindings == original and row[1] == base[1] and row[2].tobytes() == base[2].tobytes(),
                f"Menu or binding changed in {case.name}/{key}")
        rotated = None
        if state["decision"] == "card_reward":
            order, _, variant = encode(state, rotate=True)
            require(sorted(keys) == sorted(order), "Reindexed menu changed identities")
            rotated = ([order.index(k) for k in keys], variant)
            reindexed[key] = digest_row(variant)
        rows[key] = (keys, actions, row, rotated)
        identities[key] = digest_row(row)
    require(len(set(identities.values())) == (1 if case.collision else len(rows)),
            f"Encoding regression in {case.name}")
    info = dict(act=case.states["base"]["context"]["act"], axes=list(case.axes), contrast=[case.focus, case.reference],
                bindings=original, input_sha256=identities, reindexed_sha256=reindexed,
                expected_collision=case.collision)
    return info, rows


def effects(values):
    result = dict(x=values["x"] - values["base"])
    if "xy" in values:
        result.update(y=values["y"] - values["base"],
                      interaction=(values["xy"] - values["y"]) - result["x"])
    return result


def distribution(scores):
    import numpy as np
    masses = np.exp(scores - scores.max())
    return masses / masses.sum()


def score_cell(case, data, weights, bound):
    import numpy as np
    from prior_withdrawal import apply
    from schema13_model import infer_numpy

    keys, actions, row, rotated = data
    i, j = keys.index(case.focus), keys.index(case.reference)

    def evaluate(model, obs, reverse=False):
        docs = obs[1][::-1] if reverse else obs[1]
        batch = [(obs[0], docs, np.zeros_like(obs[2]))]
        logits, value = infer_numpy(model, batch, with_value=True)
        scores = logits[0, :len(keys)].astype(np.float64)
        require(np.isfinite(scores).all() and np.isfinite(value[0]), "Non-finite model output")
        return (scores[::-1] if reverse else scores), float(value[0])

    raw, value = evaluate(weights, row)
    reversed_scores, reversed_value = evaluate(weights, row, reverse=True)
    order_error = float(np.max(np.abs(raw - reversed_scores)))
    require(order_error <= 1e-5 and abs(value - reversed_value) <= 1e-5, "Row permutation regression")
    ablated, control_value = evaluate(dict(weights, deck_out=np.zeros_like(weights["deck_out"])), row)
    require(value == control_value, "Deck score affected the critic")
    prior = row[2].copy()
    if bound is not None:
        apply(prior, actions, bound)
    # Match the FP32 addition after the learned logits, preserving checkpoint offsets.
    policy = (raw.astype(np.float32) + prior).astype(np.float64)
    free, deployed = distribution(raw), distribution(policy)
    result = dict(macro_value=value, learned_margin=float(raw[i] - raw[j]),
                  without_deck_margin=float(ablated[i] - ablated[j]),
                  policy_margin=float(policy[i] - policy[j]), row_order_error=order_error,
                  prior=prior.tolist(), learned_logits=raw.tolist(), no_prior_p=free.tolist(),
                  policy_p=deployed.tolist(), top=keys[policy.argmax()], no_prior_top=keys[raw.argmax()])
    if rotated:
        undo, obs = rotated
        variant, other_value = evaluate(weights, obs)
        aligned = variant[undo]
        result.update(index_tv=float(abs(free - distribution(aligned)).sum() / 2),
                      index_margin_shift=float(aligned[i] - aligned[j] - result["learned_margin"]),
                      index_value_shift=other_value - value)
    return result


def score_case(case, rows, weights, bound):
    cells = {key: score_cell(case, row, weights, bound) for key, row in rows.items()}
    if case.collision:
        require(cells["base"] == cells["x"], "Identical route inputs produced different outputs")
    metrics = ["learned_margin", "policy_margin", "without_deck_margin", "macro_value"]
    if "index_tv" in cells["base"]:
        metrics.append("index_margin_shift")
    contrasts = {name: effects({k: cell[name] for k, cell in cells.items()}) for name in metrics}
    if "xy" in cells:
        # Neither the candidate documents nor the deck rows depend on the y intervention.
        direct = {k: v["learned_margin"] - v["without_deck_margin"] for k, v in cells.items()}
        require(max(abs(direct[a] - direct[b]) for a, b in (("base", "y"), ("x", "xy"))) < 1e-5,
                "Unexpected state dependence in the direct deck score")
        contrasts["direct_deck_margin"] = effects(direct)
    return dict(cells=cells, effects=contrasts)


def compare(first, other):
    """Report preference drift. A sign reversal is a review flag, never a correctness label."""
    import numpy as np
    changes = {}
    for name, old in first.items():
        new = other[name]
        deltas = {}
        for metric, before in old["effects"].items():
            deltas[metric] = {axis: new["effects"][metric][axis] - v for axis, v in before.items()}
        flips = []
        for axis, a in old["effects"]["learned_margin"].items():
            b = new["effects"]["learned_margin"][axis]
            if min(abs(a), abs(b)) > 1e-5 and (a > 0) != (b > 0):
                flips.append(axis)
        drift = {}
        for key, a in old["cells"].items():
            b = new["cells"][key]
            drift[key] = dict(top_changed=a["top"] != b["top"],
                              no_prior_top_changed=a["no_prior_top"] != b["no_prior_top"],
                              macro_value_delta=b["macro_value"] - a["macro_value"])
            for p in ("policy_p", "no_prior_p"):
                drift[key][p + "_tv"] = float(abs(np.subtract(a[p], b[p])).sum() / 2)
        changes[name] = dict(effect_changes=deltas, learned_sign_reversals=flips, cells=drift)
    return changes


def report(checkpoints, modes, archive=ARCHIVE):
    import numpy as np
    from prior_withdrawal import bind, read
    from schema13_model import load_weights

    panel = cases(sources(archive))
    prepared = {case.name: prepare(case) for case in panel}
    result = dict(panel=PANEL["panel"], manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  backend="NumPy", numpy=np.__version__, python=sys.version.split()[0],
                  policy_options={"commit_smith": True}, labels="preference only",
                  provenance="base archived, x/y/xy synthetic public interventions",
                  cases={k: v[0] for k, v in prepared.items()}, models={}, comparisons={})
    baselines = {}
    for name, path in checkpoints:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive_weights:
                prior = bind(archive_weights)
                scales = read(archive_weights)
                for mode in modes:
                    key = f"{name}/{mode}"
                    require(key not in result["models"], f"Duplicate checkpoint label: {key}")
                    if mode == "ema":
                        require("ema_steps" in archive_weights, "Missing EMA metadata")
                    weights = load_weights(archive_weights, ema=mode == "ema")
                    scores = {c.name: score_case(c, prepared[c.name][1], weights, prior) for c in panel}
                    del weights
                    result["models"][key] = dict(sha256=digest, prior_scales=list(scales), scores=scores)
                    baseline = baselines.setdefault(mode, key)
                    if key != baseline:
                        changes = compare(result["models"][baseline]["scores"], scores)
                        result["comparisons"][key] = dict(baseline=baseline, changes=changes)
    return result


def checkpoint(text):
    name, sep, path = text.partition("=")
    if not sep or not path or not name.strip() or "/" in name:
        raise argparse.ArgumentTypeError("Use label=path.npz")
    return name, Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=checkpoint, default=[], help="label=path.npz, baseline first")
    parser.add_argument("--weights", choices=["raw", "ema", "both"], default="both")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, help="New JSON file. Defaults to stdout.")
    args = parser.parse_args()
    modes = ("raw", "ema") if args.weights == "both" else (args.weights,)
    result = report(args.checkpoint, modes, args.archive)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    offline_process()
    main()
