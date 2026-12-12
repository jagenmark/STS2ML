"""Fork one private CPU PPO update for each distinct set of advice.

Replay only the first Adam step. Obtain the ordinary unclipped gradient once
from the actual PPO learner, then combine it with the small pair gradient
before global clipping. Check both the control and the original treatment
against saved full-size runs. Nothing is written to a training directory.
"""

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median
from unittest.mock import patch

from decision_panel import ready
from expert_update import ART, MINIBATCH, SEED, configure, evaluate, fixtures, prepare
from policy_pilot import MAIN, digest, read, write


def combinations(clock, keys):
    groups = {}
    seen = set()
    for poll in clock["trace"]:
        current = tuple(poll["rows"])
        if len(current) != poll["pairs"] or len(set(current)) != len(current) or not set(current) <= keys:
            raise ValueError("Invalid advice in recorded poll")
        if poll["generation"] in seen:
            raise ValueError("Duplicate poll")
        seen.add(poll["generation"])
        if current:
            groups.setdefault(current, []).append(poll["generation"])
    if not groups:
        raise ValueError("No visible advice")
    return groups


def first_gradient(net, opt, ema, batch, shards, cfg):
    """Stop *before* clipping the network gradient. Never call Adam here."""
    import numpy as np
    import torch
    import pipeline_state as ps
    import ppo_learner as ppo

    class Captured(Exception):
        pass

    params = tuple(net.parameters())
    clip = torch.nn.utils.clip_grad_norm_
    gradients = []

    def intercept(tensors, norm, *args, **kwargs):
        tensors = tuple(tensors)
        if tuple(map(id, tensors)) != tuple(map(id, params)):
            return clip(tensors, norm, *args, **kwargs)
        if norm != .5:
            raise ValueError("Unexpected PPO clipping rule")
        for p in tensors:
            gradients.append(None if p.grad is None else p.grad.detach().clone())
        raise Captured()

    def forbid(*_):
        raise ValueError("Expected the first gradient before optimizer mutation")

    rng = np.random.default_rng([SEED, 8041])
    try:
        with (patch.object(ppo, "GenerationBatch10", batch),
              patch.object(torch.nn.utils, "clip_grad_norm_", intercept),
              opt.register_step_pre_hook(forbid)):
            ppo.update(shards, 0, net, opt, ps.EpisodeSteps(), rng, ema=ema,
                       rollout=ps.Rollout(0, 0, cfg["checkpoint"]), diagnostics=False)
    except Captured:
        return gradients
    raise ValueError("No PPO gradient captured")


def replay(net, opt, initial, gradients, items, selected, parity):
    """One bounded gradient per pair, the same denominator, same optimizer state."""
    import numpy as np
    import torch
    from expert_learning import PairBatch
    from ppo_learner import GenerationBatch10

    net.load_state_dict(initial[0])
    opt.load_state_dict(deepcopy(initial[1]))
    opt.zero_grad(set_to_none=True)
    derivatives = []
    if selected:
        pairs = PairBatch([items[k] for k in selected], "cpu")
        if parity:
            pairs.goal.clamp_min_(0.)
        rows = GenerationBatch10(pairs.rows, "cpu")
        scores = net(*rows.select(np.arange(len(pairs.rows))), all_values=True)[0]
        scores.retain_grad()
        pairs.loss(scores, MINIBATCH).backward()
        derivatives = (-scores.grad.gather(1, pairs.pairs[:, :1]).flatten() * MINIBATCH).tolist()
        if not all(0 <= g <= 1 for g in derivatives):
            raise ValueError("Unbounded action derivative")
    for p, fixed in zip(net.parameters(), gradients, strict=True):
        if fixed is not None:
            if p.grad is None:
                p.grad = fixed.clone()
            else:
                p.grad.add_(fixed)
    norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True))
    opt.step()
    return dict(preclip=norm, derivatives=derivatives, results=evaluate(net, items))


def checked_replay(actual, expected):
    if actual.keys() != expected.keys() or any(actual[k]["top"] != expected[k]["top"] for k in actual):
        raise ValueError("Different actions in archived update")
    error = {metric: max(abs(actual[k][metric] - expected[k][metric]) for k in actual)
             for metric in ("probability", "gap")}
    if error["gap"] > 5e-6 or error["probability"] > 1e-6:
        raise ValueError(f"Different first update {error}")
    return error


def compare_moves(control, plain, parity, keys):
    a, b = plain["results"], parity["results"]
    if set(keys) - a.keys() or len(set(keys)) != len(keys) or not a.keys() == b.keys() == control.keys():
        raise ValueError("Mismatched first-step measurements")
    def delta(k, x, y):
        return dict(gap=x[k]["gap"] - y[k]["gap"], probability=x[k]["probability"] - y[k]["probability"],
                    change=x[k]["top"] != y[k]["top"])
    rows = []
    for k, x, y in zip(keys, plain["derivatives"], parity["derivatives"], strict=True):
        rows.append(dict(row=k, gradients=[x, y], current=delta(k, a, control), parity=delta(k, b, control),
                         difference=delta(k, b, a)))
    other = sorted(set(a) - set(keys))
    return dict(rows=rows, preclip=[plain["preclip"], parity["preclip"]],
                other_top_changes=sum(a[k]["top"] != b[k]["top"] for k in other),
                other_abs_gap=median(abs(a[k]["gap"] - b[k]["gap"]) for k in other) if other else None)


def aggregate(groups):
    all_rows = [r for g in groups for r in g["rows"]]
    moved = [r for r in all_rows if r["gradients"][0] != r["gradients"][1]]
    different = [g for g in groups if any(a["gradients"][0] != a["gradients"][1] for a in g["rows"])]
    return dict(groups=len(groups), exposed=len(all_rows), unique=len({r["row"] for r in all_rows}),
                changed_groups=len(different), changed_exposures=len(moved),
                changed_unique=len({r["row"] for r in moved}),
                positive=sum(r["difference"]["gap"] > 0 for r in moved),
                negative=sum(r["difference"]["gap"] < 0 for r in moved),
                median_gap=median(r["difference"]["gap"] for r in moved) if moved else None,
                favorite_changes=sum(r["difference"]["change"] for r in all_rows),
                other_changes=sum(g["other_top_changes"] for g in groups))


def run(args):
    folder, out = args.folder.resolve(), args.output.resolve()
    if (folder.is_relative_to(MAIN.parent) or out.is_relative_to(MAIN.parent) or out.is_relative_to(folder)
            or out.is_relative_to(args.cadence.resolve()) or out.exists()):
        raise ValueError("Write a new private report outside the source folders")
    args.folder = folder
    cfg = read(folder / "manifest.json")
    actual = configure(args)
    # The source of this offline measurement and the diagnostic columns were
    # added after the recorded runs. Pin both revisions and verify both arms.
    differences = {k for k in cfg["code"] if cfg["code"][k] != actual["code"][k]}
    if (dict(cfg, code=actual["code"]) != actual or set(cfg["code"]) != set(actual["code"])
            or differences - {"expert_learning.py", "expert_update.py"}):
        raise ValueError("Different PPO setup")
    control, treatment = [read(folder / f"{n}.json") for n in ("control", "treatment")]
    args.chunk = control["chunk"]
    poll, active, items = fixtures(args.cadence, cfg)
    groups = combinations(read(args.cadence / "cadence.json"), set(items))
    net, opt, ema, batch, shards, hashes = prepare(args, cfg)
    initial = deepcopy(net.state_dict()), deepcopy(opt.state_dict())
    baseline = evaluate(net, items)
    for r in (control, treatment):
        if (r["manifest"] != digest(folder / "manifest.json") or r["initial"] != baseline
                or r["shards"] != hashes or r["poll"] != poll or r["active"] != active
                or r["cadence"] != digest(args.cadence / "cadence.json") or r["chunk"] != args.chunk):
            raise ValueError("Unmatched archived PPO step")
    print("Reading the first minibatch", flush=True)
    fixed = first_gradient(net, opt, ema, batch, shards, cfg)
    del shards, ema
    base = replay(net, opt, initial, fixed, items, (), False)
    checks = {"control": checked_replay(base["results"], control["steps"][0])}
    comparisons = []
    for keys, generations in groups.items():
        if not ready(folder, 4.5):
            raise RuntimeError("Private memory guard reached")
        original = replay(net, opt, initial, fixed, items, keys, False)
        if list(keys) == active:
            checks["treatment"] = checked_replay(original["results"], treatment["steps"][0])
        alternate = replay(net, opt, initial, fixed, items, keys, True)
        item = compare_moves(base["results"], original, alternate, keys)
        comparisons.append(dict(polls=generations, **item))
        print(len(comparisons), "of", len(groups), flush=True)
    if "treatment" not in checks:
        raise ValueError("Reference treatment not checked")
    report = dict(conditions=actual, code=digest(Path(__file__)), manifest=control["manifest"],
                  cadence=control["cadence"], shards=hashes, control_norm=base["preclip"],
                  reproduced=checks, summary=aggregate(comparisons), comparisons=comparisons)
    out.parent.mkdir(exist_ok=True, parents=True)
    write(out, report)
    print(checks, report["summary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--version", type=int, default=18583)
    cli.add_argument("--checkpoints", type=Path, required=True)
    cli.add_argument("--cadence", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, default=ART / "public-ppo-schema13-v114-fast9")
    cli.add_argument("--dll", type=Path, default=ART / "public-ppo-schema13-fp32/schema13_tokens5.dll")
    run(cli.parse_args())
