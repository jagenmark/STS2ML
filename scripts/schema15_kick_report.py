"""Compare KICK-02 with its parent, using only existing journals and Block 1."""

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"))
from schema15 import fading, no_entropy as branch
from schema15.overlap_runner import digest, write_json


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield json.loads(line)


def episode_return(e):
    # The fresh reset already displays floor one. Its reward is suppressed.
    if e["replayed"] or e["host_error"] or sum(e["floors"]) != e["floor"]:
        raise ValueError("Invalid fresh episode")
    value = (.02 * (e["floor"] - 1) + .1 * e["a1"] + .5 * e["a2"]
             + 1.5 * e["act3_boss1_clear"] + 4 * e["win"] - e["step_limit"])
    if e.get("observed_steps") == e["steps"]:
        if not math.isclose(value, e["observed_return"], abs_tol=2e-6):
            raise ValueError(f"Reward mismatch {e}")
    return round(value, 6)


def journal(arm, end):
    train = arm / "train"
    metrics, episodes = {}, defaultdict(list)
    for seg in lines(arm / "segments.jsonl"):
        if seg["event"] != "start" or not 128 <= seg["start_generation"] < end:
            continue
        # A resumed generation supersedes any unpublished tail.
        for v in list(metrics):
            if v > seg["start_generation"]:
                del metrics[v], episodes[v]
        for row in lines(train / seg["metrics"]):
            v = row["budget_update"]
            if v <= end:
                metrics[v] = row
        for e in lines(train / seg["episodes"]):
            v = e["version"] + 1
            if not e["replayed"] and v in metrics and seg["start_generation"] < v <= end:
                episodes[v].append(e)
    if sorted(metrics) != list(range(129, end + 1)):
        raise ValueError("Incomplete fork window")
    for v, m in metrics.items():
        fresh = episodes[v]
        if (m["sampled"]["games"] != len(fresh)
                or m["sampled"]["wins"] != sum(e["win"] for e in fresh)
                or m["policy_update"] != v - 2
                or m["anchor"]["beta"] != fading.beta(.3, v - 2)
                or (m["teacher"] is not None) != (v == 129)
                or (m["teacher"] and m["teacher"]["failures"])
                or m["nonfinite"] or m["temperature"] != .5):
            raise ValueError(f"Invalid metrics at {v}")
        if arm == branch.ARM:
            if (m["macro_entropy_bonus"] or m["combat_entropy_bonus"]
                    or any(g["entropy"] for g in m["anchor"]["gradients"].values())):
                raise ValueError("Entropy ablation mismatch")
            for e in fresh:
                if e["observed_steps"] > e["steps"]:
                    raise ValueError("Reward span exceeds episode")
    return metrics, episodes


def window(metrics, episodes, lo, hi):
    updates = [metrics[v] for v in range(lo, hi + 1)]
    games = [e for v in range(lo, hi + 1) for e in episodes[v]]
    returns = [episode_return(e) for e in games]
    wins = sum(e["win"] for e in games)
    a3 = sum(e["act"] == 3 for e in games)
    return dict(
        games=len(games), wins=wins, sampled_wr=wins / len(games),
        act3=a3, act3_conversion=wins / a3,
        mean_return=mean(returns), total_return=round(sum(returns), 6),
        reward_sums_verified=sum(e.get("observed_steps") == e["steps"] for e in games),
        step_limits=sum(e["step_limit"] for e in games),
        cumulative_kl={
            ref: {k: sum(m["panel"][-1][ref][k] for m in updates)
                  for k in ("combined", "combat", "macro")}
            for ref in ("start", "behavior")
        },
        cumulative_sampled_approx_kl=sum(m["approximate_kl"] for m in updates),
        v0_panel=updates[-1]["v0_panel"],
    )


def training(arm, end=256):
    m, e = journal(arm, end)
    return {f"{lo}-{hi}": window(m, e, lo, hi)
            for lo, hi in dict.fromkeys([(129, end), (129, 192), (193, 256), (225, 256)])
            if hi <= end}


def greedy(arm, version, policy):
    report = read(arm / f"eval-v{version}.json")
    if report["checkpoint"] != digest(arm / "train" / f"v{version}.pt"):
        raise ValueError("Stale evaluation")
    result = report["summary"][policy].copy()
    rows = [read(arm / f"paired-v{version}/block1-{policy}-{i:03}.json") for i in range(192)]
    wins = [r["won"] for r in rows]
    seeds = [r["seed"] for r in rows]
    elite = [sum(f[2] == "Elite" for f in r["fights"]) for r in rows]
    if (len(set(seeds)) != 192 or sum(wins) != result["wins"]
            or sum(elite) != result["Elite_seen"] or result["caps"]):
        raise ValueError("Inconsistent Block 1 evidence")
    result.update(runs_with_elite=sum(x > 0 for x in elite), elite_participation=mean(x > 0 for x in elite))
    return result, seeds, wins


def fixed_panel(points):
    """CPU BF16 reference for both policies on the identical multi-choice v0 panel."""
    import torch
    from schema15.packed_model import PackedSchema15Model
    from schema15.overlap_runner import SHAPES
    from schema15.fading_loss import divergence

    path = fading.ARM / "panel.pt"
    if digest(path) != branch.PANEL:
        raise ValueError("Panel identity changed")
    panel = torch.load(path, weights_only=False, map_location="cpu")
    public = panel.public
    if panel.temperature != .5 or not (public.legal.sum(1) >= 2).all():
        raise ValueError("Expected the original T=0.5 choice panel")
    model = PackedSchema15Model(SHAPES[1], bf16=True).eval()
    fork, result = {}, {}
    with torch.no_grad():
        for name, arm, v in points:
            path = arm / "train" / f"v{v}.pt"
            if digest(path) != read(path.with_suffix(".json"))["sha256"]:
                raise ValueError("Invalid panel checkpoint")
            state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            result[name] = {}
            for policy in ("raw", "ema"):
                model.actor.load_state_dict({k[6:]: x for k, x in state[policy].items()
                                             if k.startswith("actor.")}, strict=True)
                logits = model.policy(public).logits.float() / panel.temperature
                logs = logits.log_softmax(1)
                if not torch.equal(logs.isfinite(), public.legal):
                    raise ValueError("Panel mask drift")
                if name == "fork":
                    fork[policy] = logs
                h = -(logs.exp() * logs.masked_fill(~public.legal, 0)).sum(1)
                kl = divergence(logits, fork[policy])
                drift = divergence(logits, panel.start)
                result[name][policy] = {
                    domain: dict(choices=int(mask.sum()), entropy=float(h[mask].mean()),
                                 kl_from_fork=float(kl[mask].mean()), kl_from_v0=float(drift[mask].mean()))
                    for domain, mask in (("macro", public.macro), ("combat", ~public.macro))
                }
    return result


def compare():
    from schema15_eval_milestone import paired_stats

    report = dict(training={}, greedy={}, paired={}, treatment=read(branch.ARM / "treatment.json"))
    for name, arm in (("parent", fading.ARM), ("branch", branch.ARM)):
        report["training"][name] = training(arm)
    report["fixed_panel"] = fixed_panel([
        ("fork", fading.ARM, 128),
        *((f"{name}_{v}", arm, v) for name, arm in (("parent", fading.ARM), ("branch", branch.ARM))
          for v in (130, 192, 256)),
    ])
    expected = None
    for policy in ("raw", "ema"):
        wins = {}
        for name, arm, version in (("fork", fading.ARM, 128), ("parent", fading.ARM, 256),
                                   ("branch", branch.ARM, 256)):
            result, seeds, wins[name] = greedy(arm, version, policy)
            if expected is not None and seeds != expected:
                raise ValueError("Unpaired games")
            expected = seeds
            report["greedy"].setdefault(name, {})[policy] = result
        report["paired"][policy] = {key: paired_stats(wins["branch"], wins[key])
                                    for key in ("parent", "fork")}
    write_json(branch.ROOT / "comparison.json", report)
    return report


if __name__ == "__main__":
    compare()
