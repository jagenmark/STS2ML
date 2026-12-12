"""Cross-check moving PPO errors against returns in archived fixed-policy games."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from critic_stability import macro_archive, predict
from pipeline_state import ACT3_FIRST_BOSS_REWARD_UNITS, ACT_CLEAR_REWARD_UNITS, REWARD_WEIGHTS, STEP_LIMIT_PENALTY
from policy_pilot import MAIN, digest, read, validate, write


ARCHIVES = (17304, 18583, 19903, 20630)
RAW = (20096, 20224, 20352, 20480)


def remaining(item, receipt):
    """Undiscounted post-v17111 rewards still unpaid at a sampled macro decision."""
    s = item["state"]
    act, floor = item["act"], s["context"]["floor"]
    final = receipt["floors"]
    if (item["seed"] != receipt["seed"] or s["context"]["act"] != act or not 1 <= act <= receipt["act"] <= 3
            or sum(final) != receipt["floor"] or not 0 <= floor <= final[act-1]
            or receipt["status"] not in ("terminal", "step_limit") or s.get("in_combat")
            or receipt["win"] and (final[2] < 16 or receipt["status"] != "terminal")):
        raise ValueError("Invalid archive or receipt")
    floors = sum(final[act-1:]) - floor
    units = sum(ACT_CLEAR_REWARD_UNITS[act-1:receipt["act"]-1])
    paid = bool(s.get("act3_boss1_cleared"))
    if paid and (act != 3 or floor < 15 or final[2] < 16):
        raise ValueError("Unverified first boss reward")
    if final[2] >= 16 and not paid:
        units += ACT3_FIRST_BOSS_REWARD_UNITS
    total = np.dot(REWARD_WEIGHTS, [floors, units, int(receipt["win"]), 0])
    return float(total + STEP_LIMIT_PENALTY * (receipt["status"] == "step_limit"))


def errors(pred, actual):
    d = pred-actual
    return dict(n=len(d), predicted=float(pred.mean()), actual=float(actual.mean()), bias=float(d.mean()),
                mse=float((d**2).mean()), centered_mse=float(d.var()), variance=float(actual.var()))


def archive(version):
    from ppo_actor import evaluation_weights

    folder = MAIN.parent / f"ema-eval/v{version}"
    path = MAIN / f"v{version}.npz"
    rows, items, sha = macro_archive(version)
    if len(rows) != 256:
        raise ValueError("Unexpected archive size")
    games = read(folder / "receipts.json")
    validate(games, dict(first=0, seeds=192))
    receipts = {e["seed"]: e for e in games}
    choices = read(folder / "choices.json")
    for seed, game in receipts.items():
        opening = [c for c in choices[seed]["encounters"]
                   if c["act"] == 3 and c["room_type"] == "Boss" and c["floor"] == 15]
        if len(opening) > 1 or (game["floors"][2] >= 16) != bool(opening and not opening[0]["died"]):
            raise ValueError("First boss survival differs from progression")
    estimates = np.array([s["base_macro_value"] for s in items])
    live = np.array(predict(evaluation_weights(path, "ema"), rows)["values"])[:, 1]
    error = float(np.abs(estimates-live).max())
    if not error <= 1e-5:
        raise ValueError("Cannot reproduce EMA estimates")
    actual = np.array([remaining(item, receipts[item["seed"]]) for item in items])
    protocol = folder / "eval-protocol.json"
    epoch = read(protocol) if protocol.exists() else None
    if epoch and (epoch["checkpoint_sha256"] != digest(path) or epoch["weights"] != "ema"):
        raise ValueError("Wrong saved policy")
    result = dict(ema=errors(estimates, actual), seeds=len({r["seed"] for r in items}), max_error=error,
                  original_protocol=digest(protocol) if epoch else None, model=digest(path), states=sha,
                  outcomes=digest(folder / "receipts.json"), choices=digest(folder / "choices.json"))
    return result, rows, actual


def period(metrics):
    if (len(metrics) != 256 or any(m["version"] != metrics[0]["version"]+i or m["behavior_version"] != m["version"] - 1
                                 or m["gamma"] != 1 or m["gae_lambda"] != .95 for i, m in enumerate(metrics))):
        raise ValueError("Incompatible PPO period")
    sampled = [m for m in metrics if m.get("value_mse_before") is not None]
    if not sampled or any(m.get("value_mse_after") is None for m in sampled):
        raise ValueError("Missing diagnostics")
    diffs = []
    for i in range(0, 256, 64):
        window = metrics[i:i+64]
        even, odd = (mean(m["fresh_macro_value_minus_return"] for m in window if m["version"] % 2 == n)
                     for n in (0, 1))
        diffs.append(even-odd)
    return dict(start=metrics[0]["version"], mean_reward=mean(m["reward"] for m in metrics),
                value_mse_before=mean(m["value_mse_before"] for m in sampled),
                value_mse_after=mean(m["value_mse_after"] for m in sampled),
                diagnostics=len(sampled), odd_updates=sum(m["version"] % 2 for m in sampled),
                fresh_macro_bias_even_minus_odd_by_64=diffs)


def finishing_policy(metrics, fresh):
    """Split by the policy that finished each game. A game can span updates."""
    versions = {m["version"]: m["behavior_version"] for m in metrics}
    out = {k: dict(games=0, wins=0) for k in ("even", "odd")}
    for game in fresh:
        if game["version"] not in versions:
            continue
        if game.get("replayed"):
            raise ValueError("Require fresh games")
        key = "odd" if versions[game["version"]] % 2 else "even"
        out[key]["games"] += 1
        out[key]["wins"] += game["win"]
    return out


def study(checkpoints):
    import rollout  # noqa: F401  Configure the frozen public encoder.
    from frozen_win_audit import verify_weights
    from ppo_actor import evaluation_weights
    from win_trend import logs

    weights = verify_weights(checkpoints, RAW)
    results, rows, outcomes = {}, [], []
    for v in ARCHIVES:
        results[v], part, actual = archive(v)
        rows.extend(part)
        outcomes.extend(actual)
    fixed = {}
    for v in RAW:
        p = predict(evaluation_weights(checkpoints / f"v{v}.npz", "raw"), rows)
        fixed[v] = errors(np.array(p["values"])[:, 1], np.array(outcomes))
    metrics, episodes, audit = logs(MAIN, 17111, 21082)
    periods = []
    for i in range(len(metrics) % 256, len(metrics), 256):
        sample = metrics[i:i+256]
        periods.append(dict(**period(sample), finishing_policy=finishing_policy(sample, episodes)))
    return dict(archives=results, raw_weights=weights, raw_against_other_policies=fixed, periods=periods,
                logs=audit["sources"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("checkpoints", type=Path)
    args = cli.parse_args()
    if args.out.exists() or args.out.suffix != ".json" or args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a new private report file")
    result = study(args.checkpoints)
    write(args.out, result)
    for v, record in result["archives"].items():
        print(v, record["max_error"], record["ema"])
