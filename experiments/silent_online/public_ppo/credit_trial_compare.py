"""Compare REG-03 labels on a fixture, one capture or the four pinned REG-02 panels."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from aux_coverage import load_panel, reconstruct
from credit_trial import BASE_LAMBDA, COLUMNS, calculate, completed_returns
from critic_signal import policy_signal
from critic_targets import SEED, TRAIN_SEEDS, WIDTH, mse, paired_errors, targets
from schema10_credit import split_advantages

DEVELOPMENT = (21119, 21160)
RESERVED = (21292, 21503)
TRACE_LAMBDA = .99
BLEND_WEIGHT = .25
MAX_VARIANCE_RATIO = 1.25


def example():
    """Two lanes, two blocks. Game A finishes late and B stays open."""
    seed = np.array([list("AAAAAABB"), list("CCCDDDDD")])
    steps = np.array([[1, 2, 3, 4, 5, 6, 1, 2], [1, 2, 3, 1, 2, 3, 4, 5]])
    done = np.array([[0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 0, 0, 1]], bool)
    combat = np.array([[0, 1, 0, 0, 0, 1, 0, 1], [0, 1, 1, 0, 1, 1, 0, 0]], bool)
    reward = .02 * np.array([[1, 0, 0, 0, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0, 1, 0]])
    actual = .02 * np.array([[2, 1, 1, 1, 1, 0, 3, 3], [1, 0, 0, 2, 1, 1, 1, 0]])
    value = np.arange(1, 17).reshape(2, 8) * .1
    macro = np.where(combat, value * .5, value)

    def successor(x, last):
        return np.column_stack((x[:, 1:], [last, 0])) * ~done

    current = np.stack((np.column_stack((value, [2., 0.])),
                        np.column_stack((macro, [1., 0.])), np.full((2, 9), -.5)), axis=-1)
    current[..., :2] *= .8
    return dict(seed=seed, episode_step=steps, reward=reward, actual=actual, done=done,
                combat=combat, cut=done | (np.arange(8) % 4 == 3), step_limit=np.zeros_like(done),
                value=value, next_v=successor(value, 2.), macro_v=macro, next_macro_v=successor(macro, 1.),
                next_combat=successor(combat, True).astype(bool), current=current,
                action=steps % 2, logp=np.full(done.shape, -.6), multi=np.ones_like(done))


def prepare(panel, width):
    """For the fresh-only fixture and AUX-01 captures, recover original row eligibility."""
    if (("origin" in panel and np.any(panel["origin"] != "fresh"))
            or ("interrupted" in panel and panel["interrupted"].any())):
        raise ValueError("The capture comparison requires uninterrupted fresh lanes")
    masks, _ = reconstruct(panel, width=width, followup=width)
    return dict(panel, origin=np.full(panel["done"].shape, "fresh"), interrupted=np.zeros_like(panel["done"]),
                direct=masks["direct"][..., 2], delayed=masks["added"][..., 2], act=masks["act"])


def load_capture(folder, version):
    # AUX-01 verifies the manifest, capture receipt and archive against tracked hashes.
    panel, digest = load_panel(folder, version)
    cfg = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (cfg["train_seed"] != TRAIN_SEEDS[version] or cfg["gae_lambda"] != BASE_LAMBDA
            or cfg["policy_options"] != dict(commit_smith=True) or cfg["act_list"] != "seeded"):
        raise ValueError("Unexpected REG-03 baseline")
    with np.load(folder / "shadow.npz", allow_pickle=False) as archive:
        for field in ("value", "next_v", "macro_v", "next_macro_v", "action", "logp", "current", "multi"):
            panel[field] = archive[field]
    return panel, digest


def audit_seeds(panels):
    """Include every start, even in a tail that cannot contribute a label."""
    seeds = {v: set(d["seed"].ravel().tolist()) for v, d in panels.items()}
    shared = {}
    for a, b in combinations((*DEVELOPMENT, *RESERVED), 2):
        n = len(seeds[a] & seeds[b])
        if n and b in RESERVED:
            raise ValueError(f"Reserved games shared by v{a} and v{b}")
        shared[f"{a}-{b}"] = n
    for v, games in seeds.items():
        pattern = re.compile(rf"PPO13_{TRAIN_SEEDS[v]}_TRAIN_[0-9]{{7}}")
        if len(games) != int((panels[v]["episode_step"] == 1).sum()) or not all(map(pattern.fullmatch, games)):
            raise ValueError(f"Unexpected or repeated game seeds in v{v}")
    return dict(shared=shared, distinct=len(set.union(*seeds.values())))


def _check_control(d, width, base):
    actor = [np.column_stack((d[key], d[nxt][:, -1]))
             for key, nxt in (("value", "next_v"), ("macro_v", "next_macro_v"))]
    ref = targets(*actor, d, width)
    for name in ("adv", "target", "continuation"):
        np.testing.assert_array_equal(base[name], ref[name])
    np.testing.assert_array_equal(base["policy"]["advantage"], ref["standardized"])
    np.testing.assert_array_equal(base["policy"]["old"], d["logp"])
    np.testing.assert_array_equal(base["policy"]["action"], d["action"])


def _check_trace(d, width, trace, macro_lambda):
    # Each call sees one original block and its stored successor predictions.
    # No later rewards, masks, returns or refreshed values are accessible.
    columns = [d[k].reshape(-1, width) for k in COLUMNS]
    for row, expected in enumerate(trace["adv"].reshape(-1, width)):
        isolated, _ = split_advantages(*(x[row] for x in columns), gamma=1., lam=macro_lambda)
        macro = ~d["combat"].reshape(-1, width)[row]
        np.testing.assert_array_equal(expected[macro], isolated[macro])
    np.testing.assert_array_equal(trace["target"], d["value"].astype(np.float32) + trace["adv"])


def _distance(before, after):
    return dict(rows=before.size, changed=int(np.count_nonzero(before != after)),
                rms=mse(after - before)**.5 if before.size else None)


def compare(panel, width, *, macro_lambda, outcome_mix):
    d = prepare(panel, width)
    inputs = {k: d[k] for k in (*COLUMNS, "origin", "seed", "episode_step", "action", "logp",
                                "step_limit", "interrupted")}
    base = calculate(inputs, width=width)
    _check_control(inputs, width, base)
    current = calculate(dict(inputs, current=d["current"]), width=width, refresh=True)
    trace = calculate(inputs, width=width, macro_lambda=macro_lambda)
    _check_trace(inputs, width, trace, macro_lambda)
    blend = calculate(dict(inputs, direct=d["direct"], delayed=d["delayed"]), width=width, outcome_mix=outcome_mix)
    combat = d["combat"]
    macro = ~combat
    for candidate in (current, trace, blend):
        for key, original in base["policy"].items():
            np.testing.assert_array_equal(candidate["policy"][key], original)
    for candidate in (trace, blend):
        np.testing.assert_array_equal(candidate["target"][combat], base["target"][combat])
        np.testing.assert_array_equal(candidate["continuation"], base["continuation"])

    actual, end = completed_returns(d)
    closed = end >= 0
    np.testing.assert_allclose(actual[closed], d["actual"][closed], atol=1e-6, rtol=0)
    eligible = closed & macro
    direct = eligible & d["direct"]
    delayed = eligible & d["delayed"]
    source = np.arange(macro.shape[1]) // width
    np.testing.assert_array_equal(d["direct"], end // width == source)
    np.testing.assert_array_equal(eligible & ~direct, macro & (end // width > source))
    np.testing.assert_array_equal(blend["target"][~direct], base["target"][~direct])
    late = blend["delayed"]
    if outcome_mix:
        lanes, steps = np.nonzero(delayed)
        np.testing.assert_array_equal(late["lane"], lanes)
        np.testing.assert_array_equal(late["step"], steps)
        np.testing.assert_array_equal(late["block"], end[delayed] // width)
    late_values = base["target"][delayed] if late is None else late["target"]
    # The outcome arm would be graded on its own labels. Report displacement
    # and coverage only, keeping delayed examples separate from inline ones.
    coverage = dict(macro=int(macro.sum()), direct=int(direct.sum()), delayed=int(delayed.sum()),
                    unknown=int((macro & ~(direct | delayed)).sum()), unfinished=int((macro & ~closed).sum()))
    result = dict(control_exact=True, fixed_policy=True, isolated_blocks=macro.size // width,
                  coverage=coverage,
                  refresh={name: _distance(base[key][take], current[key][take])
                           for name, key, take in (("combat", "target", combat), ("macro", "target", macro),
                                                   ("continuation", "continuation", combat))},
                  blend=dict(weight=outcome_mix,
                             inline=_distance(base["target"][direct], blend["target"][direct]),
                             backfill=_distance(base["target"][delayed], late_values)))

    alt = trace.get("trace_advantage", trace["policy"]["advantage"])
    choices = macro & d["multi"]
    signal = None
    if choices.any():
        signal = policy_signal(d["logp"][choices], d["current"][:, :-1, 2][choices],
                               dict(behavior=base["policy"]["advantage"][choices], trace=alt[choices]))
    comparisons = {}
    for key, take in (("all", eligible), ("act1_choices", eligible & choices & (d["act"] == 1)),
                      ("without_direct_label", eligible & ~direct)):
        if not take.any():
            comparisons[key] = None
            continue
        old, new = base["target"][take], trace["target"][take]
        variance = float(np.var(base["adv"][take], dtype=float))
        trace_variance = float(np.var(trace["adv"][take], dtype=float))
        comparisons[key] = dict(
            **_distance(old, new),
            control_raw_variance=variance, trace_raw_variance=trace_variance,
            raw_variance_ratio=trace_variance / variance if variance else None,
            control_mse=mse(old - actual[take]), trace_mse=mse(new - actual[take]),
            paired=paired_errors(d["seed"][take], old, new, actual[take]))
    result["trace"] = dict(macro_lambda=macro_lambda, combat_lambda=BASE_LAMBDA,
                           hypothetical_policy=signal, completed_macro=comparisons)
    return result


def screen(comparisons):
    """Apply the registered rule to one reserved panel. Never pool directions."""
    primary = comparisons["without_direct_label"]
    act1 = comparisons["act1_choices"]
    if any(not x or x["paired"]["bootstrap95"] is None or x["raw_variance_ratio"] is None
           for x in (primary, act1)):
        return dict(status="inconclusive")
    checks = dict(error=primary["paired"]["bootstrap95"][1] < 0,
                  variance=primary["raw_variance_ratio"] <= MAX_VARIANCE_RATIO,
                  act1=act1["trace_mse"] <= act1["control_mse"])
    return dict(status="pass" if all(checks.values()) else "fail", checks=checks)


def archive_report(root):
    captures = {v: load_capture(root / f"targets-{v}", v) for v in (*DEVELOPMENT, *RESERVED)}
    audit = audit_seeds({v: panel for v, (panel, _) in captures.items()})
    reports, screens = {}, {}
    for v, (panel, digest) in captures.items():
        result = compare(panel, WIDTH, macro_lambda=TRACE_LAMBDA, outcome_mix=BLEND_WEIGHT)
        shift = (panel["current"][:, :-1, 0] - panel["value"])[~panel["combat"]]
        reports[str(v)] = dict(role="reserved" if v in RESERVED else "development",
                               arrays=digest, train_seed=TRAIN_SEEDS[v], steps=panel["done"].size,
                               starts=int((panel["episode_step"] == 1).sum()), completed=int(panel["done"].sum()),
                               current_minus_behavior_macro_value=float(shift.mean()), **result)
        if v in RESERVED:
            screens[str(v)] = screen(result["trace"]["completed_macro"])
    passed = all(x["status"] == "pass" for x in screens.values())
    return dict(experiment="REG-03", width=WIDTH, bootstrap_seed=SEED, bootstrap_draws=10_000,
                max_raw_variance_ratio=MAX_VARIANCE_RATIO, seeds=audit, panels=reports, screens=screens,
                decision="propose_frozen_optimizer_comparison" if passed else "keep_control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--capture", type=Path, help="Directory containing a pinned shadow.npz and receipts")
    source.add_argument("--archive-root", type=Path, help="Parent of the four pinned targets-<version> folders")
    parser.add_argument("--version", type=int, choices=(*DEVELOPMENT, *RESERVED))
    parser.add_argument("--macro-lambda", type=float, default=TRACE_LAMBDA)
    parser.add_argument("--outcome-mix", type=float, default=BLEND_WEIGHT)
    args = parser.parse_args()
    if (args.capture is None) != (args.version is None):
        parser.error("Supply --capture and --version together")
    if args.archive_root:
        if args.macro_lambda != TRACE_LAMBDA or args.outcome_mix != BLEND_WEIGHT:
            parser.error("The archive screen uses fixed settings")
        print(json.dumps(archive_report(args.archive_root), indent=2, allow_nan=False))
        return
    if args.demo:
        panel, digest, width = example(), None, 4
    else:
        panel, digest = load_capture(args.capture, args.version)
        width = WIDTH
    report = compare(panel, width, macro_lambda=args.macro_lambda, outcome_mix=args.outcome_mix)
    print(json.dumps(dict(experiment="REG-03", demo=args.demo, behavior=args.version, arrays=digest, width=width,
                          **report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
