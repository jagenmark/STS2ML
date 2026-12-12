"""Compare REG-03 labels on a tiny fixture or one verified REG-02 shadow capture."""

import argparse
import json
from pathlib import Path

import numpy as np

from aux_coverage import load_panel, reconstruct
from credit_trial import BASE_LAMBDA, calculate, completed_returns
from critic_signal import policy_signal
from critic_targets import WIDTH, mse, paired_errors, targets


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
    with np.load(folder / "shadow.npz", allow_pickle=False) as archive:
        for field in ("value", "next_v", "macro_v", "next_macro_v", "action", "logp", "current", "multi"):
            panel[field] = archive[field]
    return panel, digest


def _check_control(d, width, base):
    actor = [np.column_stack((d[key], d[nxt][:, -1]))
             for key, nxt in (("value", "next_v"), ("macro_v", "next_macro_v"))]
    ref = targets(*actor, d, width)
    for name in ("adv", "target", "continuation"):
        np.testing.assert_array_equal(base[name], ref[name])
    np.testing.assert_array_equal(base["policy"]["advantage"], ref["standardized"])


def _distance(before, after):
    return dict(rows=before.size, changed=int(np.count_nonzero(before != after)),
                rms=mse(after - before)**.5 if before.size else None)


def compare(panel, width, *, macro_lambda, outcome_mix):
    d = prepare(panel, width)
    base = calculate(d, width=width)
    _check_control(d, width, base)
    current = calculate(d, width=width, refresh=True)
    trace = calculate(d, width=width, macro_lambda=macro_lambda)
    blend = calculate(d, width=width, outcome_mix=outcome_mix)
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
    late = blend["delayed"]
    late_values = base["target"][delayed] if late is None else late["target"]
    # The outcome arm would be graded on its own labels. Report displacement
    # and coverage only, keeping delayed examples separate from inline ones.
    coverage = dict(macro=int(macro.sum()), direct=int(direct.sum()), delayed=int(delayed.sum()),
                    unknown=int((macro & ~(direct | delayed)).sum()), unfinished=int((macro & ~closed).sum()))
    result = dict(control_exact=True, fixed_policy=True, coverage=coverage,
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
        comparisons[key] = dict(
            **_distance(old, new),
            raw_variance_ratio=float(np.var(trace["adv"][take], dtype=float)) / variance if variance else None,
            control_mse=mse(old - actual[take]), trace_mse=mse(new - actual[take]),
            paired=paired_errors(d["seed"][take], old, new, actual[take]))
    result["trace"] = dict(macro_lambda=macro_lambda, combat_lambda=BASE_LAMBDA,
                           hypothetical_policy=signal, completed_macro=comparisons)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--capture", type=Path, help="Directory containing a pinned shadow.npz and receipts")
    parser.add_argument("--version", type=int, choices=(21119, 21160, 21292, 21503))
    parser.add_argument("--macro-lambda", type=float, default=.99)
    parser.add_argument("--outcome-mix", type=float, default=.25)
    args = parser.parse_args()
    if (args.capture is None) != (args.version is None):
        parser.error("Supply --capture and --version together")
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
