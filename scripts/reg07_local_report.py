"""Predeclared REG-07 movement and critic gates for the repeated-rollout screen."""
import math


def measure(actor, start, end):
    import numpy as np
    from critic_update import on_probes

    def active(x):
        return x[0][:, 0], x[1]

    panels = on_probes(active(actor), active(start), {"trial": active(end)})
    result = {}
    for domain, panel in panels.items():
        row = panel["trial"]
        gap = panel["initial_policy"]["tv"]
        tv = row["vs_start"]["tv"]
        result[domain] = dict(n=row["vs_start"]["n"], gap=gap, tv=tv, kl=row["vs_start"]["kl"],
                              actor_kl=row["vs_actor"]["kl"], actor_tv=row["vs_actor"]["tv"],
                              retraced=(gap + tv - row["vs_actor"]["tv"]) / (2 * gap),
                              value_return=row["projection"] * panel["initial_rms"],
                              value_gap=panel["initial_rms"], value_rms=row["start_rms"])
    delta = end[0][128:, 1] - start[0][128:, 1]
    result["combat"]["continuation_rms"] = float(np.sqrt(np.mean(delta**2)))
    return result


def decide(results):
    from reg07_local import ARMS
    if set(results) not in (set(ARMS), set(ARMS) - {"ga4-3-beta"}):
        raise ValueError("Incomplete screen")
    base = results["control"]
    c = base["combat"]
    gates = {}
    for name, trial in results.items():
        a = trial["combat"]
        if (trial["steps"] * ARMS[name][0] != 48 or a["gap"] != c["gap"]
                or any(not math.isfinite(x) for k in ("combat", "macro") for x in trial[k].values())):
            raise ValueError("Invalid arm")
        if name == "control":
            continue
        gates[name] = dict(gap=c["gap"] >= .01, movement=a["tv"] >= .5*c["tv"],
                           reversal=a["retraced"] <= c["retraced"]-.10, kl=a["kl"] <= c["kl"],
                           value=abs(a["value_return"]) <= abs(c["value_return"])+.01,
                           stability=all(trial[d][m] <= 1.25*base[d][m]+.01 for d, m in
                                         (("combat", "value_rms"), ("macro", "value_rms"),
                                          ("combat", "continuation_rms"))))
    eligible = [k for k, g in gates.items() if not k.endswith("-beta") and all(g.values())]
    nominee = min(eligible, key=lambda k: (results[k]["combat"]["retraced"],
                                          -results[k]["combat"]["tv"]), default=None)
    return dict(gates=gates, private_candidate=nominee, main="1x", strength=None, throughput=None)


def verify_control(info, rows):
    if (info["start"]["steps"] != info["initial"]["steps"] + 48
            or info["reference"] != rows["control"]["end"] or not 0 <= info["max_error"] <= 1e-5):
        raise ValueError("Invalid 1x verification or input receipt")
    first, second = info["warm"], info["measured"]
    for stage in (first, second):
        if stage["anchors"] != 1568 or stage["successors"] != 0:
            raise ValueError("Unexpected local refresh")
    for field in ("old", "action", "advantage", "combat", "aux_target", "aux_mask",
                  "local_target", "local_continuation"):
        changed = first["hashes"][field] != second["hashes"][field]
        if changed != field.startswith("local_"):
            raise ValueError(f"Unexpected input change in {field}")


def verify(report):
    """Check the small receipt without importing Torch or opening any checkpoints."""
    import hashlib
    import json
    from reg07_local import ARMS, RECEIPT
    info, rows = report["info"], report["results"]
    if (info["receipt"] != RECEIPT or info["order"] !=
            "291125343f3236eebefdc8d424652863dd52c7c52ac2014c70d47226e9175d2b"):
        raise ValueError("Invalid input receipt")
    if info.get("source") == "interrupted-console-18583":
        # Only the five printed endpoints survived. This historical record
        # can reproduce the rejection, never certify a new trial or winner.
        raw = json.dumps(rows, sort_keys=True).encode()
        if (hashlib.sha256(raw).hexdigest() != "d3982f5de150188ce6c50095b9989e16789f4b3ad92c1cc071c24668396be1c2"
                or report["decision"]["private_candidate"] is not None):
            raise ValueError("Changed historical endpoints")
        initial_steps = 892032
    else:
        verify_control(info, rows)
        initial_steps = info["start"]["steps"]
    for name, row in rows.items():
        factor, lr = ARMS[name]
        power = factor if name.endswith("-beta") else 1
        if (row["factor"] != factor or row["lr"] != lr or row["decay"] != .999**factor
                or list(row["betas"]) != [.9**power, .999**power]
                or row["end"]["steps"] != initial_steps + row["steps"]
                or not math.isfinite(row["max_norm"]) or not 0 <= row["clips"] <= row["steps"]):
            raise ValueError(f"Unexpected optimizer settings in {name}")
        for domain in ("macro", "combat"):
            x, c = row[domain], rows["control"][domain]
            if (any(x[k] != c[k] for k in ("n", "gap", "value_gap")) or not 0 < x["n"] <= 128
                    or not 0 < x["gap"] <= 1 or not 0 <= x["tv"] <= 1
                    or not 0 <= x["actor_tv"] <= 1 or min(x["kl"], x["actor_kl"], x["value_rms"]) < 0
                    or not math.isclose(x["retraced"], (x["gap"]+x["tv"]-x["actor_tv"])/(2*x["gap"]))):
                raise ValueError(f"Inconsistent {domain} probes in {name}")
    if decide(rows) != report["decision"]:
        raise ValueError("Changed decision")
    return report["decision"]


def prior_rates():
    """Reconcile both historical behavior-label controls and explain the earlier decision."""
    import json
    from reg07_local import ART, digest
    from reg07_lr_screen import screen
    panels, summaries = {}, {}
    for version in (21292, 21503):
        rate = ART / f"reg07-lr-20261212/{version}.json"
        source = ART / f"schema13-pilots/run-trend-v205xx/paired-update-{version+1}.json"
        a, b = [json.loads(p.read_bytes()) for p in (rate, source)]
        panels[version] = a
        control = a["stats"]["control"]["steps"]
        if len(control) != 48 or any(a["info"][k] != b["info"][k] for k in
                                     ("version", "weights", "optimizer", "order", "ema_steps")):
            raise ValueError("Wrong historical control")
        error = max(abs(x[k]-y["behavior"][k]) for x, y in zip(control, b["updates"], strict=True)
                    for k in ("loss", "norm"))
        if not 0 <= error <= 1e-5:
            raise ValueError("Historical 1x drift")
        combat = {}
        for name in a["stats"]:
            x = a["measures"]["combat"][name]
            combat[name] = dict(tv=x["vs_start"]["tv"], kl=x["vs_start"]["kl"],
                                retraced=x["retraced"], value_return=x["return_value"])
        summaries[str(version)] = dict(rate=digest(rate), reference=digest(source),
                                       max_error=error, combat=combat)
    decision = json.loads((ART / "reg07-lr-20261212/decision.json").read_bytes())
    if screen(panels) != decision["eligible_for_private_test"]:
        raise ValueError("Historical gate mismatch")
    return dict(panels=summaries, decision=decision)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--prior", action="store_true", help="Also check the private REG-07 archives")
    mode.add_argument("--archive", type=Path, help="Add historical summaries and write a new JSON file")
    args = cli.parse_args()
    data = json.loads(args.receipt.read_bytes())
    print(json.dumps(verify(data), indent=2))
    if args.prior and prior_rates() != data["historical"]:
        raise ValueError("Prior records differ")
    if args.archive:
        data["historical"] = prior_rates()
        with args.archive.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(data, allow_nan=False, indent=2) + "\n")
