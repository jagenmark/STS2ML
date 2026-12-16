"""Rebuild the REG-07 screening decision from a verified learning pair."""

import argparse
import json
import math
from statistics import median


def summary(rows):
    def metric(key, *, absolute=False):
        values = [row[key] for row in rows]
        if not values or any(x is None or not math.isfinite(x) for x in values):
            return None
        return median(map(abs, values)) if absolute else median(values)

    scale = ("value_gap_rms", "value_step_rms", "value_remaining_rms", "value_return_rms")
    extra = {}
    if any(k in row for row in rows for k in scale):
        if not all(k in row for row in rows for k in scale):
            raise ValueError("Incomplete value diagnostics")
        extra = {key: metric(key) for key in scale}
    return dict(observations=len(rows), projection_abs=metric("value_projection", absolute=True),
                projection=metric("value_projection"), start_gap=metric("start_gap"),
                remaining=metric("remaining"), motion=metric("change"), retraced=metric("retraced"),
                actor_kl=metric("actor_kl_before"), learner_kl=metric("learner_kl"), **extra)


def screen(report, start, end):
    if report["phase"] != "acc4" or end - start != 8:
        raise ValueError("This rule applies only to the eight-update 4x pilot")
    out = dict(phase="acc4", plan_sha256=report["plan_sha256"], strength="unmeasured",
               decision="hold", speed_ratio=report["relative_speed"])
    for arm, factor in (("control", 1), ("candidate", 4)):
        data = report[arm]
        if data["factor"] != factor or data["decisions"] != 6 * 24576:
            raise ValueError("Arm or budget mismatch")
        out[arm] = dict(speed=data["decisions_per_second"], metrics_sha256=data["metrics_sha256"])
        for domain in ("combat", "macro"):
            obs = {v: data["movement"].get(str(v), {}).get(domain) for v in range(start+2, end)}
            out[arm][domain] = {
                name: summary([row for v, row in obs.items() if row and (parity is None or v % 2 == parity)])
                for name, parity in (("all", None), ("even", 0), ("odd", 1))}
    a, b = [out[arm]["combat"]["all"] for arm in ("control", "candidate")]
    if any(row["observations"] != 6 or row["projection_abs"] is None or row["motion"] is None
           for row in (a, b)) or a["projection_abs"] <= 0 or a["motion"] <= 0:
        return out
    out.update(projection_ratio=b["projection_abs"]/a["projection_abs"], motion_ratio=b["motion"]/a["motion"])
    out["checks"] = dict(projection=out["projection_ratio"] <= .75,
                         motion=out["motion_ratio"] >= .5, speed=out["speed_ratio"] >= .9)
    if all(out["checks"].values()):
        out["decision"] = "further_study"
    return out


if __name__ == "__main__":
    import learning_pair
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    args = cli.parse_args()
    spec, report = learning_pair.replay(args.name)
    print(json.dumps(screen(report, spec["start"], spec["start"] + spec["updates"]),
                     indent=2, allow_nan=False))
