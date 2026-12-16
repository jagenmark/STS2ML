"""Read the verified private REG-08 pair and apply the predeclared screen."""
import argparse
import json
import math
from statistics import median


def summarize(rows):
    if not rows:
        raise ValueError("Missing REG-08 observations")
    def med(key, absolute=False):
        values = [r[key] for r in rows]
        if any(x is None or not math.isfinite(x) for x in values):
            raise ValueError(f"Invalid REG-08 observation: {key}")
        return median(map(abs, values)) if absolute else median(values)
    result = dict(n=len(rows), value_return_abs=med("value_return_rms", True),
                  value_return=med("value_return_rms"), value_gap=med("value_gap_rms"),
                  value_remaining=med("value_remaining_rms"), motion=med("change"),
                  policy_gap=med("start_gap"), policy_remaining=med("remaining"),
                  retraced=med("retraced"), learner_kl=med("learner_kl"))
    if "continuation_gap_rms" in rows[0]:
        result.update(continuation_gap=med("continuation_gap_rms"),
                      continuation_remaining=med("continuation_remaining_rms"))
    return result


def screen(report, start):
    phase = report["phase"]
    if phase not in ("local", "full"):
        raise ValueError("Expected REG-08 pair")
    result = dict(phase=phase, plan_sha256=report["plan_sha256"], strength="unmeasured")
    for arm, mode in (("control", "behavior"), ("candidate", phase)):
        data = report[arm]
        refresh = data["refresh"]
        speed = data["decisions_per_second"]
        if (data["mode"] != mode or data["decisions"] != 6 * 24576 or len(refresh) != 8
                or any(r["mode"] != mode for r in refresh) or not math.isfinite(speed) or speed <= 0):
            raise ValueError("Invalid arm, budget or speed")
        out = result[arm] = dict(speed=speed, metrics_sha256=data["metrics_sha256"],
                                 gradient_norm_max=data["gradient_norm_max"])
        if arm == "candidate":
            out.update(anchor_fraction=sum(r["anchors"] for r in refresh[2:]) / data["decisions"],
                       refresh_seconds=median(r["seconds"] for r in refresh[2:]))
        for domain in ("combat", "macro"):
            rows = {v: data["movement"][str(v)][domain] for v in range(start+2, start+8)}
            out[domain] = {label: summarize([r for v, r in rows.items() if parity is None or v % 2 == parity])
                           for label, parity in (("all", None), ("even", 0), ("odd", 1))}
    a, b = [result[k]["combat"]["all"] for k in ("control", "candidate")]
    if a["value_return_abs"] <= 0 or a["motion"] <= 0:
        raise ValueError("Undefined baseline")
    ratios = dict(reversal=b["value_return_abs"]/a["value_return_abs"],
                  motion=b["motion"]/a["motion"], speed=result["candidate"]["speed"]/result["control"]["speed"])
    result["ratios"] = ratios
    result["checks"] = dict(reversal=ratios["reversal"] <= .75, motion=ratios["motion"] >= .5,
                            speed=ratios["speed"] >= .9)
    result["decision"] = "further_study" if all(result["checks"].values()) else "hold"
    return result


if __name__ == "__main__":
    from reg08 import pair
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    spec, report = pair.replay(parser.parse_args().name)
    print(json.dumps(screen(report, spec["start"]), indent=2, allow_nan=False))
