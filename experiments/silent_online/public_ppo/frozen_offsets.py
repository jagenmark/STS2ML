"""Read-only Schema 13 CPU diagnostic. Print a JSON receipt to stdout."""
import json
import math
from collections import Counter

import numpy as np

from check_policy_options import frozen
from audit_schema13 import CACHE_SHA, MAIN, encode, logged_choices
from numeric import SCHEMA, infer_np
from policy_options import ACTIVE
from policy_pilot import digest
from ppo_actor import evaluation_weights
from schema13_native import library


def large_menus(folder, receipts):
    """Keep only changes robust to the rounded probability intervals."""
    counts = {}
    for receipt in receipts:
        route = json.loads((folder / "routes" / (receipt["seed"] + ".json")).read_bytes())
        for act in route["acts"].values():
            for visit in act["visits"]:
                for step in visit.get("steps", []):
                    menu = route["menus"][step["menu"]]
                    n = len(menu["options"])
                    if menu["phase"] != "card_select" or n < 64:
                        continue
                    p = np.asarray(step["p"])
                    delta = 5.01e-8 + p * 1e-5
                    lo, hi = np.maximum(0, p-delta), p+delta
                    first = p.argmax()
                    factors = np.exp(.015 * np.arange(n))
                    count = step.get("count", 1)
                    c = counts.setdefault(menu["purpose"], Counter())
                    c["menus"] += count
                    if (hi >= lo[first]).sum() == 1 and (lo*factors).max() > hi[first]*factors[first]:
                        c["changed"] += count
                    elif (hi >= lo[first]).sum() != 1 or (hi*factors >= lo[first]*factors[first]).sum() != 1:
                        c["uncertain"] += count
    return counts


def probability(z):
    p = np.exp(z - z.max())
    return p / p.sum()


def probe(weights, samples):
    totals = {}
    for start in range(0, len(samples), 4):
        batch = samples[start:start + 4]
        scores = infer_np(weights, [row for row, _ in batch])
        for (row, kinds), scores_i in zip(batch, scores, strict=True):
            z = scores_i[:len(kinds)].astype(float)
            position = np.array([-0.015 * j for j in range(len(kinds))], np.float32)
            offsets = row[2].astype(float) - position
            baseline = probability(z)
            first = z.argmax()
            for name, shift in [(str(t), (t-1)*offsets) for t in (1, .75, .5, .25, 0)] + [
                    ("position_only_removed", -position)]:
                adjusted = z + shift
                p = probability(adjusted)
                choice = adjusted.argmax()
                c = totals.setdefault(name, Counter())
                c["changed"] += int(first != choice)
                c["new_end_turn"] += int(first != choice and kinds[choice] == "end_turn")
                c["tv"] += float(abs(p-baseline).sum()/2)
                for action in ("end_turn", "use_potion"):
                    c[action] += float(p[kinds == action].sum())
                if name == "0" and start == 0:
                    direct = infer_np(weights, [(row[0], row[1], position)])[0, :len(kinds)]
                    np.testing.assert_allclose(p, probability(direct.astype(float)), atol=2e-6)
    return {name: {k: v if k in ("changed", "new_end_turn") else v/len(samples)
                   for k, v in counts.items()} for name, counts in totals.items()}


def main():
    if SCHEMA != 13 or ACTIVE != {"commit_smith": True} or not library():
        raise ValueError("Use the native Schema 13 CPU environment with binding Smith only")
    samples = [(encode(s, a), np.array([x.kind for x in a])) for s, a in frozen()
               if s["decision"] == "combat_play" and len(a) > 1]
    result = dict(fixture=CACHE_SHA, menus=len(samples), policies={})
    for version in (20630, 21161, 21247, 21248):
        path = MAIN / f"train/v{version}.npz"
        result["policies"][version] = dict(sha256=digest(path), **{
            mode: probe(evaluation_weights(path, mode), samples) for mode in ("raw", "ema")})
    folder = MAIN / "ema-eval/v20630"
    receipts = json.loads((folder / "receipts.json").read_bytes())
    result["position_v20630"] = logged_choices(folder, receipts)
    result["large_by_purpose"] = large_menus(folder, receipts)
    totals = result["position_v20630"]["by_phase"]["card_select"]
    for field in ("menus", "changed"):
        expected = totals.get("large" if field == "menus" else "large_flips", 0)
        if sum(x[field] for x in result["large_by_purpose"].values()) != expected:
            raise ValueError("Inconsistent large-menu totals")
    result["panel_runs"] = len(receipts)
    result["ema_design"] = [
        dict(half_life_decisions=h, decay_per_generation=math.exp2(-24576/h))
        for h in (2_000_000, 8_000_000, 32_000_000)]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
