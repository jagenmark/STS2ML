"""REG-06 offline analysis. Recheck private receipts or reproduce the paired intervals from public stages."""

from collections import Counter
import hashlib
import json
import sys

import numpy as np

if __package__:
    from . import reg06_campfire as trial
else:
    import reg06_campfire as trial


EVIDENCE = trial.ROOT / "docs/evidence/rest-swap-v21618.json"
DRAWS, SEED = 20_000, 17664
require = trial.require


def stages(rows):
    from win_trend import counts

    result = []
    for row in rows:
        milestones = list(counts(row))
        require(sorted(milestones, reverse=True) == milestones, "Inconsistent game stages")
        result.append(str(sum(milestones) - 1))
    return "".join(result)


def reach(s):
    return [sum(c >= str(level) for c in s) for level in range(6)]


def describe(rows):
    codes = stages(rows)
    choices = Counter()
    for row in rows:
        choices.update({k: n for k, n in row["choices"].items() if k.startswith("rest_")})
    n = sum(row["phases"].get("rest_site", 0) for row in rows)
    return dict(counts=reach(codes), cap_seeds=[row["seed"] for row in rows if row["status"] == "step_limit"],
                menus=n, actions=dict(choices), other_menu_steps=n - sum(choices.values()))


def effect(delta):
    """The bootstrap bins group whole games by their paired win difference."""
    n = len(delta)
    pos, neg = int((delta == 1).sum()), int((delta == -1).sum())
    rng = np.random.default_rng(SEED)
    sample = rng.multinomial(n, [pos/n, neg/n, (n-pos-neg)/n], size=DRAWS)
    return dict(gained=pos, lost=neg, delta=(pos-neg)/n,
                ci95=np.quantile((sample[:, 0] - sample[:, 1])/n, [.025, .975]).tolist())


def joint(primary, secondary):
    # Both arms are on the same seeds. Count joint difference vectors, then
    # keep the two columns together through each simulated seed resample.
    n = len(primary)
    vectors, freq = np.unique(np.column_stack((primary, secondary)), axis=0, return_counts=True)
    sample = np.random.default_rng(SEED).multinomial(n, freq/n, DRAWS) @ vectors / n
    avg, interaction = np.array([[.5, -.5], [-1., -1.]])
    centers = np.array([primary.mean(), secondary.mean()])
    return {key: dict(delta=float(centers @ coef), ci95=np.quantile(sample @ coef, [.025, .975]).tolist())
            for key, coef in (("average_A_menu", avg), ("interaction", interaction))}


def comparisons(base, swaps, n):
    require(set(swaps) in ({"start"}, set(trial.ARMS)), "Missing primary or unregistered direction")
    effects, paired = {}, {}
    for arm, hybrid in swaps.items():
        control = base[arm]
        require(len(control) == len(hybrid) == n and set(control + hybrid) <= set("012345"),
                "Malformed or incomplete paired stage vector")
        paired[arm] = np.array([int(h == "5") - int(c == "5") for c, h in zip(control, hybrid, strict=True)])
        effects[arm] = effect(paired[arm])
    if len(paired) == 2:
        effects.update(joint(paired["start"], paired["A"]))
    return effects


def by_stage(base, swaps):
    """Orient both comparisons toward A's menu, retaining the shared seed order."""
    require(set(base) == set(swaps) == {"start", "A"}, "Both directions required")
    n = len(base["start"])
    result, signs = {}, {}
    for arm in ("start", "A"):
        old, new = (base[arm], swaps[arm]) if arm == "start" else (swaps[arm], base[arm])
        require(n > 0 and len(old) == len(new) == n and set(old + new) <= set("012345"),
                "Bad stage vectors")
        pairs = Counter(zip(old, new, strict=True))
        result[arm] = {i: dict(gained=pairs[i, "5"], lost=pairs["5", i]) for i in "01234"}
        signs[arm] = [int(y == "5") - int(x == "5") for x, y in zip(old, new, strict=True)]
    joint_counts = Counter(zip(signs["start"], signs["A"], strict=True))
    result["shared"] = dict(both_gain=joint_counts[1, 1], both_lose=joint_counts[-1, -1],
                            opposite=joint_counts[-1, 1] + joint_counts[1, -1])
    return result


def checked_blocks(log, baseline, phase):
    jobs = trial.tasks(phase)
    digests = log["blocks"][phase]
    require(set(digests) == {trial.receipt(job).name for job in jobs}, "Incomplete block set")
    rows, audit = [], []
    began, ended = [], []
    for job in jobs:
        path = trial.receipt(job)
        require(trial.sha(path) == digests[path.name], "Private receipt changed")
        chunk = trial.read(path)
        trial.verify(job, chunk, baseline)
        require(trial.OPEN <= chunk["began"] < trial.LAST and chunk["began"] <= chunk["ended"] < trial.STOP + 2,
                "Block outside collection window")
        began.append(chunk["began"])
        ended.append(chunk["ended"])
        rows.extend(chunk["rows"])
        audit.extend(chunk["audit"])
    receipt_hash = hashlib.sha256(trial.canonical(digests).encode("ascii")).hexdigest()
    return rows, audit, dict(sha256=receipt_hash, games=len(rows), began=min(began), ended=max(ended))


def private_report():
    trial.configure_env()
    pins, baseline = trial.controls()
    published = trial.read(trial.PROOF)["panels"]
    log = trial.read(trial.OUT / "finish.json")
    require(log["pins"] == pins and log["plan"] == trial.PREREG and log["script"] == trial.sha(trial.SCRIPT)
            and log["workers"] == trial.WORKERS and log["minimum_free_gib"] >= 23.3
            and trial.OPEN <= trial.datetime.fromisoformat(log["started"]).timestamp()
            < trial.datetime.fromisoformat(log["finished"]).timestamp() < trial.STOP + 90, "Changed protocol")
    require(log["complete"] in [["identity", "start"], ["identity", "start", "A"]], "No full primary")
    controls = {arm: stages(rows) for arm, rows in baseline.items()}
    for arm in trial.ARMS:
        require(controls[arm] == published[arm]["stages"], "Different published control outcomes")
    identity, audits, gate = checked_blocks(log, baseline, "identity")
    gate.update(menus=sum(item.get("menus", 0) for item in audits), blocks=list(trial.CHECKS))
    require(gate["games"] == 192 and gate["menus"] == sum(r["phases"].get("rest_site", 0) for r in identity),
            "Incomplete control gate")
    last = gate["ended"]
    crosses, metadata = {}, {}
    for arm in log["complete"][1:]:
        rows, audit, info = checked_blocks(log, baseline, arm)
        require(info["began"] >= last and len(rows) == trial.N, "Out-of-order or incomplete crossover")
        last = info["ended"]
        totals = Counter()
        for item in audit:
            totals.update(item)
        stats = describe(rows)
        require(stats["menus"] == totals["menus"], "Missing donor scores")
        crosses[arm] = stages(rows)
        metadata[arm] = dict(info, **stats, changed_seeds=sum(a.get("changes", 0) > 0 for a in audit),
                             changes=totals["changes"], transitions={k: v for k, v in totals.items() if ">" in k})
    return dict(experiment="REG-06", first=trial.FIRST, seeds=trial.N, resamples=DRAWS, rng_seed=SEED,
                inputs=pins, collection={k: log[k] for k in ("started", "finished", "minimum_free_gib",
                                                              "peak_log_bytes", "log_limit_gib",
                                                              "workers", "plan", "script")},
                identity=gate, controls={arm: describe(rows) for arm, rows in baseline.items()},
                hybrid=metadata, hybrid_stages=crosses, effects=comparisons(controls, crosses, trial.N))


def reproduce(summary):
    """Use only the two tracked evidence files and NumPy."""
    require(trial.sha(trial.PROOF) == trial.PUBLISHED, "Control publication changed")
    source = trial.read(trial.PROOF)["panels"]
    controls = {arm: source[arm]["stages"] for arm in trial.ARMS}
    require((summary["experiment"], summary["first"], summary["seeds"], summary["resamples"], summary["rng_seed"])
            == ("REG-06", trial.FIRST, trial.N, DRAWS, SEED), "Unregistered panel")
    swaps = summary["hybrid_stages"]
    for arm in trial.ARMS:
        require(reach(controls[arm]) == summary["controls"][arm]["counts"], "Incorrect reference counts")
    for arm, codes in swaps.items():
        stats = summary["hybrid"][arm]
        require(reach(codes) == stats["counts"] and sum(stats["transitions"].values()) == stats["changes"]
                and 0 <= stats["changed_seeds"] <= stats["changes"] <= stats["menus"], "Incorrect hybrid counts")
    computed = comparisons(controls, swaps, trial.N)
    require(computed == summary["effects"], "Published intervals differ")
    return computed


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        data = private_report()
        reproduce(data)
        with EVIDENCE.open("x", encoding="utf-8", newline="\n") as dest:
            json.dump(data, dest, indent=2, allow_nan=False)
            dest.write("\n")
    elif sys.argv[1:] == ["--private"]:
        data = private_report()
        require(data == trial.read(EVIDENCE), "Private and published summaries differ")
    elif sys.argv[1:] == ["--stages"]:
        data = trial.read(EVIDENCE)
        reproduce(data)
        panels = trial.read(trial.PROOF)["panels"]
        print(json.dumps(by_stage({k: panels[k]["stages"] for k in trial.ARMS}, data["hybrid_stages"]), indent=2))
        sys.exit(0)
    elif not sys.argv[1:]:
        data = trial.read(EVIDENCE)
    else:
        sys.exit("Use no arguments for intervals, --stages for paired losses, --private for receipts or --write for a new file")
    print(json.dumps(reproduce(data), indent=2))
