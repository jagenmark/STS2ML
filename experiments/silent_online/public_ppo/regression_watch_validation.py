"""Reproduce the locked RL-04 validation from committed counts. No run access."""

from collections import Counter
import json
from math import comb, isclose
from random import Random

import regression_watch as watch
from regression_watch_archive import COHORTS, QUARTER, SEEDS
from regression_watch_panels import archived


ARCHIVE = "regression-watch-archives.json"
REPORT = "regression-watch-validation.json"
OFFSETS = tuple(range(0, watch.WIDTH, QUARTER))
FAMILY = sum(len(c)-1 for _, _, c in COHORTS.values())
PATH_LENGTH = 19
METHODS = ("frozen", "simple")


def blocks(run, offset):
    """Align to the absolute update grid, never to the last available result."""
    if offset not in OFFSETS:
        raise ValueError("Unregistered offset")
    start, stop = run["start"], run["stop"]
    rows = run["quarters"]
    if [r[0] for r in rows] != list(range(start + (-start % QUARTER), stop-stop % QUARTER, QUARTER)):
        raise ValueError("Missing or repeated quarter")
    # Check every input, including rows that fall outside a complete block.
    watch.history(dict(stages=list(watch.STAGES),
                       history=[[i*watch.WIDTH, *r[1:]] for i, r in enumerate(rows)]))
    first = (offset - rows[0][0]) % watch.WIDTH // QUARTER
    full = []
    for i in range(first, len(rows)-3, 4):
        group = rows[i:i+4]
        full.append([group[0][0], *watch.totals(group)])
    return watch.history(dict(stages=list(watch.STAGES), history=full))


def simple(rows):
    """One-point threshold only. Suppress repeats until a disjoint recovery."""
    trace = []
    run = []
    locked = None
    due = 0
    for row in rows:
        if run and row[0] != run[-1][0] + watch.WIDTH:
            run, locked = [], None
        if row[1] < watch.MIN_GAMES:
            run, locked = [], None
            continue
        run.append(row)
        at = row[0] + watch.WIDTH
        if len(run) < watch.REFERENCE + watch.TEST or (locked and at < due):
            continue
        ref = locked or run[-watch.REFERENCE-watch.TEST:-watch.TEST]
        test = run[-watch.TEST:]
        stats = watch.compare(ref, test, watch.WIN)
        loss = -stats["delta"]
        if stats["score"] is None:
            event, locked = "insufficient_expected", None
        elif locked:
            if loss < .005 and not isclose(loss, .005, rel_tol=1e-12):
                event, locked = "recovered", None
            else:
                event = "ongoing"
        elif loss >= .01 or isclose(loss, .01, rel_tol=1e-12):
            event, locked = "alert", ref
        else:
            event = "clear"
        due = at + watch.TEST * watch.WIDTH
        trace.append(dict(at=at, event=event, test_start=test[0][0], **stats))
    return trace


def sign_test(lost, gained):
    n = lost + gained
    return sum(comb(n, k) for k in range(lost, n+1)) / 2**n


def classify(lost, gained):
    if lost <= gained:
        return "control"
    if (lost-gained)/SEEDS >= .01 and sign_test(lost, gained) <= .05/FAMILY:
        return "verified_decline"
    return "unresolved"


def label(pair):
    old, new, lost, gained = (pair[k] for k in ("before", "after", "lost", "gained"))
    n = pair["paired"]
    if (any(type(x) is not int or not 0 <= x <= SEEDS for x in (old, new, lost, gained, n))
            or old-lost != new-gained or old < lost or old+gained > n
            or n+len(pair["missing"]) != SEEDS):
        raise ValueError("Inconsistent paired counts")
    if n < SEEDS:
        # Keep incomplete comparisons out of the decision, even if both extremes agree.
        bounds = []
        for worst in (False, True):
            a, b = lost, gained
            for x, y in pair["missing"]:
                if (x is not None and y is not None) or any(
                        z is not None and type(z) is not bool for z in (x, y)):
                    raise ValueError("Invalid missing pair")
                x = worst if x is None else x
                y = not worst if y is None else y
                a += x and not y
                b += y and not x
            bounds.append(dict(delta_wins=b-a, label=classify(a, b)))
        return dict(label="incomplete", best_worst=bounds)
    return dict(label=classify(lost, gained), p_loss=sign_test(lost, gained))


def score(trace, a, b, method):
    """Attribute by end. Require all test data inside the pair for lead credit."""
    lag = watch.TEST * watch.WIDTH if method == "frozen" else 0
    event = "confirmed" if method == "frozen" else "alert"
    tests = [r for r in trace if a < r["at"] <= b and "score" in r]
    looks = [r for r in tests if r["score"] is not None]
    alerts = [r for r in looks if r["event"] == event]
    eligible = [r["at"] for r in alerts if r["test_start"]-lag >= a]
    return dict(tests=len(tests), looks=len(looks), alerts=[r["at"] for r in alerts],
                first_lead=b-eligible[0] if eligible else None)


def evaluate(rows, checkpoints):
    traces = {rule.name: watch.monitor(rows, rule)["trace"] for rule in watch.RULES}
    methods = dict(frozen=traces[watch.WIN.name], simple=simple(rows))
    by_period = []
    for a, b in zip(checkpoints, checkpoints[1:]):
        by_period.append({m: score(trace, a, b, m) for m, trace in methods.items()})
    expected = [min(r["before"][1], r["after"][1])*r["before"][0]/r["before"][1]
                for r in methods["frozen"] if "before" in r]
    return dict(start=rows[0][0], end=rows[-1][0]+watch.WIDTH, blocks=len(rows),
                totals=watch.totals(rows), max_expected_wins=max(expected, default=None),
                below_min_expected_wins=sum(x < watch.MIN_EXPECTED for x in expected),
                by_period=by_period,
                all_tests={m: sum("score" in r for r in t) for m, t in methods.items()},
                all_looks={m: sum(r.get("score") is not None for r in t) for m, t in methods.items()},
                all_alerts={m: [r["at"] for r in t if r["event"] in ("confirmed", "alert")]
                            for m, t in methods.items()},
                frozen_watches=[r["at"] for r in methods["frozen"] if r["event"] == "watch"],
                milestone_looks={k: sum(r.get("score") is not None for r in t)
                                 for k, t in traces.items() if k != watch.WIN.name},
                milestones={k: [r["at"] for r in t if r["event"] == "confirmed"]
                            for k, t in traces.items() if k != watch.WIN.name})


def dense_controls(rows, labels):
    for period in labels:
        if period["label"] != "control":
            continue
        run = []
        for r in rows:
            if period["start"] <= r[0] and r[0]+watch.WIDTH <= period["end"]:
                if r[1] < watch.MIN_GAMES:
                    if len(run) >= PATH_LENGTH:
                        yield run
                    run = []
                else:
                    run.append(r)
        if len(run) >= PATH_LENGTH:
            yield run


def injection(path):
    return [r if i < watch.REFERENCE else (*r[:6], max(0, r[6]-(r[1]+25)//50), r[7])
            for i, r in enumerate(path)]


def resample(controls, size, seed):
    pool = [run[i:i+size] for run in controls for i in range(len(run)-size+1)]
    if not pool:
        raise ValueError("No control starts")
    rng = Random(seed)
    scores = {m: dict(scored_control=0, any_control=0, scored_injected=0, by_512=0, by_1024=0)
              for m in METHODS}
    removed = games = 0
    for _ in range(watch.DRAWS):
        sample = []
        while len(sample) < PATH_LENGTH:
            sample.extend(rng.choice(pool))
        path = [(i*watch.WIDTH, *r[1:]) for i, r in enumerate(sample[:PATH_LENGTH])]
        changed = injection(path)
        removed += sum(a[6]-b[6] for a, b in zip(path, changed))
        games += sum(r[1] for r in path[watch.REFERENCE:])
        for injected, data in ((False, path), (True, changed)):
            traces = dict(frozen=watch.monitor(data, watch.WIN)["trace"], simple=simple(data))
            for m, trace in traces.items():
                key = "scored_injected" if injected else "scored_control"
                scores[m][key] += any(r.get("score") is not None for r in trace)
                times = [r["at"] for r in trace if r["event"] in ("confirmed", "alert")]
                if not injected:
                    scores[m]["any_control"] += bool(times)
                elif times:
                    delay = times[0] - watch.REFERENCE*watch.WIDTH
                    scores[m]["by_512"] += delay <= 512
                    scores[m]["by_1024"] += delay <= 1024
    return dict(seed=seed, size=size, starts=len(pool), draws=watch.DRAWS,
                actual_drop=removed/games, **scores)


def cohort(schema, run):
    start, stop, checkpoints = COHORTS[schema]
    if (run["start"], run["stop"], tuple(run["ema_versions"])) != (start, stop, checkpoints):
        raise ValueError("Unexpected validation cohort")
    grids = {str(offset): evaluate(blocks(run, offset), checkpoints) for offset in OFFSETS}
    labels = [dict(start=a, end=b, **label(p))
              for a, b, p in zip(checkpoints[:-1], checkpoints[1:], run["ema_pairs"], strict=True)]
    controls = list(dense_controls(blocks(run, 0), labels))
    return dict(periods=labels, grids=grids, control_lengths=list(map(len, controls)),
                paths=[resample(controls, size, schema*1000+size) for size in (2, 4)] if controls else [])


def aggregate(runs, offset):
    groups = {}
    for run in runs.values():
        grid = run["grids"][str(offset)]
        for m in METHODS:
            tests, looks, alerts = grid["all_tests"][m], grid["all_looks"][m], len(grid["all_alerts"][m])
            for p, period in zip(run["periods"], grid["by_period"], strict=True):
                counts = groups.setdefault(p["label"], {}).setdefault(m, Counter())
                rec = period[m]
                counts.update(tests=rec["tests"], looks=rec["looks"], alerts=len(rec["alerts"]),
                              periods=1, with_alert=int(bool(rec["alerts"])),
                              early=int((rec["first_lead"] or 0) > 0))
                tests -= rec["tests"]
                looks -= rec["looks"]
                alerts -= len(rec["alerts"])
            groups.setdefault("outside", {}).setdefault(m, Counter()).update(
                tests=tests, looks=looks, alerts=alerts)
    return groups


def gates(totals, runs):
    primary = totals["0"]
    controls = primary.get("control", {})
    paths = [p for run in runs.values() for p in run["paths"]]
    n = primary.get("verified_decline", {}).get("frozen", {}).get("periods", 0)
    eligible = bool(controls and controls["frozen"]["looks"])
    sampled = bool(paths) and all(p["frozen"]["scored_control"] for p in paths)
    # A missing denominator cannot pass a gate. Keep it distinct from a measured failure.
    return dict(eligible_controls=eligible,
                verified_decline=n > 0,
                no_possible_false_alarms=controls["frozen"]["alerts"] == 0 if eligible else None,
                fewer_than_simple=(controls["frozen"]["alerts"] < controls["simple"]["alerts"]
                                   if eligible else None),
                resampling=(all(p["frozen"]["any_control"] <= .1*p["draws"] for p in paths)
                            if sampled else None),
                early_on_all_grids=(all(t["verified_decline"]["frozen"]["early"] == n
                                        for t in totals.values()) if n else None))


def design_case():
    """Supplementary positive control. Never feed this back into validation."""
    rows = watch.history(archived(watch.ARCHIVE))
    a, _, b = watch.CONTROLS
    controls = [r for r in rows if a <= r[0] < b]
    if [r[0] for r in controls] != list(range(a, b, watch.WIDTH)):
        raise ValueError("Changed original calibration sample")
    grid = evaluate(rows, (a, b, rows[-1][0]+watch.WIDTH))
    return dict(source=watch.ARCHIVE, alerts=grid["all_alerts"], watches=grid["frozen_watches"],
                paths=[resample([controls], size, a+size) for size in (2, 4)])


def report():
    data = archived(ARCHIVE)
    if (data["stages"] != list(watch.STAGES) or data["width"] != QUARTER
            or set(data["runs"]) != set(map(str, COHORTS))):
        raise ValueError("Unexpected validation archive")
    runs = {s: cohort(int(s), r) for s, r in data["runs"].items()}
    totals = {str(offset): aggregate(runs, offset) for offset in OFFSETS}
    checks = gates(totals, runs)
    return dict(plan="2a23598", source=data["sha256"], family=FAMILY, primary_offset=0,
                checks=checks, recommend_read_only_trial=all(checks.values()),
                totals=totals, runs=runs, design_case_only=design_case())


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
