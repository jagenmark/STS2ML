"""Offline PIMC-05. Read only saved choices or normalized panels, never game state."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

METRICS = ("seen", "start_hp", "died", "hp_loss", "potions")


def choices(path, limit):
    """Stop at a seed boundary in the indented EMA export."""
    if limit is None:
        return json.loads(path.read_bytes())
    lines = []
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith('  "'):
                if count == limit:
                    return json.loads("".join(lines).rstrip().removesuffix(",") + "}")
                count += 1
            lines.append(line)
    return json.loads("".join(lines))


def position(row):
    return tuple(row.get(k) for k in ("act", "floor", "room_type"))


def natural(trace):
    fights = trace["encounters"]
    rooms = Counter(map(position, fights))
    actions = trace.get("potions")
    used = Counter()
    complete = isinstance(actions, list)
    for action in actions or []:
        if action.get("kind") == "used" and action.get("combat") is not False:
            key = position(action)
            if action.get("combat") is not True or None in key or key not in rooms:
                complete = False
            used[key] += 1
    for index, fight in enumerate(fights):
        key = position(fight)
        known = complete and None not in key and (rooms[key] == 1 or not used[key])
        yield dict(fight, state=index, potions=used[key] if known else None)


def ema(path, limit):
    protocol = json.loads((path / "eval-protocol.json").read_bytes())
    traces = choices(path / "choices.json", limit)
    n = protocol["seeds"] if limit is None else limit
    start = protocol["seed_start"]
    expected = {f"{protocol['panel']}_{i:07d}" for i in range(start, start + n)}
    if not n or n > protocol["seeds"] or traces.keys() != expected:
        raise ValueError("unexpected EMA seed panel or choices formatting")
    receipts = json.loads((path / "receipts.json").read_bytes())
    if Counter(r["seed"] for r in receipts if r["seed"] in expected and
               r["status"] == "terminal") != Counter(expected):
        raise ValueError("incomplete EMA outcomes")
    for key in ("checkpoint", "checkpoint_sha256"):
        del protocol[key]
    return dict(source="natural", label=path.name, design=protocol,
                seeds={s: list(natural(t)) for s, t in traces.items()})


def number(key, value):
    if value is None:
        return None
    if key == "died" and isinstance(value, bool):
        return int(value)
    if key != "died" and type(value) is int and value >= 0:
        return value
    raise ValueError(f"invalid {key}: {value!r}")


def summarize(panel):
    groups = defaultdict(lambda: defaultdict(list))
    for seed, fights in panel["seeds"].items():
        identities = {}
        for f in fights:
            group = (f.get("act"), f.get("room_type"), f.get("id") or "UNKNOWN")
            state = f["state"]
            if state is None or identities.setdefault(state, group) != group:
                raise ValueError("missing or inconsistent state ID")
            groups[group][seed, state].append(f)
    for group, states in groups.items():
        by_metric = {k: defaultdict(list) for k in METRICS}
        missing = Counter()
        for (seed, _), trials in states.items():
            by_metric["seen"][seed] = [1]
            for k in METRICS[1:]:
                values = [number(k, t.get(k)) for t in trials]
                missing[k] += values.count(None)
                valid = [v for v in values if v is not None]
                if valid:
                    by_metric[k][seed].append(mean(valid))
        row = dict(states=len(states), trials=sum(map(len, states.values())))
        for seed in panel["seeds"]:
            by_metric["seen"].setdefault(seed, [0])
        yield group, row, by_metric, missing


def estimate(samples, seeds):
    n = sum(map(len, samples.values()))
    if not n:
        return None, None
    avg = sum(map(sum, samples.values())) / n
    # Ratio estimator. Absent seeds contribute zero residual for conditional means.
    influence = [(sum(samples.get(s, ())) - avg * len(samples.get(s, ()))) / n
                 for s in seeds]
    return avg, influence if len(samples) >= 2 else None


def error(residuals):
    if residuals is not None:
        n = len(residuals)
        return math.sqrt(n / (n - 1) * sum(x*x for x in residuals))


def mortality_interval(samples, trials):
    """Wilson 95% only for one observed binary outcome per independent seed."""
    n = len(samples)
    if not n or n != trials:
        return None, None
    z = 1.95996398454
    p = sum(map(sum, samples.values())) / n
    center = (n*p + z*z/2) / (n + z*z)
    half = z * math.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return max(0, center-half), min(1, center+half)


def report(panels):
    previous = {}
    seen = set()
    for panel in panels:
        source, label = panel["source"], panel["label"]
        if source not in ("natural", "frozen", "practice") or (source, label) in seen:
            raise ValueError("invalid source or repeated panel")
        seen.add((source, label))
        seeds = sorted(panel["seeds"])
        if not seeds or not panel["design"]:
            raise ValueError("empty seeds or design")
        old = previous.get(source)
        if old and (seeds != old[0] or panel["design"] != old[1]):
            raise ValueError("trend requires matched design and seed universe")
        current = {g: (row, metrics, missing) for g, row, metrics, missing in summarize(panel)}
        prior = old[2] if old else {}
        for group in sorted(current.keys() | prior.keys(), key=str):
            empty = {k: {} for k in METRICS}
            empty["seen"] = {s: [0] for s in seeds}
            counts, metrics, missing = current.get(group, (dict(states=0, trials=0), empty, Counter()))
            row = dict(source=source, panel=label, previous=old[3] if old else None,
                       act=group[0], room=group[1], enemy=group[2], seeds=len(seeds),
                       exposed=sum(map(sum, metrics["seen"].values())), **counts)
            row["death_lo"], row["death_hi"] = mortality_interval(metrics["died"], counts["trials"])
            for k, samples in metrics.items():
                avg, residuals = estimate(samples, seeds)
                if k != "seen":
                    row[k+"_missing"] = missing[k]
                    row[k+"_states"] = sum(map(len, samples.values()))
                    row[k+"_seeds"] = len(samples)
                row[k] = avg
                row[k+"_se"] = error(residuals)
                before, base = estimate(prior[group][1][k] if group in prior else empty[k], seeds)
                row[k+"_delta"] = avg-before if old and None not in (avg, before) else None
                row[k+"_delta_se"] = error([a-b for a, b in zip(residuals, base)]) if (
                    old and residuals and base) else None
            yield {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
        previous[source] = seeds, panel["design"], current, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, help="first N EMA seeds")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = list(report(ema(p, args.limit) if p.is_dir() else json.loads(p.read_bytes())
                       for p in args.inputs))
    if not rows:
        parser.error("no encounters")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
