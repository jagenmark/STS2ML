"""AUDIT-03. Validate the complete boss switch panel and estimate paired differences."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations
import json
from math import comb
from pathlib import Path
import random
from statistics import mean, median
import sys

import numpy as np

if __package__:
    from .schema14_audit_draws import fixed_draws
else:
    from schema14_audit_draws import fixed_draws

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"))
import schema14_boss_switch as experiment
from schema14_boss_switch import ARMS, require

N, TRIALS, RNG_SEED = 192, 10000, 28832
CODES = {"QUEEN_BOSS": "Q", "AEONGLASS_BOSS": "G", "TEST_SUBJECT_BOSS": "T"}
SWITCHES = {"BBB": ("BAB", "BBA", "BAA", "BPB", "BBP", "BPP"), "AAA": ("ABA", "AAB", "ABB")}


def win(row):
    return int(row["receipt"]["win"])


def result(row):
    r = row["receipt"]
    return "C" if r["step_limit"] else "W" if r["win"] else str(len(row["fights"]))


def boss_key(order):
    return "".join(CODES[k] for k in order)


def opening(f):
    return {k: f[k] for k in ("slot", "proof", "start", "hp", "max_hp", "deck_size", "belt", "inventory")}


def check_tree(game, origin):
    """Reconstruct each split. A leaf must have identical outcomes for every remaining assignment."""
    rows = game["rows"]
    groups = {frozenset(a for a in ARMS if a[0] == origin): -1}
    for split in game["splits"]:
        group = frozenset(split["arms"])
        if not any(a[0] == origin for a in group):
            continue
        slot, at, choices = split["slot"], split["at"], split["choices"]
        require(group in groups and len(group) == len(split["arms"]) and groups.pop(group) < at
                and slot in (1, 2) and set(choices) == {a[slot] for a in group}
                and len(split["proof"]) == 64, "Unverified fork")
        children = defaultdict(set)
        entries = []
        for arm in group:
            fight = rows[arm]["fights"][slot - 1]
            entries.append(opening(fight))
            require(fight["start"] <= at < fight["start"] + fight["steps"], "Fork outside combat")
            if fight["start"] == at:
                require(split["proof"] == fight["proof"], "Changed initial choice")
            children[choices[arm[slot]][0]].add(arm)
        require(len(children) >= 2 and all(e == entries[0] for e in entries), "Mismatched openings")
        groups.update((frozenset(g), at) for g in children.values())
    for leaf in groups:
        require(all(rows[a] == rows[next(iter(leaf))] for a in leaf), "Unexplained divergence")


def validate(game, reports):
    i, rows = game["index"], game["rows"]
    require(set(rows) == set(ARMS) and set(game["orders"]) == {"A", "B"}, "Incomplete grid")
    for origin in ("A", "B"):
        baseline = rows[origin * 3]
        expected = reports[origin]["greedy"][i]
        order, visits = experiment.route(origin, expected)
        require(order == game["orders"][origin], "Wrong order")
        experiment.verify_baseline(baseline, expected, order, visits)
        check_tree(game, origin)
    orders = {tuple(o) for o in game["orders"].values() if o}
    require(len(orders) <= 1, "Changed boss pair")
    entries, settled = {}, {}
    for arm, row in rows.items():
        r, fights = row["receipt"], row["fights"]
        require(r["seed"] == f"S14_EVAL_{i:07d}" and r["status"] == ("step_limit" if r["step_limit"] else "terminal")
                and 0 < r["steps"] <= 3000 and (not r["step_limit"] or (r["steps"] == 3000 and not r["win"]))
                and all(type(r[k]) is bool for k in ("win", "act3_boss1_clear", "step_limit", "reached_a3_boss"))
                and r["win"] <= r["act3_boss1_clear"] <= r["reached_a3_boss"] <= r["a2"] <= r["a1"]
                and len(fights) == r["reached_a3_boss"] + r["act3_boss1_clear"]
                and bool(game["orders"][arm[0]]) == bool(fights), "Invalid receipt")
        require(len(row["final"]) == 64, "Incomplete final digest")
        for j, fight in enumerate(fights, 1):
            require(fight["slot"] == j and len(fight["proof"]) == 64 and 0 < fight["hp"] <= fight["max_hp"]
                    and 0 < fight["steps"] <= r["steps"] - fight["start"]
                    and len(fight["inventory"]) == fight["belt"] and len(fight["spent"]) == fight["potions"]
                    and fight["exit_hp"] >= 0, "Invalid fight")
            if j == 2:
                require(fights[0]["start"] + fights[0]["steps"] < fight["start"]
                        and fights[0]["next_belt"] >= 0 and fights[0]["next_hp"] > 0, "Missing transition")
            prefix = arm[:j]
            require(entries.setdefault(prefix, opening(fight)) == opening(fight), "Unmatched combat opening")
            require(settled.setdefault(arm[:j+1], fight) == fight, "Outcome changed before switch")
        if fights and not r["step_limit"]:
            require((fights[-1]["exit_hp"] > 0) == r["win"], "Fight outcome disagrees with receipt")


def load_grid(folder):
    reports = {k: experiment.read(experiment.PANELS / f"v{v}-192.json")
               for k, v in experiment.VERSIONS.items()}
    manifest = experiment.read(folder / "protocol.json")
    require(manifest == experiment.protocol(reports), "Study protocol changed")
    key = experiment.digest(manifest)
    games = []
    for i in range(N):
        game = experiment.read_game(folder / f"{i:03}.json", key, i)
        validate(game, reports)
        games.append(game)
    return games, key


@lru_cache(maxsize=3)
def resamples(n):
    # Same 10,000 resampled seed indices for every assignment, as in AUDIT-02.
    if type(n) is int and (n, TRIALS, RNG_SEED) == (192, 10000, 28832):
        indices = fixed_draws(np)
        if indices is not None:
            return indices
    rng = random.Random(RNG_SEED)
    return np.array([rng.choices(range(n), k=n) for _ in range(TRIALS)], dtype=np.int16)


def interval(delta):
    values = np.asarray(delta, dtype=float)
    draws = resamples(len(delta))
    if values.ndim == 1 and values.size:
        # Bound the indexed copy while keeping each trial's reduction intact.
        trials = np.empty(len(draws), dtype=float)
        batch = 256
        for start in range(0, len(draws), batch):
            trials[start:start + batch] = values[draws[start:start + batch]].mean(axis=1)
    else:
        trials = values[draws].mean(axis=1)
    return [round(100 * float(x), 3) for x in np.sort(trials)[[249, 9749]]]


def sparse_bounds(gain, loss, n):
    """Simultaneous 97.5% Clopper-Pearson bounds for gain and loss probabilities."""
    def upper(k):
        if k == n:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(56):
            p = (lo + hi) / 2
            cdf = sum(comb(n, i) * p**i * (1-p)**(n-i) for i in range(k + 1))
            if cdf < .0125:
                hi = p
            else:
                lo = p
        return hi
    return [round(100 * (1 - upper(n - gain) - upper(loss)), 3),
            round(100 * (upper(gain) + upper(n - loss) - 1), 3)]


def paired(delta):
    n = len(delta)
    g, l = delta.count(1), delta.count(-1)
    require(n and set(delta) <= {-1, 0, 1}, "Expected paired binary differences")
    sparse = g + l < 10
    return dict(n=n, gained=g, lost=l, net=g-l, pp=round(100 * (g-l)/n, 3),
                interval="simultaneous_exact" if sparse else "paired_bootstrap",
                ci95_pp=sparse_bounds(g, l, n) if sparse else interval(delta))


def role_sixths(scores):
    by_role = [0, 0, 0]
    for order in permutations(range(3)):
        arm = "AAA"
        for slot in order:
            alt = arm[:slot] + "B" + arm[slot+1:]
            by_role[slot] += scores[alt] - scores[arm]
            arm = alt
    require(sum(by_role) == 6 * (scores["BBB"] - scores["AAA"]), "Role sum mismatch")
    return by_role


def allocation(games):
    vectors = [role_sixths({a: win(r) for a, r in g["rows"].items()}) for g in games]
    def estimate(i):
        d = [v[i] / 6 for v in vectors]
        return dict(win_equivalents=round(sum(d), 4), pp=round(100 * mean(d), 3), ci95_pp=interval(d),
                    favorable=sum(x > 0 for x in d), adverse=sum(x < 0 for x in d))
    return {label: estimate(i) for i, label in enumerate(("outside", "first", "second"))}


def tally(rows):
    c = Counter(map(result, rows))
    return dict(n=len(rows), early=c["0"], cap=c["C"], first_deaths=c["1"], second_deaths=c["2"],
                first=sum(bool(r["fights"]) for r in rows), second=sum(len(r["fights"]) == 2 for r in rows),
                wins=c["W"])


def resources(rows):
    first = [r["fights"][0] for r in rows]
    second = [r["fights"][1] for r in rows]
    return dict(n=len(rows), won=sum(map(win, rows)), median_hp1=median(f["hp"] for f in first),
                median_hp2=median(f["hp"] for f in second), total_hp2=sum(f["hp"] for f in second),
                total_cost=sum(f["hp"]-f["exit_hp"] for f in first),
                spent_first=sum(f["potions"] for f in first), spent_second=sum(f["potions"] for f in second),
                belt2=sum(bool(f["belt"]) for f in second), total_belt2=sum(f["belt"] for f in second),
                belt_changed=sum(a["next_belt"] != b["belt"] for a, b in zip(first, second)),
                hp_changed=sum(a["next_hp"] != b["hp"] for a, b in zip(first, second)))


def cost(row):
    f = row["fights"][0]
    return f["hp"] - f["exit_hp"]


def shared_resources(pairs):
    both = [(a, b) for a, b in pairs if len(a["fights"]) == len(b["fights"]) == 2]
    if not both:
        return None
    changed = [((a, b) if win(a) else (b, a)) for a, b in both if win(a) != win(b)]
    return dict(base=resources([a for a, b in both]), switch=resources([b for a, b in both]),
                flips=len(changed), winner_healthier=sum(a["fights"][1]["hp"] > b["fights"][1]["hp"]
                                                      for a, b in changed),
                winner_spent_less_hp=sum(cost(a) < cost(b) for a, b in changed),
                winner_more_potions=sum(a["fights"][1]["belt"] > b["fights"][1]["belt"]
                                        for a, b in changed))

def changes(pairs):
    return dict(n=len(pairs), gained=sum(win(a) < win(b) for a, b in pairs),
                lost=sum(win(a) > win(b) for a, b in pairs),
                first_saved=sum(len(a["fights"]) == 1 and len(b["fights"]) == 2 for a, b in pairs),
                new_first_deaths=sum(len(a["fights"]) == 2 and len(b["fights"]) == 1 for a, b in pairs))


def contrast(games, source, target):
    pairs = [(g["rows"][source], g["rows"][target]) for g in games]
    delta = [win(b) - win(a) for a, b in pairs]
    out = paired(delta)
    out.update(shared=shared_resources(pairs),
               transitions=dict(sorted(Counter(result(a) + result(b) for a, b in pairs).items())))
    if source[0] == target[0]:
        orders, splits = defaultdict(list), Counter()
        actions = Counter()
        opened = []
        for g, pair, d in zip(games, pairs, delta):
            order = boss_key(g["orders"][source[0]])
            if order:
                orders[order].append(pair)
                opened.append(d)
            forks = [s for s in g["splits"] if {source, target} <= set(s["arms"]) and
                     s["choices"][source[s["slot"]]][0] != s["choices"][target[s["slot"]]][0]]
            require(len(forks) <= 1 and (forks or pair[0] == pair[1]), "Unmatched treatment")
            if forks:
                fork, = forks
                j = fork["slot"]
                splits[str(j)] += 1
                before, after = [fork["choices"][x[j]] for x in (source, target)]
                actions[before[1] + " to " + after[1]] += 1
        require(set(orders) == {"".join(p) for p in permutations("QGT", 2)}, "Missing boss order")
        out.update(per_opening=paired(opened), by_order={k: changes(orders[k]) for k in sorted(orders)},
                   forks_by_fight=dict(splits), first_differences=dict(sorted(actions.items())))
    return out


def describe(games, arm):
    rows = [g["rows"][arm] for g in games]
    orders = defaultdict(list)
    for game, row in zip(games, rows):
        if row["fights"]:
            orders[boss_key(game["orders"][arm[0]])].append(row)
    second = [r for r in rows if len(r["fights"]) == 2]
    all_first = [r["fights"][0] for r in rows if r["fights"]]
    return dict(**tally(rows), outcomes="".join(map(result, rows)),
                first_uses=sum(f["potions"] for f in all_first),
                first_with_use=sum(bool(f["potions"]) for f in all_first),
                first_potions=dict(sorted(Counter(p["id"] for f in all_first for p in f["spent"]).items())),
                second_entry=resources(second), under25=tally([r for r in second if cost(r) < 25]),
                at_least25=tally([r for r in second if cost(r) >= 25]),
                by_order={k: tally(orders[k]) for k in sorted(orders)})


def partition(games):
    """What fraction of endpoint reversals can be reversed again at the bosses alone?"""
    groups = defaultdict(list)
    for g in games:
        a, b = [win(g["rows"][p]) for p in ("AAA", "BBB")]
        groups[f"{a}{b}"].append(g["rows"])
    return {key: dict(n=len(group), wins={arm: sum(win(r[arm]) for r in group) for arm in ARMS},
                      distinct_rescues=sum(any(win(r[a]) for a in ("BAB", "BBA", "BAA")) for r in group),
                      any_switch=sum(any(win(r[a]) for a in SWITCHES["BBB"]) for r in group),
                      reached_first=sum(bool(r["BBB"]["fights"]) for r in group))
            for key, group in sorted(groups.items())}


def analyze(games, key):
    require(len(games) == N and [g["index"] for g in games] == list(range(N)), "Missing or duplicate seeds")
    comparisons = [(base, alt) for base, alt_list in SWITCHES.items() for alt in alt_list]
    comparisons.extend([("AAA", "BBB"), ("AAA", "BAA"), ("ABB", "BBB")])
    return dict(protocol=key, panel_digest=experiment.digest(games),
                versions=experiment.VERSIONS, n=N, trials=TRIALS, rng_seed=RNG_SEED,
                outcome_key={"W": "win", "0": "earlier death", "1": "first death",
                             "2": "second death", "C": "decision cap"},
                boss_codes=CODES,
                forks=sum(len(g["splits"]) for g in games),
                restores=sum(len({c[0] for c in s["choices"].values()}) - 1
                             for g in games for s in g["splits"]),
                arms={a: describe(games, a) for a in ARMS},
                comparisons={a + "_" + b: contrast(games, a, b) for a, b in comparisons},
                contributions=allocation(games), by_endpoint=partition(games))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=experiment.OUTPUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = analyze(*load_grid(args.folder))
    payload = json.dumps(summary, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(payload)
