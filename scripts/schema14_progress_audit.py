"""AUDIT-02. Reconcile published Phase 3 training and fixed-seed panels offline."""
import argparse
from collections import Counter, deque
from functools import lru_cache
from itertools import islice
import json
import math
from pathlib import Path
import random
from statistics import mean, median, quantiles
import sys

if __package__:
    from . import schema14_audit_draws as draws
    from .perf08_report import MAIN, canonical, objects
    from .schema14_phase3_audit import BUCKETS, MANIFEST, SWITCH, compare, read
    from .silent_card_audit import DISCARD, POISON_SKILL, offers, route_choices
    from .solver_loss_audit import boss_visits, chains, changed, require
else:
    import schema14_audit_draws as draws
    from perf08_report import MAIN, canonical, objects
    from schema14_phase3_audit import BUCKETS, MANIFEST, SWITCH, compare, read
    from silent_card_audit import DISCARD, POISON_SKILL, offers, route_choices
    from solver_loss_audit import boss_visits, chains, changed, require


START, EVENT, ROWS = 27408, 30096, 98304
RAMP_END = EVENT + 256
LIVE_RESTART = "f823b3e929f946f8bbd59db3bd5622a7"
RETIRED_START = "caa3613ac39140feb4998f5a17137290"
BEFORE = (27648, 27904, 28288, 28544)
AFTER = (29184, 29440, 29696, 30208)
PANELS = (13056, 13504, 14080, 14592, 15120, 15488, 15936, 16080, 16384, 16480,
          16960, 17472, 17984, 18560, 19072, 19648,
          21888, 22400, 22592, 23040, 23232, 23744, 24512, 25024, 25664, 26240,
          26752, 27200, *BEFORE, 28836, *AFTER)


def manifests(train):
    result = {0: MANIFEST}
    for version, kind in ((29488, "sequence"), (29600, "curse"), (EVENT, "event")):
        receipt = read(train / f"{kind}-start.json")
        require(receipt["version"] == version, "Incorrect migration boundary")
        result[version] = receipt["manifest"]
    return result


def contract(versions, v):
    return versions[max(k for k in versions if k <= v)]


def outcomes_ok(e):
    return (all(type(e[k]) is bool for k in ("win", "step_limit", "act3_boss1_clear", "a2", "a1"))
            and e["status"] == ("step_limit" if e["step_limit"] else "terminal")
            and not (e["win"] and e["step_limit"])
            and e["win"] <= e["act3_boss1_clear"] <= e["a2"] <= e["a1"])


def last_pair_floor(e):
    """The training receipt omits the boss visit flag. Check this proxy on every eval receipt."""
    return e["act"] == 3 and e["act_floor"] >= 15


def fresh_counts(records, metric, last, recent):
    """Consume only the fresh games expected for this update, in journal order."""
    v = metric["version"]
    n = metric["terminal"] - metric["practice_episodes"] - metric["seed_replay_episodes"]
    require(n >= 0, "Negative fresh total")
    counts = Counter()
    previous = (-1, -1)
    for e in islice(records, n):
        require(e["version"] == v and not any(e.get(k) for k in ("practice", "seed_replay", "replayed")),
                f"Non-fresh or misplaced receipt at v{v}")
        require(outcomes_ok(e) and e["act3_boss1_clear"] <= last_pair_floor(e) <= e["a2"],
                "Invalid outcome")
        lane = e["lane"]
        require(0 <= lane < 24 and 0 <= e["offset"] < 4096 and previous < (e["offset"], lane),
                f"Invalid journal order at v{v}")
        previous = e["offset"], lane
        require(e["trajectory"] > last.get(lane, -1), f"Repeated trajectory at v{v}")
        last[lane] = e["trajectory"]
        counts["n"] += 1
        for field in ("a1", "a2", "act3_boss1_clear", "win", "floor", "step_limit"):
            counts[field] += e[field]
        counts["last_pair_floor"] += last_pair_floor(e)
        counts["capped_at_pair"] += last_pair_floor(e) and e["step_limit"]
        counts[e["act1_name"]] += 1
        counts[e["act1_name"] + "_wins"] += e["win"]
        if lane < 6:
            counts["reserved_fresh"] += 1
            counts["reserved_fresh_wins"] += e["win"]
        recent.append(e["win"])
    require(counts["n"] == n and counts["step_limit"] == metric["step_limits"],
            f"Terminal count mismatch at v{v}")
    return counts


def check_selection(m):
    s = Counter(m["practice_selection"])
    require(sum(s[f"gap_{b}_rows"] for b in BUCKETS) == 24576
            and sum(n for k, n in s.items() if k.startswith("gap_opening_"))
            == s["gap_target_rows"] + s["gap_elite_rows"]
            and s["human_chain_requests"] == s["human_a3_boss"] + s["human_chain_no_map"]
            + s["human_chain_no_match"] and s["human_rows"] == s["gap_human_rows"]
            and m["mode_full_rows"] + m["mode_practice_rows"] == ROWS
            and m["mode_practice_rows"] == m["practice_rows"]
            and m["practice_rows"] + s["gap_seed_rows"] <= 24576,
            f"Decision accounting at v{m['version']}")


def episode_receipts(path):
    # A live process can be appending the unpublished suffix. Any missing
    # published row still fails fresh_counts against its completed metric.
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                return
            yield json.loads(line)


def training(root, stop, versions, *, retired=False, superseded=None):
    train = root / "train"
    _, spans = canonical(root)
    origin, expected_id = (EVENT, RETIRED_START) if retired else (START, LIVE_RESTART)
    require(origin < stop <= max(end for _, end in spans.values()), "Unpublished endpoint")
    require(spans.get(expected_id, (None,))[0] == EVENT, "Incorrect event branch")
    event_decisions = read(train / "event-start.json")["decisions"]
    last, recent, data = {}, deque(maxlen=500), {}
    for sid, (start, end) in spans.items():
        if end <= origin or start >= stop:
            continue
        require(start == origin + len(data), "Discontinuous history")
        suffix = f"{start}-{sid}.jsonl"
        games = episode_receipts(train / ("episodes-" + suffix))
        metrics = objects(train / ("metrics-" + suffix))
        for m in islice(metrics, min(stop, end) - start):
            v = origin + len(data)
            batch = 8192 if v >= SWITCH else 4096
            adapter = ("perf06-events-void-v1" if v >= 31488 else
                       "perf06-events-v3" if v >= EVENT else
                       "perf06-sequence-v1" if v >= 29488 else "perf06-map-sync1")
            expected = dict(version=v, manifest=contract(versions, v), stage=2, mode="full", gamma=1.0,
                            rows=ROWS, practice_lanes=6, horizon=4096, native_precision="bf16", native_abi=6,
                            policy_lag=1, behavior_version=v - 1, save_bundle=adapter, epochs=2,
                            actor_backend="native", native_overlap=True, human_mix="human-mix-v3",
                            practice_bank="silent-mix-v2",
                            effective_rows=batch, optimizer_steps=2 * ROWS // batch, rate=5e-5,
                            solver_mix="gap-v4" if v >= SWITCH else "gap-v3",
                            decisions=event_decisions + (v + 1 - EVENT) * ROWS)
            require(all(m.get(k) == val for k, val in expected.items()), f"Contract mismatch at v{v}")
            layout = (m["active_groups"], m["micro_rows"], m["target_rows"])
            require((m["memory_mode"] == "full" and layout == (8, 512, 1024)) or
                    (m["memory_mode"] in ("pressure", "eval") and layout == (4, 256, 256)),
                    f"Unexpected layout at v{v}")
            require(math.isclose(m["ema_decay"], 2 ** (-ROWS / (4e7 if v >= SWITCH else 1e7)))
                    and all(math.isfinite(m[k]) for k in ("loss", "gradient_norm_max", "timestamp",
                            "macro_start_kl", "macro_behavior_kl", "combat_start_kl", "combat_behavior_kl")),
                    f"Invalid learner metrics at v{v}")
            check_selection(m)
            c = fresh_counts(games, m, last, recent)
            data[v] = (m, c, sum(recent) / 5 if len(recent) == 500 else None)
        require(len(data) == min(end, stop) - origin, "Incomplete published updates")
        # A previous process can have logged beyond its eventual resume boundary.
        extra = next(games, None)
        require(extra is None or extra["version"] >= min(end, stop), "Extra published receipt")
        # Inspect only closed spans that were replaced inside this audit.
        # Never charge work after the boundary or the current live suffix.
        if superseded is not None and end < stop:
            discarded = sum(1 for _ in metrics)
            if discarded:
                superseded.append(dict(resumed_at=end, excluded_updates=discarded))
    require(len(data) == stop - origin, "Missing training history")
    return data


def window(data, start, stop):
    rows = [data[i] for i in range(start, stop)]
    totals = Counter()
    rolling = []
    for _, counts, rate in rows:
        totals.update(counts)
        if totals["n"] >= 500:
            rolling.append(rate)
    stats = dict(start=start, stop_exclusive=stop, decisions=ROWS * len(rows), fresh=totals,
                 fresh_pct=round(100 * totals["win"] / totals["n"], 3),
                 win_given_second_pct=round(100 * totals["win"] / totals["act3_boss1_clear"], 3))
    stats["last_500_min_max"] = [min(rolling), max(rolling)]
    metrics = [m for m, _, _ in rows]
    elapsed = metrics[-1]["timestamp"] - metrics[0]["timestamp"]
    stats["million_decisions_per_hour"] = round((len(rows) - 1) * ROWS * 3600 / elapsed / 1e6, 3)
    stats["median_update_seconds"] = round(median(m["update_seconds"] for m in metrics), 3)
    stats["counts"] = {k: sum(m[k] for m in metrics) for k in (
        "seed_replay_episodes", "seed_replay_wins", "practice_episodes", "practice_wins", "practice_rows",
        "clipped_steps", "optimizer_steps", "value_outside_rows", "continuation_outside_rows")}
    stats["median"] = {k: round(median(m[k] for m in metrics), 6) for k in (
        "macro_start_kl", "macro_behavior_kl", "combat_start_kl", "combat_clip", "macro_clip",
        "macro_entropy", "combat_entropy", "loss")}
    stats["max_macro_behavior_kl"] = max(m["macro_behavior_kl"] for m in metrics)
    stats["max_macro_start_kl"] = max(m["macro_start_kl"] for m in metrics)
    stats["mean_macro_behavior_kl"] = round(mean(m["macro_behavior_kl"] for m in metrics), 7)
    if all("kl_large_drift_rows_both_epochs" in m for m in metrics):
        stats["large_drift_rows_both_epochs"] = sum(m["kl_large_drift_rows_both_epochs"] for m in metrics)
    stats["memory_mode"] = Counter(m["memory_mode"] for m in metrics)
    stats["gap_rows"] = {k: sum(m["practice_selection"].get(f"gap_{k}_rows", 0) for m in metrics)
                         for k in BUCKETS}
    stats["boss_practice"] = {k: sum(m["practice_selection"].get(k, 0) for m in metrics) for k in (
        "rows_a3_boss1", "rows_a3_boss2", "human_chain_requests", "human_chain_no_map",
        "human_chain_no_match", "human_a3_boss", "human_chain_rows_1", "human_chain_rows_2",
        "gap_opening_TEST_SUBJECT", "gap_opening_AEONGLASS", "gap_opening_QUEEN")}
    if start >= 29488:
        aux = [m["aux234"] for m in metrics]
        require(all(a["enabled"] == [2, 3, 4] for a in aux), "Missing auxiliary objectives")
        require(all(m["aux234"]["counts"]["practice"][-1] <= m["practice_selection"]["rows_a3_boss1"]
                    for m in metrics), "More practice labels than first-boss decisions")
        stats["aux"] = dict(ppo_loss=median(a["loss"]["ppo"] for a in aux),
                            chain_labels={k: sum(a["counts"][k][-1] for a in aux)
                                          for k in ("full", "practice")},
                            boss_cosine=median(a["aux_4_cosine"] for a in aux))
    return stats


def event_stability(live, retired, stop):
    """Keep retired diagnostic data separate even when version numbers coincide."""
    blocks = []
    for start in range(EVENT, stop, 32):
        end = min(start + 32, stop)
        item = dict(start=start, stop_exclusive=end)
        for label, rows in (("current", live), ("retired", retired)):
            stats = window(rows, start, end)
            item[label] = dict(macro_kl=stats["mean_macro_behavior_kl"],
                               large_drift=stats.get("large_drift_rows_both_epochs"),
                               fresh_wins=stats["fresh"]["win"], fresh_games=stats["fresh"]["n"])
        blocks.append(item)
    return blocks


def chain_supply(index, data):
    """Count eligible games before the per-generation use cap. Export no roster IDs."""
    phases = []
    for phase in range(4):
        sizes = []
        for lane in range(6):
            bucket = index.get((6 * phase + lane, 3, "boss", 47), ())
            sizes.append(sum(any(json.loads(item)["floor"] == 47 for item in rows) for _, rows in bucket))
        counts = Counter()
        for v, (m, _, _) in data.items():
            if v >= SWITCH and v % 4 == phase:
                counts.update(m["practice_selection"])
        phases.append(dict(phase=phase, supply_per_lane=sizes, requests=counts["human_chain_requests"],
                           matched=counts["human_a3_boss"], no_map=counts["human_chain_no_map"],
                           no_match=counts["human_chain_no_match"]))
    return phases


def roster_index(folder):
    # Use the same checksum, eligibility and source partitions as the live workers.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"))
    try:
        from schema14_human_pool import live_pool
        return live_pool(folder, reset=True).index
    finally:
        sys.path.pop(0)


# SHA-256 of bytes(random.Random(SWITCH).choices(range(k), k=20000 * k)).
_FRESH_DRAWS = {
    8: "e83e32b9a9b68497f9c7f26f5f4e13875894ca1127ccd6285505fb8699e76176",
    16: "e8e797a9d3665399789dc71dae75d2e9a86400e12badfe05de97ab7a93304b05",
    32: "bae6183911662365caf666f397174f14e361f56d3503c9c20618c79883781a85",
}


def _fresh_bootstrap(a, b):
    """Return sorted deltas only when the draws and arithmetic match Python."""
    k = len(a)
    if k not in _FRESH_DRAWS or len(b) != k:
        return None
    # Even k copies of the largest count must fit int64 and convert exactly
    # to double, including the factor of 100 applied before division.
    for w, n in a + b:
        if (type(w) is not int or type(n) is not int
                or not 0 <= w <= 2**53 // (100 * k) or not 0 < n <= 2**53 // k):
            return None

    import hashlib
    try:
        import numpy as np
    except ImportError:
        return None

    state = random.Random(SWITCH).getstate()[1]
    try:
        rng = np.random.RandomState(0)
        rng.set_state(("MT19937", np.array(state[:-1], dtype=np.uint32), state[-1], 0, 0.0))
        draws = (rng.random_sample((20000, k)) * k).astype(np.uint8)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    if hashlib.sha256(draws).hexdigest() != _FRESH_DRAWS[k]:
        return None

    def rates(blocks, indices):
        wins, totals = np.array(blocks, dtype=np.int64).T
        return 100 * wins[indices].sum(axis=1) / totals[indices].sum(axis=1)

    # Each original iteration draws the right window first, then the left.
    return np.sort(rates(b, draws[::2]) - rates(a, draws[1::2])).tolist()


def fresh_contrast(data, left, right, length, block, numerator="win", denominator="n"):
    """Resample equal contiguous update blocks, retaining unequal terminal counts."""
    require(length % block == 0 and left + length <= right, "Invalid block layout")

    def blocks(start):
        return [(sum(data[i][1][numerator] for i in range(j, j + block)),
                 sum(data[i][1][denominator] for i in range(j, j + block)))
                for j in range(start, start + length, block)]

    def pct(sample):
        return 100 * sum(w for w, _ in sample) / sum(n for _, n in sample)

    a, b = blocks(left), blocks(right)
    boot = _fresh_bootstrap(a, b)
    if boot is None:
        rng = random.Random(SWITCH)
        boot = sorted(pct(rng.choices(b, k=len(b))) - pct(rng.choices(a, k=len(a))) for _ in range(10000))
    return dict(block=block, length=length, starts=[left, right], numerator=numerator, denominator=denominator,
                rates_pct=[round(pct(x), 3) for x in (a, b)], delta_pp=round(pct(b) - pct(a), 3),
                block_bootstrap_95_pp=[round(boot[i], 3) for i in (249, 9749)])


def panel(root, v, versions):
    doc = read(root / "paired-evals" / f"v{v}-192.json")
    require((doc["schema"], doc["checkpoint"], doc["weights"], doc["act_list"], doc["menu_rules"],
             doc["games"], doc["manifest"], doc["half_life"]) ==
            (14, f"v{v}", "ema", "seeded", "s14-fast18b-seeded-a10-v2", 192, contract(versions, v),
             40000000 if v >= SWITCH else 10000000), f"Incompatible panel v{v}")
    stats = dict(version=v, decisions=doc["decisions"])
    for policy, suffix in (("greedy", "-greedy"), ("sampled", "")):
        games = doc[policy]
        require(games == read(root / "ema-eval" / f"v{v}{suffix}" / "receipts.json"),
                f"Published {policy} receipts disagree at v{v}")
        require(len(games) == 192 and all(
            e["seed"] == f"S14_EVAL_{i:07d}" and outcomes_ok(e)
            and type(e["reached_a3_boss"]) is bool and e["reached_a3_boss"] == last_pair_floor(e)
            and e["act3_boss1_clear"] <= e["reached_a3_boss"] <= e["a2"]
            for i, e in enumerate(games)), "Incomplete seed panel")
        counts = {k: sum(e[k] for e in games) for k in (
            "a1", "a2", "reached_a3_boss", "act3_boss1_clear", "win", "step_limit")}
        report = read(root / f"ema-eval-v{v}{suffix}.json")
        require((report["schema"], report["weights"], report["panel"], report["runtime"], report["act_list"])
                == (14, "ema", "S14_EVAL", "schema14-combat-v2", "seeded"), "Wrong evaluation protocol")
        require((report["checkpoint"], report["policy"], report["seeds"], report["host_errors"],
                 report["terminal_runs"], report["step_limits"], report["strength"]["wins"]["count"],
                 doc["summary"][policy]["wins"], doc["summary"][policy]["caps"]) ==
                (f"v{v}", policy, 192, 0, 192 - counts["step_limit"], counts["step_limit"],
                 counts["win"], counts["win"], counts["step_limit"]), "Evaluation reports disagree")
        # Older strength tables count only terminals for each milestone, even
        # when their denominator is all games. Panel counts retain capped runs.
        for field, column in (("a1", "act1_clear"), ("a2", "act2_clear"), ("reached_a3_boss", "act3_boss"),
                              ("act3_boss1_clear", "act3_boss1_clear")):
            completed = sum(g[field] for g in games if not g["step_limit"])
            require(report["strength"][column]["count"] == completed, "Milestone totals disagree")
        # Only the four milestone terms from schema14_env._Progress. Floor
        # shaping and the step-limit charge are not part of this comparison.
        counts["milestone_points"] = round(.1 * counts["a1"] + .5 * counts["a2"]
                                           + 1.5 * counts["act3_boss1_clear"], 1)
        counts["victory_points"] = 4 * counts["win"]
        if v >= 28836:
            counts["win_auc"] = {k: round(report["value_calibration"][k]["win_auc"], 4)
                                 for k in ("act1_mid", "act2_start")}
        stats[policy] = counts
    require(all(a["act1_name"] == b["act1_name"] for a, b in zip(doc["greedy"], doc["sampled"], strict=True)),
            "Starting act differs across policies")
    return doc, stats


def paired_progress(before, after):
    diff = compare(before, after)
    # Split the total win difference into mutually exclusive sets of matched seeds.
    # The same seed does not imply the same deck or combat state.
    old, new = [{e["seed"]: e for e in games} for games in (before, after)]
    groups = {}
    labels = {(True, True): "both", (True, False): "old_only",
              (False, True): "new_only", (False, False): "neither"}
    for seed, a in old.items():
        b = new[seed]
        require(a["act1_name"] == b["act1_name"], "Changed starting act")
        key = labels[a["reached_a3_boss"], b["reached_a3_boss"]]
        groups.setdefault(key, Counter()).update(n=1, old=int(a["win"]), new=int(b["win"]))
    diff["reached_chain"] = groups
    return diff


@lru_cache(maxsize=1)
def _panel_draws(np, digest):
    """Keep verified draws private and invalidate them if the expected digest changes."""
    indices = draws.fixed_draws(np)
    if indices is not None:
        indices.flags.writeable = False
    return indices


def paired_interval(values):
    """Keep all repeated observations on one seed together across versions."""
    if (type(values) is list and len(values) == 192 and type(SWITCH) is int and SWITCH == 28832
            and sys.modules.get("numpy") is not None
            and all(type(x) is float and -100 <= x <= 100 and x.is_integer() for x in values)):
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            indices = _panel_draws(np, draws.DRAW_SHA256)
            if indices is not None:
                # Every partial sum fits int16 (192 * 100). Divide only the two order statistics.
                totals = np.asarray(values, dtype=np.int16)[indices].sum(axis=1, dtype=np.int16)
                totals.sort()
                return [round(int(totals[i]) / 192, 3) for i in (249, 9749)]
    rng = random.Random(SWITCH)
    n = len(values)
    boot = sorted(sum(rng.choices(values, k=n)) / n for _ in range(10000))
    return [round(boot[i], 3) for i in (249, 9749)]


def panel_groups(panels, before, after, policy):
    def rates(group):
        return [sum(panels[v][policy][i]["win"] for v in group) / len(group) for i in range(192)]

    left, right = rates(before), rates(after)
    delta = [y - x for x, y in zip(left, right, strict=True)]
    return dict(before=before, after=after, mean_pct=[round(100 * sum(x) / 192, 3) for x in (left, right)],
                delta_pp=round(100 * sum(delta) / 192, 3),
                paired_bootstrap_95_pp=paired_interval([100 * d for d in delta]))


def trend(panels, versions, field):
    """Linear descriptive rates per 100M decisions on the same ordered seeds."""
    x = [panels[v]["decisions"] / 1e8 for v in versions]
    center = sum(x) / len(x)
    denominator = sum((z - center)**2 for z in x)
    slopes = [100 * sum((z - center) * panels[v]["greedy"][i][field]
                        for v, z in zip(versions, x, strict=True)) / denominator for i in range(192)]
    return dict(versions=versions, pp_per_100m=round(sum(slopes) / len(slopes), 3),
                paired_bootstrap_95_pp_per_100m=paired_interval(slopes))


def repeated_results(panels, versions):
    """Count outcomes across checkpoints once per seed, without selecting a policy per game."""
    histogram = Counter()
    previously_won = Counter()
    never_won = {"first": Counter(), "second": Counter()}
    new_wins = 0
    for history in zip(*(panels[v]["greedy"] for v in versions), strict=True):
        require(len({g["seed"] for g in history}) == 1, "Changed seed order")
        *previous, last = history
        wins = sum(g["win"] for g in previous)
        histogram[wins + last["win"]] += 1
        if not (wins or last["win"]):
            never_won["first"][sum(g["reached_a3_boss"] for g in history)] += 1
            never_won["second"][sum(g["act3_boss1_clear"] for g in history)] += 1
        if last["win"]:
            new_wins += wins == 0
        elif wins:
            if last["step_limit"]:
                previously_won["cap"] += 1
            elif last["act3_boss1_clear"]:
                previously_won["second"] += 1
            elif last["reached_a3_boss"]:
                previously_won["first"] += 1
            else:
                previously_won["earlier"] += 1
    return dict(wins_per_seed=histogram, latest_first_wins=new_wins, latest_nonwins_won_before=previously_won,
                boss_entries_per_never_won_seed=never_won)


def resources(root, v, games):
    require(not any(g["step_limit"] and g["reached_a3_boss"] for g in games),
            "Unfinished chain cannot be scored as a death")
    visits = boss_visits(root, v, games)
    report, both = chains(games, visits)
    positions = {}
    for pair in visits:
        for i, visit in enumerate(pair, 1):
            fight, = visit["fights"]
            counts = positions.setdefault(fight["name"], Counter())
            counts[f"boss_{i}"] += 1
            counts[f"deaths_{i}"] += int(fight["end_hp"] <= 0)
    summary = read(root / f"ema-eval-v{v}-greedy.json")
    expected = {e["name"]: (e["fights"], e["deaths"]) for e in summary["encounters"]
                if e["act"] == 3 and e["room_type"] == "Boss"}
    require(expected == {name: (c["boss_1"] + c["boss_2"], c["deaths_1"] + c["deaths_2"])
                         for name, c in positions.items()}, "Boss summary mismatch")
    by_order = {}
    for game in both.values():
        counts = by_order.setdefault(game["order"], Counter())
        cost = "cost_ge25" if game["cost"] >= 25 else "cost_lt25"
        counts[cost] += 1
        counts[cost + "_wins"] += game["win"]
    losses = [g for g in both.values() if not g["win"]]
    return dict(deaths=report["deaths"], by_position=positions, second=report["second"]["all"], by_order=by_order,
                lost_second=len(losses), empty_in_losses=sum(g["belt"] == 0 for g in losses),
                costly_in_losses=sum(g["cost"] >= 25 for g in losses),
                groups={k: report["second"][k] for k in ("empty", "nonempty", "cost_ge25", "cost_lt25",
                                                         "won", "lost")}), both


def shared_second(left, right):
    counts = changed(left, right)
    common = left.keys() & right.keys()
    for label, rows in (("before", left), ("after", right)):
        counts[label + "_nonempty"] = sum(rows[i]["belt"] > 0 for i in common)
        counts[label + "_wins"] = sum(rows[i]["win"] for i in common)
    nearby = {i for i in common if abs(left[i]["first_hp"] - right[i]["first_hp"]) <= 5}
    close = changed({i: left[i] for i in nearby}, {i: right[i] for i in nearby})
    counts["close_entry_flips"] = close["gained"] + close["lost"]
    counts["close_entry_cost_lower"] = close["cost_lower"]
    counts["close_entry_second_hp_higher"] = close["second_hp_higher"]
    return counts


def reward_screen(root, v, games, pool):
    """Revisit the three prior reward hypotheses on the terminal telemetry cohort."""
    tag = f"v{v}-greedy"
    summary = read(root / f"ema-eval-{tag}.json")
    totals = summary["card_reward"]
    counts, matches, skipped = Counter(), Counter(), set()
    markers = {"TACTICIAN": DISCARD, "REFLEX": DISCARD, "BURST": POISON_SKILL}
    for i, g in enumerate(games):
        if g["step_limit"]:
            continue
        route = read(root / "ema-eval" / tag / "routes" / (g["seed"] + ".json"))
        require(route["receipt"] == g and route["checkpoint"] == tag, "Reward route mismatch")
        for offer in offers(i, route_choices(route, counts), pool):
            if offer.card in markers and offer.prior & markers[offer.card]:
                matches[offer.card + "_offered"] += 1
                matches[offer.card + "_picked"] += offer.card == offer.picked
                if offer.picked is None:
                    skipped.add(i)
    observed = {k: (counts["picked", k], counts["offered", k]) for field, k in counts if field == "offered"}
    expected = {o["id"].removeprefix("CARD."): (o["picked"], o["offered"]) for o in totals["all_cards"]}
    require(counts["menus", None] == totals["decisions"] and observed == expected, "Reward totals disagree")
    losses = [games[i] for i in skipped if not games[i]["win"]]
    return dict(terminal=summary["terminal_runs"], matches=matches, skipped_runs=len(skipped),
                lost_skips=len(losses), lost_skips_at_bosses=sum(e["reached_a3_boss"] for e in losses))


def audit(root, stop, retired=None, catalog=None, rosters=None):
    require(30288 <= stop <= RAMP_END and stop % 16 == 0, "Outside the audited event ramp")
    versions = manifests(root / "train")
    superseded = []
    data = training(root, stop, versions, superseded=superseded)
    panels, series, routes, second = {}, [], {}, {}
    pool = {c["id"] for c in read(catalog) if c["color"] == "silent"} if catalog else None
    if pool is not None:
        require(DISCARD | POISON_SKILL | {"TACTICIAN", "REFLEX", "BURST"} <= pool,
                "Incomplete Silent reward catalog")
    for v in PANELS:
        doc, point = panel(root, v, versions)
        if v >= START:
            require(doc["decisions"] == data[v - 1][0]["decisions"], "Panel decision mismatch")
        if v >= EVENT:
            require(doc["timestamp"] >= data[v - 1][0]["timestamp"], "Panel predates restart")
            point["event_gain"] = (v - EVENT) / 256
            point["post_event_ema_mass"] = round(1 - 2 ** (-ROWS * (v - EVENT) / 4e7), 6)
        series.append(point)
        panels[v] = doc
        if v in (28288, 28836, 29696, 30208):
            routes[v], second[v] = resources(root, v, doc["greedy"])
            if pool is not None:
                routes[v]["rewards"] = reward_screen(root, v, doc["greedy"], pool)
    comparisons = {}
    for a, b in ((21888, 30208), (28288, 29696), (28288, 30208), (28836, 30208)):
        comp = {mode: paired_progress(panels[a][mode], panels[b][mode])
                for mode in ("greedy", "sampled")}
        if a in second:
            comp["shared_second"] = shared_second(second[a], second[b])
        comparisons[f"{a}-{b}"] = comp
    windows = [(START, START + 256), (SWITCH - 256, SWITCH), (SWITCH, SWITCH + 256),
               (SWITCH, SWITCH + 512), (stop - 512, stop), (EVENT - (stop - EVENT), EVENT),
               (EVENT, stop)]
    stability = None
    if retired is not None:
        require(read(root / "train/event-start.json") == read(retired / "train/event-start.json"),
                "Different event migration receipts")
        old = training(retired, stop, versions, retired=True)
        stability = event_stability(data, old, stop)
    intervals = [data[i][0]["timestamp"] - data[i - 1][0]["timestamp"] for i in range(START + 1, stop)]
    require(min(intervals) > 0, "Training timestamps out of order")
    recent = [v for v in PANELS if v >= 28288]
    return dict(start=START, stop_exclusive=stop, restart_segment=LIVE_RESTART, superseded=superseded,
                all_training=window(data, START, stop), event_kl_comparison=stability,
                human_chain_supply=chain_supply(roster_index(rosters), data) if rosters else None,
                windows=[window(data, a, b) for a, b in windows],
                fresh_change=[fresh_contrast(data, SWITCH, stop - 512, 512, k) for k in (16, 32, 64)],
                fresh_stages=[fresh_contrast(data, SWITCH, stop - 512, 512, 32, a, b) for a, b in (
                    ("last_pair_floor", "n"), ("act3_boss1_clear", "last_pair_floor"),
                    ("win", "act3_boss1_clear"), ("win", "last_pair_floor"))],
                fresh_ramp=fresh_contrast(data, EVENT - (stop - EVENT), EVENT, stop - EVENT, 16),
                intervals_s=dict(median=median(intervals), p90=quantiles(intervals, n=10)[-1],
                                 longest=max(intervals), next_input=START + 1 + intervals.index(max(intervals)),
                                 gaps_over_ten_min={i: round(s, 1) for i, s in enumerate(intervals, START + 1)
                                                     if s > 600}),
                panels=series, paired=comparisons, resources=routes,
                pre_switch_ema_mass={v: round(2 ** (-ROWS * (v - SWITCH) / 40000000), 6)
                                     for v in PANELS if v >= SWITCH},
                four_panel_means={mode: panel_groups(panels, BEFORE, AFTER, mode)
                                  for mode in ("greedy", "sampled")},
                late_outcomes=repeated_results(panels, recent),
                late_trend={k: trend(panels, recent, k) for k in ("win", "reached_a3_boss")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=MAIN)
    cli.add_argument("--retired", type=Path, help="Optional archived exploration run for a separate KL comparison")
    cli.add_argument("--catalog", type=Path, help="Optional v0.114 cards.json for the reward screen")
    cli.add_argument("--rosters", type=Path, help="Optional directory with the six pinned human rosters")
    cli.add_argument("--stop", type=int, default=RAMP_END, help="Exclusive published input boundary")
    args = cli.parse_args()
    print(json.dumps(audit(args.root, args.stop, args.retired, args.catalog, args.rosters),
                     allow_nan=False, indent=2))
