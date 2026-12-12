"""Paired effects of pre-boss play and both late combats on the same game seeds."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np

from boss_switch import restore, seed, variants
from frozen_win_audit import check_standard, same, summary
from policy_pilot import MAIN, digest, paired_win_summary, read
from win_trend import counts

MODES = tuple("".join(m) for m in itertools.product("AB", repeat=3))
SEED = 21618
DRAWS = 20_000
FACTORS = ("prefix", "first_boss", "last_boss")


def load_block(folder, cfg, identity, first):
    ids = list(range(first, min(first+cfg["block"], cfg["seed_start"]+cfg["seeds"])))
    block = {}
    played = 0
    for prefix in "AB":
        for name, parent, boss in variants(prefix):
            f = read(folder / f"{name}-{first:07d}.json")
            if f["manifest"] != identity or f["mode"] != name:
                raise ValueError("Block under the wrong condition")
            played += len(f["played"])
            block[name] = restore(name, parent, boss, ids, block.get(parent), f["played"])
    return [{mode: block[mode][seed(i)] for mode in MODES} for i in ids], played


def load(folders, first, n, *, weights="ema", identical=False):
    """Fail on missing, stale or overlapping blocks, including player substitution failures."""
    if not folders or n < 1:
        raise ValueError("Missing pilot")
    games, manifests = {}, {}
    total = 0
    ref = None
    for folder in folders:
        path = folder / "manifest.json"
        cfg, sha = read(path), digest(path)
        check_standard(cfg, weights)
        if (cfg["swap"]["phase"] != "act3_bosses" or cfg["lanes"] != 2 or not cfg.get("runtime_sha256")
                or cfg["action_selection"] != {m: [1., 1.] for m in MODES}
                or not cfg["source"].get("boss_switch.py") or not cfg["source"].get("draft_trial.py")):
            raise ValueError("Unexpected intervention")
        if ref is None:
            ref = cfg
            if (digest(Path(cfg["checkpoint"])) != cfg["checkpoint_sha256"]
                    or digest(Path(cfg["swap"]["donor"])) != cfg["swap"]["sha256"]
                    or (cfg["checkpoint_sha256"] == cfg["swap"]["sha256"]) != identical):
                raise ValueError("Unexpected policy or wrong identity control")
        else:
            same(ref, cfg, (ref.keys() | cfg.keys()) - {"seed_start"})
        start = cfg["seed_start"]
        if start in manifests or cfg["seeds"] < 1 or cfg["block"] < 1:
            raise ValueError("Repeated or empty panel")
        manifests[start] = sha
        for anchor in range(start, start+cfg["seeds"], cfg["block"]):
            batch, played = load_block(folder, cfg, sha, anchor)
            total += played
            for i, arms in enumerate(batch, anchor):
                if i in games:
                    raise ValueError("Overlapping paired seed ranges")
                if "paired_menus" in cfg:
                    if cfg["paired_menus"] != ["rest_site", "card_reward"] or any(
                            not isinstance(arms[key].get("menus"), list) for key in ("AAA", "BBB")):
                        raise ValueError("Missing or unknown comparison menus")
                    if identical and (len(arms["AAA"]["menus"]) != len(arms["BBB"]["menus"]) or any(
                            m["changed"] or not 0 <= m["max_gap"] <= 1e-5
                            for key in ("AAA", "BBB") for m in arms[key]["menus"])):
                        raise ValueError("Identity controls have inconsistent menu scores")
                if identical and any(
                    {k: v for k, v in arms[mode].items() if k not in ("substituted", "menus")} !=
                    {k: v for k, v in arms["AAA"].items() if k not in ("substituted", "menus")} for mode in MODES
                ):
                    raise ValueError("Different behavior under the same policy")
                games[i] = arms
    if sorted(games) != list(range(first, first+n)):
        raise ValueError("Missing or repeated seeds")
    conditions = {k: v for k, v in ref.items() if k not in ("checkpoint", "runtime", "seed_start", "seeds", "swap")}
    conditions.update(donor_sha256=ref["swap"]["sha256"], checkpoints=[
        Path(ref["checkpoint"]).stem, Path(ref["swap"]["donor"]).stem])
    return [games[i] for i in sorted(games)], dict(first=first, seeds=n, played=total,
                                                   manifests=manifests, conditions=conditions)


def coefficients():
    """Average replacement effects over all six orders, plus a two-group split."""
    basis = dict(zip(MODES, np.eye(len(MODES)), strict=True))
    phi = {k: np.zeros(len(MODES)) for k in FACTORS}
    for order in itertools.permutations(range(3)):
        mode = "AAA"
        for k in order:
            new = mode[:k] + "B" + mode[k+1:]
            phi[FACTORS[k]] += (basis[new]-basis[mode])/6
            mode = new
    before_a = basis["BAA"]-basis["AAA"]
    before_b = basis["BBB"]-basis["ABB"]
    late_a = basis["ABB"]-basis["AAA"]
    late_b = basis["BBB"]-basis["BAA"]
    return dict(total=basis["BBB"]-basis["AAA"], before=(before_a+before_b)*.5,
                late=(late_a+late_b)*.5, late_on_a=late_a, late_on_b=late_b,
                before_minus_late=basis["BAA"]-basis["ABB"],
                before_with_a=before_a, before_with_b=before_b,
                interaction=late_b-late_a, **phi)


def effects(wins, draws=DRAWS):
    """Keep the eight outcomes of each seed together, including inherited zeros."""
    if (wins.ndim != 2 or wins.shape[1] != len(MODES) or not len(wins)
            or not np.isin(wins, (0, 1)).all() or draws < 2):
        raise ValueError("Expected one binary outcome per model combination")
    groups, counts = np.unique(wins, axis=0, return_counts=True)
    coef = coefficients()
    patterns = groups @ np.stack(list(coef.values())).T
    mean_effect = (counts @ patterns)/len(wins)
    samples = np.random.default_rng(SEED).multinomial(len(wins), counts/len(wins), size=draws)
    boot = (samples @ patterns)/len(wins)
    intervals = np.quantile(boot, [.025, .975], axis=0)
    return {key: dict(delta=float(mean_effect[j]), bootstrap95=intervals[:, j].tolist())
            for j, key in enumerate(coef)}


def stage_change(left, right, stage):
    a = [dict(x, win=bool(counts(x)[stage])) for x in left]
    b = [dict(x, win=bool(counts(x)[stage])) for x in right]
    obs = paired_win_summary(a, b)
    obs.pop("floor_delta")
    return dict(n=len(a), old=sum(r["win"] for r in a), new=sum(r["win"] for r in b), **obs)


def paired_resources(games):
    """Conditional on both players receiving a choice against the same second enemy."""
    starts = [(a["openings"].get("2"), b["openings"].get("2")) for a, b in games]
    same = [(x, y) for x, y in starts if x and y and x["enemy"] == y["enemy"]]
    if not same:
        return None
    result = {"n": len(same)}
    for metric, what in (("hp", lambda row: row["hp"]), ("potions", lambda row: len(row["potions"]))):
        x, y = (np.array([what(pair[j]) for pair in same]) for j in (0, 1))
        delta = y-x
        values, freq = np.unique(delta, return_counts=True)
        draws = np.random.default_rng(SEED).multinomial(len(same), freq/len(same), size=DRAWS)
        result[metric] = dict(old=float(x.mean()), new=float(y.mean()), difference=float(delta.mean()),
                              bootstrap95=np.quantile(draws @ values / len(same), [.025, .975]).tolist(),
                              higher=int((delta > 0).sum()), lower=int((delta < 0).sum()))
    return result


def fight_effects(by_mode):
    """Switch exactly one player and condition solely on the common entry prefix."""
    results = {}
    for j in (1, 2):
        for a in MODES:
            if a[j] != "A":
                continue
            b = a[:j] + "B" + a[j+1:]
            games = []
            for x, y in zip(by_mode[a], by_mode[b], strict=True):
                left = x["openings"].get(str(j))
                right = y["openings"].get(str(j))
                if x["seed"] != y["seed"] or left != right:
                    raise ValueError("Unmatched boss intervention")
                if left is not None:
                    games.append((x, y))
                elif x["path"] != y["path"] or counts(x) != counts(y):
                    raise ValueError("Different result despite no decisions by the switched player")
            if not games:
                continue
            old, new = zip(*games, strict=True)
            out = dict(win=stage_change(old, new, 5))
            # The first-boss outcome here is reaching the next room, regardless
            # of which policy plays there. Each enemy stratum stays descriptive.
            groups = {}
            for x, y in games:
                enemy = x["openings"][str(j)]["enemy"]
                tab = groups.setdefault(enemy, Counter())
                u, v = bool(counts(x)[j+3]), bool(counts(y)[j+3])
                tab.update(n=1, old=int(u), new=int(v), gained=int(v and not u), lost=int(u and not v))
            out["enemy_clear"] = dict(sorted(groups.items()))
            out["path_changes"] = sum(x["path"] != y["path"] for x, y in games)
            if j == 1:
                out["reach_last"] = stage_change(old, new, 4)
                out["same_second_enemy"] = paired_resources(games)
            results[f"{a}-{b}"] = out
    return results


def resources(entries):
    if not entries:
        return None
    decks = [x["deck"] for x in entries if x["deck"] is not None]
    cards = Counter(name for deck in decks for name in {c[0] for c in deck})
    return dict(n=len(entries), hp=mean(e["hp"] for e in entries),
                max_hp=mean(e["max_hp"] for e in entries),
                potions=mean(len(e["potions"]) for e in entries),
                empty_potions=sum(not e["potions"] for e in entries),
                relics=mean(len(e["relics"]) for e in entries),
                decks=len(decks), cards=mean(map(len, decks)) if decks else None,
                upgrades=mean(sum(k for _, k in d) for d in decks) if decks else None,
                decks_with_card=dict(sorted(cards.items())), enemies=dict(Counter(e["enemy"] for e in entries)))


def openings(by_mode):
    """Natural arrival cohorts and common-enemy subsets answer different questions."""
    result = {}
    for j, arms in (("1", ("AAA", "BBB")), ("2", ("AAA", "ABA", "BAB", "BBB"))):
        starts = {m: [r["openings"].get(j) for r in by_mode[m]] for m in arms}
        section = {m: resources([x for x in seq if x is not None]) for m, seq in starts.items()}
        same_enemy = [i for i, (x, y) in enumerate(zip(starts["AAA"], starts["BBB"], strict=True))
                      if x is not None and y is not None and x["enemy"] == y["enemy"]]
        section["same_enemy"] = {m: resources([starts[m][i] for i in same_enemy]) for m in ("AAA", "BBB")}
        result[j] = section
    return result


def menu_stats(records, option):
    """Offer-weighted probability change with uncertainty clustered by game."""
    grouped = {}
    actual = tops = 0
    total = np.zeros(2)
    for game, r in records:
        a, b = r["scores"][option]
        if not (0 <= a <= 1 and 0 <= b <= 1):
            raise ValueError("Invalid menu comparison")
        actual += int(r["selected"] == option)
        tops += int(r["changed"])
        total += [a, b]
        grouped.setdefault(game, [0, 0.])
        grouped[game][0] += 1
        grouped[game][1] += b-a
    if not records:
        return None
    n, k = len(records), len(grouped)
    delta = (total[1]-total[0])/n
    bounds = None
    if k >= 30:
        residuals = np.array([s-delta*x for x, s in grouped.values()])
        se = (float(residuals@residuals)*k/(k-1))**.5/n
        bounds = [float(delta-1.96*se), float(delta+1.96*se)]
    return dict(menus=n, seeds=k, chosen=actual, changed_top=tops, old=float(total[0]/n),
                new=float(total[1]/n), difference=float(delta), cluster95=bounds)


HP_BANDS = ("below_third", "middle_third", "upper_to_90", "near_full", "full")


def campfire_groups(logs):
    """Partition existing two-option offers, without replay or new model calls."""
    groups = {name: {band: [] for band in HP_BANDS} for name in ("all", "act1", "act2", "act3")}
    for seed_id, m in logs:
        if "SMITH" not in m["scores"]:
            continue
        h, maximum = m["hp"], m["max_hp"]
        if 3*h < maximum:
            band = "below_third"
        elif 3*h < 2*maximum:
            band = "middle_third"
        elif 10*h < 9*maximum:
            band = "upper_to_90"
        elif h < maximum:
            band = "near_full"
        else:
            band = "full"
        for key in ("all", f"act{m['act']}"):
            groups[key][band].append((seed_id, m))
    return {act: {band: {key: menu_stats(rows, key) for key in ("SMITH", "HEAL")}
                  for band, rows in bands.items()} for act, bands in groups.items()}


def menu_effects(by_mode):
    """Each origin is a distinct population. Both policies see every offer in it."""
    arms = ("AAA", "BBB")
    if not any("menus" in r for k in arms for r in by_mode[k]):
        return None
    result = {}
    for mode in arms:
        logs = [(r["seed"], m) for r in by_mode[mode] for m in r["menus"]]
        out = {}
        for seed_id, m in logs:
            if (set(m["scores"]) not in ({"HEAL", "SMITH"}, {"skip_card_reward"})
                    or not 0 <= m["hp"] <= m["max_hp"] or m["max_hp"] <= 0 or m["act"] not in (1, 2, 3)):
                raise ValueError(f"Invalid record at {seed_id}")
        for option in ("HEAL", "SMITH", "skip_card_reward"):
            offered = [(i, m) for i, m in logs if option in m["scores"]]
            stats = {"all": menu_stats(offered, option)}
            for act in (1, 2, 3):
                stats[f"act{act}"] = menu_stats([(i, m) for i, m in offered if m["act"] == act], option)
            if option != "skip_card_reward":
                for j, name in enumerate(("low_hp", "mid_hp", "high_hp")):
                    stats[name] = menu_stats([(i, m) for i, m in offered if
                                              min(2, 3*m["hp"]//m["max_hp"]) == j], option)
            out[option] = stats
        out["rest_by_act_hp"] = campfire_groups(logs)
        out["max_gap"] = max((m["max_gap"] for _, m in logs), default=0.)
        result[mode] = out
    return result


def menu_sources(by_mode):
    """Split an average change per offer into scoring and offer-distribution terms.

    Within each source of offers, both models score exactly the same menus.
    The two sources need not have equal numbers of offers, even for one seed.
    Pair by seed when estimating covariance across sources.
    """
    sources = by_mode["AAA"], by_mode["BBB"]
    if not any("menus" in r for games in sources for r in games):
        return None
    ids = [[g["seed"] for g in arm] for arm in sources]
    if ids[0] != ids[1] or len(set(ids[0])) != len(ids[0]):
        raise ValueError("Expected paired unique game seeds")
    n = len(ids[0])
    # Each row of the transform multiplies [AA, AB, BA, BB].
    # The first character identifies the source, the second the scorer.
    transform = np.array([[-1., 0., 0., 1.], [-.5, .5, -.5, .5], [-.5, -.5, .5, .5]])
    out = {}
    for option in ("SMITH", "HEAL", "skip_card_reward"):
        totals = np.zeros((n, 2, 2))
        sizes = np.zeros((n, 2), dtype=int)
        for j, games in enumerate(sources):
            for i, game in enumerate(games):
                for offer in game["menus"]:
                    if option in offer["scores"]:
                        totals[i, j] += offer["scores"][option]
                        sizes[i, j] += 1
        counts = sizes.sum(axis=0)
        if not counts.all():
            out[option] = None
            continue
        means = totals.sum(axis=0) / counts[:, None]
        estimates = transform @ means.ravel()
        residuals = (totals - sizes[:, :, None]*means) / counts[:, None]
        deviations = residuals.reshape(n, 4) @ transform.T
        seeds = (sizes > 0).sum(axis=0)
        bounds = [None]*3
        if seeds.min() >= 30:
            err = 1.96 * np.sqrt((deviations**2).sum(axis=0) * n/(n-1))
            bounds = np.stack((estimates-err, estimates+err), axis=1).tolist()
        result = dict(offers=counts.tolist(), seeds=seeds.tolist(),
                      shared_seeds=int((sizes > 0).all(axis=1).sum()), means=means.tolist())
        for name, effect, limits in zip(("own", "same_menu", "composition"), estimates, bounds, strict=True):
            result[name] = dict(difference=float(effect), cluster95=limits)
        out[option] = result
    return out


def summarize(games, draws=DRAWS):
    by_mode = {name: [g[name] for g in games] for name in MODES}
    wins = np.array([[g[m]["win"] for m in MODES] for g in games], dtype=int)
    encoded = {name: "".join(str(sum(counts(r))-1) for r in rows) for name, rows in by_mode.items()}
    est = effects(wins, draws)
    if (not np.isclose(sum(est[k]["delta"] for k in FACTORS), est["total"]["delta"]) or
            not np.isclose(est["before"]["delta"]+est["late"]["delta"], est["total"]["delta"]) or
            not np.isclose(est["before"]["delta"]-est["late"]["delta"], est["before_minus_late"]["delta"])):
        raise ValueError("Non-additive attribution")
    return dict(modes=MODES, draws=draws, seed=SEED, stages=encoded,
                full=paired_win_summary(by_mode["AAA"], by_mode["BBB"]),
                arms={k: summary(v) for k, v in by_mode.items()}, effects=est,
                fights=fight_effects(by_mode), resources=openings(by_mode), menu_comparison=menu_effects(by_mode),
                menu_sources=menu_sources(by_mode))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--seeds", type=int, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--identical", action="store_true")
    cli.add_argument("--weights", choices=("ema", "raw"), default="ema")
    args = cli.parse_args()
    if args.out.suffix != ".json" or args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a new report path outside the training folder")
    games, meta = load(args.folders, args.first, args.seeds, weights=args.weights, identical=args.identical)
    encoded = json.dumps(dict(input=meta, **summarize(games)), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(encoded + "\n")
