"""Retrospective context for RL-04. These panels never enter the detector."""

import json
from math import isclose

from policy_pilot import ROOT, read


EVIDENCE = ROOT / "docs" / "evidence"
MAX_BYTES = 256 * 1024


def archived(name):
    """Callers supply fixed basenames only. No run or checkpoint discovery."""
    path = EVIDENCE / name
    if path.resolve().parent != EVIDENCE or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f"Expected a small ordinary file in docs/evidence: {name}")
    return read(path)


def oscillator(data):
    first, count = data["first"], data["count"]
    if count < 3 or len(data["files"]) != count:
        raise ValueError("Incomplete publication series")
    out = dict(first=first, last=first+count-1, reversal_opportunities=count-2)
    for kind in ("ema", "raw"):
        out[kind] = {}
        for domain in ("combat", "macro"):
            panel = data[kind][domain]
            value, policy = panel["value"], panel["policy"]
            means = value["means"]
            steps = [b-a for a, b in zip(means, means[1:])]
            turns = sum(a*b < 0 for a, b in zip(steps, steps[1:]))
            if len(means) != count or turns != value["mean_step_reversals"]:
                raise ValueError("Inconsistent critic series")
            out[kind][domain] = dict(
                states=panel["states"], menus=panel["decisions"],
                critic_reversals=turns, even_minus_odd=value["even_mean"]-value["odd_mean"],
                critic_rms_by_lag=[value["rms_one"], value["rms_two"]],
                policy_tv_by_lag=[policy[k]["mean_tv"] for k in ("1", "2")],
                changed_top_by_lag=[policy[k]["top_changed"] for k in ("1", "2")])
    return out


def timeline(data):
    """Sparse later pairs cannot establish consecutive reversals."""
    pairs = []
    for row in data["snapshots"]:
        pair = dict(first=row["first"])
        for kind in ("ema", "raw"):
            pair[kind] = {
                name: dict(critic_rms=p["rms"], policy_tv=p["tv"],
                           changed_top=p["changed_top"], menus=p["menus"])
                for name, p in row[kind].items()
            }
        pairs.append(pair)
    return dict(isolated_pairs=pairs, training_mse_and_parity=data["groups"])


def frozen(data):
    n = data["n"]
    arms = {}
    for key, arm in data["arms"].items():
        stages = arm["stages"]
        counts = [sum(x >= str(i) for x in stages) for i in range(6)]
        if (n <= 0 or len(stages) != n or set(stages)-set("012345")
                or arm["counts"] != counts):
            raise ValueError(f"Invalid paired milestones for {key}")
        arms[key] = dict(counts=counts, caps=arm["caps"], win=counts[-1]/n)
    contrasts = {}
    for label, saved in data["contrasts"].items():
        if "-" not in label:
            continue
        new, old = label.split("-")
        gain = saved["gained"]
        loss = saved["lost"]
        if (gain-loss != arms[new]["counts"][-1]-arms[old]["counts"][-1]
                or not isclose(saved["delta"], (gain-loss)/n)):
            raise ValueError(f"Inconsistent paired wins for {label}")
        contrasts[label] = dict(gained=gain, lost=loss, delta=saved["delta"],
                                simultaneous95=saved["simultaneous95"])
    return dict(first_seed=data["first"], paired_seeds=n, arms=arms,
                win_contrasts=contrasts, family_size=len(data["contrasts"]))


def menu(cell):
    if cell is None:
        return None
    if (not 0 < cell["seeds"] <= cell["menus"] or not 0 <= cell["old"] <= 1
            or not 0 <= cell["new"] <= 1
            or not isclose(cell["new"]-cell["old"], cell["difference"], abs_tol=1e-10)):
        raise ValueError("Inconsistent fixed-menu cell")
    return dict(menus=cell["menus"], seeds=cell["seeds"], old=cell["old"], new=cell["new"],
                delta=cell["difference"], cluster95=cell.get("cluster95") if cell["seeds"] >= 30 else None)


def preferences(data):
    out = {}
    for origin in ("AAA", "BBB"):
        offers = data["menu_comparison"][origin]
        by_act = {action: {k: menu(v) for k, v in offers[action].items()}
                  for action in ("HEAL", "SMITH", "skip_card_reward")}
        by_act["rest_by_act_hp"] = {
            act: {band: {a: menu(c) for a, c in options.items()}
                  for band, options in bands.items()}
            for act, bands in offers["rest_by_act_hp"].items() if act != "all"
        }
        out[origin] = by_act
    return dict(origins=out, source_decomposition=data["menu_sources"])


def resources(data):
    """Keep natural arrivals separate from survivors facing the same enemy."""
    def describe(row):
        if not row:
            return None
        return {key: row.get(key) for key in ("n", "hp", "max_hp", "potions", "empty_potions",
                                               "decks", "cards", "upgrades", "enemies")}

    return {boss: {name: {origin: describe(cohort.get(origin)) for origin in ("AAA", "BBB")}
                   for name, cohort in (("arrivals", group), ("same_enemy", group["same_enemy"]))}
            for boss, group in data["resources"].items()}


def enemies(data):
    result = {}
    for pair, row in data["fights"].items():
        cells = {}
        for name, cell in row["enemy_clear"].items():
            n, gain, loss = cell["n"], cell["gained"], cell["lost"]
            if (n <= 0 or min(gain, loss) < 0 or gain+loss > n
                    or gain-loss != cell["new"]-cell["old"]):
                raise ValueError("Inconsistent enemy outcomes")
            cells[name] = dict(cell, delta=(gain-loss)/n,
                               sparse=n < 30 or gain+loss < 30)
        result[pair] = dict(outcome="reach_last" if "reach_last" in row else "win",
                            by_enemy=cells, paired_win=row["win"],
                            same_second_enemy=row.get("same_second_enemy"))
    return result


def drafts(data):
    result = {}
    for name, row in data["fixed"].items():
        # Counts are offers. Only the combined skip difference has a seed interval.
        cards = {card: v for card, v in row["cards"].items() if v["n"] >= 30}
        result[name] = dict(seeds=row["seeds"], skip=row["skip"], by_act=row["skip_by_act"],
                            skip_seed_bootstrap95=row["skip_seed_bootstrap95"],
                            cards=cards, omitted_below_30=len(row["cards"])-len(cards))
    return result


def panels():
    specs = {
        "critic-stability-v21228.json": {"fixed_publications": oscillator},
        "critic-timeline-v21618.json": {"later_pairs_and_mse": timeline},
        "checkpoint-comparison-v21618.json": {"paired_players": frozen},
        "decision-draft-shift-v20630.json": {"card_offers": drafts},
        "boss-crossover-v21618.json": {
            "ema_menus": preferences, "boss_entries": resources, "boss_switches": enemies,
        },
    }
    out = {}
    for name, readers in specs.items():
        try:
            source = archived(name)
        except (OSError, ValueError) as error:
            for key in readers:
                out[key] = dict(source=name, unavailable=str(error))
            continue
        for key, reader in readers.items():
            try:
                result = reader(source)
                json.dumps(result, allow_nan=False)
                out[key] = dict(source=name, data=result)
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                out[key] = dict(source=name, unavailable=str(error))
    return out
