"""Merge identical encounter names while retaining separate evidence sources."""

from collections import Counter, defaultdict

from experiments.silent_online.public_ppo import schema14_gap as gap


def canonical(name):
    if not name:
        return name
    key = "|".join(sorted(name.replace("+", "|").split("|")))
    # These four identities have explicit collapse rules in the archived allocator.
    return next((alias for (_, enemy), alias in gap.ELITES.items() if enemy == key), key)


def summarize(report):
    panel = report["greedy_40m"]
    if not panel:
        return dict(status="no_completed_panel")
    version = int(panel["panel"].split("-v")[1])
    totals = defaultdict(Counter)
    training = defaultdict(Counter)
    for name, row in panel["encounters"].items():
        totals[canonical(name)].update(row)
    for key, row in report["training"]["groups"].items():
        name, _, _, order, band = key.split("/")
        s = training[canonical(name)]
        s["arrivals"] += row["arrivals"]
        s["deaths"] += row["deaths"]
        if band in {"hp0", "hp1"}:
            s["low_hp_arrivals"] += row["arrivals"]
            s["low_hp_deaths"] += row["deaths"]
        if order == "order2":
            s["second_boss_arrivals"] += row["arrivals"]
            s["second_boss_deaths"] += row["deaths"]
    for field in ("arrivals", "deaths"):
        if sum(v[field] for v in totals.values()) != sum(
            v.get(field, 0) for v in panel["encounters"].values()
        ):
            raise ValueError("Panel accounting mismatch")
    cases = sorted(
        (
            v
            for v in report["solver"].values()
            if 5632 <= v["version"] < version and v["matches_table"] is True
        ),
        key=lambda r: r["version"],
    )
    output = dict(
        status="observation_only",
        decision="abstain",
        panel=version,
        training_version=report["training"]["version"],
        games=panel["games"],
        panel_deaths=sum(v["deaths"] for v in totals.values()),
        training_arrivals=sum(v["arrivals"] for v in training.values()),
        training_deaths=sum(v["deaths"] for v in training.values()),
    )
    if cases and len([c for c in cases if c["version"] == cases[-1]["version"]]) == 1:
        prior = cases[-1]
        output.update(
            historical_version=prior["version"],
            historical_status=prior["status"],
            historical_unknown=prior["unknown"],
        )
        historical = defaultdict(Counter)
        for k, r in prior["encounters"].items():
            historical[canonical(k)].update(r)
    else:
        historical = defaultdict(Counter)
    rows = []
    for name in sorted(totals.keys() | training.keys() | historical.keys()):
        t, p, h = training[name], totals[name], historical[name]
        rows.append(
            dict(
                encounter=name,
                panel_arrivals=p["arrivals"],
                panel_deaths=p["deaths"],
                deaths_per_game=p["deaths"] / panel["games"],
                deaths_per_arrival=p["deaths"] / p["arrivals"] if p["arrivals"] else None,
                training=t,
                historical_verified_losses=h["losses"],
                historical_joint_unsolved=h["joint_unsolved"] if h["losses"] else None,
                needs_fresh_evidence=bool(p["deaths"] and not h["losses"]),
            )
        )
    output["encounters"] = sorted(rows, key=lambda x: -x["panel_deaths"])
    output["deaths_without_prior_loss_support"] = sum(
        r["panel_deaths"] for r in rows if r["needs_fresh_evidence"]
    )
    return output
