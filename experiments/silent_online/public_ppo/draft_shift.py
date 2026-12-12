"""Compare old and recent policies on the same saved card-reward choices.

Use the original public states as archived. The match to recorded probabilities
is evaluated only for a checkpoint's own EMA, never its raw weights.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from policy_pilot import MAIN, digest, read, write


ARCHIVES = (15848, 16265, 16421, 16698, 16916, 17304, 18583, 19903, 20630)
EMA = (19903, 20630)
RAW = (20096, 20224, 20352, 20480)
SKIP = "skip_card_reward"


def archived(version, games):
    """Match the exact ordered offer, seed and act, not just the chosen card."""
    from audit_schema13 import archive_actions, encode
    from schema13_features import CommandHistory

    for item in games:
        state = item["state"]
        if state["decision"] != "card_reward":
            continue
        state["observed_history"] = CommandHistory(state["observed_history"])
        actions = archive_actions(state)
        cards = {c["index"]: c["id"] for c in state["cards"]}
        names = tuple(cards[a.args["card_index"]] if a.kind == "select_card_reward" else a.kind
                      for a in actions)
        if names.count(SKIP) != 1 or len(names) != len(cards) + 1 or len(names) < 2:
            raise ValueError(f"Unexpected reward menu in {version}")
        yield item, names, encode(state, actions)


def load_menus(root, versions):
    menus, sources = [], {}
    for version in versions:
        p = root / f"v{version}"
        states, choices = p / "macro-states.json", p / "choices.json"
        records = read(choices)
        before = len(menus)
        for item, names, row in archived(version, read(states)):
            seed, act = item["seed"], item["act"]
            expected = [c["id"] for c in item["state"]["cards"]]
            match = [entry for entry in records[seed]["card_reward"]
                     if entry["act"] == act and [c["id"] for c in entry["cards"]] == expected]
            if len(match) != 1 or match[0]["seed"] != seed or len(row[1]) != len(names):
                raise ValueError(f"Ambiguous or missing archived reward in {version} {seed}")
            menus.append((version, act, seed, names, row, match[0]["max_probability"]))
        if len(menus) == before:
            raise ValueError(f"No reward menus in {version}")
        sources[version] = dict(states=digest(states), choices=digest(choices), menus=len(menus) - before)
    return menus, sources


def score(menus, checkpoint, mode):
    from numeric import infer_np
    from ppo_actor import distribution, evaluation_weights

    w = evaluation_weights(checkpoint, mode)
    result = []
    for i in range(0, len(menus), 4):
        block = menus[i:i+4]
        logits = infer_np(w, [m[4] for m in block])
        for z, m in zip(logits, block, strict=True):
            result.append(distribution(z[:len(m[3])]))
    return result


def compare(menus, before, after):
    """Average over menus. Group all visits to one evaluation seed for resampling."""
    groups = defaultdict(list)
    by_card = defaultdict(list)
    by_act = defaultdict(list)
    unique = {}
    changed = 0
    for (_, act, seed, names, row, _), a, b in zip(menus, before, after, strict=True):
        if (len(a) != len(names) or len(b) != len(names)
                or not all(np.isfinite(p).all() and (p >= 0).all() and np.isclose(p.sum(), 1.) for p in (a, b))):
            raise ValueError("Invalid menu scores")
        changed += int(a.argmax() != b.argmax())
        # A menu may contain more than one offer with the same card id.
        for key in dict.fromkeys(names):
            by_card[key].append([sum(float(prob) for prob, label in zip(p, names) if label == key)
                                 for p in (a, b)])
        pair = by_card[SKIP][-1]
        groups[seed].append(pair)
        by_act[act].append(pair)
        unique.setdefault((row[0], tuple(row[1]), row[2].tobytes()), pair)

    def summary(values):
        old, new = map(mean, zip(*values, strict=True))
        return dict(n=len(values), old=old, new=new, delta=new-old)

    if not groups:
        raise ValueError("No matching offers")
    # Avoid a large draws-by-game array on a shared training machine.
    sums = np.array([[sum(b-a for a, b in group), len(group)] for group in groups.values()])
    rng = np.random.default_rng(20570)
    samples = []
    for _ in range(40):
        ids = rng.integers(len(sums), size=(500, len(sums)))
        total, count = sums[ids].sum(1).T
        samples.extend(total/count)
    return dict(skip=summary(by_card.pop(SKIP)), seeds=len(groups), top_changes=changed,
                deduplicated_skip=summary(list(unique.values())),
                skip_by_act={k: summary(v) for k, v in sorted(by_act.items())},
                skip_seed_bootstrap95=np.quantile(samples, [.025, .975]).tolist(),
                cards={k: summary(v) for k, v in sorted(by_card.items()) if len(v) >= 20})


def observed(records):
    """Describe ordinary EMA games separately from menu substitution."""
    rewards = [e for game in records.values() for e in game["card_reward"]]
    bosses = [e for game in records.values() for e in game["encounters"]
              if e["act"] == 3 and e["room_type"] == "Boss" and e["floor"] == 15]
    cards = Counter((c["id"], c["picked"]) for e in rewards for c in e["cards"])
    return dict(games=len(records), act3_entries=len(bosses), deck_at_act3_boss=mean(e["deck_size"] for e in bosses),
                offers_skips_by_act={i: [len(g), sum(e["skip"] for e in g)] for i in range(1, 4)
                                     if (g := [e for e in rewards if e["act"] == i])},
                offers_picks={k: [cards[k, False]+cards[k, True], cards[k, True]]
                              for k in sorted({c for c, _ in cards})})

def study(checkpoints):
    import rollout  # noqa: F401  Configure the public encoder before reading archived menus.
    from numeric import SCHEMA
    from policy_options import ACTIVE
    from schema13_native import library

    if SCHEMA != 13 or ACTIVE != dict(commit_smith=True) or library() is None:
        raise ValueError("Use the native Schema 13 policy with committed upgrades")
    root = MAIN.parent / "ema-eval"
    menus, sources = load_menus(root, ARCHIVES)
    results, checks, hashes = {}, {}, {}
    for pair, mode in ((EMA, "ema"), (RAW[::2], "raw"), (RAW[1::2], "raw")):
        ps = []
        for v in pair:
            checkpoint = checkpoints / f"v{v}.npz"
            hashes[v] = digest(checkpoint)
            policy = score(menus, checkpoint, mode)
            ps.append(policy)
            if mode == "ema":
                saved = read(root / f"v{v}" / "eval-protocol.json")
                errors = [abs(float(p.max()) - m[-1]) for m, p in zip(menus, policy) if m[0] == v]
                if (saved["checkpoint_sha256"] != hashes[v] or saved["weights"] != mode
                        or not errors or max(errors) > 1e-6):
                    raise ValueError(f"Could not reproduce the archived EMA probabilities at {v}")
                checks[v] = dict(menus=len(errors), max_error=max(errors))
        results[f"{mode}-{pair[0]}-{pair[1]}"] = compare(menus, *ps)
    return dict(archives=sources, checkpoints=hashes, ema_max_probability_checks=checks,
                ordinary_ema={v: observed(read(root / f"v{v}" / "choices.json")) for v in EMA},
                fixed=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("checkpoints", type=Path)
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(MAIN.parent) or args.out.exists() or args.out.suffix != ".json":
        cli.error("Use a new private report file")
    data = study(args.checkpoints)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, data)
    print(data["ema_max_probability_checks"])
    for k, v in data["fixed"].items():
        print(k, v["skip"], v["skip_seed_bootstrap95"], v["deduplicated_skip"])
