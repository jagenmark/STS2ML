"""Cross-check frozen Schema 13 comparisons against the actual training log."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np

from decision_report import load_panel
from policy_pilot import MAIN, digest, paired, paired_win_summary, read, validate, write
from win_trend import counts, STAGES


PAIRS = ((20096, 20352, 91000), (20224, 20480, 92024))
CONDITIONS = ("schema", "weights", "act_list", "panel", "rng_entropy", "max_episode", "search_gamma",
              "host_sha256", "actor_dll_sha256", "policy_options")
RECEIPT = ("seed", "status", "steps", "act", "act1_name", "act_floor", "floor", "floors",
           "reached_a1_boss", "a1", "a2", "win", "source", "start_floor")


def verify_weights(folder, versions, train=MAIN):
    """Check both publication of v and its use by the one-generation-lagged actors."""
    required = {v+i for v in versions for i in (-1, 1)}
    segments = sorted((int(p.name.split("-")[1]), p) for p in train.glob("metrics-*-*.jsonl")
                      if p.stat().st_size)
    rows = {}
    for i, (start, path) in enumerate(segments):
        end = segments[i+1][0] if i+1 < len(segments) else max(required)+1
        wanted = {v for v in required if start <= v < end}
        if not wanted:
            continue
        with path.open("rb") as f:
            for line in f:
                m = json.loads(line)
                v = m["version"]
                if v in wanted:
                    if v in rows:
                        raise ValueError(f"Duplicate update {v}")
                    rows[v] = m
                if v >= max(wanted):
                    break
    if rows.keys() != required:
        raise ValueError("Missing PPO weight records")
    hashes = {}
    for v in versions:
        sha = digest(folder / f"v{v}.npz")
        if (rows[v-1]["sha"] != sha or rows[v+1]["behavior_version"] != v
                or rows[v+1]["behavior_sha"] != sha):
            raise ValueError(f"Wrong published or behavior weights for v{v}")
        hashes[v] = sha
    return hashes


def same(a, b, fields):
    for k in fields:
        if k not in a or k not in b or a[k] != b[k]:
            raise ValueError(f"Different or absent condition {k}")


def check_standard(cfg, weights):
    same(cfg, dict(schema=13, weights=weights, act_list="seeded", panel="TIME1129_EVAL",
                   rng_entropy=[21129, 2, "index"], max_episode=3000, search_gamma=None,
                   policy_options=dict(commit_smith=True)),
         ("schema", "weights", "act_list", "panel", "rng_entropy", "max_episode",
          "search_gamma", "policy_options"))
    if not cfg.get("host_sha256") or not cfg.get("actor_dll_sha256"):
        raise ValueError("Missing host or actor identity")


def load_blocks(lab, version, sha, first, n, block=128):
    if n <= 0 or n % block:
        raise ValueError("Require complete groups")
    rows, reference = [], None
    for start in range(first, first+n, block):
        folder = lab / f"pair-{version}-{start}"
        cfg, panel = load_panel(folder)
        check_standard(cfg, "raw")
        if (cfg["checkpoint_sha256"] != sha or cfg["seed_start"] != start or cfg["seeds"] != block
                or cfg["action_selection"] != {"sample": [1., 1.]} or "swap" in cfg
                or not cfg.get("source") or not cfg.get("runtime_sha256")):
            raise ValueError(f"Wrong panel in {folder}")
        if reference is not None:
            same(reference, cfg, (reference.keys() | cfg.keys()) - {"seed_start"})
        else:
            reference = cfg
        rows.extend(panel["sample"])
    validate(rows, dict(first=first, seeds=n))
    return reference, rows


def summary(rows):
    stages = np.array([counts(e) for e in rows], dtype=int)
    if (stages[:, 1:] > stages[:, :-1]).any():
        raise ValueError("Impossible progression")
    result = dict(counts=stages.sum(0).tolist(), caps=sum(e["status"] == "step_limit" for e in rows),
                  steps=sum(e["steps"] for e in rows), mean_floor=mean(e["floor"] for e in rows))
    if "choices" in rows[0]:
        actions = Counter()
        for e in rows:
            actions.update(e["choices"])
        result["choices"] = dict(actions)
        result["boss_decisions"] = [
            sum(any(b["key"] == [3, idx] for b in e["bosses"]) for e in rows) for idx in (15, 16)
        ]
    return result


def boss_pairs(a, b):
    """Describe resources in paired games that both reached the same opening enemy.

    Reaching a room and receiving a playable combat turn are distinct. These
    summaries condition on both games surviving to the first combat menu.
    """
    def entries(group):
        out = {}
        for e in group:
            for fight in e["bosses"]:
                act, floor = fight["key"]
                if act == 3 and floor not in (15, 16):
                    raise ValueError(f"Unknown Act 3 boss floor {floor}")
                stage = act if act < 3 else floor - 12
                key = e["seed"], stage
                if key in out:
                    raise ValueError(f"Repeated boss opening {key}")
                out[key] = (fight, counts(e)[stage if stage < 3 else stage+1])
        return out

    x, y = entries(a), entries(b)
    result = {}
    for stage, name in enumerate(("act1", "act2", "boss1", "boss2"), 1):
        keys = sorted(k for k in x.keys() & y.keys() if k[1] == stage)
        both = [k for k in keys if x[k][0]["enemy"] and x[k][0]["enemy"] == y[k][0]["enemy"]]
        record = dict(both_acted=len(keys), same_enemy=len(both))
        if both:
            for label, group in (("old", x), ("new", y)):
                record[label] = dict(mean_hp=mean(group[k][0]["hp"] for k in both),
                                     mean_potions=mean(group[k][0]["potions"] for k in both),
                                     cleared=sum(group[k][1] for k in both))
        result[name] = record
    return result


def compare(rows_a, rows_b):
    """Save paired outcomes in seed order so the comparisons are independently recoverable."""
    delta = paired_win_summary(rows_a, rows_b)
    a, b = [sorted(rows, key=lambda e: e["seed"]) for rows in (rows_a, rows_b)]
    n = len(a)
    for rows in a, b:
        first = int(rows[0]["seed"].split("_")[-1])
        validate(rows, dict(first=first, seeds=n))
    def stages(rows):
        return "".join(str(int(sum(counts(e))-1)) for e in rows)
    return dict(first=first, games=n, old=summary(a), new=summary(b), paired=delta, bosses=boss_pairs(a, b),
                old_stage=stages(a), new_stage=stages(b))


def combined(groups):
    """Stratify the paired bootstrap by checkpoint pair with disjoint seed indices."""
    seeds, old, new = set(), [], []
    rng = np.random.default_rng(20570)
    samples = np.zeros(20_000)
    if len({len(a) for a, _ in groups}) != 1:
        raise ValueError("Expected equal-weight groups")
    for a, b in groups:
        if seeds.intersection(e["seed"] for e in a):
            raise ValueError("Overlapping paired seed ranges")
        seeds.update(e["seed"] for e in a)
        obs = paired_win_summary(a, b)
        p, q = obs["gained"] / len(a), obs["lost"] / len(a)
        same_outcome = (len(a) - obs["gained"] - obs["lost"]) / len(a)
        draws = rng.multinomial(len(a), [p, q, same_outcome], size=len(samples))
        samples += draws[:, 0] - draws[:, 1]
        old.extend(a)
        new.extend(b)
    result = paired_win_summary(old, new)
    result["bootstrap95"] = np.quantile(samples / len(old), [.025, .975]).tolist()
    return dict(paired=result, old=summary(old), new=summary(new), bosses=boss_pairs(old, new))

def verify_motor(original, rerun, sha):
    cfg, a = load_panel(original)
    now, b = load_panel(rerun)
    check_standard(cfg, "ema")
    same(cfg, now, (*[k for k in CONDITIONS if k != "host_sha256"],
                    "action_selection", "checkpoint_sha256", "seed_start", "seeds", "block", "lanes"))
    if (cfg["checkpoint_sha256"] != sha or cfg["action_selection"] != {"sample": [1., 1.]}
            or cfg["seed_start"] != 0 or cfg["seeds"] != 192 or "swap" in cfg or "swap" in now):
        raise ValueError("Wrong reference panel")
    differences = []
    for x, y in zip(a["sample"], b["sample"], strict=True):
        same(x, y, (x.keys() | y.keys()) - {"choices"})
        for key in x["choices"].keys() | y["choices"].keys():
            old, new = x["choices"].get(key), y["choices"].get(key)
            if old != new:
                if key not in ("macro_top_sum", "fight_top_sum"):
                    raise ValueError(f"Changed action counts for {x['seed']}")
                differences.append(dict(seed=x["seed"], metric=key, old=old, new=new))
    changed = [key for key, value in cfg["source"].items() if now["source"].get(key) != value]
    return now, b["sample"], dict(old_host=cfg["host_sha256"], new_host=now["host_sha256"],
                                  changed_source=changed, receipt_matches=len(b["sample"]),
                                  probability_sum_changes=differences)


def check_trial(folder, archive, reference, hashes):
    cfg, arms = load_panel(folder)
    check_standard(cfg, "ema")
    same(cfg, reference, (*CONDITIONS, "runtime_sha256", "seed_start", "seeds", "block", "lanes"))
    saved = read(archive / "eval-protocol.json")
    same(cfg, saved, (*CONDITIONS, "checkpoint_sha256", "seed_start", "seeds"))
    if (saved["action_selection"] != "sample" or saved["long_diagnostic"]
            or cfg["action_selection"] != {"control": [1., 1.], "draft": [1., 1.]}
            or cfg["checkpoint_sha256"] != hashes[20630] or cfg["swap"]["sha256"] != hashes[19903]
            or cfg["swap"]["phase"] != "card_reward"):
        raise ValueError("Wrong draft crossover")
    same(reference["source"], cfg["source"], reference["source"])
    baseline = read(archive / "receipts.json")
    validate(baseline, dict(first=0, seeds=192))
    for x, y in zip(sorted(baseline, key=lambda e: e["seed"]), arms["control"], strict=True):
        same(x, y, RECEIPT)
    for name, rows in arms.items():
        for r in rows:
            c = r["choices"]
            if (r["phases"].get("card_reward", 0) != c.get("reward_menus", 0)
                    or name == "control" and c.get("reward_top_changed", 0)):
                raise ValueError("Unexpected reward coverage")
    return arms, dict(protocol=digest(folder / "manifest.json"),
                      control_matches=len(baseline), archived_receipts=digest(archive / "receipts.json"),
                      **compare(arms["control"], arms["draft"]))


def raw(lab, hashes, n):
    results, groups, reference = [], [], None
    for v, w, start in PAIRS:
        twins = []
        for version in (v, w):
            cfg, rows = load_blocks(lab, version, hashes[version], start, n)
            if reference is None:
                reference = cfg
            else:
                same(reference, cfg, (reference.keys() | cfg.keys()) - {"checkpoint", "checkpoint_sha256", "seed_start"})
            twins.append(rows)
        groups.append(twins)
        results.append(dict(versions=[v, w], **compare(*twins)))
    return dict(pairs=results, combined=combined(groups),
                conditions={k: v for k, v in reference.items()
                            if k not in ("checkpoint", "checkpoint_sha256", "seed_start", "seeds", "runtime")})


def split_effects(original, new_macro, new_combat, newer):
    """Average each policy replacement over both choices of the other policy."""
    arms = [sorted(rows, key=lambda e: e["seed"]) for rows in (original, new_macro, new_combat, newer)]
    for arm in arms[1:]:
        paired(arms[0], arm)  # check duplicate/mismatched seeds and opening map
    samples = np.array([[counts(e) for e in arm] for arm in arms], float)
    result = {}
    for i, stage in enumerate(STAGES[1:], 1):
        a, b, c, d = samples[:, :, i]
        result[stage] = {}
        for label, delta in (
            ("combat", (c-a+d-b)/2), ("macro", (b-a+d-c)/2),
            ("macro_minus_combat", b-c), ("interaction", d-c-b+a),
        ):
            values, freq = np.unique(delta, return_counts=True)
            draws = np.random.default_rng(20570).multinomial(len(a), freq / len(a), 20_000)
            bounds = np.quantile((draws @ values) / len(a), [.025, .975])
            result[stage][label] = dict(delta=float(delta.mean()), bootstrap95=bounds.tolist())
    return result


def mixed_trial(folder, reference, hashes, old, new):
    cfg, arms = load_panel(folder)
    same(cfg, reference, (*CONDITIONS, "runtime_sha256", "seed_start", "seeds", "block", "lanes"))
    same(reference["source"], cfg["source"], reference["source"])
    if (cfg["action_selection"] != {"base_combat": [1., 1.], "donor_combat": [1., 1.]}
            or cfg["checkpoint_sha256"] != hashes[19903] or cfg["swap"]["sha256"] != hashes[20630]
            or cfg["swap"]["phase"] != "outside_combat"):
        raise ValueError("Wrong combat/macro crossover")
    for rows in arms.values():
        for r in rows:
            c = r["choices"]
            if c.get("macro_from_donor", 0) != c.get("macro", 0):
                raise ValueError("Missed macro decisions in crossover")
    # The base model is v19903. Only the named combat model receives combat choices.
    new_macro, new_combat = arms["base_combat"], arms["donor_combat"]
    return dict(protocol=digest(folder / "manifest.json"),
                change_macro=compare(old, new_macro), change_combat=compare(old, new_combat),
                effects=split_effects(old, new_macro, new_combat, new))


def report(lab, n, *, mixed=False):
    hashes = verify_weights(lab / "checkpoints", (19903, 20096, 20224, 20352, 20480, 20630))
    ref, old, engines = verify_motor(lab.parent / "migration-19926/smith", lab / "motor-v19903", hashes[19903])
    arms, trial = check_trial(lab / "draft-20630", MAIN.parent / "ema-eval/v20630", ref, hashes)
    out = dict(stages=STAGES, weights=hashes, engines=engines, ema=compare(old, arms["control"]), draft=trial)
    if mixed:
        out["mixed"] = mixed_trial(lab / "mix-20630", ref, hashes, old, arms["control"])
    if n:
        out["raw"] = raw(lab, hashes, n)
        same(out["raw"]["conditions"], ref, ("actor_dll_sha256", "host_sha256", "runtime_sha256", "source"))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--per-pair", type=int, default=1024, choices=range(0, 1025, 128))
    cli.add_argument("--mixed", action="store_true", help="Also audit the two combat/macro hybrids")
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(MAIN.parent) or args.out.exists() or args.out.suffix != ".json":
        cli.error("Use a new private report file")
    data = report(args.lab, args.per_pair, mixed=args.mixed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, data)
    for key in ("ema", "draft", "raw"):
        if key in data:
            r = data[key]["combined"] if key == "raw" else data[key]
            print(key, r["old"]["counts"], r["new"]["counts"], r["paired"])
    if "mixed" in data:
        print("mixed", data["mixed"]["effects"]["win"])
