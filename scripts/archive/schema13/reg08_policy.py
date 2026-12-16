"""REG-08 retrospective on fixed REG-02 menus and verified main-run receipts."""
import gzip
import json
from pathlib import Path

from reg08_panel import (ART, EARLY, END, HISTORY, KINDS, LATE, ROOT, SWITCH, TRAIN,
                         check_resources, configure, read)


START = 20787
ORPHAN = "metrics-22293-a97e5961a42c40c9af84f73254bd292b.jsonl"


class MainHistory:
    """Exclude the abandoned 40-update suffix. Verify the survivor against retained weights."""

    def glob(self, pattern):
        return (p for p in TRAIN.glob(pattern) if p.name != ORPHAN)


def receipts(*, scoring=True):
    import numpy as np
    from win_trend import logs

    metrics, sources = {}, []
    games = np.zeros((END-START, 2), dtype=np.int64)
    history = MainHistory()
    starts = sorted(int(p.name.split("-")[1]) for p in history.glob("metrics-*-*.jsonl")
                    if START <= int(p.name.split("-")[1]) < END and p.stat().st_size)
    if not starts or starts[0] != START or len(starts) != len(set(starts)):
        raise ValueError("Missing or repeated segment")
    for a, b in zip(starts, starts[1:]+[END]):
        check_resources(scoring=scoring)
        batch, fresh, info = logs(history, a, b)
        sources.extend(info["sources"])
        for m in batch:
            v = m["version"]
            refresh = m.get("critic_refresh", {})
            if (m["behavior_version"] != v-1 or m["unique"] != 24576 or m["optimizer_steps"] != 48
                    or m["gamma"] != 1 or (v >= START+2 and metrics[v-2]["sha"] != m["behavior_sha"])
                    or (v < SWITCH and refresh) or (v >= SWITCH and (refresh.get("mode") != "local"
                        or refresh["anchors"] <= 0 or refresh["successors"] != 0))):
                raise ValueError(f"Unexpected update v{v}")
            metrics[v] = m
        for e in fresh:
            games[e["version"]-START, 0] += 1
            games[e["version"]-START, 1] += e["win"]
        del fresh
    return metrics, games, sources

def labels():
    """Recover action names in the same source order used by held_out()."""
    import numpy as np
    import rollout  # noqa: F401
    from audit_schema13 import archive_actions
    from check_policy_options import frozen
    from policy_pilot import digest
    from schema13_features import CommandHistory

    def name(state, action):
        detail = action.args.copy()
        source = {"play_card": "hand", "select_card_reward": "cards"}.get(action.kind)
        if source:
            card = next(c for c in state[source] if c["index"] == detail["card_index"])
            detail["card"] = card["id"]
        return [state["decision"], action.kind, detail]

    archive = TRAIN.parent / "ema-eval/v18583/macro-states.json"
    if digest(archive) != read(HISTORY / "manifest.json")["macro"]:
        raise ValueError("Changed macro input")
    macro = []
    for item in read(archive):
        state = item["state"]
        state["observed_history"] = CommandHistory(state["observed_history"])
        macro.append((state, archive_actions(state)))
    combat = [(s, a) for s, a in frozen() if s["decision"] == "combat_play"]
    return [[name(group[i][0], a) for a in group[i][1]]
            for group in (macro, combat) for i in np.linspace(0, len(group)-1, 128, dtype=int)]


def tv(a, b):
    return abs(a-b).sum(-1) / 2


def horizons(p, versions, lags=(2, 4, 8, 16, 128), *, menus=None, names=None):
    """Assess initial step a -> b at c = a+h. Never fill gaps by interpolation."""
    import numpy as np

    index = {v: i for i, v in enumerate(versions)}
    result = {}
    for h in lags:
        starts = [v for v in versions if v+1 in index and v+h in index]
        if not starts:
            result[h] = dict(n=0)
            continue
        a, b, c = (p[[index[v+j] for v in starts]] for j in (0, 1, h))
        step, net = tv(a, b), tv(a, c)
        back = (step + tv(b, c) - net) / 2
        # The part of the original change still present, capped per action.
        flips = a.argmax(-1) != b.argmax(-1)
        result[h] = dict(n=len(starts), starts=starts, initial=float(step.mean()),
                         returned=float(back.mean()), retained=float((step-back).mean()),
                         fraction=float(back.sum()/step.sum()) if step.sum() else None,
                         net=float(net.mean()), flips=int(flips.sum()),
                         top_returns=int((flips & (a.argmax(-1) == c.argmax(-1))).sum()))
        # Cross the two adjacent pairs. A smooth linear drift gives equal
        # same- and opposite-parity distances. Backtracking alone need not.
        matched = [j for j, v in enumerate(starts) if h > 2 and v+h-1 in index]
        if matched:
            x, y, z = a[matched], b[matched], c[matched]
            w = p[[index[starts[j]+h-1] for j in matched]]
            same = (tv(x, z)+tv(y, w))/2
            opposite = (tv(x, w)+tv(y, z))/2
            result[h]["cross"] = dict(n=len(matched), same=float(same.mean()),
                                      opposite=float(opposite.mean()))
            if names is not None and h in (8, 16):
                # Rank by the first pair only, then show all four probabilities.
                peak = abs(x-y).mean(0)
                j, k = np.unravel_index(peak.argmax(), peak.shape)
                result[h]["example"] = dict(menu=int(menus[j]), slot=int(k), label=names[menus[j]][k],
                                            means=[float(u[:, j, k].mean()) for u in (x, y, w, z)])
    return result


def repeatability(delta):
    """Sign randomization preserves each complete panel and nearby pairs together."""
    import numpy as np

    flat = delta.reshape(len(delta), -1)
    cut = len(flat)//2
    x, y = flat[:cut].mean(0), flat[cut:].mean(0)
    scale = np.linalg.norm(x)*np.linalg.norm(y)
    out = dict(half_cosine=float(x@y/scale) if scale else None,
               coherent_tv=float(abs(delta.mean(0)).sum(-1).mean()/2))
    norms = np.linalg.norm(flat, axis=1)
    if len(flat) >= 3 and (norms > 0).all():
        unit = flat/norms[:, None]
        gram = unit @ unit.T
        neighbors = np.diag(gram, 1)
        # A local pattern can change phase over a long run. Shuffle whole
        # edges in time, retaining every action, edge orientation and size.
        rng = np.random.default_rng(21618)
        order = rng.random((9999, len(flat))).argsort(axis=1)
        shuffled = gram[order[:, :-1], order[:, 1:]].mean(1)
        out.update(neighbor_cosine=float(neighbors.mean()), positive=int((neighbors > 0).sum()),
                   neighbor_tail=float((1+(shuffled >= neighbors.mean()-1e-10).sum())/10000),
                   neighbors=neighbors.tolist())
    for size in (2, 4):
        blocks = np.add.reduceat(flat, np.arange(0, len(flat), size), axis=0)
        if len(blocks) < 3:
            continue
        gram = blocks @ blocks.T
        signs = np.random.default_rng(21618).choice([-1., 1.], (9999, len(blocks)))
        null = np.einsum("ij,ij->i", signs @ gram, signs)
        observed = gram.sum()
        out[f"sign_tail_{size}"] = float((1 + (null >= observed-1e-10).sum()) / 10000)
    return out


def describe(records, cfg, names, kind, domain):
    import numpy as np
    from critic_stability import decode

    versions = [r["version"] for r in records]
    if versions != sorted(set(versions)):
        raise ValueError("Unordered or duplicate publications")
    domains, values, policies = decode(records, cfg, kind)
    keep = domains == (domain == "combat")
    menus = np.flatnonzero(keep & (np.array(cfg["lengths"]) > 1))
    p = policies[:, menus]
    starts = np.flatnonzero(np.diff(versions) == 1)
    v = np.array(versions)[starts]
    step = tv(p[starts], p[starts+1]).mean(1)
    value = values[:, keep, 0]
    rms = np.mean((value[starts+1]-value[starts])**2, axis=1)**.5
    # Use disjoint edges only for sign tests. Orient every change as even minus odd.
    edges = [int(i) for i in starts if i % 2 == 0]
    even = [i+(versions[i] % 2) for i in edges]
    odd = [i+1-(versions[i] % 2) for i in edges]
    delta = p[even]-p[odd]
    parity = repeatability(delta)
    # Most retained edges start odd. Compare against the independently reversed
    # chronological order to distinguish a parity signal from persistent drift.
    reverse = np.array([versions[i] % 2 == 0 for i in edges])
    if reverse.any() and not reverse.all():
        template = delta[~reverse].mean(0).ravel()
        held = delta[reverse].reshape(reverse.sum(), -1)
        scales = np.linalg.norm(template)*np.linalg.norm(held, axis=1)
        if (scales > 0).all():
            parity["reverse_cosines"] = (held @ template / scales).tolist()
    kinds = {}
    for j, menu in enumerate(menus):
        for k, (_, action, _) in enumerate(names[menu]):
            kinds.setdefault(action, []).append(delta[:, j, k])
    by_action = {key: dict(slots=len(items), mean_abs=float(np.abs(items).mean()),
                           even_minus_odd=float(np.mean(items))) for key, items in kinds.items()}
    split = len(delta)//2
    left, right = delta[:split].mean(0), delta[split:].mean(0)
    examples = []
    # Pick one action per menu on the first half, report the second half unchanged.
    for j in np.argsort(-abs(left).max(-1), kind="stable")[:5]:
        k = int(abs(left[j]).argmax())
        examples.append(dict(menu=int(menus[j]), slot=k, label=names[menus[j]][k],
                             first=float(left[j, k]), second=float(right[j, k]),
                             even=float(p[even, j, k].mean()), odd=float(p[odd, j, k].mean()),
                             swings_10pp=int((abs(delta[:, j, k]) >= .1).sum()),
                             flips=int(((p[even, j].argmax(-1) == k) !=
                                        (p[odd, j].argmax(-1) == k)).sum())))
    return dict(menus=len(menus), pairs=len(starts), disjoint=len(edges), mean_tv=float(step.mean()),
                value_rms=float(rms.mean()), top_changed=float((p[starts].argmax(-1) !=
                                                               p[starts+1].argmax(-1)).mean()),
                steps={int(t): float(s) for t, s in zip(v, step)}, examples=examples,
                parity=parity, by_action=by_action, lags=horizons(p, versions, menus=menus, names=names))


def panels(records, cfg, names):
    return {f"{kind}_{domain}": describe(records, cfg, names, kind, domain)
            for kind in KINDS for domain in ("combat", "macro")}


def load_scores(folder, metrics):
    from policy_pilot import digest

    baseline = read(ROOT / "docs/evidence/critic-stability-v21228.json")
    old = read(HISTORY / "manifest.json")
    if digest(HISTORY / "manifest.json") != baseline["manifest"]:
        raise ValueError("Changed REG-02 manifest")
    paths = [HISTORY / f"v{v}.json" for v in range(21164, 21229)]
    if [digest(p) for p in paths] != baseline["files"]:
        raise ValueError("Changed REG-02 panel")
    cfg = read(folder / "manifest.json")
    if any(cfg.get(k) != old[k] for k in ("domains", "lengths", "macro", "combat", "actor", "ema")):
        raise ValueError("Different panel")
    records = [read(p) for p in paths]
    for v in [i+j for i in EARLY+LATE for j in (0, 1)]:
        row = json.loads(gzip.decompress((folder / f"v{v}.json.gz").read_bytes()))
        if row["version"] != v:
            raise ValueError("Wrong saved version")
        records.append(row)
    for r in records:
        m = metrics[r["version"]-1]
        if m["sha"] != r["sha"] or m["behavior_sha"] != r["behavior"]:
            raise ValueError("Unverified scores")
    return cfg, records[:65], records[65:73], records[73:]


def paired_ema(metrics):
    from policy_pilot import digest

    baseline, results = None, {}
    for v in (21293, 22293, 24596):
        folder = TRAIN.parent / f"ema-eval/v{v}"
        protocol = read(folder / "eval-protocol.json")
        if (protocol.pop("checkpoint_sha256") != metrics[v-1]["sha"] or protocol["weights"] != "ema"
                or protocol["policy_options"] != {"commit_smith": True} or protocol["seeds"] != 192):
            raise ValueError("Unexpected EMA evaluation")
        del protocol["checkpoint"]
        episodes = read(folder / "receipts.json")
        current = {e["seed"]: e["win"] for e in episodes}
        if len(episodes) != 192 or len(current) != 192:
            raise ValueError("Invalid EMA panel")
        if baseline is None:
            baseline, reference = current, protocol
        if reference != protocol or current.keys() != baseline.keys():
            raise ValueError("Unmatched evaluations")
        results[v] = dict(wins=sum(current.values()), added=sum(current[k] and not baseline[k] for k in current),
                          lost=sum(baseline[k] and not current[k] for k in current),
                          receipts=digest(folder / "receipts.json"))
    return results


def trends(metrics, games, post):
    import numpy as np
    from win_trend import interval

    def period(a, b):
        rows = [metrics[v] for v in range(a, b) if "approximate_kl" in metrics[v]]
        n, wins = games[a-START:b-START].sum(0)
        return dict(start=a, stop=b, games=int(n), wins=int(wins), diagnostics=len(rows),
                    odd=sum(m["version"] % 2 for m in rows),
                    **{k: float(np.mean([m[k] for m in rows]))
                       for k in ("combat_approximate_kl", "macro_approximate_kl",
                                 "combat_clip_fraction", "macro_clip_fraction")})

    windows = [period(a, a+768) for a in range(SWITCH-768, END-767, 768)]
    before = games[SWITCH-768-START:SWITCH-START]
    for w in windows[1:]:
        after = games[w["start"]-START:w["stop"]-START]
        w["change_vs_before_95"] = interval(before, after, 32, 10000, SWITCH)
    # Regular grid only. Count fresh games in the 128 updates *after* each pair.
    starts = list(range(21631, END-128, 128))
    counts = np.array([games[v+1-START:v+129-START].sum(0) for v in starts])
    rate = counts[:, 1]/counts[:, 0]
    corr = {}
    for key, block in post.items():
        x = np.array([block["steps"][v] for v in starts])
        corr[key] = dict(level=float(np.corrcoef(x, rate)[0, 1]),
                         differences=float(np.corrcoef(np.diff(x), np.diff(rate))[0, 1]))
    return dict(windows=windows, following_starts=starts, games_wins=counts.tolist(),
                correlations=corr, ema_192=paired_ema(metrics))


def report(folder):
    from critic_timeline import movement

    metrics, games, sources = receipts(scoring=False)
    cfg, dense, before, after = load_scores(folder, metrics)
    check_resources(scoring=False)
    names = labels()
    if [len(row) for row in names] != cfg["lengths"]:
        raise ValueError("Changed legal menu")
    old = read(ROOT / "docs/evidence/critic-timeline-v21618.json")
    for i, snap in enumerate(old["snapshots"]):
        for kind in KINDS:
            if movement(before[2*i:2*i+2], cfg, kind) != snap[kind]:
                raise ValueError("Failed to reproduce archived adjacent policy scores")
    post = panels(after, cfg, names)
    check_resources(scoring=False)
    return dict(sources=sources, excluded=ORPHAN, fixture=old["fixture"],
                dense=panels(dense, cfg, names), near=panels(before, cfg, names), post=post,
                trends=trends(metrics, games, post))


def followed(folder, cfg):
    """Reconcile a separately authorized consecutive series with its completed log prefix."""
    from critic_stability import check_sequence
    from decision_training import segment

    start, count = cfg["first"], cfg["count"]
    path = TRAIN / cfg["metrics"]
    if path.parent != TRAIN or not path.name.startswith("metrics-") or not 17 <= count <= 65:
        raise ValueError("Invalid collection manifest")
    old = read(HISTORY / "manifest.json")
    if any(cfg[k] != old[k] for k in ("domains", "lengths", "macro", "combat", "actor", "ema")):
        raise ValueError("Different panel")
    records = [json.loads(gzip.decompress((folder / f"v{v}.json.gz").read_bytes()))
               for v in range(start, start+count)]
    check_sequence(records, cfg)
    rows, digest = segment(path, int(path.name.split("-")[1]), start+count-1)
    for row, m in zip(records, (r for r in rows if r["version"] >= start-1), strict=True):
        if (m["version"]+1 != row["version"] or m["sha"] != row["sha"]
                or m["behavior_sha"] != row["behavior"] or m["behavior_version"] != row["version"]-2
                or m["critic_refresh"]["mode"] != "local"):
            raise ValueError("Receipt mismatch")
    return dict(first=start, count=count, prefix=digest, consecutive=panels(records, cfg, labels()))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.folder.resolve().parent != ART.resolve():
        parser.error("Use a panel folder directly under artifacts")
    configure()
    # File aggregation only. All inference is isolated in the exclusive reader.
    check_resources(scoring=False)
    config = read(args.folder / "manifest.json")
    data = followed(args.folder, config) if "first" in config else report(args.folder)
    with (args.folder / "result.json").open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
