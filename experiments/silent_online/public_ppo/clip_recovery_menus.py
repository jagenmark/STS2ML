"""REG-04 fixed menus. Recover only the ordinary two-option rest site from saved inputs."""
from base64 import b64decode
from collections import Counter
import hashlib
from math import sinh
import pickle

import numpy as np

from clip_strength_report import MAIN, START, digest, read, require
from strategy_probe import digest_row


def integer(token, key):
    from schema10_features import transform
    from schema12_features import FIELD_INDEX
    x = float(token["fields"][FIELD_INDEX[key]])
    value = round(sinh(x-1))
    require(x == np.float32(transform(value)), f"Invalid {key} field")
    return value


def rest_case(raw, first_doc, template):
    """The auxiliary buffer only retained the board and first action. Reject other menus."""
    from schema13_features import ROLE_IDS, decode

    domain, _, _, board = decode(raw)
    roles = board["ids"][:, 0]
    if roles[0] != ROLE_IDS["phase/rest_site"]:
        return None
    options, docs, prior = template
    if board[roles == ROLE_IDS["macro_choice"]].tobytes() != options:
        return False
    require(domain == 0 and roles[1] == ROLE_IDS["player"] and first_doc == docs[0],
            "Unexpected rest binding")
    act, hp, maximum = integer(board[0], "act"), integer(board[1], "hp"), integer(board[1], "max_hp")
    require(1 <= act <= 3 and 0 < hp <= maximum, "Bad public rest context")
    return (raw, docs, prior), act, hp / maximum


def rest_template():
    """Use only the pinned public trajectory cache, never an arbitrary pickle or a game host."""
    from audit_schema13 import ROOT, CACHE_SHA, encode
    from schema13_features import ROLE_IDS, decode

    template = None
    checked = 0
    with (ROOT / "pimc-tuning-v16916/inputs.pkl").open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == CACHE_SHA, "Changed template source")
        stream.seek(0)
        while stream.peek():
            (state, actions), _ = pickle.load(stream)
            if state["decision"] != "rest_site":
                continue
            require([v["option_id"] for v in state["options"]] == ["HEAL", "SMITH"] and
                    all(v["is_enabled"] for v in state["options"]) and
                    [(a.kind, a.args) for a in actions] == [("choose_option", {"option_index": j})
                                                           for j in (0, 1)], "Unexpected template")
            raw, docs, prior = encode(state, actions)
            board = decode(raw)[3]
            if template is None:
                options = board[board["ids"][:, 0] == ROLE_IDS["macro_choice"]].tobytes()
                template = options, docs, prior
            rebuilt, act, fraction = rest_case(raw, docs[0], template)
            require(rebuilt[1] == docs and np.array_equal(rebuilt[2], prior) and
                    act == state["context"]["act"] and fraction == state["player"]["hp"]/state["player"]["max_hp"],
                    "Rest template failed reconstruction")
            checked += 1
    require(checked == 10, "Incomplete template controls")
    return template


def rest_panel(pins):
    template = rest_template()
    selected, skipped, seen = [], Counter(), set()
    for v in sorted(pins):
        for actor in pins[v]["actors"]:
            for lane in actor["lanes"]:
                if not lane or lane["ep"].get("replayed"):
                    continue
                ep = lane["ep"]
                require(ep["source"] == ep["seed"], "Non-fresh lane")
                for raw, action, floor, *_ in lane["aux_backfill"]:
                    case = rest_case(b64decode(raw, validate=True), b64decode(action, validate=True), template)
                    if case is None:
                        continue
                    if case is False:
                        skipped[v] += 1
                        continue
                    uid = (ep["seed"], floor)
                    require(uid not in seen, "Repeated seed and floor in fixed panel")
                    seen.add(uid)
                    selected.append((*case, ep["seed"], v))
    require(selected, "Empty rest panel")
    return selected, dict(skipped)


def probabilities(weights, panel):
    from schema13_model import infer_numpy
    scores = np.concatenate([infer_numpy(weights, panel[j:j+8]) for j in range(0, len(panel), 8)])
    require(scores.shape == (len(panel), 2) and np.isfinite(scores).all(), "Bad SMITH scores")
    delta = scores[:, 0].astype(float) - scores[:, 1]
    return np.exp(-np.logaddexp(0., delta))


def probes(records, trial, lab):
    for rec in records:
        v = rec["version"]
        yield f"main-{v}", MAIN, v, rec["weights"]["current"]["sha256"]
        if v == START:
            yield f"main-{v-1}", MAIN, v-1, rec["weights"]["previous"]["sha256"]
    for tag in "AB":
        folder = lab / tag / "train"
        mid = read(folder / "boundary-22016.json")
        endpoint = trial[tag]["endpoint"]
        for key, offset in (("current", 0), ("previous", 1)):
            pin = mid["weights"][key]
            v = pin["version"]
            yield f"{tag}-{v}", folder, v, pin["sha256"]
            v = endpoint["version"]-offset
            yield f"{tag}-{v}", lab / ("selected-"+tag), v, endpoint[key]


def paired_change(before, after, seeds):
    """Keep all positions from a seed together. Retain the per-menu estimand."""
    require(len(before) == len(after) == len(seeds), "Unpaired menus")
    _, index, n = np.unique(seeds, return_inverse=True, return_counts=True)
    require(len(n) > 1, "Need multiple seeds")
    delta = np.asarray(after) - np.asarray(before)
    totals = np.bincount(index, weights=delta)
    rng = np.random.default_rng(21618)
    samples = []
    for _ in range(20):
        counts = rng.multinomial(len(n), np.full(len(n), 1/len(n)), size=1000)
        samples.extend((counts @ totals) / (counts @ n))
    return dict(delta_pp=float(delta.mean())*100, higher_seeds=int((totals > 0).sum()),
                cluster95_pp=(100*np.quantile(samples, [.025, .975])).tolist())


def menu_audit(pins, records, trial, lab):
    from policy_options import ACTIVE
    from prior_withdrawal import BASE, read as priors
    from schema13_model import load_weights
    from strategy_history import EVIDENCE, identities, natural_panel, natural_scores

    require(ACTIVE == {"commit_smith": True}, "Expected binding Smith only")
    rests, skipped = rest_panel(pins)
    panel, acts, hp, seeds, versions = zip(*rests)
    act, health = np.asarray(acts), np.asarray(hp)
    groups = dict(all=act > 0, act1=act == 1, act2=act == 2, act3=act == 3,
                  act2_high=(act == 2) & (health >= 2/3) & (health < .9), low=health < 1/3)
    groups.update({str(v): np.asarray(versions) == v for v in sorted(pins)})
    counts = {k: [int(mask.sum()), len(set(np.asarray(seeds)[mask]))] for k, mask in groups.items()}
    require(all(n and s for n, s in counts.values()), "Missing rest subset")
    drafts, _, meta = natural_panel(identities()[1])
    archived = read(EVIDENCE / "strategy-history-v21618.json")["natural"]
    require(meta["input_sha256"] == archived["input_sha256"], "ARCH-08 input changed")
    indices = [(i, keys.index("skip")) for i, (a, kind, keys, *_) in enumerate(drafts)
               if a < 3 and kind == "card_reward"]
    require(len(indices) == 49, "Different ARCH-08 draft subset")
    result = dict(panel_sha256=hashlib.sha256("".join(map(digest_row, panel)).encode()).hexdigest(),
                  excluded_rest=skipped, rest_menus_seeds=counts, columns=[*groups, "skip_act12"],
                  arch08=meta["input_sha256"], models={}, ema_vs_pause={})
    baseline = None
    for name, folder, v, sha in probes(records, trial, lab):
        path = folder / f"v{v}.npz"
        require(digest(path) == sha, f"Changed weights at {name}")
        row = result["models"][name] = dict(sha256=sha)
        with np.load(path, allow_pickle=False) as archive:
            require(priors(archive) == BASE and int(archive["ema_steps"]) == v*48, "Unexpected priors or EMA")
            for mode in ("raw", "ema"):
                weights = load_weights(archive, ema=mode == "ema")
                smith = probabilities(weights, panel)
                draft = natural_scores(weights, drafts)
                skip = np.mean([draft[i][0][j] for i, j in indices])
                row[mode] = [float(smith[mask].mean()) for mask in groups.values()] + [float(skip)]
                if mode == "ema" and v == START:
                    baseline = smith
                if mode == "ema" and v > START and (v == 22016 or v == trial[name[0]]["endpoint"]["version"]):
                    require(baseline is not None, "Missing initial EMA")
                    result["ema_vs_pause"][name] = paired_change(baseline, smith, seeds)
                if name == "main-18583" and mode == "ema":
                    err = max(abs(value-item[4]) for (_, value), item in zip(draft, drafts, strict=True))
                    require(err < 1e-5, "Reference EMA value mismatch")
                    result["arch08_max_error"] = float(err)
    return result
