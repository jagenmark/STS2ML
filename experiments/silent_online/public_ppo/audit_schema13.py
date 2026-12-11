"""Reproduce the December policy audit on frozen local inputs. CPU only, no game host."""

from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import pickle
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3] / "artifacts"
MAIN = ROOT / "public-ppo-schema13-v114-main"
CACHE_SHA = "4ce75d76506f3503e1122f0f4b22b5b11a97729f4b389375b7015af017a5a910"


def archive_actions(state):
    # Match the rollout's legal_view and duplicate-purchase filter on macro inputs.
    from rollout import legal_view
    from sts2rl.merchant import PendingRelicPurchase

    actions = legal_view(SimpleNamespace(_observation_digest=lambda: "audit"), state, [], 0)
    if state["decision"] == "shop":
        memory = PendingRelicPurchase()
        memory.paid = {i: (name, price) for i, name, price in state["macro_context"]["paid_relics"]}
        actions = [a for a in actions if memory.corrected_view(state, a) is None]
    return actions


def encode(state, actions):
    from numeric import encode

    return encode(state, actions, canonical=True, schema=13)[:3]


def first_elite(state):
    """Minimum visible Monster rooms on a path reaching its first elite, per choice."""
    nodes = {(n["row"], n["col"]): n for row in state["map_rows"] for n in row}

    @lru_cache(None)
    def visit(row, col):
        node = nodes.get((row, col))
        if not node:
            return None
        if node["type"] == "Elite":
            return 0
        children = [visit(c["row"], c["col"]) for c in node.get("children", [])]
        best = min((n for n in children if n is not None), default=None)
        return None if best is None else best + int(node["type"] == "Monster")

    return [visit(c["row"], c["col"]) for c in state["choices"]]


def route_probe(state, actions):
    # Fixed counterfactual on the first branching map in the archived trajectory.
    # No claim that the map generator would produce the altered map.
    other = deepcopy(state)
    nodes = {(n["row"], n["col"]): n for row in other["map_rows"] for n in row}
    early, late = nodes[2, 6], nodes[8, 6]
    assert (early["type"], late["type"]) == ("Unknown", "Monster")
    early["type"], late["type"] = late["type"], early["type"]
    before, after = encode(state, actions), encode(other, actions)
    return dict(min_monsters_before=first_elite(state), min_monsters_after=first_elite(other),
                same_model_input=before[:2] == after[:2] and before[2].tobytes() == after[2].tobytes())


def trajectory(weights):
    import numpy as np
    from schema13_model import infer

    changes = {name: Counter() for name in ("no_kind", "no_position", "neither")}
    route = None
    total = max_actions = 0
    with (ROOT / "pimc-tuning-v16916/inputs.pkl").open("rb") as stream:
        # Restrict deserialization to the original local benchmark fixture.
        if hashlib.file_digest(stream, "sha256").hexdigest() != CACHE_SHA:
            raise ValueError("Unexpected trajectory cache")
        stream.seek(0)
        while stream.peek():
            (state, actions), _ = pickle.load(stream)
            if len(actions) < 2:
                continue
            max_actions = max(max_actions, len(actions))
            if state["decision"] == "map_select" and route is None:
                route = route_probe(state, actions)
            if state["decision"] != "combat_play":
                continue
            total += 1
            board, choices, prior = encode(state, actions)
            position = np.array([-0.015 * j for j in range(len(actions))], np.float32)
            kind = np.array([{"play_card": 1.2, "end_turn": -1.2, "use_potion": -0.15}.get(a.kind, 0)
                             for a in actions], np.float32)
            np.testing.assert_allclose(prior, kind + position, atol=2e-7)
            variants = [prior, position, kind, np.zeros_like(prior)]
            picks = infer(weights, [(board, choices, p) for p in variants]).argmax(axis=1)
            for counts, pick in zip(changes.values(), picks[1:], strict=True):
                if pick != picks[0]:
                    counts[f"{actions[picks[0]].kind} -> {actions[pick].kind}"] += 1
    return dict(multi_combat=total, changed_top_action=changes, max_menu_all_phases=max_actions, route=route)


def reward_order(state, weights):
    """Reverse offers and map the new order back to the original physical cards."""
    import numpy as np
    from schema13_model import infer
    from ppo_actor import distribution

    cards = state["cards"]
    slots = [c["index"] for c in cards]
    flip = dict(zip(slots, reversed(slots), strict=True))
    changed = dict(state, cards=[dict(c, index=flip[c["index"]]) for c in reversed(cards)])

    def predict(s, reverse):
        actions = archive_actions(s)
        board, choices, prior = encode(s, actions)
        logits = infer(weights, [(board, choices, prior), (board, choices, np.zeros_like(prior))])
        keys = []
        for action in actions:
            args = action.args.copy()
            if reverse and "card_index" in args:
                args["card_index"] = flip[args["card_index"]]
            keys.append((action.kind, tuple(sorted(args.items()))))
        assert len(set(keys)) == len(keys)
        return keys, logits

    original, scores = predict(state, False)
    reordered, alt = predict(changed, True)
    assert set(original) == set(reordered)
    alt = alt[:, [reordered.index(k) for k in original]]
    for a, b in zip(scores, alt, strict=True):
        yield int(a.argmax() != b.argmax()), float(abs(distribution(a) - distribution(b)).sum() / 2)
    # Control for the numeric 'index' feature. Reverse the list and the action order
    # again, now preserving each card's original ID *and* index. Compare without prior.
    keys, control = predict(dict(state, cards=list(reversed(cards))), False)
    aligned = control[1, [keys.index(k) for k in original]]
    yield (int(scores[1].argmax() != aligned.argmax()),
           float(abs(distribution(scores[1]) - distribution(aligned)).sum() / 2))


def logged_choices(folder, receipts):
    """Undo only the position prior on logged probabilities, accounting for rounding."""
    import numpy as np

    totals = {}
    examples = []
    smith_visits = []
    factors = np.exp(0.015 * np.arange(1025))
    for receipt in receipts:
        path = folder / "routes" / (receipt["seed"] + ".json")
        route = json.loads(path.read_bytes())
        for act in route["acts"].values():
            for visit in act["visits"]:
                previous_smith = False
                cancels = 0
                for step in visit.get("steps", []):
                    menu = route["menus"][step["menu"]]
                    picked = menu["options"][step["pick"]]
                    if previous_smith and menu["phase"] == "card_select" and picked["kind"] == "skip_select":
                        cancels += 1
                    previous_smith = menu["phase"] == "rest_site" and picked.get("id") == "SMITH"
                    n = len(menu["options"])
                    if n < 2:
                        continue
                    p = np.asarray(step["p"])
                    assert p.shape == (n,)
                    count = step.get("count", 1)
                    phase = menu["phase"]
                    c = totals.setdefault(phase, Counter())
                    c["decisions"] += count
                    c["max_size"] = max(n, c["max_size"])
                    if n >= 64:
                        c["large"] += count
                    # The logger rounds p to seven decimal places. Add slack for
                    # FP32 addition of the positional term to the native logits.
                    best = int(p.argmax())
                    delta = 5.01e-8 + p * 1e-5
                    lo = (p - delta).clip(min=0)
                    hi = p + delta
                    if (hi >= lo[best]).sum() != 1:
                        c["uncertain"] += count
                        continue
                    scale = factors if n <= len(factors) else np.exp(0.015 * np.arange(n))
                    low, high = lo * scale[:n], hi * scale[:n]
                    if low.max() > high[best]:
                        c["flips"] += count
                        if n >= 64:
                            c["large_flips"] += count
                            examples.append((n, receipt["seed"], visit["floor"], menu["purpose"], best,
                                             int(low.argmax())))
                    elif (high >= low[best]).sum() != 1:
                        c["uncertain"] += count
                if cancels:
                    smith_visits.append((cancels, receipt["seed"], visit["floor"]))
    return dict(by_phase=totals, largest_change=max(examples, default=None, key=lambda x: x[0]),
                total_steps=sum(r["steps"] for r in receipts),
                smith_cancels=sum(x[0] for x in smith_visits),
                repeated_cancels=sum(x[0] - 1 for x in smith_visits),
                repeated_seeds=len({seed for n, seed, _ in smith_visits if n > 1}),
                worst_visit=max(smith_visits, default=None))


def panel(version, weights):
    from schema13_features import CommandHistory

    folder = MAIN / f"ema-eval/v{version}"
    receipts = json.loads((folder / "receipts.json").read_bytes())
    samples = json.loads((folder / "macro-states.json").read_bytes())
    result = Counter()
    swaps = []
    for sample in samples:
        s = sample["state"]
        phase = s["decision"]
        result[phase] += 1
        result[phase + "_with_map"] += int(bool(s.get("map_rows")))
        s["observed_history"] = CommandHistory(s["observed_history"])
        actions = archive_actions(s)
        if phase != "shop" and any(p["can_use"] for p in s["player"]["potions"]):
            result[phase + "_usable_but_absent"] += int(not any(a.kind == "use_potion" for a in actions))
        if phase == "card_reward" and len(s["cards"]) > 1:
            swaps.append(list(reward_order(s, weights)))
    for j, name in enumerate(("normal", "no_position", "kept_index_no_position")):
        result[name + "_flips"] = sum(pair[j][0] for pair in swaps)
        result[name + "_mean_tv"] = sum(pair[j][1] for pair in swaps) / len(swaps) if swaps else None
    return dict(counts=result, reversed_offers=len(swaps), runs=len(receipts), logged=logged_choices(folder, receipts),
                past_cap=sum(r["steps"] > 3000 for r in receipts),
                wins_past_cap=sum(r["steps"] > 3000 and r["win"] for r in receipts))


def training_window():
    from pipeline_state import REWARD_WEIGHTS, STEP_LIMIT_PENALTY

    def read(prefix):
        source = MAIN / "train" / f"{prefix}-17111-91cdc325a7ea490c81c4925964ca662f.jsonl"
        with source.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if row["version"] > 17145:
                    break
                yield row

    metrics = list(read("metrics"))
    assert [r["version"] for r in metrics] == list(range(17111, 17146))
    for r in metrics:
        expected = sum(a * b for a, b in zip(REWARD_WEIGHTS, r["components"], strict=True))
        assert abs(r["reward"] - expected - STEP_LIMIT_PENALTY * r["step_limits"]) < 1e-3
    practice = Counter()
    for r in read("episodes"):
        if r.get("replay_kind") != "encounter_replay":
            continue
        room = next(f["room"] for f in r["replay_fights"]
                    if (f["act"], f["floor"]) == (r["replay_act"], r["replay_floor"]))
        if (r["replay_act"], room) != (3, "Boss"):
            practice["win" if r["win"] else r["status"]] += 1
    return dict(reward=round(sum(r["reward"] for r in metrics), 3), ordinary_replay_ends=practice,
                encounter_decisions=sum(round(r["unique"] * r["encounter_decision_fraction"]) for r in metrics),
                **{k: sum(r[k] for r in metrics) for k in
                   ("unique", "nonterminal_cuts", "bootstrap_nonzero", "step_limits", "replay_save_restore_failures")})


def main():
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_SCHEMA13_INFERENCE="native",
                      PUBLIC_SCHEMA13_DLL=str(ROOT / "public-ppo-schema13-fp32/schema13_actor.dll"),
                      PUBLIC_PATCH_RUNTIME=str(ROOT / "public-ppo-schema13-v114-parity4-ram"),
                      OPENBLAS_NUM_THREADS="1")
    import rollout  # Select the project's verified native Python sources before loading the fixture.
    import numpy as np
    from schema13_model import load_weights

    assert rollout.numeric.SCHEMA == 13
    report = {"training": training_window()}
    for version in (16265, 16421, 16698, 16916):
        with np.load(MAIN / f"train/v{version}.npz") as archive:
            weights = load_weights(archive, ema=True)
        report[str(version)] = panel(version, weights)
        if version == 16916:
            report["trajectory"] = trajectory(weights)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
