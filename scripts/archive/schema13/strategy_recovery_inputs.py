"""ARCH-08. Frozen CPU scores for full public menus, with no simulator or live job."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "artifacts/clip-reference-v21618/strength1"
RUN = ROOT / "artifacts/public-ppo-schema13-v114-main"
PRIVATE = ROOT / "artifacts/arch08-strategy-recovery"
REFERENCE = ROOT / "docs/evidence/ppo-recovery-v21618.json"
EARLIER = ROOT / "docs/evidence/decision-draft-shift-v20630.json"
MACRO = {
    18583: "3a24f2433745f484d52e8e565c05c4639a2512c52367a7e7850c3e0dc110eff4",
    19903: "211778114ac310ddb1f99db82104b3926f977259190ca3265f59b3629a64a884",
    20630: "677f47a4cb5b67068861e5757b00ca34232f6ad58439611b149325305cf55f7b",
    21293: "87d980bef2503ab6b641d5d04167ddcae80cfabfe9e66f2c77ac545a8795ee21",
}
MAIN = ("main-19903", "main-21618", "A-22293", "B-22290")
STOCK = {"buy_card": "cards", "buy_potion": "potions", "buy_relic": "relics"}
EARLIER_MODELS = {
    15848: "7da3805dcb5202bdff6cda3aadd43d0dfa02765e71f89f049cd0db253807dc72",
    16265: "996192104f8d726239f3cb7b89cbd8939df9c6239c3460cd957636f7813d4a35",
    16421: "3366684259adbbb1e7228e35a5d0a282884b57c2d064b2491990aa141efddea0",
    16698: "722cb8a8ae50fe9ed51701622851688273866219d9b2ecdd3a0f04aa214aec9b",
    16916: "c1ba430d8ee81ff77ad4c252ee2bec417f2d3895ee51ed3733b2751eb5b9f33f",
    17304: "1bbed857bcb94e62358af71214369565d25b8f877f9a2235901b7ef422c52e4a",
}


def setup():
    sys.path.insert(0, str(ROOT / "experiments/silent_online/public_ppo"))
    import strategy_probe
    strategy_probe.offline_process()
    from policy_options import ACTIVE
    from strategy_cases import legal_actions
    check(ACTIVE == {"commit_smith": True}, "Unexpected policy options")
    legal_actions()  # Check the two certified Python source hashes before use.


def check(ok, message):
    if not ok:
        raise ValueError(message)


def private_path(name):
    check(Path(name).name == name and name not in ("", ".", ".."), "Expected a new filename")
    check(PRIVATE.resolve() == PRIVATE and shutil.disk_usage(ROOT).free > 23.3 * 2**30 + 10 * 2**20,
          "Check private folder and reserve")
    PRIVATE.mkdir(exist_ok=True)
    return PRIVATE / name


def actions(state):
    """Match rollout.legal_view for these macro phases using the pure Python bridge."""
    from strategy_cases import legal_actions
    from sts2rl import native

    legal = legal_actions()(state)
    if state["decision"] == "shop":
        check(not state["macro_context"]["paid_relics"], "Requires pending purchase filter")
        # Shop potion actions follow the merchant actions, in physical inventory order.
        full = -1 not in state["player"]["potion_slots"]
        for potion in state["player"]["potions"]:
            if full and potion.get("can_discard", True):
                legal.append(native.discard_potion(state, potion["index"]))
            if potion["can_use"]:
                legal.append(native.use_shop_potion(state, potion["index"]))
    return legal


def presentation(state):
    """Rotate displayed stocks within type. Preserve the map and reverse its choice list."""
    if state["decision"] == "map_select":
        return dict(state, choices=state["choices"][::-1])
    other = dict(state)
    for field in (STOCK.values() if state["decision"] == "shop" else ["cards"]):
        items = state[field]
        check([c["index"] for c in items] == list(range(len(items))), "Broken item slots")
        other[field] = [dict(x, index=i) for i, x in enumerate(items[1:]+items[:1])]
    return other


def binding(state, action):
    """The alignment key excludes a rotated display index but keeps model identity."""
    from numeric import candidate_fields

    k = action.kind
    bound = candidate_fields(state, action)
    if k == "select_map_node":
        n = bound["node"]
        check(bound["map_node"] and bound["map_node"]["type"] == n["type"], "Broken map link")
        return (k, n["row"], n["col"]), n["type"]
    if k in STOCK or k == "select_card_reward":
        item = next(iter(bound.values()))
        check(item.get("id"), "Unidentified offer")
        if k in STOCK:
            check(item["is_stocked"] and item["cost"] <= state["player"]["gold"], "Unavailable item")
        return (k, item["id"], item.get("upgrades"), item.get("cost")), item["id"]
    if k in ("use_potion", "discard_potion"):
        return (k, bound["potion"]["id"], bound["physical_slot"]), k
    check(k in ("leave_room", "remove_card", "skip_card_reward"), "Unexpected macro action")
    return (k,), k


def encode(state, legal):
    import numpy as np
    import numeric
    from schema13_features import CommandHistory, ROLE_IDS, decoded_rows

    history = state["observed_history"]
    public = dict(state, observed_history=CommandHistory(history)) if isinstance(history, list) else state
    row = numeric.encode(public, legal, schema=13)[:3]
    domain, _, _, _, _, docs, prior = next(decoded_rows([row]))
    check(not domain and len(docs) == len(legal), "Incomplete macro input")
    for doc, action in zip(docs, legal, strict=True):
        check(doc["ids"][0, 0] == ROLE_IDS["action/" + action.kind], "Wrong role")
    expected = [-.015*i - .15*(a.kind == "use_potion") for i, a in enumerate(legal)]
    check(np.array_equal(prior, np.array(expected, np.float32)), "Unexpected fixed offsets")
    return row


def menu(state):
    check(not state.get("in_combat") and not state.get("reward_alternatives"), "Unexpected offer")
    p = state["player"]
    check(0 < p["hp"] <= p["max_hp"] and len(p["deck"]) == p["deck_size"], "Bad player")
    legal = actions(state)
    if len(legal) == 1:
        return None
    original = [binding(state, a) for a in legal]
    keys, labels = zip(*original)
    check(len(set(keys)) == len(keys), "Ambiguous offer identity")
    alt = presentation(state)
    rotated = actions(alt)
    rotated_keys = [binding(alt, a)[0] for a in rotated]
    check(len(rotated_keys) == len(keys) and set(rotated_keys) == set(keys), "Changed legal set")
    undo = [rotated_keys.index(k) for k in keys]
    info = dict(phase=state["decision"], act=state["context"]["act"], floor=state["context"]["floor"],
                hp=p["hp"], maximum=p["max_hp"], gold=p["gold"], room=state["context"]["room_type"],
                kinds=[a.kind for a in legal], labels=list(labels))
    return info, (encode(state, legal), encode(alt, rotated), undo)


def removal_cases():
    """Only the digest-pinned 500-decision public fixture has full target menus here."""
    from audit_schema13 import CACHE_SHA
    source = ROOT / "artifacts/pimc-tuning-v16916/inputs.pkl"
    with source.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == CACHE_SHA, "Wrong trajectory fixture")
        f.seek(0)
        for i in range(500):
            (state, legal), _ = pickle.load(f)
            if (state["decision"] != "card_select" or state.get("in_combat")
                    or (state.get("previous_choice") or [""])[0] != "remove_card"):
                continue
            check(state["card_selection"]["kind"] == "remove" and state["context"]["room_type"] == "Shop"
                  and state["min_select"] == state["max_select"] == 1 and state["can_skip"],
                  "Wrong removal context")
            cards = {str(c["index"]): c for c in state["cards"]}
            check([a.args["indices"] for a in legal[:-1] if a.kind == "select_cards"] == list(cards)
                  and len(legal) == len(cards)+1 and legal[-1].kind == "skip_select", "Missing target")
            # Leave every physical copy inside the softmax. Pool IDs only afterwards.
            labels = [c["id"] for c in cards.values()] + ["cancel"]
            player = state["player"]
            info = dict(phase="target", source=16916, ordinal=i, act=state["context"]["act"],
                        hp=player["hp"], maximum=player["max_hp"], labels=labels,
                        upgrades=[c["upgrades"] for c in cards.values()])
            row = encode(state, legal)
            yield info, (row, row, list(range(len(legal))))
        check(not f.read(1), "Unexpected fixture length")


def panel(*, earlier=False):
    from strategy_probe import digest_row
    from audit_schema13 import CACHE_SHA

    records, inputs, seen = [], [], {}
    forced, repeats, overlaps = Counter(), Counter(), Counter()
    archives = MACRO
    exclude = set()
    if earlier:
        pins = json.loads(EARLIER.read_bytes())["archives"]
        archives = {v: pins[str(v)]["states"] for v in EARLIER_MODELS}
        exclude = {digest_row(x[0]) for x in panel()[1]}
    h = hashlib.sha256()
    for v, sha in archives.items():
        raw = (RUN / f"ema-eval/v{v}/macro-states.json").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == sha, f"Changed v{v} archive")
        items = json.loads(raw)
        check(len(items) == 256, "Incomplete archive")
        for i, item in enumerate(items):
            state = item["state"]
            phase = item["phase"]
            check(phase == state["decision"] and phase in ("shop", "card_reward", "map_select")
                  and item["act"] == state["context"]["act"], "Inconsistent record")
            entry = menu(state)
            if entry is None:
                forced[phase] += 1
                continue
            info, triple = entry
            key = digest_row(triple[0])
            if key in exclude:
                overlaps[phase] += 1
                continue
            info.update(source=v, ordinal=i, seed=item["seed"], expected=item["base_macro_value"])
            if key in seen:
                other = records[seen[key]]
                check(all(other[k] == info[k] for k in ("phase", "hp", "maximum", "kinds", "labels")),
                      "Conflicting duplicate")
                info["duplicate_of"] = seen[key]
                repeats[phase] += 1
            else:
                seen[key] = len(records)
            records.append(info)
            inputs.append(triple)
    cases = [] if earlier else list(removal_cases())
    check([o["ordinal"] for o, _ in cases] == ([] if earlier else [273, 434]), "Unexpected removal sample")
    for info, triple in cases:
        records.append(info)
        inputs.append(triple)
    for row, variant, order in inputs:
        h.update(bytes.fromhex(digest_row(row)))
        h.update(bytes.fromhex(digest_row(variant)))
        h.update(bytes(order))
    meta = dict(archive=archives, removal_source=CACHE_SHA, input_sha256=h.hexdigest(),
                forced=dict(forced), duplicates=dict(repeats), unique=len(seen))
    if earlier:
        meta["overlap_removed"] = dict(overlaps)
        del meta["removal_source"]
    return records, inputs, meta


def predict(weights, inputs, *, reverse=False, rotate=False):
    """Use zero priors to recover learned logits. Align variants before any aggregation."""
    import numpy as np
    from schema13_model import infer_numpy

    logits, values = [], []
    for j in range(0, len(inputs), 8):
        batch, align = [], []
        for original, moved, undo in inputs[j:j+8]:
            board, docs, prior = moved if rotate else original
            batch.append((board, docs[::-1] if reverse else docs, np.zeros_like(prior)))
            align.append(undo if rotate else list(range(len(docs))))
        scores, value = infer_numpy(weights, batch, with_value=True)
        for z, indices in zip(scores, align, strict=True):
            z = z[:len(indices)]
            logits.append(z[::-1] if reverse else z[indices])
        values.extend(value)
    result = np.concatenate(logits)
    check(np.isfinite(result).all() and np.isfinite(values).all(), "Nonfinite model result")
    return result, np.asarray(values)


def weight_path(key):
    tag, version = key.split("-")
    if tag == "main":
        folder = RUN / "train"
    elif int(version) in (22015, 22016):
        folder = LAB / tag / "train"
    else:
        folder = LAB / ("selected-"+tag)
    return folder / f"v{version}.npz"


def collect(earlier=False):
    import numpy as np
    from prior_withdrawal import BASE, read
    from schema13_model import load_weights

    records, inputs, meta = panel(earlier=earlier)
    print("Non-forced rows including repeats", len(inputs), flush=True)
    models = json.loads(REFERENCE.read_bytes())["menus"]["models"]
    if earlier:
        models = {k: models[k] for k in MAIN}
        models.update({f"main-{v}": dict(sha256=sha) for v, sha in EARLIER_MODELS.items()})
    meta.update(weights={}, numpy=np.__version__, reversal_max=0., value_errors={})
    arrays = dict(prior=np.concatenate([x[0][2] for x in inputs]))
    for key, model in models.items():
        with weight_path(key).open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
            check(sha == model["sha256"], f"Wrong {key} identity")
            meta["weights"][key] = sha
            f.seek(0)
            with np.load(f, allow_pickle=False) as archive:
                check(read(archive) == BASE and int(archive["ema_steps"]) == int(key.split("-")[1])*48,
                      f"Wrong {key} scales or EMA")
                for mode in (("ema",) if earlier else ("ema", "raw")):
                    weights = load_weights(archive, ema=mode == "ema")
                    source = [i for i, r in enumerate(records) if key == f"main-{r['source']}"]
                    only_check = earlier and key not in MAIN
                    logits, values = predict(weights, [inputs[i] for i in source] if only_check else inputs)
                    if not only_check:
                        arrays[key+"/"+mode] = logits
                    if mode == "ema" and source:
                        actual = values if only_check else values[source]
                        err = max(abs(float(value)-records[i]["expected"])
                                  for value, i in zip(actual, source, strict=True))
                        check(err < 1e-5, f"Archived value mismatch {key}: {err}")
                        meta["value_errors"][key] = err
                    if key in MAIN:
                        reversed_z, reversed_v = predict(weights, inputs, reverse=True)
                        err = float(max(abs(reversed_z-logits).max(), abs(reversed_v-values).max()))
                        check(err < 1e-5, f"Candidate order mismatch {key}: {err}")
                        meta["reversal_max"] = max(meta["reversal_max"], err)
                        arrays[key+"/"+mode+"/rotated"] = predict(weights, inputs, rotate=True)[0]
                    del weights
        print("Verified", key, flush=True)
    arrays.update(menus=np.array(json.dumps(records, allow_nan=False)),
                  metadata=np.array(json.dumps(meta, allow_nan=False)))
    return arrays


if __name__ == "__main__":
    setup()
    import numpy as np
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--earlier", action="store_true", help="Separate exploratory archive check")
    cli.add_argument("name", help="New .npz filename under artifacts/arch08-strategy-recovery")
    args = cli.parse_args()
    name = args.name
    path = private_path(name)
    check(path.suffix == ".npz" and not path.exists(), "Use a fresh NPZ filename")
    result = collect(args.earlier)
    check(sum(v.nbytes for v in result.values()) < 8 * 2**20, "Unexpectedly large score cache")
    with private_path(name).open("xb") as output:
        np.savez(output, **result)
    print(path, path.stat().st_size)
