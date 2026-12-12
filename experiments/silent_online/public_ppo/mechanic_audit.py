"""ARCH-10. Trace public observations and bindings without starting a game or policy."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import pickle
import sys

import numpy as np

import numeric
import schema11_features as previous
import schema12_features as wire
import schema13_features as schema
import strategy_cases
from audit_schema13 import CACHE_SHA
from mechanic_audit_fixtures import pairs
from mechanic_audit_intents import encode_with_intents
from schema10_features import ADDRESS, transform


ARCHIVE = strategy_cases.REPO / "artifacts/pimc-tuning-v16916/inputs.pkl"
FAMILIES = dict(CARD="hand", MONSTER="enemy", POWER="player_power", RELIC="relic",
                POTION="potion", EVENT="event", ENCOUNTER="hallway_odds")
NAMES = {i: name for name, i in wire.FIELD_INDEX.items()}
NAMES.update({wire.FIELDS + i: "correction/" + name for i, name in enumerate(wire.CORRECTED_FIELDS)})
NAMES[0] = "count"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def setup():
    require(numeric.SCHEMA == 13 and schema.ID_VERSION == 3, "Use Schema 13 and the v0.114 vocabulary")
    require(not (numeric.ACTIVE.keys() - {"commit_smith"}), "Unexpected experiment options")
    if str(strategy_cases.SOURCE) not in sys.path:
        sys.path.insert(0, str(strategy_cases.SOURCE))
    return strategy_cases.legal_actions()  # Also verifies the two archived Python helpers.


def vocabulary():
    """Probe the actual model ID channel, without inferring any game behavior."""
    counts = Counter()
    for name, index in schema.MODEL_IDS.items():
        family = name.partition(".")[0]
        record = schema.record(FAMILIES[family], {"id": name})
        role_id, model_id, *fields = schema.RECORD.unpack(record)
        require((role_id, model_id) == (schema.ROLE_IDS[FAMILIES[family]], index) and not any(fields),
                f"Unexpected ID payload for {name}")
        counts[family] += 1
    return counts


def records(doc):
    return np.frombuffer(doc, schema.DTYPE, offset=ADDRESS.size)


def check_index(row, key, value):
    require(row["fields"][wire.FIELD_INDEX[key]] == np.float32(transform(value)), f"Wrong {key} binding")


def check_bindings(state, actions, encoded):
    """Check the wire addresses against the public command indices, including duplicate IDs."""
    raw, docs, prior, _ = encoded
    _, lengths, _, board = schema.decode(raw)
    roots = board[np.cumsum(lengths, dtype=np.int64) - lengths]
    require(len(prior) == len(actions), "Wrong prior length")
    for action, doc in zip(actions, docs, strict=True):
        kind, args = action.kind, action.args
        bound = numeric.candidate_fields(state, action)
        rows = records(doc)
        head = rows[0]
        primary = next((bound[k] for k in ("card", "potion", "relic", "option") if k in bound), {})
        for field in ("card", "potion", "relic", "option", "target"):
            key = field + "_index"
            if key in args:
                require(bound[field]["index"] == args[key], f"Wrong public {field} index")
        if "indices" in args:
            require([item["index"] for item in bound["selected"]] == list(map(int, args["indices"].split(","))),
                    "Wrong subset binding")
        if "damage_on_target" in bound:
            require(bound["damage_on_target"]["target_index"] == args["target_index"], "Wrong preview target")
        expected = schema.MODEL_IDS[primary["id"]] if "id" in primary else 0
        require(tuple(head["ids"]) == (schema.ROLE_IDS["action/" + kind], expected), f"Wrong {kind} ID")
        if "index" in primary:
            check_index(head, "index", primary["index"])
        if "physical_slot" in bound:
            require(state["player"]["potion_slots"][bound["physical_slot"]] == args["potion_index"],
                    "Wrong public potion slot")
            check_index(head, "physical_slot", bound["physical_slot"])
        if kind == "select_map_node":
            for key in ("row", "col"):
                check_index(head, key, args[key])
        selected = bound.get("selected") or ()
        require(len(rows) == 1 + len(selected), "Wrong selection length")
        for row, item in zip(rows[1:], selected, strict=True):
            require(tuple(row["ids"]) == (schema.ROLE_IDS["bound/selected"], schema.MODEL_IDS[item["id"]]),
                    "Wrong selected card")
            check_index(row, "index", item["index"])
        card_ref, target_ref = ADDRESS.unpack_from(doc)
        card = bound.get("card") or (selected[0] if len(selected) == 1 else None)
        for ref, owner, role in [(card_ref, card, "hand" if kind == "play_card" else "selectable"),
                                 (target_ref, bound.get("target"), "enemy")]:
            if owner is None:
                require(ref == -1, "Spurious group reference")
                continue
            require(0 <= ref < len(roots), "Missing group reference")
            root = roots[ref]
            require(tuple(root["ids"]) == (schema.ROLE_IDS[role], schema.MODEL_IDS[owner["id"]]),
                    f"Wrong {role} reference")
            check_index(root, "index", owner["index"])


def differences(left, right):
    """Compare all bytes first. Name changed field channels only when row layouts align."""
    a, docs, p, _ = left
    b, others, q, _ = right
    require(p.tobytes() == q.tobytes(), "Prior changed")
    changed = [i for i, (x, y) in enumerate(zip(docs, others, strict=True)) if x != y]
    return a != b, changed


def channels(x, y):
    if x.shape != y.shape or not np.array_equal(x["ids"], y["ids"]):
        return ["layout_or_id"]
    indexes = np.flatnonzero(np.any(x["fields"] != y["fields"], axis=0))
    return sorted({NAMES.get(i, "sketch" if i < wire.FIELDS else "correction/sketch") for i in indexes})


def compare(before, after):
    board, changed = differences(before, after)
    result = dict(board_changed=board, changed_actions=changed, collision=not board and not changed)
    if board:
        result["board_channels"] = channels(schema.decode(before[0])[3], schema.decode(after[0])[3])
    if changed:
        result["action_channels"] = sorted({key for i in changed
                                            for key in channels(records(before[1][i]), records(after[1][i]))})
    return result


def probes(legal):
    out = {}
    for name, (left, right) in pairs():
        a, b = legal(left), legal(right)
        require(left != right and len(a) >= 2 and [(i.kind, i.args) for i in a] == [(i.kind, i.args) for i in b],
                f"Invalid paired menu for {name}")
        before, u = encode_with_intents(left, a, enabled=True)
        after, v = encode_with_intents(right, b, enabled=True)
        check_bindings(left, a, before)
        check_bindings(right, b, after)
        result = dict(menu=len(a), **compare(before, after))
        if result["collision"]:
            result["separated_by_intent_extension"] = not np.array_equal(u, v)
        out[name] = result
    return out


def enchantment_collisions():
    groups = defaultdict(list)
    for name in sorted(previous.ENCHANTMENTS):
        payload = dict(id="CARD.STRIKE_SILENT", enchantment_state=dict(id="ENCHANTMENT." + name, amount=2))
        groups[wire.model_record("deck_card", payload)].append(name)
    return [names for names in groups.values() if len(names) > 1]


def frames():
    # The existing policy audit pins this exact public benchmark. No user-supplied pickle paths.
    with ARCHIVE.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == CACHE_SHA, "Unexpected archive SHA-256")
        stream.seek(0)
        while stream.peek():
            (state, actions), _ = pickle.load(stream)
            yield state, actions


def alternative_base(state):
    """One local integer ambiguity under ordinary Weak. No claim about possible monster moves."""
    if any(p["id"] in {"POWER.VULNERABLE_POWER", "POWER.TAINTED_POWER"}
           for p in state.get("player_powers") or ()):
        return None
    if any(r["id"] == "RELIC.PAPER_KRANE" for r in state["player"]["relics"]):
        return None
    for i, enemy in enumerate(state["enemies"]):
        if [p["id"] for p in enemy.get("powers") or ()] != ["POWER.WEAK_POWER"]:
            continue
        for j, intent in enumerate(enemy.get("intents") or ()):
            base = intent.get("base_damage")
            if type(base) is not int or base <= 0 or int(base * .75) != intent.get("damage"):
                continue
            for other in (base - 1, base + 1):
                if int(other * .75) == intent["damage"]:
                    changed = deepcopy(state)
                    changed["enemies"][i]["intents"][j]["base_damage"] = other
                    return changed
    return None


def count_combat(number, state, actions, encoded, stats, witnesses):
    if len(actions) < 2:
        return
    stats["menus"] += 1
    intents = [i for e in state["enemies"] for i in e.get("intents") or ()]
    shown = [i for i in intents if "damage" in i]
    stats["type_only_intent"] += any(set(i) == {"type"} for i in intents)
    stats["attack_missing_base"] += any("base_damage" not in i for i in shown)
    if any("base_damage" in i for i in shown):
        stats["attack_with_base"] += 1
        other = deepcopy(state)
        for enemy in other["enemies"]:
            for intent in enemy.get("intents") or ():
                intent.pop("base_damage", None)
        board, changed = differences(encoded, numeric.encode(other, actions, schema=13))
        require(not board, "Base damage ablation changed the public board")
        if changed:
            stats["base_removal_changed"] += 1
            witnesses["base_removal_changed"].append(number)
        else:
            stats["base_removal_identical"] += 1
    stats["modified_attack"] += any(i.get("base_damage", i["damage"]) != i["damage"] for i in shown)
    blocked = [c for c in state["hand"] if c.get("damage_by_target") and not c["can_play"]]
    if blocked:
        stats["blocked_preview"] += 1
        other = deepcopy(state)
        for card in other["hand"]:
            if not card["can_play"]:
                card.pop("damage_by_target", None)
        same = differences(encoded, numeric.encode(other, actions, schema=13)) == (False, [])
        stats["blocked_removal_identical"] += same
        stats["blocked_distinct_damage"] += any(
            "damage" in r and "damage" in (c.get("stats") or {}) and r["damage"] != c["stats"]["damage"]
            for c in blocked for r in c["damage_by_target"])
    areas = [c["damage_by_target"] for c in state["hand"] if c["can_play"] and c["target_type"] == "AllEnemies"
             and len(c.get("damage_by_target") or ()) >= 2]
    stats["multi_target_area"] += bool(areas)
    stats["unequal_area_damage"] += any(len({row.get("damage") for row in rows}) > 1 for rows in areas)
    if (other := alternative_base(state)) is not None:
        stats["weak_pairs"] += 1
        test, side = encode_with_intents(other, actions, enabled=True)
        board, changed = differences(encoded, test)
        require(not board, "Base damage changed the public board")
        if changed:
            stats["weak_pairs_action_change"] += 1
        else:
            stats["weak_pairs_collision"] += 1
            witnesses["weak_pairs_collision"].append(number)
            _, original = encode_with_intents(state, actions, enabled=True)
            stats["weak_pairs_separated"] += not np.array_equal(original, side)


def measured_fields(state):
    """Public scalar paths for controlled changes. Skip structural keys and legal masks."""
    if state["decision"] == "combat_play":
        for i, card in enumerate(state["hand"]):
            if card["can_play"]:
                yield "hand", ("hand", i), card
        for i, p in enumerate(state["player_powers"] or ()):
            yield "player_power", ("player_powers", i), p
        for i, enemy in enumerate(state["enemies"]):
            yield "enemy", ("enemies", i), enemy
            for j, p in enumerate(enemy.get("powers") or ()):
                yield "enemy_power", ("enemies", i, "powers", j), p
            for j, intent in enumerate(enemy.get("intents") or ()):
                yield "intent", ("enemies", i, "intents", j), intent
        for i, potion in enumerate(state["player"]["potions"]):
            if potion["can_use"]:
                yield "potion", ("player", "potions", i), potion
        for i, relic in enumerate(state["player"]["relics"]):
            yield "relic", ("player", "relics", i), relic
    elif state["decision"] == "event_choice":
        for i, item in enumerate(state["options"]):
            if not item.get("is_locked"):
                yield "event_option", ("options", i), item
    elif state["decision"] in ("card_reward", "card_select"):
        for i, card in enumerate(state["cards"]):
            yield "offer", ("cards", i), card


def scalar_paths(owner):
    for key in ("cost", "upgrades", "amount", "display_amount", "counter", "stack_count",
                "hp", "block", "damage", "hits", "total_damage", "status_count", "base_damage"):
        yield (key,), owner.get(key)
    for key in ("stats", "vars"):
        for name, value in (owner.get(key) or {}).items():
            yield (key, name), value
    for name, value in ((owner.get("after_upgrade") or {}).get("stats") or {}).items():
        yield ("after_upgrade", "stats", name), value
    for key in ("affliction_state", "enchantment_state"):
        if owner.get(key):
            yield (key, "amount"), owner[key].get("amount")


def sample_fields(seen, number, state, actions, encoded):
    # One witness per observed role and scalar path. Freeze the legal menu, derived
    # root features and all sibling values. These are sensitivity tests, not transitions.
    for role, location, owner in measured_fields(state):
        for suffix, value in scalar_paths(owner):
            field = ".".join((role, *suffix))
            if type(value) not in (int, float) or field in seen:
                continue
            other = deepcopy(state)
            node = other
            for key in (*location, *suffix[:-1]):
                node = node[key]
            node[suffix[-1]] = value + 1
            delta = compare(encoded, numeric.encode(other, actions, schema=13))
            label = owner.get("id") or owner.get("type") or state["event_id"]
            seen[field] = dict(frame=number, owner=label, board=delta.get("board_channels", []),
                               actions=delta.get("action_channels", []))


def check_public_ids(state, rows):
    """Compare visible owners with the actual board, separately from the vocabulary scan."""
    view = state.get("combat_state") or state
    player = view["player"]
    enemies = [e for e in view.get("enemies", ()) if not e.get("is_reviving")]
    expected = {
        "hand": view.get("hand"), "deck_card": player["deck"], "enemy": enemies,
        "relic": player["relics"], "potion": player["potions"], "selectable": state.get("cards"),
        "player_power": view.get("player_powers"),
        "enemy_power": [p for e in enemies for p in e.get("powers") or ()],
        "event": [{"id": state["event_id"]}] if state.get("event_id") else [],
    }
    ids = rows["ids"]
    for role, items in expected.items():
        observed = ids[ids[:, 0] == schema.ROLE_IDS[role], 1].tolist()
        public = [schema.MODEL_IDS.get(item.get("id"), 0) for item in items or () if item.get("visible", True)]
        require(observed == public, f"Wrong {role} owner sequence")


def census():
    phases, actions_seen, combat = Counter(), Counter(), Counter()
    exposures, bound, upgrades = defaultdict(Counter), Counter(), Counter()
    fields = {}
    witnesses = defaultdict(list)
    role_names = {v: k for k, v in schema.ROLE_IDS.items()}
    models = {v: k for k, v in schema.MODEL_IDS.items()}
    for number, (state, actions) in enumerate(frames()):
        phase = state["decision"]
        phases[phase] += 1
        actions_seen.update(action.kind for action in actions)
        encoded = numeric.encode(state, actions, schema=13)
        check_bindings(state, actions, encoded)
        sample_fields(fields, number, state, actions, encoded)
        view = state.get("combat_state") or state
        if phase == "combat_play":
            count_combat(number, state, actions, encoded, combat, witnesses)
        for card in view["player"]["deck"]:
            if card.get("upgrades", 0) < card.get("max_upgrades", 0):
                upgrades["below_max"] += 1
                upgrades["missing_preview"] += not card.get("after_upgrade")
        # Count each ID once per role per decision. Omit history and priors for unseen rooms.
        rows = schema.decode(encoded[0])[3]
        check_public_ids(state, rows)
        for role, index in set(map(tuple, rows["ids"])):
            name = role_names[role]
            if index and name in ("hand", "deck_card", "selectable", "enemy", "relic", "potion",
                                  "player_power", "enemy_power", "event", "macro_choice"):
                exposures[name][models[index]] += 1
        for label in {i["type"] for e in view.get("enemies", ()) for i in e.get("intents") or ()}:
            exposures["public_intent"][label] += 1
        for doc in encoded[1]:
            for index in records(doc)["ids"][:, 1]:
                if index:
                    bound[models[index]] += 1
    require(sum(phases.values()) == 500, "Incomplete benchmark")
    responses = Counter()
    for item in fields.values():
        path = item["board"]
        responses["board_unchanged" if not path else "sketch_only" if path == ["sketch"] else "typed"] += 1
        responses["candidate_changed"] += bool(item["actions"])
    return dict(sha256=CACHE_SHA, decisions_by_phase=phases, actions_checked=actions_seen,
                decisions_by_role=exposures, candidate_id_rows=bound, deck_rows=upgrades,
                multi_choice_combat=combat, first_numeric_probes=fields, numeric_probe_counts=responses,
                frames=witnesses)


def model_inventory(archive):
    """Derive a per-ID index on request. Exposures and responses have different denominators."""
    for name, index in schema.MODEL_IDS.items():
        roles = {role: counts[name] for role, counts in archive["decisions_by_role"].items() if name in counts}
        candidates = archive["candidate_id_rows"].get(name, 0)
        probes = [key for key, item in archive["first_numeric_probes"].items() if item["owner"] == name]
        yield name, dict(indirect_id=index, decisions=roles, candidate_rows=candidates,
                         numeric_probes=probes, dynamics="sampled" if probes else "unknown")


def report(*, archive=False, models=False):
    legal = setup()
    result = dict(version="ARCH-10/v1", schema=13, vocabulary=schema.ID_VERSION,
                  id_only_records=vocabulary(), constructed_pairs=probes(legal),
                  equal_deck_enchantment_records=enchantment_collisions())
    if archive or models:
        result["archive"] = census()
    if models:
        result["models"] = dict(model_inventory(result["archive"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Include the pinned local v16916 public trajectory")
    parser.add_argument("--models", action="store_true", help="Include the archive and per-ID evidence index")
    args = parser.parse_args()
    print(json.dumps(report(**vars(args)), sort_keys=True, separators=(",", ":"), allow_nan=False))
