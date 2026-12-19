"""Event action extension. Apply after the curse projection, before packing."""
import hashlib
import json
from pathlib import Path

from schema14_event_rules import ANCIENTS, GIFTS, RULES, SPECIAL
from schema14_tensor import _terms
from schema14_vocab import _models, displayed_titles

PREFIX = "event."
MARKER = json.dumps(["present", PREFIX + "offer"])
ITEMS = {"relic": "relic", "lose_relic": "relic", "potion": "potion",
         "lose_potion": "potion", "card": "card", "curse": "card", "into": "card",
         "lose_card": "card"}
CATEGORIES = {"pool", "target", "type", "rarity", "enchant"}
COUNTS = ("eligible", "upgraded", "enchanted", "attack", "skill", "power",
          "cost_x", "cost_0", "cost_1", "cost_2", "cost_3", "cost_4plus")
TARGETS = {"upgrade": "upgrade", "remove": "remove", "transform": "transform",
           "random_upgrade": "upgrade", "upgrade_all": "upgrade", "random_downgrade": "downgrade"}
EXTRA = """offer ancient leave missing gold gold_after gold_share effective_heal hp_after
           max_hp_after empty_slots overflow curses bound inventory lose_potion
           gift_cards gift_gold gift_hp gift_maxhp gift_combats gift_damage gift_strengthpower
           gift_dexteritypower gift_energy gift_heal gift_block gift_hploss gift_maxhploss""".split()


def vocabulary():
    from schema14_curses import vocabulary as baseline
    vocab, info = baseline()
    names = set()

    def add(key, val=1):
        names.update(k for k, _ in _terms({PREFIX + key: val}))

    for name in EXTRA:
        add(name)
    for group in ("target", "downgrade"):
        for key in COUNTS:
            add(group + "." + key)
    for field, values in (("type", ("Attack", "Skill", "Power")), ("rarity", ("Common", "Uncommon", "Rare"))):
        for value in values:
            add(field, value)
    for model in _models()[0]:
        family, _, name = model.partition(".")
        if family in ("POTION", "RELIC", "CARD"):
            add("item." + family.lower(), name)
            if family == "RELIC":
                add("gain.relic", name)
    for options in (*RULES.values(), GIFTS):
        for rule in options.values():
            for field, value in parse(rule):
                add(field, value if field in CATEGORIES else 1)
                if field in ITEMS and "$" not in value:
                    add("item." + ITEMS[field], value)
    for name in sorted(names):
        if name in vocab:
            raise ValueError("Non-append-only event vocabulary")
        vocab[name] = len(vocab)
    digest = hashlib.sha256(json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode())
    rules = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name("schema14_event_rules.py")):
        rules.update(path.read_text(encoding="utf8").encode())
    info.update(events=rules.hexdigest(), vocab_sha256=digest.hexdigest(), size=len(vocab))
    return vocab, info


def parse(rule):
    for token in rule.split():
        key, value = token.split("=")
        yield key, value


def resolve(event, key):
    if key == "PROCEED" or key.endswith(".PROCEED"):
        return "leave=1"
    if event in ANCIENTS:
        return "ancient=1 " + GIFTS.get(key.split(".")[-1], "missing=1")
    if event in SPECIAL:
        return "leave=1"
    if event == "DOLL_ROOM" and key.endswith(".title"):
        return "relic=" + key[:-6]
    options = RULES[event]
    parts = key.split(".")
    return options.get(".".join(parts[-3::2]), options.get(parts[-1]))


def summarize(targets, tag, group, out):
    counts = dict.fromkeys(COUNTS, 0)
    for c in targets:
        if tag not in c["tags"]:
            continue
        counts["eligible"] += 1
        counts["upgraded"] += int(c["upgraded"])
        counts["enchanted"] += int(c["enchanted"])
        kind = c["type"].lower()
        if kind in ("attack", "skill", "power"):
            counts[kind] += 1
        cost = c["cost"]
        counts["cost_" + ("x" if cost < 0 else "4plus" if cost >= 4 else str(cost))] += 1
    for key, n in counts.items():
        if n or key == "eligible":
            out[group + "." + key] = n


def _name(family, value):
    if value == "TOY_BOX.waxRelicPrefix" or not value or value in ("Potion", "Relic"):
        return None
    if not value.endswith(".title") and not value.isupper():
        value = displayed_titles(family + "s").get(value)
    return value.removesuffix(".title") if value else None


def _bind(player, family, name, slot, public):
    # A shared zero-initialized term on the option and its inventory record
    # preserves old logits. A new nonempty actor reference would not.
    if slot is not None:
        index = player["potion_slots"][slot]
        if index < 0:
            raise ValueError("Empty potion slot")
        candidates = [public["refs"]["potion", index]]
    else:
        candidates = [i for i, row in enumerate(public["records"]) if row["role"] == family
                      and row.get("id", "").split(".")[-1] == name]
    if len(candidates) != 1:
        return False
    i, = candidates
    row = public["records"][i]
    if row["id"].split(".")[-1] != name:
        raise ValueError("Inconsistent event item")
    public["records"][i] = {**row, PREFIX + "inventory": 1, PREFIX + "item." + family: name}
    return True


def transaction(event, option, player, targets, public):
    key, data = option["text_key"], option.get("vars") or {}
    rule = resolve(event, key)
    if rule is None:
        raise ValueError(f"Unreviewed event offer {key}")
    offer = option.get("offer") or {}
    if event == "MUSEUM_OF_TORTURE" and offer.get("display"):
        data = dict(data, Relic=offer["display"])
    out = {"offer": 1}
    for field, value in parse(rule):
        if "$" in value:
            raw = data.get(value.split("$")[1])
            if raw is None:
                out["missing"] = 1
                continue
            out[field] = -raw if value.startswith("-") else raw
        else:
            out[field] = value if field in ITEMS or field in CATEGORIES else int(value)
    if event == "TINKER_TIME" and ".CHOOSE_RIDER." in key:
        # The sets of publicly offered riders are disjoint by card type.
        rider = key.split(".")[-1]
        if rider in ("SAPPING", "VIOLENCE", "CHOKING"):
            out.update(type="Attack", base_damage=data["Damage"])
        elif rider in ("ENERGIZED", "WISDOM", "CHAOS"):
            out.update(type="Skill", block=data["Block"])
        else:
            out["type"] = "Power"
    slot = None
    if event == "THE_FUTURE_OF_POTIONS" and key.endswith(".POTION"):
        slot = offer["slot"]
        out.update(lose_potion=offer["potion"], type=offer["type"].split(".")[-1].title(),
                   rarity=offer["rarity"].split(".")[-1].title())
    if "ancient" in out:
        if offer.get("relic"):
            out["relic"] = offer["relic"]
        for k, v in data.items():
            field = "gift_" + k.lower()
            if field in EXTRA and isinstance(v, (int, float)):
                out[field] = v
    for field, family in ITEMS.items():
        if field not in out:
            continue
        name = _name(family, out[field])
        out[field] = 1
        if not name:
            out["missing"] = 1
            continue
        identity = "item." + family
        if field == "relic" and "lose_relic" in out:
            identity = "gain.relic"
        out[identity] = name
        if field in ("lose_relic", "lose_potion"):
            if _bind(player, family, name, slot, public):
                out["bound"] = 1
            elif slot is not None:
                raise ValueError("Missing selected potion")
    if "remove_displayed" in out and data.get("RandomCard"):
        name = _name("card", data["RandomCard"].split("+")[0])
        if name:
            out["item.card"] = name
    if "curse" in out:
        out.setdefault("curses", 1)
    if "all_gold" in out:
        out["gold"] = -player["gold"]
    if "gold" in out:
        gold = player["gold"]
        out["gold_after"] = max(0, gold + out["gold"])
        if gold and out["gold"] < 0:
            out["gold_share"] = min(1, -out["gold"] / gold)
    hp, maximum = player["hp"], player["max_hp"]
    if "full_heal" in out or "heal" in out:
        out["effective_heal"] = max(0, min(maximum - hp, out.get("heal", maximum)))
    if "max_hp" in out:
        out["max_hp_after"] = maximum + out["max_hp"]
    if {"hp", "effective_heal", "damage"} & out.keys():
        out["hp_after"] = max(0, hp + out.get("hp", 0) + out.get("effective_heal", 0) - out.get("damage", 0))
    if {"potion", "random_potions", "lose_potion"} & out.keys() and "potion_slots" in player:
        out["empty_slots"] = player["potion_slots"].count(-1)
        out["overflow"] = max(0, out.get("random_potions", out.get("quantity", out.get("potion", 0))) - out["empty_slots"] - out.get("slots", 0))
    tag = out.get("target", out.get("enchant"))
    if tag:
        summarize(targets, tag, "target", out)
    else:
        for field, tag in TARGETS.items():
            if field in out:
                summarize(targets, tag, "downgrade" if tag == "downgrade" else "target", out)
    return {PREFIX + k: v for k, v in out.items()}


def enrich(state, public, menu):
    if state["decision"] != "event_choice":
        return public, menu
    event = state["event_id"].removeprefix("EVENT.")
    for i, option in enumerate(state["options"]):
        if option.get("is_locked") or not option.get("is_enabled", True):
            continue
        idx = public["refs"]["option", option.get("index", i)]
        row = public["records"][idx]
        features = transaction(event, option, state["player"], state["targets"], public)
        public["records"][idx] = {**row, **features}
    return public, menu


def encode(state, actions):
    from schema14_curses import encode as base
    return enrich(state, *base(state, actions))
