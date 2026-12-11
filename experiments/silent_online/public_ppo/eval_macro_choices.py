"""Record the actual legal actions and critic readings at each eval macro choice."""

import json


def describe(state, action):
    from numeric import candidate_fields
    from schema10_features import shop_item

    kind, args = action.kind, action.args
    bound = candidate_fields(state, action)
    option = dict(kind=kind, args=args)
    if "option" in bound:
        item = bound["option"]
        option.update(name=item.get("title") or item.get("option_id") or item.get("name"),
                      id=item.get("text_key") or item.get("option_id"))
        if "deck_index" in args:
            card, = bound["selected"]
            option.update(name=f"SMITH {card.get('name') or card['id']}", card_id=card["id"],
                          upgrades=card["upgrades"])
    elif "node" in bound:
        node = bound["node"]
        option.update(name=node["type"], col=node["col"], row=node["row"])
    elif "selected" in bound:
        cards = bound["selected"]
        option["name"] = " + ".join(c.get("name") or c["id"] for c in cards)
        option["id"] = "+".join(c["id"] for c in cards)
        if len(cards) == 1 and ("upgrades" in cards[0] or "upgraded" in cards[0]):
            option["upgrades"] = int(cards[0].get("upgrades", cards[0].get("upgraded", 0)))
    elif "bundle" in bound:
        bundle = bound["bundle"]
        cards = bundle.get("cards", []) if isinstance(bundle, dict) else bundle
        option["name"] = " + ".join((c.get("name") or c.get("id", "?")) if isinstance(c, dict) else str(c)
                                    for c in cards)
    else:
        for family in ("card", "potion", "relic"):
            if family in bound:
                item = bound[family]
                if kind.startswith("buy_"):
                    item = shop_item(item, family.upper())
                    option["price"] = item.get("price")
                option.update(id=item.get("id"), name=item.get("name") or item.get("id"))
                if family == "card" and ("upgrades" in item or "upgraded" in item):
                    option["upgrades"] = int(item.get("upgrades", item.get("upgraded", 0)))
                break
    if "price" in bound:
        option["price"] = bound["price"]
    return option


class MacroChoices:
    def __init__(self):
        self.menus = []
        self.lookup = {}
        self.pending = None

    def finish(self, value=None):
        if self.pending is None:
            return
        sequence, entry, before = self.pending
        self.pending = None
        if value is not None:
            entry["delta"] = round(value - before, 7)
        if sequence and all(sequence[-1].get(k) == v for k, v in entry.items()) and (
            ("delta" in entry) == ("delta" in sequence[-1])
        ):
            sequence[-1]["count"] = sequence[-1].get("count", 1) + 1
        else:
            sequence.append(entry)

    def record(self, visit, state, actions, probabilities, picked, value, previous):
        if visit is None:
            return
        options = [describe(state, a) for a in actions]
        selection = state.get("card_selection") or {}
        purpose = selection.get("kind")
        if not purpose and state["decision"] == "card_select" and previous:
            source_kind, _, source = previous
            source_option = source.get("option") or {}
            purpose = source_option.get("option_id") or source_option.get("text_key") or source_kind
        menu = dict(phase=state["decision"], purpose=purpose, event=state.get("event_id"),
                    options=options)
        key = json.dumps(menu, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        index = self.lookup.get(key)
        if index is None:
            index = len(self.menus)
            self.lookup[key] = index
            self.menus.append(menu)
        entry = dict(menu=index, pick=picked, p=[round(float(p), 7) for p in probabilities])
        self.pending = visit.setdefault("steps", []), entry, value
