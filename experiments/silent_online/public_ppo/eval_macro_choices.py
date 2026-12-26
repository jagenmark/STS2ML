"""Record the actual legal actions and critic readings at each eval macro choice."""

import json
from types import SimpleNamespace


def _describe_selected(option, cards):
    option["name"] = " + ".join(c.get("name") or c["id"] for c in cards)
    option["id"] = "+".join(c["id"] for c in cards)
    if len(cards) == 1 and ("upgrades" in cards[0] or "upgraded" in cards[0]):
        option["upgrades"] = int(cards[0].get("upgrades", cards[0].get("upgraded", 0)))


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
        _describe_selected(option, bound["selected"])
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


def _plain_dict(value):
    if type(value) is not dict:
        return False
    for key in value:
        if type(key) is not str:
            return False
    return True


def _selection_options(state, actions):
    """Index ordinary flat selections once. Leave other bindings and errors to describe."""
    if (not _plain_dict(state) or type(state.get("decision")) is not str or state["decision"] != "card_select"
            or type(state.get("cards")) is not list or not _plain_dict(state.get("macro_context", {}))):
        return None

    from schema14_env import Action

    by_index = {}
    for card in state["cards"]:
        if (not _plain_dict(card) or type(card.get("index")) is not int
                or type(card.get("id")) is not str or type(card.get("name", "")) is not str):
            return None
        upgrades = card.get("upgrades", card.get("upgraded", 0))
        if type(upgrades) is not int and type(upgrades) is not bool:
            return None
        index = card["index"]
        if index < 0 or index.bit_length() > 64:
            return None
        # Match only canonical host spellings. Let numeric parse aliases.
        key = str(index)
        if key in by_index:
            return None
        by_index[key] = card

    options = []
    for action in actions:
        if type(action) is not Action and type(action) is not SimpleNamespace:
            return None
        kind, args = getattr(action, "kind", None), getattr(action, "args", None)
        if (type(kind) is not str or kind != "select_cards" or not _plain_dict(args)
                or len(args) != 1 or type(args.get("indices")) is not str):
            return None
        indices = args["indices"].split(",")
        if len(indices) > 2 or (len(indices) == 2 and indices[0] == indices[1]):
            return None
        try:
            cards = [by_index[i] for i in indices]
        except KeyError:
            return None
        option = dict(kind=kind, args=args)
        _describe_selected(option, cards)
        options.append(option)
    return options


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
        # Avoid validation and indexing overhead on common small menus.
        options = None
        if (type(actions) is tuple or type(actions) is list) and len(actions) >= 32:
            options = _selection_options(state, actions)
        if options is None:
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
