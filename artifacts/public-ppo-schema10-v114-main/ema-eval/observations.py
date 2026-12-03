"""Decision traces and inventory-only interventions for the frozen EMA panel."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import blake2b
from importlib import import_module
from itertools import batched
from statistics import mean, stdev


PHASES = ("card_reward", "map_select", "shop")
GOODS = {"cards": "card", "relics": "relic", "potions": "potion"}
COMBAT_ROOMS = {"Monster", "Elite", "Boss"}
SAMPLE_N = 256


def item_name(item):
    return item.get("name") or item["id"].split(".")[-1].replace("_", " ").title()


def upgrade_level(card):
    return int(card.get("upgrades", bool(card.get("upgraded"))))


def encounter_identity(state, board):
    context = state["context"]
    ident = board.get("encounter_id") or state.get("encounter_id") or context.get("encounter_id")
    name = board.get("encounter_name") or state.get("encounter_name") or context.get("encounter_name")
    if ident or name:
        return ident or name, name or item_name({"id": ident})
    enemies = sorted((enemy["id"], item_name(enemy)) for enemy in board.get("enemies") or ())
    if enemies:
        counts = Counter(enemies)
        return "+".join(ident for ident, _ in enemies), " + ".join(
            name if count == 1 else f"{name} ×{count}" for (_, name), count in counts.items())
    return None, None


class EpisodeTrace:
    def __init__(self):
        self.rewards = []
        self.smith = []
        self.smith_pending = None
        self.rest_site = []
        self.encounters = []
        self.active_encounter = None
        self.cards = {}
        self.relics = {}
        self.samples = {}
        self.visits = set()
        self.affordable = {}
        self.purchases = []
        self.removed = []
        self.leaves = 0
        self.remove_requests = 0
        self.removal_pending = None

    def rest_site_action(self, state, action, after):
        options = {option["index"]: option["option_id"].upper() for option in state["options"]
                   if option.get("is_enabled", True) and not option.get("is_locked")}
        chosen = options[action.args["option_index"]] if action.kind == "choose_option" else action.kind.upper()
        self.rest_site.append(dict(act=state["context"]["act"], floor=state["context"]["floor"],
                                   offered=list(options.values()), chosen=chosen))
        if chosen == "SMITH" and after["decision"] == "card_select":
            cards = [dict(id=card["id"], name=item_name(card), index=card["index"], picked=None)
                     for card in after["cards"]]
            self.smith.append(dict(act=state["context"]["act"], floor=state["context"]["floor"],
                                   max_select=after["max_select"], cards=cards))
            self.smith_pending = cards

    def smith_action(self, action):
        selected = {int(index) for index in action.args.get("indices", "").split(",") if index}
        assert selected <= {card["index"] for card in self.smith_pending}
        for card in self.smith_pending:
            card["picked"] = card["index"] in selected
        self.smith_pending = None

    def observe_cards(self, cards, source):
        priority = {"deck": 0, "pile": 1, "reward": 2, "selection": 3,
                    "bundle": 4, "shop": 5, "hand": 6}[source]
        for card in cards or ():
            ident = card.get("id")
            if not ident or not ident.startswith("CARD."):
                continue
            altered = any(card.get(key) for key in ("enchantment", "enchantment_state", "affliction", "affliction_state"))
            rank = altered, priority
            # Shop and reward exports can omit the level, including on upgraded offers.
            has_level = "upgrades" in card or "upgraded" in card
            level = upgrade_level(card) if has_level else 0 if card.get("after_upgrade") else None
            key = ident, level
            previous = self.cards.get(key)
            if previous is not None and previous[0] <= rank:
                continue
            omitted = {"index", "is_stocked", "on_sale", "price", "card_cost", "damage_by_target"}
            payload = {key: value for key, value in card.items() if key not in omitted}
            if source == "shop":
                payload["cost"] = card["card_cost"]
            self.cards[key] = rank, source, payload

    def observe_card_state(self, state, board):
        self.observe_cards(board["player"]["deck"], "deck")
        phase = state["decision"]
        if phase == "card_reward":
            self.observe_cards(state["cards"], "reward")
        elif phase == "card_select":
            self.observe_cards(state["cards"], "selection")
        elif phase == "bundle_select":
            for bundle in state["bundles"]:
                self.observe_cards(bundle["cards"], "bundle")
        if board["decision"] == "combat_play":
            for pile in ("draw_pile", "discard_pile", "exhaust_pile", "play_pile"):
                self.observe_cards(board.get(pile), "pile")
            self.observe_cards(board.get("hand"), "hand")

    def observe(self, state):
        board = state.get("combat_state") or state
        self.observe_encounter(state, board)
        player = board["player"]
        self.observe_card_state(state, board)
        for relic in player.get("relics") or ():
            ident = relic["id"]
            if ident not in self.relics or self.relics[ident][0] != "equipped":
                self.relics[ident] = "equipped", relic
        phase = state["decision"]
        if phase == "shop":
            self.observe_shop(state)

    def observe_encounter(self, state, board):
        context = state["context"]
        act, floor, room = (context[key] for key in ("act", "floor", "room_type"))
        phase = state["decision"]
        # A combat card selection can precede the first state that exposes enemies.
        combat = room in COMBAT_ROOMS and (board["decision"] == "combat_play" or phase == "card_select")
        position = act, floor, room
        hp = state["player"]["hp"]
        active = self.active_encounter
        if active is not None:
            same_room = position == (active["act"], active["floor"], active["room_type"])
            if same_room and combat:
                if active["id"] is None:
                    active["id"], active["name"] = encounter_identity(state, board)
                return
            died = phase == "game_over" and not state["victory"] and same_room
            # The first post-combat decision carries the host's final observable HP.
            end_hp = 0 if died else hp
            if active["id"] is None:
                active.update(id="UNKNOWN", name="Okänd strid")
            active.update(end_hp=end_hp, died=died, hp_loss=max(0, active["start_hp"] - end_hp))
            self.encounters.append(active)
            self.active_encounter = None
        if combat:
            ident, name = encounter_identity(state, board)
            self.active_encounter = dict(id=ident, name=name, act=act, floor=floor, room_type=room, start_hp=hp)

    def observe_shop(self, state):
        from schema10_features import shop_item

        context = state["context"]
        visit = context["act"], context["floor"]
        self.visits.add(visit)
        gold = state["player"]["gold"]
        for inventory, family in GOODS.items():
            for raw in state[inventory]:
                if not raw.get("is_stocked"):
                    continue
                item = shop_item(raw, family.upper())
                if family == "card":
                    self.observe_cards([raw if raw.get("id") else dict(raw, id=item["id"])], "shop")
                ident = item["id"]
                if family == "relic":
                    self.relics.setdefault(ident, ("shop", dict(id=ident, name=item_name(item))))
                if item["price"] is not None and item["price"] <= gold:
                    self.affordable[visit, family, item["index"], ident] = item_name(item)

    def shop_action(self, state, action, after):
        from schema10_features import shop_item

        kind = action.kind
        if state["decision"] == "card_select":
            price = self.removal_pending
            self.removal_pending = None
            selected = {int(index) for index in action.args.get("indices", "").split(",") if index}
            for card in state["cards"]:
                if card["index"] in selected:
                    self.removed.append((card["id"], item_name(card), upgrade_level(card), price))
        elif kind == "remove_card":
            self.remove_requests += 1
            if after["decision"] == "card_select":
                self.removal_pending = state["card_removal_cost"]
        elif kind in ("leave_room", "leave_shop"):
            self.leaves += 1
        elif kind.removeprefix("buy_") in GOODS.values() and kind.startswith("buy_"):
            family = kind.removeprefix("buy_")
            slot = action.args[f"{family}_index"]
            raw = next(item for item in state[f"{family}s"] if item["index"] == slot)
            item = shop_item(raw, family.upper())
            self.purchases.append((family, item["id"], item_name(item), item["price"]))

    def sample_rank(self, seed, act, step, state):
        phase = state["decision"]
        if phase not in PHASES:
            return None
        floor = state["context"]["floor"]
        key = act, phase, floor // 5
        priority = blake2b(f"{seed}/{step}".encode(), digest_size=8).hexdigest()
        old = self.samples.get(key)
        return (key, priority) if old is None or priority < old["priority"] else None

    def capture(self, rank, seed, view):
        key, priority = rank
        state = deepcopy(dict(view, observed_history=view["observed_history"].export()))
        self.samples[key] = dict(seed=seed, act=key[0], phase=key[1], priority=priority, state=state)


def summarize_encounters(traces):
    grouped = defaultdict(list)
    for trace in traces:
        for fight in trace.encounters:
            grouped[fight["id"], fight["act"], fight["room_type"]].append(fight)
    rows = []
    for (ident, act, room), fights in grouped.items():
        losses = [fight["hp_loss"] for fight in fights]
        survived = [fight["hp_loss"] for fight in fights if not fight["died"]]
        deaths = len(fights) - len(survived)
        rows.append(dict(id=ident, name=fights[0]["name"], act=act, room_type=room, fights=len(fights),
                         deaths=deaths, death_rate_pct=round(100 * deaths / len(fights), 5),
                         avg_hp_loss=round(mean(losses), 4),
                         avg_hp_loss_survived=round(mean(survived), 4) if survived else None,
                         max_hp_loss=max(losses)))
    return sorted(rows, key=lambda row: (-row["deaths"], -row["avg_hp_loss"], row["act"], row["id"]))


def summarize_shop(traces):
    visits = sum(len(trace.visits) for trace in traces)
    affordable = Counter((family, ident) for trace in traces for _, family, _, ident in trace.affordable)
    prices = []
    purchases = Counter()
    names = {}
    removed = Counter()
    removed_names = {}
    for trace in traces:
        for family, ident, name, price in trace.purchases:
            key = family, ident
            purchases[key] += 1
            names[key] = name
            prices.append(price)
        for ident, name, upgrades, price in trace.removed:
            key = ident, upgrades
            removed[key] += 1
            removed_names[key] = name + ("+" if upgrades == 1 else f"+{upgrades}" if upgrades else "")
            prices.append(price)
    rows = {}
    for inventory, family in GOODS.items():
        items = []
        for (kind, ident), count in sorted(purchases.items(), key=lambda entry: (-entry[1], entry[0])):
            if kind == family:
                total = affordable[kind, ident]
                items.append(dict(id=ident, name=names[kind, ident], count=count, affordable_offers=total,
                                  buy_rate_pct=round(100 * count / total, 5) if total else None))
        rows[f"purchased_{inventory}"] = items
    return dict(visits=visits, runs_with_shop=sum(bool(trace.visits) for trace in traces),
                leave_shop=sum(trace.leaves for trace in traces),
                remove_card=sum(trace.remove_requests for trace in traces), removals=sum(removed.values()),
                gold_spent=sum(price for price in prices if price is not None),
                unknown_prices=prices.count(None),
                removed_cards=[dict(id=ident, name=removed_names[ident, upgrades], upgrades=upgrades, count=count)
                               for (ident, upgrades), count in sorted(removed.items(),
                                                                      key=lambda entry: (-entry[1], entry[0]))],
                **{f"{inventory}_bought": sum(item["count"] for item in rows[f"purchased_{inventory}"])
                   for inventory in GOODS}, **rows)


def sample_states(traces):
    strata = defaultdict(list)
    for trace in traces:
        by_phase = defaultdict(list)
        for sample in trace.samples.values():
            if "base_macro_value" in sample:
                by_phase[sample["act"], sample["phase"]].append(sample)
        for key, options in by_phase.items():
            for index, sample in enumerate(sorted(options, key=lambda row: row["priority"])):
                strata[key].append((index, sample["priority"], sample))
    # Round-robin across act/phase, using distinct runs within each stratum first.
    pools = [iter(sorted(stratum, key=lambda row: row[:2])) for _, stratum in sorted(strata.items())]
    samples = []
    while pools and len(samples) < SAMPLE_N:
        for pool in pools[:]:
            candidate = next(pool, None)
            if candidate is None:
                pools.remove(pool)
            else:
                samples.append(candidate[2])
                if len(samples) == SAMPLE_N:
                    break
    return samples


def observed_cards(traces):
    cards = {}
    for trace in traces:
        for key, entry in trace.cards.items():
            if key not in cards or entry[0] < cards[key][0]:
                cards[key] = entry
    return cards


def upgraded_card(base):
    item = dict(base, upgrades=1, upgraded=True)
    preview = base.get("after_upgrade")
    if preview is None:
        return "base_copy", item
    for field in ("cost", "stats", "description"):
        if field in preview:
            item[field] = preview[field]
    keywords = set(base.get("keywords") or ())
    keywords.update(preview.get("added_keywords") or ())
    keywords.difference_update(preview.get("removed_keywords") or ())
    item["keywords"] = sorted(keywords) or None
    # A level-one preview would describe a different upgrade on multi-upgrade cards.
    item["after_upgrade"] = None
    return "upgrade_preview", item


def card_level_from_catalog(card, base):
    if base["max_upgrades"] == 0:
        return 0
    preview = base.get("after_upgrade")
    if preview is None:
        return None

    def signature(item):
        return item.get("cost"), item.get("stats") or {}, set(item.get("keywords") or ())

    _, upgraded = upgraded_card(base)
    matches_base = signature(card) == signature(base)
    matches_upgraded = signature(card) == signature(upgraded)
    if matches_base != matches_upgraded:
        return int(matches_upgraded)
    return None


def card_valuation_items(cards):
    for (ident, level), (_, source, base) in cards.items():
        if level != 0:
            continue
        yield "card", source, dict(base, upgrades=0)
        upgraded = cards.get((ident, 1))
        if upgraded is not None:
            _, upgraded_source, item = upgraded
        elif base.get("max_upgrades", int((base.get("type") or "").lower() not in ("curse", "status"))) > 0:
            upgraded_source, item = upgraded_card(base)
        else:
            continue
        yield "card", upgraded_source, dict(item, upgrades=1)


def valuation_items(traces, cards):
    from schema10_features import VOCAB

    relics = {}
    for trace in traces:
        for ident, entry in trace.relics.items():
            if ident not in relics or (entry[0] == "equipped" and relics[ident][0] != "equipped"):
                relics[ident] = entry
    for ident in VOCAB["models"]:
        if ident.startswith("RELIC."):
            relics.setdefault(ident, ("vocabulary", {"id": ident}))
    return (list(card_valuation_items(cards))
            + [("relic", source, item) for source, item in relics.values()])


def prepare_values(checkpoint, samples):
    import numpy as np
    from ppo_actor import evaluation_weights
    from schema10_features import ADDRESS

    global _weights, _states, _choice, _prior, _native, _encode_board
    _weights = evaluation_weights(checkpoint, "ema")
    schema = int(_weights["schema"])
    features = import_module(f"schema{schema}_features")
    native = import_module(f"schema{schema}_native")
    _encode_board = features.encode_board
    _states = [dict(sample, state=dict(sample["state"],
                   observed_history=features.CommandHistory(sample["state"]["observed_history"]))) for sample in samples]
    # Only the board and history enter the value head. The native policy path still needs one candidate.
    _choice = [ADDRESS.pack(-1, -1) + features.record("action/leave_room", {})]
    _prior = np.zeros(1, dtype=np.float32)
    _native = native.infer_native, native.library()


def infer_values(states):
    infer, dll = _native
    for batch in batched(states, 2):
        rows = [(_encode_board(state, (), ())[0], _choice, _prior) for state in batch]
        yield from map(float, infer(dll, _weights, rows, with_value=True, all_values=True, borrow=True)[2])


def value_item(entry):
    kind, source, item = entry
    ident = item["id"]
    samples = [sample for sample in _states if kind == "card" or not any(
        relic["id"] == ident for relic in sample["state"]["player"]["relics"] or ())]

    def intervene(sample):
        state = sample["state"]
        player = state["player"]
        if kind == "card":
            deck = [*player["deck"], item]
            player = dict(player, deck=deck, deck_size=len(deck))
        else:
            player = dict(player, relics=[*(player["relics"] or ()), item])
        return dict(state, player=player)

    deltas = [value - sample["base_macro_value"] for value, sample in
              zip(infer_values(map(intervene, samples)), samples, strict=True)]
    by_act = defaultdict(list)
    for sample, delta in zip(samples, deltas, strict=True):
        by_act[sample["act"]].append(delta)

    def stats(values):
        n = len(values)
        return dict(delta_v=mean(values) if n else None, base_n=n,
                    stderr=stdev(values) / n ** .5 if n > 1 else None)

    row = dict(id=ident, name=item_name(item), payload_source=source, **stats(deltas),
               by_act={str(act): stats(values) for act, values in sorted(by_act.items())})
    if kind == "card":
        row["upgrades"] = item["upgrades"]
        name = row["name"].rstrip("+")
        row["name"] = f"{name}+" if row["upgrades"] else name
    return kind, row


def verify_baselines():
    mismatches = [abs(value - sample["base_macro_value"]) for value, sample in zip(
        infer_values(sample["state"] for sample in _states), _states, strict=True)]
    if max(mismatches, default=0) > 1e-5:
        raise ValueError(f"Reconstructed EMA macro value differs from rollout by {max(mismatches)}")


def value_items(checkpoint, samples, items, workers):
    print(f"Scoring counterfactuals on {len(samples)} real macro states", flush=True)
    prepare_values(checkpoint, samples)
    verify_baselines()
    values = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers, initializer=prepare_values,
                             initargs=(checkpoint, samples)) as pool:
        for kind, row in pool.map(value_item, items, chunksize=4):
            values[kind].append(row)
    return dict(macro_sample=dict(count=len(samples), runs=len({sample["seed"] for sample in samples}),
                                  by_act={str(act): dict(Counter(sample["phase"] for sample in samples
                                                               if sample["act"] == act)) for act in (1, 2, 3)}),
                **{f"{kind}_values": sorted(rows, key=lambda row: (
                    row["delta_v"] is None, -(row["delta_v"] or 0), row["id"], row.get("upgrades", 0)))
                   for kind, rows in values.items()})
