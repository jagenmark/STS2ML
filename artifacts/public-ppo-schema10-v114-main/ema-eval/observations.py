"""Decision traces and inventory-only interventions for the frozen EMA panel."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import blake2b
from importlib import import_module
from statistics import mean, stdev

from telemetry import CALIBRATION_POINTS, is_ancient, percentage, shop_details

try:
    from itertools import batched
except ImportError:  # Python 3.11
    from itertools import islice

    def batched(iterable, n):
        if n < 1:
            raise ValueError("n must be at least one")
        iterator = iter(iterable)
        return iter(lambda: tuple(islice(iterator, n)), ())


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


def is_event_menu(state):
    # Potion replacement prompts reuse the event wire shape.
    return state["decision"] == "event_choice" and not any(
        option.get("option_id") == "POTION_KEEP" for option in state.get("options", ())
    )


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
        self.calibration_values = {}
        self.potions = {}
        self.belt = {}
        self.potion_actions = []
        self.pending_potion_slots = set()
        self.event_visits = {}
        self.last_map_value = None
        self.pending_option = None
        self.event_value = None
        self.act_floors = {}
        self.visits = set()
        self.shop_visits = {}
        self.affordable = {}
        self.purchases = []
        self.removed = []
        self.removal_choices = []
        self.transform_choices = []
        self.enchant_choices = []
        self.removable_curses = {}
        self.leaves = 0
        self.remove_requests = 0

    def rest_site_action(self, state, action, after):
        options = {option["index"]: option["option_id"].upper() for option in state["options"]
                   if option.get("is_enabled", True) and not option.get("is_locked")}
        chosen = options[action.args["option_index"]] if action.kind == "choose_option" else action.kind.upper()
        self.rest_site.append(dict(act=state["context"]["act"], floor=state["context"]["floor"],
                                   offered=list(options.values()), chosen=chosen,
                                   hp=state["player"]["hp"], max_hp=state["player"]["max_hp"]))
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
        deck = board["player"]["deck"]
        self.observe_cards(deck, "deck")
        for card in deck:
            if (card.get("type") or "").lower() != "curse":
                continue
            keywords = {str(word).lower() for word in (card.get("keywords") or ())}
            if "eternal" in keywords or card.get("is_removable") is False:
                continue
            self.removable_curses.setdefault((card["id"], int(card.get("upgrades") or 0)), item_name(card))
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
        if not self.act_floors:
            self.observe_potions(state)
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

    def observe_potions(self, state, used_slot=None, deferred=False):
        context = state["context"]
        act, floor = context["act"], context["floor"]
        self.act_floors[act] = max(floor, self.act_floors.get(act, 0))
        room_number = sum(self.act_floors.values())
        player = state["player"]
        by_index = {p["index"]: p for p in player.get("potions") or ()}
        belt = {slot: by_index[index] for slot, index in enumerate(player["potion_slots"]) if index in by_index}
        if used_slot is not None and not deferred:
            self.belt.pop(used_slot, None)
        if used_slot is not None and deferred:
            self.pending_potion_slots.add(used_slot)
        for slot in self.belt.keys() - belt.keys():
            del self.belt[slot]
            self.pending_potion_slots.discard(slot)
        for slot, potion in belt.items():
            self.potions[potion["id"]] = "belt", potion
            previous = self.belt.get(slot)
            if previous is None or previous[0] != potion["id"]:
                self.potion_actions.append(dict(kind="obtained", id=potion["id"], name=item_name(potion)))
                self.belt[slot] = potion["id"], room_number
                self.pending_potion_slots.discard(slot)

    def action(self, state, action, after):
        kind = action.kind
        board = state.get("combat_state") or state
        in_combat = board["decision"] == "combat_play"
        flight = self.active_encounter
        if kind == "end_turn" and flight is not None and in_combat and board.get("energy") is not None:
            flight["end_turns"] += 1
            flight["unused_energy"] += board["energy"]
        used_slot = None
        deferred = False
        if state["decision"] == "event_choice" and kind == "choose_option":
            selected = action.args["option_index"]
            if is_event_menu(state):
                self.event_action(state, selected)
            else:
                option = next(o for o in state["options"] if o["index"] == selected)
                if option["option_id"] == "POTION_REPLACE":
                    used_slot = option["physical_slot"]
                    player = state["player"]
                    index = player["potion_slots"][used_slot]
                    old = next(p for p in player["potions"] if p["index"] == index)
                    self.potion_actions.append(dict(kind="discarded", id=old["id"], name=item_name(old),
                                                    context="full_belt_out_of_combat"))
        if kind in ("use_potion", "discard_potion"):
            player = state["player"]
            index = action.args["potion_index"]
            slots = player["potion_slots"]
            slot = slots.index(index)
            potion = next(p for p in player["potions"] if p["index"] == index)
            context = state["context"]
            if kind == "use_potion":
                previous = self.belt.get(slot)
                self.potion_actions.append(dict(
                    kind="used", id=potion["id"], name=item_name(potion), combat=in_combat,
                    act=context["act"], floor=context["floor"], room_type=context["room_type"],
                    turn=(board.get("round") or None) if in_combat else None,
                    rooms_held=sum(self.act_floors.values()) - previous[1] if previous else None,
                ))
                used_slot = slot
                deferred = after["decision"] in ("card_select", "card_reward", "bundle_select") and in_combat
            else:
                location = "in_combat" if in_combat else "out_of_combat"
                fullness = "full_belt" if -1 not in slots else "open_slot"
                self.potion_actions.append(dict(kind="discarded", id=potion["id"], name=item_name(potion),
                                                context=f"{fullness}_{location}"))
        if in_combat:
            # Fairy in a Bottle triggers through the host without a potion action.
            after_potions = {p["index"]: p["id"] for p in after["player"].get("potions") or ()}
            after_belt = {slot: after_potions.get(index)
                          for slot, index in enumerate(after["player"]["potion_slots"])}
            for slot, (ident, received_at) in self.belt.items():
                if (ident == "POTION.FAIRY_IN_A_BOTTLE" and slot != used_slot
                    and slot not in self.pending_potion_slots and after_belt.get(slot) != ident
                    and kind != "discard_potion"):
                    context = state["context"]
                    self.potion_actions.append(dict(
                        kind="used", id=ident, name=item_name(self.potions[ident][1]), combat=True,
                        act=context["act"], floor=context["floor"], room_type=context["room_type"],
                        turn=board.get("round") or None, rooms_held=sum(self.act_floors.values()) - received_at,
                    ))
        self.observe_potions(after, used_slot, deferred)

    def decision_value(self, state, value, combat):
        # Called once per sampled policy decision, including sequential card selection.
        if not combat:
            context = state.get("context", {})
            act = context.get("act")
            if act == 2 or (act == 1 and context.get("floor", 0) >= 9):
                self.calibration_values.setdefault(CALIBRATION_POINTS[act], value)
        if self.pending_option and not combat:
            visit, key, before = self.pending_option
            visit["option_deltas"].append((key, value - before))
            self.pending_option = None
        if is_event_menu(state):
            visit = self.event_visit(state)
            if self.last_map_value is not None and "roll_delta_v" not in visit:
                visit["roll_delta_v"] = value - self.last_map_value
            self.event_value = value
        self.last_map_value = value if state["decision"] == "map_select" else None

    def event_visit(self, state):
        context = state["context"]
        act, floor, room = (context[key] for key in ("act", "floor", "room_type"))
        ident = state.get("event_id") or state["event_name"]
        return self.event_visits.setdefault((act, floor, ident), dict(
            id=ident, name=state["event_name"], act=act,
            ancient=is_ancient(ident, room),
            options={}, offered=set(), chosen=set(), option_deltas=[],
        ))

    def event_action(self, state, selected):
        visit = self.event_visit(state)
        for option in state["options"]:
            key = option.get("text_key") or option["title"]
            visit["options"][key] = option["title"]
            if option.get("is_enabled", True) and not option.get("is_locked"):
                visit["offered"].add(key)
            if option["index"] == selected:
                visit["chosen"].add(key)
                if self.event_value is not None:
                    self.pending_option = visit, key, self.event_value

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
                active["rounds"] = max(active["rounds"], board.get("round") or 0)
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
            self.active_encounter = dict(
                id=ident, name=name, act=act, floor=floor, room_type=room, start_hp=hp,
                deck_size=state["player"]["deck_size"], rounds=board.get("round") or 0,
                end_turns=0, unused_energy=0,
            )

    def observe_shop(self, state):
        from schema10_features import shop_item

        context = state["context"]
        visit = context["act"], context["floor"]
        self.visits.add(visit)
        gold = state["player"]["gold"]
        self.shop_visits.setdefault(visit, dict(act=visit[0], run_floor=sum(self.act_floors.values()),
                                                entry_gold=gold))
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
                if family == "potion":
                    self.potions.setdefault(ident, ("shop", item))
                if item["price"] is not None and item["price"] <= gold:
                    self.affordable[visit, family, item["index"], ident] = item_name(item)

    def removal_action(self, state, action, previous_choice):
        from schema11_features import selection_fields, selection_kind

        if state.get("in_combat") or state.get("combat_state"):
            return
        context = dict(state, previous_choice=previous_choice)
        kind = selection_kind(context)
        if kind not in ("remove", "transform", "enchant"):
            return
        if action.kind in ("include_card", "omit_card"):
            progress = state["subset_progress"]
            if progress["cursor"] + 1 < len(state["cards"]):
                return
            selected = set(progress["selected"])
            if action.kind == "include_card":
                selected.add(action.args["card_index"])
        elif action.kind in ("select_cards", "skip_select"):
            selected = {int(index) for index in action.args.get("indices", "").split(",") if index}
        else:
            return
        assert selected <= {card["index"] for card in state["cards"]}
        cards = [
            dict(id=card["id"], name=item_name(card), upgrades=upgrade_level(card),
                 is_curse=(card.get("type") or "").lower() == "curse", picked=card["index"] in selected)
            for card in state["cards"]
        ]
        choice = dict(max_select=state["max_select"], cards=cards)
        if kind == "transform":
            self.transform_choices.append(choice)
            return
        if kind == "enchant":
            native = state.get("card_selection") or {}
            ident = native.get("enchantment_id")
            if not ident:
                fields = selection_fields(context)
                ident = ".".join(filter(None, (fields.get("selection_event"), fields.get("selection_option"))))
                ident = ident or native.get("enchantment_name") or "ENCHANTMENT.UNKNOWN"
            name = native.get("enchantment_name") or item_name(dict(id=ident))
            self.enchant_choices.append(dict(choice, enchantment_id=ident, enchantment_name=name))
            return
        shop = previous_choice and previous_choice[0] == "remove_card"
        self.removal_choices.append(dict(choice, source="shop" if shop else "other"))
        if shop:
            price = previous_choice[2]["price"]
            self.removed.extend((card["id"], card["name"], card["upgrades"], price)
                                for card in cards if card["picked"])

    def shop_action(self, state, action):
        from schema10_features import shop_item

        kind = action.kind
        if kind == "remove_card":
            self.remove_requests += 1
        elif kind in ("leave_room", "leave_shop"):
            self.leaves += 1
            context = state["context"]
            self.shop_visits[context["act"], context["floor"]]["exit_gold"] = state["player"]["gold"]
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
                   for inventory in GOODS}, **rows, **shop_details(traces))


def _targets(choices, removal=False):
    cards = {}
    opportunities = 0
    for choice in choices:
        maximum = choice["max_select"]
        offered = Counter()
        for card in choice["cards"]:
            level = card["upgrades"]
            key = card["id"], level
            suffix = "+" if level == 1 else f"+{level}" if level else ""
            total = cards.setdefault(key, dict(
                id=card["id"], name=card["name"] + suffix, upgrades=level, is_curse=False, picked=0, offered=0,
            ))
            total["is_curse"] |= card["is_curse"]
            total["picked"] += card["picked"]
            offered[key] += 1
        for key, copies in offered.items():
            cards[key]["offered"] += min(copies, maximum)
        opportunities += bool(maximum and offered)
    rows = sorted((card for card in cards.values() if card["offered"]),
                  key=lambda card: (-card["picked"], card["id"], card["upgrades"]))
    for card in rows:
        card["rate_pct"] = percentage(card["picked"], card["offered"])
        if removal:
            card["remove_rate_pct"] = card["rate_pct"]
    return dict(opportunities=opportunities, cards=rows)


def summarize_card_modifications(traces):
    removals = [choice for trace in traces for choice in trace.removal_choices]
    groups = dict(total=_targets(removals, removal=True))
    for source in ("shop", "other"):
        groups[source] = _targets((c for c in removals if c["source"] == source), removal=True)
    transforms = _targets(c for trace in traces for c in trace.transform_choices)
    enchants = defaultdict(list)
    for trace in traces:
        for choice in trace.enchant_choices:
            enchants[choice["enchantment_id"]].append(choice)
    types = [dict(id=ident, name=choices[0]["enchantment_name"], **_targets(choices))
             for ident, choices in sorted(enchants.items())]
    return dict(removals=groups, transforms=transforms,
                enchants=dict(opportunities=sum(t["opportunities"] for t in types), by_enchantment=types))


def summarize_removals(traces, total_removals=None):
    if total_removals is None:
        total_removals = _targets((c for trace in traces for c in trace.removal_choices), removal=True)
    opportunities = total_removals["opportunities"]
    rows = [dict(card) for card in total_removals["cards"]]
    for row in rows:
        del row["rate_pct"]  # Keep the legacy report shape.
    cards = {(row["id"], row["upgrades"]): row for row in rows}
    curse_runs = Counter()
    curse_offered = curse_picked = runs_with_removable_curse = 0
    for trace in traces:
        run_curses = set(trace.removable_curses)
        for choice in trace.removal_choices:
            offered = [card for card in choice["cards"] if card["is_curse"]]
            run_curses.update((card["id"], card["upgrades"]) for card in offered)
            curse_offered += bool(choice["max_select"] and offered)
            curse_picked += any(card["picked"] for card in offered)
        for key, name in trace.removable_curses.items():
            level = key[1]
            suffix = "+" if level == 1 else f"+{level}" if level else ""
            total = cards.setdefault(key, dict(
                id=key[0], name=name + suffix, upgrades=level, is_curse=True, picked=0, offered=0,
            ))
            total["is_curse"] = True
        for key in run_curses:
            curse_runs[key] += 1
        runs_with_removable_curse += bool(run_curses)

    curse_cards = []
    for key, card in sorted(cards.items(), key=lambda item: (-item[1]["picked"], -curse_runs[item[0]], item[0])):
        if card["is_curse"]:
            entry = dict(card, remove_rate_pct=percentage(card["picked"], card["offered"]))
            curse_cards.append(entry)
    curses = dict(runs_with_removable_curse=runs_with_removable_curse,
                  cards=curse_cards,
                  picked=curse_picked, offered=curse_offered, opportunities=opportunities,
                  remove_rate_pct=percentage(curse_picked, curse_offered),
                  all_remove_rate_pct=percentage(curse_picked, opportunities))
    return rows, curses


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


def deck_card(item, level):
    """Project offers, hand cards and upgrade previews onto PlayerSummary.deck."""
    fields = ("id", "name", "cost", "type", "description", "max_upgrades", "costs_x",
              "star_cost", "stars_x", "enchantment", "enchantment_amount", "enchantment_state",
              "affliction", "affliction_amount", "affliction_state")
    card = {key: item[key] for key in fields if key in item}
    stats = {key.lower(): value for key, value in (item.get("stats") or {}).items()}
    keywords = sorted(item.get("keywords") or ())
    # At rest these instance flags have the deck defaults.
    card.update(upgrades=level, upgraded=bool(level), stats=stats or None,
                keywords=keywords or None, after_upgrade=item.get("after_upgrade"),
                exhaust_on_next_play=False, sly_this_turn="Sly" in keywords, retain_this_turn="Retain" in keywords)
    return card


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
        yield "card", source, deck_card(base, 0)
        upgraded = cards.get((ident, 1))
        if upgraded is not None:
            _, upgraded_source, item = upgraded
        elif base.get("max_upgrades", int((base.get("type") or "").lower() not in ("curse", "status"))) > 0:
            upgraded_source, item = upgraded_card(base)
        else:
            continue
        yield "card", upgraded_source, deck_card(item, 1)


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
            + [("relic", source, item) for source, item in relics.values()]
            + potion_valuation_items(traces))


def potion_valuation_items(traces):
    from schema10_features import VOCAB

    potions = {}
    for trace in traces:
        for ident, entry in trace.potions.items():
            if ident not in potions or entry[0] == "belt":
                potions[ident] = entry
    for ident in VOCAB["models"]:
        if ident.startswith("POTION."):
            potions.setdefault(ident, ("vocabulary", {"id": ident}))
    return [("potion", source, item) for source, item in sorted(potions.values(), key=lambda row: row[1]["id"])]


def prepare_values(checkpoint, samples, numpy_only=False, potions=False):
    import numpy as np
    from ppo_actor import evaluation_weights
    from schema10_features import ADDRESS

    global _weights, _states, _potion_states, _choice, _prior, _infer, _batch_size, _encode_board
    _weights = evaluation_weights(checkpoint, "ema")
    schema = int(_weights["schema"])
    features = import_module(f"schema{schema}_features")
    _encode_board = features.encode_board
    _states = [dict(sample, state=dict(sample["state"],
                   observed_history=features.CommandHistory(sample["state"]["observed_history"]))) for sample in samples]
    # Only the board and history enter the value head. The native policy path still needs one candidate.
    _choice = [ADDRESS.pack(-1, -1) + features.record("action/leave_room", {})]
    _prior = np.zeros(1, dtype=np.float32)
    if numpy_only:
        _infer = import_module(f"schema{schema}_model").infer_numpy
        _batch_size = 12
    else:
        from functools import partial

        native = import_module(f"schema{schema}_native")
        _infer = partial(native.infer_native, native.library(), borrow=True)
        _batch_size = 2
    _potion_states = potion_baselines() if potions else []


def infer_values(states):
    for batch in batched(states, _batch_size):
        rows = [(_encode_board(state, (), ())[0], _choice, _prior) for state in batch]
        yield from map(float, _infer(_weights, rows, with_value=True, all_values=True)[2])


def potion_baselines():
    expanded = {}
    for index, sample in enumerate(_states):
        state = sample["state"]
        player = state["player"]
        slots = player["potion_slots"]
        if -1 not in slots:
            expanded[index] = dict(state, player=dict(player, potion_slots=[*slots, -1]))
    values = dict(zip(expanded, infer_values(expanded.values()), strict=True))
    # Full belts get one extra slot in both arms of the contrast.
    return [dict(sample, state=expanded[index], base_macro_value=values[index]) if index in expanded
            else sample for index, sample in enumerate(_states)]


def value_item(entry):
    kind, source, item = entry
    ident = item["id"]
    if kind == "card":
        item = deck_card(item, item["upgrades"])
    if kind == "potion":
        samples = _potion_states
    elif kind == "relic":
        samples = [sample for sample in _states if not any(
            relic["id"] == ident for relic in sample["state"]["player"]["relics"] or ())]
    else:
        samples = _states

    def intervene(sample):
        state = sample["state"]
        player = state["player"]
        if kind == "card":
            deck = [*player["deck"], item]
            player = dict(player, deck=deck, deck_size=len(deck))
        elif kind == "relic":
            player = dict(player, relics=[*(player["relics"] or ()), item])
        else:
            potions = player["potions"] or []
            index = max((p["index"] for p in potions), default=-1) + 1
            slots = list(player["potion_slots"])
            slots[slots.index(-1)] = index
            potion = {key: item[key] for key in ("id", "name", "target_type", "vars", "description") if key in item}
            player = dict(player, potion_slots=slots, potions=[*potions, dict(potion, index=index)])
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


def value_items(checkpoint, samples, items, workers, *, numpy_only=False):
    print(f"Scoring counterfactuals on {len(samples)} real macro states", flush=True)
    if not samples or not items:
        raise ValueError("Valuation needs both macro states and intervention items")
    prepare_values(checkpoint, samples, numpy_only)
    verify_baselines()
    values = defaultdict(list)
    potions = any(kind == "potion" for kind, _, _ in items)
    with ProcessPoolExecutor(max_workers=workers, initializer=prepare_values,
                             initargs=(checkpoint, samples, numpy_only, potions)) as pool:
        for kind, row in pool.map(value_item, items, chunksize=4):
            values[kind].append(row)
    result = dict(macro_sample=dict(count=len(samples), runs=len({sample["seed"] for sample in samples}),
                                  by_act={str(act): dict(Counter(sample["phase"] for sample in samples
                                                               if sample["act"] == act)) for act in (1, 2, 3)}),
                **{f"{kind}_values": sorted(rows, key=lambda row: (
                    row["delta_v"] is None, -(row["delta_v"] or 0), row["id"], row.get("upgrades", 0)))
                   for kind, rows in values.items()})
    if potions:
        result["potion_valuation"] = dict(
            extra_slot_states=sum(-1 not in sample["state"]["player"]["potion_slots"] for sample in samples),
        )
    return result
