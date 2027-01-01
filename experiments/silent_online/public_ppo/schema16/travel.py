"""Persist the public map independent of the legacy S15 route history."""

from dataclasses import dataclass, field, replace

from . import paths
from .base import routes

_ROOMS = (*routes.ROOMS, "Elite", "RestSite", "Boss", "Ancient")
_DYNAMIC = (
    "max_single_upgrades",
    "feather_if_now",
    "boss_heal_if_now",
    "covered",
    "forced_before_rest",
    "elite_before_rest",
    "rest_possible",
    "shop_possible",
    "smiths_with_heal",
    "smiths_before_elite",
    "smiths_after_elite",
    "smiths_avoiding_elites",
    "smiths_and_heal_before_elite",
    "heal_if_now",
)
_FRONTIER = tuple("path." + k for k in (*paths.FIELDS, *_DYNAMIC))
CONTEXT_FIELDS = (
    *_FRONTIER,
    *(
        "travel." + k
        for k in (
            "map_known",
            "options",
            "boots",
            "hp",
            "missing_hp",
            "hp_fraction",
            "gold",
            "potions",
            "empty_slots",
            "bath_ready",
            "feather",
            "pantograph",
            "previous_fire",
            "previous_shop",
            "questions_to_dowsing",
            "event_only",
            "no_monster",
            "adjacent_shop",
            "vials",
            "miniature_tent",
            "regal_pillow",
            "heal_nominal",
            "humidifier",
            "sozu",
            "potion_capacity",
        )
    ),
    *(f"next.{bound}.{k}" for bound in ("min", "max") for k in _ROOMS),
)
ACTION_FIELDS = (
    *_FRONTIER,
    "travel.spend_boot",
    "travel.shop_blocked",
    "travel.question",
    *("next." + k for k in _ROOMS),
)


def _resources(player):
    result = {}
    hp, cap = player.get("hp"), player.get("max_hp")
    if hp is not None:
        result["hp"] = hp
        if cap:
            result.update(hp_fraction=hp / cap, missing_hp=max(0, cap - hp))
    if player.get("gold") is not None:
        result["gold"] = player["gold"]
    if player.get("potions") is not None:
        result["potions"] = len(player["potions"])
    if player.get("potion_slots") is not None:
        result["empty_slots"] = player["potion_slots"].count(-1)
        result["potion_capacity"] = len(player["potion_slots"])
    if player.get("relics") is not None:
        # A melted wax relic stays on the public bar but receives no hooks.
        relics = [r for r in player["relics"] if r.get("status") != "Disabled"]
        bath = next((r for r in relics if r["id"] == "RELIC.BATH_ROBES"), None)
        if not bath or "is_used_up" in bath or bath.get("status") in ("Disabled", "UsedUp"):
            result["bath_ready"] = int(
                bool(
                    bath
                    and not bath.get("is_used_up")
                    and bath.get("status") not in ("Disabled", "UsedUp")
                )
            )
        size = player.get("deck_size")
        if size is None and player.get("deck") is not None:
            size = len(player["deck"])
        feathers = sum(r["id"] == "RELIC.ETERNAL_FEATHER" for r in relics)
        if not feathers or size is not None:
            result["feather"] = 3 * ((size or 0) // 5) * feathers
        result["pantograph"] = 25 * sum(r["id"] == "RELIC.PANTOGRAPH" for r in relics)
        ids = [r["id"] for r in relics]
        result.update(
            vials=2 * ids.count("RELIC.BLOOD_VIAL") + ids.count("RELIC.FAKE_BLOOD_VIAL"),
            miniature_tent="RELIC.MINIATURE_TENT" in ids,
            regal_pillow=15 * ids.count("RELIC.REGAL_PILLOW"),
            humidifier=5 * ids.count("RELIC.STONE_HUMIDIFIER"),
            sozu="RELIC.SOZU" in ids,
        )
        if cap is not None:
            result["heal_nominal"] = cap * 3 // 10 + result["regal_pillow"]
    return result


def _decorate(row, resources, fire, upgradeable):
    if not row:
        return {}
    if fire is not None:
        row["covered"] = row["covered_with_previous" if fire else "covered_by_rests"]
    if upgradeable is not None:
        row["max_single_upgrades"] = min(upgradeable, row["RestSite.max"])
        for suffix in ("before_elite", "after_elite", "avoiding_elites"):
            stops = row.get("max_rests_" + suffix)
            if stops is not None:
                row["smiths_" + suffix] = min(upgradeable, stops)
        if "miniature_tent" in resources:
            for key, target in (
                ("RestSite.max", "smiths_with_heal"),
                ("max_rests_before_elite", "smiths_and_heal_before_elite"),
            ):
                if stops := row.get(key):
                    row[target] = min(upgradeable, stops - int(not resources["miniature_tent"]))
    row["forced_before_rest"] = int(row["Elite.to_rest.min"] > 0)
    row["elite_before_rest"] = int(row["Elite.to_rest.max"] > 0)
    row["rest_possible"] = int(row["RestSite.max"] > 0)
    row["shop_possible"] = int(row["Shop.max"] > 0)
    if "missing_hp" in resources:
        missing = resources["missing_hp"]
        if "feather" in resources and row["rest_possible"]:
            row["feather_if_now"] = min(missing, resources["feather"])
            if "heal_nominal" in resources:
                row["heal_if_now"] = min(missing - row["feather_if_now"], resources["heal_nominal"])
        if "bath_ready" in resources and "pantograph" in resources:
            row["boss_heal_if_now"] = (
                missing
                if resources["bath_ready"]
                else min(missing, resources["pantograph"] + resources["vials"])
            )
    return {"path." + k: v for k, v in row.items()}


def _boots(player):
    if player.get("relics") is None:
        return None
    for relic in player.get("relics", ()):
        if relic["id"] == "RELIC.WINGED_BOOTS":
            if relic.get("is_used_up") or relic.get("status") in ("UsedUp", "Disabled"):
                return 0
            value = relic.get("counter")
            return value if type(value) is int and 0 <= value <= 3 else None
    return 0


def _dowsing(player):
    cards = [c for c in player.get("deck", ()) if c["id"] == "CARD.DOWSING"]
    if not cards:
        return 0
    values = []
    for c in cards:
        fields = c.get("stats") or {}
        left = fields.get("rooms", fields.get("Rooms"))
        if type(left) in (float, int) and left in (1, 2, 3, 4):
            values.append(int(left))
    if 1 in values:
        return 1
    return min(values) if len(values) == len(cards) else None


@dataclass
class Travel:
    act: int
    memory: routes.Memory = field(default_factory=routes.Memory)
    topology: tuple = ()
    current: tuple | None = None
    opening: bool = True
    compass: bool | None = False
    compass_held: bool | None = False
    dowsing: int | None = 0
    dowsing_count: int | None = 0

    @classmethod
    def start(cls, act, complete):
        if complete:
            return cls(act)
        return cls(
            act,
            memory=routes.Memory(odds=None, fire=None, shop=None),
            opening=False,
            compass=None,
            compass_held=None,
            dowsing=None,
            dowsing_count=None,
        )

    def sync(self, state, layout=None):
        """Read a get_map response only when supplied by the offline caller.
        An observed replacement invalidates the old route even within one act.
        """
        player = (state.get("combat_state") or state).get("player") or state.get("player") or {}
        if player.get("relics") is not None:
            held = any(r["id"] == "RELIC.GOLDEN_COMPASS" for r in player["relics"])
            if not held:
                self.compass = False
            elif self.compass_held is False:
                self.compass = True
                self.topology, self.current = (), None
            self.compass_held = held
        if player.get("deck") is not None:
            visible = _dowsing(player)
            count = sum(c["id"] == "CARD.DOWSING" for c in player["deck"])
            if visible is not None:
                self.dowsing = visible
            elif self.dowsing_count == 0 and count == 1:
                self.dowsing = 4
            elif count != 1 or self.dowsing_count != 1:
                self.dowsing = None
            self.dowsing_count = count
        if layout is not None:
            if layout.get("type") != "map" or layout.get("context") != state.get("context"):
                raise ValueError("Public map and frame disagree")
            rows, boss = layout["rows"], layout.get("boss")
        elif "map_rows" in state:
            rows, boss = state["map_rows"], state.get("map_boss")
        else:
            return
        choices = state.get("choices", ()) if state.get("decision") == "map_select" else ()
        context = state.get("context") or {}
        topology, current = paths.read(
            rows,
            boss,
            choices,
            second_boss=bool(context.get("second_boss_id") or context.get("second_boss")),
        )
        visible = state.get("current_coord") or (layout or {}).get("current_coord")
        if visible:
            if current is not None and current != paths.coord(visible):
                raise ValueError("Inconsistent current public map point")
            current = paths.coord(visible)
        if current is not None:
            self.opening = current[0] == 0
        elif (state.get("context") or {}).get("floor") == 1 and self.current is None:
            self.opening = True
        if topology != self.topology:
            self.current = current
        elif current is not None:
            self.current = current
        self.topology = topology

    def modifiers(self, player):
        relics = {r["id"] for r in player.get("relics") or () if r.get("status") != "Disabled"}
        cards = {c["id"] for c in player.get("deck") or ()}
        full_deck = player.get("deck") is not None
        full_relics = player.get("relics") is not None
        event = (full_relics and self.compass) or (self.act == 3 and "CARD.LANTERN_KEY" in cards)
        no_monster = "RELIC.JUZU_BRACELET" in relics or (full_deck and self.dowsing == 1)
        odds = self.memory.odds
        if (
            not full_relics or self.compass is None or (self.act == 3 and not full_deck)
        ) and not event:
            event = None
        if (not full_relics or not full_deck or self.dowsing is None) and not no_monster:
            no_monster = None
        if event is None or (no_monster is None and not event):
            odds = None
        return replace(self.memory, odds=odds, no_monster=no_monster, event_only=event)

    def advance(self, player, point, kind, outcome):
        table = paths.table(self.topology)
        if point in table.nodes and table.nodes[point][0] != kind:
            raise ValueError("Selected point differs from the public map")
        self.current, self.opening = point, False
        mem = self.modifiers(player)
        blocked = table.blocked(point) if point in table.nodes else None
        if kind == "Unknown":
            if (
                not mem.event_only
                and not (blocked or self.memory.shop)
                and (blocked is None or self.memory.shop is None)
            ):
                mem = replace(mem, odds=None)
            if self.dowsing:
                self.dowsing = self.dowsing - 1 if self.dowsing > 1 else None
        mem = mem.advance(kind, outcome, blocked=bool(blocked))
        shop = None if kind == "Unknown" and outcome is None else mem.shop
        self.memory = replace(self.memory, odds=mem.odds, fire=mem.fire, shop=shop)

    def describe(self, state, event_features, upgradeable=None, *, include_actions=True):
        player = state.get("player", {})
        table = paths.table(self.topology)
        charges = _boots(player)
        memory = self.modifiers(player)
        resources = _resources(player)
        data = dict(resources, map_known=int(bool(self.topology)))
        for key, value in (
            ("boots", charges),
            ("previous_fire", memory.fire),
            ("previous_shop", memory.shop),
            ("questions_to_dowsing", self.dowsing if player.get("deck") is not None else None),
            ("event_only", memory.event_only),
            ("no_monster", memory.no_monster),
        ):
            if value is not None:
                data[key] = value
        choices = state.get("choices") if state.get("decision") == "map_select" else None
        roots = ()
        known_cost = True
        if choices is not None:
            linked = dict(table.next(self.current, 0))
            selected = []
            for choice in choices:
                point = paths.coord(choice)
                if (
                    charges
                    and point not in linked
                    and self.current not in table.nodes
                    and not self.opening
                ):
                    known_cost = False
                selected.append(
                    (
                        point,
                        int(bool(charges and point not in linked and self.current in table.nodes)),
                    )
                )
            roots = tuple(selected)
        elif charges is not None and (
            self.current in table.nodes or self.opening or (self.current and self.current[0] == 0)
        ):
            roots = table.next(self.current, charges)
        if choices is not None or (
            self.topology and (roots or (charges is not None and self.current in table.nodes))
        ):
            data["options"] = len(roots)
        aggregate, branches = ({}, {})
        if charges is not None and known_cost and roots and all(p in table.nodes for p, _ in roots):
            aggregate, branches = table.rows_from(roots, charges, branches=include_actions)
        out = _decorate(aggregate, resources, memory.fire, upgradeable)
        actions, probabilities = {}, []
        kinds = {paths.coord(c): c["type"] for c in (choices or ())}
        for point, jump in roots:
            kind = table.nodes[point][0] if point in table.nodes else kinds[point]
            if include_actions:
                row = _decorate(branches.get(point), resources, memory.fire, upgradeable)
                if charges is not None and known_cost:
                    row["travel.spend_boot"] = jump
                row["travel.question"] = int(kind == "Unknown")
            if kind == "Unknown":
                blocked = table.blocked(point) if point in table.nodes else None
                if include_actions and (
                    blocked or memory.shop or (blocked is not None and memory.shop is not None)
                ):
                    row["travel.shop_blocked"] = int(bool(blocked or memory.shop))
                chance = memory.options(bool(blocked))
                if (
                    not memory.event_only
                    and (blocked is None or memory.shop is None)
                    and not (blocked or memory.shop)
                ):
                    chance = None
                if chance is None:
                    # Preserve structural exclusions even with missing roll
                    # history. An ordinary pinned ? cannot be an elite.
                    chance = {k: 0 for k in _ROOMS if k not in routes.ROOMS}
                    if blocked or memory.shop:
                        chance["Shop"] = 0
                    if memory.no_monster:
                        chance["Monster"] = 0
                else:
                    chance = {k: chance.get(k, 0) for k in _ROOMS}
            else:
                chance = {k: float(k == kind) for k in _ROOMS} if kind in _ROOMS else None
            if chance is not None:
                probabilities.append(chance)
            if not include_actions:
                continue
            if chance is not None:
                row.update(("next." + k, p) for k, p in chance.items())
                if choices is not None:
                    for key, p in event_features.items():
                        if key.startswith("event.next.") and ("Event" in chance or p == 0):
                            row["event.p." + key.split(".")[-1]] = p * chance.get("Event", 0)
                        elif key.startswith("event.allowed.") and chance.get("Event") == 0:
                            row["event.p." + key.split(".")[-1]] = 0
            actions[point] = row
        if roots and len(probabilities) == len(roots):
            for name in _ROOMS:
                if not all(name in probs for probs in probabilities):
                    continue
                values = [probs[name] for probs in probabilities]
                out["next.min." + name] = min(values)
                out["next.max." + name] = max(values)
            data["adjacent_shop"] = any(
                (table.nodes[p][0] if p in table.nodes else kinds[p]) == "Shop" for p, _ in roots
            )
        out.update({"travel." + k: v for k, v in data.items()})
        return out, actions
