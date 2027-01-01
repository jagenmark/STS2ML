"""Compact public map and room history for a single frozen evaluation episode."""


def coord(point):
    return f"{point['row']},{point['col']}"


def inventory(player):
    return dict(gold=player["gold"], potions=[p.get("name") or p["id"] for p in player["potions"] or ()])


def attach_choices(acts, choices):
    """Bind the frozen evaluator's choice records to their actual rooms."""
    for number, act in acts.items():
        number = int(number)
        visits = act["visits"]
        for visit in visits:
            visit["decisions"] = []
        events = [e for e in choices["events"] if e["act"] == number]
        for ident in {e["id"] for e in events}:
            records = [e for e in events if e["id"] == ident]
            locations = [v for v in visits if v.get("event_id") == ident]
            if len(records) != len(locations):
                continue
            for record, visit in zip(records, locations):
                offered = [dict(id=k, name=record["options"][k], chosen=k in record["chosen"],
                                observed=[v for key, v in record["option_deltas"] if key == k])
                           for k in record["options"] if k in record["offered"]]
                visit["decisions"].append(dict(kind="ancient" if record["ancient"] else "event",
                                               id=ident, options=offered))
        rooms = {v.get("floor"): v for v in visits}
        for rest in choices["rest_site"]:
            if rest["act"] == number and (visit := rooms.get(rest["floor"])):
                opts = [dict(name=o, chosen=o == rest["chosen"]) for o in rest["offered"]]
                choice = dict(kind="rest", options=opts)
                if not visit["decisions"] or choice != visit["decisions"][-1]:
                    visit["decisions"].append(choice)
        rewards = [r for r in choices["card_reward"] if r["act"] == number]
        slots = [(v, a.removeprefix("Kort · ")) for v in visits for a in v["actions"] if a.startswith("Kort · ")]
        if len(rewards) == len(slots):
            for reward, (visit, taken) in zip(rewards, slots):
                cards = reward["cards"]
                picked = next((c["name"] for c in cards if c["picked"]), reward.get("alternative") or "Avstod")
                if picked == taken:
                    opts = [dict(id=c["id"], name=c["name"], chosen=c["picked"]) for c in cards]
                    if reward.get("alternative"):
                        opts.append(dict(name=reward["alternative"], chosen=True))
                    elif reward["skip"]:
                        opts.append(dict(name="Avstod", chosen=True))
                    visit["decisions"].append(dict(kind="cards", options=opts))


class EvalRoute:
    def __init__(self):
        self.acts = {}
        self.visit = None
        self.opening = {}
        self.treasure_seen = False

    def observe_treasure(self, lines, player):
        """Use only the current map move's engine output, after the policy step."""
        visit = self.visit
        if not visit or not any(line.startswith(b"[SIM] Treasure room ") for line in lines):
            return
        first = not self.treasure_seen
        self.treasure_seen = True
        visit["room"] = "Treasure"
        if (first and visit.get("automatic") and not visit.get("relic_changes")
                and visit["inventory"][0]["gold"] == visit["inventory"][-1]["gold"]
                and any(r["id"] == "RELIC.SILVER_CRUCIBLE" for r in player.get("relics") or ())
                and not any(line.startswith((b"[SIM] Auto-picking treasure", b"[SIM] Treasure relic pick:"))
                            for line in lines)):
            visit["empty_chest"] = "RELIC.SILVER_CRUCIBLE"

    def observe_opening(self, state):
        ctx = state["context"]
        number = ctx["act"]
        if number in self.acts or state["decision"] == "map_select":
            return
        if number not in self.opening:
            player = state["player"]
            self.opening[number] = dict(floor=ctx["floor"], room=ctx.get("room_type"),
                                        hp_in=player["hp"], hp_out=player["hp"], actions=[],
                                        inventory=[inventory(player)])
        self.visit = self.opening[number]

    def enter(self, view, legal, probabilities, action):
        if action.kind != "select_map_node":
            return
        ctx, player = view["context"], view["player"]
        number = ctx["act"]
        if number not in self.acts:
            nodes = {coord(p): dict(type=p["type"], children=list(map(coord, p["children"])))
                     for row in view["map_rows"] for p in row}
            boss = view["map_boss"]
            nodes[coord(boss)] = dict(type="Boss", name=boss.get("name"), icon=boss.get("id"), children=[])
            if second := ctx.get("second_boss_id"):
                key = f"{boss['row'] + 1},{boss['col']}"
                nodes[key] = dict(type="Boss", icon=second, name=second, children=[])
                nodes[coord(boss)]["children"].append(key)
            self.acts[number] = dict(name=ctx["act_name"], nodes=nodes, visits=[])
            if opening := self.opening.pop(number, None):
                key = f"0,{boss['col']}"
                opening["node"] = key
                nodes[key] = dict(type="Ancient", name=opening.get("event"), icon=opening.get("event_id"), children=[])
                self.acts[number]["visits"].append(opening)
        act = self.acts[number]
        nodes = act["nodes"]
        for choice in view["choices"]:
            nodes.setdefault(coord(choice), dict(type=choice["type"], children=[]))
        previous = act["visits"][-1] if act["visits"] else None
        if previous and nodes[previous["node"]]["type"] == "Ancient" and not nodes[previous["node"]]["children"]:
            nodes[previous["node"]]["children"] = [coord(p) for p in view["choices"]]
        selected = coord(action.args)
        carried = inventory(player)
        decision = dict(hp=player["hp"], max_hp=player["max_hp"], **carried,
                        chosen=selected, options=[dict(node=coord(a.args), p=float(p))
                                                  for a, p in zip(legal, probabilities, strict=True)
                                                  if a.kind == "select_map_node"])
        if len(legal) != len(decision["options"]):
            decision["non_route_probability"] = sum(
                float(p) for a, p in zip(legal, probabilities, strict=True) if a.kind != "select_map_node"
            )
        if previous:
            previous["next"] = decision
        self.visit = dict(node=selected, hp_in=player["hp"], hp_out=None, actions=[], inventory=[carried])
        act["visits"].append(self.visit)

    def after(self, before, action, state):
        visit = self.visit
        if visit is None:
            return
        ctx = state["context"]
        hp = state["player"]["hp"]
        carried = inventory(state["player"])
        if visit["inventory"][-1] != carried:
            visit["inventory"].append(carried)
        visit["hp_out"] = 0 if state["decision"] == "game_over" and state.get("victory") is False else hp
        if action.kind == "select_map_node":
            visit.update(floor=ctx["floor"], room=ctx.get("room_type"))
            if state["decision"] == "map_select" and ctx["act"] == before["context"]["act"]:
                visit["automatic"] = True
        if "relics" in before["player"] and "relics" in state["player"]:
            old, new = (p["player"]["relics"] or [] for p in (before, state))
            if old != new:
                for change, source, other in (("added", new, old), ("removed", old, new)):
                    remaining = [r["id"] for r in other]
                    for relic in source:
                        if relic["id"] in remaining:
                            remaining.remove(relic["id"])
                        else:
                            visit.setdefault("relic_changes", []).append(
                                dict(change=change, id=relic["id"], name=relic.get("name") or relic["id"]))
        for observed in (before, state):
            if observed.get("event_name") and observed["context"]["act"] == before["context"]["act"]:
                visit.update(event=observed["event_name"], event_id=observed.get("event_id"))
        # A macro choice is bound to the exact room in which it was dispatched.
        if before["decision"] in ("rest_site", "event_choice"):
            key = action.args.get("option_index")
            options = before.get("options", [])
            if isinstance(key, int) and 0 <= key < len(options):
                visit["actions"].append(options[key].get("title") or options[key].get("option_id") or str(key))
        if before["decision"] == "card_reward" and action.kind != "use_potion":
            card = next((c for c in before["cards"] if c["index"] == action.args.get("card_index")), None)
            choice = (card.get("name") or card["id"]) if card else action.args.get("option_id") or "Avstod"
            visit["actions"].append("Kort · " + choice)

    def export(self, trace):
        exported = {}
        for number, act in self.acts.items():
            visits = [dict(visit) for visit in act["visits"]]
            by_floor = {v["floor"]: v for v in visits if "floor" in v}
            for fight in trace.encounters:
                if fight["act"] == number and (visit := by_floor.get(fight["floor"])):
                    visit.setdefault("fights", []).append({k: fight[k] for k in ("name", "start_hp", "end_hp")})
            exported[number] = dict(act, visits=visits)
        return exported
