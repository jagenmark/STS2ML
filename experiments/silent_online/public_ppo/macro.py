"""Observable bookkeeping used by the certified route, merchant and selection policies."""

from sts2rl.encounter_draft import WeakEncounterPool
from sts2rl.merchant import PendingRelicPurchase
from sts2rl.selections import selection_goal


class MacroMemory:
    def __init__(self, state):
        from numeric import SCHEMA
        if SCHEMA >= 8:
            from public_odds import OddsMemory
            self.odds = OddsMemory()
        self.pool = WeakEncounterPool(state)
        self.purchases = PendingRelicPurchase()
        self.act3_rooms = 0
        self.goal = None

    def observe(self, before, action, after):
        if hasattr(self, "odds"):
            self.odds.observe(before, action, after)
        self.pool.observe(action.kind, after)
        self.act3_rooms += int(
            before["context"]["act"] == 3
            and action.kind == "select_map_node"
            and after["context"]["room_type"] == "Monster"
        )
        self.purchases.observe(before, action, after)
        if before["decision"] != "card_select":
            self.goal = selection_goal(before, action, detailed=True)

    def inputs(self):
        return dict(
            act1_normal_rooms=self.pool.normal_count,
            act3_normal_rooms=self.act3_rooms,
            group_probability=self.pool.group_probability,
            selection_goal=self.goal,
            paid_relics=[[i, *item] for i, item in sorted(self.purchases.paid.items())],
        )

    def snapshot(self):
        return dict(
            pool=vars(self.pool),
            **({"odds":vars(self.odds)} if hasattr(self,"odds") else {}),
            act3_rooms=self.act3_rooms,
            goal=self.goal,
            paid=self.inputs()["paid_relics"],
        )

    def restore(self, data):
        if hasattr(self,"odds"):
            self.odds.__dict__.update(data["odds"])
        self.pool.__dict__.update(data["pool"])
        self.act3_rooms = data["act3_rooms"]
        self.goal = data["goal"]
        self.purchases.paid = {i: (name, price) for i, name, price in data["paid"]}
