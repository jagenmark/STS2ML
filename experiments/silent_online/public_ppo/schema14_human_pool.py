"""HUM-02 private scenario builder. Never used by the live curriculum."""
from collections import defaultdict
from hashlib import sha256
import json
import random

from schema14_human import PATCH, _validate


class HumanPool:
    """Choose one intact inventory per generated slot, sampling games uniformly."""

    def __init__(self, rows, quarantine, held_out=()):
        excluded = set(quarantine).union(held_out)
        self.groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row["patch"] != PATCH:
                raise ValueError("Mixed patch")
            if row["run_id"] in excluded or any("enchantment" in c for c in row["deck"]):
                continue
            run, act, floor = _validate(row)
            if (not row["room"] in ("monster", "elite", "boss") or
                    len(row["potions"]) > 2 or not row["relics"] or
                    any(not c["id"].startswith("CARD.") for c in row["deck"]) or
                    any(not r.startswith("RELIC.") for r in row["relics"]) or
                    any(not p.startswith("POTION.") for p in row["potions"])):
                continue
            self.groups[act, row["room"]][run].append(row)

    @classmethod
    def load(cls, folder, held_out=()):
        report = json.loads((folder / "v0.114.0.joint.report.json").read_bytes())
        if report["patch"] != PATCH or not isinstance(report["quarantine"], list):
            raise ValueError("Wrong inventory report")
        with (folder / "v0.114.0.joint.jsonl").open(encoding="utf8") as stream:
            return cls(map(json.loads, stream), report["quarantine"], held_out)

    def scenario(self, ticket, floor):
        """Return a separate save request or None to retain the original ticket."""
        if "synthetic" not in ticket or not ticket["synthetic"].startswith("mix/"):
            return None
        act, room, number = ticket["group"][:3]
        if number == 2 or type(floor) is not int or floor < 1:
            return None
        groups = self.groups.get((act, room.lower()), {})
        near = [[r for r in rows if abs(r["floor"] - floor) <= 2] for rows in groups.values()]
        near = [rows for rows in near if rows]
        if not near:
            return None
        rng = random.Random("hum02-v1/" + ticket["synthetic"])
        row = rng.choice(rng.choice(near))
        req = ticket["synthetic_save"]
        data = json.loads(req["load"]["json"])
        if data["current_act_index"] != act - 1 or data["ascension"] != 10:
            raise ValueError("Wrong practice map")
        player, = data["players"]
        player.update(deck=[dict(id=c["id"], floor_added_to_deck=1,
                                 current_upgrade_level=c["upgrades"]) for c in row["deck"]],
                      relics=[dict(id=r, floor_added_to_deck=1) for r in row["relics"]],
                      potions=[dict(id=p, slot_index=i) for i, p in enumerate(row["potions"])],
                      current_hp=row["hp"], max_hp=row["max_hp"])
        request = dict(req, load=dict(req["load"], json=json.dumps(data, separators=(",", ":"))),
                       map_relics=tuple((r, "Normal") for r in row["relics"]))
        # Keep provenance outside the simulator command and public actor input.
        return request, sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def replacement_report(pool):
    """Private worker fixture. Preserve the existing plan and fallback tickets."""
    from schema14_curriculum import Report

    class HumanReport(Report):
        def take(self, cache):
            mode = self.plan[0][3] if self.plan else None
            ticket = super().take(cache)
            if not ticket or mode != "mix" or "synthetic" not in ticket:
                return ticket
            data = json.loads(ticket["synthetic_save"]["load"]["json"])
            floor = sum(len(act) for act in data["map_point_history"])
            candidate = pool.scenario(ticket, floor)
            if candidate is None:
                self.metrics["human_fallback"] += 1
                return ticket
            request, pin = candidate
            self.metrics["human_draws"] += 1
            return dict(ticket, synthetic_save=request, human_source=pin)

    return HumanReport()
