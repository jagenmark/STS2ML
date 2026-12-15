"""HUM-02 private scenario builder. Never used by the live curriculum."""
from collections import defaultdict
from hashlib import sha256
import json
import hashlib
import random

from schema14_human import PATCH, _validate


EXTRA_SLOTS = {"RELIC.POTION_BELT": 2, "RELIC.PHIAL_HOLSTER": 1, "RELIC.ALCHEMICAL_COFFER": 4}
PINS = {
    "v0.114.0.joint.jsonl": "bc6967f16a7cf72784a2933e61ac6255ce4659ddd600e45f517cad6a4d95f141",
    "v0.114.0.joint.report.json": "dc41b0bb293d9cf6254ee0398b3462d5f1a36c0c426b3d30b231a9c4fcfb0276",
}


def source_slot(run):
    # A stable independent 10% partition stays out of all bounded draws.
    key = sha256(("hum02/" + run).encode()).digest()
    if int.from_bytes(key[:4], "big") % 10 == 0:
        return None
    return int.from_bytes(key[4:8], "big") % 24


class HumanPool:
    """Choose one intact inventory per generated slot, sampling games uniformly."""

    def __init__(self, rows, quarantine, held_out=(), *, bounded=False, lane=None):
        if lane is not None and (not bounded or lane not in range(6)):
            raise ValueError("Invalid lane")
        self.bounded = bounded
        self.lane = lane
        self.generation = None
        self.used = set()
        self.index = defaultdict(dict)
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
            if not bounded:
                self.groups[act, row["room"]][run].append(row)
                continue
            slot = source_slot(run)
            if slot is None or (lane is not None and slot % 6 != lane):
                continue
            # One immutable record, multiple floor references. Avoid per-card dicts at rest.
            raw = json.dumps(row, separators=(",", ":")).encode()
            for target in range(max(1, floor-2), floor+3):
                self.index[slot, act, row["room"], target].setdefault(run, []).append(raw)
        self.index = {k: tuple(v.items()) for k, v in self.index.items()}

    @classmethod
    def load(cls, folder, held_out=(), *, bounded=False, lane=None):
        for name, pin in PINS.items():
            with (folder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
                    raise ValueError("Changed human export")
        report = json.loads((folder / "v0.114.0.joint.report.json").read_bytes())
        if report["patch"] != PATCH or not isinstance(report["quarantine"], list):
            raise ValueError("Wrong inventory report")
        with (folder / "v0.114.0.joint.jsonl").open(encoding="utf8") as stream:
            return cls(map(json.loads, stream), report["quarantine"], held_out, bounded=bounded, lane=lane)

    def scenario(self, ticket, floor):
        """Return a separate save request or None to retain the original ticket."""
        if "synthetic" not in ticket or not ticket["synthetic"].startswith("mix/"):
            return None
        act, room, number = ticket["group"][:3]
        if number == 2 or type(floor) is not int or floor < 1:
            return None
        rng = random.Random("hum02-v1/" + ticket["synthetic"])
        if self.bounded:
            _, gen, lane, offset = ticket["synthetic"].split("/")
            gen, lane = int(gen), int(lane)
            if gen < 0 or lane not in range(6) or not 0 <= int(offset) < 128 or (
                    self.lane is not None and lane != self.lane):
                raise ValueError("Wrong generated slot")
            if gen != self.generation:
                if self.generation is not None and gen < self.generation:
                    raise ValueError("Rebuild pool when rewinding a generation")
                self.generation = gen
                self.used.clear()
            bucket = self.index.get((6*(gen % 4)+lane, act, room.lower(), floor), ())
            if not bucket:
                return None
            # Select uniformly among sources still available, even in a thin stratum.
            available = [item for item in bucket if item[0] not in self.used]
            if not available:
                return None
            run, choices = rng.choice(available)
            row = json.loads(rng.choice(choices))
            self.used.add(run)
        else:
            groups = self.groups.get((act, room.lower()), {})
            near = [[r for r in rows if abs(r["floor"] - floor) <= 2] for rows in groups.values()]
            near = [rows for rows in near if rows]
            if not near:
                return None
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
                      max_potion_slot_count=2 + sum(EXTRA_SLOTS.get(r, 0) for r in row["relics"]),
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
