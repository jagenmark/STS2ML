"""HUM-02. Replace planned generated mix only, preserving exact private save recipes."""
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


VERSION = "human-mix-v1"
ROSTERS = (
    "a6610bfec60582eaae7a8dec2328bd8e2515de1acf920af31ba5a6e34af8ce2e",
    "41999b742afe15b0cd1508a8073ec8bf93a6e83747084ec4856119b8c04c0b1a",
    "bcd44b7cf84a432a0f713f6c41fa29cbb2bdcf56449c12f7d6b960ae3a793515",
    "ade6cd770cc5d3dc2faf826ab5d2b35a8160d2d1fe8e981af036711ce7f8192f",
    "47291f905db5e4e0b8a2d5b5f1234c68b7188da026362f615f83cfea7197db35",
    "500a10cf92f7cc0f01bc76b53781eb50dc0c61c3cf1d5b4d72beb09b7df351fa",
)


RESET_VERSION = "human-mix-v2"
CHAIN_VERSION = "human-mix-v3"
RESET_ROSTERS = (
    "246f5e18b868378013d870a8f96e899a689556c35e07ffefb7a19e8fde80c49e",
    "f89de0b98ce4118036ed5f8897901c2d4b3f371616bb7ba63a592d1b34608939",
    "dbedb860648d9e083a7b4e295397436d6217607a88918df5db263f2373701e2b",
    "6eba73e4d3361e01b2266a47531d59a3572679f589e3db8596a875927a0a4974",
    "9672ec8f70b249ea22de6248c7babef49bdde2b86eaf55ca744c8f14168f39e5",
    "723518fe15bdee2c9a21ad6c513ca6ea008ddc4b9e852b37d07b7a84a5cafcdb",
)


def roster(folder, lane, *, reset=False):
    digest = (RESET_ROSTERS if reset else ROSTERS)[lane]
    raw = (folder / f"roster-{digest}.jsonl").read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Invalid human roster")
    return raw


def live_pool(folder, lane=None, *, reset=False):
    lanes = range(6) if lane is None else (lane,)
    rows = (json.loads(line) for i in lanes for line in roster(folder, i, reset=reset).splitlines())
    if reset:
        from schema14_macro import vocabulary
        ids = {json.loads(k)[2] for k in vocabulary()[0] if k.startswith('["str", "enchantment_state.id", ')}
        return HumanPool(rows, [], bounded=True, lane=lane, static_ids=ids, reset=True)
    return HumanPool(rows, [], bounded=True, lane=lane)


def source_slot(run):
    # A stable independent 10% partition stays out of all bounded draws.
    key = sha256(("hum02/" + run).encode()).digest()
    if int.from_bytes(key[:4], "big") % 10 == 0:
        return None
    return int.from_bytes(key[4:8], "big") % 24


def supported(mod, static_ids):
    return (isinstance(mod, dict) and set(mod) == {"id", "amount"}
            and isinstance(mod["id"], str) and mod["id"] in static_ids
            and mod["id"] != "ENCHANTMENT.GOOPY"
            and type(mod["amount"]) is int and mod["amount"] > 0)


def fresh_relic(model):
    # Save restoration skips AfterObtained. Never replay acquisition effects.
    record = dict(id=model, floor_added_to_deck=1)
    values = {"RELIC.WUPPY": (("MaxHp", 60), ("CurrentHp", 60)),
              "RELIC.PUMPKIN_CANDLE": (("KindleCount", 5),)}.get(model)
    if values:
        record["props"] = dict(ints=[dict(name=k, value=v) for k,v in values])
    return record


class HumanPool:
    """Choose one intact inventory per generated slot, sampling games uniformly."""

    def __init__(self, rows, quarantine, held_out=(), *, bounded=False, lane=None, static_ids=(), reset=False):
        if lane is not None and (not bounded or lane not in range(6)):
            raise ValueError("Invalid lane")
        self.reset = reset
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
            if row["run_id"] in excluded:
                continue
            checked = row
            if any("enchantment" in c for c in row["deck"]):
                if reset:
                    row = dict(row, deck=[c if supported(c.get("enchantment"), static_ids)
                                         else {k:v for k,v in c.items() if k != "enchantment"}
                                         for c in row["deck"]])
                if not static_ids and not reset:
                    continue
                mods = [c["enchantment"] for c in row["deck"] if "enchantment" in c]
                if not all(supported(m, static_ids) for m in mods):
                    continue
                checked = dict(row, deck=[{k:v for k,v in c.items() if k != "enchantment"}
                                          for c in row["deck"]])
            run, act, floor = _validate(checked)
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
    def load(cls, folder, held_out=(), *, bounded=False, lane=None, static_ids=(), reset=False):
        for name, pin in PINS.items():
            with (folder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
                    raise ValueError("Changed human export")
        report = json.loads((folder / "v0.114.0.joint.report.json").read_bytes())
        if report["patch"] != PATCH or not isinstance(report["quarantine"], list):
            raise ValueError("Wrong inventory report")
        with (folder / "v0.114.0.joint.jsonl").open(encoding="utf8") as stream:
            return cls(map(json.loads, stream), report["quarantine"], held_out, bounded=bounded, lane=lane, static_ids=static_ids, reset=reset)

    def scenario(self, ticket, floor, *, first_boss=False):
        """Return a separate save request or None to retain the original ticket."""
        if "synthetic" not in ticket or not ticket["synthetic"].startswith("mix/"):
            return None
        act, room, number = ticket["group"][:3]
        if first_boss:
            if (act, room, number) != (3, "Boss", 1) or not ticket.get("chain") or not self.reset or floor != 47:
                return None
        elif (act == 3 and room == 'Boss') or number == 2:
            return None
        if type(floor) is not int or floor < 1:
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
            if first_boss:
                # The adjacent floor is the depleted inventory before boss two.
                bucket = [(run, [r for r in rows if json.loads(r)["floor"] == floor]) for run, rows in bucket]
            available = [item for item in bucket if item[1] and item[0] not in self.used]
            if not available:
                return None
            run, choices = rng.choice(available)
            row = json.loads(rng.choice(choices))
            self.used.add(run)
        else:
            groups = self.groups.get((act, room.lower()), {})
            near = [[r for r in rows if abs(r["floor"] - floor) <= (0 if first_boss else 2)] for rows in groups.values()]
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
                                 current_upgrade_level=c["upgrades"],
                                 **({"enchantment":c["enchantment"]} if "enchantment" in c else {}))
                            for c in row["deck"]],
                      relics=[fresh_relic(r) if self.reset else dict(id=r, floor_added_to_deck=1)
                              for r in row["relics"]],
                      potions=[dict(id=p, slot_index=i) for i, p in enumerate(row["potions"])],
                      max_potion_slot_count=2 + sum(EXTRA_SLOTS.get(r, 0) for r in row["relics"]),
                      current_hp=row["hp"], max_hp=row["max_hp"])
        request = dict(req, load=dict(req["load"], json=json.dumps(data, separators=(",", ":"))),
                       map_relics=tuple((r, "Normal") for r in row["relics"]))
        # Keep provenance outside the simulator command and public actor input.
        return request, sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def replacement_report(pool):
    """Preserve the existing plan and fallback tickets."""
    from schema14_curriculum import Report

    class HumanReport(Report):
        chain_generation = None

        def take(self, cache):
            mode = self.plan[0][3] if self.plan else None
            payload = self.plan[0][2] if self.plan else None
            offset = len(self.used)
            ticket = super().take(cache)
            if not ticket:
                return ticket
            first = ticket.get("chain", False) and self.chain_generation is not None
            original = ticket
            if first:
                # Keep the real draw and its use cap. Substitute only on a verified match.
                nonce = f"mix/{self.chain_generation}/{pool.lane}/{offset}"
                if sha256(("boss/"+nonce).encode()).digest()[0] >= 64:
                    return original
                from schema14_curriculum import valid_shell, old
                self.metrics["human_chain_requests"] += 1
                _, save = old.unpack(payload)
                if not valid_shell(save):
                    self.metrics["human_chain_no_map"] += 1
                    return original
                ticket = dict(original, synthetic=nonce, history=[], prefix=[], digest=None,
                              synthetic_save=save.request())
            elif mode != "mix" or "synthetic" not in ticket:
                return ticket
            data = json.loads(ticket["synthetic_save"]["load"]["json"])
            floor = sum(len(act) for act in data["map_point_history"])
            candidate = pool.scenario(ticket, floor, first_boss=first)
            if candidate is None:
                self.metrics["human_chain_no_match" if first else "human_fallback"] += 1
                return original
            request, pin = candidate
            self.metrics["human_draws"] += 1
            if pool.reset:
                player, = json.loads(request["load"]["json"])["players"]
                self.metrics["human_enchanted"] += int(any("enchantment" in c for c in player["deck"]))
            act, room = ticket["group"][:2]
            self.metrics[f"human_a{act}_{room.lower()}"] += 1
            return dict(ticket, synthetic_save=request, human_source=pin)

    return HumanReport()
