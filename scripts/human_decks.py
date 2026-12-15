"""HUM-01. Offline Silent A10 prefixes from pinned, public per-build exports."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import re
import shutil

ROOT = Path("artifacts/human-decks")
LEGACY = "v0.111.0"
CURRENT = "v0.114.0"
SHA = {
    LEGACY: "fec9514e479cea1e7d36e4b40b8c3f0cfe15474af300c92e069682f8239fbab6",
    CURRENT: "758040c7586dad5b3c2c7a9f49659b5b0899b02e4603fbbeff4d29937acece7e",
    "v0.115.0": "4265cc54b8f0cd50bdf8211769ae2feb062561c1bb30a12fe696f18f161b72b4",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def seq(obj, key):
    # The game omits empty event arrays in schemas 10 and 12.
    values = obj.get(key, [])
    require(isinstance(values, list), "bad_array")
    return values


def entity(name, kind):
    require(isinstance(name, str) and re.fullmatch(kind + r"\.[A-Z0-9_]+", name), "bad_id")
    return name


def card(c):
    require(set(c) <= {"id", "current_upgrade_level", "floor_added_to_deck", "enchantment"}, "card_state")
    enchant = c.get("enchantment")
    if "enchantment" in c:
        require(isinstance(enchant, dict) and set(enchant) == {"id", "amount"}
                and type(enchant["amount"]) is int, "invalid_enchantment")
        require(enchant["id"] != "ENCHANTMENT.GOOPY", "dynamic_enchantment")
        enchant = (entity(enchant["id"], "ENCHANTMENT"), enchant["amount"])
    level = c.get("current_upgrade_level", 0)
    require(type(level) is int and level >= 0, "bad_upgrade")
    return (entity(c["id"], "CARD"), level, enchant)


def picks(s, kind):
    chosen = []
    for option in seq(s, kind + "_choices"):
        require(type(option["was_picked"]) is bool, "bad_pick")
        if option["was_picked"]:
            chosen.append(entity(option["choice"], kind.upper()))
    require(not (Counter(seq(s, "bought_" + kind + "s")) - Counter(chosen)), "missing_purchase")
    return chosen


def initial():
    names = ["STRIKE_SILENT"] * 5 + ["DEFEND_SILENT"] * 5
    return [("CARD." + n, 0, None) for n in names + ["NEUTRALIZE", "SURVIVOR", "ASCENDERS_BANE"]]


@dataclass
class State:
    deck: list = field(default_factory=initial)
    relics: list = field(default_factory=lambda: ["RELIC.RING_OF_THE_SNAKE"])
    potions: list = field(default_factory=list)
    hp: int = 0
    max_hp: int = 0

    def apply(self, s):
        self.hp, self.max_hp = s["current_hp"], s["max_hp"]
        require(type(self.hp) is type(self.max_hp) is int and 0 <= self.hp <= self.max_hp and self.max_hp > 0, "hp")
        require(s["is_affected_by_fur_coat"] is False, "fur_coat")
        for key in ("completed_quests",):
            require(not seq(s, key), key)
        gains = [card(c) for c in seq(s, "cards_gained")]
        picked = []
        for option in seq(s, "card_choices"):
            require(type(option["was_picked"]) is bool, "bad_pick")
            if option["was_picked"]:
                picked.append(option["card"]["id"])
        require(not (Counter(picked) - Counter(n for n, _, _ in gains)), "missing_gain")
        removed = [card(c) for c in seq(s, "cards_removed")]
        upgrades = seq(s, "upgraded_cards")
        changes = seq(s, "cards_transformed")
        for change in changes:
            removed.append(card(change["original_card"]))
            gains.append(card(change["final_card"]))
        # Disjoint mutations commute. Reject collisions between mutation types
        # on one ID: the floor log does not give a total ordering.
        enchanted = []
        for record in seq(s, "cards_enchanted"):
            require(isinstance(record, dict) and "card" in record and "enchantment" in record, "invalid_enchantment")
            target = card(record["card"])
            require(target[2] and record["enchantment"] == target[2][0], "invalid_enchantment")
            enchanted.append(target)
        downgrades = seq(s, "downgraded_cards")
        touched = set()
        for ids in ({c[0] for c in gains}, {c[0] for c in removed}, set(upgrades),
                    set(downgrades), {c[0] for c in enchanted}):
            require(not touched.intersection(ids), "mutation_order")
            touched.update(ids)
        for old in removed:
            require(old in self.deck, "missing_card")
            self.deck.remove(old)
        self.deck.extend(gains)
        for name, level, new_level in ([(n, 0, 1) for n in upgrades] +
                                       [(n, 1, 0) for n in downgrades]):
            variants = {c for c in self.deck if c[0] == name}
            require(len(variants) == 1, "ambiguous_upgrade")
            old = variants.pop()
            require(old[1] == level, "ambiguous_upgrade")
            self.deck[self.deck.index(old)] = (name, new_level, old[2])
        for target in enchanted:
            old = (target[0], target[1], None)
            require(old in self.deck, "missing_enchantment_target")
            self.deck[self.deck.index(old)] = target
        require(self.deck, "empty_deck")
        for name in seq(s, "relics_removed"):
            require(name in self.relics, "missing_relic")
            self.relics.remove(name)
        self.relics.extend(picks(s, "relic"))
        require(len(self.relics) == len(set(self.relics)), "duplicate_relic")
        for name in seq(s, "potion_used") + seq(s, "potion_discarded"):
            require(name in self.potions, "missing_potion")
            self.potions.remove(name)
        self.potions.extend(picks(s, "potion"))
        require(len(self.potions) <= 2, "potion_capacity")

    def snapshot(self, act, floor, room):
        return dict(schema="human-deck-v1", act=act, floor=floor, room=room,
                    deck=[dict(id=n, upgrades=u, **({"enchantment": dict(id=e[0], amount=e[1])} if e else {}))
                          for n, u, e in self.deck],
                    relics=self.relics.copy(), potions=self.potions.copy(),
                    hp=self.hp, max_hp=self.max_hp, verified=True, issues=[])


def snapshots(run, audit=None):
    state = State()
    floor = 0
    require(isinstance(run["map_point_history"], list) and run["map_point_history"], "history")
    for act, history in enumerate(run["map_point_history"], 1):
        require(act <= 3 and isinstance(history, list) and history, "act")
        for index, point in enumerate(history):
            require((index == 0) == (point["map_point_type"] == "ancient"), "ancient")
            require(not floor or state.hp > 0, "dead")
            rooms = point["rooms"]
            require(isinstance(rooms, list) and len(rooms) == 1, "room_count")
            room = rooms[0]["room_type"]
            require(room in ("event", "shop", "treasure", "rest_site", "monster", "elite", "boss"),
                    "room_type")
            require(index or room == "event", "opening")
            # Map state before entry. No current-floor player_stats or terminal inventory.
            if room in ("monster", "elite", "boss"):
                yield state.snapshot(act, floor, room)
            stats = point["player_stats"]
            require(isinstance(stats, list) and len(stats) == 1 and stats[0]["player_id"] == 1, "stats")
            if not floor:
                s = stats[0]
                require(type(s["hp_healed"]) is type(s["max_hp_gained"]) is int
                        and s["hp_healed"] - s["max_hp_gained"] == 56, "opening_hp")
            state.apply(stats[0])
            floor += 1
    # Aggregate diagnostic only, never filter or modify any prior row.
    if audit is not None and floor:
        p = run["players"][0]
        actual = Counter(card(c) for c in p["deck"])
        audit["complete"] += 1
        if (actual != Counter(state.deck)
                or Counter(c["id"] for c in p["relics"]) != Counter(state.relics)
                or Counter(c["id"] for c in p["potions"]) != Counter(state.potions)):
            audit["mismatch"] += 1


def cohort(r, patch):
    require(type(r["ascension"]) is int and r["build_id"] == patch and r["schema_version"] == (10 if patch == LEGACY else 12)
            and r["ascension"] == 10 and len(r["players"]) == 1
            and r["players"][0]["character"] == "CHARACTER.SILENT" and r["players"][0]["id"] == 1
            and r["game_mode"] == "standard" and r["modifiers"] == []
            and type(r["win"]) is bool and type(r["was_abandoned"]) is bool
            and not (r["win"] and r["was_abandoned"]), "cohort")
    if patch == LEGACY:
        source = r["sts2_fun"]
        require(source["is_valid"] is True and source["win"] is r["win"], "invalid")
        player = source["player_id"]
        require(type(player) is int and player > 0, "player")
    else:
        require(r["is_custom_game"] is False, "custom")
        player = r["player_token"]
        require(player is None or isinstance(player, str) and player.strip(), "player")
    start, duration, key = r["start_time"], r["run_time"], r["run_hash"]
    require(type(start) is type(duration) is int and start > 0 and duration >= 0
            and isinstance(key, str) and key.strip(), "metadata")
    rid = hashlib.sha256(f"hum01/{patch}/{key}".encode()).hexdigest()
    return rid, player, start, start + duration, r["win"]


def strong(n, wins):
    if n < 20:
        return None
    # Lower Wilson endpoint for a two-sided 95% interval.
    z, p = 1.96, wins / n
    lower = (p + z*z/(2*n) - z*((p*(1-p) + z*z/(4*n))/n)**0.5) / (1 + z*z/n)
    return lower > 0.30


def ratings(records):
    """Call separately per source/build. Include defeats and abandoned runs."""
    pending = defaultdict(list)
    totals = defaultdict(Counter)
    for rid, player, start, end, win in sorted(records, key=lambda x: x[2]):
        if player is None:
            yield rid, dict(strong=None)
            continue
        queue, counts = pending[player], totals[player]
        while queue and queue[0][0] < start:
            counts[heapq.heappop(queue)[1]] += 1
        n, wins = counts.total(), counts[True]
        yield rid, dict(prior_runs=n, prior_wins=wins,
                        strong=strong(n, wins))
        heapq.heappush(queue, (end, win))

def lines(path, prefix):
    with gzip.open(path) as stream:
        try:
            for line in stream:
                if line.endswith(b"\n"):
                    yield line
                elif not prefix:
                    raise ValueError("Incomplete record")
        except EOFError:
            if not prefix:
                raise


def export(patch):
    path = (Path("data/v0.111.0/silent-a10/sts2-fun-runs.jsonl.gz") if patch == LEGACY
            else ROOT / (patch + (".full.gz" if patch == CURRENT else ".gz")))
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == SHA[patch], "source_digest")
    counts, stops, meta, records = Counter(), Counter(), [], {}
    for line in lines(path, False):
        counts["lines"] += 1
        if b"CHARACTER.SILENT" not in line or not re.search(rb'"ascension":\s*10,', line):
            continue
        r = json.loads(line)
        try:
            info = cohort(r, patch)
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        rid, player, *_ = info
        if rid in records:
            require(records[rid] == line, "conflicting_duplicate")
            continue
        records[rid] = line
        meta.append(info)
        counts["runs"] += 1
        counts["anonymous"] += player is None
        counts["wins"] += r["win"]
        counts["abandoned"] += r["was_abandoned"]
    output = ROOT / (patch + ".joint.jsonl")
    audit = Counter()
    strong_players = set()
    players = {rid: player for rid, player, *_ in meta}
    quarantine = []
    exposure = Counter()
    with output.with_suffix(".tmp").open("w", encoding="utf8", newline="\n") as out:
        for rid, rating in ratings(meta):
            require(shutil.disk_usage(ROOT).free > 19 * 2**30, "disk")
            if rating["strong"]:
                strong_players.add(players[rid])
                counts["strong_runs"] += 1
            r = json.loads(records[rid])
            emitted = 0
            before = audit["mismatch"]
            try:
                for row in snapshots(r, audit):
                    row.update(run_id=rid, patch=patch, **rating)
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    counts["act" + str(row["act"])] += 1
                    counts["rows"] += 1
                    counts["strong_rows"] += rating["strong"] is True
                    exposure[str(row["act"]) + "/" + row["room"]] += 1
                    emitted += 1
            except (KeyError, TypeError, AttributeError, IndexError):
                stops["missing_or_malformed"] += 1
            except ValueError as exc:
                stops[str(exc)] += 1
            if audit["mismatch"] > before:
                quarantine.append(rid)
            counts["represented"] += emitted > 0
    output.with_suffix(".tmp").replace(output)
    counts["strong_players"] = len(strong_players)
    report = dict(patch=patch, sha256=SHA[patch], prefix=False, counts=counts, stops=stops, audit=audit, exposure=exposure, quarantine=quarantine)
    output.with_suffix(".report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(patch, counts, audit, stops, flush=True)


if __name__ == "__main__":
    import psutil
    process = psutil.Process()
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS") else 10)
    process.cpu_affinity([process.cpu_affinity()[-1]])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", choices=SHA)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    export(args.patch)
