"""Private PERF-06 map saves for practice. No simulator starts on import.

Only a direct map-to-combat transition can populate the worker's bounded
cache. Tickets themselves always keep the full prefix. The cache is never
checkpointed, serialized to the learner, or consulted by the selector.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass
import json
import math
import sys
import time

from schema14_practice import Practice

ROOMS = ("Monster", "Elite", "Boss", "Unknown")
ODDS = tuple(f"unknown_map_point_{kind}_odds_value" for kind in ("monster", "elite", "treasure", "shop"))
TURN_COUNTERS = frozenset("RELIC." + name for name in (
    "LETTER_OPENER", "ORNAMENTAL_FAN", "KUNAI", "SHURIKEN", "KUSARIGAMA", "BRILLIANT_SCARF", "POCKETWATCH"))
LIMIT = 512 * 1024


@dataclass(frozen=True)
class MapSave:
    text: str
    relics: tuple
    seed: str
    command: dict
    position: int

    def request(self):
        return dict(cmd="save_restore", load=dict(cmd="load_save", json=self.text),
                    map_relics=self.relics, prefix=[self.command], act_list="seeded")


def target(state, action):
    if state["decision"] != "map_select" or action.kind != "select_map_node":
        return False
    matches = [x.get("type") for x in state["choices"]
               if (x["row"], x["col"]) == (action.args["row"], action.args["col"])]
    return len(matches) == 1 and matches[0] in ROOMS


def validate(reply, frame, seed, command, position, loads=json.loads):
    """Use None for unsupported inputs. A contradictory host identity is fatal."""
    if reply.get("success") is not True:
        return None
    text = reply.get("save_json")
    if type(text) is not str or not text:
        raise ValueError("Missing practice map save")
    if sys.getsizeof(text) > LIMIT:
        return None
    data = loads(text)
    if (data["schema_version"] != 22 or data["ascension"] != 10 or
            data["current_act_index"] != frame.state["context"]["act"] - 1 or
            data["rng"]["seed"] != seed or len(data["players"]) != 1 or
            data["players"][0]["character_id"] != "CHARACTER.SILENT"):
        raise ValueError("Practice map save identity mismatch")
    if (data.get("pre_finished_room") or {}).get("room_type") != "map":
        return None
    # Saved unknown-room odds are raw game values. They can be negative.
    odds = data["odds"]
    if any(type(odds[k]) not in (int, float) or not math.isfinite(odds[k]) for k in ODDS):
        raise ValueError("Invalid map odds")
    relics = frame.state["player"].get("relics")
    counters = reply.get("melted_counters")
    if not isinstance(relics, list) or not isinstance(counters, list):
        return None
    result = []
    for row, item, count in zip(relics, data["players"][0].get("relics", []), counters, strict=True):
        model = row["id"]
        if item["id"] != model:
            raise ValueError("Practice map relic order mismatch")
        if not isinstance(row.get("status"), str) or not row["status"]:
            return None
        slot = (model, row["status"])
        flags = (item.get("props") or {}).get("bools") or []
        melted = any(flag["name"] == "IsMelted" and flag["value"] is True for flag in flags)
        if count is not None:
            if model not in TURN_COUNTERS or not melted or type(count) is not int or not 0 <= count < 2**31:
                raise ValueError("Unexpected melted relic counter")
            slot += (count,)
        elif melted and model in TURN_COUNTERS:
            return None
        result.append(slot)
    return MapSave(text, tuple(result), seed, command, position)


class SaveCache:
    """One bounded lookup per worker. Hold a strong reference to avoid ID reuse."""
    def __init__(self):
        self.items = OrderedDict()
        self.stats = Counter()

    def put(self, ticket, save):
        if (save.seed != ticket["seed"] or len(ticket["prefix"]) != save.position + 1 or
                ticket["prefix"][-1] != save.command):
            raise ValueError("Map save does not match the recorded dispatch")
        self.items[id(ticket)] = (ticket, save)
        if len(self.items) > 24:
            self.items.popitem(last=False)
        self.stats["stored"] += 1
        self.stats["peak_text_bytes"] = max(self.stats["peak_text_bytes"],
            sum(sys.getsizeof(x.text) for _, x in self.items.values()))

    def take(self, ticket):
        pair = self.items.pop(id(ticket), None)
        if pair is None:
            self.stats["prefixes"] += 1
            return None
        entry, save = pair
        if (entry is not ticket or ticket["seed"] != save.seed or len(ticket["prefix"]) != save.position + 1
                or ticket["prefix"][-1] != save.command):
            raise ValueError("Practice ticket changed after capture")
        self.stats["restores"] += 1
        self.stats["avoided_commands"] += save.position
        return save


class SavedPractice(Practice):
    def __init__(self, *args, cache, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = cache
        self.pending = self.loading = None

    def capture_map(self, frame, action):
        if self.active or not target(frame.state, action):
            return
        env = self.c.env
        started = time.perf_counter_ns()
        reply = env._host.request(dict(cmd="write_continue_save", inline_save=True,
                                       capture_melted_counters=True))
        received = time.perf_counter_ns()
        wire = getattr(env._host, "_wire", None)
        self.pending = validate(reply, frame, env._seed, action.command(), len(env.commands),
                                loads=wire.choice if wire is not None else json.loads)
        self.cache.stats.update(captures=1, capture_rpc_ns=received-started,
                                validation_ns=time.perf_counter_ns()-received,
                                unsupported=int(self.pending is None))

    def transition(self, before, frame):
        try:
            return super().transition(before, frame)
        finally:
            # Unknown events, prompts and indirect fights never borrow this save.
            self.pending = None

    def offer(self, frame):
        previous = self.queue[-1] if self.queue else None
        super().offer(frame)
        if self.pending is not None and self.queue and self.queue[-1] is not previous:
            self.cache.put(self.queue[-1], self.pending)

    def request(self, entry):
        save = self.cache.take(entry)
        self.loading = entry if save else None
        return save.request() if save else super().request(entry)

    def start(self, entry, reply=None):
        # Both asynchronous dispatch and sync resume pass through the existing
        # opening signature, history, private-record and binding checks.
        ok = super().start(entry, reply)
        if self.loading is not None:
            if self.loading is not entry:
                raise ValueError("Practice restore ticket changed")
            self.loading = None
            if not ok:
                # The shortcut never authorizes a different opening. Replay this
                # same ticket from its seed once and verify again before sampling.
                self.cache.stats["map_mismatches"] += 1
                print("practice map mismatch, verifying full prefix", self.c.lane,
                      len(entry["prefix"]), entry.get("group"), flush=True)
                full = self.c.env._host.request(Practice.request(entry))
                if full is None:
                    raise ValueError("Missing practice prefix response")
                ok = super().start(entry, full)
                self.cache.stats["prefix_verified" if ok else "prefix_mismatches"] += 1
        return ok
