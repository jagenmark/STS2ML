"""Paired solver pilot. Private selection only, never actor inputs or targets."""
from collections import defaultdict, deque
import os
import re

VERSION = "gap15936-v1"
SHARES = {"target": 2, "seed": 1, "human": 1, "explore": 1}
TARGET = {"MONSTER.QUEEN|MONSTER.TORCH_HEAD_AMALGAM", "MONSTER.AEONGLASS", "MONSTER.TEST_SUBJECT"}
REPLAY = {"MONSTER.TEST_SUBJECT", "MONSTER.CRUSHER|MONSTER.ROCKET"}


def enabled():
    return os.getenv("STS2_S14_GAP") == VERSION


def training(seed):
    m = re.fullmatch(r"S14_TRAIN_(\d+)_(\d+)_\d+", seed)
    return bool(m and int(m[2]) < 24 and int(m[1]) == 141 + int(m[2]))


def label(plans, items, recent, generation):
    # Keep every original reservation and use cap. Give each source to at
    # most one replay queue. Rotate first assignment between workers.
    seen = set(recent)
    for offset in range(6):
        lane = (generation + offset) % 6
        allocated = 0
        for i, ticket in enumerate(plans[lane]):
            key, _, _, mode, *_ = ticket
            kind, seed = ("human" if mode == "mix" else "explore"), None
            if not key.startswith("mix/"):
                e = items[key]
                enemy = e["group"][3]
                source = e["seed"]
                low_subject = enemy == "MONSTER.TEST_SUBJECT" and e["group"][4] < 2
                macro = enemy in REPLAY and (enemy not in TARGET or low_subject)
                if allocated < 3 and macro and source not in seen and training(source):
                    kind, seed = "seed", source
                    seen.add(source)
                    allocated += 1
                elif enemy in TARGET and not low_subject and (i + lane + generation) % 4:
                    # Preserve a quarter of these tickets for ordinary human chain draws.
                    kind = "target"
            plans[lane][i] = (*ticket, kind, seed)
    return plans


def consumed(plan, used):
    # Independent FIFO prefixes. Reject skips, repeats and foreign tickets.
    buckets = defaultdict(deque)
    keys = {}
    for ticket in plan:
        keys[ticket[0]] = ticket
        buckets[ticket[8]].append(ticket[0])
    if len(keys) != len(plan):
        raise ValueError("Duplicate gap reservation")
    for key in used:
        q = buckets[keys[key][8]] if key in keys else None
        if not q or q.popleft() != key:
            raise ValueError("Solver curriculum dispatch mismatch")
    return [keys[k] for k in used]


def next_ticket(plan, debt):
    available = {ticket[8] for ticket in plan}
    kind = max((k for k in SHARES if k in available), key=debt.get)
    i = next(i for i, t in enumerate(plan) if t[8] == kind)
    t = plan[i]
    del plan[i]
    return t


def charge(debt, kind):
    for k, weight in SHARES.items():
        # Bound catch-up if a queue runs dry.
        debt[k] = max(-10240, min(10240, debt[k] + weight - 5 * (kind == k)))


def practice(base):
    class Allocated(base):
        replay_seed = None
        targeted = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.debt = dict.fromkeys(SHARES, 0)

        def take(self):
            self.replay_seed = None
            self.targeted = False
            sel = self.selection
            if not self.reserved or not sel.plan:
                return super().take()
            t = next_ticket(sel.plan, self.debt)
            if t[8] == "seed":
                from schema14_bank import unpack
                entry, _ = unpack(t[2])
                if (not training(t[9]) or entry["seed"] != t[9] or entry["digest"] != t[0]
                        or entry["group"][3] not in REPLAY):
                    raise ValueError("Non-training seed")
                enemy = entry["group"][3].split("|")[0].removeprefix("MONSTER.")
                sel.metrics["gap_seed_from_"+enemy] += 1
                self.replay_seed = t[9]
                sel.used.append(t[0])
                sel.metrics["seed_starts"] += 1
                return False
            self.targeted = t[8] == "target"
            sel.plan.appendleft(t[:8])
            if self.targeted:
                # A solver target must retain its real deck even on boss one.
                from schema14_curriculum import Report
                return Report.take(sel, self.cache)
            return super().take()

        def capture_map(self, frame, action):
            if not self.replay_seed:
                super().capture_map(frame, action)

        def transition(self, before, frame):
            if self.reserved:
                if self.replay_seed:
                    kind = "seed"
                elif self.active and "human_source" in self.active:
                    kind = "human"
                elif self.active and self.targeted:
                    kind = "target"
                else:
                    kind = "explore"
                charge(self.debt, kind)
                self.selection.metrics["gap_"+kind+"_rows"] += 1
                if kind == "target":
                    enemy = self.active["group"][3].split("|")[0].removeprefix("MONSTER.")
                    self.selection.metrics["gap_opening_"+enemy] += 1
                if self.replay_seed:
                    if not frame.done and frame.state.get("in_combat") and not before.state.get("in_combat"):
                        board = frame.state.get("combat_state") or frame.state
                        group = "|".join(sorted(e["id"] for e in board.get("enemies", ())))
                        if group in REPLAY:
                            self.selection.metrics["gap_seed_reached_"+group.split("|")[0][8:]] += 1
                    return frame  # Full game, no recursive tickets or fresh statistics.
            return super().transition(before, frame)

        def checkpoint(self):
            d = super().checkpoint()
            if self.reserved:
                d["gap"] = dict(version=VERSION, debt=self.debt.copy(),
                                seed=self.replay_seed if self.c._frame is not None else None,
                                targeted=bool(self.active and self.targeted))
            return d

        def restore(self, data, snapshot):
            if "gap" in data:
                g = data["gap"]
                if (not self.reserved or g["version"] != VERSION or g["debt"].keys() != SHARES.keys()
                        or any(type(v) is not int or abs(v) > 10240 for v in g["debt"].values())
                        or type(g["targeted"]) is not bool
                        or (g["targeted"] and (not data["active"] or data["active"]["group"][3] not in TARGET))
                        or (g["seed"] is not None and (not training(g["seed"]) or data["active"]
                            or data["fresh"] or not snapshot or snapshot["seed"] != g["seed"]))):
                    raise ValueError("Invalid solver stream")
                self.debt = g["debt"].copy()
                self.replay_seed, self.targeted = g["seed"], g["targeted"]
            return super().restore(data, snapshot)

    return Allocated
