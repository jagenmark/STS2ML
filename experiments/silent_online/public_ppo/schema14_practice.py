"""On-policy single-fight practice from verified fresh openings only."""
from copy import deepcopy
from dataclasses import replace
import hashlib

from schema14_env import _Progress, _SNAPSHOT, _canonical, _snapshot_version
import schema14_private as private
from schema14_selection import SELECTOR

LANES = (0, 1, 2)  # one per disjoint worker group
RULE = "ad-silent-51b6ccba-single-v1"
OPENINGS = "first-choice-v1"


def combat(state):
    return bool(state.get("decision") == "combat_play" or state.get("combat_state") or state.get("in_combat"))


def health(state):
    board = state.get("combat_state") or state
    return board["player"]["hp"], board["player"]["max_hp"]


def enemies(state):
    result = {}
    for enemy in (state.get("combat_state") or state).get("enemies", ()):
        maximum = enemy["max_hp"]
        later = {111: 525, 212: 313}.get(maximum, 0) if enemy["id"] == "MONSTER.TEST_SUBJECT" else 0
        result.setdefault(enemy["id"], []).append([maximum + later, max(0, enemy["hp"]) + later])
    return result


def damage(start, end):
    total = sum(m for group in start.values() for m, hp in group)
    left = sum(hp for key, group in start.items() for m, hp in end.get(key, [])[:len(group)])
    return max(0., min(1., 1 - left / total)) if total else 0.


def reward(won, hp, maximum, final, boss, fraction):
    # Saved bosses occupy a boss slot. No potion cost or run milestones.
    score = (1. if won else -1.) + (final - hp) / maximum
    return score + (0.5 if won else 0.5 * fraction) if boss else score


def signature(frame):
    return hashlib.sha256(_canonical([frame.state, [a.command() for a in frame.actions]])).hexdigest()


def _copy_history(history):
    """Copy Lane's scalar rows, retaining deepcopy semantics for other histories."""
    if type(history) is not list:
        return deepcopy(history)
    result = []
    seen = set()
    for pair in history:
        if type(pair) is not list or len(pair) != 2:
            return deepcopy(history)
        kind, row = pair
        # A repeated row (including a repeated pair) must stay shared in the copy.
        if type(kind) is not str or type(row) is not dict or id(row) in seen:
            return deepcopy(history)
        seen.add(id(row))
        for key, value in row.items():
            if (type(key) is not str or
                    (type(value) is not str and type(value) is not int and value is not None)):
                return deepcopy(history)
        result.append([kind, row.copy()])
    return result


def _first_decision(state, openings):
    if state["decision"] == "combat_play":
        return True
    if not openings or state["decision"] != "card_select" or state.get("in_combat") is not True:
        return False
    # combat-v2 labels the top-level prompt. The nested combat board verifies
    # the room and provides HP and enemies. Never advance past the prompt.
    board = state.get("combat_state")
    return (isinstance(board, dict) and board.get("decision") == "combat_play"
            and board.get("context") == state.get("context")
            and state.get("subset_progress", {"cursor": 0, "selected": []}) ==
            {"cursor": 0, "selected": []})


def _boss_progress(env, state):
    # Only observations from this fresh game can contribute proof. A prompt
    # has a real combat board even before the first top-level combat_play.
    seen = env._progress.bosses.copy()
    ctx = state["context"]
    if state["decision"] == "card_select":
        seen.add((ctx["act"], ctx["floor"]))
    return dict(bosses=[list(pair) for pair in sorted(seen)], paid_first=env._progress.paid_first)


def _restore_boss_progress(env, entry):
    """Run only after matching the opening and ordered menu, never on a fresh game."""
    group = entry.get("group")
    progress = entry.get("boss_progress")
    state = env.frame.state
    ctx = state["context"]
    act, room = ctx["act"], ctx["room_type"]
    if room != "Boss":
        if progress is not None or entry["boss"] or (group and group[1] == "Boss"):
            raise ValueError("Unexpected boss progress outside a boss fight")
        return
    floor = ctx["floor"]
    current = (act, floor)
    if entry["boss"] is not True or type(floor) is not int or floor <= 0:
        raise ValueError("Invalid boss opening")
    if group:
        hp, maximum = health(state)
        opening = enemies(state)
        ids = sorted(k for k, members in opening.items() for _ in members)
        if (group[:2] != [act, "Boss"] or type(group[2]) is not int
                or group[2] not in ((1, 2) if act == 3 else (0,))
                or opening != entry["opening"] or (hp, maximum) != (entry["hp"], entry["maximum"])
                or group[3:] != ["|".join(ids), min(3, 4*hp//maximum)]):
            raise ValueError("Boss ticket contradicts the verified opening")
    if progress is None:
        # Legacy selector tickets saved the original fresh paid_first bit
        # as group[2]. An older ticket without it cannot prove the first win.
        if group and group[:3] == [3, "Boss", 2]:
            env._progress.bosses.add((3, -1))
            env._progress.paid_first = True
        return
    if (not group or set(progress) != {"bosses", "paid_first"}
            or progress["paid_first"] is not (group[2] == 2)):
        raise ValueError("Contradictory boss progress")
    pairs = progress["bosses"]
    if (not isinstance(pairs, list) or not pairs
            or any(not isinstance(p, list) or len(p) != 2 or type(p[0]) is not int
                   or type(p[1]) is not int or not 1 <= p[0] <= act or p[1] <= 0 for p in pairs)):
        raise ValueError("Malformed boss progress")
    proof = {tuple(p) for p in pairs}
    if (pairs != [list(p) for p in sorted(proof)] or max(proof) != current
            or sum(a == act for a, _ in proof) != 1 + int(progress["paid_first"])
            or any(sum(a == prior for a, _ in proof) != 1 for prior in range(1, act))
            or env._progress.paid_first and not progress["paid_first"]):
        raise ValueError("Incomplete or inconsistent boss history")
    env._progress.bosses = proof
    env._progress.paid_first = progress["paid_first"]


class Practice:
    def __init__(self, collector, queue, selection=None, *, openings=False):
        if openings and selection is None:
            raise ValueError("Verified openings require the practice selector")
        self.openings = openings
        self.selection = selection
        self.fresh = None
        self.c = collector
        self.queue = queue
        self.reserved = collector.lane in LANES
        self.active = None
        self.rows = self.rejected = 0
        collector.env.track_prefix = True

    def offer(self, frame):
        env = self.c.env
        if not env.commands or not _first_decision(frame.state, self.openings):
            return
        ctx = frame.state["context"]
        if ctx.get("room_type") not in ("Monster", "Elite", "Boss"):
            return
        hp, maximum = health(frame.state)
        entry = dict(seed=env._seed, prefix=env.commands.copy(), history=_copy_history(env._history),
                     digest=signature(frame), hp=hp, maximum=maximum,
                     boss=ctx["room_type"] == "Boss", opening=enemies(frame.state),
                     private=self.c._record.checkpoint())
        if self.selection is not None:
            act, room = ctx["act"], ctx["room_type"]
            boss = 1 + int(env._progress.paid_first) if act == 3 and room == "Boss" else 0
            ids = sorted(k for k, group in entry["opening"].items() for _ in group)
            entry["group"] = [act, room, boss, "|".join(ids), min(3, 4*hp//maximum)]
            self.fresh = [entry["seed"], entry["group"], hp, maximum]
        if self.openings and entry["boss"]:
            entry["boss_progress"] = _boss_progress(env, frame.state)
        self.queue.append(entry)
        if len(self.queue) > 24:
            self.queue.pop(0)

    @staticmethod
    def request(entry):
        return dict(cmd="training_restore", seed=entry["seed"], history=entry["prefix"],
                    ascension=10, act_list="seeded")

    def start(self, entry, reply=None):
        c, env = self.c, self.c.env
        state = env._decision(env._host.request(self.request(entry)) if reply is None else reply)
        if not _first_decision(state, self.openings):
            return False
        env._seed, env._choices, env.commands = entry["seed"], [], []
        env._replayed_play = False
        env._snapshot_version = _SNAPSHOT
        if getattr(env, "macro_enabled", False):
            # A practice restore has no public path prefix. It only emits combat decisions.
            env.macro_memory = None
        env._fresh, env._paid, env._smith = False, set(), False
        env._history = deepcopy(entry["history"])
        env._progress = _Progress()
        env._progress.act = state["context"]["act"]
        if state.get("act3_boss1_cleared"):
            env._progress.bosses.add((3, -1))
        frame = env._publish(state)
        if entry.get("synthetic") and entry["digest"] is None:
            ctx = state["context"]
            if [ctx["act"],ctx["room_type"]] != entry["group"][:2]:
                raise ValueError("Generated practice changed encounter category")
            hp, maximum = health(state)
            opening = enemies(state)
            ids = sorted(k for k, group in opening.items() for _ in group)
            entry.update(digest=signature(frame), hp=hp, maximum=maximum, opening=opening,
                         group=entry["group"][:3]+["|".join(ids), min(3,4*hp//maximum)])
        if signature(frame) != entry["digest"]:
            return False
        if self.openings:
            _restore_boss_progress(env, entry)
        record = entry["private"]
        source = private.restore(record, lane=record["lane"], trajectory=record["trajectory"],
                                 vocab=c.private_vocab)
        c._record = replace(source, lane=c.lane, trajectory=c._trajectory)
        c._frame, self.active = frame, entry
        return True

    def take(self):
        if not self.reserved or not self.queue:
            return False
        if self.selection is not None:
            i = self.selection.choose(self.queue, self.c.seed, self.c.lane, self.c._trajectory)
            return self.queue.pop(i)
        # Legacy control only.
        index = next((i for i, t in enumerate(self.queue) if t["boss"]), 0)
        return self.queue.pop(index)

    def draw(self):
        entry = self.take()
        if not entry:
            return False
        if self.start(entry):
            return True
        self.rejected += 1
        return False

    def transition(self, before, frame):
        if not self.active:
            if self.fresh and (frame.done or not combat(frame.state)):
                seed, group, hp, maximum = self.fresh
                self.fresh = None
                if not frame.step_limit:
                    survived = not frame.done or frame.won
                    loss = max(0, hp - health(frame.state)[0]) if survived else 0
                    self.selection.observe(seed, group, survived, round(10000 * loss / maximum))
            if not frame.done and not combat(before.state) and combat(frame.state):
                self.offer(frame)
            return frame
        self.rows += 1
        if not frame.done and combat(frame.state):
            return replace(frame, reward=0.)
        entry = self.active
        self.active = None
        won = not frame.done or frame.won
        hp = health(frame.state)[0] if won else 0
        fraction = damage(entry["opening"], enemies(before.state)) if not won and entry["boss"] else 0.
        score = reward(won, entry["hp"], entry["maximum"], hp, entry["boss"], fraction)
        return replace(frame, done=True, won=won, reward=-1. if frame.step_limit else score)

    def checkpoint(self):
        data = dict(rule=RULE, active=self.active, queue=list(self.queue) if self.reserved else [])
        if self.openings:
            data["openings"] = OPENINGS
        if self.selection is not None:
            data.update(selector=SELECTOR, fresh=self.fresh)
            if self.reserved:
                data["history"] = list(self.selection.history)
        return data

    def restore(self, data, snapshot):
        if data["rule"] != RULE or (not self.reserved and (data["active"] or data["queue"])):
            raise ValueError("Invalid combat practice stream")
        if "openings" in data and (not self.openings or data["openings"] != OPENINGS):
            raise ValueError("Practice checkpoint requires matching opening rules")
        if "selector" in data:
            if data["selector"] != SELECTOR or self.selection is None:
                raise ValueError("Incompatible practice selector")
            self.fresh = data["fresh"]
            if self.reserved:
                for record in data["history"]:
                    self.selection.observe(*record)
        if self.reserved:
            self.queue[:] = data["queue"]
        if data["active"] is None:
            return False
        return self.restore_active(data["active"], snapshot)

    def restore_active(self, entry, snapshot):
        version = _snapshot_version(snapshot)
        if not self.start(entry):
            raise ValueError("Practice opening diverged")
        env = self.c.env
        # Practice starts from a verified opening and bypasses Lane.restore.
        # Replay every saved choice under the contract of the active fight.
        env._snapshot_version = version
        for digest, index in snapshot["choices"]:
            if (env._digest != digest or type(index) is not int
                    or not 0 <= index < len(env.frame.actions)):
                raise ValueError("Practice replay diverged")
            self.c._frame = env.step(env.frame.actions[index])
            if self.active.get("chain"):
                self.c._frame = self.bridge(self.c._frame)
        if env.snapshot() != snapshot:
            raise ValueError("Practice boundary diverged")
        return True
