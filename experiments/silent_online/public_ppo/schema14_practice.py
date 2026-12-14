"""On-policy single-fight practice from verified fresh openings only."""
from copy import deepcopy
from dataclasses import replace
import hashlib

from schema14_env import _Progress, _canonical
import schema14_private as private

LANES = (0, 1, 2)  # one per disjoint worker group
RULE = "ad-silent-51b6ccba-single-v1"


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


class Practice:
    def __init__(self, collector, queue):
        self.c = collector
        self.queue = queue
        self.reserved = collector.lane in LANES
        self.active = None
        self.rows = self.rejected = 0
        collector.env.track_prefix = True

    def offer(self, frame):
        env = self.c.env
        if not env.commands or frame.state["decision"] != "combat_play":
            return
        ctx = frame.state["context"]
        if ctx.get("room_type") not in ("Monster", "Elite", "Boss"):
            return
        hp, maximum = health(frame.state)
        entry = dict(seed=env._seed, prefix=env.commands.copy(), history=deepcopy(env._history),
                     digest=signature(frame), hp=hp, maximum=maximum,
                     boss=ctx["room_type"] == "Boss", opening=enemies(frame.state),
                     private=self.c._record.checkpoint())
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
        if state["decision"] != "combat_play":
            return False
        env._seed, env._choices, env.commands = entry["seed"], [], []
        env._fresh, env._paid, env._smith = False, set(), False
        env._history = deepcopy(entry["history"])
        env._progress = _Progress()
        env._progress.act = state["context"]["act"]
        if state.get("act3_boss1_cleared"):
            env._progress.bosses.add((3, -1))
        frame = env._publish(state)
        if signature(frame) != entry["digest"]:
            return False
        record = entry["private"]
        source = private.restore(record, lane=record["lane"], trajectory=record["trajectory"],
                                 vocab=c.private_vocab)
        c._record = replace(source, lane=c.lane, trajectory=c._trajectory)
        c._frame, self.active = frame, entry
        return True

    def take(self):
        if not self.reserved or not self.queue:
            return False
        # Prefer boss openings, oldest first. A ticket is consumed exactly once.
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
        return dict(rule=RULE, active=self.active, queue=list(self.queue) if self.reserved else [])

    def restore(self, data, snapshot):
        if data["rule"] != RULE or (not self.reserved and (data["active"] or data["queue"])):
            raise ValueError("Invalid combat practice stream")
        if self.reserved:
            self.queue[:] = data["queue"]
        if data["active"] is None:
            return False
        if not self.start(data["active"]):
            raise ValueError("Practice opening diverged")
        env = self.c.env
        for digest, index in snapshot["choices"]:
            if env._digest != digest:
                raise ValueError("Practice replay diverged")
            self.c._frame = env.step(env.frame.actions[index])
        if env.snapshot() != snapshot:
            raise ValueError("Practice boundary diverged")
        return True
