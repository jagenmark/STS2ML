"""RL-01 training-only reservation and selection. Loaded only by the private launcher."""

from base64 import b64decode
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import json
import os
from random import Random
import re
from threading import RLock
import zlib

from encounter_replay import EncounterPool, ReplayManager, SAVE_REPLAY_KIND
from pipeline_state import LANES


@dataclass(frozen=True)
class Allocation:
    lanes: int = 0
    selection: str = "uniform"

    def __post_init__(self):
        if type(self.lanes) is not int or not 0 <= self.lanes < LANES:
            raise ValueError("Keep at least one full-run lane")
        if self.selection not in ("uniform", "uncertainty") or (not self.lanes and self.selection != "uniform"):
            raise ValueError("Selection requires dedicated lanes")

    @property
    def reserved(self):
        return tuple(i * LANES // self.lanes for i in range(self.lanes))

    @classmethod
    def configured(cls):
        return cls(**json.loads(os.environ["COMBAT_PRACTICE_ALLOCATION"]))


def training_seed(seed):
    # The pinned continuation uses TimedActor with no replica, panel or train-seed override.
    if not isinstance(seed, str) or not re.fullmatch(r"TIME1129_TRAIN_[0-9]{7,}", seed):
        raise ValueError("Practice accepts only fresh training sources")
    return seed


def source(snapshot):
    saved = snapshot["game"]
    if not saved.get("continue_save") or "fork" in saved:
        raise ValueError("Practice requires a continue save")
    return training_seed(saved["specification"]["seed"])


def check_save_seed(save, expected):
    """A valid specification can still wrap a different engine save."""
    encoded = save["continue_save"] if isinstance(save, dict) else save
    try:
        raw = zlib.decompress(b64decode(encoded, validate=True))
        actual = json.loads(raw)["rng"]["seed"]
    except (ValueError, KeyError, TypeError, zlib.error) as error:
        raise ValueError("Invalid training save") from error
    if training_seed(actual) != expected:
        raise ValueError("Embedded save source mismatch")


def candidate_suffix(lane):
    """Match the most recent map entry. Earlier acts can repeat a coordinate."""
    game = lane["ep"]["replay_candidate"]["game"]
    history = lane["fork"]["history"]
    prefix = game["commands"]
    start = next((i for i in reversed(range(len(history))) if history[i].get("action") == "select_map_node"), None)
    if start is None or not prefix or history[start:start + len(prefix)] != prefix:
        raise ValueError("Encounter prefix differs from the active lane")
    return history[start + len(prefix):]


def validate_boundary(boundary):
    """Inspect saved inputs without running the host or populating a live pool."""
    entries = boundary["seed_replay_state"]["entries"]
    sources = 0
    for entry in entries:
        if entry.get("source") is not None:
            training_seed(entry["source"])
            sources += 1
    for actor in boundary["actors"]:
        validate_actor(actor)
    lanes = [lane for actor in boundary["actors"] for lane in actor["lanes"]]
    if len(lanes) != LANES:
        raise ValueError("Expected the complete training boundary")
    origins, bosses = Counter(), []
    candidates = pending = 0
    for index, lane in enumerate(lanes):
        if not lane:
            origins["empty"] += 1
            continue
        ep = lane["ep"]
        origins[ep["replay_kind"] if ep.get("replayed") else "fresh"] += 1
        if "continue_save" in lane:
            check_save_seed(lane, ep["source"])
        if saved := ep.get("replay_map_save"):
            if ep.get("replayed"):
                raise ValueError("Pending map save on a replay")
            check_save_seed(saved[0], ep["seed"])
            pending += 1
        if candidate := ep.get("replay_candidate"):
            check_save_seed(candidate["game"], ep["seed"])
            suffix = candidate_suffix(lane)
            candidates += 1
            if candidate["act"] == 3 and candidate["room"] == "Boss":
                bosses.append(dict(lane=index, boss=1 + int(candidate["act3_boss1_paid"]),
                                   remaining_commands=len(suffix), start_digest=candidate["game"]["expected_digest"],
                                   boundary_digest=lane["fork"]["expected_digest"]))
    return dict(origins=origins, seed_entries=len(entries), seed_sources=sources,
                candidates=candidates, pending=pending, act3_bosses=sorted(bosses, key=lambda row: row["boss"]))


def validate_actor(actor):
    for lane in actor["lanes"]:
        if not lane:
            continue
        ep = lane["ep"]
        seed = training_seed(ep["seed"])
        origin = training_seed(ep.get("source", seed))
        game = lane if "continue_save" in lane else lane["fork"]
        if game["specification"]["seed"] != origin or (not ep.get("replayed") and origin != seed):
            raise ValueError("Checkpoint source mismatch")
        if ep.get("replayed") and ep["replay_kind"] not in (SAVE_REPLAY_KIND, "seed"):
            raise ValueError("Unexpected replay type")
        candidate = ep.get("replay_candidate")
        if candidate and (ep.get("replayed") or source(candidate) != seed):
            raise ValueError("Candidate source mismatch")


class Calibration:
    """Trailing empirical calibration by enemy, boss position and entry health.

    Keep source-level sufficient statistics so a queried save cannot supply
    its own label, even when the same seed visited the same enemy twice.
    """

    def __init__(self, window=4096, minimum=8):
        self.window, self.minimum = window, minimum
        self.history = deque()
        self.totals = Counter()

    def update(self, seed, key, survived):
        training_seed(seed)
        if type(survived) is not bool:
            raise ValueError("Expected an observed fight outcome")
        self.history.append((seed, key, survived))
        self._count(seed, key, survived, 1)
        if len(self.history) > self.window:
            self._count(*self.history.popleft(), -1)

    def _count(self, seed, key, survived, increment):
        for bucket in (key, key[:-1]):
            for owner in (None, seed):
                index = bucket, owner, survived
                self.totals[index] += increment
                if not self.totals[index]:
                    del self.totals[index]

    def predict(self, seed, key):
        if not key or not key[3]:
            return None
        for bucket in (key, key[:-1]):
            lost, won = (self.totals[bucket, None, y] - self.totals[bucket, seed, y] for y in (False, True))
            if lost + won >= self.minimum:
                return (won + 1) / (lost + won + 2)
        return None


UNIFORM_SHARE = .25


class PracticePool(EncounterPool):
    """Preserve FIFO admission, deep copies, discard and the shared use cap."""

    def __init__(self, size, max_uses, allocation=None):
        super().__init__(size, max_uses)
        self.lock = RLock()  # Selection and the parent take must share one critical section.
        self.allocation = allocation or Allocation.configured()
        self.calibration = Calibration()
        self.draws = defaultdict(Counter)

    def add(self, snapshot):
        check_save_seed(snapshot["game"], source(snapshot))
        super().add(snapshot)

    def observe(self, seed, key, survived):
        with self.lock:
            prediction = self.calibration.predict(seed, key)
            self.calibration.update(seed, key, survived)
            return prediction

    def drain(self, lane):
        with self.lock:
            return dict(self.draws.pop(lane, {}))

    def take(self, draw):
        if not isinstance(draw, tuple):
            return super().take(draw)  # Ordinary episode-start sampler.
        lane, u = draw
        if lane not in self.allocation.reserved or not 0 <= u < 1:
            raise ValueError("Invalid dedicated draw")
        with self.lock:
            counts = self.draws[lane]
            if not self.entries:
                counts["empty"] += 1
                return None
            if self.allocation.selection == "uniform":
                counts["uniform"] += 1
                return super().take(u)
            if u < UNIFORM_SHARE:
                counts["uniform"] += 1
                return super().take(u / UNIFORM_SHARE)
            u = (u - UNIFORM_SHARE) / (1 - UNIFORM_SHARE)
            weights = []
            for item, _ in self.entries:
                key = tuple(item.get("practice_key", ()))
                p = self.calibration.predict(source(item), key)
                weights.append((p * (1 - p)) ** 3 if p is not None else 0.)
            total = sum(weights)
            if not total:
                counts["uncalibrated"] += 1
                return super().take(u)
            counts["weighted"] += 1
            threshold = u * total
            cumulative = 0.
            for index, weight in enumerate(weights):
                cumulative += weight
                if weight and (threshold < cumulative or cumulative >= total):
                    break
            return super().take((index + .5) / len(weights))


class PracticeManager(ReplayManager):
    pass


PracticeManager.register("EncounterPool", PracticePool,
                         exposed=("add", "take", "discard", "observe", "drain"))


class DedicatedDraw:
    """Reuse the ordinary encounter draw without consuming any policy entropy."""

    def __init__(self, lane, seed):
        self.lane = lane
        self.rng = Random(seed)
        self.rng.random()  # The ordinary sampler first draws the episode category.

    def random(self):
        return self.lane, self.rng.random()


class AuditedBackfill:
    """Observe exactly the rows used to construct the shard, including horizon cuts."""

    def __init__(self, delegate, stats):
        self.delegate = delegate
        self.stats = stats

    def snapshot(self):
        return self.delegate.snapshot()

    def restore(self, seed, items):
        self.delegate.restore(seed, items)

    def collect(self, records, known):
        for record, mask in zip(records, known, strict=True):
            if record.get("isolated_encounter") and (
                mask[3] or mask[5] or (mask[4] and not record.get("practice_boss"))
            ):
                raise ValueError("BUG-03 masked target became visible")
            counts = self.stats["origins"][record["origin"]]
            counts["decisions"] += 1
            if not record["combat"]:
                counts["macro"] += 1
                counts["macro_choice"] += int(len(record["row"][1]) > 1)
            if record["seed"] == self.stats.get("inherited"):
                counts["inherited"] += 1
        return self.delegate.collect(records, known)


def practice_actor(base):
    """Specialize only the private TimedActor. Each worker builds its own type."""
    from ppo_actor import combat_active, encounter_identity

    def position(game):
        act, floor, room, _, _ = game.progress()
        nested = (game._state.get("combat_state") or {}).get("context") or {}
        return nested.get("act", act), nested.get("floor", floor), nested.get("room_type", room)

    def player(game):
        state = game._state
        return state.get("player") or (state.get("combat_state") or {}).get("player") or {}

    class PracticeActor(base):
        def __init__(self, *args, **kwargs):
            self.allocation = Allocation.configured()
            super().__init__(*args, **kwargs)
            if not self.replay.save_backed or self.replay_pool is None or not hasattr(self, "aux_backfill"):
                raise ValueError("RL-01 requires save-backed Schema 13 replay")
            self.stats = []
            for j in range(self.lanes):
                lane = self.i * self.lanes + j
                stats = dict(lane=lane, reserved=lane in self.allocation.reserved,
                             origins=defaultdict(Counter), resets=Counter(), fights=[])
                self.stats.append(stats)
                self.aux_backfill[j] = AuditedBackfill(self.aux_backfill[j], stats)

        def recover(self, data, restore_budget=None):
            validate_actor(data)
            for stats, lane in zip(self.stats, data["lanes"], strict=True):
                if lane:
                    stats["inherited"] = lane["ep"]["seed"]
            super().recover(data, restore_budget)

        def reset_game(self, j, ep, split, *, fresh=False):
            stats = self.stats[j]
            if split == "TRAIN" and stats["reserved"] and not fresh:
                training_seed(ep.seed)
                if self.start_replay(j, ep, DedicatedDraw(stats["lane"], ep.seed)):
                    stats["resets"]["restored"] += 1
                    return
                stats["resets"]["fallback"] += 1
                fresh = True  # Never reroll into seed replay or retry a corrupt save.
            super().reset_game(j, ep, split, fresh=fresh)

        def capture_encounter(self, j, game, ep, action):
            # The save-backed path calls this before every accepted training step.
            if combat_active(game) and getattr(ep, "practice_fight", None) is None:
                act, floor, room = position(game)
                boss = 1 + int(ep.act3_boss1_paid) if act == 3 and room == "Boss" else 0
                stats = player(game)
                hp, maximum = stats.get("hp"), stats.get("max_hp")
                band = min(3, 4 * hp // maximum) if hp is not None and maximum else None
                key = (act, room, boss, encounter_identity(game._state), band)
                fresh = not ep.replayed and getattr(ep, "source", ep.seed) == ep.seed
                # A pre-trial lane may begin halfway through a fight.
                partial = ep.seed == self.stats[j].get("inherited") and not getattr(ep, "practice_seen", False)
                ep.practice_fight = dict(key=key, floor=floor, hp=hp, partial=partial,
                                         start=ep.steps, calibrate=fresh and not partial)
                if fresh and not partial and ep.replay_candidate:
                    ep.replay_candidate["practice_key"] = key
            ep.practice_seen = True
            return super().capture_encounter(j, game, ep, action)

        def observe_encounter(self, game, ep, *, terminal=False, died=False, captured=None):
            super().observe_encounter(game, ep, terminal=terminal, died=died, captured=captured)
            fight = getattr(ep, "practice_fight", None)
            if fight is None:
                return
            act, room, boss, enemy, _ = key = tuple(fight["key"])
            same = position(game) == (act, fight["floor"], room)
            if not terminal and same and combat_active(game):
                return
            ep.practice_fight = None
            origin = "fresh" if not ep.replayed else "seed" if ep.replay_kind == "seed" else "encounter"
            result = "unknown" if died and not same else "died" if died else "survived"
            p = None
            if fight["calibrate"] and enemy and result != "unknown":
                p = self.replay_pool.observe(ep.seed, key, result == "survived")
            lane = self.stats[self.games.index(game)]
            hp = player(game).get("hp")
            loss = None if fight["hp"] is None or hp is None else fight["hp"] - hp
            lane["fights"].append(dict(origin=origin, act=act, room=room, boss=boss, enemy=enemy,
                                       result=result, partial=fight["partial"], prior=p,
                                       steps=ep.steps - fight["start"],
                                       hp_loss=loss))

        def collect(self, version, w, **kwargs):
            if self.panel:
                raise ValueError("Archived practice panels are incompatible with RL-01")
            receipts = super().collect(version, w, **kwargs)
            for stats in self.stats:
                stats["draws"] = self.replay_pool.drain(stats["lane"])
            path = self.folder / f"combat_practice-{self.i}.jsonl"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(rollout=version, lanes=self.stats), allow_nan=False) + "\n")
            for stats in self.stats:
                stats["origins"].clear()
                stats["resets"].clear()
                stats["fights"].clear()
            return receipts

    return PracticeActor
