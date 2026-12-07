"""Configuration and bounded sampling for prioritized encounter replay."""

import argparse
import os
from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from multiprocessing.managers import BaseManager
from threading import Lock

SAVE_REPLAY_KIND = "encounter_replay"


def parse_bool(value):
    value = value.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean: {value!r}")


class ReplaySettings:
    @classmethod
    def resolve(cls, args=None, saved=None):
        values = dict(saved or {})
        for field in fields(cls):
            name = f"{cls.prefix}_{field.name}"
            value = getattr(args, name, None)
            if value is None and (raw := os.getenv(f"PUBLIC_{name.upper()}")) is not None:
                try:
                    value = (parse_bool if field.type is bool else field.type)(raw)
                except ValueError as error:
                    raise ValueError(f"Invalid PUBLIC_{name.upper()}: {raw!r}") from error
            if value is not None:
                values[field.name] = value
        return cls(**values)

    def environment(self):
        return {f"PUBLIC_{self.prefix.upper()}_{name.upper()}": str(value) for name, value in asdict(self).items()}


@dataclass(frozen=True)
class ReplayConfig(ReplaySettings):
    prefix = "replay"
    fraction: float = 0.0
    min_hp_loss: int = 35
    on_death: bool = True
    min_act: int = 1
    max_uses: int = 3
    pool_size: int = 256
    save_backed: bool = False
    boss_only: bool = False

    def __post_init__(self):
        if not 0 <= self.fraction <= 1:
            raise ValueError("Replay fraction must be between 0 and 1")
        if self.min_hp_loss < 0 or min(self.min_act, self.max_uses, self.pool_size) < 1:
            raise ValueError("Replay HP loss must be nonnegative and act, uses and pool size must be positive")

    def metadata(self):
        if not (self.fraction or self.save_backed or self.boss_only):
            return {}
        values = asdict(self)
        if not (self.save_backed or self.boss_only):
            # Keep existing encounter protocols byte-for-byte compatible by default.
            del values["save_backed"], values["boss_only"]
        return {"encounter_replay": values}


@dataclass(frozen=True)
class SeedReplayConfig(ReplaySettings):
    prefix = "seed_replay"
    fraction: float = 0.0
    min_act: int = 2
    max_uses: int = 1
    window: int = 8192
    min_visits: int = 8

    def __post_init__(self):
        if not 0 <= self.fraction <= 1 or min(self.min_act, self.max_uses, self.window, self.min_visits) < 1:
            raise ValueError("Invalid seed replay fraction or nonpositive seed replay limit")

    def validate_mix(self, replay):
        if replay.fraction + self.fraction > 1:
            raise ValueError("Combined replay fractions must be at most 1")

    def metadata(self):
        return {"seed_replay": asdict(self)}


def add_replay_arguments(parser):
    for config in (ReplayConfig, SeedReplayConfig):
        for field in fields(config):
            flag = "--" + f"{config.prefix}_{field.name}".replace("_", "-")
            options = (dict(action=argparse.BooleanOptionalAction) if field.type is bool
                       else dict(type=field.type))
            parser.add_argument(flag, help=f"Default: {field.default}", **options)


class SeedReplayPool:
    def __init__(self, config, runtime=None, state=None):
        self.config = config
        self.runtime = runtime
        self.entries = deque(maxlen=config.window)
        self.lock = Lock()
        if state and state.get("runtime") == runtime:
            if state["version"] != 1:
                raise ValueError("Unsupported seed replay state")
            self.entries.extend(deepcopy(state["entries"]))

    def observe(self, fight, source=None, digest=None):
        # Only a verified combat death carries a source. Uses and eligibility
        # expire with the same observation as its mortality contribution.
        with self.lock:
            self.entries.append(dict(**fight, source=source, digest=digest, uses=0))

    def take(self, encounter_draw, seed_draw):
        with self.lock:
            visits, deaths, available = Counter(), Counter(), defaultdict(list)
            for entry in self.entries:
                key = (entry["act"], entry["room"], entry["encounter"])
                visits[key] += 1
                if entry["source"] is not None:
                    deaths[key] += 1
                    if (entry["encounter"] is not None and entry["act"] >= self.config.min_act
                            and entry["uses"] < self.config.max_uses and not entry.get("invalid")):
                        available[key].append(entry)
            weights = [(key, ((deaths[key] + 1) / (visits[key] + 10)) ** 2)
                       for key in available if visits[key] >= self.config.min_visits]
            if not weights:
                return None
            threshold = encounter_draw * sum(weight for _, weight in weights)
            for key, weight in weights:
                threshold -= weight
                if threshold < 0:
                    break
            candidates = available[key]
            entry = candidates[int(seed_draw * len(candidates))]
            entry["uses"] += 1
            return entry.copy()

    def invalidate(self, source):
        with self.lock:
            for entry in self.entries:
                if entry["source"] == source:
                    entry["invalid"] = True

    def snapshot(self):
        with self.lock:
            return dict(version=1, runtime=self.runtime, entries=deepcopy(list(self.entries)))


class EncounterPool:
    def __init__(self, size, max_uses):
        self.entries = deque(maxlen=size)
        self.max_uses = max_uses
        self.lock = Lock()

    def add(self, snapshot):
        with self.lock:
            self.entries.append([snapshot, 0])

    def take(self, draw):
        with self.lock:
            if not self.entries:
                return None
            index = int(draw * len(self.entries))
            entry = self.entries[index]
            entry[1] += 1
            if entry[1] >= self.max_uses:
                del self.entries[index]
            snapshot = entry[0]
        return deepcopy(snapshot)

    def discard(self, snapshot):
        with self.lock:
            for index, (candidate, _) in enumerate(self.entries):
                if candidate == snapshot:
                    del self.entries[index]
                    break


class ReplayManager(BaseManager):
    pass


ReplayManager.register("EncounterPool", EncounterPool, exposed=("add", "take", "discard"))

ReplayManager.register("SeedReplayPool", SeedReplayPool, exposed=("observe", "take", "invalidate", "snapshot"))
