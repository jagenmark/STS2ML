"""Configuration and bounded sampling for prioritized encounter replay."""

import argparse
import os
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from multiprocessing.managers import BaseManager
from threading import Lock


def parse_bool(value):
    value = value.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean: {value!r}")


@dataclass(frozen=True)
class ReplayConfig:
    fraction: float = 0.0
    min_hp_loss: int = 35
    on_death: bool = True
    min_act: int = 1
    max_uses: int = 3
    pool_size: int = 256

    def __post_init__(self):
        if not 0 <= self.fraction <= 1:
            raise ValueError("Replay fraction must be between 0 and 1")
        if self.min_hp_loss < 0 or min(self.min_act, self.max_uses, self.pool_size) < 1:
            raise ValueError("Replay HP loss must be nonnegative and act, uses and pool size must be positive")

    @classmethod
    def resolve(cls, args=None, saved=None):
        values = dict(saved or {})
        for field in fields(cls):
            name = f"replay_{field.name}"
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
        return {f"PUBLIC_REPLAY_{name.upper()}": str(value) for name, value in asdict(self).items()}

    def metadata(self):
        return {"encounter_replay": asdict(self)} if self.fraction else {}


def add_replay_arguments(parser):
    for field in fields(ReplayConfig):
        flag = f"--replay-{field.name.replace('_', '-')}"
        options = (dict(action=argparse.BooleanOptionalAction) if field.type is bool
                   else dict(type=field.type))
        parser.add_argument(flag, help=f"Default: {field.default}", **options)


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


class ReplayManager(BaseManager):
    pass


ReplayManager.register("EncounterPool", EncounterPool, exposed=("add", "take"))
