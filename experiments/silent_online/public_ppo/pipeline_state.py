"""Bookkeeping shared by the Windows PPO actor and learner."""

from dataclasses import asdict, dataclass
import hashlib
import math
import os
from threading import Lock


LANES = 24
ACTORS = LANES // 2
DEFAULT_HORIZON = 128
DEFAULT_MINIBATCH = 256
HORIZON = int(os.getenv("PUBLIC_HORIZON", str(DEFAULT_HORIZON)))
MINIBATCH = int(os.getenv("PUBLIC_MINIBATCH", str(DEFAULT_MINIBATCH)))
if HORIZON < 1 or MINIBATCH < 1 or LANES * HORIZON % MINIBATCH:
    raise ValueError("PUBLIC_HORIZON and PUBLIC_MINIBATCH must yield whole minibatches")
# Floor delta, boss progress in 0.05-point units, victory, death.
REWARD_WEIGHTS = (0.02, 0.05, 4.0, 0.0)
STEP_LIMIT_PENALTY = -1.0
ACT_CLEAR_REWARD_UNITS = (2, 10)
ACT3_FIRST_BOSS_REWARD_UNITS = 30
HALF_SPEED_DECISIONS_PER_SECOND = 675
GENERATION_FAULT_LIMIT = 12


def paced_target(half_speed):
    """Read the operator's ceiling only for a paced training segment."""
    if not half_speed:
        return None
    raw = os.getenv("PUBLIC_PACED_DPS")
    if raw is None:
        return HALF_SPEED_DECISIONS_PER_SECOND
    if not (raw.isascii() and raw.isdecimal() and len(raw) <= 4 and 675 <= int(raw) <= 2500):
        raise ValueError("PUBLIC_PACED_DPS must be an integer from 675 to 2500")
    return int(raw)


def pacing_delay(anchor, now, decisions, target):
    """A slow generation earns no credit toward a later burst."""
    return max(0.0, anchor + decisions / target - now)


def act1_elite_bonus_value(value):
    bonus = float(value)
    if not math.isfinite(bonus) or bonus < 0:
        raise ValueError("Act 1 elite bonus must be finite and nonnegative")
    return bonus


def resolve_act1_elite_bonus(override, protocol):
    return act1_elite_bonus_value(protocol.get("act1_elite_bonus", 0.0) if override is None else override)


def actor_lanes(schema):
    lanes = int(os.getenv("PUBLIC_ACTOR_LANES", "2")) if schema >= 11 else 2
    if lanes not in (2, 3, 4):
        raise ValueError(f"Schema {schema} actors support 2, 3 or 4 lanes")
    return lanes


@dataclass(frozen=True)
class Rollout:
    rollout_id: int
    behavior_version: int
    behavior_sha: str

    def header(self, actor_id):
        return dict(**asdict(self), actor_id=actor_id)

    def validate(self, header, actor_id):
        for key, value in self.header(actor_id).items():
            if header.get(key) != value:
                raise ValueError(f"Rollout {self.rollout_id}, actor {actor_id}: invalid {key}")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def boundary_weights(folder, boundary, generation):
    """Validate published pins before loading either policy on restart."""
    pins = boundary.get("weights")
    if pins is None:
        return None  # Synchronous legacy checkpoint. Warm up with W[generation].
    if set(pins) != {"current", "previous"}:
        raise ValueError("Invalid checkpoint weight pins")
    for role, version in (("current", generation), ("previous", generation - 1)):
        pin = pins[role]
        if pin["version"] != version:
            raise ValueError(f"Invalid checkpoint {role} weight version")
        path = folder / f"v{version:03d}.npz"
        if not path.is_file() or sha(path) != pin["sha256"]:
            raise ValueError(f"Invalid checkpoint {role} weight SHA")
    return pins


class GenerationFaults:
    def __init__(self):
        self.lock = Lock()
        self.count = 0

    def exceeded(self):
        with self.lock:
            self.count += 1
            return self.count > GENERATION_FAULT_LIMIT


class EpisodeSteps:
    """Track only the highest observed episode and step for each training lane."""

    def __init__(self):
        self.last = [None] * LANES

    @staticmethod
    def index(seed):
        prefix, _, suffix = seed.rpartition("_")
        if not prefix or not suffix.isascii() or not suffix.isdecimal():
            raise ValueError(f"Malformed training seed {seed!r}")
        return int(suffix)

    def record(self, lane, seed, step):
        # The actor assigns ordinal * LANES + lane to every training seed.
        index = self.index(seed)
        if not 0 <= lane < LANES or index % LANES != lane or step < 1:
            raise ValueError(f"Invalid training decision {lane=}, {seed=}, {step=}")
        previous = self.last[lane]
        if previous is not None:
            if (index, step) <= previous:
                raise ValueError(f"Replayed or out-of-order training decision {lane=}, {seed=}, {step=}")
            if index == previous[0] and step != previous[1] + 1:
                raise ValueError(f"Missing training decision {lane=}, {seed=}, {step=}")
        if (previous is None or index != previous[0]) and step != 1:
            raise ValueError(f"Training episode must start at step 1: {lane=}, {seed=}, {step=}")
        self.last[lane] = (index, step)

    @classmethod
    def restore(cls, saved):
        result = cls()
        if "episode_steps" in saved:
            entries = saved["episode_steps"]
            if len(entries) != LANES:
                raise ValueError("Invalid training checkpoint lane count")
            for lane, entry in enumerate(entries):
                if entry is not None:
                    index, step = entry
                    if index < 0 or index % LANES != lane or step < 1:
                        raise ValueError("Invalid training checkpoint lane position")
                    result.last[lane] = (index, step)
        else:
            for seed, step in saved.get("seen", {}).items():
                index = result.index(seed)
                lane = index % LANES
                entry = (index, step)
                if result.last[lane] is None or entry > result.last[lane]:
                    result.last[lane] = entry
        return result
