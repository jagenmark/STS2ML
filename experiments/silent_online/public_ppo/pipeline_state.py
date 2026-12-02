"""Bookkeeping shared by the Windows PPO actor and learner."""

from threading import Lock


LANES = 24
GENERATION_FAULT_LIMIT = 12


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
        if previous is not None and (index, step) <= previous:
            raise ValueError(f"Replayed or out-of-order training decision {lane=}, {seed=}, {step=}")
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
