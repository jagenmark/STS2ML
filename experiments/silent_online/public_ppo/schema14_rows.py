"""Rollout data shared by CPU actors and the learner."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    lane: int
    trajectory: int
    step: int
    public: dict
    actions: dict
    future_ids: tuple[int, ...]
    future_slots: tuple[int, ...]

    def follows(self, other):
        return (self.lane, self.trajectory, self.step) == (
            other.lane, other.trajectory, other.step + 1)


@dataclass(frozen=True)
class Decision:
    observation: Observation
    action: int
    behavior_version: int
    behavior_logp: float
    reward: float
    terminal: bool = False
    cut_successor: Observation | None = None
