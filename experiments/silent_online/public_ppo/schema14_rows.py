"""Rollout data shared by CPU actors and the learner."""
from dataclasses import dataclass


def decision_mode(public):
    """Legacy standalone full-game menus have no mode. Practice must always opt in."""
    mode = public.get("mode", 1)
    if type(mode) is not int or mode not in (0, 1):
        raise ValueError("Invalid public decision mode")
    return mode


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
        return ((self.lane, self.trajectory, self.step) ==
                (other.lane, other.trajectory, other.step + 1)
                and decision_mode(self.public) == decision_mode(other.public))


@dataclass(frozen=True)
class Decision:
    observation: Observation
    action: int
    behavior_version: int
    behavior_logp: float
    reward: float
    terminal: bool = False
    cut_successor: Observation | None = None
