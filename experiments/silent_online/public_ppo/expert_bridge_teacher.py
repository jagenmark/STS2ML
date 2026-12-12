"""Private EI-02 search and training-only vetoes. No worker is started here."""

from dataclasses import replace
from math import isfinite

from decision_panel import memory_pressure
from expert_budget import DEEP_TURNS, HOLDOUT
from expert_outcomes import finish
from expert_search import bind, budget, confirmation, teach
from pimc_budget_probe import Panel
import pimc_v2 as pimc
from policy_pilot import MAIN, digest


SEARCH_LIMIT = 4 * 2 + 2 * 4  # Pruned 4x2 plus one locked pair.
WORLDS = 4


def panels(root):
    """Separate training checks from proposal, confirmation and historical audits."""
    def seeds(salt, n):
        return tuple(pimc.world_seed(salt, root, i) for i in range(n))

    deep = seeds("EI02-training-deep-v1", WORLDS)
    fights = seeds("EI02-training-fight-v1", WORLDS)
    reserved = set(seeds(budget().experiment_salt, 10)) | set(seeds(HOLDOUT, 16))
    if len(set(deep + fights)) != 2 * WORLDS or reserved.intersection(deep + fights):
        raise ValueError("Overlapping search worlds")
    return deep, fights


def harm(losses, hp_delta, potion_delta):
    """Require no paired survival loss, aggregate HP loss or extra potion use."""
    if losses:
        return "death"
    if hp_delta < 0:
        return "hp"
    if potion_delta > 0:
        return "potions"
    return None


def verify(teacher, job, root, pair, current, screen):
    """Freeze the candidates before any fresh observation. Never select on audit data."""
    winner, original = pair
    actions = tuple(dict.fromkeys((winner, original, current)))
    deep, fights = panels(root)
    checks = [(a, seed) for seed in deep for a in actions]
    games = [(a, seed) for seed in fights for a in actions]
    scores, outcomes = teacher.compare(job, root, checks, games)
    if scores.keys() != set(checks) or outcomes.keys() != set(games):
        raise ValueError("Incomplete paired verification")
    for result in outcomes.values():
        dead, hp, used = result["dead"], result["hp"], result["used"]
        if (result["complete"] is not True or result.get("censored", False)
                or type(dead) is not bool or type(hp) is not int or hp < 0
                or dead != (hp == 0) or type(used) is not int or used < 0):
            raise ValueError("Unresolved fight or invalid resources")
    if not all(isfinite(x) for x in scores.values()):
        raise ValueError("Invalid rollout score")
    margins = []
    for other in actions[1:]:
        delta = [scores[winner, s] - scores[other, s] for s in deep]
        evidence = confirmation(winner, other, screen, delta, budget().min_switch_gain)
        if evidence["reason"] != "confirmed":
            if other == original:
                return "deep_rejected", None
            return ("third_wins" if evidence["gain"] < 0 else "third_unclear"), None
        margins.append(evidence["margin"])
        paired = [(outcomes[winner, s], outcomes[other, s]) for s in fights]
        losses = sum(a["dead"] and not b["dead"] for a, b in paired)
        hp = sum(a["hp"] - b["hp"] for a, b in paired)
        used = sum(a["used"] - b["used"] for a, b in paired)
        if reason := harm(losses, hp, used):
            return "harm_" + reason, None
        if other == current and hp == used == 0 and not any(b["dead"] and not a["dead"] for a, b in paired):
            return "no_benefit", None
    return "verified", min(margins)


class PimcTeacher:
    """Adapter for an already provisioned, dedicated, frozen Schema 13 worker."""

    def __init__(self, worker, version, sha):
        if (worker.budget != budget() or worker.directory.resolve().is_relative_to(MAIN.parent)
                or worker.priority != "below_normal" or digest(worker.checkpoint) != sha):
            raise ValueError("Require the isolated, pinned 4x2 feedback worker")
        self.worker = worker
        self.inference = worker.inference
        self.version = version
        self.sha = sha

    def _ready(self):
        worker = self.worker
        if (worker.inference is not self.inference or worker.budget != budget()
                or worker.lane_processes != 1 or len(worker.lanes) != 1
                or (worker.directory / "STOP").exists() or memory_pressure(6)):
            raise RuntimeError("The pinned teacher is unavailable")

    def propose(self, job):
        self._ready()
        return teach(self.worker, job, self.version, self.sha, prune=True)

    def compare(self, job, root_digest, checks, games):
        self._ready()
        worker = self.worker
        root = bind(worker, job)
        if root.digest != root_digest:
            raise ValueError("Changed restored decision")
        deep = replace(worker.budget, rollout_turns=DEEP_TURNS)
        scores = Panel(worker, root).simulate(checks, deep)
        horizon = replace(worker.budget, rollout_turns=100, max_rollout_decisions=512)
        outcomes = pimc.drive(worker.search_lanes(), games, worker.inference, worker.executor,
                              lambda lane, a, seed: finish(lane, a, seed, root, horizon))
        return ({k: row["score"] for k, row in zip(checks, scores, strict=True)},
                dict(zip(games, outcomes, strict=True)))

    def cleanup(self, failed):
        if failed and self.worker.lanes:
            self.worker.close_lanes()
        self.worker.profile.samples.clear()
