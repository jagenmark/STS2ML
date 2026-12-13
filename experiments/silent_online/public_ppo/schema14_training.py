"""Isolated Schema 14 CPU collection updates and boundary checkpoints.

Construct ScratchTraining with a zero-argument Learner factory and a stable
manifest identifier covering architecture, public vocabulary and private codec.
Use behavior (public weights only) to collect rows. At startup both versions are
zero. Subsequently learner t consumes rows from actor t-1 and publishes its own
pre-update raw actor for the following collection. Stage increases are explicit.

The factory and collator must be deterministic apart from CPU Torch initialization.
The only training RNG is the private shuffle generator. Store external sampler
positions and RNG in streams as tensors or primitive data. Practice and replay
start empty and are never sampled here. Save checkpoint() with torch.save and
pass torch.load(..., weights_only=True, map_location="cpu") to resume().
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import torch


@dataclass(frozen=True)
class Plan:
    initial_rows: int = 24_576
    effective_rows: int = 4096
    micro_rows: int = 1024
    initial_rate: float = 2e-4
    # Match the reference retention of 48 updates at 0.999 per 24,576 decisions.
    half_life: float = 24_576 * math.log(0.5) / (48 * math.log(0.999))
    gamma: float = 1.0
    combat_lambda: float = 0.95
    macro_lambda: float = 0.95

    def __post_init__(self):
        if (any(type(n) is not int for n in (self.initial_rows, self.effective_rows, self.micro_rows))
                or not 0 < self.micro_rows <= self.effective_rows <= self.initial_rows
                or self.initial_rows % self.effective_rows):
            raise ValueError("Invalid collection or minibatch size")
        if not (0 < self.initial_rate < math.inf and 0 < self.half_life < math.inf):
            raise ValueError("Invalid rate or EMA half-life")
        if not all(0 <= x <= 1 for x in (self.gamma, self.combat_lambda, self.macro_lambda)):
            raise ValueError("Invalid discount or GAE clock")

    def schedule(self, stage):
        if type(stage) is not int or stage not in (0, 1, 2):
            raise ValueError("Unknown scratch stage")
        rows = self.initial_rows * 2**stage
        return rows, self.initial_rate / 2**stage, 2 * rows // self.effective_rows


def _diagnostics(batches):
    """Sampled PPO diagnostics across both epochs, excluding forced policy choices."""
    data = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
    result = {}
    for domain, mask in (("macro", data["macro"]), ("combat", ~data["macro"])):
        choice = mask & data["choice"]
        result[domain + "_choices"] = int(choice.sum()) // 2
        for key in ("entropy", "clip", "behavior_kl", "start_kl", "value_drift"):
            group = data[key][mask if key == "value_drift" else choice]
            result[domain + "_" + key] = float(group.float().mean()) if len(group) else None
    return result


class ScratchTraining:
    def __init__(self, factory, *, seed, manifest, plan=Plan()):
        if not manifest:
            raise ValueError("Missing Schema 14 manifest")
        self.seed, self.manifest, self.plan = seed, manifest, plan
        self.stage = self.version = self.decisions = self.optimizer_steps = 0
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            # Keep scoring deterministic even during differentiable PPO passes.
            self.learner = factory().eval()
        if any(t.device.type != "cpu" for t in self.learner.state_dict().values()):
            raise ValueError("Scratch reference requires CPU modules")
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.optimizer = torch.optim.Adam(self.learner.parameters(), lr=plan.initial_rate, eps=1e-5)
        self.ema = deepcopy(self.learner.state_dict())
        self.behavior = deepcopy(self.learner.actor.state_dict())
        self.streams = {}
        self.queues = {"practice": [], "replay": []}
        self._partial = False

    @property
    def behavior_version(self):
        return max(0, self.version - 1)

    def advance_stage(self):
        """Apply one reviewed rollout doubling and rate halving without resetting Adam."""
        _, rate, _ = self.plan.schedule(self.stage + 1)
        self.stage += 1
        self.optimizer.param_groups[0]["lr"] = rate

    @torch.no_grad()
    def _smooth(self, rows):
        decay = 2 ** (-rows / self.plan.half_life)
        for name, current in self.learner.state_dict().items():
            if not torch.isfinite(current).all():
                raise ValueError("Nonfinite updated weights")
            if current.is_floating_point():
                self.ema[name].lerp_(current, 1 - decay)
            else:
                self.ema[name].copy_(current)
        return decay

    def update(self, rows):
        """Consume exactly one fresh collection. Discard a failed partial update."""
        if self._partial:
            raise RuntimeError("Reload a clean checkpoint after a partial update")
        plan = self.plan
        count, rate, steps = plan.schedule(self.stage)
        if len(rows) != count or self.optimizer.param_groups[0]["lr"] != rate:
            raise ValueError("Collection size or Adam rate differs from scratch stage")
        version = self.behavior_version
        targets = self.learner.targets(
            rows, behavior_version=version, batch_size=plan.micro_rows, gamma=plan.gamma,
            combat_lambda=plan.combat_lambda, macro_lambda=plan.macro_lambda)
        self._partial = True
        self.behavior = deepcopy(self.learner.actor.state_dict())
        stats, norms = [], []
        total_loss = 0.0
        for _ in range(2):
            order = torch.randperm(count, generator=self.rng)
            for batch in order.split(plan.effective_rows):
                self.optimizer.zero_grad(set_to_none=True)
                for indices in batch.split(plan.micro_rows):
                    loss, metrics = self.learner.loss(rows, targets, indices)
                    # A short last microbatch must contribute in proportion to its rows.
                    mean = loss.sum() / len(batch)
                    mean.backward()
                    total_loss += mean.detach().item()
                    stats.append(metrics)
                norm = torch.nn.utils.clip_grad_norm_(
                    self.learner.parameters(), 0.5, error_if_nonfinite=True)
                norms.append(norm.item())
                self.optimizer.step()
        decay = self._smooth(count)
        self.decisions += count
        self.optimizer_steps += len(norms)
        self.version += 1
        self._partial = False
        return dict(version=self.version, behavior_version=version, policy_lag=self.version - 1 - version,
                    stage=self.stage, rate=rate, rows=count, decisions=self.decisions,
                    effective_rows=plan.effective_rows, optimizer_steps=len(norms),
                    steps_per_million=steps * 1e6 / count, ema_decay=decay,
                    gamma=plan.gamma, combat_lambda=plan.combat_lambda, macro_lambda=plan.macro_lambda,
                    loss=total_loss / len(norms), peak_grad_norm=max(norms),
                    clipped_steps=sum(norm > 0.5 for norm in norms), **_diagnostics(stats))

    def checkpoint(self):
        """Snapshot at a completed collection boundary without sharing mutable tensors."""
        if self._partial:
            raise RuntimeError("Cannot checkpoint a partial update")
        return deepcopy(dict(
            schema=14, format=1, manifest=self.manifest, seed=self.seed, plan=asdict(self.plan),
            stage=self.stage, rate=self.optimizer.param_groups[0]["lr"], version=self.version,
            decisions=self.decisions, optimizer_steps=self.optimizer_steps,
            raw=self.learner.state_dict(), ema=self.ema, optimizer=self.optimizer.state_dict(),
            behavior=self.behavior, behavior_version=self.behavior_version,
            rng=self.rng.get_state(), streams=self.streams, queues=self.queues))

    @classmethod
    def resume(cls, factory, state, *, manifest):
        if (state.get("schema"), state.get("format"), state.get("manifest")) != (14, 1, manifest):
            raise ValueError("Incompatible Schema 14 checkpoint or manifest")
        plan = Plan(**state["plan"])
        run = cls(factory, seed=state["seed"], manifest=manifest, plan=plan)
        run.version, run.stage = state["version"], state["stage"]
        run.decisions, run.optimizer_steps = state["decisions"], state["optimizer_steps"]
        count, rate, _ = plan.schedule(run.stage)
        if (any(type(n) is not int or n < 0 for n in (run.version, run.decisions, run.optimizer_steps))
                or not run.version * plan.initial_rows <= run.decisions <= run.version * count
                or run.decisions % plan.initial_rows
                or run.behavior_version != state["behavior_version"] or state["rate"] != rate
                or state["optimizer"]["param_groups"][0]["lr"] != rate
                or bool(run.optimizer_steps) != bool(state["optimizer"]["state"])
                or run.optimizer_steps * plan.effective_rows != 2 * run.decisions):
            raise ValueError("Inconsistent scratch checkpoint counters, lag or rate")
        # Strict loads validate shadow and actor keys/shapes against the same factory.
        run.learner.load_state_dict(state["ema"])
        run.learner.actor.load_state_dict(state["behavior"])
        run.learner.load_state_dict(state["raw"])
        run.ema, run.behavior = deepcopy(state["ema"]), deepcopy(state["behavior"])
        run.optimizer.load_state_dict(deepcopy(state["optimizer"]))
        run.rng.set_state(state["rng"])
        run.streams, run.queues = deepcopy(state["streams"]), deepcopy(state["queues"])
        return run
