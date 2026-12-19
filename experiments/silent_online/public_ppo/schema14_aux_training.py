"""Private training state for the optional Schema 14 combat objectives."""

import numpy as np
import torch

from schema14_aux_heads import AuxHeads
from schema14_aux_weights import WeightController

TASKS = (2, 3, 4)
COMPONENTS = (2, 2, 3, 3, 3, 4)
FORMAT = "schema14-aux234-v1"


def objectives(option):
    if option is True:
        return TASKS
    if (type(option) is not tuple or not option or any(type(i) is not int for i in option)
            or option != tuple(i for i in TASKS if i in option)):
        raise ValueError("Expected aux234=True or a sorted subset of (2, 3, 4)")
    return option


class Auxiliary:
    """Append parameters only after the base optimizer and legacy moments exist."""

    def __init__(self, run, option):
        self.enabled = objectives(option)
        self.controller = WeightController(run.seed)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(run.seed)
            heads = AuxHeads(run.learner.actor.trunk.width).eval()
        run.learner.aux_heads = heads.to(run.device)
        # One Adam group keeps the existing rate, stage transitions and parameter IDs.
        run.optimizer.param_groups[0]["params"].extend(heads.parameters())
        run.ema.update({"aux_heads." + k: v.detach().clone() for k, v in heads.state_dict().items()})

    def state_dict(self):
        return dict(format=FORMAT, enabled=self.enabled, controller=self.controller.state_dict())

    def load_state_dict(self, state):
        if (type(state) is not dict or set(state) != {"format", "enabled", "controller"}
                or state["format"] != FORMAT or state["enabled"] != self.enabled):
            raise ValueError("Incompatible auxiliary checkpoint")
        self.controller.load_state_dict(state["controller"])


def validate_targets(y, macro):
    if (not isinstance(y, np.ndarray) or y.shape != (len(macro), 12)
            or y.dtype != np.float32 or not np.isfinite(y).all()):
        raise ValueError("Invalid auxiliary target array")
    masks, values = y[:, ::2], y[:, 1::2]
    if (not np.isin(masks, (0, 1)).all() or masks[macro].any()
            or np.any(values[masks == 0] != 0)
            or not np.isin(y[:, 1], (0, 1)).all()
            or not np.isin(y[:, (5, 11)], (0, 1, 2)).all()
            or np.any(np.abs(y[:, (3, 7, 9)]) > 1)
            or np.any(masks[:, 3:5] > masks[:, 2:3])
            or np.any(y[:, 2] > y[:, 1])):
        raise ValueError("Invalid auxiliary label or mask")


class AuxUpdate:
    """One generation. Scale against valid labels over an entire Adam step."""

    def __init__(self, run, y, macro, practice):
        validate_targets(y, macro)
        self.config = run.aux
        self.controller = run.aux.controller
        self.params = tuple(run.learner.actor.trunk.final_norm.parameters())
        self.heads = run.learner.aux_heads
        self.targets = torch.from_numpy(y).to(run.device)
        self.masks = y[:, ::2]
        self.enabled = np.array([task in self.config.enabled for task in COMPONENTS])
        self.counts = {domain: self.masks[selection].sum(0, dtype=np.int64).tolist()
                       for domain, selection in (("full", ~practice), ("practice", practice))}
        self.losses = []

    def start_batch(self, batch):
        counts = self.masks[batch.numpy()].sum(0)
        valid = (counts > 0) & self.enabled
        self.active = (valid[:2].any(), valid[2:5].any(), valid[5])
        scale = np.divide(len(batch), counts, out=np.zeros_like(counts), where=valid)
        self.scale = torch.from_numpy(scale).to(self.targets.device, non_blocking=True)

    def loss(self, learner, rows, targets, indices, prepared, checks):
        order = indices.to(self.targets.device) if prepared is None else prepared[1]["indices"]
        aux = (self.targets.index_select(0, order), self.scale)
        ppo, stats, tasks = learner.loss(rows, targets, indices, prepared=prepared, checks=checks, aux=aux)
        self.losses.append(tuple(v.detach() for v in (ppo, *tasks)))
        total = self.controller.combine(ppo, tasks, self.params)
        checks.append(torch.isfinite(total).all())
        return total, stats

    def before_step(self):
        # Even a zero gradient would continue Adam momentum on an unlabeled head.
        heads = self.heads
        for active, module in zip(self.active, (heads.fight, heads.short, heads.boss), strict=True):
            if not active:
                module.zero_grad(set_to_none=True)

    def finish(self):
        report = self.controller.end_update()
        means = torch.stack([torch.cat(parts).mean() for parts in zip(*self.losses, strict=True)]).tolist()
        report.update(enabled=list(self.config.enabled), counts=self.counts,
                      loss=dict(zip(("ppo", "fight", "short", "boss"), means, strict=True)))
        return report
