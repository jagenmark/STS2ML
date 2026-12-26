"""Decoupled macro critic credit assignment and coupled NorMuon/Adam LR phase scaling.

Isolated, additive module for S15 promotion (v256/v512+): leaves all files in
``manifest.EXECUTION_FILES`` and ``SCRATCH-01`` lock sources untouched.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from schema10_credit import standardize
from schema14_credit import split_advantages


DEFAULT_COMBAT_LAMBDA = 0.95
DEFAULT_MACRO_ACTOR_LAMBDA = 0.95
DEFAULT_MACRO_CRITIC_LAMBDA = 0.985


def decoupled_split_advantages(
    rewards,
    values,
    next_values,
    terminal,
    cuts,
    combat,
    next_combat,
    macro_values,
    next_macro_values,
    *,
    gamma=1.0,
    combat_lambda=DEFAULT_COMBAT_LAMBDA,
    macro_lambda=DEFAULT_MACRO_ACTOR_LAMBDA,
    macro_critic_lambda=DEFAULT_MACRO_CRITIC_LAMBDA,
):
    """Compute actor advantages at ``macro_lambda`` and macro critic returns at ``macro_critic_lambda``.

    Combat advantages, combat critic targets, continuation targets, and macro
    actor advantages stay identical to ``schema14_credit.split_advantages``.
    Only the macro critic's return advantage uses ``macro_critic_lambda`` so
    HL-Gauss can absorb lower-bias long-horizon macro targets without raising
    PPO policy-advantage variance.
    """
    for name, value in (
        ("gamma", gamma),
        ("combat_lambda", combat_lambda),
        ("macro_lambda", macro_lambda),
        ("macro_critic_lambda", macro_critic_lambda),
    ):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be finite and in [0, 1]")

    args = (
        rewards,
        values,
        next_values,
        terminal,
        cuts,
        combat,
        next_combat,
        macro_values,
        next_macro_values,
    )
    actor_advantage, continuation = split_advantages(
        *args,
        gamma=gamma,
        combat_lambda=combat_lambda,
        macro_lambda=macro_lambda,
    )
    if macro_critic_lambda == macro_lambda:
        return actor_advantage, actor_advantage.copy(), continuation

    long_advantage, _ = split_advantages(
        *args,
        gamma=gamma,
        combat_lambda=combat_lambda,
        macro_lambda=macro_critic_lambda,
    )
    combat_mask = np.asarray(combat, dtype=bool)
    critic_advantage = np.where(combat_mask, actor_advantage, long_advantage)
    return actor_advantage, critic_advantage, continuation


@torch.no_grad()
def decoupled_targets(
    predictions,
    behavior,
    rewards,
    terminal,
    cuts,
    macro,
    successor,
    *,
    gamma=1.0,
    combat_lambda=DEFAULT_COMBAT_LAMBDA,
    macro_lambda=DEFAULT_MACRO_ACTOR_LAMBDA,
    macro_critic_lambda=DEFAULT_MACRO_CRITIC_LAMBDA,
):
    """Drop-in replacement for ``packed_learner.targets`` with decoupled macro critic lambda.

    Returns the same 6-column tensor ``(behavior, std_actor_adv, v + critic_adv,
    remaining, start_logp, start_v)`` expected by ``packed_learner.ppo_loss``.
    Bit-exact with ``packed_learner.targets`` when ``macro_critic_lambda == 0.95``.
    """
    n = len(rewards)
    terminal, cuts, macro = (np.asarray(a, dtype=bool) for a in (terminal, cuts, macro))
    successor = np.asarray(successor)
    if (
        not n
        or terminal.shape != (n,)
        or cuts.shape != (n,)
        or successor.shape != (n,)
        or successor.dtype.kind not in "iu"
        or not cuts[-1]
        or (terminal & ~cuts).any()
        or macro.shape != (len(predictions),)
        or predictions.shape[1:] != (3,)
        or len(macro) < n
        or (successor < 0).any()
        or (successor >= len(macro)).any()
        or np.any(~cuts & (successor != np.arange(1, n + 1)))
        or np.any(cuts & ~terminal & (successor < n))
        or behavior.shape != (n,)
    ):
        raise ValueError("Invalid trajectory or missing cut bootstrap")

    start_logp, v, c = predictions.cpu().numpy().T
    combat = ~macro
    actor_adv, critic_adv, remaining = decoupled_split_advantages(
        rewards,
        v[:n],
        np.where(terminal, 0, v[successor]),
        terminal,
        cuts,
        combat[:n],
        combat[successor],
        c[:n],
        np.where(terminal, 0, c[successor]),
        gamma=gamma,
        combat_lambda=combat_lambda,
        macro_lambda=macro_lambda,
        macro_critic_lambda=macro_critic_lambda,
    )
    arrays = np.stack(
        (
            standardize(actor_adv, combat[:n]),
            v[:n] + critic_adv,
            remaining,
            start_logp[:n],
            v[:n],
        ),
        1,
    )
    result = torch.cat((behavior[:, None], torch.from_numpy(arrays).to(predictions.device)), 1)
    iw = (result[:, 4] - result[:, 0]).double().exp()
    if not (
        torch.isfinite(predictions).all()
        & torch.isfinite(result).all()
        & (result[:, 0] <= 1e-5).all()
        & (result[:, 4] <= 1e-5).all()
        & torch.isfinite(iw).all()
        & (iw > 0).all()
    ):
        raise ValueError("Nonfinite target pass or invalid importance weights")
    return result


def scale_optimizer_lr(optimizer, target_lr, *, normuon_ratio=1.0):
    """Scale Adam and Hybrid NorMuon learning rates together without resetting moments.

    For ``schema15.normuon.Hybrid``, updates ``optimizer.scale`` and group 1's
    ``lr_scale`` consistently so subsequent ``Hybrid(model, muon_lr).load_state_dict``
    checks pass while preserving per-neuron RMS ``variance`` and Adam moments.
    """
    if not math.isfinite(target_lr) or target_lr <= 0:
        raise ValueError("Invalid target learning rate")
    if not math.isfinite(normuon_ratio) or normuon_ratio <= 0:
        raise ValueError("Invalid NorMuon ratio")

    groups = optimizer.param_groups
    if hasattr(optimizer, "adam") and hasattr(optimizer, "scale"):
        if len(groups) != 2 or not groups[1].get("rms_matched"):
            raise ValueError("Unexpected Hybrid optimizer layout")
        muon_lr = float(target_lr) * float(normuon_ratio)
        scale = muon_lr / 5e-5
        groups[0]["lr"] = float(target_lr)
        groups[1]["lr"] = muon_lr
        groups[1]["lr_scale"] = scale
        optimizer.scale = scale
        return dict(adam_lr=float(target_lr), normuon_lr=muon_lr, lr_scale=scale)

    if len(groups) != 1:
        raise ValueError("Unexpected plain optimizer layout")
    groups[0]["lr"] = float(target_lr)
    return dict(adam_lr=float(target_lr), normuon_lr=None, lr_scale=None)


def scale_optimizer_state_dict_lr(state_dict, target_lr, *, normuon_ratio=1.0):
    """Apply coupled LR scaling directly to a serialized optimizer ``state_dict``."""
    if not math.isfinite(target_lr) or target_lr <= 0:
        raise ValueError("Invalid target learning rate")
    if not math.isfinite(normuon_ratio) or normuon_ratio <= 0:
        raise ValueError("Invalid NorMuon ratio")

    groups = state_dict["param_groups"]
    if len(groups) == 2 and groups[1].get("rms_matched"):
        muon_lr = float(target_lr) * float(normuon_ratio)
        scale = muon_lr / 5e-5
        groups[0]["lr"] = float(target_lr)
        groups[1]["lr"] = muon_lr
        groups[1]["lr_scale"] = scale
        return dict(adam_lr=float(target_lr), normuon_lr=muon_lr, lr_scale=scale)
    if len(groups) == 1:
        groups[0]["lr"] = float(target_lr)
        return dict(adam_lr=float(target_lr), normuon_lr=None, lr_scale=None)
    raise ValueError("Unsupported serialized optimizer layout")
