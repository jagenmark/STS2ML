"""Private Schema 13 PPO trial. The live learner never imports this module.

Use instrument() on a copy of the exact reviewed learner source. The function
has no filesystem access and starts no processes. The caller must isolate all
inputs and outputs, pin the trial implementation and record its arm separately.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import math
from time import perf_counter


def source_sha(source: str) -> str:
    return hashlib.sha256(source.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def corrected_inputs(actor, reference, standardized):
    """Keep the original sampling correction outside the new PPO clip.

    All inputs have one entry per live decision. The caller keeps the original
    actor log probabilities and normalized advantages for the other losses and
    telemetry. There is one host wait to validate the entire frozen vector.
    """
    import torch

    if actor.ndim != 1 or actor.numel() == 0 or any(
        x.shape != actor.shape or x.dtype != torch.float32 or x.device != actor.device
        for x in (actor, reference, standardized)
    ):
        raise ValueError("Expected aligned nonempty FP32 policy vectors")
    with torch.no_grad():
        ref = reference.detach()
        log_weight = ref - actor
        weight = log_weight.exp()
        scaled = standardized * weight
        stats = torch.stack((
            weight.amin(), weight.amax(), weight.mean(), weight.square().mean(),
            scaled.abs().amax(), actor.amax(), ref.amax(),
            (log_weight.expm1() - log_weight).mean(),
            ((weight - 1).abs() > 0.2).float().mean(),
        )).cpu().tolist()
    lo, hi, mean, second, _, actor_max, ref_max, kl, outside = stats
    if (not all(map(math.isfinite, stats)) or lo <= 0 or second <= 0
            or max(actor_max, ref_max) > 1e-5):
        raise ValueError("Invalid sampled policy probabilities or importance weights")
    return ref, scaled, dict(rows=actor.numel(), minimum=lo, maximum=hi, mean=mean,
                             relative_ess=mean**2 / second, actor_kl=kl, outside=outside)


def freeze_policy(model, batch, actions, actor, standardized, size):
    """Score only the chosen actions under the raw learner before step one."""
    import numpy as np
    import torch

    start = perf_counter()
    if (size <= 0 or actions.dtype != torch.int64 or actions.shape != actor.shape
            or actions.device != actor.device or actor.ndim != 1 or not len(actor)):
        raise ValueError("Invalid live action vector or minibatch size")
    # Keep the row order fixed and exclude any backfill / pre-fight suffix.
    blocks = [np.arange(i, min(i + size, len(actor))) for i in range(0, len(actor), size)]
    context = (batch.prefetch(blocks) if actions.is_cuda
               else nullcontext(map(batch.select, blocks)))
    parts = []
    with torch.no_grad(), context as staged:
        for indices, inputs in zip(blocks, staged, strict=True):
            selected = actions[int(indices[0]):int(indices[-1]) + 1, None]
            logits = model(*inputs, all_values=True, bf16=False)[0]
            if logits.ndim != 2 or logits.shape[0] != len(selected):
                raise ValueError("Incorrect live policy batch")
            parts.append(logits.log_softmax(-1).gather(1, selected).squeeze(1))
        ref, scaled, stats = corrected_inputs(actor, torch.cat(parts), standardized)
    stats["seconds"] = perf_counter() - start
    return ref, scaled, stats


# Fail closed on any unreviewed learner, including an already patched one.
REVIEWED = "a4db1cb625736e777e57cdb870ec0ee54b64406cdb15d7cff8f555f1d33f54ca"


def instrument(source: str) -> str:
    """Return a private candidate as text. Never patch the running training tree."""
    source = source.replace("\r\n", "\n")
    if source_sha(source) != REVIEWED:
        raise ValueError("Unreviewed learner source")
    marker = "    training = perf_counter()\n    for epoch in range(2):"
    policy = """                ratio = (logp - old[ix_gpu]).exp()
                ad = advantage[ix_gpu]"""
    prepass = """    policy_base, policy_advantage = old, advantage
    if lagged:
        from clip_reference_trial import freeze_policy

        if SCHEMA != 13 or bf16 or rollout.behavior_version != gen - 1:
            raise ValueError("Private clip trial expects Schema 13 FP32 and one-generation overlap")
        policy_base, policy_advantage, audit = freeze_policy(
            net, batch, actions, old, advantage, MINIBATCH
        )
        extra["clip_reference"] = dict(audit, learner=gen, actor=rollout.behavior_version)
"""
    if source.count(marker) != 1 or source.count(policy) != 1:
        raise ValueError("Learner structure changed")
    new = policy.replace("old[ix_gpu]", "policy_base[ix_gpu]").replace(
        "ad = advantage[ix_gpu]", "ad = policy_advantage[ix_gpu]"
    )
    candidate = source.replace(marker, prepass + marker).replace(policy, new)
    compile(candidate, "ppo_learner.py", "exec")
    return candidate
