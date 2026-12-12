"""Checkpoint-bound Schema 13 action offsets. No clock or mutable process policy."""
import os

import numpy as np


KEY = "action_prior_scales"
STAGES = {"position": 128, "type": 256}
BASE = (1.0, 1.0)
KINDS = {"play_card": 1.2, "end_turn": -1.2, "use_potion": -0.15}


def scales(plan, version):
    return tuple(max(0., 1. - max(0, version - plan[k]) / duration) if k in plan else 1.
                 for k, duration in STAGES.items())


def transition(previous, expected, resume):
    """Only add a stage at the exact requested boundary. Restarts inherit both origins."""
    saved = previous.get("prior_withdrawal", {})
    requested = {k: os.getenv(f"PUBLIC_WITHDRAW_{k.upper()}_FROM") for k in STAGES}
    if "prior_withdrawal" not in previous and not any(requested.values()):
        return False
    if not resume or expected.get("schema") != 13 or any(
        k in expected for k in ("no_position_prior", "no_type_prior", "unordered_rewards",
                                "direct_smith", "pimc_feedback")
    ):
        raise ValueError("Prior withdrawal requires a compatible Schema 13 continuation")
    if not isinstance(saved, dict):
        raise ValueError("Invalid withdrawal protocol")
    plan = dict(saved)
    for k, marker in requested.items():
        if marker:
            if marker != str(saved.get(k, resume)):
                raise ValueError("Withdrawal origin must match the saved or resumed generation")
            plan[k] = int(marker)
    if (set(plan) - STAGES.keys() or "position" not in plan
            or any(type(v) is not int or not 0 < v <= resume for v in plan.values())
            or ("type" in plan and plan["type"] < plan["position"] + STAGES["position"] + 256)):
        raise ValueError("Finish position withdrawal and 256 observation generations first")
    expected["prior_withdrawal"] = plan
    if plan == saved:
        return False
    if expected != {**previous, "prior_withdrawal": plan}:
        raise ValueError("Only one prior withdrawal change is allowed at a boundary")
    return True


def read(weights):
    if weights is None or KEY not in weights:
        return BASE
    values = np.asarray(weights[KEY])
    if (int(weights["schema"]) != 13 or values.shape != (2,) or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1) or (values[0] and values[1] != 1)):
        raise ValueError("Invalid checkpoint action prior scales")
    return tuple(map(float, values))


def options(path, active):
    from zipfile import is_zipfile
    if not is_zipfile(path):
        return active
    with np.load(path, allow_pickle=False) as archive:
        if KEY not in archive:
            return active
        values = read(archive)
    return {**active, KEY: list(values)}


def bind(weights):
    values = read(weights)
    if values == BASE:
        return None
    from policy_options import ACTIVE
    if {"no_type_prior", "no_position_prior", "unordered_rewards", "direct_smith"}.intersection(ACTIVE):
        raise ValueError("Cannot combine checkpoint withdrawal and static prior overrides")
    position, kind = values
    return 0.015 * position, {k: v * kind for k, v in KINDS.items()}


def apply(prior, legal, bound):
    cost, bonuses = bound
    if not cost and not any(bonuses.values()):
        prior.fill(0)
    else:
        prior[:] = [bonuses.get(a.kind, 0.) - cost * i for i, a in enumerate(legal)]
