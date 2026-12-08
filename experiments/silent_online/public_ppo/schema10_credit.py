"""PPO credit on the combat and macro decision clocks."""

import numpy as np


def split_advantages(rewards, values, next_values, terminal, cuts, combat, next_combat,
                     macro_values, next_macro_values, *, gamma, lam):
    """Return policy advantages and auxiliary macro targets for combat states.

    An interval starts with one macro command and includes the ensuing combat
    rewards. All rewards in that interval have the same weight. At a rollout
    cut in combat, the macro head predicts the remaining interval reward plus
    the discounted value of its next macro state. The final combat action
    bootstraps from the next macro value without carrying over macro GAE.
    """
    rewards, values, next_values, macro_values, next_macro_values = (
        np.asarray(data, dtype=np.float32)
        for data in (rewards, values, next_values, macro_values, next_macro_values)
    )
    gamma, lam = np.float32(gamma), np.float32(lam)
    zero = np.float32(0)
    advantage = np.zeros(len(rewards), np.float32)
    macro_target = np.zeros(len(rewards), np.float32)
    combat_gae = macro_gae = intermediate = macro_bootstrap = zero
    for t in reversed(range(len(rewards))):
        if cuts[t]:
            combat_gae = macro_gae = intermediate = zero
            macro_bootstrap = zero if terminal[t] else next_macro_values[t]
            if not next_combat[t]:
                macro_bootstrap *= gamma
        if combat[t]:
            bootstrap = zero if terminal[t] else (next_values[t] if next_combat[t] else next_macro_values[t])
            combat_gae = (rewards[t] + gamma * bootstrap - values[t]
                          + (gamma * lam * combat_gae if next_combat[t] else zero))
            advantage[t] = combat_gae
            intermediate += rewards[t]
            macro_target[t] = intermediate + macro_bootstrap
        else:
            macro_gae = (rewards[t] + intermediate + macro_bootstrap - values[t]
                         + gamma * lam * macro_gae)
            advantage[t] = macro_gae
            macro_bootstrap = gamma * macro_values[t]
            intermediate = combat_gae = zero
    return advantage, macro_target


def standardize(values, combat):
    out = np.empty_like(values)
    for domain in (False, True):
        take = combat == domain
        group = values[take]
        if len(group):
            out[take] = (group - group.mean()) / (group.std() + 1e-8)
    return out


def entropy_weights(combat, map_select):
    return np.where(combat, 0.01, np.where(map_select, 0.02, 0.02)).astype(np.float32)
