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
    advantage = np.zeros(len(rewards), np.float32)
    macro_target = np.zeros(len(rewards), np.float32)
    combat_gae = macro_gae = intermediate = macro_bootstrap = 0.0
    for t in reversed(range(len(rewards))):
        if cuts[t]:
            combat_gae = macro_gae = intermediate = 0.0
            weight = 1.0 if next_combat[t] else gamma
            macro_bootstrap = 0.0 if terminal[t] else weight * next_macro_values[t]
        if combat[t]:
            bootstrap = 0.0 if terminal[t] else (next_values[t] if next_combat[t] else next_macro_values[t])
            combat_gae = (rewards[t] + gamma * bootstrap - values[t]
                          + (gamma * lam * combat_gae if next_combat[t] else 0.0))
            advantage[t] = combat_gae
            intermediate += rewards[t]
            macro_target[t] = intermediate + macro_bootstrap
        else:
            macro_gae = (rewards[t] + intermediate + macro_bootstrap - values[t]
                         + gamma * lam * macro_gae)
            advantage[t] = macro_gae
            macro_bootstrap = gamma * macro_values[t]
            intermediate = combat_gae = 0.0
    return advantage, macro_target


def standardize(values, combat):
    out = np.empty_like(values)
    for domain in (False, True):
        take = combat == domain
        group = values[take]
        if len(group):
            out[take] = (group - group.mean()) / (group.std() + 1e-8)
    return out


def entropy_weights(combat):
    return np.where(combat, 0.01, 0.05).astype(np.float32)
