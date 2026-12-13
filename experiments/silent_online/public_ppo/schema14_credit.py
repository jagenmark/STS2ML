"""Schema 14 reference credit assignment with separate combat and macro clocks."""

import numpy as np

from schema10_credit import split_advantages as _shared


def split_advantages(rewards, values, next_values, terminal, cuts, combat, next_combat,
                     macro_values, next_macro_values, *, gamma=1.0,
                     combat_lambda=0.95, macro_lambda=0.95):
    """Keep the original single pass when the two trace decays agree."""
    for name, decay in (("combat_lambda", combat_lambda), ("macro_lambda", macro_lambda)):
        if not 0 <= decay <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    args = (rewards, values, next_values, terminal, cuts, combat, next_combat,
            macro_values, next_macro_values)
    advantages, continuation = _shared(*args, gamma=gamma, lam=combat_lambda)
    if macro_lambda != combat_lambda:
        # The recurrences share rewards and bootstrap values, never GAE traces.
        # Continuation targets are independent of lambda.
        macro_advantages, _ = _shared(*args, gamma=gamma, lam=macro_lambda)
        advantages = np.where(combat, advantages, macro_advantages)
    return advantages, continuation
