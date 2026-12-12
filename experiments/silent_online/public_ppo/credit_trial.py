"""REG-03. Frozen PPO labels and separate macro credit experiments, offline only."""

import numpy as np

from critic_targets import WIDTH, targets
from schema10_credit import split_advantages, standardize

BASE_LAMBDA = .95
COLUMNS = ("reward", "value", "next_v", "done", "cut", "combat", "next_combat", "macro_v", "next_macro_v")


def _check(d, width):
    done, cut, stop = d["done"], d["cut"], d["interrupted"]
    fields = (*COLUMNS, "origin", "seed", "episode_step", "action", "logp", "step_limit", "interrupted")
    if (done.ndim != 2 or not done.size or width < 1 or done.shape[1] % width
            or any(d[k].shape != done.shape for k in fields)):
        raise ValueError("Expected complete lane blocks")
    if any(d[k].dtype != bool for k in ("done", "cut", "combat", "next_combat", "step_limit", "interrupted")):
        raise ValueError("Expected boolean flags")
    if any(not np.isfinite(d[k]).all() for k in ("value", "macro_v", "next_v", "next_macro_v", "reward", "logp")):
        raise ValueError("Invalid prediction or reward")
    ends = np.arange(done.shape[1]) % width == width - 1
    if not np.array_equal(cut, done | stop | ends) or (d["step_limit"] & ~done).any():
        raise ValueError("Missing or unexpected cut")
    # Only a normal horizon can link to another block of the same episode.
    link = ~(done | stop)[:, :-1]
    if (np.any(d["next_combat"][done])
            or np.any(d["next_combat"][:, :-1][link] != d["combat"][:, 1:][link])
            or np.any(np.diff(d["episode_step"], axis=1)[link] != 1)
            or any(np.any(d[k][:, :-1][link] != d[k][:, 1:][link]) for k in ("seed", "origin"))):
        raise ValueError("Broken episode or combat link")


def _split(d, lam):
    # Every block ends in a cut, which resets both clocks even inside a fight.
    adv, continuation = np.empty((2, *d["done"].shape), np.float32)
    for lane in range(len(adv)):
        adv[lane], continuation[lane] = split_advantages(
            *(d[k][lane] for k in COLUMNS), gamma=1., lam=lam)
    return adv, continuation


def completed_returns(d):
    """Inclusive reward and terminal index. Missing outcomes stay NaN and -1.

    Use only recorded rewards. Even if a shadow archive contains actual returns
    from later follow-up, it cannot make an earlier block's labels available.
    """
    done = d["done"]
    reward = np.full(done.shape, np.nan)
    terminal = np.full(done.shape, -1, dtype=int)
    clean = (d["origin"] == "fresh") & ~d["interrupted"] & ~d["step_limit"]
    for lane in range(len(done)):
        end = -1
        total = 0.
        for t in reversed(range(done.shape[1])):
            if not clean[lane, t]:
                end = -1
            elif done[lane, t]:
                end, total = t, 0.
            if end >= 0:
                total += float(d["reward"][lane, t])
                reward[lane, t], terminal[lane, t] = total, end
    return reward, terminal


def _blend(d, target, width, mix):
    # These are observed win/floor availability masks, never win probabilities.
    direct, delayed = d["direct"], d["delayed"]
    if any(m.dtype != bool or m.shape != target.shape for m in (direct, delayed)):
        raise ValueError("Expected aligned outcome masks")
    actual, end = completed_returns(d)
    source = np.arange(target.shape[1]) // width
    emitted = end // width
    take = ~d["combat"] & (end >= 0)
    if np.any(take & ((direct & (emitted != source)) | (delayed & (emitted <= source)))):
        raise ValueError("Wrong emission block or duplicate outcome")
    inline = take & direct
    late = take & delayed
    # Update same-block labels only. A later label is a separate critic example.
    def mixed(mask):
        return ((1 - mix) * target[mask].astype(float) + mix * actual[mask]).astype(np.float32)

    target[inline] = mixed(inline)
    lanes, steps = np.nonzero(late)
    return dict(lane=lanes, step=steps, block=emitted[late], target=mixed(late))


def calculate(d, *, width=WIDTH, refresh=False, macro_lambda=BASE_LAMBDA, outcome_mix=0.):
    """Choose one change at most. The default uses the original actor clocks.

    The PPO advantage always uses behavior values. Only the macro trace arm
    also exposes an alternative policy signal for a separate offline check.
    """
    _check(d, width)
    if not (0 <= macro_lambda <= 1 and 0 <= outcome_mix <= 1):
        raise ValueError("Expected lambda and mixing weight in [0, 1]")
    trace = macro_lambda != BASE_LAMBDA
    if sum((bool(refresh), trace, outcome_mix > 0)) > 1:
        raise ValueError("Change only one factor")
    combat = d["combat"]
    adv, continuation = _split(d, BASE_LAMBDA)
    policy = dict(action=d["action"].copy(), old=d["logp"].copy(), advantage=standardize(adv, combat))
    result = dict(policy=policy, adv=adv, continuation=continuation, delayed=None)
    if refresh:
        # REG-02 has one extra score after the final evaluated step in each
        # lane. A truncated replay's next row could belong to a different game.
        if (d["cut"] & ~d["done"] & d["interrupted"]).any():
            raise ValueError("Refresh requires contiguous successor scores")
        current = d["current"]
        lanes, n = combat.shape
        if current.shape != (lanes, n + 1, 3) or not np.isfinite(current).all():
            raise ValueError("Missing current scores or final successor")
        fresh = targets(current[..., 0], current[..., 1], d, width)
        result.update(target=fresh["target"], continuation=fresh["continuation"])
        return result

    if trace:
        # Macro GAE does not depend on combat GAE. Reuse the production
        # recurrence and discard its second combat trace in full.
        alternative, _ = _split(d, macro_lambda)
        replace = ~combat & (d["origin"] == "fresh")
        adv[replace] = alternative[replace]
        result["trace_advantage"] = standardize(adv, combat)
    result["target"] = d["value"].astype(np.float32) + adv
    if outcome_mix:
        result["delayed"] = _blend(d, result["target"], width, outcome_mix)
    return result
