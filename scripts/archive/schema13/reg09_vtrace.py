"""REG-09. Detached value labels on the two Schema 13 decision clocks."""

from pathlib import Path

import numpy as np


def private_output(folder, *, train=False):
    code = Path(__file__).resolve().parent
    expected = code.parent / "run"
    if (code.name != "code" or code.parent.parent.name != "reg09-runs"
            or expected.resolve() != expected or (expected / "train").resolve() != expected / "train"
            or Path(folder).resolve() != (expected / "train" if train else expected)):
        raise ValueError("REG-09 requires the staged trial's private run directory")


def weights(old, current, *, rho_cap=1., c_cap=1.):
    """Clip in log space before exponentiation, including extreme finite logits."""
    if not (np.isfinite(rho_cap) and 0 < c_cap <= min(1., rho_cap)):
        raise ValueError("Require finite rho cap and 0 < c cap <= min(1, rho cap)")
    old, current = (np.asarray(x, dtype=np.float64) for x in (old, current))
    if (old.ndim != 1 or old.shape != current.shape or
            any(not np.isfinite(x).all() or (x > 0).any() for x in (old, current))):
        raise ValueError("Expected finite selected-action log probabilities")
    delta = current - old
    with np.errstate(under="ignore"):
        rho = np.minimum(rho_cap, np.exp(np.minimum(np.log(rho_cap), delta)))
    return rho, np.minimum(c_cap, rho)


def targets(a, logp, value, macro, *, gamma, lam, rho_cap=1., c_cap=1.):
    """Use frozen pre-update predictions on linked rows and actor tails at cuts.

    The full macro trace crosses combat. The auxiliary continuation label only
    covers the suffix of the current interval. Neither changes PPO advantages.
    """
    if not (0 <= gamma <= 1 and 0 <= lam <= 1):
        raise ValueError("Invalid discount or lambda")
    rho, c = weights(a["logp"], logp, rho_cap=rho_cap, c_cap=c_cap)
    n = len(rho)
    fields = ("combat", "next_combat", "cut", "done", "step_limit",
              "lane", "seed", "episode_step", "origin")
    if not n or any(a[k].shape != (n,) for k in fields):
        raise ValueError("Expected aligned lane-major rows")
    if any(a[k].dtype != np.bool_ for k in fields[:5]):
        raise ValueError("Expected boolean trace flags")
    combat, following, cut, done, limit = (a[k] for k in fields[:5])
    if not cut[-1] or (done & ~cut).any() or (limit & ~done).any():
        raise ValueError("Missing final cut, terminal cut or step limit terminal")
    linked = np.flatnonzero(~cut)
    if (any(not np.array_equal(a[k][linked], a[k][linked+1]) for k in ("lane", "seed", "origin"))
            or not np.array_equal(a["episode_step"][linked]+1, a["episode_step"][linked+1])
            or not np.array_equal(following[linked], combat[linked+1])):
        raise ValueError("Broken trajectory or replay boundary")
    if not np.isin(a["origin"], ["fresh", "seed", "encounter", "practice"]).all():
        raise ValueError("Unknown trajectory origin")
    v, m, reward, tail, tail_m = arrays = [
        np.asarray(x, dtype=np.float64) for x in (value, macro, a["reward"], a["next_v"], a["next_macro_v"])
    ]
    if any(x.shape != (n,) or not np.isfinite(x).all() for x in arrays):
        raise ValueError("Invalid reward, prediction or bootstrap")
    if not np.allclose(v[~combat], m[~combat], rtol=0, atol=1e-6):
        raise ValueError("Expected the macro head outside combat")

    primary = np.empty(n)
    continuation = np.zeros(n)
    fight = suffix = full = 0.
    with np.errstate(over="raise", invalid="raise"):
        for i in reversed(range(n)):
            if cut[i]:
                fight = suffix = full = 0.
                nv, nm = (0., 0.) if done[i] else (tail[i], tail_m[i])
            else:
                nv, nm = v[i+1], m[i+1]
            # The macro clock advances only on arrival at a macro command.
            discount = 1. if following[i] else gamma
            td = rho[i] * (reward[i] + discount * nm - m[i])
            full = td + c[i] * (1. if following[i] else gamma * lam) * full
            if combat[i]:
                suffix = td + (c[i] * suffix if following[i] else 0.)
                continuation[i] = m[i] + suffix
                boot = nv if following[i] else nm
                fight = (rho[i] * (reward[i] + gamma * boot - v[i])
                         + (gamma * lam * c[i] * fight if following[i] else 0.))
                primary[i] = v[i] + fight
            else:
                primary[i] = m[i] + full
                fight = suffix = 0.
        primary, continuation = primary.astype(np.float32), continuation.astype(np.float32)
    if not np.isfinite(primary).all() or not np.isfinite(continuation).all():
        raise ValueError("Nonfinite V-trace label")
    stats = dict(rho_cap=rho_cap, c_cap=c_cap, terminal=int(done.sum()), limits=int(limit.sum()),
                 bootstraps=int((cut & ~done).sum()), origins={})
    for origin in np.unique(a["origin"]):
        take = a["origin"] == origin
        stats["origins"][str(origin)] = dict(
            rows=int(take.sum()), combat=int(combat[take].sum()),
            bootstraps=int((cut[take] & ~done[take]).sum()),
            rho_mean=float(rho[take].mean()), c_mean=float(c[take].mean()),
            zero=int((rho[take] == 0).sum()),
            clipped=int(((np.asarray(logp, float)[take] - a["logp"][take]) > np.log(rho_cap)).sum()),
        )
    return primary, continuation, stats
