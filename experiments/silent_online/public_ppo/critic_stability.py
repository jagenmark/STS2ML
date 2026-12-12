"""Read-only, bounded CPU probe of consecutive Schema 13 PPO publications.

Each checkpoint scores the same held-out observations. No game host or PPO
process is started. On Windows a reader explicitly permits trainer deletion.
"""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import time

import numpy as np

from policy_pilot import MAIN, digest, read, write


def published_bytes(path):
    if os.name != "nt":
        return path.read_bytes()
    import ctypes as c
    from ctypes import wintypes as w
    import msvcrt

    win = c.WinDLL("kernel32", use_last_error=True)
    create = win.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    # GENERIC_READ, share read/write/delete, OPEN_EXISTING, normal attributes.
    handle = create(str(path), 0x80000000, 7, None, 3, 0x80, None)
    if handle == w.HANDLE(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        win.CloseHandle(w.HANDLE(handle))
        raise
    with os.fdopen(fd, "rb") as stream:
        return stream.read()


def predict(weights, rows):
    from numeric import infer_np
    from ppo_actor import distribution

    values, policies = [], []
    for first in range(0, len(rows), 4):
        block = rows[first:first+4]
        logits, active, macro = infer_np(weights, block, all_values=True)
        for row, z, v, m in zip(block, logits, active, macro, strict=True):
            if (not row[0][0] and v != m) or not np.isfinite([v, m]).all():
                raise ValueError("Invalid critic output")
            values.append([float(v), float(m)])
            p = distribution(z[:len(row[1])])
            if not np.isfinite(p).all() or len(p) != len(row[1]):
                raise ValueError("Invalid policy output")
            policies.append(p.tolist())
    return dict(values=values, policies=policies)


def macro_archive(version, root=MAIN):
    from audit_schema13 import archive_actions, encode
    from schema13_features import CommandHistory

    path = root.parent / f"ema-eval/v{version}/macro-states.json"
    samples = read(path)
    rows = []
    for item in samples:
        state = item["state"]
        state["observed_history"] = CommandHistory(state["observed_history"])
        row = encode(state, archive_actions(state))
        if row[0][0] or item["phase"] != state["decision"]:
            raise ValueError("Unexpected macro state")
        rows.append(row)
    return rows, samples, digest(path)


def held_out():
    from audit_schema13 import CACHE_SHA, encode
    from check_policy_options import frozen
    from numeric import SCHEMA
    from policy_options import ACTIVE
    from ppo_actor import evaluation_weights
    from schema13_native import library

    if SCHEMA != 13 or ACTIVE != dict(commit_smith=True) or not library():
        raise ValueError("Expected the native Schema 13 actor with the campfire fix")
    macro, samples, archive = macro_archive(18583)
    path = MAIN / "v18583.npz"
    scores = predict(evaluation_weights(path, "ema"), macro)
    error = max(abs(u[1] - item["base_macro_value"]) for u, item in zip(scores["values"], samples, strict=True))
    if error > 1e-5 or len(macro) != 256:
        raise ValueError("Could not reproduce the archived EMA values")
    combat = [encode(s, a) for s, a in frozen() if s["decision"] == "combat_play"]
    if len(combat) != 380 or not all(row[0][0] for row in combat):
        raise ValueError("Unexpected combat fixture")
    # Keep runtime short. The same 128 evenly spaced items of each kind are
    # evaluated by every raw and EMA snapshot, including forced menus.
    rows = [r[i] for r in (macro, combat) for i in np.linspace(0, len(r)-1, 128, dtype=int)]
    return rows, dict(macro=archive, combat=CACHE_SHA, ema=digest(path), max_archive_error=error,
                      actor=digest(Path(os.environ["PUBLIC_SCHEMA13_DLL"])),
                      domains=[bool(r[0][0]) for r in rows], lengths=[len(r[1]) for r in rows])


def newest(path):
    """Last complete flushed metric, with no reads of the rollout buffer."""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 256 * 1024))
        lines = f.read().split(b"\n")
    if len(lines) < 2:
        raise ValueError("No complete publication")
    return json.loads(lines[-2])


def capture(out, count, timeout):
    from decision_panel import memory_pressure
    import rollout  # noqa: F401  Configure the public encoder before reading archived menus.
    from ppo_actor import evaluation_weights

    if count < 3 or timeout <= 0 or out.exists() or out.resolve().is_relative_to(MAIN.parent):
        raise ValueError("Require a new private directory and at least three publications")
    rows, cfg = held_out()
    path = max(MAIN.glob("metrics-*-*.jsonl"), key=lambda f: f.stat().st_mtime_ns)
    first = newest(path)["version"] + 2  # start with the next publication
    out.mkdir(parents=True, exist_ok=False)
    write(out / "manifest.json", dict(first=first, count=count, metrics=path.name, code=digest(Path(__file__)), **cfg))
    until = time.monotonic() + timeout
    for v in range(first, first+count):
        while True:
            if time.monotonic() > until or (MAIN.parent / "STOP").exists() or memory_pressure(5):
                raise RuntimeError("Probe stopped for timeout, main maintenance or memory pressure")
            m = newest(path)
            if m["version"] + 1 >= v:
                break
            time.sleep(.35)
        if m["version"] + 1 != v or m["behavior_version"] != v-2:
            raise ValueError("Skipped publication or unexpected policy lag")
        data = published_bytes(MAIN / f"v{v}.npz")
        if hashlib.sha256(data).hexdigest() != m["sha"]:
            raise ValueError("Publication hash mismatch")
        start = time.monotonic()
        result = {k: predict(evaluation_weights(BytesIO(data), k), rows) for k in ("raw", "ema")}
        del data
        write(out / f"v{v}.json", dict(version=v, sha=m["sha"], behavior=m["behavior_sha"], **result))
        print(v, round(time.monotonic()-start, 3),
              round(float(np.mean(result["raw"]["values"][:128], axis=0)[0]), 4), flush=True)


def rms(x):
    return float(np.mean(np.square(x)) ** .5)


def oscillation(a, version):
    """Distinguish a common shift of all scores from state-specific changes."""
    even = version % 2 == 0
    delta = np.diff(a, axis=0)
    lag_two = a[2:] - a[:-2]
    shift = delta.mean(axis=1)
    series = a.mean(axis=1)
    temporal = a - a.mean(axis=0)
    by_parity = a[even].mean(axis=0) - a[~even].mean(axis=0)
    total = np.mean(temporal**2)
    fraction = even.mean() * (~even).mean() * np.mean(by_parity**2) / total if total else 0
    return dict(rms_one=rms(delta), rms_two=rms(lag_two), rms_one_centered=rms(delta - shift[:, None]),
                rms_two_centered=rms(lag_two - lag_two.mean(axis=1, keepdims=True)),
                even_mean=float(series[even].mean()), odd_mean=float(series[~even].mean()),
                mean_step_reversals=int((shift[1:] * shift[:-1] < 0).sum()),
                parity_fraction=float(fraction), means=series.tolist())


def movement(p):
    """Compare action probabilities on the same *multi-action* states."""
    result = {}
    top = p.argmax(axis=2)
    for lag in (1, 2):
        tv = np.abs(p[lag:] - p[:-lag]).sum(axis=2) * .5
        result[str(lag)] = dict(mean_tv=float(tv.mean()), top_changed=float((top[lag:] != top[:-lag]).mean()))
    return result


def ratio_diagnostics(p):
    """Same behavior distribution versus the learner before and after the update.

    Compute expectations over the whole menu. The production logger samples
    the chosen actions only and measures behavior versus the post-update model.
    """
    behavior = p[:-2]
    take = behavior > 0
    if len(behavior) == 0:
        raise ValueError("Need a behavior, a learner and a published model")
    result = {}
    for when, other in (("before", p[1:-1]), ("after", p[2:])):
        # Compare probabilities directly so zero-probability padding has no effect.
        outside = (other < .8*behavior) | (other > 1.2*behavior)
        expected = float((behavior * outside).sum(axis=2).mean())
        kl = None
        if (other[take] > 0).all():
            diffs = np.log(behavior[take]) - np.log(other[take])
            kl = float((behavior[take] * diffs).sum() / np.prod(behavior.shape[:2]))
        result[when] = dict(expected_clip_fraction=expected, kl=kl)
    return result


def decode(checkpoints, cfg, kind):
    n = len(checkpoints)
    lens = cfg["lengths"]
    domains = np.array(cfg["domains"])
    if (domains.dtype.kind != "b" or domains.shape != (len(lens),)
            or not lens or min(lens) < 1 or not all(type(k) is int for k in lens)):
        raise ValueError("Invalid fixture")
    v = np.array([ck[kind]["values"] for ck in checkpoints], float)
    if (v.shape != (n, len(lens), 2) or not np.isfinite(v).all()
            or (v[:, ~domains, 0] != v[:, ~domains, 1]).any()):
        raise ValueError("Invalid score")
    p = np.zeros((n, len(lens), max(lens)))
    for i, ck in enumerate(checkpoints):
        for j, (row, k) in enumerate(zip(ck[kind]["policies"], lens, strict=True)):
            if len(row) != k:
                raise ValueError("Different menu")
            p[i, j, :k] = row
    if (p < 0).any() or not np.allclose(p.sum(axis=2), 1., atol=1e-8, rtol=0.):
        raise ValueError("Invalid policy")
    return domains, v, p


def check_sequence(checkpoints, cfg):
    n = len(checkpoints)
    if n < 3 or n != cfg["count"]:
        raise ValueError("Incomplete series")
    for i, ck in enumerate(checkpoints):
        if ck["version"] != cfg["first"] + i or (i >= 2 and ck["behavior"] != checkpoints[i-2]["sha"]):
            raise ValueError("Nonconsecutive publications or wrong behavior hash")


def describe(checkpoints, cfg, kind):
    domains, v, p = decode(checkpoints, cfg, kind)
    versions = np.arange(cfg["first"], cfg["first"] + len(checkpoints))
    out = {}
    for domain, take in (("combat", domains), ("macro", ~domains)):
        multi = take & (np.array(cfg["lengths"]) > 1)
        if not multi.any():
            raise ValueError("No multi-action state")
        out[domain] = dict(states=int(take.sum()), decisions=int(multi.sum()),
                           value=oscillation(v[:, take, 0], versions), policy=movement(p[:, multi]),
                           ratios=ratio_diagnostics(p[:, multi]))
    out["continuation"] = oscillation(v[:, domains, 1], versions)
    return out


def report(folder):
    cfg = read(folder / "manifest.json")
    paths = [folder / f"v{i}.json" for i in range(cfg["first"], cfg["first"] + cfg["count"])]
    checkpoints = [read(f) for f in paths]
    check_sequence(checkpoints, cfg)
    # Check every publication and actor lag against the original learner history.
    start = cfg["first"] - 1
    with (MAIN / cfg["metrics"]).open("rb") as f:
        metrics = []
        for line in f:
            m = json.loads(line)
            if m["version"] >= start:
                metrics.append(m)
            if len(metrics) == len(paths):
                break
    for m, ck in zip(metrics, checkpoints, strict=True):
        if (m["version"] + 1 != ck["version"] or m["sha"] != ck["sha"] or m["behavior_sha"] != ck["behavior"]
                or m["behavior_version"] != ck["version"] - 2 or m["unique"] != 24576
                or m["optimizer_steps"] != 48 or m["gamma"] != 1):
            raise ValueError("Does not match the main run")
    return dict(manifest=digest(folder / "manifest.json"), files=[digest(f) for f in paths],
                first=cfg["first"], count=cfg["count"], metrics=cfg["metrics"], archive_error=cfg["max_archive_error"],
                actor=cfg["actor"], raw=describe(checkpoints, cfg, "raw"), ema=describe(checkpoints, cfg, "ema"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--collect", type=int, help="Record this many consecutive publications")
    opt.add_argument("--report", type=Path, help="Audit a complete private series")
    cli.add_argument("--timeout", type=float, default=1200)
    args = cli.parse_args()
    if args.report is not None:
        path = args.report
        if path.exists() or path.suffix != ".json" or path.resolve().is_relative_to(MAIN.parent):
            cli.error("Use a new report outside the training folder")
        result = report(args.folder)
        write(path, result)
        for name in ("raw", "ema"):
            for stage in ("macro", "combat"):
                summary = result[name][stage]
                print(name, stage, {k: v for k, v in summary["value"].items() if k != "means"}, summary["policy"])
    else:
        capture(args.folder, args.collect, args.timeout)
