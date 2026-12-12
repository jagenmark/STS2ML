"""Paired CPU replay with a separate clipping reference, preserving actor correction.

The private actor reproduces one existing capture. The CPU learner compares
two independent Adam copies, checks every step of the control and reports
only aggregates. The production actor and learner have no imports from here.
"""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

import critic_step as step
import critic_update as study
import policy_lag
from policy_pilot import MAIN, digest, read
from policy_retrace import shared_mass


def proximal_inputs(actor, reference, standardized):
    """Use the normalized advantage once, before the fixed importance weight.

    w = reference / actor, r = train / reference. For w > 0,
    w * min(r*A, cap(r)*A) = min(r*(w*A), cap(r)*(w*A)).
    No gradient passes through the saved log probabilities or the weight.
    """
    if (actor.ndim != 1 or not actor.size or actor.shape != reference.shape or actor.shape != standardized.shape
            or not all(np.isfinite(v).all() for v in (actor, reference, standardized))
            or max(actor.max(), reference.max()) > 1e-5):
        raise ValueError("Invalid sampled log probabilities or advantages")
    base = reference.astype(np.float32, copy=True)
    with np.errstate(over="ignore", invalid="ignore"):
        weight = np.exp(base-actor.astype(np.float32, copy=False))
        scale = weight*standardized.astype(np.float32, copy=False)
    if not (np.isfinite(weight).all() and (weight > 0.).all() and np.isfinite(scale).all()):
        raise ValueError("Invalid importance weights")
    return base, scale, weight


def assert_matches(actual, prior, label):
    if actual != prior:
        raise ValueError("Unmatched control " + label)


def verify_control(baseline, info, fields):
    assert_matches(info, {k: baseline["info"][k] for k in info}, "optimizer, policy or permutation")
    for k, sha in baseline["info"]["policy_inputs"].items():
        assert_matches(step.tensor_hash(fields[k]), sha, k)
    for k, sha in baseline["info"]["labels"]["behavior"].items():
        assert_matches(step.tensor_hash(fields["behavior_"+k]), sha, k)
    if len(baseline["updates"]) != study.STEPS or baseline["info"]["batch"] != step.BATCH:
        raise ValueError("Incomplete control")


def record_probe(actor, current, predictions, control):
    measured = study.on_probes(actor, current, predictions)
    for name, row in measured.items():
        for k in ("start", "actor", "initial_rms", "initial_policy", "behavior"):
            assert_matches(row[k], control[name][k], "probe " + k)
        d = row["initial_policy"]["tv"]
        if not d:
            raise ValueError("No baseline displacement")
        for arm in predictions:
            motion = row[arm]["vs_start"]["tv"]
            back = shared_mass(d, motion, row[arm]["vs_actor"]["tv"])
            row[arm].update(retraced=back/d, other_motion=motion-back)
    return measured


def weight_stats(weight, fields, multi):
    out = {}
    for k, mask in (("combat", fields["combat"]), ("macro", ~fields["combat"])):
        w = weight[multi & mask].astype(float)
        if not len(w):
            raise ValueError("Missing menus")
        out[k] = dict(n=len(w), mean=float(w.mean()), maximum=float(w.max()), p99=float(np.quantile(w, .99)),
                      relative_ess=float(w.mean()**2/np.mean(w**2)))
    return out


def worker(args):
    import torch

    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("CPU-only Torch required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(step.SEED)
    study.require_resources(args.capture, args.min_gib)
    with ZipFile(BytesIO(sys.stdin.buffer.read())) as archive:
        rows, fields, probes = study.read_rollout(archive)
    prior = read(args.control)
    all_models, order, info, actor, current = study.initialize(args.models, args.behavior, probes)
    info.update(cpu_torch=str(torch.__version__))
    verify_control(prior, info, fields)
    # Discard the unused third copy. Both remaining optimizers start with
    # identical moments and independent storage. Both use behavior labels.
    models = dict(behavior=all_models.pop("behavior"), reference=all_models.pop("current"))
    del all_models
    multi = np.array([len(row[1]) > 1 for row in rows])
    ref, weighted, weights = proximal_inputs(fields["old"], fields["score"][:, 2], fields["advantage"])
    sources = dict(behavior=fields, reference=dict(fields, old=ref, advantage=weighted))
    info.update(reference=step.tensor_hash(ref), correction=step.tensor_hash(weights),
                weight_stats=weight_stats(weights, fields, multi))
    trace = {k: np.full((*order.shape, 2), np.nan, np.float32) for k in models}
    history, probes_out = [], {}
    for n, ix in enumerate(order, 1):
        study.require_resources(args.capture, args.min_gib)
        batch = [study.unpack(rows[i]) for i in ix]
        stats = {}
        for name, pair in models.items():
            selected = {k: v[ix] for k, v in sources[name].items()}
            stats[name] = study.train_minibatch(
                {"behavior": pair}, batch, selected, check=n == 1,
                readout={"behavior": trace[name][n-1]})["behavior"]
        if n == 1:
            if (not np.array_equal(trace["behavior"][0, :, 0], trace["reference"][0, :, 0])
                    or np.max(abs(trace["reference"][0, :, 1]-1.)) > .0011):
                raise ValueError("Unexpected first reference")
        assert_matches(stats["behavior"], prior["updates"][n-1]["behavior"], f"minibatch {n}")
        history.append(stats)
        if n in study.PROBES:
            predictions = {k: step.probe(model, probes) for k, (model, _) in models.items()}
            probes_out[n] = record_probe(actor, current, predictions, prior["probes"][str(n)])
            print("verified", n, "/", study.STEPS, file=sys.stderr, flush=True)

    # Clip statistics use each arm's own reference. The absolute advantage
    # mass is weighted in the reference arm. Non-forced counts are unchanged.
    exposure = {}
    for k in models:
        measured = policy_lag.exposure({k: trace[k]}, sources[k], multi, order)
        exposure[k] = {period: values[k] for period, values in measured.items()}
    for period, result in exposure["behavior"].items():
        assert_matches(result, prior["exposure"][period]["behavior"], period)
    # This common diagnostic scores both models relative to the old actor,
    # even when the experiment used a different center for clipping.
    diagnostics = study.training_diagnostics(args, models, rows, fields)
    for k in ("initial", "behavior"):
        assert_matches(diagnostics[k], prior["training"][k], "rescored " + k)
    return dict(info=info, updates=history, probes=probes_out, exposure=exposure,
                diagnostics_vs_actor=diagnostics)


def measure(args):
    study.require_resources(args.capture, args.min_gib)
    prior = read(args.control)
    for key, module in (("code", study), ("replay_code", step), ("exposure_code", policy_lag)):
        assert_matches(digest(Path(module.__file__)), prior[key], key)
    if prior["info"]["version"] != args.behavior+1 or prior["rows"] != study.N or prior["caps"]:
        raise ValueError("Unexpected pair or capture size")
    memory = BytesIO()
    with ZipFile(memory, "w") as archive:
        cfg = step.capture(args.capture, args.models, archive, args.min_gib, behavior=args.behavior, all_rows=True)
    for k in ("capture", "weights", "actor", "runtime", "sample"):
        assert_matches(cfg[k], prior[k], k)
    study.require_resources(args.capture, args.min_gib)
    env = dict(os.environ, PUBLIC_SCHEMA13_FASTWIRE="0")
    env.pop("PUBLIC_SCHEMA13_INFERENCE", None)
    env.pop("PUBLIC_SCHEMA13_DLL", None)
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
    run = subprocess.run([str(args.python), "-B", str(Path(__file__).resolve()), str(args.models),
                          "--capture", str(args.capture), "--behavior", str(args.behavior), "--control",
                          str(args.control), "--worker", "--min-gib", str(args.min_gib)],
                         input=memory.getvalue(), stdout=subprocess.PIPE, creationflags=flags, env=env, check=True)
    result = json.loads(run.stdout)
    if len(result["updates"]) != study.STEPS or str(study.STEPS) not in result["probes"]:
        raise ValueError("Short private comparison")
    return dict(code=digest(Path(__file__)), control=digest(args.control), capture=cfg["capture"],
                sample=cfg["sample"], probe_inputs=cfg["probes"], **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path)
    cli.add_argument("--behavior", type=int, required=True, choices=study.PAIRS)
    cli.add_argument("--capture", type=Path, required=True)
    cli.add_argument("--control", type=Path, required=True)
    cli.add_argument("--python", type=Path)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--min-gib", type=float, default=5.5)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(worker(args), allow_nan=False))
    else:
        if (not args.python or not args.out or args.out.suffix != ".json" or args.out.exists()
                or args.out.resolve().is_relative_to(MAIN.parent)
                or args.capture.resolve().is_relative_to(MAIN.parent)):
            cli.error("Use a private capture, CPU Python and a new private report path")
        encoded = json.dumps(measure(args), indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(encoded+"\n")
