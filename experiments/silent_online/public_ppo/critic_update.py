"""Run one private two-epoch CPU update with three fixed sets of value labels.

All arms replay a single set of fresh actions in the recorded minibatch order.
No actor consumes updated weights. There is no model or optimizer output.
"""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
import zlib

import numpy as np

from boss_switch import paused_at
import critic_step as step
from critic_targets import BLOCKS, LANES, WIDTH
from decision_panel import ready
from policy_pilot import MAIN, digest

N = BLOCKS * LANES * WIDTH
STEPS = 2*N//step.BATCH
PROBES = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48)
PAIRS = (21292, 21503)


def verify_order(saved_rng, metrics, n=N, batch=step.BATCH):
    """Reuse the learner permutation, verified against the later published receipt."""
    rng = np.random.default_rng()
    rng.bit_generator.state = saved_rng
    order = np.stack([rng.permutation(n) for _ in range(2)])
    sha = step.tensor_hash(order.astype("<i4", copy=False))
    if (sha != metrics["minibatch_order_sha256"] or metrics["minibatch"] != batch
            or metrics["optimizer_steps"] != 2*n//batch or metrics["epochs"] != 2 or n % batch):
        raise ValueError("Unexpected update order")
    return order.reshape(-1, batch)


def receipt(version, hashes, folder=MAIN):
    logs = [(int(p.name.split("-")[1]), p) for p in folder.glob("metrics-*-*.jsonl") if p.stat().st_size]
    start = max(i for i, _ in logs if i <= version)
    rows = []
    for i, path in logs:
        if i == start:
            with path.open("rb") as f:
                for line in f:
                    m = json.loads(line)
                    if m["version"] == version:
                        rows.append(m)
                    if m["version"] > version:
                        break
    if (len(rows) != 1 or rows[0]["behavior_version"] != version-1
            or rows[0]["behavior_sha"] != hashes[str(version-1)]):
        raise ValueError("Not the expected overlap pair")
    return rows[0]


def pack(row):
    # Avoid keeping ~2.8 GB of dense FP32 documents between the two epochs.
    # Copy action slices as well so their original storage can be released.
    return zlib.compress(row[0], 1), tuple(map(bytes, row[1])), row[2].copy()


def unpack(row):
    return zlib.decompress(row[0]), list(row[1]), row[2]


def read_rollout(archive):
    probes, _ = step.decode(archive.read("probe"))
    rows, pieces = [], []
    for j in range(BLOCKS):
        for offset in range(0, LANES*WIDTH, 256):
            sample, payload = step.decode(archive.read(f"train{j}-{offset}"))
            if len(sample) != 256 or any(len(x) != 256 for x in payload.values()):
                raise ValueError("Short rollout chunk")
            rows.extend(map(pack, sample))
            pieces.append(payload)
    data = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    if len(probes) != 256 or len(rows) != N or any(len(x) != N for x in data.values()):
        raise ValueError("Wrong rollout size")
    return rows, data, probes


def policy_metrics(base, actual):
    """Average over menus with a choice. Weights within each menu are the actor's."""
    divergences, changes, outside, top = [], [], [], 0
    for p, q in zip(base, actual, strict=True):
        if (len(p) != len(q) or not np.isfinite(p).all() or not np.isfinite(q).all()
                or np.min(p) < 0 or np.min(q) < 0 or abs(sum(p)-1.) > 1e-5 or abs(sum(q)-1.) > 1e-5):
            raise ValueError("Changed legal menu or invalid probability")
        if len(p) == 1:
            continue
        p = np.array(p, dtype=float, copy=True)
        q = np.array(q, dtype=float, copy=True)
        p /= p.sum()
        q /= q.sum()
        changes.append(.5*abs(q-p).sum())
        top += int(p.argmax() != q.argmax())
        # Softmax can underflow on nearly impossible moves in FP32.
        divergences.append(p @ (np.log(p.clip(min=1e-35)) - np.log(q.clip(min=1e-35))))
        outside.append(p[(q < .8*p) | (q > 1.2*p)].sum())
    if not changes:
        raise ValueError("Only forced menus in probes")
    return dict(n=len(changes), tv=float(np.mean(changes)), kl=float(np.mean(divergences)),
                outside=float(np.mean(outside)), top=top)


def on_probes(behavior, current, predictions):
    result = {}
    for domain, sl in (("macro", slice(0, 128)), ("combat", slice(128, 256))):
        actor, pi = behavior[0][sl], behavior[1][sl]
        start, pre = current[0][sl], current[1][sl]
        gap = actor-start
        if not np.isfinite(gap).all() or not gap @ gap:
            raise ValueError("Undefined change toward actor")
        result[domain] = dict(start=float(start.mean()), actor=float(actor.mean()),
                              initial_rms=float(np.mean(gap**2)**.5), initial_policy=policy_metrics(pi, pre))
        for key, (scores, probs) in predictions.items():
            value, policy = scores[sl], probs[sl]
            change = value-start
            result[domain][key] = dict(
                mean=float(value.mean()), projection=float((change @ gap)/(gap @ gap)),
                actor_rms=float(np.mean((actor-value)**2)**.5), start_rms=float(np.mean(change**2)**.5),
                vs_actor=policy_metrics(pi, policy), vs_start=policy_metrics(pre, policy))
        if set(predictions) == set(step.VARIANTS):
            for left, right in (("behavior", "current"), ("current", "local"), ("behavior", "local")):
                va, a = predictions[left]
                vb, b = predictions[right]
                result[domain][f"{left}_vs_{right}"] = dict(
                    value_rms=float(np.mean((va[sl]-vb[sl])**2)**.5), **policy_metrics(a[sl], b[sl]))
    return result


def require_resources(folder, min_gib):
    if not paused_at(step.SEED) or min_gib < 5.5 or not ready(folder, min_gib):
        raise RuntimeError("Resource or pause guard")


def batch_loss(net, inputs, data, loc, tag, aux_weights, *, expected=None, readout=None):
    """Live objectives excluding pre-fight rows and delayed macro backfill."""
    import torch
    from ppo_learner import schema12_aux_loss, schema12_critic_losses
    from schema12_model import VALUE_SIGMA

    logits, active, macro, heads, aux = net(*inputs, all_values=True, training_heads=True)
    combat = data["combat"][loc]
    if not torch.equal(inputs[14], combat):
        raise ValueError("Wrong domain or row order")
    lp = logits.log_softmax(-1)
    logp = lp.gather(1, data["action"][loc, None].long()).squeeze(-1)
    if expected is not None:
        now = torch.column_stack((active, macro, logp))
        error = (now.detach()-expected[loc]).abs().amax(0)
        if not torch.isfinite(error).all() or error.max() > .001:
            raise ValueError("Initial learner predictions changed")
    ratio = (logp-data["old"][loc]).exp()
    if readout is not None:
        # Private CPU study. Keep only the two scalars that were used by PPO.
        readout[loc, 0] = logp.detach().numpy()
        readout[loc, 1] = ratio.detach().numpy()
    adv = data["advantage"][loc]
    surrogate = torch.minimum(adv * ratio, adv * ratio.clamp(.8, 1.2))
    entropy = -(lp.exp()*lp).sum(-1)
    common = -(surrogate + entropy*torch.where(combat, .01, .02)).sum()/len(data["combat"])
    mask = data["aux_mask"][loc]
    common = common + schema12_aux_loss(
        aux, data["aux_target"][loc], mask, aux_weights * mask.sum(0).clamp_min(1))
    v, m = schema12_critic_losses(heads, combat, net.gauss_labels(data[tag+"_target"][loc]),
                                  net.gauss_labels(data[tag+"_continuation"][loc]))
    return common + (3.*VALUE_SIGMA**2) * (v+m) * len(active)/len(data["combat"])


def train_minibatch(models, rows, data, check=False, width=16, readout=None):
    import torch
    from schema12_aux import AUX_WEIGHTS

    values = {k: torch.from_numpy(v) for k, v in data.items()}
    for key in ("old", "advantage"):
        values[key] = values[key].float()
    hp, damage, floor, boss, win = AUX_WEIGHTS.values()
    aux = torch.tensor([hp, damage/2, damage/2, floor, boss, win], dtype=torch.float32)
    weights = aux / values["aux_mask"].sum(0).clamp_min(1)
    totals = dict.fromkeys(models, 0.)
    for _, opt in models.values():
        opt.zero_grad(set_to_none=True)
    for loc, inputs in step.batches(rows, width=width):
        for name, (net, _) in models.items():
            term = batch_loss(net, inputs, values, loc, name, weights, expected=values["score"] if check else None,
                              readout=readout[name] if readout is not None else None)
            term.backward()
            totals[name] += float(term.detach())
    if not np.isfinite(list(totals.values())).all():
        raise ValueError("Nonfinite update")
    stats = {}
    for name, (net, opt) in models.items():
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
        stats[name] = dict(loss=totals[name], norm=float(norm), scale=min(1., .5/(float(norm)+1e-6)))
        opt.step()
    return stats


def initialize(folder, behavior, probes):
    import torch
    from ppo_learner import adam_optimizer
    from schema13_model import load_weights
    from schema13_torch import Net13

    version = behavior+1
    hashes = {str(v): digest(folder/f"v{v}.npz") for v in (behavior, version)}
    record = receipt(version, hashes)
    source = (MAIN/f"opt-{version}.pt").read_bytes()
    nets = {k: Net13(256, 8, layers=4) for k in step.VARIANTS}
    example = nets["behavior"]

    def state(gen):
        with np.load(folder/f"v{gen}.npz", allow_pickle=False) as archive:
            w = load_weights(archive)
            return {k: torch.from_numpy(w[k]) for k in example.state_dict()}, int(archive["ema_steps"])

    example.load_state_dict(state(behavior)[0])
    actor = step.probe(example, probes)
    start, expected_steps = state(version)
    if expected_steps + STEPS != record["ema_steps"]:
        raise ValueError("Wrong number of optimizer steps")
    arms = {}
    for key, net in nets.items():
        net.load_state_dict(start)
        # Each optimizer must have independent moment buffers even on the CPU.
        saved = torch.load(BytesIO(source), map_location="cpu", weights_only=True)
        if saved["generation"] != version or saved["ema_steps"] != expected_steps:
            raise ValueError("Wrong Adam generation")
        opt = adam_optimizer(net.parameters(), saved["adam"])
        if any(group["lr"] != 5e-5 for group in opt.param_groups):
            raise ValueError("Learning rate changed")
        arms[key] = net, opt
    order = verify_order(saved["numpy"], record)
    info = dict(optimizer=hashlib.sha256(source).hexdigest(), ema_steps=expected_steps, weights=hashes,
                order=record["minibatch_order_sha256"], version=version)
    return arms, order, info, actor, step.probe(example, probes)


def outcome_metrics(value, logp, held, fields):
    """Post-hoc fit on sampled data. A forced menu has zero policy derivative."""
    from critic_signal import coefficients, relative_part

    metrics = {}
    gap = held["value"] - fields["score"][:, 0]
    movement = value - fields["score"][:, 0]
    if not np.isfinite(value).all() or not np.isfinite(logp).all():
        raise ValueError("Invalid training predictions")
    for domain, take in (("combat", fields["combat"]), ("macro", ~fields["combat"])):
        multi = take & held["multi"]
        delta = logp[multi].astype(np.float32) - fields["old"][multi].astype(np.float32)
        ratio = np.exp(delta)
        adv = fields["advantage"][multi]
        _, clipped = coefficients(ratio, adv)
        if not len(ratio) or not np.isfinite(ratio).all():
            raise ValueError("Invalid likelihood ratios")
        distance = float(gap[take] @ gap[take])
        metrics[domain] = dict(
            n=int(take.sum()), decisions=len(ratio),
            actor_projection=float(movement[take] @ gap[take])/distance if distance else None,
            realized_mse=float(np.mean((value[take]-held["actual"][take])**2)),
            sampled_kl=float(np.mean(np.expm1(delta)-delta, dtype=float)),
            outside=float(np.mean((ratio < .8) | (ratio > 1.2))),
            muted=float(np.mean(clipped)), muted_magnitude=relative_part(adv, clipped),
            surrogate=float(np.minimum(ratio*adv, ratio.clip(.8, 1.2)*adv).mean(dtype=float)))
    return metrics


def training_diagnostics(args, models, rows, fields):
    """Read outcomes only after fitting both epochs and measuring the old probes."""
    import torch

    with np.load(args.capture/"shadow.npz", allow_pickle=False) as archive:
        held = {k: archive[k].reshape(LANES, BLOCKS, WIDTH).transpose(1, 0, 2).reshape(-1)
                for k in ("value", "actual", "multi", "action", "logp")}
    if not (np.array_equal(held["action"], fields["action"])
            and np.array_equal(held["logp"], fields["old"])
            and np.array_equal(held["multi"], np.asarray([len(r[1]) > 1 for r in rows]))):
        raise ValueError("Mixed rows in post-update check")
    result = {"initial": outcome_metrics(fields["score"][:, 0], fields["score"][:, 2], held, fields)}
    outputs = {tag: np.empty((N, 2), dtype=float) for tag in models}
    actions = torch.from_numpy(fields["action"]).long()
    with torch.no_grad():
        for offset in range(0, N, step.BATCH):
            require_resources(args.capture, args.min_gib)
            batch = [unpack(r) for r in rows[offset:offset+step.BATCH]]
            for subset, x in step.batches(batch):
                take = slice(offset+subset.start, offset+subset.stop)
                for tag, (net, _) in models.items():
                    logits, active, _ = net(*x, all_values=True)
                    logp = logits.log_softmax(-1).gather(1, actions[take, None]).squeeze(-1)
                    outputs[tag][take] = torch.column_stack((active, logp)).numpy()
    for tag, data in outputs.items():
        result[tag] = outcome_metrics(data[:, 0], data[:, 1], held, fields)
    return result


def worker(args):
    import torch
    import policy_lag

    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("Run CPU Torch without GPU support")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(step.SEED)
    require_resources(args.capture, args.min_gib)
    with ZipFile(BytesIO(sys.stdin.buffer.read())) as archive:
        rows, fields, probes = read_rollout(archive)
    require_resources(args.capture, args.min_gib)
    models, order, info, actor, current = initialize(args.models, args.behavior, probes)
    info.update(cpu_torch=str(torch.__version__), batch=step.BATCH, iterations=args.steps,
                policy_inputs={k: step.tensor_hash(fields[k]) for k in ("old", "action", "advantage", "combat")},
                labels={tag: {k: step.tensor_hash(fields[tag+"_"+k]) for k in ("target", "continuation")}
                        for tag in step.VARIANTS})
    metrics, track = [], {}
    trace = {k: np.full((args.steps, step.BATCH, 2), np.nan, np.float32) for k in models}
    print("verified permutation", info["order"], file=sys.stderr, flush=True)
    for number, ix in enumerate(order[:args.steps], 1):
        require_resources(args.capture, args.min_gib)
        batch = [unpack(rows[i]) for i in ix]
        stats = train_minibatch(models, batch, {k: a[ix] for k, a in fields.items()}, check=number == 1,
                                readout={k: v[number-1] for k, v in trace.items()})
        metrics.append(stats)
        if number in PROBES or number == args.steps:
            predictions = {k: step.probe(model, probes) for k, (model, _) in models.items()}
            track[number] = on_probes(actor, current, predictions)
            print("finished", number, "/", args.steps, "updates per arm", file=sys.stderr, flush=True)
    training = training_diagnostics(args, models, rows, fields) if args.steps == STEPS else None
    exposure = None
    if args.steps == STEPS:
        multi = np.asarray([len(r[1]) > 1 for r in rows])
        exposure = policy_lag.exposure(trace, fields, multi, order)
        if any(v != exposure["first"]["behavior"] for v in exposure["first"].values()):
            raise ValueError("Arms entered PPO with different action distributions")
    return dict(info=info, updates=metrics, probes=track, training=training,
                exposure=exposure, exposure_code=digest(Path(policy_lag.__file__)))


def label_counts(data):
    """Count what the actor emitted. These summaries never enter the update."""

    def group(mask, labels):
        if (mask.shape != labels.shape or mask.shape[1:] != (6,) or mask.dtype != bool
                or not np.isin(labels[mask[:, 5], 5], (0., 1.)).all()):
            raise ValueError("Invalid auxiliary labels")
        return dict(rows=len(mask), known=mask[:, 3:6].sum(0).tolist(),
                    win_positive=int(labels[mask[:, 5], 5].sum()))

    out = {}
    for domain, take in (("combat", data["combat"]), ("macro", ~data["combat"])):
        out[domain] = group(data["aux_mask"][take], data["aux_target"][take])
    if "backfill_mask" in data or "backfill_target" in data:
        out["backfill"] = group(data["backfill_mask"], data["backfill_target"])
    else:
        out["backfill"] = dict(rows=0, known=[0]*3, win_positive=0)
    return dict(out, caps=int(data["step_limit"].sum()))


def measure(args):
    from critic_refresh import refresh_mask
    from frozen_win_audit import verify_weights

    require_resources(args.capture, args.min_gib)
    versions = (args.behavior, args.behavior+1)
    hashes = {str(k): v for k, v in verify_weights(args.models, versions).items()}
    receipt(args.behavior+1, hashes)
    memory = BytesIO()
    aux = []

    def observe(j, data):
        aux.append(dict(block=j+1, **label_counts(data)))

    with ZipFile(memory, "w") as archive:
        cfg = step.capture(args.capture, args.models, archive, args.min_gib, behavior=args.behavior, all_rows=True,
                           observer=observe if args.aux_out else None)
    if hashes != cfg["weights"]:
        raise ValueError("Wrong weight pair")
    with np.load(args.capture/"shadow.npz", allow_pickle=False) as d:
        selected = refresh_mask(d["combat"], d["cut"])
        cfg.update(rows=int(selected.size), anchors=int(selected.sum()), caps=int(d["step_limit"].sum()),
                   episodes=len(np.unique(d["seed"])))
        if args.aux_out:
            if len(aux) != BLOCKS:
                raise ValueError("Incomplete label counts")
            check = dict(behavior=args.behavior, arrays=cfg["capture"]["arrays"], blocks=aux,
                         known_fields=["floors", "boss", "win"], tail_blocks=cfg["capture"]["blocks"]-BLOCKS,
                         last_steps=d["episode_step"][:, -1].tolist(), last_done=d["done"][:, -1].tolist())
            with args.aux_out.open("x", encoding="utf-8") as file:
                file.write(json.dumps(check, indent=2, allow_nan=False)+"\n")
    require_resources(args.capture, args.min_gib)
    env = dict(os.environ, PUBLIC_SCHEMA13_FASTWIRE="0")
    env.pop("PUBLIC_SCHEMA13_INFERENCE", None)
    env.pop("PUBLIC_SCHEMA13_DLL", None)
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
    run = subprocess.run([str(args.python), "-B", str(Path(__file__).resolve()), str(args.models),
                          "--capture", str(args.capture), "--behavior", str(args.behavior), "--worker",
                          "--min-gib", str(args.min_gib), "--steps", str(args.steps)],
                         input=memory.getvalue(), stdout=subprocess.PIPE, creationflags=flags, env=env, check=True)
    result = json.loads(run.stdout)
    if (result["info"]["weights"] != hashes or len(result["updates"]) != args.steps
            or str(args.steps) not in result["probes"]):
        raise ValueError("Incomplete offline comparison")
    return dict(cfg, **result, code=digest(Path(__file__)), replay_code=digest(Path(step.__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path)
    cli.add_argument("--behavior", type=int, required=True, choices=PAIRS)
    cli.add_argument("--capture", type=Path, required=True)
    cli.add_argument("--python", type=Path)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--steps", type=int, default=STEPS, choices=(1, STEPS))
    cli.add_argument("--min-gib", type=float, default=6.)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--aux-out", type=Path, help="Optional separate count of masks emitted by the actor")
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(worker(args), allow_nan=False))
    else:
        outputs = [args.out] + ([args.aux_out] if args.aux_out else [])
        if (not args.python or not args.out or any(p.suffix != ".json" or p.exists()
                or p.resolve().is_relative_to(MAIN.parent) for p in outputs)
                or len({p.resolve() for p in outputs}) != len(outputs)
                or args.capture.resolve().is_relative_to(MAIN.parent)):
            cli.error("Pass CPU Python, a private capture and a new private JSON path")
        encoded = json.dumps(measure(args), allow_nan=False)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(encoded + "\n")
