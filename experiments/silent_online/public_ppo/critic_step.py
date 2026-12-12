"""Measure how much changing only the value labels moves the shared network.

The CPU actor reconstructs one fixed sample of the v21292 capture. Compressed
public inputs travel via stdin to the CPU PyTorch environment. Only aggregate
measurements are written. No checkpoint is updated or published.
"""
import argparse
from contextlib import closing
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

from policy_pilot import MAIN, digest

BATCH = 1024
SEED = 21618
OLDER = 21292
NEWER = 21293
VARIANTS = ("behavior", "current", "local")


def encode(rows, **fields):
    """Use byte documents and numeric arrays only, portable across Python ABIs."""
    arrays = {}
    for key, docs in (("x", [row[0] for row in rows]), ("a", [a for row in rows for a in row[1]])):
        docs = [bytes(doc) for doc in docs]
        arrays[key] = np.frombuffer(b"".join(docs), dtype=np.uint8)
        arrays[key+"o"] = np.cumsum([0]+[len(x) for x in docs], dtype=np.int64)
    offsets = np.cumsum([0]+[len(r[1]) for r in rows], dtype=np.int64)
    values = np.concatenate([r[2] for r in rows])
    if len(values) != offsets[-1] or any(np.asarray(x).dtype.hasobject for x in fields.values()):
        raise ValueError("Non-numeric input or inconsistent menu")
    stream = BytesIO()
    np.savez_compressed(stream, **arrays, offsets=offsets, p=values, **fields)
    return stream.getvalue()


def decode(blob):
    from rollout_shard import document_views

    with np.load(BytesIO(blob), allow_pickle=False) as data:
        a = dict(data)
    docs = [document_views(a.pop(k), a.pop(k+"o")) for k in ("x", "a")]
    p, offsets = a.pop("p"), a.pop("offsets")
    if (len(docs[0])+1 != len(offsets) or offsets[0] or offsets[-1] != len(docs[1])
            or offsets[-1] != len(p) or (np.diff(offsets) <= 0).any()):
        raise ValueError("Invalid action offsets")
    return [(x, docs[1][start:end], p[start:end])
            for x, start, end in zip(docs[0], offsets[:-1], offsets[1:], strict=True)], a


def subset_indices(shape):
    size = int(np.prod(shape))
    rng = np.random.default_rng(SEED)
    sample = np.zeros(size, dtype=bool)
    sample[rng.choice(size, BATCH, replace=False)] = True
    return sample.reshape(shape)


def frozen_labels(d):
    from critic_refresh import inputs, matched
    from critic_targets import variants

    modes = variants(d)
    extras, _ = matched(d, inputs(d), "current", 1024)
    modes["local"] = extras["local"]
    # One shared action log probability and advantage vector. Only the two
    # arrays sent to the distributional value losses can differ.
    out = dict(advantage=modes["behavior"]["standardized"],
               old=d["logp"], action=d["action"], combat=d["combat"], score=d["current"][:, :-1])
    for name in VARIANTS:
        for field in ("target", "continuation"):
            out[f"{name}_{field}"] = modes[name][field]
    return out


class Recover:
    def __init__(self, d, archive, *, all_rows=False, observer=None):
        self.data = d
        self.labels = frozen_labels(d)
        self.take = np.ones_like(d["combat"], dtype=bool) if all_rows else subset_indices(d["combat"].shape)
        self.archive = archive
        self.block = 0
        self.observer = observer

    def begin(self):
        pass

    def save(self, dest, rows, **data):
        from critic_targets import FIELDS, WIDTH, LANES
        from rollout_shard import expand_row

        cols = slice(self.block*WIDTH, (self.block+1)*WIDTH)
        if len(rows) != WIDTH*LANES or not np.all(data["origin"] == "fresh"):
            raise ValueError("Unexpected trajectory source")
        for field in FIELDS:
            truth = self.data[field][:, cols].reshape(-1)
            exact = np.array_equal(data[field], truth)
            if field in ("value", "macro_v", "next_v", "next_macro_v", "logp"):
                exact = np.allclose(data[field], truth, rtol=0., atol=1e-5)
            if not exact:
                raise ValueError(f"Different {field} in replayed block {self.block}")
        if self.observer is not None:
            self.observer(self.block, data)
        where = np.flatnonzero(self.take[:, cols])
        # Keep expanded public observations bounded even for a whole rollout.
        width = 256 if len(where) == WIDTH*LANES else WIDTH*LANES
        for offset in range(0, len(where), width):
            part = where[offset:offset+width]
            selected = [expand_row(rows[j]) for j in part]
            fields = {k: v[:, cols].reshape(-1, *v.shape[2:])[part] for k, v in self.labels.items()}
            for name in ("aux_target", "aux_mask"):
                fields[name] = data[name][part]
            key = f"train{self.block}" if len(where) <= width else f"train{self.block}-{offset}"
            self.archive.writestr(key, encode(selected, **fields))
        self.block += 1
        return {}


def capture(path, models, archive, min_gib, *, behavior=OLDER, all_rows=False, observer=None):
    from boss_switch import paused_at
    from critic_stability import held_out
    from critic_targets import BLOCKS, report
    from decision_panel import ready
    from encounter_replay import ReplayConfig, SeedReplayConfig
    from ppo_actor import evaluation_weights
    from ppo_timed import TimedActor, TRAIN_SEED, verify_runtime
    import ppo_actor
    import ppo_timed
    import schema10_credit
    from policy_options import ACTIVE
    from settings import PATCH_RUNTIME

    prior = report(path)
    cfg = prior["config"]
    if (cfg["behavior"] != behavior or TRAIN_SEED != cfg["train_seed"] or not paused_at(SEED)
            or ACTIVE != cfg["policy_options"] or os.environ.get("PUBLIC_ACT_LIST") != cfg["act_list"]
            or verify_runtime(PATCH_RUNTIME)["runtime_sha256"] != cfg["runtime"]
            or digest(Path(os.environ["PUBLIC_SCHEMA13_DLL"])) != cfg["actor"]
            or cfg["source"] != {m.__name__: digest(Path(m.__file__)) for m in (ppo_actor, ppo_timed, schema10_credit)}
            or any(digest(models/f"v{v}.npz") != cfg["hashes"][str(v)] for v in (behavior, behavior+1))):
        raise ValueError("Wrong capture, host or models")
    with np.load(path / "shadow.npz", allow_pickle=False) as data:
        recover = Recover(dict(data), archive, all_rows=all_rows, observer=observer)
    raw = evaluation_weights(models/f"v{behavior}.npz", "raw")
    probes, meta = held_out()
    archive.writestr("probe", encode(probes))
    with tempfile.TemporaryDirectory() as work, closing(TimedActor(
            0, Path(work), Path(work), replay=ReplayConfig(), seed_replay=SeedReplayConfig())) as actor:
        actor.shard_publisher = recover
        actor.panel = None
        initial = list(actor.generations)
        for i in range(BLOCKS):
            if not paused_at(SEED) or not ready(path, min_gib):
                raise RuntimeError("Resource or pause guard")
            receipts = actor.collect(i+1, raw)
            if actor.generations != initial or any(r["status"] not in ("terminal", "step_limit") for r in receipts):
                raise ValueError("Host recovery in sample reconstruction")
            print("verified", i+1, "/", BLOCKS, flush=True)
    return dict(sample=hashlib.sha256(recover.take.tobytes()).hexdigest(), capture=prior["capture"],
                weights=cfg["hashes"], actor=cfg["actor"], runtime=cfg["runtime"],
                probes={k: v for k, v in meta.items() if k not in ("domains", "lengths")})


def batches(rows, width=16):
    import torch
    import schema13_features

    for start in range(0, len(rows), width):
        x = tuple(map(torch.from_numpy, schema13_features.collate(rows[start:start+width])))
        yield slice(start, start+len(x[13])), x


def tensor_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read_sample(archive):
    rows, pieces = [], []
    probes, _ = decode(archive.read("probe"))
    for j in range(12):
        batch, payload = decode(archive.read(f"train{j}"))
        rows.extend(batch)
        pieces.append(payload)
    data = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    if len(probes) != 256 or len(rows) != BATCH or any(len(x) != BATCH for x in data.values()):
        raise ValueError("Unexpected sample size")
    return rows, data, probes


def gradients(net, rows, data):
    """Accumulate the 1,024-decision mean, with one common policy loss."""
    import torch
    from ppo_learner import schema12_aux_loss, schema12_critic_losses
    from schema12_aux import AUX_WEIGHTS
    from schema12_model import VALUE_SIGMA

    params = dict(net.named_parameters())
    storage = {k: {} for k in ("common", *VARIANTS)}
    hp, damage, floor, boss, win = AUX_WEIGHTS.values()
    aux = torch.tensor([hp, damage/2, damage/2, floor, boss, win], dtype=torch.float32)
    values = {k: torch.from_numpy(a) for k, a in data.items()}
    denominator = values["aux_mask"].sum(0).clamp_min(1)
    mismatch = np.zeros(3)
    losses = dict.fromkeys(storage, 0.)
    for loc, x in batches(rows):
        logits, value, macro, logits_v, aux_scores = net(*x, all_values=True, training_heads=True)
        combat = values["combat"][loc]
        if not torch.equal(x[14], combat):
            raise ValueError("Menu domain mismatch")
        lp = logits.log_softmax(-1)
        logp = lp.gather(1, values["action"][loc, None].long()).squeeze(1)
        now = torch.column_stack((value, macro, logp))
        mismatch = np.maximum(mismatch, (now.detach()-values["score"][loc]).abs().amax(0).numpy())
        if not np.isfinite(mismatch).all() or mismatch.max() > .001:
            raise ValueError(f"Different learner scores on recovered inputs {mismatch}")
        ratio = (logp-values["old"][loc].float()).exp()
        adv = values["advantage"][loc].float()
        surrogate = torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv)
        entropy = -(lp.exp()*lp).sum(-1)
        entropy_weight = torch.where(combat, .01, .02)
        mask = values["aux_mask"][loc]
        # Reconstruct the global per-output denominator despite microbatching.
        weights = aux * mask.sum(0).clamp_min(1) / denominator
        auxiliary = schema12_aux_loss(aux_scores, values["aux_target"][loc], mask, weights)
        terms = dict(common=-(surrogate + entropy*entropy_weight).sum()/len(rows) + auxiliary)
        for tag in VARIANTS:
            labels = net.gauss_labels(values[tag+"_target"][loc])
            continuation = net.gauss_labels(values[tag+"_continuation"][loc])
            value_term, macro_term = schema12_critic_losses(logits_v, combat, labels, continuation)
            terms[tag] = (3.*VALUE_SIGMA**2) * (value_term+macro_term) * len(value)/len(rows)
        for tag, loss in terms.items():
            losses[tag] += float(loss.detach())
            grad = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True,
                                       retain_graph=tag != VARIANTS[-1])
            for name, g in zip(params, grad, strict=True):
                if g is not None:
                    if name not in storage[tag]:
                        storage[tag][name] = g.detach().clone()
                    else:
                        storage[tag][name].add_(g.detach())
    if not np.isfinite(list(losses.values())).all():
        raise ValueError("Nonfinite loss")
    return storage, dict(max_score_error=mismatch.tolist(), losses=losses,
                         policy_inputs={k: tensor_hash(data[k]) for k in ("old", "action", "advantage", "combat")},
                         aux_counts=values["aux_mask"].sum(0).tolist())


def distance(rows):
    """Compare local and full changes relative to the unchanged-label update."""
    old, full, local = [np.asarray(rows[k], dtype=float) for k in VARIANTS]
    a, b = full-old, local-old
    norm = np.linalg.norm
    length, approx = float(norm(a)), float(norm(b))
    if not np.isfinite([length, approx]).all():
        raise ValueError("Nonfinite comparison")
    return dict(control_norm=float(norm(old)), full_change=length, local_change=approx,
                residual=float(norm(b-a)/length) if length else None,
                cosine=float(np.sum(a*b)/(length*approx)) if length*approx else None)


def grad_stats(storage):
    import torch

    names = sorted(set.union(*(set(storage[k]) for k in VARIANTS)))
    shared = [k for k in names if k not in ("value", "value_bias")]
    if not shared or any(k not in names for k in ("value", "value_bias")):
        raise ValueError("Expected value heads and shared parameters")
    result = {}
    for label, keys in (("all", names), ("shared", shared)):
        result[label] = distance({k: torch.cat([storage[k][i].flatten() for i in keys]).numpy()
                                  for k in VARIANTS})
    return result


def probe(net, rows):
    import torch

    active, policies = [], []
    with torch.no_grad():
        for _, x in batches(rows):
            logits, values, _ = net(*x, all_values=True)
            active.extend(values.tolist())
            p = logits.softmax(-1)
            policies.extend(q[ok].numpy() for q, ok in zip(p, x[13], strict=True))
    return np.asarray(active), policies


def shifts(before, behavior, after):
    """Check the direction of value movement and changes of action probabilities."""
    v0, p0 = before
    result = {}
    for domain, start in (("macro", 0), ("combat", 128)):
        take = np.arange(start, start+128)
        multi = [i for i in take if len(p0[i]) > 1]
        gap = (behavior[0]-v0)[take]
        delta = {k: (v-v0)[take] for k, (v, _) in after.items()}
        probability_change = {k: np.concatenate([p[i]-p0[i] for i in multi]) for k, (_, p) in after.items()}
        out = dict(menus=len(multi), value=distance(delta), policy=distance(probability_change))
        for tag, (_, p) in after.items():
            tv = [float(np.abs(p[i]-p0[i]).sum())*.5 for i in multi]
            tv_control = [float(np.abs(p[i]-after["behavior"][1][i]).sum())*.5 for i in multi]
            out[tag] = dict(rms_change=float(np.mean(delta[tag]**2)**.5),
                            projection_on_actor=float((delta[tag] @ gap)/(gap @ gap)) if gap @ gap else None,
                            mean_tv=float(np.mean(tv)), mean_tv_vs_control=float(np.mean(tv_control)),
                            changed_top=sum(int(p[i].argmax() != p0[i].argmax()) for i in multi))
        result[domain] = out
    return result


def worker(models):
    import torch
    from ppo_learner import adam_optimizer
    from schema13_model import load_weights
    from schema13_torch import Net13

    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("Run the independent CPU PyTorch environment")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    with ZipFile(BytesIO(sys.stdin.buffer.read())) as archive:
        rows, data, probes = read_sample(archive)

    def state(v):
        with np.load(models / f"v{v}.npz", allow_pickle=False) as archive:
            w = load_weights(archive)
        return {k: torch.from_numpy(w[k]) for k in net.state_dict()}

    net = Net13(256, 8, layers=4)
    net.load_state_dict(state(OLDER))
    behavior = probe(net, probes)
    start = state(NEWER)
    net.load_state_dict(start)
    before = probe(net, probes)
    storage, result = gradients(net, rows, data)
    result["critic_gradients"] = grad_stats(storage)
    # Reload both the in-memory weights and the saved Adam state for each arm.
    # Loading a single mutable state_dict once would carry moments across arms.
    optimizer = MAIN/f"opt-{NEWER}.pt"
    raw = optimizer.read_bytes()
    result["optimizer_sha256"] = hashlib.sha256(raw).hexdigest()
    result["cpu_torch"] = str(torch.__version__)
    with np.load(models / f"v{NEWER}.npz", allow_pickle=False) as archive:
        expected_steps = int(archive["ema_steps"])
        result["ema_steps"] = expected_steps
    norms, probes_after = {}, {}
    for tag in VARIANTS:
        net.load_state_dict(start)
        net.zero_grad(set_to_none=True)
        saved = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        if saved["generation"] != NEWER or saved["ema_steps"] != expected_steps:
            raise ValueError("Unexpected Adam state")
        opt = adam_optimizer(net.parameters(), saved["adam"])
        if any(group["lr"] != 5e-5 for group in opt.param_groups):
            raise ValueError("Unexpected learning rate")
        for name, par in net.named_parameters():
            for component in ("common", tag):
                if name in storage[component]:
                    g = storage[component][name]
                    if par.grad is None:
                        par.grad = g.clone()
                    else:
                        par.grad.add_(g)
        norms[tag] = float(torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True))
        opt.step()
        probes_after[tag] = probe(net, probes)
    return dict(result, gradient_norm_before_clip=norms, probe=shifts(before, behavior, probes_after))


def measure(folder, models, python, min_gib):
    from boss_switch import paused_at
    from decision_panel import ready

    if not paused_at(SEED) or min_gib < 5.5 or not ready(folder, min_gib):
        raise ValueError("Use the manual pause and sufficient memory")
    memory = BytesIO()
    with ZipFile(memory, "w") as archive:
        cfg = capture(folder, models, archive, min_gib)
    if not paused_at(SEED) or not ready(folder, min_gib):
        raise RuntimeError("Pause or memory pressure before CPU gradient check")
    command = [str(python), "-B", str(Path(__file__).resolve()), str(models), "--worker"]
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
    env = dict(os.environ, PUBLIC_SCHEMA13_FASTWIRE="0")
    env.pop("PUBLIC_SCHEMA13_INFERENCE", None)
    env.pop("PUBLIC_SCHEMA13_DLL", None)
    run = subprocess.run(command, input=memory.getvalue(), stdout=subprocess.PIPE,
                         creationflags=flags, env=env, check=True)
    return dict(cfg, seed=SEED, sample_rows=BATCH, microbatch=16, code=digest(Path(__file__)),
                **json.loads(run.stdout))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path)
    cli.add_argument("--capture", type=Path)
    cli.add_argument("--python", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--min-gib", type=float, default=6.)
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(worker(args.models), allow_nan=False))
    else:
        if (not args.out or not args.capture or not args.python or args.out.suffix != ".json"
                or args.out.exists() or args.out.resolve().is_relative_to(MAIN.parent)):
            cli.error("Pass the v21292 capture, CPU Python and a new private JSON path")
        result = measure(args.capture, args.models, args.python, args.min_gib)
        encoded = json.dumps(result, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as file:
            file.write(encoded + "\n")
