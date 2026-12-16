"""Private REG-07 repeated-rollout stress test. CPU only, no game hosts."""
from concurrent.futures import Future
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
BASE = ART / "schema13-pilots/feedback-v18560"
BATCH = BASE / "update-18583-c"
LOCK = ART / "refresh-offline-cpu.lock"
RECEIPT = "514ea86c9d04f43e38d5a396d97ac4568234f40f57417d5ffc41c7fba12de4f0"
WIDTH = 64
ARMS = {"control": (1, .00005), "ga2": (2, .00010), "ga4-2": (4, .00010),
        "ga4-3": (4, .00015), "ga4-4": (4, .00020), "ga4-3-beta": (4, .00015)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wait_ready(start=False):
    import psutil
    from decision_panel import memory_pressure
    deadline = time.monotonic() + 300
    while True:
        if (ART / "public-ppo-schema13-v114-main/STOP").exists():
            raise RuntimeError("Training stop in effect")
        busy = (memory_pressure(5.5 if start else 4.5) or shutil.disk_usage(ART).free < 13.75 * 2**30
                or (ART / "batch-walltime-ab/gpu-reserved.json").exists()
                or (ROOT / "perf04-runs/main01.lock").exists())
        if not busy:
            for proc in psutil.process_iter(["name", "cmdline"]):
                if (proc.info["name"] or "").lower().startswith(("python", "py.exe")):
                    command = " ".join(proc.info["cmdline"] or []).lower()
                    if any(s in command for s in ("eval", "pimc", "benchmark")):
                        busy = True
                        break
        if not busy:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("Release the CPU slot after prolonged deferral")
        print("Deferring for resources or evaluation", flush=True)
        time.sleep(20)


@contextmanager
def exclusive(path=LOCK):
    owner = f"REG-07 local {os.getpid()}"
    while True:
        try:
            stream = path.open("x")
            break
        except FileExistsError:
            time.sleep(10)
    try:
        with stream:
            stream.write(owner)
        yield
    finally:
        if path.read_text() == owner:
            path.unlink()


def configure():
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    for k in list(os.environ):
        if k.startswith("PUBLIC_"):
            del os.environ[k]
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      PUBLIC_MODEL_SCHEMA="13", PUBLIC_ACTOR_LANES="4", PUBLIC_HORIZON="1024",
                      PUBLIC_MINIBATCH="1024", PUBLIC_GAMMA="1.0", PUBLIC_ACT_LIST="seeded",
                      PUBLIC_PATCH_RUNTIME=str(ART / "public-ppo-schema13-v114-fast18b"))
    sys.path.insert(0, str(ROOT / "experiments/silent_online/public_ppo"))


def inputs():
    import numpy as np
    import torch
    import critic_update as study
    from ppo_timed import read_rollout_shard
    from ppo_learner import prepare, adam_optimizer
    from pipeline_state import EpisodeSteps, Rollout
    from schema10_credit import standardize
    from schema10_torch import EMA
    from schema13_model import load_weights
    from schema13_torch import Net13

    receipt = BATCH / "control.json"
    if digest(receipt) != RECEIPT:
        raise ValueError("Changed original control")
    original = json.loads(receipt.read_bytes())
    weights, adam = [BASE / "checkpoints" / name for name in ("v18583.npz", "opt-18583.pt")]
    manifest = BATCH / "manifest.json"
    cfg = json.loads(manifest.read_bytes())
    if (digest(manifest) != original["manifest"] or digest(weights) != cfg["checkpoint"]
            or digest(adam) != cfg["adam"] or len(original["shards"]) != 6):
        raise ValueError("Changed rollout or optimizer inputs")
    shards = {}
    for i, sha in enumerate(original["shards"]):
        wait_ready()
        path = BATCH / f"g000-actor{i:02d}.npz"
        if digest(path) != sha:
            raise ValueError("Changed shard")
        shards[i] = Future()
        shards[i].set_result(read_rollout_shard(path, compact=True))
    rows, data, adv, _ = prepare(shards, 0, EpisodeSteps(), diagnostics=False,
                                 rollout=Rollout(0, 0, cfg["checkpoint"]))
    if len(rows) != study.N or not np.all(data["origin"] == "fresh"):
        raise ValueError("Unexpected decisions")
    data.pop("fight_aux", None)
    net = Net13(256, 8, layers=4)
    with np.load(weights) as archive:
        raw = load_weights(archive)
        net.load_state_dict({k: torch.from_numpy(raw[k]) for k in net.state_dict()})
        ema = EMA(net, archive)
    saved = torch.load(adam, map_location="cpu", weights_only=True)
    opt = adam_optimizer(net.parameters(), saved["adam"])
    if (saved["generation"] != 18583 or saved["ema_steps"] != ema.steps
            or any(g["lr"] != .00005 or g["betas"] != (.9, .999) for g in opt.param_groups)):
        raise ValueError("Unexpected Adam settings")
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["numpy"]
    warm = np.stack([rng.permutation(len(rows)) for _ in range(2)]).reshape(48, 1024)
    order = study.verify_order(np.random.default_rng([121221, 8041]).bit_generator.state,
                               dict(original["metrics"], minibatch=1024))
    fields = dict(old=data["logp"], advantage=standardize(adv, data["combat"]),
                  **{k: data[k] for k in ("action", "combat", "aux_target", "aux_mask")})
    return (net, opt, ema), rows, data, fields, warm, order


def probes():
    import numpy as np
    from critic_stability import macro_archive
    from check_policy_options import frozen
    from audit_schema13 import encode
    macro, _, sha = macro_archive(18583)
    combat = [encode(s, a) for s, a in frozen() if s["decision"] == "combat_play"]
    old = json.loads((ART / "schema13-pilots/run-trend-v205xx/critic-65-a/manifest.json").read_bytes())
    rows = [r[i] for r in (macro, combat) for i in np.linspace(0, len(r)-1, 128, dtype=int)]
    if (len(macro) != 256 or len(combat) != 380 or old["macro"] != sha
            or [len(r[1]) for r in rows] != old["lengths"]
            or [bool(r[0][0]) for r in rows] != old["domains"]):
        raise ValueError("Historical probes changed")
    return rows


def predict(net, rows):
    import torch
    import critic_step as step
    with torch.no_grad():
        values, policies = [], []
        for _, x in step.batches(rows, width=WIDTH):
            logits, active, macro = net(*x, all_values=True)
            values.append(torch.stack([active, macro], 1))
            policies.extend(q[ok].numpy() for q, ok in zip(logits.softmax(-1), x[13], strict=True))
        return torch.cat(values).double().numpy(), policies


def refresh(net, rows, data, fields):
    import numpy as np
    import critic_local
    import critic_step as step
    ix = critic_local.anchors(data, "local")
    scores, _ = predict(net, [rows[i] for i in ix])
    fields["local_target"], fields["local_continuation"] = critic_local.labels(
        data, "local", scores, np.empty((0, 2)), 1., .95)
    return dict(anchors=len(ix), successors=0, hashes={k: step.tensor_hash(v) for k, v in fields.items()})


def fit(state, rows, fields, order, arm, *, reference=False):
    import critic_update as study
    from reg07_lr_step import train_group
    net, opt, ema = state
    factor, lr = ARMS[arm]
    ema.decay = .999 ** factor
    for group in opt.param_groups:
        group["lr"] = lr
        if arm == "ga4-3-beta":
            group["betas"] = tuple(b**factor for b in group["betas"])
    stats = []
    for i in range(0, len(order), factor):
        wait_ready()
        if reference:
            ix = order[i]
            item = study.train_minibatch({"local": (net, opt)}, [rows[j] for j in ix],
                                         {k: v[ix] for k, v in fields.items()}, width=WIDTH)["local"]
        else:
            item = train_group(net, opt, rows, fields, order[i:i+factor], width=WIDTH,
                               tag="local", packed=False)
        stats.append(item)
        ema.update()
        if (i+factor) % 12 == 0:
            print(time.strftime("%H:%M:%S"), arm, i+factor, flush=True)
    return stats


def fingerprint(state):
    import torch
    net, opt, ema = state
    if tuple(net.parameters()) != ema._parameters:
        raise ValueError("Mismatched EMA")
    def hash_tensors(values):
        h = hashlib.sha256()
        for v in values:
            if not torch.isfinite(v).all():
                raise ValueError("Invalid parameters")
            h.update(v.detach().numpy().tobytes())
        return h.hexdigest()
    if [id(p) for g in opt.param_groups for p in g["params"]] != list(map(id, net.parameters())):
        raise ValueError("Mismatched optimizer")
    return dict(raw=hash_tensors(net.parameters()), ema=hash_tensors(ema.shadow.values()),
                adam=hash_tensors(t for p in net.parameters() for t in opt.state[p].values()),
                steps=ema.steps)


def run(primary):
    import torch
    import critic_step as step
    from reg07_local_report import measure, decide
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("CPU only")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(21618)
    state, rows, data, fields, warm, order = inputs()
    panel = probes()
    actor = predict(state[0], panel)
    info = dict(receipt=RECEIPT, torch=str(torch.__version__), initial=fingerprint(state),
                warm_order=step.tensor_hash(warm.astype("<i4")), order=step.tensor_hash(order.astype("<i4")),
                warm=refresh(state[0], rows, data, fields))
    print("Common displacement", info, flush=True)
    fit(state, rows, fields, warm, "control")
    start = predict(state[0], panel)
    info.update(start=fingerprint(state), measured=refresh(state[0], rows, data, fields))
    results = {}
    for name in ("reference", *ARMS):
        if name == "ga4-3-beta":
            # Keep the independent control receipt even if the optional arm is interrupted.
            with primary.open("x") as stream:
                json.dump(dict(info=info, results=results, decision=decide(results)),
                          stream, allow_nan=False, indent=2)
        arm = "control" if name == "reference" else name
        trial = copy.deepcopy(state)
        if fingerprint(trial) != info["start"]:
            raise ValueError("Mismatched copy")
        print("Starting", name, flush=True)
        stats = fit(trial, rows, fields, order, arm, reference=name == "reference")
        end = fingerprint(trial)
        if name == "reference":
            expected, ref = end, stats
            continue
        if name == "control":
            error = max(abs(a[k]-b[k]) for a, b in zip(ref, stats, strict=True) for k in ("loss", "norm"))
            if error > 1e-5 or expected != end:
                raise ValueError("1x failed independent reproduction")
            info.update(reference=expected, max_error=error)
        net, opt, ema = trial
        results[arm] = dict(factor=ARMS[arm][0], lr=opt.param_groups[0]["lr"], steps=len(stats),
                            betas=opt.param_groups[0]["betas"], decay=ema.decay, end=end,
                            max_norm=max(x["norm"] for x in stats), clips=sum(x["norm"] > .5 for x in stats),
                            **measure(actor, start, predict(net, panel)))
        print(json.dumps(results[arm], allow_nan=False), flush=True)
    return dict(info=info, results=results, decision=decide(results))


if __name__ == "__main__":
    if sys.argv[1:] != ["--run"]:
        raise SystemExit("Pass --run in the CPU environment")
    configure()
    out = ART / "reg07-local-18583.json"
    primary = ART / "reg07-local-18583-primary.json"
    with exclusive():
        for path in (out, primary):
            if path.exists():
                raise FileExistsError(path)
        wait_ready(start=True)
        result = json.dumps(run(primary), allow_nan=False, indent=2)
        with out.open("x") as stream:
            stream.write(result + "\n")
