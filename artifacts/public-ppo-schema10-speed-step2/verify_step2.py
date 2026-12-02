"""Verify live rollout parity on CPU and isolate BF16 learner performance on Helmer."""

import argparse
from concurrent.futures import Future
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest.mock import patch


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RUNTIME = OUT.parent / "public-ppo-schema10-speed-step1/runtime"
FIXTURE = RUNTIME.parent / "profile"
sys.path.insert(0, str(ROOT / "experiments/silent_online/public_ppo"))
os.environ.update(PUBLIC_MODEL_SCHEMA="10", PUBLIC_MODEL_WIDTH="128", PUBLIC_MODEL_HEADS="4",
                  PUBLIC_PATCH_RUNTIME=str(RUNTIME), PUBLIC_TRAIN_SEED="31129",
                  PUBLIC_EVAL_SEEDS="0", PUBLIC_GENERATIONS="4")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def parity(existing=None):
    import numpy as np
    import ppo_timed
    from pipeline_state import ACTORS, HORIZON, boundary_weights
    from ppo_long import latest_boundary

    fields = ("lane", "seed", "episode_step", "action", "command", "digest", "logp", "value", "macro_v",
              "cut", "next_v", "next_macro_v", "combat", "next_combat", "done", "reward", "parts",
              "x", "xo", "a", "ao", "p", "offsets")

    def array_identity(array):
        return array.dtype.str, array.shape, hashlib.sha256(array.tobytes()).hexdigest()

    workspace = nullcontext(existing) if existing else tempfile.TemporaryDirectory(prefix="parity-", dir=OUT)
    with workspace as work:
        work = Path(work)
        evidence = {}
        unpatched_unlink = Path.unlink
        expected_versions = [0, 0, 1, 2]
        for label, mode in (("serial", "serial-lag"), ("overlap", "overlap"), ("restart", "overlap")):
            print(f"{'Checking saved' if existing else 'Starting'} {label}", flush=True)
            train = work / label
            capture = work / (label + "-shards")
            def preserve_shard(path, *args, **kwargs):
                if path.parent == train and path.match("g*-actor*.npz"):
                    shutil.copyfile(path, capture / path.name)
                return unpatched_unlink(path, *args, **kwargs)

            if not existing:
                capture.mkdir()
                with patch.object(Path, "unlink", preserve_shard):
                    options = dict(rollout_mode=mode, checkpoint_every=2, learner_device="cpu", bf16=False)
                    if label == "restart":
                        stop_file = work / "STOP"

                        def soft_stop():
                            if (train / "g001-actor11.npz").exists():
                                stop_file.touch()
                            return stop_file.exists()

                        ppo_timed.run(train, boundary_stop=soft_stop, **options)
                        assert latest_boundary(train) == 2
                        assert not (train / "g002-actor00.npz").exists()
                        ppo_timed.run(train, resume=2, **options)
                    else:
                        ppo_timed.run(train, **options)
            by_rollout = {}
            for record in sorted(train.glob("metrics-*.jsonl")):
                for line in record.read_text().splitlines():
                    row = json.loads(line)
                    assert row["rollout_id"] not in by_rollout
                    by_rollout[row["rollout_id"]] = row
            assert list(by_rollout) == list(range(4))
            assert [row["behavior_version"] for row in by_rollout.values()] == expected_versions
            assert sum(row["unique"] for row in by_rollout.values()) == 12_288
            assert all(row.get("behavior_logp_max_error", 0) < 1e-4 for row in by_rollout.values())
            positions = set()
            shard_signatures = []
            for version, behavior in enumerate(expected_versions):
                for actor in range(ACTORS):
                    with np.load(capture / f"g{version:03d}-actor{actor:02d}.npz") as shard:
                        assert (shard["rollout_id"], shard["behavior_version"], shard["actor_id"]) == (
                            version, behavior, actor,
                        )
                        assert shard["behavior_sha"] == by_rollout[version]["behavior_sha"]
                        assert len(shard["action"]) == 2 * HORIZON
                        for decision in zip(shard["lane"], shard["seed"], shard["episode_step"], strict=True):
                            assert decision not in positions
                            positions.add(decision)
                        shard_signatures.append({field: array_identity(shard[field]) for field in fields})
            intersection = [max(0.0, min(by_rollout[t]["barrier"], by_rollout[t - 1]["learner_end"])
                                - max(by_rollout[t]["dispatch"], by_rollout[t - 1]["learner_start"]))
                            for t in range(1, 4)]
            if label == "overlap":
                assert all(seconds > 0 for seconds in intersection)
            elif label == "restart":
                assert intersection[0] > 0 and intersection[1] == 0 and intersection[2] > 0
            else:
                assert not any(intersection)
            evidence[label] = dict(
                decisions=len(positions), behavior_versions=expected_versions, overlap_seconds=intersection,
                behavior_logp_max_error=max(row.get("behavior_logp_max_error", 0) for row in by_rollout.values()),
                minibatch_order_sha256=[row["minibatch_order_sha256"] for row in by_rollout.values()],
                weights=[row["sha"] for row in by_rollout.values()],
            )
            for boundary in (2, 4):
                marker = json.loads((train / f"boundary-{boundary}.json").read_text())
                evidence[label][f"boundary_{boundary}_pins"] = boundary_weights(train, marker, boundary)
            if label == "serial":
                expected_shards = shard_signatures
            else:
                for index, (expected, actual) in enumerate(zip(expected_shards, shard_signatures, strict=True)):
                    for field in fields:
                        assert expected[field] == actual[field], (label, index, field)
                for field in ("minibatch_order_sha256", "weights", "boundary_2_pins", "boundary_4_pins"):
                    assert evidence["serial"][field] == evidence[label][field], (label, field)

        # Use the same installed torch on CPU for raw tensors, EMA and both Adam snapshots.
        import subprocess

        subprocess.run([str(ROOT / ".venv/rocm/Scripts/python.exe"), __file__, "tensors", str(work)],
                       check=True)
        evidence["equal_shard_fields"] = fields
        evidence["equal_checkpoints"] = {"raw_and_ema": [0, 1, 2, 3, 4], "adam": [2, 4]}
        write(OUT / "parity.json", evidence)
        print("Verified 12,288 ordered decisions, minibatch orders, raw weights, EMA and Adam", flush=True)


def compare_tensors(work):
    import numpy as np
    import torch

    def equal(left, right):
        if isinstance(left, torch.Tensor):
            left, right = left.numpy(), right.numpy()
        if isinstance(left, np.ndarray):
            assert (left.dtype, left.shape, left.tobytes()) == (right.dtype, right.shape, right.tobytes())
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key, value in left.items():
                equal(value, right[key])
        elif isinstance(left, (tuple, list)):
            for a, b in zip(left, right, strict=True):
                equal(a, b)
        else:
            assert left == right

    for label in ("overlap", "restart"):
        for generation in range(5):
            file = f"v{generation:03d}.npz"
            with np.load(work / "serial" / file) as reference, np.load(work / label / file) as actual:
                equal(dict(reference), dict(actual))
        for generation in (2, 4):
            file = f"opt-{generation}.pt"
            reference = torch.load(work / "serial" / file, map_location="cpu", weights_only=False)
            actual = torch.load(work / label / file, map_location="cpu", weights_only=False)
            equal(reference, actual)


def precision():
    import numpy as np
    import torch
    from ppo_learner import update
    from pipeline_state import ACTORS, EpisodeSteps
    from schema10_torch import EMA
    from service import Net, load

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = torch.cuda.get_device_name()
    assert "9070 XT" in gpu and torch.version.hip and torch.cuda.is_bf16_supported()
    with np.load(FIXTURE / "train/v1755.npz") as archive:
        weights = dict(archive)
    shards = {}
    for actor in range(ACTORS):
        with np.load(FIXTURE / f"shards/g1755-actor{actor:02d}.npz") as archive:
            shards[actor] = dict(archive)

    def one(bf16, *, capture=False):
        state = torch.load(FIXTURE / "train/opt-1755.pt", map_location="cpu", weights_only=False)
        net = Net().cuda()
        load(net, weights)
        opt = torch.optim.Adam(net.parameters(), lr=1e-4, eps=1e-5)
        opt.load_state_dict(state["adam"])
        ema = EMA(net, weights)
        rng = np.random.default_rng()
        rng.bit_generator.state = state["numpy"]
        futures = {actor: Future() for actor in shards}
        for actor, future in futures.items():
            future.set_result(shards[actor])
        seen = EpisodeSteps.restore(state)
        gradients = []
        clip = torch.nn.utils.clip_grad_norm_

        def capture_gradient(parameters, *args, **kwargs):
            parameters = list(parameters)
            assert all(p.dtype == p.grad.dtype == torch.float32 for p in parameters)
            gradients.append(torch.cat([p.grad.detach().flatten() for p in parameters]).cpu().numpy())
            return clip(parameters, *args, **kwargs)

        sdpa = torch.nn.functional.scaled_dot_product_attention

        def check_sdpa(q, k, v, **kwargs):
            assert q.dtype == k.dtype == v.dtype == torch.float32
            assert not torch.is_autocast_enabled("cuda")
            return sdpa(q, k, v, **kwargs)

        with (
            patch.object(torch.nn.utils, "clip_grad_norm_", capture_gradient if capture else clip),
            patch.object(torch.nn.functional, "scaled_dot_product_attention", check_sdpa if capture else sdpa),
        ):
            torch.cuda.synchronize()
            start = time.perf_counter()
            metrics = update(futures, 1755, net, opt, seen, rng, ema=ema, diagnostics=False, bf16=bf16)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        params = torch.cat([p.detach().flatten() for p in net.parameters()]).cpu().numpy()
        initial = np.concatenate([weights[name].ravel() for name, _ in net.named_parameters()])
        assert all(t.dtype == torch.float32 for t in ema.shadow.values())
        assert all(t.dtype == torch.float32 for state in opt.state.values() for t in state.values())
        return dict(seconds=seconds, loss_mean=metrics["loss_mean"], grad_max=metrics["gradient_norm_max"],
                    order=metrics["minibatch_order_sha256"]), params, params - initial, gradients

    def compare(ref, test):
        ref, test = np.asarray(ref, dtype=np.float64).ravel(), np.asarray(test, dtype=np.float64).ravel()
        delta = test - ref
        return dict(max_abs=float(np.max(np.abs(delta))), relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(ref)),
                    cosine=float(ref @ test / (np.linalg.norm(ref) * np.linalg.norm(test))))

    for mixed in (False, True):
        one(mixed)  # Warm each kernel path before measuring.
    timings = {"fp32": [], "bf16": []}
    for mixed in (False, True, True, False, False, True, True, False):
        result, *_ = one(mixed)
        timings["bf16" if mixed else "fp32"].append(result)
    fp32, raw_fp32, update_fp32, grads_fp32 = one(False, capture=True)
    bf16, raw_bf16, update_bf16, grads_bf16 = one(True, capture=True)
    assert fp32["order"] == bf16["order"] and len(grads_fp32) == len(grads_bf16) == 24
    write(OUT / "precision.json", dict(
        gpu=gpu, torch=torch.__version__, hip=torch.version.hip, decisions=3072, steps=24,
        timings=timings, fp32_loss=fp32["loss_mean"], bf16_loss=bf16["loss_mean"],
        max_grad_norm_fp32=fp32["grad_max"], max_grad_norm_bf16=bf16["grad_max"],
        first_gradient=compare(grads_fp32[0], grads_bf16[0]),
        all_gradients=compare(grads_fp32, grads_bf16),
        raw_weights=compare(raw_fp32, raw_bf16), weight_update=compare(update_fp32, update_bf16),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["parity", "precision", "tensors"])
    parser.add_argument("work", nargs="?", type=Path)
    args = parser.parse_args()
    if args.check == "tensors":
        compare_tensors(args.work)
    elif args.check == "parity":
        parity(args.work)
    else:
        precision()
