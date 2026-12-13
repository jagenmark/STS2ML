"""Short synthetic Schema 14 device check. No simulator, sampler or live files.

Run from the repository root under the shared CPU lock. For CPU use
.venv/cpu/Scripts/python.exe -B experiments/silent_online/public_ppo/schema14_device.py --device cpu
Only in a separately released single-GPU window use
.venv/rocm/Scripts/python.exe -B experiments/silent_online/public_ppo/schema14_device.py --device cuda

The measured forward includes collation, successor bootstrap and CPU credit.
The update includes its own prepass. Tiny menus cannot predict rollout speed
or the peak allocation of a full transformer. Peak bytes exclude driver memory.
At width D the reference trunk gathers two FP32 public memories per candidate,
up to 8 * candidates * padded_tokens * D bytes before gradients. For 4,096
candidates, 128 tokens and width 256 those gathers alone total 1 GiB. Measure
long menus separately. Keep the effective batch fixed when reducing micro_rows.
Account for CPU tensorization, device transfers, routing synchronizations,
CPU GAE and the public weight copy before extrapolating update throughput.
"""

import argparse
from functools import partial
import json
from time import perf_counter

import torch

from schema14_heads import PublicPolicy
from schema14_learner import Decision, Learner, Observation
from schema14_model import PublicTrunk
from schema14_tensor import build_vocab, collate_public
from schema14_training import Plan, ScratchTraining
from schema14_value import ValueBranch


def _observation(step, macro):
    kinds = ("take", "skip") if macro else ("play", "potion", "end_turn")
    public = dict(records=[dict(hp=30 - step)], refs={}, macro=macro)
    actions = dict(records=[dict(kind=k) for k in kinds], refs=[(-1, -1)] * len(kinds),
                   bindings=list(kinds))
    return Observation(0, 0, step, public, actions, (step + 1,), (0,))


def probe(device):
    """CPU warm-up, lag-one update on the selected device and portable return to CPU."""
    observations = [_observation(i, i in (0, 2)) for i in range(5)]
    vocab = build_vocab([(o.public, o.actions) for o in observations])

    def factory():
        return Learner(partial(collate_public, vocab=vocab),
                       PublicTrunk(len(vocab), width=16, layers=1, heads=4, ffn=32),
                       PublicPolicy(16), ValueBranch(8, 1, 16))

    plan = Plan(initial_rows=4, effective_rows=4, micro_rows=3)
    run = ScratchTraining(factory, seed=14, manifest="device-probe", plan=plan)
    with torch.no_grad():
        menus, _, _ = run.learner(observations)
        rows = [Decision(obs, i % len(menus[i]), 0,
                         menus[i].log_softmax(0)[i % len(menus[i])].item(), float(i),
                         cut_successor=observations[4] if i == 3 else None)
                for i, obs in enumerate(observations[:4])]
    run.update(rows)
    state = run.checkpoint()
    trial = ScratchTraining.resume(factory, state, manifest=run.manifest, device=device)
    gpu = trial.device.type == "cuda"

    def sync():
        if gpu:
            torch.cuda.synchronize(trial.device)

    def targets(training):
        return training.learner.targets(
            rows, behavior_version=0, batch_size=plan.micro_rows, gamma=plan.gamma,
            combat_lambda=plan.combat_lambda, macro_lambda=plan.macro_lambda)

    expected = targets(run)
    sync()
    if gpu:
        torch.cuda.reset_peak_memory_stats(trial.device)
    start = perf_counter()
    actual = targets(trial)
    sync()
    prepass_seconds = perf_counter() - start
    for key, tensor in vars(actual).items():
        if tensor.requires_grad or tensor.device != trial.device:
            raise RuntimeError("Prepass must produce detached targets on the learner device")
        torch.testing.assert_close(tensor.cpu(), getattr(expected, key), rtol=1e-4, atol=1e-5)
    start = perf_counter()
    metrics = trial.update(rows)
    sync()
    seconds = perf_counter() - start
    snapshot = trial.checkpoint()
    if metrics["optimizer_steps"] != 2 or metrics["policy_lag"] != 1:
        raise RuntimeError("Unexpected update schedule")
    for name in ("actor.trunk.blocks.0.qkv.weight", "critic.continuation_mlp.0.weight"):
        if torch.equal(snapshot["raw"][name], state["raw"][name]):
            raise RuntimeError(f"No update for {name}")
    for name, weight in trial.behavior.items():
        torch.testing.assert_close(weight, state["raw"]["actor." + name], rtol=0, atol=0)
    restored = ScratchTraining.resume(factory, snapshot, manifest=run.manifest)
    roundtrip = restored.checkpoint()
    for key in ("raw", "ema", "optimizer", "rng", "behavior"):
        torch.testing.assert_close(roundtrip[key], snapshot[key], rtol=0, atol=0)
    return dict(device=metrics["device"], optimizer_steps=metrics["optimizer_steps"],
                prepass_seconds=prepass_seconds, update_seconds=seconds,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(trial.device) if gpu else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(probe(args.device)))
