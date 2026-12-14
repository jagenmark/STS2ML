"""Offline, non-destructive Schema 14 combat host migration. Never publishes main."""
import argparse
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import torch

from schema14_collect import Collector
from schema14_env import Lane, _Fast18b, _COMBAT_RUNTIME, _COMBAT_SHA, _HOST_SHA
from schema14_main import MANIFEST, OUT, DLL, guard
from schema14_pipeline import Pipeline, Plan
from schema14_private import build_private_vocab
from schema14_training import _vocab_digest
from schema14_vocab import build_public_vocab, public_vocab_manifest


def verify_pair(old, new):
    """Whitelist the exact additive changes, preserving every historical index."""
    state = deepcopy(new.state)
    allowed = []
    if state["decision"] == "combat_play":
        for potion in state["player"].get("potions") or ():
            if potion.get("can_discard") is True:
                allowed.append(potion["index"])
                del potion["can_discard"]
    for board in (state, state.get("combat_state") or {}):
        if not board.get("enemies"):
            continue
        kept = []
        for enemy in board["enemies"]:
            if (enemy["id"] in ("MONSTER.EYE_WITH_TEETH", "MONSTER.PARAFRIGHT")
                    and enemy.get("is_reviving") and not enemy["targetable"]
                    and enemy["hp"] == 0 and enemy["index"] < 0
                    and enemy["intents"] == [{"type": "Heal"}]):
                continue
            kept.append(enemy)
        board["enemies"] = kept
    if (replace(new, state=state, actions=new.actions[:len(old.actions)]) != old
            or [a.command() for a in new.actions[len(old.actions):]] != [
                dict(cmd="action", action="discard_potion", args=dict(potion_index=i)) for i in allowed]):
        raise ValueError(f"Unreviewed transition difference at step {old.steps}")


class Mirror(Lane):
    def __init__(self, folder, candidate):
        super().__init__(_Fast18b(folder))
        self.candidate = candidate

    def reset(self, seed):
        before = super().reset(seed)
        verify_pair(before, self.candidate.reset(seed))
        return before

    def step(self, action):
        index = self.frame.actions.index(action)
        before = super().step(action)
        after = self.candidate.step(self.candidate.frame.actions[index])
        verify_pair(before, after)
        if before.steps % 64 == 0:
            guard()
        return before


def migrate(source, destination):
    guard()
    if destination.exists() or OUT.resolve() in destination.resolve().parents:
        raise ValueError("Require a new private destination outside main")
    vocab = build_public_vocab()
    private = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    kwargs = dict(dll=DLL, vocab=vocab, seed=141, capture_private=True, private_vocab=private,
                  plan=Plan(micro_rows=256, half_life=10_000_000), remote=True, device="cpu")
    runtime = dict(host=_COMBAT_SHA, public=public_vocab_manifest())
    baseline = Pipeline(24, runtime_id=dict(runtime, host=_HOST_SHA), resume=source, **kwargs)
    if baseline.manifest != MANIFEST or any(baseline.run.queues.values()):
        raise ValueError("Expected standard main with no queued updates")
    contract = dict(baseline.contract, runtime=runtime)
    new_id = hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
    data = baseline.run.checkpoint()
    del baseline
    data.update(manifest=new_id, vocab_digest=_vocab_digest(new_id, vocab))
    steps = 0

    def collector(env, i, identity):
        return Collector(env, lane=i, seed=141+i, vocab=vocab, private_vocab=private,
                         manifest=identity, capture_private=True)

    with tempfile.TemporaryDirectory() as folder, closing(Lane.fast18b(folder, combat_v2=True)) as candidate:
        with closing(Mirror(folder, candidate)) as original:
            for i, stream in data["streams"].items():
                guard()
                old = collector(original, i, MANIFEST)
                old.restore(stream)
                updated = collector(candidate, i, new_id)
                updated._trajectory, updated._step = old._trajectory, old._step
                updated._last_version, updated._record = old._last_version, old._record
                updated._rng.bit_generator.state = old._rng.bit_generator.state
                updated._frame = candidate.frame if old._frame is not None else None
                data["streams"][i] = updated.checkpoint()
                steps += old._step
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            probe = Path(tmp) / "probe.pt"
            torch.save(dict(contract=contract, training=data), probe)
            del data
            restored = Pipeline(24, runtime_id=runtime, resume=probe, **kwargs)
            for i, stream in restored.run.streams.items():
                guard()
                check = collector(candidate, i, new_id)
                check.restore(stream)
                if check.checkpoint() != stream:
                    raise ValueError(f"Failed stream round trip {i}")
            guard()
            restored.save(destination)
            print(json.dumps(dict(version=restored.run.version, lanes=24, steps=steps, manifest=new_id)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    migrate(args.source, args.destination)
