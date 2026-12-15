import os
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
from schema14_practice import damage, reward, enemies, Practice
from schema14_eval import choose
from schema14_env import _LEGACY_SNAPSHOT, _SNAPSHOT
from schema14_practice import RULE


@pytest.mark.parametrize("version", [_LEGACY_SNAPSHOT, _SNAPSHOT])
def test_active_practice_preserves_snapshot_contract(version):
    entry = {"seed": "seed"}
    saved = dict(version=version, seed="seed", digest="final", choices=[["initial", 0]])
    data = dict(rule=RULE, active=entry, queue=[])
    env = SimpleNamespace(frame=SimpleNamespace(actions=["play"]))
    practice = Practice(SimpleNamespace(lane=0, env=env), [])
    dispatched = []

    def start(ticket):
        env._snapshot_version = _SNAPSHOT
        env._digest = "initial"
        practice.active = ticket
        return True

    practice.start = start
    env.step = lambda action: dispatched.append((env._snapshot_version, action))
    env.snapshot = lambda: dict(saved, version=env._snapshot_version)
    assert practice.restore(data, saved)
    assert dispatched == [(version, "play")]
    with pytest.raises(ValueError, match="Invalid lane snapshot"):
        practice.restore(data, dict(saved, version="unsupported"))
    for pair in (["wrong", 0], ["initial", -1], ["initial", True], ["initial", 1]):
        with pytest.raises(ValueError, match="Practice replay diverged"):
            practice.restore(data, dict(saved, choices=[pair]))
    assert len(dispatched) == 1
    with pytest.raises(ValueError, match="Practice boundary diverged"):
        practice.restore(data, dict(saved, digest="wrong"))


def test_rewards():
    assert reward(True, 40, 80, 20, False, 0) == .75
    assert reward(False, 40, 80, 0, False, 0) == -1.5
    assert reward(True, 40, 80, 20, True, 0) == 1.25
    assert reward(False, 40, 80, 0, True, .5) == -1.25
    assert damage({"x":[[100,100]]},{"x":[[100,25],[100,99]],"add":[[100,91]]}) == .75
    assert enemies({"enemies":[dict(id="MONSTER.TEST_SUBJECT", hp=0,max_hp=111)]}) == {
        "MONSTER.TEST_SUBJECT":[[636,525]]}


def test_eval():
    assert choose([0., 1., 1.], "greedy", None) == 1
    assert choose([-1000., 0.], "sampled", np.random.default_rng(42)) == 1
    with pytest.raises(ValueError):
        choose([np.nan], "greedy", None)


@pytest.mark.skipif(not os.environ.get("S14_CHECK_PRACTICE"), reason="Private CPU host only")
def test_host(tmp_path):
    import torch
    from schema14_main import DLL, OUT, guard
    from schema14_collect import Collector, FrozenBehavior, _digest
    from schema14_native import NativeActor
    from schema14_env import Lane
    from schema14_model import PublicTrunk
    from schema14_heads import PublicPolicy
    from schema14_packed import Encoder
    from schema14_shard import encode, decode
    import json
    torch.set_num_threads(1)
    guard()
    train = OUT/"train"
    v = json.loads((train/"latest.json").read_bytes())["version"]
    saved = torch.load(train/f"v{v}.pt", map_location="cpu", weights_only=True)
    spec = saved["contract"]
    vocab = spec["vocab"]
    with torch.device("meta"):
        trunk = PublicTrunk(len(vocab), **spec["shape"])
        policy = PublicPolicy(trunk.width)
    t = saved["training"]
    actor = FrozenBehavior(NativeActor(DLL, trunk, policy, behavior=t["behavior"]),
                           v-1, t["manifest"], _digest(vocab))
    enc = Encoder(vocab)
    with closing(Lane.fast18b(tmp_path, combat_v2=True)) as lane:
        def make(i, queue):
            c = Collector(lane,lane=i,seed=141+i,vocab=vocab,manifest=t["manifest"],
                          private_vocab=spec["private_vocab"],capture_private=True)
            c.practice = Practice(c,queue)
            return c
        pool = []
        fresh = make(8,pool)
        fresh.collect(256, actor, encoder=enc)
        print("pool", len(pool))
        assert pool
        c = make(0,pool)
        rows = c.collect(2,actor,encoder=enc)
        assert c.practice.active
        _, data = decode(encode(rows,c.checkpoint()),0,v-1,t["manifest"])
        other = make(0,[])
        other.restore(data)
        assert other.checkpoint()==data
        guard()
        rows = other.collect(384, actor, encoder=enc)
        print("practice",other.practice.rows,other.practice.rejected,other.episodes[:3])
        assert any(e.get("practice") for e in other.episodes)
        assert all(r.reward == 0 for r in rows[:next(i for i,r in enumerate(rows) if r.terminal)])
