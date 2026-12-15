"""ARCH-11 real public menus through both CPU backends. No game host required."""

from collections import deque
import hashlib
import json
import os
import pickle
from types import SimpleNamespace

import pytest


def archived_menus(monkeypatch):
    from audit_schema13 import ROOT, CACHE_SHA
    import strategy_cases as cases

    combat = ROOT / "pimc-tuning-v16916/inputs.pkl"
    rewards = ROOT / "public-ppo-schema13-v114-main/ema-eval/v21293/macro-states.json"
    if not all(p.exists() for p in (combat, rewards, cases.SOURCE)):
        pytest.skip("Requires the v16916 and v21293 panels and certified command bridge")
    monkeypatch.syspath_prepend(str(cases.SOURCE))
    legal = cases.legal_actions()
    from sts2rl.native import Action

    class Archive(pickle.Unpickler):
        def find_class(self, module, name):
            return {("sts2rl.native", "Action"): Action, ("collections", "deque"): deque,
                    ("schema12_features", "CommandHistory"): SimpleNamespace}[module, name]

    with combat.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CACHE_SHA:
            raise ValueError("Unexpected combat archive")
        stream.seek(0)
        for _ in range(500):
            (state, actions), _ = Archive(stream).load()
            history = state["observed_history"]._commands
            state["observed_history"] = [(kind, item) for kind, item, _ in history]
            yield state, actions
    for item in json.loads(rewards.read_bytes()):
        state = item["state"]
        if state["decision"] == "card_reward" and not state.get("reward_alternatives"):
            yield state, legal(state)


def test_archived_public_path(monkeypatch):
    torch = pytest.importorskip("torch")
    if not os.getenv("S14_TEST_DLL"):
        pytest.skip("Set S14_TEST_DLL to an isolated Schema 14 CPU build")
    from schema14_actions import encode_actions
    from schema14_heads import PublicPolicy
    from schema14_model import PublicTrunk
    from schema14_native import NativeActor
    from schema14_public import encode_public
    from schema14_tensor import build_vocab, collate_public

    examples = []
    for state, actions in archived_menus(monkeypatch):
        public = encode_public(state)
        choices = encode_actions(state, actions, public)
        assert all(a is b for a, b in zip(actions, choices["bindings"], strict=True))
        examples.append((public, choices))
    assert len(examples) == 586
    vocab = build_vocab(examples)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(1411)
        trunk = PublicTrunk(len(vocab)).eval()
        policy = PublicPolicy().eval()
        actor = NativeActor(os.environ["S14_TEST_DLL"], trunk, policy)
        maxima = dict(context=0., candidates=0., logits=0., probability=0.)
        for start in range(0, len(examples), 4):
            batch = collate_public(examples[start:start + 4], vocab)
            actual = {k: torch.from_numpy(v) for k, v in actor.forward(batch).items()}
            ref = trunk(batch)
            owner = batch["owner"]
            ref["logits"] = policy(ref["candidates"], batch["macro"][owner])
            for key, tensor in ref.items():
                torch.testing.assert_close(actual[key], tensor, atol=1e-5, rtol=0)
                maxima[key] = max(maxima[key], (actual[key] - tensor).abs().max().item())
            for i in range(len(batch["macro"])):
                a, b = [m["logits"][owner == i].softmax(0) for m in (actual, ref)]
                assert a.argmax() == b.argmax(), start + i
                torch.testing.assert_close(a, b, atol=2e-5, rtol=0)
                maxima["probability"] = max(maxima["probability"], (a - b).abs().max().item())
        print(len(examples), len(vocab), maxima)


def test_archived_update_resume(monkeypatch, tmp_path):
    """Real menu inputs, synthetic independent outcomes and private records."""
    torch = pytest.importorskip("torch")
    from functools import partial
    from schema14_actions import encode_actions
    from schema14_heads import PublicPolicy
    from schema14_learner import Decision, Learner, Observation
    from schema14_model import PublicTrunk
    from schema14_public import encode_public
    from schema14_tensor import build_vocab, collate_public
    from schema14_training import Plan, ScratchTraining
    from schema14_value import ValueBranch

    observations = []
    counts = {False: 0, True: 0}
    for state, actions in archived_menus(monkeypatch):
        if state["decision"] not in ("card_reward", "combat_play") or len(actions) < 2:
            continue
        macro = state["decision"] == "card_reward"
        if counts[macro] >= 12:
            continue
        public = encode_public(state)
        choices = encode_actions(state, actions, public)
        i = len(observations)
        observations.append(Observation(i, 0, 0, public, choices, (1 + i % 3,), (0,)))
        counts[macro] += 1
        if len(observations) == 24:
            break
    assert counts == {False: 12, True: 12}
    vocab = build_vocab([(o.public, o.actions) for o in observations])

    def factory():
        return Learner(partial(collate_public, vocab=vocab),
                       PublicTrunk(len(vocab), width=32, layers=2, heads=4, ffn=64),
                       PublicPolicy(32), ValueBranch(4, 1, 32))

    manifest = hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest()
    plan = Plan(initial_rows=24, effective_rows=4, micro_rows=1)
    run = ScratchTraining(factory, seed=14, manifest=manifest, plan=plan)
    with torch.no_grad():
        logits, _, _ = run.learner(observations)
        rows = [Decision(obs, 0, run.behavior_version, z.log_softmax(0)[0].item(),
                         float(i % 2), terminal=True)
                for i, (obs, z) in enumerate(zip(observations, logits, strict=True))]
    assert run.update(rows)["optimizer_steps"] == 12
    path = tmp_path / "integration.pt"
    torch.save(run.checkpoint(), path)
    expected = run.update(rows)
    resumed = ScratchTraining.resume(factory, torch.load(path, weights_only=True), manifest=manifest)
    actual = resumed.update(rows)
    assert expected["policy_lag"] == actual["policy_lag"] == 1
    for key in ("raw", "ema", "behavior"):
        torch.testing.assert_close(run.checkpoint()[key], resumed.checkpoint()[key], atol=0, rtol=0)


def test_compiled_public_projection(monkeypatch):
    import numpy as np
    from schema14_actions import encode_actions
    from schema14_packed import Encoder
    from schema14_public import encode_public
    from schema14_vocab import build_public_vocab

    fast = Encoder(build_public_vocab())
    if fast.compiled is None:
        pytest.skip("Requires the optional Schema 14 public projection")
    plain = Encoder(build_public_vocab())
    plain.compiled = None
    for state, actions in archived_menus(monkeypatch):
        public = encode_public(state)
        assert public == fast.compiled.encode_public(state)
        menu = encode_actions(state, actions, public)
        ref, result = plain(public, menu), fast(public, menu)
        for key in ref:
            np.testing.assert_array_equal(result[key], ref[key])
