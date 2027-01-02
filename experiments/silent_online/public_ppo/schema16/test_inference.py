"""Bounded CPU parity. Load an existing matching binary or skip. Never build one."""

from dataclasses import replace
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import inference, model
from .base import manifest
from .observation import ACTION_INDEX, Frame, Lane
from .test_inventory import removals
from .test_model import assert_policy, records


@pytest.mark.parametrize("bf16", (False, True))
def test_abi_bytes_only_when_zero(bf16):
    decisions = records()
    with torch.random.fork_rng(devices=[]):
        old = model.reference.Actor((4, 256, 768), bf16=bf16)
        actor = model.lift(model.Actor((4, 256, 768), bf16=bf16), old.state_dict())
        blob = inference.export_zero(actor)
        assert blob == inference.export.export_actor(old, bf16=bf16)
        restored = inference.export.load_actor(blob)
        assert restored.query.bf16 == bf16
        frozen = inference.Frozen(actor)
        before = frozen.predict(decisions)
        with torch.no_grad():
            actor.s16.context.fill_(0.01)
        with pytest.raises(ValueError, match="cannot encode"):
            inference.export_zero(actor)
        assert np.array_equal(before.logits, frozen.predict(decisions).logits)
        with torch.no_grad():
            actor.s16.action[0, 0] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            inference.Frozen(actor)


def test_native_actor_when_available_both_domains_and_packed_fallback():
    if not inference.native_actor.DLL.is_file():
        pytest.skip("No matching ABI 1 library")
    old = model.reference.Actor((4, 256, 768), bf16=True)
    actor = model.lift(model.Actor((4, 256, 768), bf16=True), old.state_dict())
    decisions = records()
    native = inference.native_actor.NativeActor(inference.export.export_actor(old, bf16=True))
    original = native.predict([d.base for d in decisions])
    zero = inference.Frozen(actor, native=True).predict(decisions)
    for name in ("logits", "probabilities", "legal"):
        np.testing.assert_array_equal(getattr(original, name), getattr(zero, name))
    with torch.no_grad():
        actor.s16.action[ACTION_INDEX["path.forced_elite"], -1] = 15
        actor.s16.context[:, 0] = 0.125
    hybrid = inference.Frozen(actor, native=True).predict(decisions)
    macro = [d for d in decisions if d.macro]
    packed = inference.Frozen(actor).predict(macro)
    combat = [d.base for d in decisions if not d.macro]
    expected = native.predict(combat)
    np.testing.assert_array_equal(hybrid.legal, original.legal)
    for dest, d in enumerate(decisions):
        src, result = (macro.index(d), packed) if d.macro else (combat.index(d.base), expected)
        for key in ("logits", "probabilities"):
            np.testing.assert_array_equal(
                getattr(hybrid, key)[dest, hybrid.legal[dest]],
                getattr(result, key)[src, result.legal[src]],
            )


@pytest.fixture(scope="module")
def existing_extension():
    cache = manifest.HERE / "__pycache__"
    lib = cache / f"_s15-{sys.implementation.cache_tag}-{manifest.execution_fingerprint()[:20]}.pyd"
    if not lib.is_file():
        pytest.skip("No matching cached S15 extension")
    spec = importlib.util.spec_from_file_location("_s15", lib)
    existing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(existing)
    return existing


def test_real_forest_identity_reordering_and_duplicate_score_source(
    monkeypatch, existing_extension
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent))
    if "." in __package__:
        from ..schema15 import packed_forest
    else:
        from schema15 import packed_forest

    monkeypatch.setattr(packed_forest, "kernels", lambda: existing_extension)
    strike = dict(id="CARD.STRIKE_SILENT")
    removal = Lane().observe(Frame(removals([strike, strike]), bias=(0.125, -0.125)))
    other = Lane().observe(Frame(removals([strike, strike]), bias=(0.125, -0.125)))
    decisions = (removal, other, *records())
    baseline = packed_forest.PublicForest(d.base for d in decisions)
    with pytest.raises(ValueError, match="owners"):
        model.Forest(baseline, (other, removal, *decisions[2:]))
    forest = model.Forest(baseline, decisions)
    with pytest.raises(ValueError):
        forest.slice([-1])
    indices = [4, 0, 2, 0, 3, 5]
    b = baseline.slice(indices)
    extended = forest.slice(indices)
    assert torch.equal(extended.public.score_source, b.public.score_source)
    assert len(set(b.public.score_source.tolist())) < len(b.public.score_source)
    old = model.packed.PackedSchema15Model(bf16=True)
    new = model.lift(model.PackedModel(bf16=True), old.state_dict())
    with torch.no_grad():
        policy, values = old(b)
        updated, critic = new(extended)
        assert_policy(policy, updated)
        assert all(torch.equal(x, y) for x, y in zip(critic, values, strict=True))
        assert torch.equal(extended.public.legal, b.public.legal)
    # A true reused pair can have distinct outcome columns.
    feature = "shop.spend"
    adapted = replace(removal, actions=({feature: 0}, {feature: 10}))
    changed = model.Forest(baseline, (adapted, *decisions[1:])).slice(indices)
    with torch.no_grad():
        new.actor.s16.action[ACTION_INDEX[feature], -1] = 12
        out = new.policy(changed.public)
    for i in (1, 3):
        assert out.logits[i, 0] == policy.logits[i, 0]
        assert out.logits[i, 1] > policy.logits[i, 1]


def test_frozen_offline_decisions_choose_bound_command_and_separate_rule():
    strike = dict(id="CARD.STRIKE_SILENT")
    frame = Frame(removals([strike, strike, dict(id="CARD.POUNCE")]), bias=(0, 0, 0.5))
    decision = Lane().observe(frame)
    actor = model.Actor()
    with torch.no_grad():
        for layer in actor.macro.parameters():
            layer.zero_()
    policy = inference.Frozen(actor)
    (original,) = policy.choose([frame], [decision])
    (grouped,) = policy.choose([frame], [decision], grouped=True)
    assert original.index == 2 and grouped.index == 0
    assert grouped.command is decision.base.bindings[0]
    assert original.receipt is None and grouped.receipt.baseline == original.index
    assert original.logits == grouped.logits
    with pytest.raises(ValueError, match="explicit boolean"):
        policy.choose([frame], [decision], grouped="false")


def test_native_output_cannot_omit_the_last_legal_action_or_return_an_invalid_distribution():
    decision = records()[0]
    frozen = inference.Frozen(model.Actor())
    width = len(decision.base.menu)
    assert width > 1
    for count, message in [(width - 1, "legal menu"), (width, "normalized")]:
        malformed = inference.native_actor.Result(
            np.ones((1, count)), np.ones((1, count)), np.ones((1, count), dtype=bool)
        )
        frozen._native = SimpleNamespace(predict=lambda _: malformed)
        with pytest.raises(ValueError, match=message):
            frozen.predict([decision])


@pytest.mark.parametrize("route_odds", (False, True))
def test_cached_public_projections_keep_map_deck_and_grouping_parity(
    monkeypatch, existing_extension, route_odds
):
    from . import greedy, offline
    from .observation import commands
    from .test_inventory import merchant
    from .test_deck import macro_states
    from .test_travel import frame

    if "." in __package__:
        from ..schema15 import accelerated
        from ..schema15.route_odds import RouteRows
    else:
        from schema15 import accelerated
        from schema15.route_odds import RouteRows
    monkeypatch.setattr(accelerated, "kernels", lambda: existing_extension)
    if route_odds and not hasattr(existing_extension, "route_odds"):
        pytest.skip("No cached route odds kernel")
    cache = (RouteRows if route_odds else accelerated.FastRows)(existing_extension.fast_encode)
    a = dict(id="CARD.STRIKE_SILENT")
    b = dict(id="CARD.INJURY")
    adroit = dict(a, enchantment_state=dict(id="ENCHANTMENT.ADROIT", amount=3))
    for state in (
        *macro_states(),
        frame(deck=[a]),
        merchant("BING_BONG", "LUCKY_FYSH"),
        frame(deck=[adroit]),
        removals([a, a, b], [b, a, a]),
        removals([a, b, a], [b, a, a]),
        frame(deck=[a]),
    ):
        item = Frame(state, commands(state))
        slow = Lane.new_game().observe(item)
        fast = Lane.new_game().observe(item, cache=cache)
        assert slow.base == fast.base
        assert slow.actions == fast.actions and slow.context == fast.context
        assert offline.fingerprint(slow) == offline.fingerprint(fast)
        assert greedy.removal_groups(state, slow.base) == greedy.removal_groups(state, fast.base)
