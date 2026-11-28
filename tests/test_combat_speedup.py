from dataclasses import fields, make_dataclass, replace
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from types import ModuleType

import pytest

from sts2rl.combat_search_v2 import _feature_kernels, _kernels, _state_kernels, draw_pimc, features, transitions
from sts2rl.combat_search_v2 import artifact, end_turn, planner
from sts2rl.combat_search_v2.state import END_TURN, State, project, root_move
from sts2rl.native import NativeSession, legal_actions
from test_combat_search_v2_native import Oracle

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "artifacts/a10-conversion-20261121/runtime/src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll"
FROZEN = "e2347aaa2191e60d94be438d3a0f7d5c4b78c2a3"


@pytest.mark.parametrize("kernels", [_state_kernels, _kernels._state])
def test_positional_copies_cover_every_state_field(kernels):
    names = [field.name for field in fields(State)]
    original = State(*(object() for _ in names))
    assert kernels.with_queue(original, queue=()) == replace(original, queue=())
    assert kernels.with_state(original) == replace(original)
    alternate = make_dataclass("Alternate", [("queue", object), ("hp", int), ("extra", str)])
    inherited = alternate((), 12, "extra")
    assert kernels.with_state(inherited, hp=9) == replace(inherited, hp=9)
    assert kernels.with_queue(inherited, queue=("event",)) == replace(inherited, queue=("event",))
    changes = dict.fromkeys(("hp", "block", "energy", "max_energy", "round", "powers", "enemies", "hand",
                             "draw", "discard", "exhaust", "play", "relics", "prompt", "boundary", "outcome",
                             "additional_public_energy", "sloth_plays", "attacks_this_turn"))
    assert kernels.with_state(original, **changes) == replace(original, **changes)
    for name in changes:
        assert kernels.with_state(original, **{name: None}) == replace(original, **{name: None})


def frozen_features():
    result = subprocess.run(["git", "show", f"{FROZEN}:src/sts2rl/combat_search_v2/features.py"],
                            cwd=ROOT, capture_output=True)
    if result.returncode:
        pytest.skip("requires the frozen v85 source revision")
    module = ModuleType("frozen_features")
    module.__package__ = features.__package__
    exec(compile(result.stdout, f"{FROZEN}:features.py", "exec"), module.__dict__)
    return module


@pytest.mark.skipif(not HOST.is_file(), reason="requires the frozen v85 native host")
def test_frozen_and_native_kernels_have_identical_combat_bytes(tmp_path, monkeypatch):
    with HOST.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "7408d040c28416331279a84e299b52ff35086d80b4cb9711aefd0f91168d8f20"
        )
    reference = frozen_features()
    models = ROOT / "docs/combat-search-v2/models"
    models = [artifact.CombatValueModel.load(models / name) for name in
              ("combat_value_v4.npz", "combat_value_v5f_pair.npz")]
    config = planner.Config(silent_cards_v67=True, draw_pimc_v68=True, value_v68=True,
                            v61_boss_safe=True, resilient_search_v72=True, value_win_weight=25.0)
    completed, sampled = set(), set()

    def run(projected, public_moves, model):
        moves = transitions.legal(projected.state)
        leaves = []
        simulate = draw_pimc._apply_sampled_draw
        extract = artifact.extract_leaf_features

        def extract_leaf(state, *, schema):
            completed.add(state)
            return extract(state, schema=schema)

        def draw(state, count, rng):
            before = rng.getstate()
            result = simulate(state, count, rng)
            leaves.append((before, rng.getstate(), result))
            sampled.add(result)
            return result

        end = transitions.advance(projected.state, END_TURN)
        if end.outcome == "completed":
            completed.add(end)
        with monkeypatch.context() as context:
            context.setattr(draw_pimc, "_apply_sampled_draw", draw)
            context.setattr(artifact, "extract_leaf_features", extract_leaf)
            result = planner.search(projected, public_moves, public_moves[0], config, model=model)
        return moves, tuple(transitions.advance(projected.state, move) for move in moves), leaves, result

    with NativeSession(ROOT, tmp_path / "host", host_path=HOST) as game:
        oracle = Oracle(game)
        for encounter in ("SHRINKER_BEETLE_WEAK", "KAISER_CRAB_BOSS"):
            deck = ["BACKFLIP"] * 8 + ["DAGGER_THROW", "FLICK_FLACK", "NEUTRALIZE", "LEG_SWEEP",
                                       "DEADLY_POISON", "SURVIVOR", "BLADE_DANCE", "STRIKE_SILENT"]
            oracle.start("SPEED", deck, encounter=encounter)
            public = oracle.public
            projected = project(public, late_prompts=True, silent_cards_v66=True,
                                silent_cards_v67=True, resilient_v72=True)
            public_moves = tuple(root_move(projected, a.kind, a.args) for a in legal_actions(public))
            for model in models:
                expected = run(projected, public_moves, model)
                with monkeypatch.context() as context:
                    for module in (transitions, end_turn):
                        context.setattr(module, "with_state", replace)
                    context.setattr(transitions, "with_queue", replace)
                    context.setattr(artifact, "extract_leaf_features", reference.extract_leaf_features)
                    original = run(projected, public_moves, model)
                assert expected == original
                for candidate, baseline in zip(expected[-1].root_scores, original[-1].root_scores, strict=True):
                    if candidate is not None:
                        assert struct.pack("!id", *candidate) == struct.pack("!id", *baseline)

    assert completed and sampled
    for state in completed | sampled:
        for cards in (state.draw, state.discard):
            assert _kernels.draw_role_counts(cards) == _feature_kernels.draw_role_counts(cards)
            assert _kernels.pile_role_counts(cards) == _feature_kernels.pile_role_counts(cards)
        assert _kernels.retained_role_counts(state.hand) == _feature_kernels.retained_role_counts(state.hand)
        if state.outcome != "completed":
            continue
        for model in models:
            expected = reference.extract_leaf_features(state, schema=model.schema)
            actual = features.extract_leaf_features(state, schema=model.schema)
            assert actual.tobytes() == expected.tobytes()
            assert model.predict(actual).tobytes() == model.predict(expected).tobytes()


@pytest.mark.skipif(not HOST.is_file(), reason="requires the frozen v85 native host")
def test_native_digest_reuse_preserves_trace_and_copy_boundaries(tmp_path):
    with NativeSession(ROOT, tmp_path / "traced", host_path=HOST) as traced:
        with NativeSession(ROOT, tmp_path / "compact", host_path=HOST) as compact:
            compact.trace.close()
            compact.trace = None
            state = traced.reset("SPEEDUP_BRIDGE")
            assert compact.reset("SPEEDUP_BRIDGE") == state
            action = legal_actions(state)[0]
            state["player"]["hp"] -= 1
            a = traced.step(action)
            assert compact.step(action) == a and traced.fork() == compact.fork()
            receipt = traced.fork()
            assert json.loads(Path(traced.trace.name).read_text().splitlines()[-1])[
                "response_digest"
            ] == receipt.expected_digest
            open_action = legal_actions(a)[0]
            traced.state["player"]["hp"] -= 1
            with pytest.raises(RuntimeError, match="Stale action"):
                traced.step(open_action)
    assert (tmp_path / "compact/rpc.jsonl").read_text() == ""
