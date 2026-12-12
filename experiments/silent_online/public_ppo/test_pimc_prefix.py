"""Single-host regression for the optional isolated PIMC prefix patch.

Set PUBLIC_PATCH_RUNTIME to the patched host and run with Windows Python 3.14.
"""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import pytest

from pimc_v2 import Budget, CHECKPOINT, Lane, RUNTIME, Worker, actions_signature, configure_runtime
from test_pimc_v2 import combat_fixture


@pytest.fixture
def prefix_worker(tmp_path_factory):
    if os.name != "nt" or sys.version_info[:2] != (3, 14):
        pytest.skip("Requires the frozen Windows Python 3.14 feature kernels")
    runtime = Path(os.environ.get("PUBLIC_PATCH_RUNTIME", RUNTIME))
    host = runtime / "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    if not host.exists() or "test_full_prefix".encode("utf-16-le") not in host.read_bytes():
        pytest.skip("Select the isolated host with headless-pimc-prefix.patch")
    configure_runtime(CHECKPOINT, runtime)
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("STS2_PIMC_V2_TEST", "1")
        worker = Worker(CHECKPOINT, Budget(lanes=1), tmp_path_factory.mktemp("prefix"), "below_normal")
        try:
            yield worker
        finally:
            worker.close()


def test_inline_checkpoint_loads_the_same_private_world_and_compact_root(prefix_worker):
    root = combat_fixture(prefix_worker, deck=["SURVIVOR", "DEFEND_SILENT", "STRIKE_SILENT"] * 7)
    if not getattr(prefix_worker.game._game, "inline_save", False):
        pytest.skip("Select the isolated host with -InlineSave")
    inline = replace(root, path=None, save_json=root.path.read_text(encoding="utf-8-sig"))
    lane, = prefix_worker.search_lanes()
    lane.test_probe_rng = True
    try:
        for seed in (17, 91):
            lane.restore(root, seed)
            expected = lane.test_rng
            lane.restore(inline, seed)
            assert lane.test_rng == expected
            lane.restore(inline, seed)
            assert lane.test_rng == expected
    finally:
        lane.test_probe_rng = False


def test_cached_prefix_maintains_prompts_history_and_sampled_world(prefix_worker):
    from rollout import native

    root = combat_fixture(prefix_worker, deck=["SURVIVOR"] * 20)
    game = prefix_worker.game
    rpc = game._game._request
    start = len(game._game.history)
    # Cross a discard selection and a turn boundary. The first enemy view
    # of each round must survive even when intermediate hands are omitted.
    for kind in ("play_card", "select_cards", "end_turn", "play_card", "select_cards"):
        ticket, _ = game.features(include_teacher=False)
        index = next(i for i, action in enumerate(game._pending[1]) if action.kind == kind)
        game.step(ticket, index)
    assert game.phase == "combat_play"
    assert len(game._state["public_combat_history"]) == 2
    definition = dict(path=str(root.path), act_list="seeded", observation=game._state,
                      prefix=root.prefix + game._game.history[start:])
    request = dict(cmd="pimc_v2_restore", root_id="prefix", beam=True, test_probe_rng=True, root=definition)
    for seed in (17, 91):
        outcomes = []
        for full in (True, False):
            restored = rpc(dict(request, world_seed=seed, test_full_prefix=full))
            request.pop("root", None)
            restored.pop("_pimc_profile")
            hidden = rpc(dict(cmd="pimc_v2_test_state"))
            after = rpc(dict(cmd="action", action="end_turn"))
            assert after["hand"] and after["round"] == 3
            outcomes.append((restored, hidden, after))
        assert outcomes[0] == outcomes[1]

    wrong = deepcopy(definition)
    wrong["observation"]["public_combat_history"].pop()
    with pytest.raises(native.NativeError, match="PIMC root mismatch: public_combat_history"):
        rpc(dict(request, world_seed=17, root=wrong))


def test_snapshot_reuses_only_stable_turns_and_resamples_the_world(prefix_worker, monkeypatch):
    runtime = Path(os.environ.get("PUBLIC_PATCH_RUNTIME", RUNTIME))
    flags = json.loads((runtime / "runtime.json").read_text(encoding="utf-8-sig"))
    if not flags.get("pimc_turn_snapshot"):
        pytest.skip("Select the experimental PIMC host with -TurnSnapshot")
    monkeypatch.setenv("STS2_PIMC_TURN_SNAPSHOT", "1")
    root = combat_fixture(prefix_worker, deck=["SURVIVOR"] * 32)
    game = prefix_worker.game
    rpc = game._game._request
    start = len(game._game.history)
    for kind in ("play_card", "select_cards", "end_turn") * 3:
        ticket, _ = game.features(include_teacher=False)
        game.step(ticket, next(i for i, a in enumerate(game._pending[1]) if a.kind == kind))
    assert game.phase == "combat_play" and game._state["round"] == 4
    prefix = root.prefix + game._game.history[start:]
    assert len(prefix) >= flags["pimc_snapshot_min_prefix"]
    definition = dict(path=str(root.path), observation=game._state, act_list="seeded", prefix=prefix)
    request = dict(cmd="pimc_v2_restore", root_id="long", test_probe_rng=True, beam=False)

    def restore(seed, **options):
        state = rpc(dict(request, world_seed=seed, **options))
        profile = state.pop("_pimc_profile")
        hidden = rpc(dict(cmd="pimc_v2_test_state"))
        after = rpc(dict(cmd="action", action="end_turn"))
        assert after["round"] == 5
        return profile, (state, hidden, after)

    reference = {}
    for seed in (17, 91):
        profile, reference[seed] = restore(seed, root=definition, test_full_prefix=True)
        assert not profile["snapshot_hit"]
    assert reference[17][1]["run_seed"] != reference[91][1]["run_seed"]
    for index, seed in enumerate((91, 17, 91, 17)):
        profile, result = restore(seed)
        assert result == reference[seed]
        assert profile["snapshot_hit"] == int(index > 0)
        assert not profile["snapshot_invalid"]
    # Redefining a root with the very same id still discards the old capture.
    profile, result = restore(17, root=definition)
    assert not profile["snapshot_hit"] and result == reference[17]


def test_intermediate_draw_risk_still_blocks_world_sampling(prefix_worker):
    from rollout import native

    root = combat_fixture(prefix_worker, deck=["DEFEND_SILENT"] * 20)
    rpc = prefix_worker.game._game._request
    # Inject a risk for exactly one intermediate step. By the time the final
    # view is built there is no evidence of the potion in the live slots.
    extra = [dict(cmd="set_player", potions=["DISTILLED_CHAOS"]),
             dict(cmd="set_player", potions=[]), dict(cmd="action", action="end_turn")]
    for action in extra:
        observation = rpc(action)
    assert observation["act1_search_support"]["draw_knowledge_risks"] == ["DISTILLED_CHAOS"]
    risky = dict(path=str(root.path), act_list="seeded", prefix=root.prefix + extra, observation=observation)
    with pytest.raises(native.NativeError, match="does not sample remembered draw order"):
        rpc(dict(cmd="pimc_v2_restore", root_id="risky", world_seed=17, beam=False, root=risky))


def test_compact_restore_checks_public_root_and_resamples_the_world(prefix_worker):
    from rollout import native

    runtime = Path(os.environ.get("PUBLIC_PATCH_RUNTIME", RUNTIME))
    if json.loads((runtime / "runtime.json").read_text(encoding="utf-8-sig")).get("pimc_compact") != 1:
        pytest.skip("Select the isolated host with headless-pimc-compact.patch")
    root = combat_fixture(prefix_worker, deck=["DEFEND_SILENT", "STRIKE_SILENT"] * 10)
    game = prefix_worker.game
    lane = Lane(game, prefix_worker.profile, test_probe_rng=True)
    worlds = []
    for seed in (17, 91):
        samples = []
        for beam in (True, False):
            ticket = lane.restore(root, seed, beam=beam)
            if beam:
                # Beam rules require the complete reply.
                full = game._state
            else:
                assert game._state is full
            assert game._game._observation_digest() == native.digest(root.observation)
            choices = game._pending[1]
            hidden = lane.rpc(dict(cmd="pimc_v2_test_state"))
            game.step(ticket, next(i for i, action in enumerate(choices) if action.kind == "end_turn"))
            samples.append((actions_signature(choices), hidden, lane.test_rng, game._state))
        assert samples[0] == samples[1]
        worlds.append(samples[0][1])
    assert worlds[0]["run_seed"] != worlds[1]["run_seed"]

    # Even a definition reusing the root id must invalidate its verified bytes.
    wrong = dict(root.observation, round=root.observation["round"] + 1)
    with pytest.raises(native.NativeError, match="PIMC root mismatch: round"):
        lane.restore(replace(root, observation=wrong), 17)
