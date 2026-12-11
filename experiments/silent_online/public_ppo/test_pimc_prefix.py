"""Single-host regression for the optional isolated PIMC prefix patch.

Set PUBLIC_PATCH_RUNTIME to the patched host and run with Windows Python 3.14.
"""

from copy import deepcopy
import os
from pathlib import Path
import sys

import pytest

from pimc_v2 import Budget, CHECKPOINT, RUNTIME, Worker, configure_runtime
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
