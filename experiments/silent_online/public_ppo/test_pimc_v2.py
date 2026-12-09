from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pimc_v2 import (
    Budget, CHECKPOINT, GAMMA, Inference, Lane, RUNTIME, Root, Worker, configure_runtime, drive,
    eligible, install, resume, rule_transition, search, sequential_halving, world_seed,
)


def test_common_worlds_are_fresh_after_each_elimination():
    calls = []

    def evaluate(jobs):
        calls.append(jobs)
        return [candidate * 10 + seed % 9 for candidate, seed in jobs]

    winner, scores, rounds = sequential_halving([1, 2, 3, 4], ((4, 2), (2, 4)), "salt", "root", evaluate)
    assert winner == 4
    assert rounds == [dict(candidates=[1, 2, 3, 4], world_indices=[0, 1]),
                      dict(candidates=[4, 3], world_indices=[2, 3, 4, 5])]
    for jobs, stage in zip(calls, rounds, strict=True):
        assert jobs == [(candidate, world_seed("salt", "root", index))
                        for index in stage["world_indices"] for candidate in stage["candidates"]]
    assert scores[4] > scores[3] > scores[2] > scores[1]
    assert world_seed("other", "root", 0) != world_seed("salt", "root", 0)


def test_triggers_use_room_specific_thresholds():
    class Game:
        phase = "combat_play"
        act, room = 2, "Boss"

        def progress(self):
            return self.act, 16, self.room, None, False

    game, budget = Game(), Budget()
    assert eligible(game, [0.89, 0.11], budget)
    assert not eligible(game, [0.9, 0.1], budget)
    game.room = "Elite"
    assert eligible(game, [0.62, 0.38], budget)
    assert not eligible(game, [0.625, 0.375], budget)
    game.act = 1
    assert not eligible(game, [0.5, 0.5], budget)


def test_schema13_paired_native_search(tmp_path):
    checkpoint = CHECKPOINT.parents[1] / "public-ppo-schema13-fp32/warm-start-s13-from-s12.npz"
    if sys.version_info[:2] != (3, 14) or os.name != "nt":
        pytest.skip("The native fixture requires the frozen Windows Python 3.14 feature kernels")
    if not (RUNTIME / "schema13_actor.dll").is_file() or not checkpoint.is_file():
        pytest.skip("Stage the isolated Schema 13 actor and warm-start checkpoint")
    output = tmp_path / "schema13-pair.json"
    # Schema selection is process-wide. The CLI starts fresh and uses the default isolated DLL.
    env = os.environ.copy()
    env.pop("STS2_PIMC_V2_TEST", None)
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("pimc_v2.py")),
         "--checkpoint", str(checkpoint), "--output", str(output), "--seeds", "1", "--workers", "1",
         "--acts", "1", "--rooms", "Monster", "--max-roots-per-seed", "1", "--halving-schedule", "4x1",
         "--batch-size", "8"],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema"] == 13
    assert report["roots"] == report["profile"]["search_ms"]["count"] == 1
    assert 1 < report["profile"]["batch_size"]["mean"] <= 4
    assert report["pair_retries"] == 0 and not report["skipped"]
    pair, = report["pairs"]
    assert pair["baseline"]["seed"] == pair["pimc"]["seed"]
    assert pair["baseline"]["status"] == pair["pimc"]["status"] == "terminal"


@pytest.mark.parametrize("counter", ["PEN_NIB", "KUNAI", "BURST_POWER", "PHANTOM_BLADES_POWER",
                                     "SHURIKEN", "ORNAMENTAL_FAN", "AFTER_IMAGE_POWER", "CHOKE_POWER"])
def test_table_keeps_counters_and_proven_order_but_ignores_network_memory(counter):
    a = SimpleNamespace(args={"card_index": 0})
    b = SimpleNamespace(args={"card_index": 1})
    card = dict(id="CARD.DEFEND_SILENT", cost=1, stats={"block": 5})
    observation = dict(hand=[dict(card, index=0), dict(card, index=1)],
                       player=dict(relics=[{"id": counter, "counter": 1}]))
    node = SimpleNamespace(observation=observation, proof=(), memory=["first action"])
    key, proof = rule_transition("root", 2, node, a)
    node.memory = ["second action"]
    assert rule_transition("root", 2, node, b) == (key, proof)
    node.observation = deepcopy(observation)
    node.observation["player"]["relics"][0]["counter"] = 2
    assert rule_transition("root", 2, node, b)[0] != key
    node.observation = observation
    assert rule_transition("other", 2, node, b)[0] != key
    assert rule_transition("root", 1, node, b)[0] != key
    node.proof = (("earlier skill", None), ("earlier attack", 1))
    ordered = rule_transition("root", 2, node, b)[0]
    node.proof = node.proof[::-1]
    assert rule_transition("root", 2, node, b)[0] != ordered


@pytest.fixture(scope="module")
def cpu_runtime(tmp_path_factory):
    if sys.version_info[:2] != (3, 14) or os.name != "nt":
        pytest.skip("The native fixture requires the frozen Windows Python 3.14 feature kernels")
    runtime = Path(os.getenv("PUBLIC_PATCH_RUNTIME", RUNTIME))
    if not (runtime / "schema12_actor.dll").exists():
        pytest.skip("Build the isolated PIMC eval host and native actor")
    configure_runtime(CHECKPOINT, runtime)
    from ppo_actor import evaluation_weights
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("STS2_PIMC_V2_TEST", "1")
        work = Worker(CHECKPOINT, Budget(), tmp_path_factory.mktemp("pimc-v2"), "below_normal")
        try:
            yield work, evaluation_weights(CHECKPOINT, "ema")
        finally:
            work.close()


@pytest.mark.parametrize("phase,steps_before_limit,expected", [
    ("card_reward", 2, 1.52 + GAMMA * 0.6),
    ("card_reward", 1, 0.52),
    ("game_over", 1, 0.02),
])
def test_rollout_transition_credit_and_step_limit(cpu_runtime, phase, steps_before_limit, expected):
    from ppo_actor import MAX_EPISODE, Episode

    episode = Episode("reward-test", None)
    episode.act, episode.steps = 3, MAX_EPISODE - steps_before_limit
    game = SimpleNamespace(phase="combat_play", _state={"round": 1})

    def step(ticket, candidate):
        game.phase = phase
        game.act3_boss1_cleared = phase == "card_reward"
        game.progress = lambda: (3, 1, "Boss", False, False)

    game.step = step
    lane = SimpleNamespace(game=game, restore=lambda root, seed: None, features=lambda: (None, "leaf"))
    rollout = Lane.rollout(lane, SimpleNamespace(episode=episode), 0, 0, Budget())
    done, value = resume(rollout, None)
    if steps_before_limit == 2:
        assert (done, value) == (False, "leaf")
        done, value = resume(rollout, (None, 42, 0.6))
    assert done and value == pytest.approx(expected)
    assert episode.steps == MAX_EPISODE - steps_before_limit


def combat_fixture(work, *, deck, relics=(), potions=(), encounter="SHRINKER_BEETLE_WEAK",
                   enemy_hp=None, hidden_seed=None, read_hidden=False):
    import numpy as np
    from ppo_actor import Episode
    from rollout import snapshot_memory

    game = work.game_open()
    work.game = game
    seed = "PIMC-V2-ACCEPTANCE"
    game.reset(seed)
    for _ in range(10):
        if game.phase == "map_select":
            break
        game.step(game.features(include_teacher=False)[0], 0)
    assert game.phase == "map_select"
    path = game._game.folder / "before-room.json"
    assert game._game._request(dict(cmd="pimc_v2_checkpoint", path=str(path)))["success"]
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    saved = json.loads(checkpoint["Save"])
    saved["players"][0]["deck"] = [
        dict(id=f"CARD.{card.removesuffix('+')}", current_upgrade_level=int(card.endswith("+")))
        for card in deck
    ]
    checkpoint["Save"] = json.dumps(saved)
    path.write_text(json.dumps(checkpoint), encoding="utf-8")
    game._game._request(dict(cmd="load_save", json=checkpoint["Save"]))
    prefix = [dict(cmd="set_player", relics=list(relics), potions=list(potions)),
              dict(cmd="enter_room", type="monster", encounter=encounter)]
    if enemy_hp is not None:
        prefix.append(dict(cmd="pimc_v2_test_enemy_hp", hp=enemy_hp))
    if hidden_seed is not None:
        prefix.append(dict(cmd="pimc_v2_test_perturb", seed=hidden_seed))
    for command in prefix:
        observation = game._game._request(command)
    if read_hidden:
        hidden = game._game._request(dict(cmd="pimc_v2_test_state"))
    install(game, observation, snapshot_memory(game))
    assert game.phase == "combat_play"
    episode = Episode(seed, np.random.default_rng(103))
    episode.observe(game)
    _, row = game.features(include_teacher=False)
    root = Root.capture(game, row, episode, path, prefix)
    return (root, hidden) if read_hidden else root


def test_trial_entrant_number_is_repeatable_across_resets(cpu_runtime):
    work, _ = cpu_runtime
    game = work.game_open()
    try:
        numbers = []
        for _ in range(3):
            game.reset("TIME1129_EVAL_0000105")
            trial = game._game._request(dict(cmd="enter_room", type="event", event="TRIAL"))
            assert trial["decision"] == "event_choice"
            numbers.append([option["vars"]["EntrantNumber"] for option in trial["options"]])
        assert numbers[0] == numbers[1] == numbers[2]
        assert all(101 <= number < 999 for number in numbers[0])
    finally:
        game.close()


def test_paired_search_restores_melted_relic_statuses(cpu_runtime):
    work, _ = cpu_runtime
    try:
        # Toy Box melts both relics. Vajra remains Disabled while Happy Flower
        # resets its status to Normal, so the melted flag alone is insufficient.
        pair, _ = work.pair(78)
        assert pair["retries"] == 0
        assert not pair["skipped"]
        assert any(root["step"] == 380 for root in pair["roots"])
    finally:
        work.close_lanes()
        if work.game is not None:
            work.game.close()
            work.game = None


def test_clone_rejects_relic_status_mismatch(cpu_runtime):
    from rollout import native

    work, _ = cpu_runtime
    lane = Lane(work.game_open(), work.profile)
    try:
        root = combat_fixture(work, deck=["DEFEND_SILENT"] * 10, relics=["VAJRA"])
        lane.restore(root, 123)
        assert lane.game._state == root.observation

        wrong_observation = deepcopy(root.observation)
        wrong_observation["player"]["relics"][0]["status"] = "Disabled"
        with pytest.raises(native.NativeError, match=r"^PIMC root mismatch: player$"):
            lane.restore(replace(root, observation=wrong_observation), 123)
    finally:
        lane.game.close()
        work.game.close()
        work.game = None


@pytest.mark.parametrize("encounter, enemy_hp", [("BYRDONIS_ELITE", [1]), ("OVICOPTER_NORMAL", None)])
def test_no_hidden_information_in_trajectories_scores_or_root_choice(cpu_runtime, encounter, enemy_hp):
    import numpy as np
    from pimc_v2 import actions_signature
    from ppo_actor import distribution

    work, weights = cpu_runtime
    options = dict(deck=["DEFEND_SILENT", "DEFEND_SILENT+", "STRIKE_SILENT", "BACKFLIP", "SURVIVOR"] * 5,
                   relics=["LANTERN"], potions=["SKILL_POTION"], encounter=encounter,
                   enemy_hp=enemy_hp, read_hidden=True)
    root, hidden = combat_fixture(work, **options)
    work.game.close()
    changed_root, changed_hidden = combat_fixture(work, **options, hidden_seed=411)
    work.game.close()
    work.game = None
    assert root.path != changed_root.path
    assert root.observation == changed_root.observation
    assert root.public == changed_root.public and root.digest == changed_root.digest
    assert actions_signature(root.actions) == actions_signature(changed_root.actions)
    for key in ("draw", "relic_bag", "shared_relic_bag", "run_seed"):
        assert hidden[key] != changed_hidden[key], key
    assert changed_hidden["run_seed"] == 411
    assert "schema12_enemy_hp_loss" not in root.observation["player"]
    assert len({card["id"] for card in root.public["draw_pile"]}) >= 2
    assert {card["upgrades"] for card in root.public["draw_pile"] if card["id"] == "CARD.DEFEND_SILENT"} == {0, 1}
    lanes = [Lane(work.game_open(), work.profile, test_probe_rng=True) for _ in range(4)]
    try:
        budget = replace(work.budget, max_rollout_decisions=24)
        inference = Inference(weights, 4, work.profile)
        logits, combat, _ = inference.run([root.row])[0]
        probabilities = distribution(logits)
        end_turn = next(i for i, action in enumerate(root.actions) if action.kind == "end_turn")
        potion = next(i for i, action in enumerate(root.actions) if action.kind == "use_potion")
        first = end_turn
        if enemy_hp is not None:
            first = next(i for i, action in enumerate(root.actions) if action.kind == "play_card"
                         and root.observation["hand"][action.args["card_index"]]["id"] == "CARD.STRIKE_SILENT")
        # Ensure halving visits the branch that exercises the leak even if the
        # frozen policy gives this action a low prior in the artificial fixture.
        probabilities[first] = probabilities.max() + 1
        actual, changed = {}, {}
        assert search(root, probabilities, combat, budget, lanes, inference, work.executor,
                      work.profile, actual) == search(changed_root, probabilities, combat, budget, lanes, inference,
                                                       work.executor, work.profile, changed)
        assert actual == changed and actual
        jobs = [(candidate, world_seed("acceptance", root.digest, i)) for i, candidate in
                enumerate([first, potion, end_turn, potion])]

        rows = [root.row]
        for lane, (candidate, seed) in zip(lanes[:3], jobs[:3], strict=True):
            ticket = lane.restore(root, seed)
            lane.game.step(ticket, candidate)
            rows.append(lane.features()[1])
        batched = inference.run(rows)
        singles = Inference(weights, 1, work.profile).run(rows)
        for (logits4, combat4, macro4), (logits1, combat1, macro1) in zip(batched, singles, strict=True):
            np.testing.assert_allclose(logits4, logits1, rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose([combat4, macro4], [combat1, macro1], rtol=2e-5, atol=2e-5)

        def execute(batch_size, root):
            trajectories = {}
            infer = Inference(weights, batch_size, work.profile)
            assert infer.dll.max_batch >= 4
            scores = drive(lanes, jobs, infer, work.executor, lambda lane, candidate, seed:
                           lane.rollout(root, candidate, seed, budget,
                                        trajectories.setdefault((candidate, seed), [])))
            return scores, trajectories, [lane.test_rng for lane in lanes]

        reference, same_batch, single = execute(4, root), execute(4, changed_root), execute(1, changed_root)
        assert reference == same_batch
        assert single[1:] == reference[1:]
        np.testing.assert_allclose(single[0], reference[0], rtol=2e-5, atol=2e-5)
        assert len(reference[2][0]) >= 8 and reference[2][0] != reference[2][1]
        if enemy_hp is not None:
            assert root.public["context"]["room_type"] == "Elite"
            for trace in (actual, reference[1]):
                leaves = [track[-1][1] for (action, _), track in trace.items() if action == first]
                assert leaves
                assert all(leaf["decision"] == "card_reward" for leaf in leaves)
                assert all(len(leaf["player"]["relics"]) == len(options["relics"]) + 1 for leaf in leaves)
                assert all(leaf["player"]["relics"][-1]["id"] != "RELIC.CIRCLET" for leaf in leaves)
        else:
            assert len(root.public["enemies"]) == 1
            assert any(len(state.get("enemies", ())) > 1 for _, state in reference[1][jobs[0]])
            assert any(len(state.get("enemies", ())) > 1 for (action, _), track in actual.items()
                       if action == first for _, state in track)
            spawned = []
            seed = jobs[0][1]
            for lane, variant in zip(lanes[:2], (root, changed_root), strict=True):
                ticket = lane.restore(variant, seed)
                lane.game.step(ticket, end_turn)
                state = lane.rpc(dict(cmd="pimc_v2_test_state"))
                assert state["run_seed"] == seed
                assert len(state["enemy_rng"]) > 1
                spawned.append(state["enemy_rng"])
            assert spawned[0] == spawned[1]
    finally:
        for lane in lanes:
            lane.game.close()


def test_actual_beam_proof_and_sensitive_effects(cpu_runtime):
    from pimc_v2 import beam_search
    from ppo_actor import distribution

    work, weights = cpu_runtime
    lanes = work.search_lanes()
    try:
        root = combat_fixture(work, deck=["DEFEND_SILENT"] * 14, relics=["LANTERN"])
        inference = Inference(weights, 4, work.profile)
        logits, combat, _ = inference.run([root.row])[0]
        hits = len(work.profile.samples["beam_cache_hits"])
        report = {}
        rank = beam_search(root, distribution(logits), combat, work.budget, lanes, inference,
                           work.executor, work.profile, report)
        assert sorted(rank) == list(range(len(root.actions)))
        assert sum(work.profile.samples["beam_cache_hits"][hits:]) > 0
        assert report["expanded_edges"] >= report["root_edges"] > 0
        assert report["blocker"] is None
        work.game.close()
        root = combat_fixture(work, deck=["STRIKE_SILENT"] * 14,
                              encounter="SLIMES_WEAK", enemy_hp=[1, 25, 11])
        lanes[0].restore(root, 123, beam=True)
        assert {target for _, target in lanes[0].rules} == {1, 2}
        assert "STRIKE_SILENT[0]: possible lethal damage" == lanes[0].beam_blocker
        work.game.close()
        root = combat_fixture(work, deck=["DEFEND_SILENT"] * 14, relics=["PEN_NIB", "KUNAI"])
        lanes[0].restore(root, 123, beam=True)
        assert not lanes[0].rules
        assert "Kunai." in lanes[0].beam_blocker or "PenNib." in lanes[0].beam_blocker
        assert {"RELIC.PEN_NIB", "RELIC.KUNAI"} <= {r["id"] for r in root.public["player"]["relics"]}
        work.game.close()
        root = combat_fixture(work, deck=["BURST", "PHANTOM_BLADES"] * 4 + ["DEFEND_SILENT"] * 3,
                              relics=["RING_OF_THE_SNAKE"])
        lane = lanes[0]
        ticket = lane.restore(root, 123, beam=True)
        game = lane.game
        for to_play in ("CARD.PHANTOM_BLADES", "CARD.BURST"):
            index = next(i for i, action in enumerate(game._pending[1]) if action.kind == "play_card"
                         and game._state["hand"][action.args["card_index"]]["id"] == to_play)
            game.step(ticket, index)
            ticket, _ = game.features(include_teacher=False)
        assert {"POWER.BURST_POWER", "POWER.PHANTOM_BLADES_POWER"} <= {
            power["id"] for power in game._state["player_powers"]
        }
        assert not lane.rules
    finally:
        work.game.close()
        work.game = None
