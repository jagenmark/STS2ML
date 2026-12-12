from copy import deepcopy
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event, get_ident
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pimc_v2 import (
    Budget, CHECKPOINT, GAMMA, Inference, Lane, Profile, RUNTIME, Root, RootBudget, Worker, boss_stage,
    configure_runtime, drive, eligible, install, paired_boss_summary, resume, rule_transition, search,
    sequential_halving, world_seed,
)


@pytest.mark.parametrize("filename", ["schema13_actor.dll", "schema13_tokens.dll", "schema13_tokens2.dll"])
def test_isolated_search_rejects_training_dll(tmp_path, monkeypatch, filename):
    import numpy as np
    import pimc_v2

    monkeypatch.setattr(pimc_v2, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(pimc_v2, "os", SimpleNamespace(environ=dict(os.environ)))
    monkeypatch.setitem(sys.modules, "numeric", SimpleNamespace(SCHEMA=13))
    (tmp_path / "runtime.json").write_text('{"pimc_v2": 1}')
    model = tmp_path / "model.npz"
    np.savez(model, schema=13, width=256, heads=8, layers=4)
    dll = tmp_path / "public-ppo-schema13-fp32" / filename
    dll.parent.mkdir()
    dll.touch()
    with pytest.raises(ValueError, match="separate Schema 13"):
        configure_runtime(model, tmp_path, dll, priority="normal")


@pytest.mark.parametrize("platform, version, schema, wire, fast, override, expected", [
    ("nt", (3, 14), 13, True, None, None, "1"),
    ("nt", (3, 14), 13, True, "1", "0", "0"),
    ("nt", (3, 14), 13, True, "0", None, None),
    ("nt", (3, 14), 13, False, None, None, None),
    ("nt", (3, 14), 12, True, None, None, None),
    ("nt", (3, 13), 13, True, None, None, None),
    ("posix", (3, 14), 13, True, None, None, None),
])
def test_pimc_reader_default(tmp_path, monkeypatch, platform, version, schema, wire, fast, override, expected):
    import numpy as np
    import pimc_v2

    env = {}
    if fast is not None:
        env["PUBLIC_SCHEMA13_FASTWIRE"] = fast
    if override is not None:
        env["PUBLIC_SCHEMA13_DIRECT_PIPE"] = override
    monkeypatch.setattr(pimc_v2, "os", SimpleNamespace(name=platform, environ=env))
    monkeypatch.setattr(pimc_v2, "sys", SimpleNamespace(version_info=version, modules={}))
    monkeypatch.setattr(pimc_v2, "find_spec", lambda _: object() if wire else None)
    (tmp_path / "runtime.json").write_text('{"pimc_v2": 1}')
    model = tmp_path / "model.npz"
    np.savez(model, schema=schema, width=256, heads=8, layers=4)
    (tmp_path / f"schema{schema}_actor.dll").touch()
    configure_runtime(model, tmp_path, priority="normal")
    assert env.get("PUBLIC_SCHEMA13_DIRECT_PIPE") == expected


def test_prefer_only_explicitly_tagged_isolated_prefix_host(tmp_path):
    from pimc_v2 import BASE_RUNTIME, preferred_runtime

    assert preferred_runtime(tmp_path) == BASE_RUNTIME
    manifest = tmp_path / "runtime.json"
    manifest.write_text('{"pimc_v2": 1}')
    assert preferred_runtime(tmp_path) == BASE_RUNTIME
    manifest.write_text('{"pimc_v2": 1, "pimc_prefix": 1}')
    assert preferred_runtime(tmp_path) == tmp_path
    compact = tmp_path / "compact"
    compact.mkdir()
    (compact / "runtime.json").write_text(manifest.read_text())
    assert preferred_runtime(tmp_path, compact) == tmp_path
    (compact / "runtime.json").write_text('{"pimc_v2": 1, "pimc_prefix": 1, "pimc_compact": 1}')
    assert preferred_runtime(tmp_path, compact) == compact
    exact = tmp_path / "exact"
    exact.mkdir()
    flags = json.loads((compact / "runtime.json").read_text())
    (exact / "runtime.json").write_text(json.dumps(flags))
    assert preferred_runtime(tmp_path, compact, exact) == compact
    flags["pimc_exact_restore"] = 1
    (exact / "runtime.json").write_text(json.dumps(flags))
    assert preferred_runtime(tmp_path, compact, exact) == exact
    wake = tmp_path / "wake"
    wake.mkdir()
    complete = dict(flags, turn_wake=1, pimc_save_copy=1)
    (wake / "runtime.json").write_text(json.dumps(complete))
    assert preferred_runtime(tmp_path, compact, exact, wake) == wake
    map_odds = tmp_path / "map"
    map_odds.mkdir()
    tagged = dict(complete, pimc_map_odds=1)
    (map_odds / "runtime.json").write_text(json.dumps(tagged))
    assert preferred_runtime(tmp_path, compact, exact, wake, map_odds) == map_odds
    settled = tmp_path / "settled"
    settled.mkdir()
    synchronized = dict(tagged, throughput_v4=1, action_listener_buffers=1, settled_combat=1)
    (settled / "runtime.json").write_text(json.dumps(synchronized))
    assert preferred_runtime(tmp_path, compact, exact, wake, map_odds, settled) == settled
    fast, cards = tmp_path / "fast", tmp_path / "cards"
    fast.mkdir()
    cards.mkdir()
    optimized = dict(synchronized, throughput_v5=1)
    reusable = dict(optimized, pimc_public_cards=1)
    (fast / "runtime.json").write_text(json.dumps(optimized))
    levels = (tmp_path, compact, exact, wake, map_odds, settled, fast, cards)
    assert preferred_runtime(*levels) == fast
    (cards / "runtime.json").write_text(json.dumps(reusable))
    assert preferred_runtime(*levels) == cards
    setup = tmp_path / "setup"
    setup.mkdir()
    initial = dict(reusable, first_turn_setup=1)
    (setup / "runtime.json").write_text(json.dumps(initial))
    assert preferred_runtime(*levels, setup) == setup
    ready = tmp_path / "ready"
    ready.mkdir()
    entered = dict(initial, settled_map_entry=1)
    (ready / "runtime.json").write_text(json.dumps(entered))
    assert preferred_runtime(*levels, setup, ready) == ready
    paths = tmp_path / "paths"
    paths.mkdir()
    shared = dict(entered, segment_paths=1)
    (paths / "runtime.json").write_text(json.dumps(shared))
    assert preferred_runtime(*levels, setup, ready, paths) == paths
    pile = tmp_path / "pile"
    pile.mkdir()
    direct = dict(shared, direct_pile_lookup=1)
    (pile / "runtime.json").write_text(json.dumps(direct))
    assert preferred_runtime(*levels, setup, ready, paths, pile) == pile
    melted = tmp_path / "melted"
    melted.mkdir()
    tagged_melted = dict(direct, melted_turn_counters=1, skip_mock_progress=1, reuse_public_rows=1)
    (melted / "runtime.json").write_text(json.dumps(tagged_melted))
    assert preferred_runtime(*levels, setup, ready, paths, pile, melted) == melted
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    tagged_hooks = dict(tagged_melted, direct_hooks=1)
    (hooks / "runtime.json").write_text(json.dumps(tagged_hooks))
    assert preferred_runtime(*levels, setup, ready, paths, pile, melted, hooks) == hooks
    for missing in tagged_hooks:
        (hooks / "runtime.json").write_text(json.dumps({k: v for k, v in tagged_hooks.items() if k != missing}))
        assert preferred_runtime(*levels, setup, ready, paths, pile, melted, hooks) == melted
    for missing in tagged_melted:
        (melted / "runtime.json").write_text(json.dumps({k: v for k, v in tagged_melted.items() if k != missing}))
        assert preferred_runtime(*levels, setup, ready, paths, pile, melted) == pile
    for missing in direct:
        (pile / "runtime.json").write_text(json.dumps({k: v for k, v in direct.items() if k != missing}))
        assert preferred_runtime(*levels, setup, ready, paths, pile) == paths
    for missing in shared:
        (paths / "runtime.json").write_text(json.dumps({k: v for k, v in shared.items() if k != missing}))
        assert preferred_runtime(*levels, setup, ready, paths) == ready
    for missing in entered:
        (ready / "runtime.json").write_text(json.dumps({k: v for k, v in entered.items() if k != missing}))
        assert preferred_runtime(*levels, setup, ready) == setup
    for missing in initial:
        (setup / "runtime.json").write_text(json.dumps({k: v for k, v in initial.items() if k != missing}))
        assert preferred_runtime(*levels, setup) == cards
    for missing in reusable:
        (cards / "runtime.json").write_text(json.dumps({k: v for k, v in reusable.items() if k != missing}))
        assert preferred_runtime(*levels) == fast
    for missing in optimized:
        (fast / "runtime.json").write_text(json.dumps({k: v for k, v in optimized.items() if k != missing}))
        assert preferred_runtime(*levels) == settled
    for missing in synchronized:
        (settled / "runtime.json").write_text(json.dumps({k: v for k, v in synchronized.items() if k != missing}))
        assert preferred_runtime(tmp_path, compact, exact, wake, map_odds, settled) == map_odds
    for missing in tagged:
        (map_odds / "runtime.json").write_text(json.dumps({k: v for k, v in tagged.items() if k != missing}))
        assert preferred_runtime(tmp_path, compact, exact, wake, map_odds) == wake
    for missing in complete:
        (wake / "runtime.json").write_text(json.dumps({k: v for k, v in complete.items() if k != missing}))
        assert preferred_runtime(tmp_path, compact, exact, wake) == exact
    del flags["pimc_compact"]
    (exact / "runtime.json").write_text(json.dumps(flags))
    assert preferred_runtime(tmp_path, compact, exact) == compact


def test_auto_batch_preserves_multiworker_and_explicit_choices():
    from pimc_v2 import inference_batch_size

    assert inference_batch_size(13, 1, True) == 1
    assert inference_batch_size(13, 1, True, 4) == 4
    assert inference_batch_size(13, 1, True, 0) == 0  # keep invalid CLI values for validation
    assert inference_batch_size(13, 2, True) == 4
    assert inference_batch_size(12, 1, True) == 4
    assert inference_batch_size(13, 1, False) == 4


def test_restore_memory_checks_values_and_json_compatibility():
    from pimc_v2 import same_memory

    left = {"selected": [0, 3], "prior": (-0.0, False)}
    assert same_memory(left, deepcopy(left))
    assert same_memory(left, {"prior": [-0.0, False], "selected": [0, 3]})
    for changed in ([0.0, False], [-0.0, 0], [-0.0, True]):
        assert not same_memory(left, dict(left, prior=changed))


def test_streaming_batches_all_ready_rows_in_one_call():
    class Immediate:
        def submit(self, fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

    batches = []

    def run(rows):
        batches.append(rows)
        return rows

    def path(lane, action, seed):
        return (yield action + seed)

    jobs = [(i, 10) for i in range(5)]
    result = drive(range(4), jobs, SimpleNamespace(run=run), Immediate(), path)
    assert batches == [[10, 11, 12, 13], [14]]
    assert result == [10, 11, 12, 13, 14]


@pytest.mark.parametrize("batch_size", [1, 4])
def test_streaming_reuses_first_idle_host_but_keeps_world_order(batch_size):
    next_started = Event()

    def path(lane, action, seed):
        if action == 0:
            assert next_started.wait(5)
        if action == 2:
            assert lane == 1
            next_started.set()
        answer = yield action + seed
        return answer * 2

    with ThreadPoolExecutor(2) as pool:
        inference = SimpleNamespace(run=list, batch_size=batch_size)
        result = drive([0, 1], [(0, 10), (1, 20), (2, 30)], inference, pool, path)
    assert result == [20, 42, 64]


def test_unbatched_inference_stays_on_lane_thread():
    def path(lane, action, seed):
        thread = get_ident()
        answer = yield (thread, action)
        assert thread == get_ident()
        return answer

    def run(rows):
        (thread, action), = rows
        assert thread == get_ident()
        return [action]

    with ThreadPoolExecutor(2) as pool:
        inference = SimpleNamespace(run=run, batch_size=1)
        assert drive([0, 1], [(i, 42) for i in range(6)], inference, pool, path) == list(range(6))


@pytest.mark.parametrize("batch_size", [1, 4])
def test_streaming_drains_other_hosts_after_failure(batch_size):
    started, failed, finished = Event(), Event(), Event()

    def path(lane, action, seed):
        if lane == 0:
            assert started.wait(5)
            failed.set()
            raise RuntimeError("RPC failure")
        started.set()
        assert failed.wait(5)
        finished.set()
        yield action

    with ThreadPoolExecutor(2) as pool:
        with pytest.raises(RuntimeError, match="RPC failure"):
            inference = SimpleNamespace(run=list, batch_size=batch_size)
            drive([0, 1], [(0, 1), (1, 1)], inference, pool, path)
        assert finished.is_set()


def test_gamma_tracks_training_transition():
    from pimc_v2 import ARTIFACTS, checkpoint_gamma

    train = ARTIFACTS / "public-ppo-schema13-v114-main/train"
    assert checkpoint_gamma(train / "v11800.npz", 13) == 0.995
    assert checkpoint_gamma(train / "v11801.npz", 13) == 1
    assert checkpoint_gamma(CHECKPOINT, 12) == 0.995
    with pytest.raises(ValueError):
        Budget(gamma=1.1)


@pytest.mark.parametrize("gains,expected", [([0.03], 0), ([0.01, 0.01], 1), ([-0.1, 0.2], 0)])
def test_paired_switch_margin(gains, expected):
    def evaluate(jobs, extra_turns):
        return [gains[i // 2] if act else 0 for i, (act, _) in enumerate(jobs)]

    budget = Budget(switch_se=1.0, halving_schedule=((2, len(gains)),), extra_worlds=0)
    winner, _, _, gate = sequential_halving([1, 0], budget, "root", evaluate, baseline=0)
    assert winner == expected
    assert gate["paired_worlds"] == len(gains)
    assert (gate["paired_se"] is None) == (len(gains) == 1)


def test_common_worlds_are_fresh_after_each_elimination():
    calls = []

    def evaluate(jobs, extra_turns):
        assert extra_turns == 0
        calls.append(jobs)
        return [candidate * 10 + seed % 9 for candidate, seed in jobs]

    budget = Budget(experiment_salt="salt")
    winner, scores, rounds, gate = sequential_halving([1, 2, 3, 4, 5], budget, "root", evaluate, baseline=1)
    assert winner == 4
    assert [stage["candidates"] for stage in rounds] == [[1, 2, 3, 4], [4, 3, 1]]
    assert [stage["world_indices"] for stage in rounds] == [[0, 1], [2, 3, 4, 5]]
    assert rounds[-1]["paired_deltas"] == {4: [30] * 4, 3: [20] * 4}
    assert gate["paired_mean_gain"] == 30
    for jobs, stage in zip(calls, rounds, strict=True):
        assert jobs == [(candidate, world_seed("salt", "root", index))
                        for index in stage["world_indices"] for candidate in stage["candidates"]]
    assert scores[4] > scores[3] > scores[2] > scores[1]
    assert world_seed("other", "root", 0) != world_seed("salt", "root", 0)


@pytest.mark.parametrize("act3_boss", [False, True])
def test_close_finalists_include_the_sampled_baseline_and_reject_noise(act3_boss):
    def evaluate(jobs, extra_turns):
        return [float(seed % 9) + (0.0005 if action == 1 else 0) for action, seed in jobs]

    budget = Budget(halving_schedule=((2, 2),))
    winner, _, rounds, gate = sequential_halving([1, 2, 3], budget, "root", evaluate,
                                                baseline=3, act3_boss=act3_boss)
    assert winner == 3
    assert [stage["candidates"] for stage in rounds] == [[1, 3], [1, 3]]
    assert rounds[-1]["world_indices"] == [2, 3, 4, 5]
    assert rounds[-1]["extra_turns"] == int(act3_boss)
    assert rounds[-1]["paired_deltas"][1] == pytest.approx([0.0005] * 4)
    assert gate["paired_mean_gain"] == pytest.approx(0.0005)
    assert gate["reason"] == "insufficient_gain"


def test_act3_boss_slots_are_protected_and_reported():
    limits = RootBudget(Budget(boss_per_round=True))

    def attempt(stage, fight, round_number):
        key = limits.consider(stage, fight, round_number)
        if key is None:
            return False
        limits.charge(stage, key)
        limits.by_stage[stage]["searched"] += 1
        return True

    assert attempt("other", (2, 1, "Elite"), 1)
    assert not attempt("other", (2, 2, "Elite"), 1)
    episode = SimpleNamespace(act3_boss1_paid=False)
    first = boss_stage(3, "Boss", episode)
    assert first == "act3_boss1"
    assert attempt(first, (3, 14, "Boss"), 1)
    assert not attempt(first, (3, 14, "Boss"), 2)
    episode.act3_boss1_paid = True
    second = boss_stage(3, "Boss", episode)
    assert second == "act3_boss2"
    assert attempt(second, (3, 15, "Boss"), 1)
    assert not attempt(second, (3, 15, "Boss"), 2)

    pure_boss = RootBudget(Budget(acts=(3,), rooms=("Boss",), boss_per_round=True))
    fight = (3, 14, "Boss")
    pure_boss.charge(first, pure_boss.consider(first, fight, 1))
    assert pure_boss.consider(first, fight, 1) is None
    assert pure_boss.consider(first, fight, 2)
    assert pure_boss.consider(second, (3, 15, "Boss"), 1)

    pairs = [dict(baseline=dict(act3_boss1_clear=True, win=False), pimc=dict(act3_boss1_clear=True, win=True),
                  boss_stages=limits.by_stage)]
    stages, outcomes = paired_boss_summary(pairs)
    assert stages == {stage: dict(eligible=2, searched=1, budget_blocked=1) for stage in (first, second, "other")}
    assert outcomes == dict(act3_boss1_clear=dict(both=1, baseline_only=0, pimc_only=0, neither=0),
                            win=dict(both=0, baseline_only=0, pimc_only=1, neither=0))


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
    assert report["boss_stages"]["other"]["searched"] == 1
    assert report["beam_roots"] == report["errors"] == 0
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
    rollout = Lane.rollout(lane, SimpleNamespace(episode=episode, stage="act3_boss1"), 0, 0, Budget())
    done, value = resume(rollout, None)
    if steps_before_limit == 2:
        assert (done, value) == (False, "leaf")
        done, value = resume(rollout, (None, 42, 0.6))
    assert done and value == pytest.approx(expected)
    assert episode.steps == MAX_EPISODE - steps_before_limit


def test_boss_two_rolls_through_rewards_to_verified_win(cpu_runtime):
    import numpy as np
    from ppo_actor import Episode

    episode = Episode("boss-two", None)
    episode.act, episode.floors[2] = 3, 15
    episode.bosses = {(3, 14), (3, 15)}
    episode.act3_boss1_paid = True
    game = SimpleNamespace(phase="combat_play", _state={"round": 1}, act3_boss1_cleared=False)
    context = dict(room_type="Boss", schema12_final_boss_cleared=True)
    transitions = iter([
        ("card_reward", {"context": context}, False),
        ("card_select", {"context": {}}, False),
        ("game_over", {"context": context}, True),
    ])
    actions = []

    def step(ticket, candidate):
        actions.append(candidate)
        game.phase, game._state, victory = next(transitions)
        game.progress = lambda: (3, 15, "Boss", victory, False)

    game.step = step
    lane = SimpleNamespace(game=game, restore=lambda root, seed: None, features=lambda: (None, game.phase))
    budget = Budget(max_rollout_decisions=1)
    rollout = Lane.rollout(lane, SimpleNamespace(episode=episode, stage="act3_boss2"), 0, 0, budget)
    greedy = (np.array([0., 1.]), -99., -99.)
    assert resume(rollout, None) == (False, "card_reward")
    assert resume(rollout, greedy) == (False, "card_select")
    assert resume(rollout, greedy) == (True, pytest.approx(GAMMA ** 2 * 4))
    assert actions == [0, 1, 1]
    assert not episode.won and episode.steps == 0


def test_retry_profiles_only_the_final_attempt(cpu_runtime):
    from rollout import native

    worker = Worker.__new__(Worker)
    worker.profile = Profile()
    worker.budget = Budget(max_roots_per_seed=0)
    worker.game = worker.game_open = lambda: SimpleNamespace(close=lambda: None)
    worker.game = worker.game_open()
    counts = iter([8, 3])

    def episode(index, *, record=None, match=None):
        if match is not None:
            duration = next(counts)
            worker.profile.samples["search_ms"].append(duration)
            if duration == 8:
                raise native.NativeError("retry")
        return {}, [], {}, {}

    worker.episode = episode
    result, samples = worker.pair(0)
    assert result["retries"] == 1
    assert result["seconds"] == pytest.approx(result["retry_seconds"] + result["attempt_seconds"])
    assert samples == {"search_ms": [3]}


@pytest.mark.parametrize("choices,shared", [([], True), ([1], True), ([1, 0], False), ([0, 1], False)])
def test_search_first_replays_policy_only_on_intervention(cpu_runtime, choices, shared):
    worker = Worker.__new__(Worker)
    worker.profile = Profile()
    worker.budget = Budget(max_roots_per_seed=0)
    worker.game = SimpleNamespace(close=lambda: None)
    prefix = []
    calls = []

    def episode(index, *, record=None, match=None, probe_first=False, policy_replay=False):
        calls.append((index, probe_first, policy_replay))
        if probe_first:
            record.append(("hash", 1))
            prefix.append(record)
            roots = [dict(choice=k, baseline=1) for k in choices]
            return dict(won=True, nested=[]), roots, {"skipped": 1}, {"stage": 1}
        assert match is prefix[0] and record is None
        return dict(won=False), [], {}, {}

    worker.episode = episode
    result, samples = worker.pair(5, share=True)
    assert calls == [(5, True, False)] + ([] if shared else [(5, False, True)])
    assert result["shared_episode"] == shared == result["baseline"]["won"]
    assert result["pimc"]["won"] and result["boss_stages"] == {"stage": 1}
    assert result["skipped"] == {"skipped": 1} and samples == {}
    if shared:
        assert result["baseline"]["nested"] is not result["pimc"]["nested"]


def test_paired_inference_reuses_exact_inputs_only(cpu_runtime):
    from pimc_v2 import PairedPrefix

    work, _ = cpu_runtime
    game = work.game_open()
    prefix = PairedPrefix()
    try:
        game.reset("PIMC-PAIR-CACHE")
        for step in range(32):
            ticket, row, reference = work.policy_step(game, step, prefix, None)
            _, matched, prediction = work.policy_step(game, step, None, prefix)
            assert prediction is reference
            if game.phase == "combat_play":
                assert matched is None
                game.cursor += 1
                _, encoded, fresh = work.policy_step(game, step, None, prefix)
                assert fresh is not reference and encoded is not None
                game.cursor -= 1
                _, _, fresh = work.policy_step(game, step, None, None)
                assert fresh is not reference  # No cache after intervention.
                return
            assert matched is not None
            ticket, _ = game.features(include_teacher=False)
            game.step(ticket, 0)
        pytest.fail("The paired fixture did not reach combat")
    finally:
        game.close()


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


def test_process_search_matches_threads_including_world_scores_and_traces(cpu_runtime, tmp_path):
    from ppo_actor import distribution

    work, _ = cpu_runtime
    try:
        root = combat_fixture(work, deck=["DEFEND_SILENT", "STRIKE_SILENT", "BACKFLIP", "SURVIVOR"] * 6,
                              relics=["LANTERN"], potions=["SKILL_POTION"])
    finally:
        if work.game is not None:
            work.game.close()
            work.game = None
    budget = replace(work.budget, batch_size=1, lanes=3, max_rollout_decisions=8,
                     close_gap=100, extra_worlds=2, gamma=0.995)
    logits, value, _ = work.inference.run([root.row])[0]
    probabilities = distribution(logits)
    reference = None
    for count in (1, 2):
        trial = Worker(CHECKPOINT, budget, tmp_path / str(count), "below_normal", lane_processes=count)
        try:
            traces, beam = {}, {}
            result = search(root, probabilities, value, budget, trial.search_lanes(), trial.inference,
                            trial.executor, trial.profile, traces, baseline=0, beam_report=beam)
            assert traces and len(result[2]) == 3
            if reference is None:
                reference = result, traces, beam
            else:
                assert (result, traces, beam) == reference
                assert trial.profile.samples["dll_ms"]
        finally:
            trial.close()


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


@pytest.mark.parametrize("potions", [(), ("SKILL_POTION",)])
def test_empty_energy_skips_only_forced_play_and_keeps_the_leaf(cpu_runtime, potions):
    import numpy as np

    work, _ = cpu_runtime
    profile = Profile()
    lane = Lane(work.game_open(), profile)
    try:
        root = combat_fixture(work, deck=["DEFEND_SILENT"] * 10, potions=potions)
        first = next(i for i, a in enumerate(root.actions) if a.kind == "play_card")
        trace = []
        budget = replace(work.budget, max_rollout_decisions=4, rollout_turns=2)
        path = lane.rollout(root, first, 144, budget, trace, prefixes={})
        response = None
        saw_potion = False
        while True:
            done, row = resume(path, response)
            if done:
                break
            legal = lane.game._pending[1]
            if len(trace) == 3:
                saw_potion = any(a.kind == "use_potion" for a in legal)
            move = "play_card" if len(trace) < 3 else "end_turn"
            logits = np.zeros(len(legal))
            logits[next(i for i, a in enumerate(legal) if a.kind == move)] = 1.
            response = logits, .375, .25
        assert saw_potion == bool(potions)
        assert len(profile.samples["forced_moves"]) == int(not potions)
        assert len(trace) == 4 and trace[-1][1]["round"] == 2
        assert row == pytest.approx(.375 * budget.gamma**4)
    finally:
        lane.game.close()
        work.game.close()
        work.game = None


def test_prefix_reuses_only_in_turn_policy_and_keeps_fresh_leaf(cpu_runtime):
    from rollout import native

    work, _ = cpu_runtime
    profile, prefixes = Profile(), {}
    lane = Lane(work.game_open(), profile, test_probe_rng=True)
    try:
        root = combat_fixture(work, deck=["DEFEND_SILENT"] * 10)
        action = next(i for i, a in enumerate(root.actions) if a.kind == "play_card")
        budget = replace(work.budget, max_rollout_decisions=2)

        def play(seed, cache):
            trace = []
            path = lane.rollout(root, action, seed, budget, trace, prefixes=cache)
            response = None
            calls = 0
            while True:
                finished, value = resume(path, response)
                session = lane.game._game
                assert session._observation_digest() == native.digest(lane.game._state)
                if finished:
                    return value, trace, calls
                response, = work.inference.run([value])
                calls += 1

        reference = play(456, None)
        assert play(123, prefixes)[2] == reference[2] == 2
        score, trace, calls = play(456, prefixes)
        assert (score, trace) == reference[:2]
        assert calls == 1 and len(trace) == 2
        assert profile.samples["cached_prefix_moves"] == [1]
    finally:
        lane.game.close()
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
                      work.profile, actual, baseline=first) == search(
                          changed_root, probabilities, combat, budget, lanes, inference,
                          work.executor, work.profile, changed, baseline=first)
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
        rank = beam_search(root, distribution(logits), combat, replace(work.budget, beam_depth=4), lanes, inference,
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


def test_schema13_dll_cache_follows_backend_and_path(tmp_path, monkeypatch):
    import schema13_native as native

    paths = [tmp_path / filename for filename in ("first.dll", "second.dll")]

    def fake_dll():
        return SimpleNamespace(schema13_abi_version=lambda: 0x000D0001, schema13_deck_roles=lambda: None,
                               schema13_pool_roles=lambda: None, schema13_max_batch=lambda: 4,
                               schema13_pack_weights=lambda: None, schema13_value_bins=lambda: native.VALUE_BINS,
                               schema13_value_max=lambda: native.VALUE_MAX)

    handles = {path: fake_dll() for path in paths}
    calls = []

    def open_library(schema, path):
        assert schema == 13
        calls.append(path)
        return handles[path]

    monkeypatch.setattr(native, "open_library", open_library)
    monkeypatch.setenv("PUBLIC_SCHEMA13_DLL", str(paths[0]))
    monkeypatch.setenv("PUBLIC_SCHEMA13_INFERENCE", "numpy")
    assert native.library() is None
    monkeypatch.setenv("PUBLIC_SCHEMA13_INFERENCE", "native")
    assert native.library() is native.library() is handles[paths[0]]
    monkeypatch.setenv("PUBLIC_SCHEMA13_DLL", str(paths[1]))
    assert native.library() is handles[paths[1]]
    monkeypatch.setenv("PUBLIC_SCHEMA13_INFERENCE", "numpy")
    assert native.library() is None
    assert calls == paths
