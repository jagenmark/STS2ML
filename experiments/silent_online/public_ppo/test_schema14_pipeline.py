"""Native actor -> shared mapping -> CPU learner, with deterministic fake lanes."""
import os
from types import SimpleNamespace

import pytest
from test_schema14_training import assert_identical

from schema14_actions import encode_actions
from schema14_pipeline import Pipeline, Plan, Shape
from schema14_public import encode_public
from schema14_tensor import build_vocab


class Lane:
    def reset(self, seed):
        self.seed, self.history = seed, []
        return self._frame(0.)

    def _frame(self, reward):
        state = dict(decision="card_reward", cards=[dict(id="A", index=0)], can_skip=True,
                     player=dict(hp=28, max_hp=56, deck=[dict(id="B")]))
        actions = (SimpleNamespace(kind="select_card_reward", args={"card_index": 0}),
                   SimpleNamespace(kind="skip_card_reward", args={}))
        done = len(self.history) == 3
        self.frame = SimpleNamespace(state=state, actions=() if done else actions,
                                     reward=reward, done=done, won=False,
                                     step_limit=False, steps=len(self.history))
        return self.frame

    def step(self, action):
        assert any(action is a for a in self.frame.actions)
        self.history.append(action.kind)
        return self._frame(float(action.kind == "skip_card_reward"))

    def initial_save(self):
        assert not self.history
        rooms = dict(boss_id="ENCOUNTER.A", boss_encounters_visited=0,
                     normal_encounters_visited=0, elite_encounters_visited=0, events_visited=0)
        return dict(schema_version=22, current_act_index=0, visited_map_coords=[],
                    map_point_history=[], events_seen=[], acts=[dict(rooms=rooms), {}, {}])

    def snapshot(self):
        return dict(seed=self.seed, history=self.history.copy())

    def restore(self, snapshot):
        self.reset(snapshot["seed"])
        for kind in snapshot["history"]:
            self.step(next(a for a in self.frame.actions if a.kind == kind))
        return self.frame


@pytest.fixture
def config():
    if not os.getenv("S14_TEST_DLL"):
        pytest.skip("Require a separately built private Schema 14 DLL")
    frame = Lane().reset("example")
    public = encode_public(frame.state)
    menu = encode_actions(frame.state, frame.actions, public)
    return dict(dll=os.environ["S14_TEST_DLL"], vocab=build_vocab([(public, menu)]),
                runtime_id="injected-v1", seed=14, shape=Shape(32, 2, 4, 64),
                plan=Plan(initial_rows=8, effective_rows=4, micro_rows=2))


def test_serial_desktop_preserves_lag_and_checkpoint(config, tmp_path):
    from types import SimpleNamespace
    from schema14_headroom import Schedule
    base = Pipeline([Lane(), Lane()], **config)
    desktop = Pipeline([Lane(), Lane()], **config)
    desktop.workers = SimpleNamespace(groups=8, active_groups=4)
    expected = base.run_block(3)
    actual = desktop.run_block(3, schedule=Schedule(tmp_path, True),
                               guard=lambda: dict(ram=6, commit=10))
    assert [r["policy_lag"] for r in actual] == [0, 1, 1]
    # Only ordinary mode samples per-parameter movement on update zero.
    assert expected[0].pop("relative_update")
    assert all("relative_update" not in row for row in actual)
    assert actual == expected
    assert_identical(base.run.checkpoint(), desktop.run.checkpoint())


@pytest.mark.parametrize("capture", [False, True])
def test_pipeline_resume(config, tmp_path, capture):
    config.update(capture_private=capture, private_vocab=("ENCOUNTER.A",))
    path = tmp_path / "v2.pt"
    base = Pipeline([Lane(), Lane()], **config)
    with pytest.raises(RuntimeError):
        base.save(path)
    assert base.step()["policy_lag"] == 0
    assert base.step()["policy_lag"] == 1
    base.save(path)
    with pytest.raises(FileExistsError):
        base.save(path)
    resumed = Pipeline([Lane(), Lane()], resume=path, **config)
    for metrics in base.run_block(2):
        assert metrics["transport_bytes"] > 0
        assert metrics == resumed.step()
    assert_identical(base.run.checkpoint(), resumed.run.checkpoint())
    with pytest.raises(ValueError, match="contract"):
        Pipeline([Lane(), Lane()], resume=path, **dict(config, seed=15))


def test_polished_resume_preserves_contract_and_rejects_plan_drift(tmp_path, monkeypatch):
    import torch
    import schema14_main as main

    # No hosts or native scoring. Use a tiny model and a real serialized optimizer.
    args = dict(remote=True, dll=__file__, vocab={"<pad>": 0, "A": 1}, runtime_id="test",
                seed=141, shape=Shape(32, 2, 4, 64), plan=Plan(micro_rows=256), mode_emb=True)
    original = Pipeline(1, **args)
    monkeypatch.setattr(main, "MODES", (original.manifest, main.SEQUENCE_MANIFEST))
    run = original.run
    run.advance_stage()
    run.advance_stage()
    run.version = main.PHASE_THREE_POLISH
    run.decisions = (run.version + run.version - main.PHASE_TWO
                     + 2 * (run.version - main.PHASE_THREE)) * 24576
    run.optimizer_steps = 2 * run.decisions // run.plan.effective_rows
    rows, _, steps = main.configure_stage(run)
    run.version += 4
    run.decisions += 4 * rows
    run.optimizer_steps += 4 * steps
    param = next(run.learner.parameters())
    param.grad = torch.zeros_like(param)
    run.optimizer.step()
    run.streams = {0: dict(last_version=run.version - 2)}
    original.clean = True
    path = tmp_path / "polished.pt"
    original.save(path)
    resumed = Pipeline(1, resume=path, **args)
    assert resumed.manifest == original.manifest
    assert main.configure_stage(resumed.run) == (98304, 5e-5, 24)
    assert_identical(run.checkpoint(), resumed.run.checkpoint())

    for field, wrong in (("half_life", 10_000_000), ("effective_rows", 4096), ("gamma", .9)):
        state = torch.load(path, weights_only=True)
        state["training"]["plan"][field] = wrong
        bad = tmp_path / f"{field}.pt"
        torch.save(state, bad)
        with pytest.raises(ValueError, match="Incompatible pipeline contract"):
            Pipeline(1, resume=bad, **args)


def test_persistent_parallel_equivalence(config, tmp_path):
    from schema14_workers import Workers
    config.update(capture_private=True, private_vocab=("ENCOUNTER.A",))
    serial = Pipeline([Lane(), Lane()], **config)
    remote = Pipeline(2, remote=True, **config)
    with Workers(remote, Lane, 2) as remote.workers:
        remote.run_block(3)
        serial.run_block(3)
        assert_identical(serial.run.checkpoint(), remote.run.checkpoint())
        remote.save(tmp_path / "v3.pt")
    resumed = Pipeline(2, remote=True, resume=tmp_path / "v3.pt", **config)
    with Workers(resumed, Lane, 1) as resumed.workers:
        resumed.step()
        serial.step()
        assert_identical(serial.run.checkpoint(), resumed.run.checkpoint())


def test_failed_collection_cannot_be_retried(config, tmp_path):
    lanes = [Lane(), Lane()]
    run = Pipeline(lanes, **config)
    run.step()

    def fail(action):
        raise OSError("interrupted lane")

    lanes[1].step = fail
    with pytest.raises(OSError):
        run.step()
    with pytest.raises(RuntimeError):
        run.save(tmp_path / "invalid.pt")
    with pytest.raises(RuntimeError):
        run.step()


def test_pinned_host_adapter_with_injected_replies(config, tmp_path, monkeypatch):
    """Use the pinned dictionaries and real Lane code, with no executable host."""
    import json
    from schema14_env import Lane as Bridge
    from schema14_pipeline import fast18b_pipeline

    closed = []

    class Host:
        def reset(self, seed):
            self.commands = []
            return dict(decision="card_reward", player=dict(hp=30, max_hp=70),
                        cards=[dict(id="CARD.NEUTRALIZE", index=0)], can_skip=True)

        def step(self, command):
            self.commands.append(command)
            if len(self.commands) == 1:
                return dict(decision="combat_play", player=dict(hp=27, max_hp=70),
                            context=dict(act=1, floor=1), hand=[],
                            enemies=[dict(id="MONSTER.TEST_SUBJECT", hp=10, max_hp=30)])
            return dict(decision="game_over", victory=False, player=dict(hp=0))

        def request(self, request):
            assert not self.commands and request["cmd"] == "write_continue_save"
            sample = Lane()
            sample.reset("fixture")
            save = sample.initial_save()
            save["acts"][0]["rooms"]["boss_id"] = "ENCOUNTER.TEST_SUBJECT_BOSS"
            return dict(success=True, save_json=json.dumps(save))

        def close(self):
            closed.append(self)

    monkeypatch.setattr(Bridge, "fast18b", staticmethod(lambda folder: Bridge(Host())))
    args = dict(folder=tmp_path, lane_count=1, dll=config["dll"], seed=14,
                plan=Plan(initial_rows=3, effective_rows=3, micro_rows=2),
                shape=config["shape"], capture_private=True)
    file = tmp_path / "host.pt"
    with fast18b_pipeline(**args) as run:
        run.step()
        run.save(file)
        expected = run.step()
    with fast18b_pipeline(**args, resume=file) as resumed:
        assert resumed.step() == expected
    assert len(closed) == 2


def test_eval_drain_rejoins_full_grid(config, tmp_path):
    from schema14_headroom import Schedule
    from schema14_main import block_sizes
    schedule = Schedule(tmp_path, False)
    run = Pipeline([Lane(), Lane()], **config)
    run.workers = SimpleNamespace(groups=8, active_groups=8)
    request = tmp_path / "eval-test.request"
    request.touch()
    options = dict(guard=lambda: dict(ram=7, commit=14), schedule=schedule,
                   stop_requested=lambda: schedule.reason != "full")
    assert len(run.run_block(64, **options)) == 16
    assert run.workers.active_groups == 4 and run.clean
    assert next(block_sizes(run.run.version)) == 48
    run.save(tmp_path / "v16.pt")
    request.unlink()
    run.step(**options)
    assert run.workers.active_groups == 8
    restored = Pipeline([Lane(), Lane()], resume=tmp_path / "v16.pt", **config)
    restored.step()
    assert_identical(run.run.checkpoint(), restored.run.checkpoint())


def test_staged_initial_rollout(config, tmp_path):
    import json
    from hashlib import sha256
    from schema14_collect import FrozenBehavior
    from schema14_pilot import initial_batch
    from schema14_transport import _encode

    def fresh():
        return Pipeline([Lane(), Lane()], **config)

    src = fresh()
    behavior = FrozenBehavior.from_training(src.dll, src.run)
    for i, collector in enumerate(src.collectors):
        payload, size = _encode(collector.collect(4, behavior))
        meta = dict(manifest=src.manifest, digest=sha256(payload).hexdigest(),
                    raw=size, stream=collector.checkpoint())
        (tmp_path / f"{i}.z").write_bytes(payload)
        (tmp_path / f"{i}.json").write_text(json.dumps(meta))
    actual, expected = fresh(), fresh()
    assert initial_batch(actual, tmp_path, lambda i: None, lambda: None) == expected.step()
    assert actual.step() == expected.step()
    assert_identical(actual.run.checkpoint(), expected.run.checkpoint())
    with pytest.raises(ValueError, match="Initial collection"):
        initial_batch(actual, tmp_path, lambda i: None, lambda: None)
    (tmp_path / "0.z").write_bytes(b"bad")
    with pytest.raises(ValueError, match="staged shard"):
        initial_batch(fresh(), tmp_path, lambda i: None, lambda: None)
