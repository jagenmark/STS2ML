"""Student dispatch and native staging on synthetic public decisions only."""

from dataclasses import replace
import json
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

import schema15_eval_milestone as milestone
from schema15_crossover import Router, Trace
from schema15 import distill_eval as screen
from schema15.distill_collect import Dual
from schema15.dual_menu import Addresses
from schema15.native_actor import NativeActor, Prepared, Staged
from schema15.tests.fixtures import event, fight, selector, view


@pytest.mark.parametrize("run", [milestone.run_game, screen.game])
def test_current_episode_cache_and_failures(monkeypatch, run):
    dual = object.__new__(Dual)
    student = object.__new__(NativeActor)
    d = view(event())
    frame = SimpleNamespace(steps=1, done=False, state={})
    end = SimpleNamespace(
        steps=2, done=True, step_limit=False, won=True, state={"decision": "game_over"}
    )
    caches = []

    def start(seed, idx, *, evaluate):
        assert evaluate
        dual.cache = object.__new__(Addresses)
        caches.append(dual.cache)
        return frame

    dual.start = start
    dual.observe = Mock(return_value=(None, None, d))
    dual.step = Mock(return_value=end)
    stage = Mock(return_value=object())
    monkeypatch.setattr(Staged, "accelerated", stage)
    result = SimpleNamespace(legal=np.ones((1, 2), bool), logits=np.array([[0.0, 1.0]]))
    student.predict = Mock(return_value=result)
    for i in range(2):
        run(dual, student, "seed", i)
    assert stage.call_args_list == [call(d, cache) for cache in caches]
    assert student.predict.call_args_list == [call([stage.return_value])] * 2
    assert dual.step.call_args_list == [call(d.bindings[1])] * 2

    dual.step.reset_mock()
    result.legal[0, 0] = False
    with pytest.raises(ValueError, match="Native mask drift"):
        run(dual, student, "seed", 2)
    result.legal[:] = True
    result.logits[0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid greedy logits"):
        run(dual, student, "seed", 3)
    student.predict.side_effect = TimeoutError("disconnect")
    with pytest.raises(TimeoutError, match="disconnect"):
        run(dual, student, "seed", 4)
    dual.step.assert_not_called()
    student.predict.reset_mock()
    dual.observe.side_effect = ConnectionError("disconnected")
    with pytest.raises(ConnectionError, match="disconnected"):
        run(dual, student, "seed", 5)
    student.predict.assert_not_called()


def test_teacher_bypasses_student_staging(monkeypatch):
    dual = object.__new__(Dual)
    d = view(event())
    dual.start = Mock(return_value=SimpleNamespace(steps=1, done=False))
    dual.observe = Mock(return_value=(None, "batch", d))
    dual.teacher = Mock()
    dual.teacher.actor.forward.return_value = {"logits": np.array([1.0, 0.0])}
    dual.step = Mock(
        return_value=SimpleNamespace(
            done=True, step_limit=False, state={"decision": "game_over"}, won=True
        )
    )
    predict = Mock(side_effect=AssertionError("Unexpected student prediction"))
    monkeypatch.setattr(screen, "predict_student", predict)
    assert screen.game(dual, None, "seed", 0)
    dual.teacher.actor.forward.assert_called_once_with("batch")
    dual.step.assert_called_once_with(d.bindings[0])


def test_unsupported_objects_receive_original_decision(monkeypatch):
    class OtherActor(NativeActor):
        pass

    class OtherCache(Addresses):
        pass

    class OtherDual(Dual):
        @property
        def cache(self):
            raise AssertionError("Unexpected cache lookup")

    stage = Mock(side_effect=AssertionError("Unexpected staging"))
    monkeypatch.setattr(Staged, "accelerated", stage)
    d = object()
    dual = object.__new__(Dual)
    actor = object.__new__(NativeActor)

    def check(owner, student):
        student.predict = Mock()
        assert screen.predict_student(owner, student, d) is student.predict.return_value
        student.predict.assert_called_once_with([d])

    check(dual, actor)
    for cache in (None, object.__new__(OtherCache), Mock(spec=Addresses)):
        dual.cache = cache
        check(dual, actor)
    dual.cache = object.__new__(Addresses)
    check(object.__new__(OtherDual), actor)
    check(Mock(spec=Dual, cache=dual.cache), actor)
    check(dual, Mock(spec=NativeActor))
    check(dual, object.__new__(OtherActor))
    check(Trace(dual), actor)
    router = Router(actor, None)
    actor.predict.reset_mock()
    decision = view(event())
    screen.predict_student(dual, router, decision)
    actor.predict.assert_called_once_with([decision])
    assert router.counts["macro"] == 1


@pytest.fixture
def native_pair():
    if sys.platform != "win32" or not shutil.which("g++"):
        pytest.skip("Windows CPython and g++ required")
    dual = object.__new__(Dual)
    dual.cache = Addresses(json.dumps)
    actor = object.__new__(NativeActor)
    actor.bind = Mock(side_effect=lambda batch: SimpleNamespace(run=lambda: batch.rows[0]))
    return dual, actor


@pytest.mark.parametrize("state", [fight, event, selector])
def test_prepared_parity(native_pair, state):
    dual, actor = native_pair
    d = view(state(), cache=dual.cache, calculate=True)
    if state is fight:
        # Force equal StaticPrior values into separate objects, even on cache hits.
        def clone(row):
            return replace(
                row,
                prior=replace(row.prior) if row.prior is not None else None,
                children=tuple(clone(child) for child in row.children),
            )

        d = replace(d, board=tuple(map(clone, d.board)))
    (expected,) = Prepared([d]).rows

    def priors(row):
        table = row.arrays[7].view(np.float32).reshape(-1, 128)
        return [None if i == -1 else table[i].tobytes() for i in row.nodes["prior"]]

    # Native prior slots may repeat equal priors held by distinct objects.
    if state is fight:
        values = [p for p in priors(expected) if p is not None]
        assert len(values) > len(set(values))
    for _ in range(2):
        actual = screen.predict_student(dual, actor, d)
        for name in ("records", "fields", "tags", "board", "menu", "mode", "macro"):
            assert getattr(expected.input, name) == getattr(actual.input, name)
        for name in expected.nodes.dtype.names:
            if name != "prior":
                assert expected.nodes[name].tobytes() == actual.nodes[name].tobytes()
        assert priors(expected) == priors(actual)
        for i in (1, 2, 3, 4, 5, 6, 8, 9):
            assert expected.arrays[i].tobytes() == actual.arrays[i].tobytes()


def test_warm_cache_rejects_malformed_decisions(native_pair):
    dual, actor = native_pair
    d = view(selector(), cache=dual.cache, calculate=True)
    screen.predict_student(dual, actor, d)
    actor.bind.reset_mock()
    for bad in (
        replace(d, refs=d.refs[:-1] + ((len(d.board), -1),)),
        replace(d, refs=d.refs[:-1] + ((0, 0),)),
        replace(d, bindings=d.bindings[:-1]),
        replace(d, event_bias=d.event_bias[:-1] + (np.nan,)),
        replace(d, mode=2),
    ):
        with pytest.raises(ValueError):
            Prepared([bad])
        with pytest.raises(ValueError):
            screen.predict_student(dual, actor, bad)
    actor.bind.assert_not_called()
