"""Panel staging with public fixtures, no host or checkpoint."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

import schema15_kick_eval as panel
from schema15.export import export_actor
from schema15.model import Actor, SHAPES
from schema15.native_actor import DLL, NativeActor, Staged
from schema15.tests.fixtures import commands, event, fight, selector


@pytest.fixture
def game(monkeypatch, tmp_path):
    def reset(seed):
        state = event()
        return SimpleNamespace(done=False, state=state, actions=commands(state), steps=0)

    def init(self, stack):
        self.facts = panel.Facts()
        self.env = SimpleNamespace(reset=reset, event_state=lambda s: s, source=None)
        self.env.step = lambda action: SimpleNamespace(
            done=True, state={"decision": "game_over"}, steps=1, step_limit=False, won=True
        )

    monkeypatch.setattr(panel.StudentGame, "__init__", init)
    codec = SimpleNamespace(json=SimpleNamespace(encode=lambda x: json.dumps(x).encode()))
    monkeypatch.setattr(panel, "_codec", lambda: codec)
    monkeypatch.setattr(panel, "ARM", tmp_path)
    monkeypatch.setattr(panel, "guard", lambda: None)
    monkeypatch.setattr(panel.cross.ev, "guard", lambda: None)
    monkeypatch.setattr(panel, "stack", panel.ExitStack(), raising=False)
    monkeypatch.setattr(panel, "session", panel.StudentGame(panel.stack), raising=False)
    return panel.session


def test_play_uses_current_game_cache_and_retries_only_timeout(game, monkeypatch):
    caches = []
    stage = Staged.accelerated

    def capture(d, cache):
        assert cache is panel.session.cache
        caches.append(cache)
        return stage(d, cache)

    def predict(rows):
        row, = rows
        assert isinstance(row, Staged)
        return SimpleNamespace(legal=np.ones(1, bool), logits=np.zeros((1, row.input.menu)))

    monkeypatch.setattr(Staged, "accelerated", capture)
    monkeypatch.setattr(panel, "actors", {"ema": SimpleNamespace(predict=predict)}, raising=False)
    assert panel.play(("a", 0, "ema"))["routed"] == {"macro": 1}

    def fail(action):
        raise TimeoutError

    game.env.step = fail
    result = panel.play(("b", 1, "ema"))
    assert result["retries"] == 1 and result["routed"] == {"macro": 1}
    assert panel.session is not game
    assert len(caches) == len(set(map(id, caches))) == 3

    def disconnect(action):
        raise ConnectionError

    panel.session.env.step = disconnect
    with pytest.raises(ConnectionError):
        panel.play(("c", 2, "ema"))
    assert len(caches) == 4


def test_other_session_keeps_unstaged_decisions(game, monkeypatch):
    class OtherSession(panel.StudentGame):
        pass

    def predict(rows):
        d, = rows
        assert d.macro and not isinstance(d, Staged)
        return SimpleNamespace(legal=np.ones(1, bool), logits=np.zeros((1, len(d.menu))))

    monkeypatch.setattr(panel, "session", OtherSession(panel.stack))
    monkeypatch.setattr(panel, "actors", {"ema": SimpleNamespace(predict=predict)}, raising=False)
    assert panel.play(("a", 0, "ema"))["routed"] == {"macro": 1}


def test_play_rejects_bad_result(game, monkeypatch):
    result = SimpleNamespace(legal=np.ones(1, bool), logits=np.full((1, 2), np.nan))
    actor = SimpleNamespace(predict=lambda ds: result)
    monkeypatch.setattr(panel, "actors", {"ema": actor}, raising=False)
    with pytest.raises(ValueError, match="Invalid greedy logits"):
        panel.play(("a", 0, "ema"))
    result.legal[:] = False
    with pytest.raises(ValueError, match="Native mask drift"):
        panel.play(("b", 1, "ema"))


def test_staged_routes(game):
    macro = SimpleNamespace(predict=lambda rows: ("macro", rows[0]))
    combat = SimpleNamespace(predict=lambda rows: ("combat", rows[0]))
    router = panel.cross.Router(macro, combat, session=game)
    game.start("fixture", 0, True)
    for state, expected in ((fight(), "combat"), (event(), "macro")):
        d = panel.cross.project_student(state, commands(state), cache=game.cache, calculate=True)
        tag, staged = router.predict([d])
        assert tag == expected and isinstance(staged, Staged)
    assert router.counts == {"macro": 1, "combat": 1}


@pytest.mark.skipif(not DLL.exists(), reason="Requires built Schema 15 native actor")
def test_native_router_parity(game):
    with panel.torch.random.fork_rng(devices=[]):
        panel.torch.manual_seed(515)
        actor = NativeActor(export_actor(Actor(SHAPES[1]).eval(), bf16=True))
    router = panel.cross.Router(actor, actor, session=game)
    game.start("fixture", 0, True)
    for state in (fight(), event(), selector(32)):
        d = panel.cross.project_student(
            state, commands(state), mode=1, cache=game.cache, calculate=True
        )
        slow, fast = Staged(d), Staged.accelerated(d, game.cache)

        # Prior indices are local to each table. Compare the rows used by each node.
        def priors(row):
            table = row.arrays[7].view(np.float32).reshape(-1, 128)
            return np.vstack((table, np.zeros((1, 128))))[row.nodes["prior"]]

        np.testing.assert_array_equal(priors(slow), priors(fast))
        for field in slow.nodes.dtype.names:
            if field != "prior":
                np.testing.assert_array_equal(slow.nodes[field], fast.nodes[field])
        for i, (a, b) in enumerate(zip(slow.arrays, fast.arrays, strict=True)):
            if i not in (0, 7):
                assert a.tobytes() == b.tobytes()
        expected, actual = actor.predict([d]), router.predict([d])
        for field in ("logits", "probabilities", "legal"):
            np.testing.assert_array_equal(getattr(expected, field), getattr(actual, field))
    with pytest.raises(ValueError):
        router.predict([replace(d, refs=())])
