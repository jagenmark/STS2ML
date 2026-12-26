import itertools

import pytest

from sts2rl import native


def selection(size, lo, hi):
    return dict(decision="card_select", min_select=lo, max_select=hi,
                cards=[dict(index=3 * i + 2) for i in reversed(range(size))])


@pytest.mark.parametrize("size,lo,hi", [(10, 0, 10), (1024, 1, 1), (11, 10, 20), (1025, 1025, 1025)])
def test_exact_actions(size, lo, hi):
    state = selection(size, lo, hi)
    snapshot = native.digest(state)
    indices = [card["index"] for card in state["cards"]]
    expected = []
    for k in range(lo, min(hi, size) + 1):
        for chosen in itertools.combinations(indices, k):
            kind = "select_cards" if chosen else "skip_select"
            args = {"indices": ",".join(map(str, chosen))} if chosen else {}
            expected.append(native.Action(native.digest([kind, args])[:20], kind, args, snapshot))
    assert native.legal_actions(state) == expected


@pytest.mark.parametrize("size,lo,hi", [(1024, 0, 1), (11, 0, 11), (46, 0, 2), (4096, 2048, 2048)])
def test_reject_before_action_digests(monkeypatch, size, lo, hi):
    state = selection(size, lo, hi)
    calls = []
    digest = native.digest

    def checked(value):
        assert value is state
        calls.append(value)
        return digest(value)

    monkeypatch.setattr(native, "digest", checked)
    if size > 1024:
        monkeypatch.setattr(native.math, "comb", lambda *args: pytest.fail("huge coefficient"))
    with pytest.raises(native.NativeError, match="^Selection requires a sequential decoder; no truncation$"):
        native.legal_actions(state)
    assert calls == [state]


class Unprintable(int):
    def __str__(self):
        raise ValueError("unexpected index")


def test_malformed_selection():
    with pytest.raises(native.NativeError, match="Invalid selection bounds"):
        native.legal_actions(selection(11, -1, 11))
    with pytest.raises(TypeError):
        native.legal_actions(selection(11, 0.0, 11))
    state = selection(11, 0, 11)
    state["cards"][0]["index"] = Unprintable(5)
    with pytest.raises(ValueError, match="unexpected index"):
        native.legal_actions(state)


@pytest.mark.parametrize("field,value", [
    ("min_select", False),
    pytest.param("max_select", Unprintable(12), id="clamped-int-subclass"),
    ("index", True),
    ("index", "3"),
])
def test_unusual_values_keep_loop_guard(monkeypatch, field, value):
    state = selection(11, 0, 11)
    target = state["cards"][0] if field == "index" else state
    target[field] = value
    digest = native.digest
    calls = 0

    def counted(item):
        nonlocal calls
        calls += 1
        return digest(item)

    monkeypatch.setattr(native, "digest", counted)
    with pytest.raises(native.NativeError, match="no truncation"):
        native.legal_actions(state)
    assert calls == 1 + 1025
