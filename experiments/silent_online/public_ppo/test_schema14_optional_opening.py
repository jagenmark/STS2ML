import pytest


def test_optional_shiv_prefix_only():
    from schema14_env import _Fast18b
    message = ("Action 'play_card' failed: InvalidOperationException: "
               "Card CARD.SHIV (46914441) could not be found in combat ID database!")
    host = object.__new__(_Fast18b)
    closed = []
    host.close = lambda: closed.append(True)
    host._pending = False
    host._read = lambda: dict(type="error", message=message)
    assert host._receive(optional_opening=True) is None
    assert host._pending is None and not closed
    for optional, pending, kind, text in [
            (False, False, "error", message),
            (True, True, "error", message),
            (True, False, "save_error", message),
            (True, False, "error", message.replace("SHIV", "UNKNOWN")),
            (True, False, "error", message + " integrity failure")]:
        host._pending = pending
        host._read = lambda: dict(type=kind, message=text)
        with pytest.raises(RuntimeError):
            host._receive(optional_opening=optional)
        assert closed.pop()
