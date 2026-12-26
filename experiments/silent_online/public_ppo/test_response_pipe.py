"""Verify the opt-in private Windows RPC reader without launching a game."""

from bisect import bisect_left
import io
from itertools import accumulate
import json
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest

if sys.platform != "win32":
    pytest.skip("Windows overlapped pipe", allow_module_level=True)

import response_pipe as rpc


def simulated_pipe(chunks):
    pieces = iter(chunks)
    reader = rpc.ResponsePipe(None)
    reader._receive = lambda deadline: next(pieces, b"")
    return reader


def test_diagnostic_burst_and_pending_replies():
    burst = b"diagnostic line\n" * 8191
    tail = b'log\n{"next":true}\r\n'
    reader = simulated_pipe([burst + b"{}\n" + tail[:10], tail[10:]])
    assert reader.readline(5) == b"{}\n"
    assert reader.pending == tail[:10]
    assert reader.readline(5) == b'{"next":true}\r\n'
    assert reader.readline(5) is None


def test_every_split_across_diagnostics_and_replies():
    payload = b'trace{fake}\n {ignored}\r\n\n{"a":1}\r\nlog\n{"b":2}'
    for split in range(1, len(payload)):
        reader = simulated_pipe([payload[:split], payload[split:]])
        assert reader.readline(5) == b'{"a":1}\r\n', split
        assert reader.readline(5) == b'{"b":2}', split
        assert reader.readline(5) is None


def test_random_chunks_match_complete_stream_lines_and_pending_bytes():
    rng = random.Random(175)
    for case in range(1000):
        chunks = [
            bytes(rng.choices(b"{{}\r\n\n a\x00\xff", k=rng.randint(1, 16)))
            for _ in range(rng.randint(1, 20))
        ]
        reader = simulated_pipe(chunks)
        ends = list(accumulate(map(len, chunks)))
        data = b"".join(chunks)
        stream = io.BytesIO(data)
        for line in stream:
            if line.startswith(b"{"):
                assert reader.readline(5) == line, case
                pos = stream.tell()
                # The read containing the line ending must retain its exact tail.
                assert reader.pending == data[pos:ends[bisect_left(ends, pos)]], case
        assert reader.readline(5) is None, case
        assert reader.pending == b"", case


@pytest.mark.parametrize("final, expected", [
    (b"log{ignored}", None),
    (b'{"incomplete":', b'{"incomplete":'),
    (b"{}\n", b"{}\n"),
])
def test_bytewise_disconnect(final, expected):
    payload = b"trace{ignored}\n" + final
    reader = simulated_pipe(bytes([byte]) for byte in payload)
    assert reader.readline(5) == expected
    assert reader.readline(5) is None


def child(script):
    return rpc.BinaryReplies.Popen(
        [sys.executable, "-B", "-u", "-c", script],
        creationflags=subprocess.CREATE_NO_WINDOW,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", bufsize=1,
    )


def test_diagnostics_fragmented_utf8_and_multiple_replies():
    script = f"""
import sys
n = {rpc.BUFFER}
w = sys.stdout.buffer.write
w(b'trace' + b'x' * (2*n) + b'{{ignored}}\\n')
w(b'{{"name":"' + b'a' * (n-10) + b'\\xf0')
w(b'\\x9f\\x8c\\x8d"}}\\r\\n\\n{{"more":true}}\\n{{"last":7}}')
"""
    with child(script) as proc:
        pipe = proc.stdout
        assert list(pipe) == []  # The pinned bridge's text reader must leave this stream alone.
        assert json.loads(pipe.readline(5)) == {"name": "a" * (rpc.BUFFER - 10) + "🌍"}
        assert json.loads(pipe.readline(5)) == {"more": True}
        assert json.loads(pipe.readline(5)) == {"last": 7}
        assert pipe.readline(5) is None
        assert proc.wait(5) == 0
    assert pipe.handle is None
    pipe.close()


def test_timeout_cancels_pending_read_before_close():
    # Keep the child blocked on a separate pipe until cancellation is complete.
    with child("print('{}'); input(); print('{\"ok\":true}')") as proc:
        assert json.loads(proc.stdout.readline(5)) == {}
        try:
            with pytest.raises(TimeoutError, match=rpc.TIMEOUT):
                proc.stdout.readline(.025)
        finally:
            proc.stdin.write("finish\n")
            proc.stdin.flush()
        # The old operation may not consume the next bytes.
        assert json.loads(proc.stdout.readline(5)) == {"ok": True}
        assert proc.wait(5) == 0


def test_timeout_mid_reply_then_slow_writes_and_disconnect():
    script = r"""
import sys, time
w = sys.stdout.buffer.write
w(b'{}\ntrace\nmore\n{"partial":')
input()
for chunk in (b'log\ntrace\nwarning', b'{ignored}\n{', b'"ok":true}\r', b'\n{"last":'):
    time.sleep(.01)
    w(chunk)
"""
    with child(script) as proc:
        reader = proc.stdout
        assert reader.readline(5) == b"{}\n"
        # The child cannot finish this reply before the read is cancelled.
        with pytest.raises(TimeoutError, match=rpc.TIMEOUT):
            reader.readline(.05)
        proc.stdin.write("resume\n")
        proc.stdin.flush()
        assert reader.readline(5) == b'{"ok":true}\r\n'
        assert reader.readline(5) == b'{"last":'
        assert reader.readline(5) is None
        assert proc.wait(5) == 0


def test_single_deadline_and_preserved_errors(monkeypatch):
    pipe = rpc.ResponsePipe(None)
    pieces = iter([b"noise\n", b'{"a":', b'123}\n{"bad":}\n', b""])
    deadlines = []

    def reply(deadline):
        deadlines.append(deadline)
        return next(pieces)

    monkeypatch.setattr(pipe, "_receive", reply)
    session = SimpleNamespace(process=SimpleNamespace(stdout=pipe), timeout=1, _wire=json)
    read = rpc.private_reader(None, RuntimeError)
    assert read(session) == {"a": 123}
    assert len(deadlines) == 3 and len(set(deadlines)) == 1
    with pytest.raises(json.JSONDecodeError):
        read(session)
    with pytest.raises(RuntimeError, match="Native stdout closed"):
        read(session)


def test_pipe_setup_failure_keeps_pinned_text_reader(monkeypatch):
    def unavailable(**kwargs):
        raise OSError("no pipe")

    monkeypatch.setattr(rpc, "pipe", unavailable)
    with child("print('{}')") as proc:
        assert isinstance(proc.stdout, io.TextIOWrapper)
        read = rpc.private_reader(lambda session: session.process.stdout.readline(), RuntimeError)
        assert read(SimpleNamespace(process=proc)) == "{}\n"
        assert proc.wait(5) == 0


def test_failed_spawn_releases_both_handles(monkeypatch):
    import _winapi as win

    handles = []
    real_pipe = rpc.pipe

    def capture(**kwargs):
        handles.extend(real_pipe(**kwargs))
        return handles

    monkeypatch.setattr(rpc, "pipe", capture)
    with pytest.raises(FileNotFoundError):
        rpc.BinaryReplies.Popen(["not-an-executable-sts2ml-11888.exe"], stdout=subprocess.PIPE)
    assert len(handles) == 2
    for handle in handles:
        with pytest.raises(OSError):
            win.GetFileType(handle)
