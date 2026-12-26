"""Synchronous calls with a cancellable Windows pipe for the private Schema 13 bridge.

One command is in flight per game. Its caller owns the reply, even if the lane
migrates to a different thread between calls. The pinned bridge still owns the
handshake, request checks, process lifetime and error recovery.
"""

import _winapi as win
from asyncio.windows_utils import pipe
import math
import msvcrt
import os
import subprocess
from time import monotonic


BUFFER = 128 * 1024
TIMEOUT = "Native RPC deadline exceeded"
JSON_START = ord("{")


class ResponsePipe:
    """Own the parent read handle. Drain any cancelled operation before closing."""

    def __init__(self, handle):
        self.handle = handle
        self.pending = b""

    def __iter__(self):
        # The pinned bridge always starts a text reader. It must not also
        # consume replies from a lane whose _read calls readline directly.
        return iter(())

    def close(self):
        if self.handle is not None:
            win.CloseHandle(self.handle)
            self.handle = None
        self.pending = b""

    def _receive(self, deadline):
        if monotonic() >= deadline:
            raise TimeoutError(TIMEOUT)
        try:
            op, status = win.ReadFile(self.handle, BUFFER, True)
            if status == win.ERROR_IO_PENDING:
                try:
                    ms = math.ceil((deadline - monotonic()) * 1000)
                    if ms <= 0 or win.WaitForSingleObject(op.event, min(ms, 0xFFFFFFFE)) == win.WAIT_TIMEOUT:
                        raise TimeoutError(TIMEOUT)
                except BaseException:
                    op.cancel()
                    op.GetOverlappedResult(True)
                    raise
            count, error = op.GetOverlappedResult(True)
        except BrokenPipeError:
            return b""
        if error in (win.ERROR_BROKEN_PIPE, win.ERROR_NO_DATA):
            return b""
        if error:
            raise OSError(error, "Native pipe read failed")
        return op.getbuffer() if count else b""

    def readline(self, timeout):
        """Collect one JSON line across reads, skipping whole diagnostic lines."""
        deadline = monotonic() + timeout
        data, self.pending = self.pending, b""
        fragments = []
        in_diagnostic = False
        while True:
            if not data:
                data = self._receive(deadline)
                if not data:
                    # TextIOWrapper also returns an unterminated final line.
                    return b"".join(fragments) if fragments else None
            start = 0
            if not fragments and (in_diagnostic or data[0] != JSON_START):
                # Skip diagnostics in one scan. A brace at the next read boundary
                # only starts a reply if this read ended on a newline.
                marker = data.find(b"\n{")
                if marker < 0:
                    in_diagnostic = not data.endswith(b"\n")
                    data = b""
                    continue
                start = marker + 1
            end = data.find(b"\n", start)
            if end < 0:
                fragments.append(data[start:])
                data = b""
                continue
            end += 1
            self.pending = data[end:]
            if not fragments:
                return data[start:end]
            fragments.append(data[start:end])
            return b"".join(fragments)


class BinaryReplies:
    """Replace only the constructor's subprocess binding, keeping stdin as text."""

    PIPE = subprocess.PIPE
    CREATE_NO_WINDOW = subprocess.CREATE_NO_WINDOW

    @staticmethod
    def Popen(*args, stdout, **kwargs):
        if stdout != subprocess.PIPE:
            raise ValueError("Expected private native stdout")
        try:
            rd, wr = pipe(overlapped=(True, False), bufsize=BUFFER)
        except OSError:
            # Fall back only before launch. Never retry a half-applied request.
            return subprocess.Popen(*args, stdout=stdout, **kwargs)
        try:
            try:
                fd = msvcrt.open_osfhandle(wr, os.O_WRONLY | os.O_BINARY)
            except BaseException:
                win.CloseHandle(wr)
                raise
            try:
                process = subprocess.Popen(*args, stdout=fd, **kwargs)
            finally:
                os.close(fd)
        except BaseException:
            win.CloseHandle(rd)
            raise
        process.stdout = ResponsePipe(rd)
        return process


def private_reader(text_read, native_error):
    def read(self):
        stream = self.process.stdout
        if not isinstance(stream, ResponsePipe):
            return text_read(self)
        line = stream.readline(self.timeout)
        if line is None:
            raise native_error("Native stdout closed")
        return self._wire.loads(line)

    return read
