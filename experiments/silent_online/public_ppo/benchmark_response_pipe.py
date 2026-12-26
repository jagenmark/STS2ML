"""Time readline on one simulated Windows pipe read, excluding I/O and JSON parsing.

Run py -3.14 benchmark_response_pipe.py alongside each revision of response_pipe.py.
The benchmark pins only its own process to logical CPU 0.
"""

import ctypes
from statistics import median
from timeit import Timer

from response_pipe import ResponsePipe


def main():
    if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), 1):
        raise ctypes.WinError()
    diagnostic = b"diagnostic line\n"
    reply = b"{}\n"
    for lines, calls in ((0, 10000), (3, 10000), (1024, 20), (8191, 3)):
        payload = diagnostic * lines + reply
        reader = ResponsePipe(None)
        reader._receive = lambda deadline, data=payload: data
        if reader.readline(5) != reply or reader.pending:
            raise RuntimeError("Unexpected reply or unread data")
        timer = Timer("reader.readline(5)", globals={"reader": reader})
        samples = timer.repeat(repeat=11, number=calls)
        print(f"{lines:4} diagnostics, {len(payload):6} bytes: "
              f"{median(samples) * 1e6 / calls:9.3f} us/reply (median of 11 x {calls})")


if __name__ == "__main__":
    main()
