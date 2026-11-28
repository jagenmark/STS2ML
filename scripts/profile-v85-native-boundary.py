"""Measure RPC phases and sample the unchanged frozen host on four real v85 lobbies."""

import ctypes as ct
from ctypes import wintypes
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

VERIFY = runpy.run_path(str(Path(__file__).with_name("verify-v85-speedup.py")))
from sts2rl.native import NativeSession  # noqa: E402


def cpu_seconds(process):
    clocks = [wintypes.FILETIME() for _ in range(4)]
    if not ct.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(process._handle)), *(ct.byref(clock) for clock in clocks)):
        raise ct.WinError()
    return sum((clock.dwHighDateTime << 32) | clock.dwLowDateTime for clock in clocks[2:]) / 1e7


def main(trace_tool, output):
    trace_tool, output = Path(trace_tool).resolve(), Path(output).resolve()
    output.mkdir(exist_ok=True, parents=True)
    os.environ["DOTNET_ROOT"] = str(VERIFY["ARTIFACTS"] / "tools/dotnet")
    base_init, base_request, base_close = NativeSession.__init__, NativeSession._request, NativeSession.close
    report = []
    for position, (key, archived) in enumerate(VERIFY["load_reference"]()[:4]):
        times = Counter()
        counts = Counter()

        def read(session):
            start = perf_counter()
            line = session.responses.get(timeout=session.timeout)
            times["response_queue"] += perf_counter() - start
            start = perf_counter()
            result = json.loads(line)
            times["decode_json"] += perf_counter() - start
            return result

        def initialize(session, *args, **kwargs):
            start = perf_counter()
            base_init(session, *args, **kwargs)
            times["launch_ready"] += perf_counter() - start
            out = output / f"host-{position}.nettrace"
            with (output / f"trace-{position}.log").open("w", encoding="utf-8") as log:
                session.profile = subprocess.Popen([str(trace_tool), "collect", "--process-id", str(session.process.pid),
                                                    "--profile", "cpu-sampling", "--format", "Speedscope",
                                                    "--duration", "00:00:00:12", "--output", str(out)],
                                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)

        def request(session, command):
            label = command["cmd"]
            if label == "action" and command["action"] == "choose_option" and session._state.get("decision") == "rest_site":
                option = next(o for o in session._state["options"] if o["index"] == command["args"]["option_index"])
                label = "rest_smith" if option.get("option_id") == "SMITH" else "rest_non_smith"
            start = perf_counter()
            result = base_request(session, command)
            times[label] += perf_counter() - start
            counts[label] += 1
            return result

        def close(session):
            if session.closed or not hasattr(session, "profile"):
                return base_close(session)
            times["host_process_cpu"] += cpu_seconds(session.process)
            start = perf_counter()
            try:
                counts["dotnet_trace_exit"] = session.profile.wait(timeout=25)
            except subprocess.TimeoutExpired:
                session.profile.kill()
                counts["dotnet_trace_exit"] = session.profile.wait(timeout=5)
            finally:
                times["profile_stop"] += perf_counter() - start
                stop = perf_counter()
                base_close(session)
                times["shutdown"] += perf_counter() - stop
            log = (session.folder / "engine.log").read_bytes()
            counts["rest_200ms_log_markers"] = log.count(b"option chosen (non-Smith), waiting for action")

        with patch.multiple(NativeSession, __init__=initialize, _read=read, _request=request, close=close):
            receipt, rest = VERIFY["episode"](key, output)
        assert receipt["commands_sha256"] == archived["commands_sha256"], key
        report.append({"key": key, "seconds": receipt["seconds"] - times["profile_stop"],
                       "non_smith_rest_actions": rest, "timings": dict(times), "counts": dict(counts)})
    (output / "rpc-profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
