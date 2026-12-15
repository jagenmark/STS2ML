"""Run one private CPU worker twice from the same in-fight boundary."""
from functools import partial
import json
import os
import tempfile
import sys
import psutil

from human_pool_check import MAIN, ROOT, Lane, sampled_picker, vocabulary, check_other_jobs


def main():
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    tag = json.loads((MAIN/"watch-state.json").read_bytes())["tag"]

    def guard():
        w = json.loads((MAIN/"watch-state.json").read_bytes())
        if (w["tag"] != tag or w["status"] != "healthy" or (MAIN/"STOP").exists()
                or psutil.virtual_memory().available < 5.5*2**30 or psutil.disk_usage(".").free < 19*2**30):
            raise RuntimeError("Yield to main")
        check_other_jobs()

    guard()
    from schema14_main import configure_practice
    from schema14_collect import FrozenBehavior, _digest
    from schema14_human_pool import VERSION, RESET_VERSION
    from test_schema14_cpu import _job
    configure_practice()
    os.environ.update(STS2_S14_BANK="silent-mix-v2", STS2_S14_HUMAN=RESET_VERSION if "reset" in sys.argv else VERSION)
    vocab, _ = vocabulary()
    actor, contract, dll = sampled_picker(vocab, worker=True)
    behavior = FrozenBehavior(actor, 11264, "fixture", _digest(vocab))
    shells = json.loads((ROOT/"shells-v11712.json").read_bytes())
    payload = next(p for g,p in shells if g[:2] == [1,"Monster"])

    def run(streams, gen, n):
        guard()
        with tempfile.TemporaryDirectory() as work:
            tickets = [(f"mix/{gen}/0/{j}", 0, payload, "mix", None, 0, 0, 0) for j in range(8)]
            return _job(dll, contract, behavior, streams, gen, n, indices=(0,), reports=[],
                        tickets=tickets, factory=partial(Lane.fast18b, work, combat_v2=True, desktop=True))

    _, streams = run({}, 11712, 2)
    assert streams[0]["practice"]["active"]["human_source"]
    a = run(streams, 11713, 36)
    b = run(streams, 11713, 36)
    assert a == b
    print("Matching human worker continuation", a[0])


if __name__ == "__main__":
    main()
