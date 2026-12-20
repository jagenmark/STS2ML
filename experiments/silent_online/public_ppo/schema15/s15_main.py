"""Run one isolated benchmark arm through a supervisor."""

import argparse
import os
from contextlib import contextmanager
from .overlap_runner import ROOT, SHAPES, run, restart_gate, isolated


@contextmanager
def exclusive():
    import msvcrt

    isolated()
    with (ROOT / "watch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", type=int, choices=range(4))
    mode.add_argument("--qualify", action="store_true")
    parser.add_argument("--name", required=True)
    parser.add_argument("--micro", type=int, choices=(256, 512), default=512)
    parser.add_argument("--updates", type=int, default=34)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.name.isidentifier() or not 1 <= args.updates <= 256:
        parser.error("Expected an isolated run name and 1-256 updates")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.qualify:
        from .watch import qualify

        qualify(args.name, args.micro, args.resume)
        return
    with exclusive():
        preflight = restart_gate()
        print("Preflight", preflight, flush=True)
        run(
            ROOT / args.name,
            (*SHAPES, None)[args.arm],
            args.micro,
            args.updates,
            args.resume,
            preflight=preflight,
        )


if __name__ == "__main__":
    main()
