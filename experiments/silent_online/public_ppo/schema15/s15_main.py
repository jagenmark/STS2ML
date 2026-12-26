"""Supervise a qualification arm or a bounded Phase 4 segment."""

import argparse
import os
from pathlib import Path
from contextlib import contextmanager


@contextmanager
def exclusive():
    import msvcrt
    from .overlap_runner import ROOT, isolated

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
    mode.add_argument("--live", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--init-from-student", type=Path)
    parser.add_argument("--optimizer", choices=("adam", "normuon"), default="adam")
    parser.add_argument("--normuon-lr", type=float, default=5e-5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--micro", type=int, choices=(256, 512), default=512)
    parser.add_argument("--updates", type=int, default=34)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.live:
        from .kickstart import LIVE

        if args.live.resolve() != LIVE or args.name or bool(args.init_from_student) == args.resume:
            parser.error(
                "Use the Phase 4 live path and exactly one of --init-from-student or --resume"
            )
        if (LIVE / "STOP").exists():
            parser.error("Live training paused")
        args.live = LIVE
        args.arm = 1
    elif (
        args.init_from_student
        or not args.name
        or not args.name.isidentifier()
        or (args.optimizer != "adam" and (args.qualify or args.arm == 3))
    ):
        parser.error("Expected an isolated run name and supported optimizer")
    if not 1 <= args.updates <= 256:
        parser.error("Expected an isolated run name and 1-256 updates")

    # Keep help and argument errors independent of the runner's dependencies.
    from .overlap_runner import ROOT, SHAPES, restart_gate, run

    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if args.qualify:
        from .watch import qualify

        qualify(args.name, args.micro, args.resume)
        return
    with exclusive():
        preflight = restart_gate()
        print("Preflight", preflight, flush=True)
        run(
            args.live or ROOT / args.name,
            (*SHAPES, None)[args.arm],
            args.micro,
            args.updates,
            args.resume,
            preflight=preflight,
            optimizer=args.optimizer,
            normuon_lr=args.normuon_lr,
            temperature=args.temperature,
            init_from_student=args.init_from_student,
            live=bool(args.live),
        )


if __name__ == "__main__":
    main()
