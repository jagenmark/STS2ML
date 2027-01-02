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
    parser.add_argument("--mode", choices=("legacy", "scratch"), default="legacy")
    parser.add_argument("--practice-lanes", type=int, choices=(0, 6))
    parser.add_argument("--effective-rows", type=int, choices=(4096, 8192))
    parser.add_argument("--init-from-student", type=Path)
    parser.add_argument("--optimizer", choices=("adam", "normuon"))
    parser.add_argument("--normuon-lr", type=float)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--micro", type=int, choices=(256, 512), default=512)
    parser.add_argument("--updates", type=int, default=34)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--desktop", action="store_true")
    parser.add_argument("--desktop-groups", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    scratch = args.mode == "scratch"
    if scratch:
        if (
            not args.live
            or args.init_from_student
            or args.micro != 512
            or args.optimizer not in (None, "normuon")
            or args.normuon_lr not in (None, 2e-4)
            or args.temperature != 1.0
        ):
            parser.error("Scratch requires live NorMuon at 2e-4, temperature 1 and micro 512")
        args.optimizer, args.normuon_lr = "normuon", 2e-4
    else:
        if args.practice_lanes is not None or args.effective_rows is not None:
            parser.error("Curriculum and effective row overrides require --mode scratch")
        args.optimizer = args.optimizer or "adam"
        if args.normuon_lr is None:
            args.normuon_lr = 5e-5
    if args.live:
        from .kickstart import LIVE

        if (
            args.live.resolve() != LIVE
            or args.name
            or (not scratch and bool(args.init_from_student) == args.resume)
        ):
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
        target_dir = args.live or ROOT / args.name
        if args.desktop:
            from .desktop_runner import desktop_restart_gate, run_desktop

            preflight = desktop_restart_gate(target_dir)
            print("Desktop preflight", preflight, flush=True)
            run_desktop(
                target_dir,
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
                shuffle_chunk=8 if scratch else 512,
                effective_rows=(args.effective_rows or 4096) if scratch else 8192,
                practice_lanes=(args.practice_lanes or 0) if scratch else 6,
                desktop_groups=args.desktop_groups,
            )
            return
        preflight = restart_gate()
        print("Preflight", preflight, flush=True)
        run(
            target_dir,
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
            shuffle_chunk=8 if scratch else 512,
            effective_rows=(args.effective_rows or 4096) if scratch else 8192,
            practice_lanes=(args.practice_lanes or 0) if scratch else 6,
        )


if __name__ == "__main__":
    main()
