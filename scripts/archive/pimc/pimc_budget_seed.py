"""Play one complete CPU-only budget comparison on two already opened hosts."""

import math

import psutil

import pimc_paired_budget as pb
from pimc_budget_report import VARIANTS, check_row
from pimc_budget_variants import routing


def _hosts(worker):
    if worker.game is None or len(worker.lanes) != 1:
        raise ValueError("Expected one episode host and one warmed search host")
    return worker.game._game.process, worker.lanes[0].game._game.process


def _clock(worker):
    hosts = _hosts(worker)
    if hosts[0].pid == hosts[1].pid:
        raise ValueError("Search and episode must have independent processes")
    try:
        processes = (psutil.Process(), *(psutil.Process(p.pid) for p in hosts))
    except psutil.Error as error:
        raise ValueError("Missing teacher CPU process") from error
    last = -1.

    def sample():
        nonlocal last
        if _hosts(worker) != hosts or any(host.poll() is not None for host in hosts):
            raise ValueError("PIMC process changed during the seed")
        try:
            total = sum(t.user + t.system for t in (p.cpu_times() for p in processes))
        except psutil.Error as error:
            raise ValueError("Cannot account for PIMC CPU time") from error
        if not math.isfinite(total) or total < 0 or total < last:
            raise ValueError("Invalid process CPU time")
        last = total
        return total

    return sample


def play(worker, variants, index, first):
    """Return one verified four-arm row. The caller owns retry and admission."""
    if tuple(variants) != VARIANTS or index < first:
        raise ValueError("Wrong pilot variants or seed range")
    order = pb.choose_order(VARIANTS, index - first)
    clock = _clock(worker)
    prefix = pb.v.PairedPrefix()
    arms = {}
    previous = worker.budget
    try:
        for name in ("policy", *order):
            policy = name == "policy"
            worker.budget = variants["default" if policy else name]
            kwargs = {"record": prefix} if policy else {"match": prefix}
            with routing(clock=clock) as audit:
                start = clock()
                arm = pb.one_episode(worker, index, **kwargs)
                for key, n in arm["skipped"].items():
                    if key.startswith("clone:") and n:
                        raise ValueError(f"Clone dropped during {index} / {name} ({key[:256]})")
                arm["cpu_seconds"] = clock() - start
            for root, receipt in zip(arm["roots"], audit, strict=True):
                root["audit"] = receipt
            arm["search_cpu_seconds"] = sum((r["cpu_seconds"] for r in audit), 0.)
            arms[name] = arm
    finally:
        worker.budget = previous
    row = dict(index=index, order=order, arms=arms, retries=[])
    check_row(row, order)
    return row
