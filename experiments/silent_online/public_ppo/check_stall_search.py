"""Audit the private teacher and all legal opening moves at a verified stalled combat."""

import argparse
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from decision_panel import ready
from expert_search import bind, budget, setup, teach
from expert_stream import read_slot
from pimc_budget_probe import Panel
import pimc_v2 as v
from policy_pilot import MAIN, digest, read, write


SALT = "s13-turns-independent"


def summarize(outcomes, moves, worlds):
    if moves < 2 or worlds < 1 or len(outcomes) != moves * worlds:
        raise ValueError("Incomplete paired moves")
    result = []
    for i in range(moves):
        arm = outcomes[i::moves]
        result.append(dict(action=i, cleared=sum(x["cleared"] for x in arm),
                           resolved=sum(x["resolved"] for x in arm),
                           mean_score=fmean(x["score"] for x in arm),
                           hp=fmean(x["hp"] for x in arm), steps=sum(x["steps"] for x in arm)))
    return result


def run(args):
    out = args.out.resolve()
    if out.is_relative_to(MAIN.parent) or out.exists() or out.suffix != ".json":
        raise ValueError("Use a new private report path")
    proof = read(args.audit)
    audit = proof["settings"]
    path = args.audit.with_suffix(".z")
    sha = digest(args.checkpoint)
    if (audit.get("question") != digest(path) or args.checkpoint.name != audit["continuation"]
            or audit["models"][args.checkpoint.name] != sha or args.worlds < 1):
        raise ValueError("Use the original question and the continuation checkpoint")
    job = read_slot(path)
    cfg = setup(args.checkpoint, args.runtime)
    if cfg.get("policy_options", {}) != audit["policy_options"]:
        raise ValueError("Different menu from the audited fight")
    cfg.update(audit=digest(args.audit), question=digest(path), checkpoint=sha,
               code=digest(Path(__file__)), panel=digest(Path(__file__).with_name("pimc_budget_probe.py")),
               worlds=args.worlds, salt=SALT)
    from ppo_actor import distribution

    out.parent.mkdir(parents=True, exist_ok=True)
    if not ready(out.parent, args.min_gib):
        raise InterruptedError("Not enough memory or stopped")
    with TemporaryDirectory() as work, closing(v.Worker(args.checkpoint, budget(), Path(work), "below_normal")) as worker:
        root = bind(worker, job)
        (logits, _, _), = worker.inference.run([root.row])
        policy = proof["estimates"][args.checkpoint.name + "/ema"]["choice"]
        if distribution(logits).tolist() != policy["p"]:
            raise ValueError("Search and training actors disagree on the initial policy")
        # No change to eligibility, candidate count, priors or confirmation.
        answer, _ = teach(worker, job, int(args.checkpoint.stem.removeprefix("v")), sha, prune=True)
        seeds = [v.world_seed(SALT, root.digest, i) for i in range(args.worlds)]
        teachers = {v.world_seed(worker.budget.experiment_salt, root.digest, i) for i in range(6)}
        if not teachers.isdisjoint(seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Teacher and measurement worlds must be distinct")
        trials = {}
        pairs = [(a, seed) for seed in seeds for a in range(len(logits))]
        for turns in (1, 2, 4, 8):
            if not ready(out.parent, args.min_gib):
                raise InterruptedError("Not enough memory or stopped")
            # Deliberately measure even the moves that would not be searched.
            outcomes = Panel(worker, root).simulate(pairs, replace(worker.budget, rollout_turns=turns))
            trials[turns] = summarize(outcomes, len(logits), args.worlds)
    write(out, dict(settings=cfg, active=answer, turns=trials))
    print(answer["reason"], {t: [x["cleared"] for x in row] for t, row in trials.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "audit", "checkpoint"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--runtime", type=Path, default=v.RUNTIME)
    cli.add_argument("--worlds", type=int, default=8)
    cli.add_argument("--min-gib", type=float, default=6.4)
    run(cli.parse_args())
