"""Cross-check four PIMC-02 roots on cold processes in reverse rollout order."""
from contextlib import closing
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_quality_report as report

q = report.q


def check_case(i, row, pin, pause):
    import pimc_quality_eval as study
    import pimc_v2 as v

    job = q.read(q.outfile("capture", i), pin)
    check = lambda: q.guard(pause)
    q.guard(pause, starting=True)
    budget = q.base.initialize()["default"]
    with TemporaryDirectory(dir=q.LAB) as tmp, closing(v.Worker(
            q.base.MODEL, budget, Path(tmp), "below_normal")) as w:
        q.base.open_hosts(w)
        root, probs = q.load_root(w, job)
        choice, _, rounds, gate = v.search(root, probs, job["value"], budget, w.search_lanes(),
                                          w.inference, w.executor, w.profile, baseline=job["baseline"])
        # Round results key actions by integers. JSON always reloads them as
        # strings, where lexicographic sorting would put "10" before "2".
        q.require(choice == job["standard"] and json.loads(q.base.encode(rounds)) == job["rounds"]
                  and json.loads(q.base.encode(gate)) == job["gate"],
                  f"Different cold search {i}: {rounds!r} {gate!r} {job['rounds']!r} {job['gate']!r}")
        seeds = study.worlds(root, budget)
        moves, proof, work, audit = study.decide(w, root, probs, job, seeds, check)
        q.require({k: study.plan_name(p) for k, p in moves.items()} == row["moves"]
                  and work == row["work"] and q.base.encode(audit) == q.base.encode(row["audit"]),
                  "Decision changed")
        n = 0
        for world in reversed(range(study.WORLDS)):
            check()
            for plan in sorted(set(moves.values()), reverse=True):
                actual = study.follow(w, root, plan, seeds["holdout"][world], seeds["rng"][world], proof, check)
                expected = row["outcomes"][study.plan_name(plan)][world]
                q.require(expected == actual, f"Changed outcome at {i}, {world}, {plan}")
                n += 1
        return dict(case=i, stage=row["case"]["stage"], panel=row["case"]["panel"], verified=n)


def main():
    q.base.initialize()
    pause = q.base.PAUSE.read_bytes()
    q.require(pause.startswith(b"Manual pause requested at v21618") and q.capacity() >= 1, "Unavailable")
    q.guard(pause, starting=True)
    lock = q.LAB / "active.lock"
    lock.mkdir()
    try:
        rows, pins = report.load()
        # First available case per stage, alternating source panels.
        sample = [check_case(i, rows[i], pins["capture"], pause) for i in (0, 3, 4, 7)]
        q.require({s["stage"] for s in sample} == set(q.STAGES), "Missing stage")
        result = dict(results=pins["results"], cases=sample, code=q.base.t.digest(Path(__file__)))
        print(json.dumps(result, indent=2))
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
