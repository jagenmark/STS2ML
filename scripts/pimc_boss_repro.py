"""Private, read-only replay of one interrupted PIMC-03 comparison.

Never append a diagnostic game to the interrupted experiment. Use the same
host lifetime, policy prefix and search order. Trace public states at the
suspect decision and let the original mismatch exception stop that attempt.
"""

import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_boss_panel as panel
from pimc_boss_report import PROTOCOL_SHA

q, base, require = panel.q, panel.base, panel.require
LAB = base.t.ART / "pimc-boss-v22016-prefix"
TARGET = 6750664
STEP = 482


def preceding():
    indices = panel.indices()
    at = indices.index(TARGET)
    return indices[at - at % 12 : at]


def differences(x, y, path=""):
    """Keep enough public field names and values to locate a mismatch."""
    if type(x) is not type(y):
        yield (path, type(x).__name__, type(y).__name__)
    elif isinstance(x, dict):
        for k in sorted(x.keys() | y.keys()):
            if k not in x or k not in y:
                yield (f"{path}.{k}", k in x, k in y)
            else:
                yield from differences(x[k], y[k], f"{path}.{k}")
    elif isinstance(x, list):
        if len(x) != len(y):
            yield (f"{path}.length", len(x), len(y))
        for i, (a, b) in enumerate(zip(x, y)):
            yield from differences(a, b, f"{path}[{i}]")
    elif x != y:
        yield (path, str(x)[:96], str(y)[:96])


def shot(game, step, prediction):
    import pimc_v2 as v
    from rollout import snapshot_memory
    from ppo_actor import distribution

    _, _, (logits, _, _) = prediction
    board = game._state
    return json.loads(
        json.dumps(
            dict(
                step=step,
                phase=game.phase,
                location=list(game.progress())[:3],
                wire=game._game._observation_digest(),
                board=board,
                memory=snapshot_memory(game),
                actions=v.actions_signature(game._pending[1]),
                previous=game._game.history[-4:],
                policy=distribution(logits).tolist(),
            ),
            ensure_ascii=False,
            default=str,
        )
    )


def replay(worker, variants, i, check, trace=False):
    import pimc_v2 as v

    prefix = v.PairedPrefix()
    frames, metadata, arms = {}, {}, {}
    original_step = worker.policy_step
    original_compare = v.check_pair_prefix
    mismatch = {}

    def compare(seed, step, entry, match):
        if step >= len(match) or entry != match[step]:
            mismatch.update(
                step=step,
                reference_length=len(match),
                observed=list(map(str, entry)),
                expected=list(map(str, match[step])) if step < len(match) else None,
            )
        return original_compare(seed, step, entry, match)

    def inspect(game, step, record, match):
        if step % 128 == 0:
            check()
        pred = original_step(game, step, record, match)
        if abs(step - STEP) <= 1:
            frames[key, step] = shot(game, step, pred)
        return pred

    if trace:
        worker.policy_step = inspect
        v.check_pair_prefix = compare
    try:
        for key in panel.order(i):
            check()
            worker.profile.samples.clear()
            worker.budget = variants["standard" if key == "policy" else key]
            kwargs = dict(record=prefix) if key == "policy" else dict(match=prefix)
            try:
                receipt, roots, skipped, _ = worker.episode(i, **kwargs)
            except v.PairDiverged as exc:
                if i != TARGET:
                    raise
                info = dict(result="diverged", arm=key, error=str(exc), completed_arms=list(arms))
                if trace:
                    info["signature"] = mismatch
                    info["comparison"] = {}
                    for t in (STEP - 1, STEP, STEP + 1):
                        a, b = frames.get(("policy", t)), frames.get((key, t))
                        if a is not None and b is not None:
                            info["comparison"][str(t)] = dict(
                                phase=a["phase"],
                                location=a["location"],
                                before=base.checksum(a),
                                after=base.checksum(b),
                                changes=list(differences(a, b))[:20],
                            )
                return info
            summary = [
                dict(
                    step=r["step"],
                    fight=list(r["fight"]),
                    stage=r["boss_stage"],
                    digest=r["digest"],
                    baseline=int(r["baseline"]),
                    choice=int(r["choice"]),
                    reason=r["switch_gate"]["reason"],
                    trees=sum(len(x["candidates"]) * len(x["world_indices"]) for x in r["rounds"]),
                )
                for r in roots
            ]
            arms[key] = dict(receipt=receipt, roots=summary, skipped=skipped)
            if trace:
                fr = frames.get((key, STEP))
                metadata[key] = (
                    dict(
                        frame=base.checksum(fr),
                        location=fr["location"],
                        phase=fr["phase"],
                        wire=fr["wire"],
                    )
                    if fr
                    else None
                )
        row = dict(index=i, order=list(panel.order(i)), arms=arms)
        panel.verify(row)
        if i != TARGET:
            saved = q.read(panel.out(i), PROTOCOL_SHA)
            del saved["pin"]
            require(row == saved, f"Earlier triple changed at {i}")
        return dict(
            result="matched",
            checksum=base.checksum(row),
            frames=metadata,
            interventions={
                k: [r["step"] for r in a["roots"] if r["baseline"] != r["choice"]]
                for k, a in arms.items()
            },
        )
    finally:
        if trace:
            worker.policy_step = original_step
            v.check_pair_prefix = original_compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument(
        "--warm", action="store_true", help="Also reconstruct the nine preceding games"
    )
    args = parser.parse_args()
    require(args.until.tzinfo is not None, "UTC offset required")
    until = args.until.timestamp() - 60
    require(
        time.time() > q.LIMIT + 180 and until > time.time(),
        "Use a future, independently coordinated window",
    )
    variants = panel.plan()
    import pimc_v2 as v
    import psutil

    pause = base.PAUSE.read_bytes()
    require(
        pause.startswith(b"Manual pause requested") and q.capacity() == 6,
        "Need the original idle machine",
    )
    require(
        (panel.LAB / "STOP").exists()
        and not (panel.LAB / "active.lock").exists()
        and not panel.out(TARGET).exists()
        and not any(
            (p.info["name"] or "").lower() == "dotnet.exe" for p in psutil.process_iter(["name"])
        ),
        "Other host or changed diagnostic",
    )
    require(base.checksum(panel.manifest()) == PROTOCOL_SHA, "Original PIMC-03 inputs required")

    def check():
        disk, ram, commit = base.resources()
        if base.PAUSE.read_bytes() != pause or disk < 23.59 or min(ram, commit) < 7.45:
            raise q.Paused("Main pause or headroom changed")
        if time.time() >= until or (LAB / "STOP").exists():
            raise q.Paused("Diagnostic window ended")

    check()
    LAB.mkdir(exist_ok=True)
    require(LAB.resolve() == LAB, "Unexpected output path")
    out = LAB / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir()
    for mode in ["cold", "warm"] if args.warm else ["cold"]:
        check()
        before = preceding() if mode == "warm" else []
        with (
            TemporaryDirectory(dir=out) as tmp,
            closing(
                v.Worker(base.MODEL, variants["standard"], Path(tmp), "below_normal")
            ) as worker,
        ):
            base.open_hosts(worker)
            for i in before:
                replay(worker, variants, i, check)
            result = replay(worker, variants, TARGET, check, trace=True)
        result.update(protocol=PROTOCOL_SHA, seed=TARGET, preceding=before, mode=mode)
        base.publish(out / f"{mode}.json", result)
        print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
