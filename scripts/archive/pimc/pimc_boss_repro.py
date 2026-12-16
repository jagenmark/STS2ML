"""Private, read-only replay of one interrupted PIMC-03 comparison.

Never append a diagnostic game to the interrupted experiment. Use the same
host lifetime, policy prefix and search order. Trace public states at the
suspect decision and let the original mismatch exception stop that attempt.
"""

import argparse
from collections import Counter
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
import pimc_private_inputs as inputs
import pimc_repro_guard as shared
from pimc_boss_report import PROTOCOL_SHA

q, base, require = panel.q, panel.base, panel.require
LAB = base.t.ART / "pimc-boss-v22016-prefix"
TARGET = 6750664
STEP = 482
CAP = 6740558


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


def shot(game, step, prediction=None):
    import pimc_v2 as v
    from rollout import snapshot_memory
    from ppo_actor import distribution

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
                actions=v.actions_signature(game._pending[1]) if prediction is not None else None,
                previous=game._game.history[-4:],
                policy=distribution(prediction[2][0]).tolist() if prediction is not None else None,
            ),
            ensure_ascii=False,
            default=str,
        )
    )


def reason(received, expected):
    if expected is None:
        return "exhausted"
    if received[0] != expected[0]:
        return "observation"
    if received[1] is None or expected[1] is None:
        return "terminal"
    return "sample"


def describe(frame):
    """Keep enough public context to target a follow-up when a race does not recur."""
    board = frame["board"]
    combat = board.get("combat_state") or board
    player = combat.get("player") or board.get("player") or {}
    return dict(
        frame=base.checksum(frame),
        location=frame["location"],
        phase=frame["phase"],
        wire=frame["wire"],
        previous=frame["previous"][-2:],
        turn=combat.get("round"),
        hp=player.get("hp"),
        enemies=[[e.get("id"), e.get("hp")] for e in combat.get("enemies") or []],
        potions=[p.get("id") for p in (player.get("potions") or []) if p],
        actions=frame["actions"],
    )


def action_cycle(actions):
    """Find a contiguous repeated suffix of commands without inferring a game loop."""
    best = None
    for width in range(1, min(32, len(actions) // 2) + 1):
        last = actions[-width:]
        n = 1
        while (n + 1) * width <= len(actions) and actions[-(n + 1) * width : -n * width] == last:
            n += 1
        if n > 1 and (best is None or n * width > best["covered"]):
            best = dict(width=width, repetitions=n, covered=n * width, commands=last)
    return best


def cap_history(game, trail):
    from ppo_actor import capped_combat

    commands = game._game.history
    return dict(
        phase=game.phase,
        location=list(game.progress())[:3],
        combat=capped_combat(game._state),
        commands=len(commands),
        last_commands=commands[-8:],
        suffix=action_cycle(commands),
        phases=Counter(t["phase"] for t in trail),
        first_view=trail[0] if trail else None,
        last_views=trail[-6:],
    )


def replay(worker, variants, i, check, trace=False):
    import pimc_v2 as v

    prefix = v.PairedPrefix()
    frames, metadata, arms, limits = {}, {}, {}, {}
    original_step = worker.policy_step
    original_compare = v.check_pair_prefix
    mismatch = {}

    def compare(seed, step, entry, match):
        if step >= len(match) or entry != match[step]:
            mismatch.update(
                step=step,
                reason=reason(entry, match[step] if step < len(match) else None),
                reference_length=len(match),
                observed=list(map(str, entry)),
                expected=list(map(str, match[step])) if step < len(match) else None,
            )
            if entry[1] is None:
                frames[key, step] = shot(worker.game, step)
        return original_compare(seed, step, entry, match)

    def inspect(game, step, record, match):
        if step % 64 == 0:
            check()
        pred = original_step(game, step, record, match)
        if trace and abs(step - STEP) <= 1:
            frames[key, step] = shot(game, step, pred)
        if i == CAP and key == "boss" and step >= 2700:
            board = game._state.get("combat_state") or game._state
            trail.append(
                dict(
                    step=step,
                    phase=game.phase,
                    round=board.get("round"),
                    location=list(game.progress())[:3],
                    hp=(board.get("player") or {}).get("hp"),
                    enemies=[[e.get("id"), e.get("hp")] for e in board.get("enemies") or []],
                    hand=[c.get("id") for c in board.get("hand") or []],
                    legal=v.actions_signature(game._pending[1]),
                )
            )
        return pred

    trail = []
    worker.policy_step = inspect
    if trace:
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
            if receipt["status"] == "step_limit":
                limits[key] = cap_history(worker.game, trail)
            if trace:
                if abs(receipt["steps"] - STEP) <= 1:
                    frames[key, receipt["steps"]] = shot(worker.game, receipt["steps"])
                fr = frames.get((key, STEP))
                metadata[key] = describe(fr) if fr else None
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
            limits=limits,
            interventions={
                k: [r["step"] for r in a["roots"] if r["baseline"] != r["choice"]]
                for k, a in arms.items()
            },
        )
    finally:
        worker.policy_step = original_step
        if trace:
            v.check_pair_prefix = original_compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument(
        "--warm", action="store_true", help="Also reconstruct the nine preceding games"
    )
    parser.add_argument(
        "--cap", action="store_true", help="Independently trace the recorded capped game"
    )
    parser.add_argument("--cap-only", action="store_true", help="Only the separate capped seed")
    parser.add_argument(
        "--live-pid",
        type=int,
        help="Only for an explicitly reserved short diagnostic beside this supervisor",
    )
    args = parser.parse_args()
    require(args.until.tzinfo is not None, "UTC offset required")
    until = args.until.timestamp() - 60
    require(
        time.time() > q.LIMIT + 180 and until > time.time(),
        "Use a future, independently coordinated window",
    )
    live = temp = None
    inputs.isolate()
    if args.live_pid is not None:
        require(
            not args.cap and not (args.cap_only and args.warm) and until - time.time() <= 540,
            "Live replay is limited to one short prefix job",
        )
        if not shared.enough_history():
            return
        live = shared.acquire(args.live_pid)
    else:
        import psutil

        pause = base.PAUSE.read_bytes()
        require(
            pause.startswith(b"Manual pause requested")
            and q.capacity() == 6
            and not any(
                (p.info["name"] or "").lower() == "dotnet.exe"
                for p in psutil.process_iter(["name"])
            ),
            "Need the original idle machine",
        )

    variants = panel.plan()
    import pimc_v2 as v

    require(inputs.BOSS == PROTOCOL_SHA, "Original PIMC-03 protocol required")

    def check(*, starting=False, force=False):
        if time.time() >= until or (LAB / "STOP").exists():
            raise q.Paused("Diagnostic window ended")
        if live is not None:
            shared.check(live, temp, starting=starting, force=force)
        else:
            disk, ram, commit = base.resources()
            if base.PAUSE.read_bytes() != pause or disk < 23.59 or min(ram, commit) < 7.45:
                raise q.Paused("Main pause or headroom changed")

    check(starting=True)
    original = inputs.binding()
    check()
    LAB.mkdir(exist_ok=True)
    require(LAB.resolve() == LAB, "Unexpected output path")
    out = LAB / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir()
    modes = (
        ["cap"]
        if args.cap_only
        else ["cold"] + (["warm"] if args.warm else []) + (["cap"] if args.cap else [])
    )
    for mode in modes:
        check(starting=True)
        before = preceding() if mode == "warm" else []
        with (
            TemporaryDirectory(dir=out) as tmp,
            closing(
                v.Worker(base.MODEL, variants["standard"], Path(tmp), "below_normal")
            ) as worker,
        ):
            temp = Path(tmp)
            check(starting=True)
            base.open_hosts(worker)
            check(force=True)
            for i in before:
                replay(worker, variants, i, check)
            target = CAP if mode == "cap" else TARGET
            result = replay(worker, variants, target, check, trace=target == TARGET)
            check()
        temp = None
        check(force=True)
        if live is not None:
            print("Cumulative usage", live.usage.summary(), flush=True)
        result.update(
            protocol=PROTOCOL_SHA,
            seed=target,
            preceding=before,
            mode=mode,
            source=base.t.digest(Path(__file__)),
            guard=base.t.digest(Path(shared.__file__)),
            cumulative_usage=live.usage.summary() if live is not None else None,
            inputs=original,
        )
        base.publish(out / f"{mode}.json", result)
        print(
            out.name,
            mode,
            result["result"],
            result.get("signature", {}),
            "cap",
            list(result.get("limits", {})),
            flush=True,
        )
    check()
    require(original == inputs.binding(), "Inputs changed while tracing")
    base.publish(
        out / "complete.json",
        dict(modes={m: base.t.digest(out / f"{m}.json") for m in modes}, inputs=original),
    )


if __name__ == "__main__":
    main()
