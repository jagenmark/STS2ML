"""REG-06 frozen rest-site crossover. Only 'collect' may start hosts, within the assigned window."""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
LAB = ROOT / "artifacts/clip-reference-v21618"
CODE = LAB / "A"
BASE = LAB / "strength1"
RUNTIME = ROOT / "artifacts/public-ppo-schema13-v114-fast18b"
DLL = LAB / "trial8.dll"
OUT = ROOT / "artifacts/reg06-rest-swap"
PROOF = ROOT / "docs/evidence/ppo-start-v21618.json"
PLAN = ROOT / "docs/archive/schema13/schema13-campfire-swap.md"
FIRST, N, GROUP, BLOCK = 8_347_000, 4096, 128, 16
CHECKS = (0, 51, 102, 153, 204, 255)
WORKERS = 6
ARMS = ("start", "A")
VERSIONS = {"start": 21618, "A": 22293}
GIB = 1 << 30
OPEN, LAST, STOP = (datetime.fromisoformat(f"2026-12-12T{clock}+01:00").timestamp()
                    for clock in ("22:26:00", "22:53:40", "22:54:30"))
PAUSE = ROOT / "artifacts/public-ppo-schema13-v114-main/STOP"
MARKER = "66acb0bb0005fc0cd2885921b21c178bff79e2ce5ad384a6e4d57a185b862bc2"
FROZEN = "40a13cb646a60db8d8f6de12e4bf80fafc6c272aaa54a5d4f2f8a0015f2a522a"
PUBLISHED = "595c0c7bf4d2874e46b09a4818d15a66db95dddb79066d21f35cb00627b658be"
PREREG = "6ac9d6a2c99c554b29d9961f46a7d0482e117296c7cf82b475d5b1d06dfced90"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(canonical(data) + "\n")


def model(arm):
    return BASE / f"selected-{arm}" / f"v{VERSIONS[arm]}.npz"


def folder(arm, first):
    start = FIRST + (first - FIRST) // GROUP * GROUP
    return BASE / ("start-eval" if arm == "start" else "eval") / f"{arm}-{start}"


def block_path(arm, first):
    return folder(arm, first) / f"sample-{first:07d}.json"


def source_pins():
    require(sha(PROOF) == PUBLISHED and sha(LAB / "manifest.json") == FROZEN, "Published evidence changed")
    source = read(LAB / "manifest.json")
    proof = read(PROOF)
    design = proof["design"]
    require(sha(BASE / "plan.json") == design["plan"] and read(BASE / "start-eval/design.json") == design,
            "Reference plan changed")
    require(sha(DLL) == design["dll"] and sha(RUNTIME / "runtime.json") == source["source"]["runtime.json"],
            "Frozen runtime or actor changed")
    require(set(source["code"]["A"]) == {p.name for p in CODE.iterdir() if p.is_file()},
            "Unexpected frozen code files")
    for name, digest in source["code"]["A"].items():
        require(sha(CODE / name) == digest, f"Changed source {name}")
    require(sha(LAB / "monitor26.py") == "038583e732b5d0af0d97039c378affcefed045166c1fcb1ea1b7bcd8946cfd33",
            "Resource reader changed")
    for arm in ARMS:
        end = proof["panels"][arm]["endpoint"]
        require(end["version"] == VERSIONS[arm] and sha(model(arm)) == end["current"], "EMA checkpoint changed")
    return dict(published=PUBLISHED, frozen=FROZEN, evaluator=design["evaluator"], host=design["host"],
                dll=design["dll"], runtime=source["source"]["runtime.json"],
                models={arm: proof["panels"][arm]["endpoint"]["current"] for arm in ARMS},
                archives={arm: proof["panels"][arm]["eval_sha"] for arm in ARMS})


def controls():
    """Rebuild the two ordered archive digests, including every manifest and raw block."""
    pins = source_pins()
    sys.path.insert(0, str(CODE))
    from decision_report import load_panel
    from policy_pilot import validate

    all_rows = {}
    for arm in ARMS:
        games, digests = [], []
        for start in range(FIRST, FIRST + N, GROUP):
            path = folder(arm, start)
            cfg, panel = load_panel(path)
            require(cfg["checkpoint"] == str(model(arm)) and cfg["checkpoint_sha256"] == pins["models"][arm]
                    and cfg["weights"] == "ema" and cfg["policy_options"] == {"commit_smith": True}
                    and cfg["seed_start"] == start and cfg["seeds"] == GROUP and cfg["lanes"] == 2
                    and cfg["block"] == BLOCK and cfg["action_selection"] == {"sample": [1., 1.]}
                    and cfg["rng_entropy"] == [21129, 2, "index"] and cfg["max_episode"] == 3000
                    and cfg["runtime_sha256"] == pins["runtime"] and cfg["host_sha256"] == pins["host"]
                    and cfg["actor_dll_sha256"] == pins["dll"] and "swap" not in cfg, "Nonstandard control")
            files = [block_path(arm, i) for i in range(start, start + GROUP, BLOCK)]
            require(set(files) == set(path.glob("sample-*.json")), "Control block set changed")
            digests.extend(sha(f) for f in [path / "manifest.json", *files])
            games.extend(panel["sample"])
        validate(games, dict(first=FIRST, seeds=N))
        require(hashlib.sha256("".join(digests).encode("ascii")).hexdigest() == pins["archives"][arm],
                f"Control receipt digest mismatch for {arm}")
        all_rows[arm] = games
    for a, b in zip(*all_rows.values(), strict=True):
        require((a["seed"], a["act1_name"]) == (b["seed"], b["act1_name"]), "Unpaired control seeds")
    return pins, all_rows


def configure_env():
    for key in list(os.environ):
        if key.upper().startswith(("PUBLIC_", "PIMC_", "SILENT_", "STS2_", "DOTNET_", "COMPLUS_")):
            del os.environ[key]
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_COMMIT_SMITH="1", PUBLIC_ACT_LIST="seeded",
                      PUBLIC_SCHEMA13_FASTWIRE="1", PUBLIC_SCHEMA13_INFERENCE="native",
                      PUBLIC_SCHEMA13_DLL=str(DLL), PUBLIC_PATCH_RUNTIME=str(RUNTIME), PUBLIC_ACTOR_LANES="2",
                      DOTNET_TIEREDCOMPILATION="0", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1")


def prepare():
    """Build the frozen evaluator configuration before creating an actor or a host."""
    sys.path.insert(0, str(CODE))
    import decision_panel as dp

    require(Path(dp.__file__).resolve() == CODE / "decision_panel.py", "Different evaluator")
    # setup defines the exclusive evaluation index limit at import of ppo_actor.
    # The final group's manifest gives the entire legal range.
    last = FIRST + N - GROUP
    for arm in ARMS:
        args = SimpleNamespace(first=last, seeds=GROUP, weights="ema", lanes=2, block=BLOCK,
                               dll=DLL, runtime=RUNTIME, checkpoint=model(arm), modes=["sample"])
        cfg = dp.setup(args)
        require(cfg == read(folder(arm, last) / "manifest.json"), "Evaluator manifest differs from archive")
    from ppo_actor import EVAL_SEEDS, TOTAL_LANES, evaluation_weights
    from ppo_timed import TimedActor
    require((EVAL_SEEDS, TOTAL_LANES, TimedActor.lanes) == (FIRST + N, 2, 2), "Wrong lane layout")
    return {arm: evaluation_weights(model(arm), "ema") for arm in ARMS}


def menu_score(actor, weights):
    """Keep the other model's packed weights separate from the recipient's inference cache."""
    from ppo_actor import distribution
    from schema13_native import NativeForward, actor_shapes, library

    shapes = actor_shapes(256, 4)
    native = NativeForward(library(), (256, 8, 4), shapes)
    native.bind(weights, shapes)

    def score(game):
        # evaluate() gathers all rows before dispatching either lane. A partner
        # may already be stepping, so use its saved input without querying it.
        active = [g for g, ep in zip(actor.games, actor.episodes, strict=True) if ep is not None]
        rows = [g.offer[1] for g in active]
        logits = native(rows, with_value=False, all_values=False, borrow=False)
        return distribution(logits[active.index(game), :len(game.current_row()[1])])

    return score


def option(game, index):
    action = game._pending[1][index]
    if action.kind == "choose_option":
        return game._state["options"][action.args["option_index"]]["option_id"]
    return action.kind


def decide(game, rng, original, donor, choose, audit, same):
    if game.phase != "rest_site":
        return choose(original, 1., rng), original
    proposed = donor(game)
    require(len(proposed) == len(original) == len(game._pending[1]), "Different legal menu")
    if same:
        require(proposed.tobytes() == original.tobytes(), "Self-swap probabilities differ")
    shadow = choose(original, 1., deepcopy(rng))
    taken = choose(proposed, 1., rng)
    audit["menus"] += 1
    if shadow != taken:
        audit["changes"] += 1
        audit[f"{option(game, shadow)}>{option(game, taken)}"] += 1
    return taken, proposed


def play(actor, weights, donor, same, first, cancel):
    import decision_panel as dp
    from ppo_actor import combat_active

    traces, audits = {}, {}

    def select(ep, game, p):
        if ep.steps % 64 == 0 and (cancel.is_set() or time.time() >= STOP):
            raise TimeoutError("Pilot stopped")
        if ep.seed not in traces:
            traces[ep.seed], audits[ep.seed] = dp.Trace(), Counter()
        combat = combat_active(game)
        action, used = decide(game, ep.rng, p, donor, dp.choose, audits[ep.seed], same)
        traces[ep.seed].observe(ep, game, combat, used, action)
        return action

    rows = actor.evaluate(weights, seed_indices=range(first, first + BLOCK), select_action=select)
    dp.validate(rows, dict(first=first, seeds=BLOCK))
    rows.sort(key=lambda row: row["seed"])
    return [dict(row, **traces[row["seed"]].summary()) for row in rows], [audits[row["seed"]] for row in rows]


def tasks(phase):
    if phase == "identity":
        return [(arm, arm, FIRST + BLOCK * block) for arm in ARMS for block in CHECKS]
    require(phase in ARMS, "Unknown phase")
    donor = "A" if phase == "start" else "start"
    return [(phase, donor, i) for i in range(FIRST, FIRST + N, BLOCK)]


def receipt(task):
    arm, other, first = task
    return OUT / f"{arm}-with-{other}-{first}.json"


def verify(task, result, baseline):
    from policy_pilot import validate

    arm, other, first = task
    rows, audit = result["rows"], result["audit"]
    require(tuple(result["task"]) == task, "Receipt arm mismatch")
    validate(rows, dict(first=first, seeds=BLOCK))
    control = baseline[arm][first - FIRST:first - FIRST + BLOCK]
    for ref, row, detail in zip(control, rows, audit, strict=True):
        seed = ref["seed"]
        require((row["seed"], row["act1_name"]) == (seed, ref["act1_name"]), f"Unpaired seed {seed}")
        menus, changes = detail.get("menus", 0), detail.get("changes", 0)
        require(not row["win"] or (row["a1"] and row["a2"]), f"Win before clearing the acts {seed}")
        require(menus == row["phases"].get("rest_site", 0) and sum(row["phases"].values()) == row["steps"]
                and 0 <= changes <= menus and changes == sum(n for k, n in detail.items() if ">" in k),
                f"Incomplete menu trace {seed}")
        if arm == other:
            require(not changes and canonical(ref) == canonical(row), f"Identity mismatch {seed}")
        elif not changes:
            # With identical sampled actions, only confidence telemetry can differ.
            stable = ("act", "floors", "floor", "steps", "status", "win", "phases", "bosses", "last")
            require(all(canonical(ref[k]) == canonical(row[k]) for k in stable), f"Unchanged game drift {seed}")


def check_launch():
    require(OPEN <= time.time() < LAST, "Outside authorized pilot launch window")
    require(sha(PAUSE) == MARKER, "Pause marker changed")


def worker(conn, cancel):
    configure_env()
    try:
        weights = prepare()
        from draft_trial import MenuView
        from ppo_timed import TimedActor
        from prior_withdrawal import bind

        require(all(bind(w) is None for w in weights.values()), "Unexpected prior adjustment")

        class FixedActor(TimedActor):
            def replace(self, j):
                check_launch()
                require(self.games[j] is None and not cancel.is_set(), "Cannot replace or restart hosts")
                super().replace(j)

        with tempfile.TemporaryDirectory(dir=OUT / "tmp") as work, closing(FixedActor(0, work, OUT)) as actor:
            actor.panel = []
            require(all((Path(work) / f"game-{j}-1" / "engine.log").is_file() for j in range(2)),
                    "Engine logs outside private storage")
            actor.games[:] = [MenuView(g) for g in actor.games]
            scores = {arm: menu_score(actor, w) for arm, w in weights.items()}
            while (task := conn.recv()) is not None:
                if cancel.is_set() or time.time() >= LAST:
                    conn.send("deadline")
                    return
                check_launch()
                start = time.time()
                arm, other, first = task
                rows, audit = play(actor, weights[arm], scores[other], arm == other, first, cancel)
                write(receipt(task), dict(task=task, rows=rows, audit=audit, began=start, ended=time.time()))
                conn.send("done")
    except TimeoutError:
        if time.time() < STOP and not cancel.is_set():
            conn.send(traceback.format_exc()[-1600:])
        else:
            conn.send("deadline")
    except Exception:
        conn.send(traceback.format_exc()[-1600:])
    finally:
        conn.close()


def guard(before=False):
    import monitor26 as mon

    mon.paused_guard()
    info = mon.processes()
    require(not (info["game"] or info["learner"] or info["evaluations"])
            and info["dotnet"] <= (0 if before else 2 * WORKERS), f"Other jobs active {info}")
    require(sha(PAUSE) == MARKER, "Pause marker changed")
    disk, _, _ = mon.headroom(23.95 if before else 23.50, need_ram=5.5, need_commit=5.5)
    return disk


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log_allowance(free):
    # The preregistered log budget is an upper limit. Reduce it if another
    # trial used space before our window, preserving all other allowances.
    return min(.65, free - 23.3 - .04 - .03 - .20)


def phase_run(phase, pipes, baseline, log):
    jobs = tasks(phase)
    todo, pending = iter(jobs), {}
    digests = log["blocks"][phase] = {}

    def send(conn):
        if time.time() >= LAST:
            return
        job = next(todo, None)
        if job is not None:
            pending[conn] = job
            conn.send(job)

    for conn in pipes:
        send(conn)
    while pending:
        for conn in wait(list(pending), timeout=1.):
            task = pending.pop(conn)
            message = conn.recv()
            if message == "deadline" and time.time() >= LAST:
                continue
            require(message == "done", message)
            path = receipt(task)
            result = read(path)
            verify(task, result, baseline)
            digests[path.name] = sha(path)
            if len(digests) % 12 == 0 or len(digests) == len(jobs):
                print(stamp(), phase, len(digests), "/", len(jobs),
                      "minimum disk GiB", round(log["minimum_free_gib"], 3), flush=True)
            send(conn)
        log["minimum_free_gib"] = min(log["minimum_free_gib"], guard())
        used = sum(p.stat().st_size for p in (OUT / "tmp").glob("*/game-*-1/engine.log"))
        log["peak_log_bytes"] = max(log["peak_log_bytes"], used)
        if used / GIB >= log["log_limit_gib"] - .005 or log["minimum_free_gib"] < 23.53:
            log["stopped"] = "storage margin"
            break
    return len(digests) == len(jobs)


def collect():
    check_launch()
    require(sys.flags.dont_write_bytecode and sha(PLAN) == PREREG, "Use -B and the original preregistration")
    require(not OUT.exists(), "Use a fresh private destination")
    configure_env()
    pins, baseline = controls()
    sys.path.insert(0, str(LAB))
    log = dict(started=stamp(), pins=pins, script=sha(SCRIPT), plan=PREREG, workers=WORKERS,
               minimum_free_gib=guard(before=True), peak_log_bytes=0, blocks={}, complete=[])
    log["log_limit_gib"] = log_allowance(log["minimum_free_gib"])
    OUT.mkdir()
    temp = OUT / "tmp"
    temp.mkdir()
    os.environ.update(TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp))
    write(OUT / "start.json", log)
    ctx = mp.get_context("spawn")
    cancel = ctx.Event()
    processes, pipes = [], []
    try:
        for _ in range(WORKERS):
            check_launch()
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, cancel))
            proc.start()
            child.close()
            pipes.append(parent)
            processes.append(proc)
        for phase in ("identity", *ARMS):
            if time.time() >= LAST or "stopped" in log or not phase_run(phase, pipes, baseline, log):
                break
            log["complete"].append(phase)
            write(OUT / f"validated-{phase}.json", log)
    finally:
        cancel.set()
        for pipe in pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
        for proc in processes:
            proc.join()
        for pipe in pipes:
            pipe.close()
    require(all(p.exitcode == 0 for p in processes), "Worker shutdown failure")
    require(log["complete"] and log["complete"][0] == "identity", "No complete identity gate")
    require(sha(SCRIPT) == log["script"] and sha(PLAN) == PREREG and controls()[0] == pins, "Inputs changed")
    log["finished"] = stamp()
    write(OUT / "finish.json", log)
    print(log["finished"], "all groups closed, complete phases", log["complete"])


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    elif sys.argv[1:] == ["validate"]:
        configure_env()
        frozen, reference = controls()
        policies = prepare()
        for policy in policies.values():
            menu_score(None, policy)
        print("Verified control games", {arm: len(rows) for arm, rows in reference.items()})
        print("Archive digests", frozen["archives"])
    else:
        sys.exit("Use validate (offline) or collect (original time window only)")
