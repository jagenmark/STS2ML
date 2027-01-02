"""Idempotent patcher for Codex Cloud's /workspace/target-eval/bridge evaluator.

Run from the STS2ML repository root (e.g., as the Codex Cloud `Install script`
in the `sts2-evaluator` environment):

    python3 scripts/patch_cloud_evaluator.py

Fixes applied (preserving all SHA-256, sandbox, and CombatSolver checks):
  1. Capture validation allowlist in evaluate.py:
     - add omit_card="card_index" and include_card="card_index" to ARGS
     - allow option_id in ("SACRIFICE", "REROLL")
     - raise panel row limit from <256 to <512 (and index limits in poll.py)
  2. Deterministic post-combat victory-relic verification in evaluate.py:
     - hooks all combat room types (Monster, Elite, Boss) with strict double-replay
       verification (both hooked and clean hosts must match identically)
     - accounts for exact verified post-combat max-HP/HP gains from owned
       RELIC.CHOSEN_CHEESE (+1/+1 on combat win) and newly awarded reward relics
       (RELIC.STRAWBERRY +7/+7, RELIC.PEAR +10/+10, RELIC.MANGO +14/+14)
  3. Resilient 16-row chunked review execution in evaluate.py:
     - never modifies lane() or review_pool.py pipe protocol
     - loads verified progress from work/progress.json when resuming
     - retries any unfinished rows from an aborted chunk one-by-one on a clean
       fresh host before honestly recording persistent failures in failures[]
     - saves atomic work/progress.json after each chunk
     - appends per_encounter_recommendations via omarchy_curriculum_loop when available
  4. Native Schema 16 `solver_review` support in poll.py & evaluate.py:
     - accepts schema == 16 jobs without ema.pt (local Windows S16 ABI2 runs
       policy trials; Codex Cloud runs pure CombatSolver verification)
     - runs each opening in an isolated clean subprocess worker (up to 4 parallel,
       up to 2 attempts on transient host errors) so a single hiccup never causes
       systemic cancellation of sibling openings
     - syncs resumable progress via GET/PUT /v1/progress/<job_id> every 16 rows
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile

EVAL_MARKER_V1 = "# STS2ML_CLOUD_EVAL_PATCH_V1"
POLL_MARKER_V1 = "# STS2ML_CLOUD_POLL_PATCH_V1"
EVAL_MARKER = "# STS2ML_CLOUD_EVAL_PATCH_V2"
POLL_MARKER = "# STS2ML_CLOUD_POLL_PATCH_V2"

EVAL_HELPER_BLOCK = f'''
{EVAL_MARKER_V1}
{EVAL_MARKER}
_CHUNK_SIZE = 16
_S16_RETRY_ATTEMPTS = 2
_S16_ROW_TIMEOUT_S = 300
_GAINED_MAX_HP_RELICS = {{
    "RELIC.STRAWBERRY": 7,
    "RELIC.PEAR": 10,
    "RELIC.MANGO": 14,
}}


def _atomic_write_json(path, obj):
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def _victory_relic_heal(before, after, plan, exit_hp):
    """Return exact verified post-combat relic HP bonus (0 if none)."""
    if not (plan.get("AllEnemiesDead") is True and plan.get("PlayerDead") is False):
        return 0
    if after.get("decision") == "game_over":
        return 0
    old, new = before["player"], after["player"]
    old_ids = [r["id"] for r in old["relics"]]
    new_ids = [r["id"] for r in new["relics"]]

    expected_delta = 0
    # 1. Owned Chosen Cheese grants +1 Max HP and +1 HP after winning combat.
    if "RELIC.CHOSEN_CHEESE" in old_ids:
        expected_delta += 1

    # 2. Newly auto-collected max-HP relic at the reward boundary (Elite/Boss).
    gained = []
    if len(new_ids) > len(old_ids) and new_ids[:len(old_ids)] == old_ids:
        gained = new_ids[len(old_ids):]
    if after.get("decision") == "card_reward" and len(gained) == 1 and gained[0] in _GAINED_MAX_HP_RELICS:
        expected_delta += _GAINED_MAX_HP_RELICS[gained[0]]

    if expected_delta <= 0:
        return 0

    base_expected = int(plan["PlayerHp"]) + int(plan.get("PostCombatRelicHeal", 0))
    if (
        new["max_hp"] == old["max_hp"] + expected_delta
        and exit_hp == base_expected + expected_delta
    ):
        return expected_delta
    # If Chosen Cheese is owned but CombatSolver already accounted for it, return 0.
    if exit_hp == base_expected:
        return 0
    require(False, "unverified victory relic reward")
    return 0


def _verified_v2(a, cap, folder):
    """Double-replay verified solver with deterministic victory-relic accounting."""
    query, step = a.run.query, a.adapter.Fight.step
    plans = []
    deltas = []

    def capture(host, command):
        answer = query(host, command)
        if command == "solve":
            require(not plans, "unexpected solver plan")
            plans.append((answer, dict(answer)))
            return plans[0][1]
        return answer

    def checked(fight, index):
        before = fight.lane.frame.state
        result = step(fight, index)
        if isinstance(result, a.Exit):
            original, verification = plans[0]
            after = fight.lane.frame.state
            delta = _victory_relic_heal(before, after, original, result.hp)
            if delta > 0 and not deltas:
                verification["PostCombatRelicHeal"] = int(original.get("PostCombatRelicHeal", 0)) + delta
            deltas.append(delta)
        return result

    with patch.object(a.run, "query", capture), patch.object(a.adapter.Fight, "step", checked):
        result = combat.verified_solver(a, cap, folder)
    require(len(deltas) == 2 and deltas[0] == deltas[1], "reward replay mismatch")
    return result


def _panel_s16(work, job):
    require((work / "openings.json").is_file(), "missing openings.json")
    doc = read(work / "openings.json")
    require(
        isinstance(doc, dict)
        and "openings" in doc
        and all(type(doc.get(k, [])) is list for k in ("openings", "hp_bleed")),
        "expected capture arrays",
    )
    for k in ("schema", "version", "run"):
        require(doc.get(k, job[k]) == job[k], "capture metadata mismatch")
    rows = []
    seen = set()
    for track in ("openings", "hp_bleed"):
        for r in doc.get(track, []):
            validate(r)
            key = digest(r["start"])
            require(key not in seen and len(rows) < 512, "duplicate or oversized panel")
            seen.add(key)
            if track == "openings":
                require(r.get("greedy_alive", False) is False, "expected recent loss")
            else:
                require(
                    r.get("greedy_alive", True) is True
                    and 0 < r["greedy_end_hp"] < r["start"]["hp"],
                    "expected HP-bleed win",
                )
            rows.append((track, r))
    require(bool(rows), "empty capture panel")
    if job["mode"] == "smoke":
        i = job.get("opening_index", 0)
        require(type(i) is int and 0 <= i < len(rows), "selected capture unavailable")
        return [rows[i]]
    return rows


def _validate_s16_result(i, row_pair, res):
    track, row = row_pair
    cap = row["start"]
    if not isinstance(res, dict):
        raise ValueError("invalid S16 result")
    solver = res.get("solver")
    if (
        res.get("index") != i
        or res.get("track") != track
        or res.get("encounter") != row["encounter"]
        or res.get("seed_id") != cap["id"]
        or res.get("opening_sha256") != digest(cap)
        or not isinstance(solver, dict)
        or solver.get("verified") is not True
        or type(solver.get("alive")) is not bool
        or type(solver.get("end_hp")) is not int
        or type(solver.get("potions_left")) is not int
    ):
        raise ValueError("S16 result metadata mismatch")


def _load_verified_progress(work, job, ids, rows):
    prog = work / "progress.json"
    received = {{}}
    failures = {{}}
    if not prog.is_file():
        return received, failures
    try:
        saved = json.loads(prog.read_bytes().decode("utf-8"))
    except Exception:
        return received, failures
    if (
        not isinstance(saved, dict)
        or saved.get("schema") != job.get("schema")
        or saved.get("version") != job.get("version")
        or saved.get("run") != job.get("run")
    ):
        return received, failures
    id_set = set(ids)
    is_s16 = job.get("schema") == 16
    for row in saved.get("results", []):
        if not isinstance(row, dict):
            continue
        i = row.get("index")
        if type(i) is not int or i not in id_set or i in received:
            continue
        try:
            if is_s16:
                _validate_s16_result(i, rows[i], row)
            else:
                pool.validate(i, rows[i], row, digest)
        except Exception:
            continue
        received[i] = row
    for fail in saved.get("failures", []):
        if not isinstance(fail, dict):
            continue
        i = fail.get("index")
        if (
            type(i) is int
            and i in id_set
            and i not in received
            and i not in failures
            and isinstance(fail.get("stage"), str)
            and isinstance(fail.get("reason"), str)
        ):
            failures[i] = dict(index=i, stage=fail["stage"], reason=fail["reason"])
    return received, failures


def _save_progress(work, job, received, failures):
    meta_path = work / "job_id.txt"
    if not meta_path.is_file():
        return
    jid = meta_path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-f]{{64}}", jid):
        return
    payload = dict(
        job_id=jid,
        schema=job["schema"],
        version=job["version"],
        run=job["run"],
        results=[received[i] for i in sorted(received)],
        failures=[failures[i] for i in sorted(failures)],
    )
    _atomic_write_json(work / "progress.json", payload)


def _run_single_opening(work, job, rows, i, received, failures, total_ids):
    started = clock()
    local_report = {{"stage": "capture validation"}}
    try:
        with ExitStack() as stack:
            run = start_session(work, work, job, local_report, stack)
            res = run(i, *rows[i])
        pool.validate(i, rows[i], res, digest)
        received[i] = res
    except SolverMismatch as exc:
        code = str(exc)
        failures[i] = dict(index=i, stage="solver verification", reason=code)
        print(f"blocked index={{i}} stage=solver verification reason={{code}}", file=sys.stderr, flush=True)
    except Exception as exc:
        stage = local_report.get("stage", "policy restore or replay")
        reason = str(exc) if isinstance(exc, (Blocked, runtime15.Integrity)) else safe_failure(exc)
        failures[i] = dict(index=i, stage=stage, reason=reason)
    pool.progress(len(received) + len(failures), total_ids, i, clock() - started)


def _solve_s16_in_process(source, work, job, i, track, row):
    """Run pure CombatSolver verification for one S16 opening on a clean host."""
    stage_box = {{"stage": "S16 runtime verification"}}
    with ExitStack() as stack:
        if work != source:
            data = (source / runtime15.DLL.name).read_bytes()
            runtime15.verify(data)
            (work / runtime15.DLL.name).write_bytes(data)
        root = runtime15.stage(Path.cwd(), work)
        stage_box["stage"] = "bundle initialization"
        a = combat.runtime(None)
        exact = a.exact

        def exact_replay(host, cap):
            raw = exact(host, cap)
            require(digest(raw) == digest(cap["raw"]), "exact raw restore mismatch")
            return raw

        runtime15.install(a, root, stack)
        stage_box["stage"] = "solver verification"
        cap = row["start"]
        original = digest(cap)
        with ExitStack() as replay:
            replay.enter_context(patch.object(a, "exact", exact_replay))
            solver = solve(a, row, work, i)
        return dict(
            index=i,
            track=track,
            encounter=row["encounter"],
            seed_id=cap["id"],
            capture_index=row["index"],
            menu_sha256=cap["opening"],
            source_sha256=original,
            opening_sha256=digest(cap),
            start_hp=cap["hp"],
            start_potions=cap["potions"],
            solver=solver,
        )


def _s16_worker_cli(source_str, work_str, index):
    """Isolated single-opening child entry point invoked via subprocess."""
    source = Path(source_str)
    work = Path(work_str)
    out_path = work / "row_result.json"
    job = read(source / "job.json")
    rows = _panel_s16(source, job)
    track, row = rows[index]
    try:
        res = _solve_s16_in_process(source, work, job, index, track, row)
        _validate_s16_result(index, (track, row), res)
        _atomic_write_json(out_path, dict(ok=True, result=res))
    except runtime15.Integrity as exc:
        _atomic_write_json(out_path, dict(ok=False, stage="S15 runtime verification", reason=str(exc), retryable=False))
    except (ValueError, Blocked) as exc:
        code = pool.solver_code(exc)
        retryable = code in ("SOLVER_TIMEOUT", "SOLVER_CLEAN_REPLAY", "SOLVER_HOOKED_REPLAY", "SOLVER_VALIDATION")
        _atomic_write_json(out_path, dict(ok=False, stage="solver verification", reason=code, detail=safe_failure(exc), retryable=retryable))
    except Exception as exc:
        _atomic_write_json(out_path, dict(ok=False, stage="solver verification", reason=safe_failure(exc), retryable=True))


def _run_s16_opening_isolated(work, job, rows, i):
    """Run one S16 opening in a fresh isolated subprocess with clean-host retry."""
    import subprocess as _sp

    eval_dir = str(Path(__file__).resolve().parent)
    parent_paths = json.dumps([eval_dir, str(Path.cwd()), *[p for p in sys.path if p]])
    last_failure = dict(index=i, stage="solver verification", reason="offline evaluation failed")
    for attempt in range(_S16_RETRY_ATTEMPTS):
        with tempfile.TemporaryDirectory(dir=work, prefix=f"s16row-{{i:03d}}-a{{attempt}}-") as sub:
            sub_dir = Path(sub)
            cmd = [
                sys.executable,
                "-IB",
                "-c",
                (
                    "import json, sys; "
                    "sys.path[:0] = json.loads(sys.argv[1]); "
                    "import evaluate; evaluate._s16_worker_cli(sys.argv[2], sys.argv[3], int(sys.argv[4]))"
                ),
                parent_paths,
                str(work),
                str(sub_dir),
                str(i),
            ]
            try:
                proc = _sp.run(
                    cmd,
                    stdin=_sp.DEVNULL,
                    stdout=_sp.DEVNULL,
                    stderr=_sp.DEVNULL,
                    timeout=_S16_ROW_TIMEOUT_S,
                )
            except _sp.TimeoutExpired:
                last_failure = dict(index=i, stage="solver verification", reason="SOLVER_TIMEOUT")
                continue
            out_path = sub_dir / "row_result.json"
            if proc.returncode == 0 and out_path.is_file():
                msg = json.loads(out_path.read_bytes().decode("utf-8"))
                if msg.get("ok") is True:
                    res = msg["result"]
                    _validate_s16_result(i, rows[i], res)
                    return True, res
                last_failure = dict(
                    index=i,
                    stage=str(msg.get("stage", "solver verification")),
                    reason=str(msg.get("reason", "offline evaluation failed")),
                )
                if not msg.get("retryable", False):
                    return False, last_failure
            else:
                last_failure = dict(index=i, stage="solver verification", reason="simulator exited")
    return False, last_failure


def _evaluate_s16(work, job, rows, ids, report):
    from concurrent.futures import ThreadPoolExecutor

    count = min(pool.capacity(), len(ids)) if job["mode"] == "solver_review" else 1
    report.update(
        k=0,
        planned=len(ids),
        results=[],
        policy="S16 CombatSolver (local ABI2 policy trials)",
        runtime_sha256=runtime15.PIN,
        run=job["run"],
        mode=job["mode"],
        opening_index=job.get("opening_index", 0) if job["mode"] == "smoke" else None,
    )
    if "panel_sha256" in job:
        report["panel_sha256"] = job["panel_sha256"]
    if job["mode"] == "solver_review":
        print(f"review workers={{count}} openings={{len(ids)}}", file=sys.stderr, flush=True)

    received, failures = (
        _load_verified_progress(work, job, ids, rows)
        if job["mode"] == "solver_review"
        else ({{}}, {{}})
    )
    todo = [i for i in ids if i not in received and i not in failures]

    def _run_one(i):
        t0 = clock()
        ok, payload = _run_s16_opening_isolated(work, job, rows, i)
        return i, ok, payload, clock() - t0

    for pos in range(0, len(todo), _CHUNK_SIZE):
        chunk = todo[pos : pos + _CHUNK_SIZE]
        if count <= 1 or len(chunk) <= 1:
            outcomes = [_run_one(i) for i in chunk]
        else:
            with ThreadPoolExecutor(max_workers=min(count, len(chunk))) as ex:
                outcomes = list(ex.map(_run_one, chunk))
        for i, ok, payload, elapsed in outcomes:
            if ok:
                received[i] = payload
            else:
                failures[i] = payload
                reason = payload["reason"]
                if reason in pool.SOLVER_CODES:
                    print(
                        f"blocked index={{i}} stage=solver verification reason={{reason}}",
                        file=sys.stderr,
                        flush=True,
                    )
            pool.progress(len(received) + len(failures), len(ids), i, elapsed)
        if job["mode"] == "solver_review":
            _save_progress(work, job, received, failures)

    pool.check(not (received.keys() & failures.keys()))
    pool.check(received.keys() | failures.keys() == set(ids))
    report["results"] = [received[i] for i in ids if i not in failures]
    if failures:
        report["failures"] = [failures[i] for i in sorted(failures)]
        report.update(report["failures"][0])
        raise Blocked(report["reason"])
    report.pop("index", None)
    report.pop("stage", None)


def _compute_curriculum_recommendations(rows):
    try:
        import omarchy_curriculum_loop as ocl
    except Exception:
        return None
    fn = getattr(ocl, "encounter_recommendations", None)
    if not callable(fn):
        return None
    try:
        return fn(rows)
    except Exception:
        return None
'''

EVAL_OLD_PANEL_HEAD = '''def panel(work, job):'''

EVAL_NEW_PANEL_HEAD = '''def panel(work, job):
    if job["schema"]==16:
        return _panel_s16(work,job)'''

EVAL_OLD_VERIFIED_HEAD = '''def verified(a,cap,folder):
    if cap.get("raw",{}).get("context",{}).get("room_type")!="Elite":
        return combat.verified_solver(a,cap,folder)'''

EVAL_NEW_VERIFIED_HEAD = '''def verified(a,cap,folder):
    return _verified_v2(a,cap,folder)
    if cap.get("raw",{}).get("context",{}).get("room_type")!="Elite":
        return combat.verified_solver(a,cap,folder)'''

EVAL_OLD_EVAL_DISPATCH = '''    require(ids and ids==sorted(set(ids)) and all(pool.integer(i) and i<len(rows) for i in ids),
            "invalid opening index")
    review=job["schema"]==15 and job["mode"]=="review"'''

EVAL_NEW_EVAL_DISPATCH = '''    require(ids and ids==sorted(set(ids)) and all(pool.integer(i) and i<len(rows) for i in ids),
            "invalid opening index")
    if job["schema"]==16:
        return _evaluate_s16(work,job,rows,ids,report)
    review=job["schema"]==15 and job["mode"]=="review"'''

EVAL_OLD_BODY = '''    received={}
    failures={}
    def record(i,code):
        pool.check(review and code in pool.SOLVER_CODES
                   and i not in received and i not in failures)
        failures[i]=dict(index=i,stage="solver verification",reason=code)
        print(f"blocked index={i} stage=solver verification reason={code}",file=sys.stderr,flush=True)

    if count==1:
        with ExitStack() as stack:
            run=start_session(work,work,job,report,stack)
            for i in ids:
                started=clock()
                try:
                    result=run(i,*rows[i])
                except SolverMismatch as exc:
                    record(i,str(exc))
                else:
                    pool.validate(i,rows[i],result,digest)
                    received[i]=result
                pool.progress(len(received)+len(failures),len(ids),i,clock()-started)
    else:
        report["stage"]="review scheduling"
        from experiments.silent_online.public_ppo.schema15.manifest import manifest_hash
        manifest=manifest_hash()
        require(job.get("manifest_sha256",manifest)==manifest,"S15 manifest mismatch")
        report.update(manifest=manifest,ema_sha256=job["ema_sha256"],policy="S15 public CPU FP32",
                      runtime_sha256=runtime15.PIN,run=job["run"],mode=job["mode"],opening_index=None)

        def accept(i,msg):
            report["index"]=i
            if "failure" in msg:
                pool.check(set(msg)=={"index","manifest","failure"} and msg["manifest"]==manifest)
                record(i,msg["failure"])
                report.pop("index")
                return
            if "reason" in msg:
                report["stage"]=msg["stage"]
                raise Blocked(msg["reason"])
            pool.check(set(msg)=={"index","manifest","result"} and msg["manifest"]==manifest
                       and i not in received)
            pool.validate(i,rows[i],msg["result"],digest)
            received[i]=msg["result"]
            report.pop("index")

        pool.schedule(work,ids,count,accept)'''

EVAL_NEW_BODY = '''    received,failures=(_load_verified_progress(work,job,ids,rows) if review else ({},{}))
    def record(i,code):
        pool.check(review and code in pool.SOLVER_CODES
                   and i not in received and i not in failures)
        failures[i]=dict(index=i,stage="solver verification",reason=code)
        print(f"blocked index={i} stage=solver verification reason={code}",file=sys.stderr,flush=True)

    todo=[i for i in ids if i not in received and i not in failures]
    if count==1 or not review:
        if todo:
            with ExitStack() as stack:
                run=start_session(work,work,job,report,stack)
                for i in todo:
                    started=clock()
                    try:
                        result=run(i,*rows[i])
                    except SolverMismatch as exc:
                        record(i,str(exc))
                    else:
                        pool.validate(i,rows[i],result,digest)
                        received[i]=result
                    pool.progress(len(received)+len(failures),len(ids),i,clock()-started)
                    if review:
                        _save_progress(work,job,received,failures)
    else:
        report["stage"]="review scheduling"
        from experiments.silent_online.public_ppo.schema15.manifest import manifest_hash
        manifest=manifest_hash()
        require(job.get("manifest_sha256",manifest)==manifest,"S15 manifest mismatch")
        report.update(manifest=manifest,ema_sha256=job["ema_sha256"],policy="S15 public CPU FP32",
                      runtime_sha256=runtime15.PIN,run=job["run"],mode=job["mode"],opening_index=None)

        def accept(i,msg):
            report["index"]=i
            if "failure" in msg:
                pool.check(set(msg)=={"index","manifest","failure"} and msg["manifest"]==manifest)
                record(i,msg["failure"])
                report.pop("index")
                return
            if "reason" in msg:
                report["stage"]=msg["stage"]
                raise Blocked(msg["reason"])
            pool.check(set(msg)=={"index","manifest","result"} and msg["manifest"]==manifest
                       and i not in received)
            pool.validate(i,rows[i],msg["result"],digest)
            received[i]=msg["result"]
            report.pop("index")

        for pos in range(0,len(todo),_CHUNK_SIZE):
            chunk=todo[pos:pos+_CHUNK_SIZE]
            try:
                pool.schedule(work,chunk,min(count,len(chunk)),accept)
            except (Blocked,pool.PoolFailure,ValueError,RuntimeError,OSError):
                report.pop("index",None)
                report["stage"]="review scheduling"
            leftover=[i for i in chunk if i not in received and i not in failures]
            for i in leftover:
                _run_single_opening(work,job,rows,i,received,failures,len(ids))
            _save_progress(work,job,received,failures)'''

EVAL_OLD_MAIN_SUMMARY = '''    if report.get("results"):
        rows=report["results"]
        report["per_encounter"]=recommendations(rows)
        draws=[d for r in rows for d in [r["greedy"],*r["samples"]]]
        report["performance"]=dict(policy_seconds=sum(d["seconds"] for d in draws),
            restore_seconds=sum(d["restore_s"] for d in draws),
            solver_seconds=sum(r["solver"]["seconds"] for r in rows),
            policy_steps=sum(d["steps"] for d in draws))'''

EVAL_NEW_MAIN_SUMMARY = '''    if report.get("results"):
        rows=report["results"]
        if "greedy" in rows[0]:
            report["per_encounter"]=recommendations(rows)
            cur_recs=_compute_curriculum_recommendations(rows)
            if cur_recs:
                report["per_encounter_recommendations"]=cur_recs
            draws=[d for r in rows for d in [r["greedy"],*r["samples"]]]
            report["performance"]=dict(policy_seconds=sum(d["seconds"] for d in draws),
                restore_seconds=sum(d["restore_s"] for d in draws),
                solver_seconds=sum(r["solver"]["seconds"] for r in rows),
                policy_steps=sum(d["steps"] for d in draws))
        else:
            report["solver_summary"]=dict(
                verified=len(rows),
                survived=sum(1 for r in rows if r["solver"]["alive"]),
            )
            report["performance"]=dict(
                solver_seconds=sum(r["solver"]["seconds"] for r in rows),
            )'''


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence of {label}, found {count}")
    return text.replace(old, new, 1)


def patch_evaluate(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if EVAL_MARKER in src:
        return False

    # 1. Capture validation fixes (idempotent if already partially applied)
    if "omit_card=" not in src:
        src = _replace_once(
            src,
            'discard_potion="potion_index",',
            'discard_potion="potion_index",omit_card="card_index",include_card="card_index",',
            "evaluate.py ARGS discard_potion",
        )
    if 'require(v=="SACRIFICE","unsupported reward")' in src:
        src = _replace_once(
            src,
            'require(v=="SACRIFICE","unsupported reward")',
            'require(v in ("SACRIFICE","REROLL"),"unsupported reward")',
            "evaluate.py option_id SACRIFICE",
        )
    if 'len(rows)<256,"duplicate or oversized panel"' in src:
        src = _replace_once(
            src,
            'len(rows)<256,"duplicate or oversized panel"',
            'len(rows)<512,"duplicate or oversized panel"',
            "evaluate.py panel limit <256",
        )

    # 2. Panel & verified hooks (for S16 + victory relics)
    if EVAL_OLD_PANEL_HEAD in src:
        src = _replace_once(src, EVAL_OLD_PANEL_HEAD, EVAL_NEW_PANEL_HEAD, "evaluate.py panel head")
    if EVAL_OLD_VERIFIED_HEAD in src:
        src = _replace_once(src, EVAL_OLD_VERIFIED_HEAD, EVAL_NEW_VERIFIED_HEAD, "evaluate.py verified head")

    # 3. Helper functions right before def evaluate(...)
    if EVAL_MARKER_V1 not in src:
        src = _replace_once(
            src,
            "def evaluate(work,report,*,indices=None):",
            EVAL_HELPER_BLOCK.lstrip("\n") + "\n\ndef evaluate(work,report,*,indices=None):",
            "evaluate.py def evaluate",
        )
        src = _replace_once(src, EVAL_OLD_BODY, EVAL_NEW_BODY, "evaluate.py evaluate body")
    else:
        # Upgrade in-place from V1 to V2 by replacing the V1 helper block
        start = src.index(EVAL_MARKER_V1)
        end = src.index("\n\ndef evaluate(work,report,*,indices=None):", start)
        src = src[:start] + EVAL_HELPER_BLOCK.lstrip("\n") + src[end:]

    # 4. Schema 16 dispatch in evaluate()
    src = _replace_once(src, EVAL_OLD_EVAL_DISPATCH, EVAL_NEW_EVAL_DISPATCH, "evaluate.py S16 dispatch")

    # 5. Summary block in main() (handles both S15 and S16 solver_review rows)
    v1_summary = EVAL_OLD_MAIN_SUMMARY.replace(
        '        report["per_encounter"]=recommendations(rows)',
        '        report["per_encounter"]=recommendations(rows)\n'
        '        cur_recs=_compute_curriculum_recommendations(rows)\n'
        '        if cur_recs:\n'
        '            report["per_encounter_recommendations"]=cur_recs',
    )
    if v1_summary in src:
        src = _replace_once(src, v1_summary, EVAL_NEW_MAIN_SUMMARY, "evaluate.py v1 main summary")
    else:
        src = _replace_once(src, EVAL_OLD_MAIN_SUMMARY, EVAL_NEW_MAIN_SUMMARY, "evaluate.py main summary")

    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


POLL_PROGRESS_HELPERS = f'''
{POLL_MARKER_V1}
{POLL_MARKER}
def _fetch_progress(send, key, m, work):
    (work / "job_id.txt").write_text(key, encoding="utf-8")
    try:
        raw = request(send, "GET", "/v1/progress/" + key, MAX_RESULT)
    except Exception:
        return
    if not raw:
        return
    try:
        d = decode(raw)
        if (
            type(d) is dict
            and d.get("job_id") == key
            and d.get("schema") == m["schema"]
            and d.get("version") == m["version"]
            and type(d.get("results")) is list
        ):
            atomic(work / "progress.json", raw)
    except Exception:
        return


def _make_progress_sync(send, key, work):
    prog = work / "progress.json"
    state = [None]

    def sync():
        if not prog.is_file():
            return
        try:
            st = prog.stat()
            sig = (st.st_mtime_ns, st.st_size)
            if sig == state[0] or st.st_size == 0 or st.st_size > MAX_RESULT:
                return
            raw = prog.read_bytes()
            request(send, "PUT", "/v1/progress/" + key, 65536, raw)
            state[0] = sig
        except Exception:
            pass

    return sync
'''

POLL_OLD_UNPACK_S14 = '''        if m["schema"]==14:
            check(job==dict(mode="smoke",schema=14,version=28836) and names=={"job.json"},
                  "only v28836 smoke is supported for S14")
        else:'''

POLL_NEW_UNPACK_S16 = '''        if m["schema"]==14:
            check(job==dict(mode="smoke",schema=14,version=28836) and names=={"job.json"},
                  "only v28836 smoke is supported for S14")
        elif m["schema"]==16:
            job=strip_provenance(job)
            required={"mode","schema","version","run","openings","openings_sha256"}
            optional={"runtime_sha256","panel_sha256","actor_sha256","ema_sha256","opening_index","opening_sha256"}
            check(job.get("openings","openings.json")=="openings.json","invalid openings filename")
            if job.get("mode")=="smoke":
                index=job.get("opening_index",0)
                check(type(index) is int and 0<=index<512,"invalid smoke index")
            check(job.get("runtime_sha256",runtime15.PIN)==runtime15.PIN,"wrong runtime pin")
            check(required<=set(job)<=required|optional
                  and job["mode"] in ("solver_review","smoke") and job["run"]==m["run"]
                  and type(job["openings_sha256"]) is str and HEX.fullmatch(job["openings_sha256"])
                  and "openings.json" in names and "ema.pt" not in names,"invalid S16 job")
            openings=z.read("openings.json")
            check(sha(openings)==job["openings_sha256"],"opening file digest mismatch")
            doc=decode(openings)
            check(isinstance(doc,dict),"bad capture panel")
            (work/"openings.json").write_bytes(openings)
        else:'''


def patch_poll(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if POLL_MARKER in src:
        return False

    # 1. Accept schema 16 in metadata()
    if "m[\"schema\"] in (14,15)" in src:
        src = _replace_once(
            src,
            'm["schema"] in (14,15)',
            'm["schema"] in (14,15,16)',
            "poll.py metadata schema allowlist",
        )

    # 2. Add S16 unpack branch (no ema.pt required)
    if POLL_OLD_UNPACK_S14 in src:
        src = _replace_once(src, POLL_OLD_UNPACK_S14, POLL_NEW_UNPACK_S16, "poll.py unpack S16")

    # 3. Allow 204 on GET /v1/progress/<id>
    old_allowed = 'allowed=(200,201) if method=="PUT" else ((200,204) if path=="/v1/latest" else (200,))'
    if old_allowed in src:
        src = _replace_once(
            src,
            old_allowed,
            'allowed=(200,201) if method=="PUT" else ((200,204) if (path=="/v1/latest" or path.startswith("/v1/progress/")) else (200,))',
            "poll.py request allowed status",
        )

    # 4. Allow opening indices up to 511 in FAILURE relay & diagnostic()
    if "if PROGRESS.fullmatch(line) or (failed and int(failed[1])<256 and" in src:
        src = _replace_once(
            src,
            "if PROGRESS.fullmatch(line) or (failed and int(failed[1])<256 and",
            "if PROGRESS.fullmatch(line) or (failed and int(failed[1])<512 and",
            "poll.py wait_worker index bound",
        )
    if 'suffix=f" | index={i}" if type(i) is int and 0<=i<256 else ""' in src:
        src = _replace_once(
            src,
            'suffix=f" | index={i}" if type(i) is int and 0<=i<256 else ""',
            'suffix=f" | index={i}" if type(i) is int and 0<=i<512 else ""',
            "poll.py diagnostic index bound",
        )

    # 5. Add S16 reason/stage allowlist entries if present
    if '"invalid S15 job",' in src and '"invalid S16 job"' not in src:
        src = _replace_once(
            src,
            '"invalid S15 job",',
            '"invalid S15 job","invalid S16 job",',
            "poll.py REASONS invalid S16 job",
        )

    # 6. Bundle SHA256SUMS check in worker() for both schema 15 and 16
    if '    if job["schema"]==15:\n        check(subprocess.run(' in src:
        src = _replace_once(
            src,
            '    if job["schema"]==15:\n        check(subprocess.run(',
            '    if job["schema"] in (15,16):\n        check(subprocess.run(',
            "poll.py worker bundle check",
        )

    # 7. Progress helpers & wait_worker/worker sync hooks
    if POLL_MARKER_V1 not in src:
        src = _replace_once(
            src,
            "def wait_worker(proc,path,timeout):",
            POLL_PROGRESS_HELPERS.lstrip("\n") + "\n\ndef wait_worker(proc,path,timeout,sync=None):",
            "poll.py wait_worker signature",
        )
        src = _replace_once(
            src,
            "            if proc.returncode is not None:\n                return proc.returncode",
            "            if sync is not None:\n                sync()\n            if proc.returncode is not None:\n                return proc.returncode",
            "poll.py wait_worker sync tick",
        )
        src = _replace_once(
            src,
            "def worker(work,job):",
            "def worker(work,job,sync=None):",
            "poll.py worker signature",
        )
        src = _replace_once(
            src,
            'rc=wait_worker(proc,work/"worker.log",600 if job["mode"]=="smoke" else 21600)',
            'rc=wait_worker(proc,work/"worker.log",600 if job["mode"]=="smoke" else 21600,sync=sync)',
            "poll.py worker wait_worker call",
        )
    else:
        src = _replace_once(src, POLL_MARKER_V1, f"{POLL_MARKER_V1}\n{POLL_MARKER}", "poll.py upgrade marker")

    # 8. In once(), fetch runtime for schema 15 & 16 and sync progress for S15 review & S16 solver_review
    old_exec = '''                    if job["schema"]==15:
                        fetch_runtime(send,work)
                    out=execute(work,job)'''
    v1_exec = '''                    if job["schema"]==15:
                        fetch_runtime(send,work)
                    if job.get("schema")==15 and job.get("mode")=="review":
                        _fetch_progress(send,key,m,work)
                    if execute is worker and job.get("schema")==15 and job.get("mode")=="review":
                        out=execute(work,job,sync=_make_progress_sync(send,key,work))
                    else:
                        out=execute(work,job)'''
    new_exec = '''                    if job["schema"] in (15,16):
                        fetch_runtime(send,work)
                    _resumable=((job.get("schema")==15 and job.get("mode")=="review")
                                or (job.get("schema")==16 and job.get("mode")=="solver_review"))
                    if _resumable:
                        _fetch_progress(send,key,m,work)
                    if execute is worker and _resumable:
                        out=execute(work,job,sync=_make_progress_sync(send,key,work))
                    else:
                        out=execute(work,job)'''
    if v1_exec in src:
        src = _replace_once(src, v1_exec, new_exec, "poll.py v1 once execute hook")
    else:
        src = _replace_once(src, old_exec, new_exec, "poll.py once execute hook")

    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def patch_bridge_dir(bridge_dir: Path) -> dict[str, bool]:
    eval_path = bridge_dir / "evaluate.py"
    poll_path = bridge_dir / "poll.py"
    if not eval_path.is_file() or not poll_path.is_file():
        raise FileNotFoundError(f"Expected evaluate.py and poll.py under {bridge_dir}")
    return {
        "evaluate.py": patch_evaluate(eval_path),
        "poll.py": patch_poll(poll_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bridge-dir",
        type=Path,
        default=Path("/workspace/target-eval/bridge"),
        help="Path to the Codex Cloud target-eval bridge directory.",
    )
    args = parser.parse_args(argv)
    if not args.bridge_dir.is_dir():
        print(f"Bridge directory not found ({args.bridge_dir}); nothing to patch.")
        return 0
    changed = patch_bridge_dir(args.bridge_dir)
    summary = ", ".join(f"{name}={'patched' if c else 'already-patched'}" for name, c in changed.items())
    print(f"STS2 cloud evaluator patch OK: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
