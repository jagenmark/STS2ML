"""Idempotent patcher for Codex Cloud's /workspace/target-eval/bridge evaluator.

Run from the STS2ML repository root (e.g., as the Codex Cloud `Install script`
in the `sts2-evaluator` environment):

    python3 scripts/patch_cloud_evaluator.py

Fixes applied (preserving all SHA-256, sandbox, and CombatSolver checks):
  1. Capture validation allowlist in evaluate.py:
     - add omit_card="card_index" and include_card="card_index" to ARGS
     - allow option_id in ("SACRIFICE", "REROLL")
     - raise panel row limit from <256 to <512 (and index limits in poll.py)
  2. Resilient 16-row chunked review execution in evaluate.py:
     - never modifies lane() or review_pool.py pipe protocol
     - loads verified progress from work/progress.json when resuming
     - retries any unfinished rows from an aborted chunk one-by-one on a clean
       fresh host before honestly recording persistent failures in failures[]
     - saves atomic work/progress.json after each chunk
     - appends per_encounter_recommendations via omarchy_curriculum_loop when available
  3. Cross-container resumable progress sync in poll.py:
     - parent process (sole transport owner) fetches GET /v1/progress/<job_id>
       into work/progress.json before launching the offline worker
     - parent periodically syncs updated work/progress.json via PUT /v1/progress/<job_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sys

EVAL_MARKER = "# STS2ML_CLOUD_EVAL_PATCH_V1"
POLL_MARKER = "# STS2ML_CLOUD_POLL_PATCH_V1"

EVAL_HELPER_BLOCK = f'''
{EVAL_MARKER}
_CHUNK_SIZE = 16


def _atomic_write_json(path, obj):
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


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
    for row in saved.get("results", []):
        if not isinstance(row, dict):
            continue
        i = row.get("index")
        if type(i) is not int or i not in id_set or i in received:
            continue
        try:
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

EVAL_OLD_PER_ENC = '''        report["per_encounter"]=recommendations(rows)'''
EVAL_NEW_PER_ENC = '''        report["per_encounter"]=recommendations(rows)
        cur_recs=_compute_curriculum_recommendations(rows)
        if cur_recs:
            report["per_encounter_recommendations"]=cur_recs'''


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
    if 'omit_card=' not in src:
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

    # 2. Helper functions right before def evaluate(...)
    src = _replace_once(
        src,
        "def evaluate(work,report,*,indices=None):",
        EVAL_HELPER_BLOCK.lstrip("\n") + "\n\ndef evaluate(work,report,*,indices=None):",
        "evaluate.py def evaluate",
    )

    # 3. Resilient chunked execution + clean-host retry + progress checkpointing
    src = _replace_once(src, EVAL_OLD_BODY, EVAL_NEW_BODY, "evaluate.py evaluate body")

    # 4. Curriculum recommendations in main()
    src = _replace_once(src, EVAL_OLD_PER_ENC, EVAL_NEW_PER_ENC, "evaluate.py per_encounter")

    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


POLL_PROGRESS_HELPERS = f'''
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


def patch_poll(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if POLL_MARKER in src:
        return False

    # 1. Allow 204 on GET /v1/progress/<id>
    src = _replace_once(
        src,
        'allowed=(200,201) if method=="PUT" else ((200,204) if path=="/v1/latest" else (200,))',
        'allowed=(200,201) if method=="PUT" else ((200,204) if (path=="/v1/latest" or path.startswith("/v1/progress/")) else (200,))',
        "poll.py request allowed status",
    )

    # 2. Allow opening indices up to 511 in FAILURE relay & diagnostic()
    src = _replace_once(
        src,
        "if PROGRESS.fullmatch(line) or (failed and int(failed[1])<256 and",
        "if PROGRESS.fullmatch(line) or (failed and int(failed[1])<512 and",
        "poll.py wait_worker index bound",
    )
    src = _replace_once(
        src,
        'suffix=f" | index={i}" if type(i) is int and 0<=i<256 else ""',
        'suffix=f" | index={i}" if type(i) is int and 0<=i<512 else ""',
        "poll.py diagnostic index bound",
    )

    # 3. Add optional progress sync hook to wait_worker() and worker()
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

    # 4. In once(), fetch prior progress before execute and sync during worker()
    old_exec = '''                    if job["schema"]==15:
                        fetch_runtime(send,work)
                    out=execute(work,job)'''
    new_exec = '''                    if job["schema"]==15:
                        fetch_runtime(send,work)
                    if job.get("schema")==15 and job.get("mode")=="review":
                        _fetch_progress(send,key,m,work)
                    if execute is worker and job.get("schema")==15 and job.get("mode")=="review":
                        out=execute(work,job,sync=_make_progress_sync(send,key,work))
                    else:
                        out=execute(work,job)'''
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
