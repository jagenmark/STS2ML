"""CPU tests for scripts/patch_cloud_evaluator.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patch_cloud_evaluator as patcher


MINIMAL_EVALUATE = '''"""Test stub matching target-eval/bridge/evaluate.py anchors."""
import hashlib
import json
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

clock = time.perf_counter
DATA = Path("data/full")


class SolverMismatch(Exception):
    pass


class Blocked(Exception):
    pass


class _Integrity(Exception):
    pass


class _PoolFailure(Exception):
    pass


runtime15 = SimpleNamespace(PIN="0" * 64, Integrity=_Integrity)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes().decode("utf-8"))


def require(ok, why):
    if not ok:
        raise Blocked(why)


ARGS = dict(choose_option="option_index",select_map_node="col row",play_card="card_index",
            select_cards="indices",select_bundle="bundle_index",select_card_reward="card_index",
            choose_card_reward_alternative="option_id",buy_card="card_index",
            buy_relic="relic_index",buy_potion="potion_index",discard_potion="potion_index",
            use_potion="potion_index",remove_card="",leave_room="",end_turn="",
            skip_select="",skip_card_reward="")


def validate(row):
    for cmd in row["start"]["commands"]:
        action, args = cmd["action"], cmd["args"]
        require(action in ARGS, "invalid replay command")
        for key, v in args.items():
            if key == "option_id":
                require(v=="SACRIFICE","unsupported reward")


def verified(a,cap,folder):
    if cap.get("raw",{}).get("context",{}).get("room_type")!="Elite":
        return combat.verified_solver(a,cap,folder)
    return combat.verified_solver(a,cap,folder)


def panel(work, job):
    if job["schema"]==14:
        return [("anchor", read(DATA/"anchor.json")[0])]
    doc = read(work / "openings.json")
    rows = []
    seen = set()
    for track in ("openings", "hp_bleed"):
        for r in doc.get(track, []):
            validate(r)
            key = digest(r["start"])
            require(key not in seen and len(rows)<256,"duplicate or oversized panel")
            seen.add(key)
            rows.append((track, r))
    return rows


def recommendations(results):
    return {"total": len(results)}


def start_session(source, work, job, report, stack):
    return _SESSION_FACTORY(work, job, report)


def evaluate(work,report,*,indices=None):
    job=read(work/"job.json")
    rows=panel(work,job)
    ids=list(range(len(rows))) if indices is None else list(indices)
    require(ids and ids==sorted(set(ids)) and all(pool.integer(i) and i<len(rows) for i in ids),
            "invalid opening index")
    review=job["schema"]==15 and job["mode"]=="review"
    count=min(pool.capacity(),len(ids)) if review else 1
    report.update(k=5,planned=len(ids),results=[])
    if review:
        print(f"review workers={count} openings={len(ids)}",file=sys.stderr,flush=True)
    received={}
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

        pool.schedule(work,ids,count,accept)
    pool.check(not (received.keys() & failures.keys()))
    pool.check(received.keys() | failures.keys() == set(ids))
    report["results"]=pool.finish([i for i in ids if i not in failures],received)
    if failures:
        report["failures"]=[failures[i] for i in sorted(failures)]
        report.update(report["failures"][0])
        raise Blocked(report["reason"])
    report.pop("index",None)
    report.pop("stage")


def safe_failure(exc):
    return type(exc).__name__


def main(work,*,indices=None):
    tic=clock()
    report={"stage":"capture validation"}
    status="complete"
    try:
        evaluate(work,report,indices=indices)
    except (Blocked,runtime15.Integrity,pool.PoolFailure) as exc:
        status="blocked"
        report["reason"]=str(exc)
    except Exception as exc:
        status="blocked" if isinstance(exc,(ValueError,TypeError,KeyError,IndexError)) else "error"
        report["reason"]=safe_failure(exc)
    if report.get("results"):
        rows=report["results"]
        report["per_encounter"]=recommendations(rows)
        draws=[d for r in rows for d in [r["greedy"],*r["samples"]]]
        report["performance"]=dict(policy_seconds=sum(d["seconds"] for d in draws),
            restore_seconds=sum(d["restore_s"] for d in draws),
            solver_seconds=sum(r["solver"]["seconds"] for r in rows),
            policy_steps=sum(d["steps"] for d in draws))
    report["seconds"]=clock()-tic
    (work/"output.json").write_text(json.dumps(dict(status=status,report=report),allow_nan=False))
'''

MINIMAL_POLL = '''"""Test stub matching target-eval/bridge/poll.py anchors."""
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

MAX_RESULT = 8 << 20
PROGRESS = re.compile(rb"progress\\n")
FAILURE = re.compile(rb"blocked index=([0-9]{1,3}) stage=solver verification reason=(SOLVER_[A-Z_]{1,32})\\n")
SOLVER_CODES = frozenset({"SOLVER_TIMEOUT"})
STAGES = frozenset({"offline evaluation"})
REASONS = frozenset({"validation failed"})


class Invalid(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def decode(raw):
    return json.loads(raw.decode("utf8"))


def sha(raw):
    import hashlib
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def metadata(m):
    check(type(m["schema"]) is int and m["schema"] in (14,15)
          and type(m["version"]) is int and 0<=m["version"]<2**63
          and type(m["run"]) is str and len(m["run"])<=512, "bad metadata types")
    return m


def strip_provenance(job):
    return dict(job)


def unpack(raw, m, work):
    import io, zipfile
    from types import SimpleNamespace
    HEX = re.compile("[0-9a-f]{64}")
    runtime15 = SimpleNamespace(PIN="0" * 64)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = set(z.namelist())
        job = decode(z.read("job.json"))
        if m["schema"]==14:
            check(job==dict(mode="smoke",schema=14,version=28836) and names=={"job.json"},
                  "only v28836 smoke is supported for S14")
        else:
            check(job["mode"] in ("review","smoke") and "ema.pt" in names, "invalid S15 job")
            (work/"ema.pt").write_bytes(z.read("ema.pt"))
            (work/"openings.json").write_bytes(z.read("openings.json"))
        (work/"job.json").write_bytes(encode(job))
        return job


def atomic(path, raw):
    path.write_bytes(raw)


def request(send, method, path, limit, data=None, expected=None):
    if data is not None:
        check(len(data)<=MAX_RESULT,"result too large")
    for attempt in range(3):
        try:
            code,raw=send(method,path,limit,data)
            if code in (408,429,500,502,503,504):
                raise OSError("transient HTTP error")
            allowed=(200,201) if method=="PUT" else ((200,204) if path=="/v1/latest" else (200,))
            check(code in allowed, "unexpected HTTP status %d"%code)
            check(len(raw)<=limit and (code!=204 or not raw),"invalid response size")
            return None if code==204 else raw
        except (OSError,http.client.HTTPException):
            if attempt==2:
                raise
            time.sleep(0.01)


def wait_worker(proc,path,timeout):
    deadline=time.monotonic()+timeout
    with path.open("rb") as stream:
        while True:
            left=deadline-time.monotonic()
            if left<=0:
                raise subprocess.TimeoutExpired(proc.args,timeout)
            try:
                proc.wait(timeout=min(2,left))
            except subprocess.TimeoutExpired:
                pass
            while True:
                pos=stream.tell()
                line=stream.readline(512)
                if len(line)<512 and not line.endswith(b"\\n"):
                    stream.seek(pos)
                    break
                failed=FAILURE.fullmatch(line)
                if PROGRESS.fullmatch(line) or (failed and int(failed[1])<256 and
                                                failed[2].decode("ascii") in SOLVER_CODES):
                    print(line.decode("ascii").rstrip(),file=sys.stderr,flush=True)
            if proc.returncode is not None:
                return proc.returncode


def worker(work,job):
    rc=wait_worker(proc,work/"worker.log",600 if job["mode"]=="smoke" else 21600)
    return dict(status="complete",report=dict(rc=rc))


def diagnostic(receipt):
    status=receipt.get("status")
    report=receipt.get("report") or {}
    stage,reason=report.get("stage","offline evaluation"),report.get("reason","validation failed")
    i=report.get("index")
    suffix=f" | index={i}" if type(i) is int and 0<=i<256 else ""
    return f"{status} | {stage} | {reason}{suffix}"


def once(send,folder,execute=worker):
    m=dict(id="a"*64,bytes=10,schema=15,version=1024,run="public-ppo-schema15-v114-main")
    key=m["id"]
    work=folder/"work"
    work.mkdir(exist_ok=True)
    job=dict(schema=15,mode="review",version=1024,run=m["run"])
    if True:
        if True:
            if True:
                if True:
                    if job["schema"]==15:
                        fetch_runtime(send,work)
                    out=execute(work,job)
    return out
'''


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_row(i: int, *, include_reroll: bool = False):
    cmds = [{"cmd": "action", "action": "omit_card", "args": {"card_index": 0}}]
    if include_reroll:
        cmds.append({"cmd": "action", "action": "choose_card_reward_alternative", "args": {"option_id": "REROLL"}})
    return dict(index=i, start=dict(id=f"S15_BLOCK1_{i:07d}", commands=cmds))


def _make_result(i: int):
    draw = dict(seconds=0.1, restore_s=0.05, steps=5, alive=True, end_hp=50)
    return dict(index=i, greedy=draw, samples=[draw], solver=dict(seconds=0.2, alive=True, end_hp=55))


def test_patch_is_idempotent_and_fixes_validation_and_panel_limit(tmp_path):
    (tmp_path / "evaluate.py").write_text(MINIMAL_EVALUATE, encoding="utf-8")
    (tmp_path / "poll.py").write_text(MINIMAL_POLL, encoding="utf-8")

    first = patcher.patch_bridge_dir(tmp_path)
    assert first == {"evaluate.py": True, "poll.py": True}
    second = patcher.patch_bridge_dir(tmp_path)
    assert second == {"evaluate.py": False, "poll.py": False}

    ev = _load_module("patched_eval_val", tmp_path / "evaluate.py")
    assert ev.ARGS["omit_card"] == "card_index"
    assert ev.ARGS["include_card"] == "card_index"

    work = tmp_path / "work"
    work.mkdir()
    openings = [_make_row(i, include_reroll=(i == 0)) for i in range(268)]
    (work / "openings.json").write_text(json.dumps({"openings": openings, "hp_bleed": []}), encoding="utf-8")
    rows = ev.panel(work, {"schema": 15, "mode": "review"})
    assert len(rows) == 268


def test_chunked_retry_isolation_and_cross_container_resume(tmp_path, monkeypatch):
    (tmp_path / "evaluate.py").write_text(MINIMAL_EVALUATE, encoding="utf-8")
    (tmp_path / "poll.py").write_text(MINIMAL_POLL, encoding="utf-8")
    patcher.patch_bridge_dir(tmp_path)

    ev = _load_module("patched_eval_run", tmp_path / "evaluate.py")
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.syspath_prepend(str(repo_root))
    from experiments.silent_online.public_ppo.schema15.manifest import manifest_hash
    manifest = manifest_hash()

    work = tmp_path / "work"
    work.mkdir()
    jid = "b" * 64
    (work / "job_id.txt").write_text(jid, encoding="utf-8")
    job = dict(schema=15, mode="review", version=1024, run="public-ppo-schema15-v114-main", ema_sha256="c" * 64)
    (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
    openings = [_make_row(i) for i in range(20)]
    (work / "openings.json").write_text(json.dumps({"openings": openings, "hp_bleed": []}), encoding="utf-8")

    # Pre-seed progress for indices 0..3 as if resumed from Helmer
    prior = dict(
        job_id=jid,
        schema=15,
        version=1024,
        run=job["run"],
        results=[_make_result(i) for i in range(4)],
        failures=[],
    )
    (work / "progress.json").write_text(json.dumps(prior), encoding="utf-8")

    scheduled_chunks = []

    def fake_schedule(_work, chunk, _count, accept):
        scheduled_chunks.append(list(chunk))
        for idx in chunk:
            if idx == 7:
                # Transient worker error mid-chunk -> should retry idx=7..19 cleanly on fresh host
                accept(idx, dict(index=idx, stage="policy restore or replay", reason="ValueError"))
            accept(idx, dict(index=idx, manifest=manifest, result=_make_result(idx)))

    ev.pool = SimpleNamespace(
        PoolFailure=ev._PoolFailure,
        SOLVER_CODES=frozenset({"SOLVER_TIMEOUT"}),
        integer=lambda x: type(x) is int and x >= 0,
        capacity=lambda: 4,
        check=lambda ok: (_ for _ in ()).throw(AssertionError("check failed")) if not ok else None,
        validate=lambda i, row, res, d: None,
        progress=lambda *a: None,
        finish=lambda ids, rec: [rec[i] for i in ids],
        schedule=fake_schedule,
    )

    retried = []

    def fake_session(_work, _job, _report):
        def run(i, track, row):
            retried.append(i)
            if i == 11:
                raise ev.SolverMismatch("SOLVER_TIMEOUT")
            return _make_result(i)
        return run

    ev._SESSION_FACTORY = fake_session

    ev.main(work)
    out = json.loads((work / "output.json").read_text(encoding="utf-8"))
    # Indices 0..3 came from resumed progress, so schedule only saw 4..19 (16 rows)
    assert scheduled_chunks == [list(range(4, 20))]
    # Chunk aborted at idx=7 -> fallback retried 7..19; idx=7 passed on clean host, idx=11 isolated
    assert 7 in retried and 11 in retried
    assert out["status"] == "blocked"
    assert len(out["report"]["results"]) == 19
    assert [f["index"] for f in out["report"]["failures"]] == [11]
    assert out["report"]["failures"][0]["reason"] == "SOLVER_TIMEOUT"

    # Progress file on disk holds all 19 results + 1 isolated failure
    saved = json.loads((work / "progress.json").read_text(encoding="utf-8"))
    assert saved["job_id"] == jid
    assert len(saved["results"]) == 19 and len(saved["failures"]) == 1


def test_poll_progress_fetch_sync_and_512_index_limit(tmp_path):
    (tmp_path / "evaluate.py").write_text(MINIMAL_EVALUATE, encoding="utf-8")
    (tmp_path / "poll.py").write_text(MINIMAL_POLL, encoding="utf-8")
    patcher.patch_bridge_dir(tmp_path)

    poll = _load_module("patched_poll_run", tmp_path / "poll.py")
    assert "index=300" in poll.diagnostic({"status": "blocked", "report": {"stage": "offline evaluation", "reason": "validation failed", "index": 300}})

    calls = []
    jid = "a" * 64
    prior = json.dumps(dict(job_id=jid, schema=15, version=1024, run="public-ppo-schema15-v114-main", results=[{"index": 0}], failures=[])).encode()

    def send(method, path, limit, data=None):
        calls.append((method, path, data))
        if method == "GET" and path == "/v1/progress/" + jid:
            return 200, prior
        if method == "PUT" and path == "/v1/progress/" + jid:
            return 200, b""
        return 204, b""

    work = tmp_path / "work"
    work.mkdir()
    poll._fetch_progress(send, jid, dict(schema=15, version=1024, run="public-ppo-schema15-v114-main"), work)
    assert (work / "progress.json").read_bytes() == prior

    sync = poll._make_progress_sync(send, jid, work)
    updated = json.dumps(dict(job_id=jid, schema=15, version=1024, run="public-ppo-schema15-v114-main", results=[{"index": 0}, {"index": 1}], failures=[])).encode()
    (work / "progress.json").write_bytes(updated)
    sync()
    # Second call without file change should be a no-op
    sync()
    put_calls = [c for c in calls if c[0] == "PUT"]
    assert len(put_calls) == 1 and put_calls[0][1] == "/v1/progress/" + jid and put_calls[0][2] == updated


def test_s16_poll_unpack_and_victory_relics_and_solver_review(tmp_path, monkeypatch):
    import hashlib
    import io
    import zipfile

    (tmp_path / "evaluate.py").write_text(MINIMAL_EVALUATE, encoding="utf-8")
    (tmp_path / "poll.py").write_text(MINIMAL_POLL, encoding="utf-8")
    patcher.patch_bridge_dir(tmp_path)

    poll = _load_module("patched_poll_s16", tmp_path / "poll.py")
    ev = _load_module("patched_eval_s16", tmp_path / "evaluate.py")

    # 1. poll.py accepts schema 16 without ema.pt and validates openings_sha256
    m = poll.metadata(dict(id="a" * 64, bytes=128, schema=16, version=11776, run="s16-live-main"))
    assert m["schema"] == 16

    openings_doc = {
        "schema": 16,
        "version": 11776,
        "run": "s16-live-main",
        "openings": [
            dict(
                index=0,
                act_floor=15,
                encounter="MONSTER.TEST_SUBJECT",
                greedy_alive=False,
                start=dict(
                    id="S15_BLOCK1_0000000",
                    commands=[{"cmd": "action", "action": "omit_card", "args": {"card_index": 0}}],
                    hp=40,
                    maxhp=70,
                    potions=1,
                    floor=15,
                    loc=[3, 15],
                    room="Boss",
                    enemy="MONSTER.TEST_SUBJECT",
                    history=[],
                    opening="0" * 64,
                    raw={"decision": "combat_play", "player": {"hp": 40, "max_hp": 70, "potions": [{}]}},
                ),
            )
        ],
        "hp_bleed": [
            dict(
                index=1,
                act_floor=10,
                encounter="INFESTED_PRISM",
                greedy_alive=True,
                greedy_end_hp=15,
                start=dict(
                    id="S15_BLOCK1_0000001",
                    commands=[{"cmd": "action", "action": "end_turn", "args": {}}],
                    hp=55,
                    maxhp=70,
                    potions=0,
                    floor=10,
                    loc=[2, 10],
                    room="Elite",
                    enemy="MONSTER.INFESTED_PRISM",
                    history=[],
                    opening="1" * 64,
                    raw={"decision": "combat_play", "player": {"hp": 55, "max_hp": 70, "potions": []}},
                ),
            )
        ],
    }
    openings_raw = json.dumps(openings_doc, separators=(",", ":")).encode("utf-8")
    openings_sha = hashlib.sha256(openings_raw).hexdigest()
    job_doc = dict(
        mode="solver_review",
        schema=16,
        version=11776,
        run="s16-live-main",
        openings="openings.json",
        openings_sha256=openings_sha,
        runtime_sha256="0" * 64,
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("job.json", json.dumps(job_doc))
        z.writestr("openings.json", openings_raw)
    work = tmp_path / "s16_work"
    work.mkdir()
    unpacked = poll.unpack(buf.getvalue(), m, work)
    assert unpacked["schema"] == 16 and unpacked["mode"] == "solver_review"
    assert not (work / "ema.pt").exists()

    # 2. _victory_relic_heal handles Chosen Cheese (+1), Strawberry (+7), and both (+8), and rejects mismatch
    plan = {"AllEnemiesDead": True, "PlayerDead": False, "PlayerHp": 20, "PostCombatRelicHeal": 0}
    before_cc = {"player": {"hp": 20, "max_hp": 70, "relics": [{"id": "RELIC.CHOSEN_CHEESE"}]}}
    after_cc = {"decision": "card_reward", "player": {"hp": 21, "max_hp": 71, "relics": [{"id": "RELIC.CHOSEN_CHEESE"}]}}
    assert ev._victory_relic_heal(before_cc, after_cc, plan, 21) == 1

    before_sb = {"player": {"hp": 20, "max_hp": 70, "relics": []}}
    after_sb = {"decision": "card_reward", "player": {"hp": 27, "max_hp": 77, "relics": [{"id": "RELIC.STRAWBERRY"}]}}
    assert ev._victory_relic_heal(before_sb, after_sb, plan, 27) == 7

    after_both = {
        "decision": "card_reward",
        "player": {"hp": 28, "max_hp": 78, "relics": [{"id": "RELIC.CHOSEN_CHEESE"}, {"id": "RELIC.STRAWBERRY"}]},
    }
    assert ev._victory_relic_heal(before_cc, after_both, plan, 28) == 8

    # Unverified HP mismatch must still fail closed
    with pytest.raises(ev.Blocked, match="unverified victory relic reward"):
        ev._victory_relic_heal(before_cc, after_cc, plan, 99)

    # 3. S16 panel() omits S14 anchors and evaluate.main() handles solver_review rows without KeyError
    rows = ev.panel(work, unpacked)
    assert len(rows) == 2 and [t for t, _ in rows] == ["openings", "hp_bleed"]

    ev.pool = SimpleNamespace(
        PoolFailure=ev._PoolFailure,
        SOLVER_CODES=frozenset({"SOLVER_TIMEOUT"}),
        integer=lambda x: type(x) is int and x >= 0,
        capacity=lambda: 2,
        check=lambda ok: (_ for _ in ()).throw(AssertionError("check failed")) if not ok else None,
        progress=lambda *a: None,
    )

    def fake_isolated(_work, _job, _rows, i):
        track, r = _rows[i]
        cap = r["start"]
        return True, dict(
            index=i,
            track=track,
            encounter=r["encounter"],
            seed_id=cap["id"],
            capture_index=r["index"],
            menu_sha256=cap["opening"],
            source_sha256=ev.digest(cap),
            opening_sha256=ev.digest(cap),
            start_hp=cap["hp"],
            start_potions=cap["potions"],
            solver=dict(verified=True, alive=(i == 1), end_hp=35 if i == 1 else 0, potions_left=0, steps=12, seconds=0.5),
        )

    monkeypatch.setattr(ev, "_run_s16_opening_isolated", fake_isolated)
    (work / "job_id.txt").write_text("d" * 64, encoding="utf-8")
    ev.main(work)
    out = json.loads((work / "output.json").read_text(encoding="utf-8"))
    assert out["status"] == "complete"
    assert out["report"]["solver_summary"] == {"verified": 2, "survived": 1}
    assert out["report"]["performance"]["solver_seconds"] == pytest.approx(1.0)
    assert len(out["report"]["results"]) == 2
