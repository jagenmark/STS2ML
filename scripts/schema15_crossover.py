"""Greedy S15 domain crossover on the fixed Block 1 panel. CPU only."""
import json
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed

import schema15_eval_milestone as ev
from schema15.native_actor import Staged
from schema15.overlap_collect import project_student, student_event
from schema14_practice import combat

ROOT = ev.REPO / "artifacts"
PHASE = ROOT / "s15-phase3"
LIVE = ROOT / "public-ppo-schema15-v114-main"
OUT = ROOT / "s15-cross-v512"
ARMS = ("00", "RR", "EE", "0R", "R0", "0E", "E0")


def encounter_identity(state):
    """Match legacy ppo_actor telemetry without initializing its certified rollout host."""
    board = state.get("combat_state") or state
    ident = (board.get("encounter_id") or state.get("encounter_id")
             or (board.get("context") or {}).get("encounter_id")
             or (state.get("context") or {}).get("encounter_id"))
    if ident:
        return ident
    monsters = sorted(enemy["id"] for enemy in board.get("enemies") or ()
                      if (enemy.get("id") or "").startswith("MONSTER."))
    return "+".join(monsters) or None


class Router:
    def __init__(self, macro, combat, *, session=None):
        self.actors = (combat, macro)
        self.counts = Counter()
        self.session = session

    def predict(self, decisions):
        d, = decisions
        self.counts["macro" if d.macro else "combat"] += 1
        if self.session is not None:
            # StudentGame.start replaces the projection cache after Router construction.
            decisions = [Staged.accelerated(d, self.session.cache)]
        return self.actors[int(d.macro)].predict(decisions)


class Trace:
    def __init__(self, dual):
        self.start = dual.start
        self.dual = dual
        self.fights = []
        self.choices = []
        self.last = None
        self.tail = deque(maxlen=32)

    def observe(self, frame):
        env, state = self.dual.env, frame.state
        view = (student_event(env.event_state(state)) if state["decision"] == "event_choice"
                else env.sequence_state(state))
        facts = self.dual.facts
        if state["decision"] in ("map_select", "rest_site"):
            facts = env.route_facts(facts)
        d = project_student(view, frame.actions, mode=1, selection_source=env.source,
                            calculate=True, cache=self.dual.cache, facts=facts)
        result = None, None, d
        self.d = result[-1]
        self.state = frame.state
        return result

    def step(self, action):
        s = self.state
        ctx = s.get("context") or {}
        room = ctx.get("room_type")
        loc = [ctx.get("act"), ctx.get("floor"), room]
        ident = encounter_identity(s) if combat(s) else None
        if ident and (not self.fights or self.fights[-1][:3] != loc):
            self.fights.append(loc + [ident, ctx])
        if self.d.macro and len(self.d.menu) > 1:
            option = None
            if s["decision"] == "rest_site" and "option_index" in action.args:
                option = s["options"][action.args["option_index"]]
            self.choices.append([s["decision"], action.kind, action.args, option])
        self.last = loc + [ident, s["decision"], ctx]
        self.tail.append([s['decision'], str(action), (s.get('combat_state') or s).get('round')])
        return self.dual.step(action)


def game(dual, arm, seed, index):
    from schema15.distill_collect import Dual

    trace = Trace(dual)
    macro, combat = (actors[k] for k in arm)
    native = type(dual) is Dual and type(macro) is ev.NativeActor and type(combat) is ev.NativeActor
    router = Router(macro, combat, session=dual if native else None)
    row = ev.run_game(trace, router, seed, index)
    if sum(router.counts.values()) != row["steps"]:
        raise ValueError((arm, seed, row))
    if row["capped"]:
        row["cap_tail"] = list(trace.tail)
    return dict(row, seed=seed, fights=trace.fights, last=trace.last,
                choices=trace.choices, routed=router.counts)


def init(teachers, blobs):
    global actors, worker
    worker = ev.Worker(PHASE, teachers)
    actors = {k: ev.NativeActor(blob) for k, blob in blobs.items()}


def evaluate(task):
    arm, i, seed, expected = task
    row, retries = worker.run(game, arm, seed, 2*i + int(arm == "EE"))
    for k, v in expected.items():
        if row[k] != v:
            raise ValueError((arm, i, k, row[k], v))
    row["retries"] = retries
    path = OUT / f"{arm}-{i:03}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(path)
    return arm, i


def main():
    ev.torch.set_num_threads(1)
    ev.guard()
    OUT.mkdir(exist_ok=True)
    ref = ev.ds.read(LIVE / "eval_v512_192.json")
    seeds = ev.ds.read(PHASE / "seeds.json")["panels"]["block1"]
    assert seeds == ref["seeds"] and len(set(seeds)) == 192
    blobs = {k: ev.extract_actor_blob(LIVE / "train" / f"v{v}.pt", mode)
             for k, v, mode in [("0", 0, "raw"), ("R", 512, "raw"), ("E", 512, "ema")]}
    teachers = ev.Teacher(PHASE / "teacher" / ev.NAME).teachers
    with ProcessPoolExecutor(6, initializer=init, initargs=(teachers, blobs)) as pool:
        for group in (ARMS[:3], ARMS[3:]):
            tasks = []
            for i, seed in enumerate(seeds):
                for arm in group:
                    expected = {"00": dict(won=ref["v0_wins"][i]), "RR": ref["raw"][i],
                                "EE": ref["ema"][i]}.get(arm, {})
                    path = OUT / f"{arm}-{i:03}.json"
                    if path.exists():
                        old = ev.ds.read(path)
                        assert old["seed"] == seed and all(old[k] == v for k,v in expected.items())
                    else:
                        tasks.append((arm, i, seed, expected))
            jobs = [pool.submit(evaluate, task) for task in tasks]
            try:
                for n, job in enumerate(as_completed(jobs), 1):
                    result = job.result()
                    if n % 24 == 0:
                        print(result, n, len(tasks), flush=True)
            finally:
                for job in jobs:
                    job.cancel()


if __name__ == "__main__":
    main()
