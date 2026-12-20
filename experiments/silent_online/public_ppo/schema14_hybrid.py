"""One-off paired policy crossover. Never publishes into the ordinary EMA series."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import schema14_eval as ev
from schema14_env import _SNAPSHOT
from schema14_main import (MODE_MANIFEST, SEQUENCE_MANIFEST, CURSE_MANIFEST, CURSED,
                           EVENTS, EVENT_MANIFEST, CALC_MANIFEST, SEQUENCED, MODES)

BASE = ("sampled", "greedy")
CROSS = ("greedy_combat", "greedy_macro")
METRICS = ("floor", "a1", "a2", "reached_a3_boss", "act3_boss1_clear", "win", "step_limit")


def pick(logits, arm, macro, rng):
    if arm in BASE:
        return ev.choose(logits, arm, rng)
    if arm not in CROSS:
        raise ValueError("Unknown crossover arm")
    greedy = bool(macro) == (arm == "greedy_macro")
    if greedy:
        # Keep the same PCG64 index as sampled at each decision, even singletons.
        rng.random()
    return ev.choose(logits, "greedy" if greedy else "sampled", rng)


def compare(rows, n):
    def delta(a, b):
        diffs = [float(x)-float(y) for x,y in zip(a,b,strict=True)]
        mean = sum(diffs)/n
        se = math.sqrt(sum((x-mean)**2 for x in diffs)/(n*(n-1))) if n>1 else None
        return dict(mean=mean, higher=sum(d>0 for d in diffs), lower=sum(d<0 for d in diffs),
                    paired_se=se)
    result = {}
    for key in METRICS:
        values = {arm:[r[key] for r in rows[arm][:n]] for arm in BASE+CROSS}
        if any(len(v)!=n for v in values.values()) or n <= 0:
            raise ValueError("Unpaired panel")
        s,g,c,m = (values[a] for a in BASE+CROSS)
        result[key] = dict(totals={k:sum(v) for k,v in values.items()},
                           means={k:sum(v)/n for k,v in values.items()},
                           combat_given_sampled=delta(c,s), combat_given_greedy=delta(g,m),
                           macro_given_sampled=delta(m,s), macro_given_greedy=delta(g,c),
                           interaction=(sum(g)-sum(c)-sum(m)+sum(s))/n)
    return result


class Hybrid:
    pick = staticmethod(pick)

    def __init__(self, root, version):
        self.version = version
        name = f"v{version}"
        base = (root/"paired-evals"/f"{name}-192.json").read_bytes()
        self.base = json.loads(base)
        manifest = self.base["manifest"]
        if manifest not in MODES:
            raise ValueError("Unsupported hybrid manifest")
        # v12560 is the first mode checkpoint. Its entire reference panel
        # started after v2 was installed. Earlier unversioned panels are unsafe.
        if self.base.get("menu_rules") != _SNAPSHOT and not (
                "menu_rules" not in self.base and version == 12560 and manifest == MODE_MANIFEST
                and _SNAPSHOT == "s14-fast18b-seeded-a10-v2"):
            raise ValueError("Unknown baseline menu rules")
        self.rows = {k:self.base[k] for k in BASE}
        self.rows.update({k:[] for k in CROSS})
        archive = json.loads((root/"ema-archive"/f"{name}.json").read_bytes())
        self.protocol = dict(panel="S14_EVAL", checkpoint=name, weights="ema", menu_rules=_SNAPSHOT,
                             manifest=manifest, ema_sha256=archive["sha256"],
                             reference_sha256=hashlib.sha256(base).hexdigest(),
                             rng="PCG64-14000000+seed-index-one-draw-per-menu",
                             sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                      (Path(__file__), Path(ev.__file__), Path(__file__).with_name("schema14_env.py"),
                                       Path(__file__).with_name("schema14_macro.py"), Path(__file__).with_name("schema14_collect.py"))})
        if manifest in SEQUENCED:
            names = ["schema14_sequence_lane.py", "schema14_sequencing.py", "schema14_sequence_bundle.py"]
            if manifest in EVENTS:
                names.extend(["schema14_event_bundle.py", "schema14_event_rules.py", "schema14_events.py", "schema14_event_probe.py"])
            if manifest == CALC_MANIFEST:
                names.append("schema14_calc.py")
            if manifest in CURSED:
                names.append("schema14_curses.py")
            for name in names:
                self.protocol["sources"][name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        self.identity = hashlib.sha256(json.dumps(self.protocol,sort_keys=True).encode()).hexdigest()
        self.folder = root/"hybrid-evals"/name

    def validate(self, report):
        if (report["manifest"] != self.protocol["manifest"] or report["checkpoint"] != f"v{self.version}"
                or any(self.base[k] != report[k] for k in
                       ("checkpoint","manifest","weights","games","act_list","decisions","schema","half_life"))):
            raise ValueError("Hybrid baseline mismatch")
        for arm in BASE:
            if [r["seed"] for r in self.rows[arm]] != [f"S14_EVAL_{i:07d}" for i in range(192)]:
                raise ValueError("Wrong baseline seeds")

    def modes(self, i):
        # Replay sentinels through the lean receipt path before trusting controls.
        return BASE+CROSS if i in (0,97) else CROSS

    def accept(self, arm, i, receipt):
        if receipt["seed"] != f"S14_EVAL_{i:07d}" or receipt["status"] not in ("terminal","step_limit"):
            raise ValueError("Invalid hybrid receipt")
        if arm in BASE:
            if self.rows[arm][i] != receipt:
                raise ValueError(f"Control replay mismatch {arm} {i}")
        elif len(self.rows[arm]) == i:
            self.rows[arm].append(receipt)
        else:
            raise ValueError("Duplicate or unordered receipt")

    def summary(self, n):
        return compare(self.rows,n)

    def publish(self, n):
        data = dict(protocol=self.protocol, identity=self.identity, completed=n, timestamp=time.time(),
                    summary=self.summary(n), games={k:v[:n] for k,v in self.rows.items()})
        dest = self.folder/("finished.json" if n==192 else "progress.json")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
        tmp.replace(dest)
        print("paired",n,data["summary"]["reached_a3_boss"]["totals"],flush=True)


def main(version):
    dest = ev.OUT/"paired-evals"
    key = bytes.fromhex(os.environ.pop("S14_EVAL_KEY"))
    if len(key)!=32:
        raise ValueError("Invalid journal key")
    try:
        lock = os.open(dest/"cpu.lock",os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_TEMPORARY)
    except FileExistsError:
        return 75
    try:
        h = Hybrid(ev.OUT,version)
        h.folder.mkdir(parents=True,exist_ok=True)
        if (h.folder/"finished.json").exists():
            if json.loads((h.folder/"finished.json").read_bytes())["identity"] != h.identity:
                raise ValueError("Existing hybrid result has different protocol")
            return 0
        with ev.evaluation_window(dest, ev.budget):
            ev.evaluate(192,h.folder,key,hybrid=h)
        return 0
    except (ev.Headroom,ev.WindowTimeout) as exc:
        print(exc,flush=True)
        return 75
    finally:
        os.close(lock)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",required=True,type=int)
    raise SystemExit(main(parser.parse_args().version))
