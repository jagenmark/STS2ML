"""Read-only Schema 15 Block 1 export for Notes. One host per CPU worker.

The native BF16 policy alone chooses actions. The matching public FP32 critic
measures macro values and the effect of adding each offered card to that deck.
"""

# Set native thread limits and process priority before importing NumPy or Torch.
# ruff: noqa: E402
from schema15_eval_cli import parse_full_args

if __name__ == "__main__":
    args = parse_full_args(__doc__)


from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from multiprocessing.util import Finalize
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import psutil


def idle_process(process):
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity(process.cpu_affinity()[-1:])


if __name__ == "__main__" and "--idle" in sys.argv:
    idle_process(psutil.Process())
if __name__ in ("__main__", "__mp_main__"):
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
from schema15_scratch_eval import KEYS, LIVE, block1, check, panel, torch
from schema15_eval_milestone import entry_rarities
from schema15.model import Actor, Critic, SHAPES
from schema15.accelerated import FastRows
from schema15.native_actor import DLL, NativeActor, Staged
from schema15.export import export_actor
from schema15.manifest import manifest_hash, execution_fingerprint
from schema15 import overlap_runner as runner
from schema15.overlap_runner import digest, state_fingerprint, verify_native_parity
from schema14_report import Trace, legacy, summarize_card_modifications
from schema14_valuation import intervene, stats
from observations import deck_card
import schema15_inventory as inventory


def allowed_execution_fingerprints(version, scratch):
    allowed = {execution_fingerprint()} | runner.COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS
    if scratch:
        for boundary, name in (
            (3072, "PRE_SCRATCH02_EXECUTION"),
            (4608, "PRE_SCRATCH03_EXECUTION"),
            (6144, "PRE_SCRATCH04_EXECUTION"),
            (7168, "PRE_SCRATCH05_EXECUTION"),
            (7191, "PRE_REPLAY_EXECUTION"),
            (8192, "PRE_GAPV10_EXECUTION"),
        ):
            if version <= boundary and hasattr(runner, name):
                allowed.add(getattr(runner, name))
    return allowed


def pinned(version):
    ck = LIVE / "train" / f"v{version}.pt"
    meta = json.loads(ck.with_suffix(".json").read_bytes())
    c = meta["contract"]
    if not (
        ck.with_suffix(".pin").is_file()
        and c["schema"] == 15
        and c["clock"]["version"] == version
        and tuple(c["shape"]) == SHAPES[1]
        and c["bundle"] == panel.bundle.SIGNATURE
        and c["native"] == digest(DLL)
        and c["manifest"] == manifest_hash()
        and c["execution_fingerprint"] in allowed_execution_fingerprints(version, "scratch" in c)
        and ck.stat().st_size == meta["bytes"]
        and digest(ck) == meta["sha256"]
    ):
        raise ValueError("Unpinned or incompatible Schema 15 checkpoint")
    return ck, meta


class Policy:
    def __init__(self, path, key, fingerprint):
        weights = torch.load(path, map_location="cpu", weights_only=False)[key]
        if state_fingerprint(weights) != fingerprint:
            raise ValueError("Invalid weight fingerprint")
        self.actor = Actor(SHAPES[1]).eval()
        self.critic = Critic().eval()
        for prefix, module in (("actor.", self.actor), ("critic.", self.critic)):
            module.load_state_dict(
                {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
            )
        self.native = NativeActor(export_actor(self.actor, bf16=True))
        if not self.native.bf16 or digest(Path(self.native.dll._name)) != digest(DLL):
            raise ValueError("Unexpected native actor")

    def value(self, decision):
        context = self.actor(decision).context[None]
        z, _ = self.critic(context, torch.tensor([True]))
        value = self.critic.expectation(z).item()
        if not math.isfinite(value):
            raise ValueError("Nonfinite public value")
        return value

    def offers(self, frame, base, game):
        for card in frame.state["cards"]:
            level = card.get("upgrades", card.get("upgrade_level", int(bool(card.get("upgraded")))))
            altered = intervene(frame.state, "card", deck_card(card, level))
            d = panel.cross.project_student(
                altered, frame.actions, mode=1, calculate=True, cache=game.cache, facts=game.facts
            )
            yield dict(
                id=card["id"],
                name=legacy.item_name(card),
                upgrades=level,
                act=frame.state["context"]["act"],
                delta=self.value(d) - base,
            )


def init(path, key, fingerprint, work, idle, stack=None):
    global policy, session
    check()
    torch.set_num_threads(1)
    policy = Policy(path, key, fingerprint)
    if stack is None:
        stack = ExitStack()
        Finalize(None, stack.close, exitpriority=10)
    panel.ARM = work
    session = panel.StudentGame(stack)
    if idle:
        idle_process(psutil.Process(session.env._host._proc.pid))


def _predict(native, decision, cache):
    if isinstance(native, NativeActor) and isinstance(cache, FastRows):
        decision = Staged.accelerated(decision, cache)
    return native.predict([decision])


class _FullEpisode(legacy.EpisodeTrace):
    """Avoid re-ranking dominated inventory entries after combat projection."""

    _combat = False

    def observe_card_state(self, state, board):
        self._combat = state is board and state["decision"] == "combat_play"
        try:
            super().observe_card_state(state, board)
        finally:
            self._combat = False

    def observe_cards(self, cards, source):
        if not self._combat:
            return super().observe_cards(cards, source)

        # A later shop lookup can depend on the winning rank. Keep the full
        # legacy payload unless even an unaltered copy could not improve it.
        best = False, {"deck": 0, "pile": 1, "hand": 6}[source]
        inventory = self.cards
        for card in cards or ():
            if type(card) is dict and type(ident := card.get("id")) is str:
                if "upgrades" in card:
                    level = card["upgrades"]
                elif "upgraded" in card:
                    level = int(bool(card["upgraded"]))
                else:
                    level = 0 if card.get("after_upgrade") else None
                if type(level) is int or "upgrades" not in card:
                    previous = inventory.get((ident, level))
                    if previous is not None and previous[0] <= best:
                        continue
            super().observe_cards((card,), source)


@torch.inference_mode()
def play(seed):
    check()
    trace = Trace(seed, episode_factory=_FullEpisode)
    observer = panel.cross.Trace(session)
    frame = observer.start(seed, 0, True)
    values = []
    entries = {}
    while not frame.done:
        act = frame.state.get("act")
        if act in (2, 3) and act not in entries:
            entries[act] = entry_rarities(frame.state)
        if frame.steps % 128 == 0:
            check()
        _, _, d = observer.observe(frame)
        result = _predict(policy.native, d, session.cache)
        logits = result.logits[0]
        if (
            not result.legal.all()
            or logits.shape != (len(d.bindings),)
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Invalid legal mask or logits")
        picked = int(np.argmax(logits))
        action = d.bindings[picked]
        value = policy.value(d) if d.macro else None
        if (
            d.macro
            and frame.state["decision"] == "card_reward"
            and action.kind
            in ("select_card_reward", "skip_card_reward", "choose_card_reward_alternative")
        ):
            inventory.observe(trace.t, seed, frame, value)
            values.extend(policy.offers(frame, value, session))
        before = replace(frame, actions=d.bindings)
        if action.kind == "select_map_node":
            log = session.env._host.folder / "engine.log"
            offset = log.stat().st_size
        frame = session.step(action)
        trace.step(before, picked, frame.state, logits, value)
        if action.kind == "select_map_node":
            with log.open("rb") as stream:
                stream.seek(offset)
                trace.t.route.observe_treasure(stream.read().splitlines(), before.state["player"])
    if not frame.step_limit and frame.state.get("decision") != "game_over":
        raise ValueError("Incomplete Block 1 game")
    row, t = trace.finish(session.env)
    for act, counts in entries.items():
        if counts:
            row[f"act{act}_rarities"] = counts
    return row, t, values


def telemetry(t, values):
    """JSON resume data for the legacy reducers, with bounded public probes stored separately by capture."""
    fields = (
        "rewards",
        "smith",
        "rest_site",
        "encounters",
        "calibration_values",
        "potion_actions",
        "purchases",
        "removed",
        "removal_choices",
        "transform_choices",
        "enchant_choices",
        "leaves",
        "remove_requests",
    )
    events = [
        dict(e, offered=sorted(e["offered"]), chosen=sorted(e["chosen"]))
        for e in t.event_visits.values()
    ]
    return dict(
        {k: getattr(t, k) for k in fields},
        values=values,
        visits=list(t.visits),
        affordable=list(t.affordable),
        removable_curses=list(t.removable_curses.items()),
        event_visits=events,
        shop_visits=list(t.shop_visits.values()),
    )


def restore(data):
    t = SimpleNamespace(**data)
    t.removable_curses = {tuple(k): v for k, v in t.removable_curses}
    t.shop_visits = dict(enumerate(t.shop_visits))
    t.event_visits = dict(enumerate(t.event_visits))
    return t


def card_values(traces):
    groups = defaultdict(list)
    for t in traces:
        for v in t.values:
            groups[v["id"], v["upgrades"]].append(v)
    rows = []
    for (ident, level), group in groups.items():
        by_act = defaultdict(list)
        for v in group:
            by_act[str(v["act"])].append(v["delta"])
        suffix = "+" if level == 1 else f"+{level}" if level else ""
        rows.append(
            dict(
                id=ident,
                upgrades=level,
                name=group[0]["name"].rstrip("+") + suffix,
                payload_source="reward",
                by_act={a: stats(ds) for a, ds in by_act.items()},
                **stats([v["delta"] for v in group]),
            )
        )
    return sorted(rows, key=lambda r: (-r["delta_v"], r["id"], r["upgrades"]))


def summarize(results, identity):
    legacy.N = len(results)
    traces = [t for _, t in results]
    shop = legacy.summarize_shop(traces)
    modifications = summarize_card_modifications(traces)
    removals = modifications["removals"]
    shop["card_removals"], curses = legacy.summarize_removals(traces, removals["total"])
    shop["shop_card_removals"] = removals["shop"]["cards"]
    summary = dict(
        **identity,
        act_list="seeded",
        seeds=len(results),
        evaluated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **legacy.summarize(results),
        shop=shop,
        curses=curses,
        card_modifications=modifications,
        **legacy.summarize_telemetry(results),
        card_values=card_values(traces),
        card_valuation="public-fp32-add-at-offer",
    )
    reward = summary["card_reward"]
    skips = defaultdict(int)
    for row, t in results:
        if row["status"] == "terminal":
            for choice in t.rewards:
                for card in choice["cards"]:
                    skips[card["id"]] += choice["skip"]
    for card in reward["all_cards"]:
        card["skips"] = skips[card["id"]]
        card["skip_rate_pct"] = legacy.percentage(card["skips"], card["offered"])
    return summary


def checksum(data):
    return hashlib.sha256(
        json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def load_game(folder, seed, identity, index):
    cache = json.loads((folder / "games" / f"{seed}.json").read_bytes())
    if cache.pop("checksum") != checksum(cache) or cache["identity"] != identity:
        raise ValueError("Stale or corrupt game")
    route = folder / "routes" / f"{seed}.json"
    if digest(route) != cache["route"]:
        raise ValueError("Route changed")
    payload = json.loads(route.read_bytes())
    row = payload["receipt"]
    if not (
        row["seed"] == seed == payload["seed"]
        and payload["checkpoint"] == folder.name
        and type(row["win"]) is bool
        and 0 < row["steps"] <= 3000
        and (
            row["status"] == "terminal"
            or (row["status"] == "step_limit" and row["steps"] == 3000 and not row["win"])
        )
    ):
        raise ValueError("Invalid game receipt")
    version, key = identity["checkpoint"], identity["weights"]
    paired = LIVE / f"paired-{version}" / f"block1-{key}-{index:03}.json"
    if paired.exists():
        ref = json.loads(paired.read_bytes())
        if (
            ref["checkpoint"],
            ref["seed"],
            ref["actor"],
            ref["won"],
            ref["steps"],
            ref["capped"],
        ) != (identity["sha256"], seed, key, row["win"], row["steps"], row["step_limit"]):
            raise ValueError(f"Mismatch with original panel for {seed}")
    return row, restore(cache["telemetry"])


def capture(folder, seeds, identity, workers, args, results):
    probes = inventory.Inventory()
    for _, t in results.values():
        probes.extend(*inventory.unpack(t))
    missing = [s for s in seeds if s not in results]
    if not missing:
        return
    with ExitStack() as stack:
        if workers == 1:
            init(*args, stack=stack)
            games = map(play, missing)
        else:
            pool = stack.enter_context(
                ProcessPoolExecutor(workers, initializer=init, initargs=args)
            )
            games = (
                result
                for i in range(0, len(missing), workers * 2)
                for result in pool.map(play, missing[i : i + workers * 2])
            )
        for n, (seed, (row, t, values)) in enumerate(zip(missing, games, strict=True), 1):
            check()
            if row["seed"] != seed:
                raise ValueError("Wrong seed")
            legacy.publish_routes(folder, [(row, t)])
            cache = dict(
                identity=identity,
                route=digest(folder / "routes" / f"{seed}.json"),
                telemetry=telemetry(t, values),
            )
            if probe := probes.save(t):
                cache["telemetry"]["inventory_probe"] = probe
            legacy.write(
                folder / "games" / f"{seed}.json",
                dict(cache, checksum=checksum(cache)),
                compact=True,
            )
            results[seed] = load_game(folder, seed, identity, seeds.index(seed))
            print(f"{seed} {len(seeds) - len(missing) + n}/{len(seeds)}", flush=True)


def evaluate(version, weight_key="ema5m", workers=1, limit=192, idle=False, output=None):
    import msvcrt

    if (
        weight_key not in KEYS
        or not 1 <= limit <= 192
        or not 1 <= workers <= 6
        or (idle and workers != 1)
    ):
        raise ValueError("Require 1-192 games and 1-6 workers (one worker for --idle)")
    check()
    verify_native_parity(SHAPES[1])
    seeds = block1()
    if seeds != [f"S15_BLOCK1_{i:07d}" for i in range(192)]:
        raise ValueError("Unexpected development seeds")
    seeds = seeds[:limit]
    ck, meta = pinned(version)
    identity = dict(
        schema=15,
        checkpoint=f"v{version}",
        sha256=meta["sha256"],
        weights=weight_key,
        policy="greedy",
        panel="S15_BLOCK1",
        runtime="schema15-bf16-v1",
    )
    folder = ((output or LIVE / "ema-eval") / f"s15-v{version}-{weight_key}-block1").resolve()
    if folder.is_relative_to((LIVE / "train").resolve()):
        raise ValueError("Never write into the training directory")
    (folder / "games").mkdir(parents=True, exist_ok=True)
    with (folder / "capture.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        return publish(folder, identity, seeds, workers, idle, ck, meta)


@torch.inference_mode()
def inventory_values(results, ck, key, fingerprint):
    probes = inventory.Inventory()
    for _, trace in results:
        probes.extend(*inventory.unpack(trace))
    if not probes.samples:
        return {}
    check()
    torch.set_num_threads(1)
    model = Policy(ck, key, fingerprint)
    facts = panel.Facts(search=panel.Native(solve=panel.kernels().solve))
    cache = panel.FastRows(panel._codec().json.encode)

    def infer(state, actions):
        d = panel.cross.project_student(state, actions, mode=1, calculate=True, cache=cache, facts=facts)
        return model.value(d)

    return inventory.score(probes, infer, check, legacy.item_name)


def publish(folder, identity, seeds, workers, idle, ck, meta):
    limit = len(seeds)
    key = identity["weights"]
    args = ck, key, meta["contract"]["hashes"][key], folder, idle
    summary = folder / "summary.json"
    old = json.loads(summary.read_bytes()) if summary.exists() else None
    if old and (old["seeds"] > limit or any(old[k] != v for k, v in identity.items())):
        raise ValueError("Refusing to shrink or replace a published panel")
    games = {}
    for i, seed in enumerate(seeds):
        if (folder / "games" / f"{seed}.json").exists():
            games[seed] = load_game(folder, seed, identity, i)
        elif old and i < old["seeds"]:
            raise ValueError("Published game missing from cache")
    capture(folder, seeds, identity, workers, args, games)
    results = [games[seed] for seed in seeds]
    report = summarize(results, identity)
    report.update(inventory_values(results, ck, key, args[2]))
    check()
    if pinned(meta["contract"]["clock"]["version"]) != (ck, meta):
        raise ValueError("Checkpoint changed during evaluation")
    receipts = [row for row, _ in results]
    if old and old["seeds"] == limit:
        report["evaluated_at"] = old["evaluated_at"]
        if (
            json.loads(json.dumps(report)) != old
            or json.loads((folder / "receipts.json").read_bytes()) != receipts
        ):
            raise ValueError("Conflicting published evaluation")
    else:
        legacy.write(folder / "receipts.json", receipts)
        legacy.write(summary, report)
    return folder


if __name__ == "__main__":
    print(evaluate(**vars(args)))
