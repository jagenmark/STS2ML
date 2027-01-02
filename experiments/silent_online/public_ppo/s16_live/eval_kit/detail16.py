"""One owner-serialized CPU process, one private S16 host, immutable Block 1 telemetry."""
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import eval16
import panel16 as p
from panel16 import need


def arms(report):
    def rank(k):
        s = report["summary"][k]
        return s["wins"], (s.get("act3_entry") or {}).get("n", 0)
    return ("ema" if rank("ema") > rank("ema5m") else "ema5m", "raw")


def reducers():
    before = sys.path[:]
    try:
        import schema15_full_eval as full
    finally:
        sys.path[:] = before
    need(Path(full.__file__).resolve() == Path.cwd()/"scripts/schema15_full_eval.py", "Foreign reducer")
    return full


class Policy:
    def __init__(self, restored, key, library, expected):
        import torch
        from schema16 import model, native, migration
        state = {"raw": restored.learner.model.state_dict(), "ema": restored.ema,
                 "ema5m": restored.learner.ema5m}[key]
        need(migration.runner.state_fingerprint(state) == restored.contract["hashes"][key],
             "Wrong detailed policy state")
        with torch.device("meta"):
            self.actor = model.Actor(migration.SHAPE, bf16=False)
            self.critic = model.reference.Critic()
        for prefix, module in (("actor.", self.actor), ("critic.", self.critic)):
            weights = {k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
            need(all(v.device.type == "cpu" and torch.isfinite(v).all() for v in weights.values()),
                 "Non-finite detailed weights")
            module.load_state_dict(weights, strict=True, assign=True)
            module.eval()
        blob = eval16.actor_bytes(restored)[key]
        need(sha256(blob).hexdigest() == expected, "Not the paired policy")
        self.native = native.NativeActor(blob, library)
        need(self.native.bf16 and self.native.shape == migration.SHAPE, "Wrong policy ABI")

    def value(self, decision):
        import torch
        need(decision.macro, "Expected macro value")
        context = self.actor(decision).context[None]
        z, _ = self.critic(context, torch.tensor([True]))
        value = self.critic.expectation(z).item()
        need(math.isfinite(value), "Nonfinite public value")
        return value


def reproject(state, actions, sample, *, baseline):
    # History was captured AFTER receive(), BEFORE dispatch. Observing twice would
    # consume the offer twice. Never feed an altered state back into the real lane.
    from schema15 import overlap_collect as oc
    from schema16 import collector, exact_search, forest, observation, offline, public_codec
    need(state["decision"] == "card_reward", "Unexpected intervention boundary")
    lane = observation.Lane.restore(sample["history"], projector=oc.project_student)
    encoder = forest.require_extension()
    facts = oc.Facts(search=exact_search.Search(encoder, public_codec.load()))
    frame = observation.Frame(state, actions, mode=1, owner_facts=True, facts=facts)
    d = lane._project(frame, cache=collector.CollectorRows(encoder.fast_encode))
    need(lane.snapshot() == sample["history"], "Changed historical boundary")
    if baseline:
        need(offline.fingerprint(d, history=sample["history"]["sha256"]) == sample["proof"],
             "Reconstructed public offer differs")
    return d


def offers(full, env, policy, trace, frame, seed, base):
    from schema16 import offline
    view, d = env.student.lane.last
    need(view.state == frame.state and view.actions is frame.actions and view.source is None
         and view.mode == 1 and view.bias is None and d is env.public_decision,
         "Unrepresented card-reward dependencies")
    history = env.student.lane.snapshot()
    sample = dict(history=history, proof=offline.fingerprint(d, history=history["sha256"]))
    before = reproject(frame.state, frame.actions, sample, baseline=True)
    need(abs(policy.value(before)-base) <= 1e-5, "Offer baseline differs")
    act = frame.state["context"]["act"]
    old = trace.samples.get(act)
    full.inventory.observe(trace, seed, frame, base)
    if trace.samples[act] is not old:
        trace.samples[act].update(sample)
    for card in frame.state["cards"]:
        level = card.get("upgrades", card.get("upgrade_level", int(bool(card.get("upgraded")))))
        altered = full.intervene(frame.state, "card", full.deck_card(card, level))
        value = policy.value(reproject(altered, frame.actions, sample, baseline=False))
        yield dict(id=card["id"], name=full.legacy.item_name(card), upgrades=level, act=act,
                   delta=value-base)
    need(env.student.lane.snapshot() == history and env._verify_public(), "Modified live public offer")


def contrasts(full, inventory, policy, guard):
    if not inventory.samples:
        return {}
    # Reuse the inherited item preference, exclusion, weighting, baseline and statistics.
    # score calls infer on the sample itself first, then on its interventions in order.
    remaining = iter(inventory.samples)
    current = actions0 = None
    def infer(state, actions):
        nonlocal current, actions0
        baseline = actions is not actions0
        if baseline:
            current = next(remaining)
            need(state is current["state"] and actions, "Inventory sample order")
            actions0 = actions
        return policy.value(reproject(state, actions, current, baseline=baseline))
    report = full.inventory.score(inventory, infer, guard, full.legacy.item_name)
    need(next(remaining, None) is None, "Skipped inventory sample")
    report["macro_sample"]["method"] = "s16-public-fp32-reward-v1"
    return report


def play(full, session, policy, index):
    seed = p.SEEDS[index]
    env = session.env
    scores = eval16.Scores(session, policy.native)
    trace = full.Trace(seed)
    frame = session.start(seed, index, True)
    values, entries = [], {}
    while not frame.done:
        if frame.steps % 128 == 0:
            eval16.guard(session.root)
        act = frame.state.get("act")
        if act in (2,3) and act not in entries:
            entries[act] = full.entry_rarities(frame.state)
        decision = env.public_decision
        base = decision.base
        logits = scores.predict([base]).logits[0]
        picked = scores.select(frame.state, base, logits, int(logits.argmax()))
        action = base.bindings[picked]
        value = policy.value(decision) if decision.macro else None
        if (decision.macro and frame.state["decision"] == "card_reward"
                and action.kind in ("select_card_reward","skip_card_reward","choose_card_reward_alternative")):
            values.extend(offers(full, env, policy, trace.t, frame, seed, value))
        before = replace(frame, actions=base.bindings)
        if action.kind == "select_map_node":
            log = env._host.folder/"engine.log"
            offset = log.stat().st_size
        frame = session.step(action)
        trace.step(before, picked, frame.state, logits, value)
        if action.kind == "select_map_node":
            with log.open("rb") as f:
                f.seek(offset)
                trace.t.route.observe_treasure(f.read().splitlines(), before.state["player"])
    need(frame.step_limit or frame.state.get("decision") == "game_over", "Incomplete game")
    row, trace_data = trace.finish(env)
    need(sum(scores.counts.values()) == row["steps"], "Incomplete native routing")
    for act, counts in entries.items():
        if counts:
            row[f"act{act}_rarities"] = counts
    return row, trace_data, values


def route_payload(full, directory, row, trace):
    acts = trace.route.export(trace)
    full.legacy.attach_choices(acts, dict(events=list(trace.event_visits.values()),
                                         rest_site=trace.rest_site, card_reward=trace.rewards))
    return dict(seed=row["seed"], checkpoint=directory.name, receipt=row,
                acts=acts, menus=trace.macro_choices.menus)


def read(path):
    value = json.loads(p.safe(path).read_bytes(), object_pairs_hook=p.unique)
    json.dumps(value, allow_nan=False)
    return value


def publish(path, obj):
    # Preserve the inherited checksum's insertion order, including telemetry dictionaries.
    raw = json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",",":")).encode()
    p.safe(path.parent)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    need(p.safe(path).read_bytes() == raw, f"Immutable export conflict {path}")


def paired(root, report, key, i, row):
    seed = p.SEEDS[i]
    ref = p.read(root/f"paired-v{report['version']}"/f"block1-{key}-{i:03}.json")
    p.check_game((seed,i,key), ref, report["s16"])
    need(row["seed"] == seed and type(row["win"]) is bool and type(row["steps"]) is int
         and (row["win"],row["steps"],row["step_limit"]) == (ref["won"],ref["steps"],ref["capped"])
         and row["status"] == ("step_limit" if ref["capped"] else "terminal"),
         "Detailed game differs from paired panel")


def arm(root, report, key, runtime, receipt, full):
    from schema16 import checkpoint
    v = report["version"]
    restored = checkpoint.restore(root/"train", runtime, expected_receipt=receipt, device="cpu")
    checkpoint.reopen(restored)
    expected = report["s16"]["actors"][key]
    policy = Policy(restored, key, runtime.library, expected)
    del restored
    folder = root/"ema-eval"/f"s16-v{v}-{key}-block1"
    for path in (folder.parent, folder, folder/"games", folder/"routes"):
        path.mkdir(exist_ok=True)
        p.safe(path)
    identity = dict(schema=16, checkpoint=f"v{v}", sha256=report["checkpoint"], weights=key,
                    policy="greedy", panel="S15_BLOCK1", runtime="schema16-bf16-abi2",
                    receipt=receipt, actor_sha256=expected, panel_sha256=p.digest(root/f"eval-v{v}.json"),
                    sources={Path(m.__file__).name:p.digest(Path(m.__file__)) for m in
                             (sys.modules[__name__],full,full.inventory,full.legacy,
                              sys.modules["schema14_report"],sys.modules["schema14_valuation"])})
    probes = full.inventory.Inventory()
    results, hashes = [], []
    summary = folder/"summary.json"
    with ExitStack() as stack:
        session = None
        gap = False
        for i,seed in enumerate(p.SEEDS):
            eval16.guard(root)
            game, route = folder/"games"/(seed+".json"), folder/"routes"/(seed+".json")
            if not game.exists():
                need(not summary.exists() and not (folder/"receipts.json").exists(), "Missing published game")
                gap = True
                if session is None:
                    session = eval16.Session(stack, root, runtime)
                row, t, values = play(full, session, policy, i)
                paired(root, report, key, i, row)
                publish(route, route_payload(full,folder,row,t))
                data = dict(identity=identity, route=p.digest(route), telemetry=full.telemetry(t,values))
                probe = probes.save(t)
                if probe:
                    data["telemetry"]["inventory_probe"] = probe
                publish(game, dict(data, checksum=full.checksum(data)))
                print(folder.name, i+1, seed, flush=True)
            else:
                need(not gap, "Non-prefix inventory cache")
            cache = read(game)
            need(cache.pop("checksum") == full.checksum(cache) and cache["identity"] == identity
                 and cache["route"] == p.digest(route), "Changed detailed receipt")
            payload = read(route)
            need(payload["seed"] == seed and payload["checkpoint"] == folder.name, "Wrong route")
            row, trace = payload["receipt"], full.restore(cache["telemetry"])
            paired(root, report, key, i, row)
            if not gap:
                probes.extend(*full.inventory.unpack(trace))
            results.append((row,trace))
            hashes.append([p.digest(game),cache["route"]])
    output = full.summarize(results,identity)
    inventory = full.inventory.Inventory()
    for _,trace in results:
        inventory.extend(*full.inventory.unpack(trace))
    output.update(contrasts(full,inventory,policy,lambda:eval16.guard(root)))
    output["files_sha256"] = sha256(p.encode(hashes)).hexdigest()
    if summary.exists():
        output["evaluated_at"] = read(summary)["evaluated_at"]
    eval16.guard(root)
    eval16.pinned(root/"train",v,runtime,receipt)
    need(identity["panel_sha256"] == p.digest(root/f"eval-v{v}.json"), "Panel changed")
    publish(folder/"receipts.json",[row for row,_ in results])
    publish(summary,output)
    return folder, p.digest(summary)


def evaluate(root, version, *, runtime, expected_receipt, parity=None):
    """Call under the same exclusive owner lock. Completed standard panel required."""
    root = Path(root).absolute()
    report = eval16.readback(root,version,runtime=runtime,expected_receipt=expected_receipt,parity=parity)
    full = reducers()
    with full.torch.no_grad():
        return {key:arm(root,report,key,runtime,expected_receipt,full) for key in arms(report)}
