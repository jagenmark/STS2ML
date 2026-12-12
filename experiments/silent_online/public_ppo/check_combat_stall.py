"""Audit one archived combat prefix and replay a different legal line in isolation.

The map save and recorded commands only enter the private simulator. Neural
networks receive the ordinary public actor rows. No live actor is controlled.
"""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from decision_panel import ready
from expert_stream import canonical, read_slot, row_digest, save_text
from pimc_eval import build_clone_host, lower_priority
from pimc_v2 import install
from policy_pilot import MAIN, digest, write


def verified_suffix(entry, late):
    commands = late["prefix"]
    n = len(entry["prefix"])
    if (not n or commands[:n] != entry["prefix"] or commands[0]["action"] != "select_map_node"
            or entry["save"] != late["save"] or entry["relics"] != late["relics"]
            or entry["episode"]["floors"] != late["episode"]["floors"]
            or len(commands) - n != late["episode"]["steps"] - entry["episode"]["steps"]):
        raise ValueError("Require one encounter and one decision per recorded command")
    return commands[n:]


def check_row(game, job, row):
    from rollout import snapshot_memory

    choices = [(a.kind, a.args) for a in game._pending[1]]
    public = [game._public_input, choices, snapshot_memory(game)]
    if (row_digest(row) != job["row_digest"] or canonical(choices) != canonical(job["actions"])
            or hashlib.sha256(canonical(public)).hexdigest() != job["digest"]):
        raise ValueError("Restored game differs from the archived public position or policy inputs")


def start(game, entry):
    # This is the training clone's normal save_restore, with no change of RNG.
    session = game._game
    save = save_text(entry)
    request = dict(cmd="save_restore", load=dict(cmd="load_save", json=save), map_relics=entry["relics"],
                   prefix=entry["prefix"], act_list="seeded")
    state, fingerprint = session._request_observation(request)
    session.specification = dict(seed=json.loads(save)["rng"]["seed"], act_list="seeded", ascension=10)
    session.history, session.sampled = [], False
    install(game, state, entry["memory"], fingerprint=fingerprint)
    ticket, row = game.features(include_teacher=False)
    check_row(game, entry, row)
    return ticket, row


def legal_command(menu, command):
    indices = [i for i, action in enumerate(menu) if action.command() == command]
    if len(indices) != 1:
        raise ValueError("Expected a single legal candidate for this command")
    return indices[0]


def describe(game, index):
    action = game._pending[1][index]
    out = dict(index=index, action=action.kind)
    if action.kind in ("play_card", "use_potion"):
        card = action.kind == "play_card"
        choices = game._state["hand"] if card else game._state["player"]["potions"]
        pos = action.args["card_index" if card else "potion_index"]
        item, = (c for c in choices if c["index"] == pos)
        out["id"] = item["id"]
        if card:
            out.update(cost=item["cost"], ethereal="Ethereal" in (item.get("keywords") or []),
                       upgrades=item.get("upgrades", 0))
    if "target_index" in action.args:
        out["target"] = action.args["target_index"]
    return out


def advance(game, decision, index):
    from ppo_actor import combat_active

    if not 0 <= index < len(decision[1][1]):
        raise ValueError("Not a legal action at this decision")
    game.step(decision[0], index)
    return game.features(include_teacher=False) if combat_active(game) else None


def follow(game, decision, commands):
    for command in commands:
        if decision is None:
            raise ValueError("Recorded commands extend beyond the end of combat")
        decision = advance(game, decision, legal_command(game._pending[1], command))
    if decision is None:
        raise ValueError("Expected another recorded combat decision")
    return decision


def continuation(game, decision, prefix, steps_left, weights, folder, min_gib):
    """Measure forced actions followed by the same frozen greedy EMA until exit."""
    from ppo_actor import capped_combat, infer_np

    if not prefix or len(prefix) > steps_left:
        raise ValueError("Choose a nonempty line inside the remaining episode budget")
    first = []
    for step in range(steps_left):
        if step % 128 == 0 and not ready(folder, min_gib):
            raise InterruptedError("Stopped before completing the continuation")
        forced = step < len(prefix)
        if forced:
            index = prefix[step]
        else:
            row = decision[1]
            logits = infer_np(weights, [row])[0, :len(row[1])]
            index = int(logits.argmax())
        if not 0 <= index < len(decision[1][1]):
            raise ValueError("Invalid forced action")
        if step < 8:
            action = describe(game, index)
        decision = advance(game, decision, index)
        if step < 8:
            first.append(dict(**action, forced=forced,
                              hp=[x["hp"] for x in game._state.get("enemies") or []]))
        if decision is None:
            if step + 1 < len(prefix):
                raise ValueError("Forced actions extend beyond the end of combat")
            break
    return dict(decisions=step + 1, initial=first, phase=game.phase,
                at_limit=decision is not None, hp=game._state["player"]["hp"],
                board=capped_combat(game._state))


def estimates(net, rows):
    from ppo_actor import distribution, infer_np

    result = {}
    for key, row in rows.items():
        logits, values, _ = infer_np(net, [row], with_value=True, all_values=True)
        result[key] = dict(p=distribution(logits[0, :len(row[1])]).tolist(), value=float(values[0]))
    return result


def lock(game, entry, late, commands, offset):
    """Replay the whole observation trace before using any counterfactual."""
    from ppo_actor import capped_combat

    decision = follow(game, start(game, entry), commands[:offset])
    index = legal_command(game._pending[1], commands[offset])
    info = dict(played=index, board=capped_combat(game._state), legal=[
        describe(game, i) for i in range(len(game._pending[1]))])
    rows = dict(choice=decision[1])
    decision = follow(game, decision, commands[offset:offset+1])
    info["after"] = capped_combat(game._state)
    rows["after"] = decision[1]
    decision = follow(game, decision, commands[offset+1:])
    check_row(game, late, decision[1])
    info["late"] = capped_combat(game._state)
    rows["late"] = decision[1]
    return info, rows


def question(game, entry, commands, row):
    """Make an offline teacher input at the decision, without publishing any advice."""
    from expert_stream import package
    from ppo_actor import Episode

    spec = game._game.specification
    episode = Episode(spec["seed"], None)
    episode.__dict__.update(entry["episode"])
    episode.source = episode.seed
    episode.steps += len(commands)
    saved = dict(continue_save=entry["save"], specification=spec, map_relics=entry["relics"],
                 commands=entry["prefix"])
    data = package(game, row, episode, saved, entry["prefix"] + commands, entry["generation"])
    if data is None:
        raise ValueError("This decision does not meet the teacher's input requirements")
    return data


def run(args):
    from expert_stream import publish
    from policy_options import ACTIVE
    from ppo_actor import MAX_EPISODE, SCHEMA, evaluation_weights
    from ppo_timed import verify_runtime
    from rollout import PATCH_RUNTIME, Rollout, host

    lower_priority()
    path = args.out.resolve()
    slot = path.with_suffix(".z") if args.question else None
    if slot is not None and slot.exists():
        raise ValueError("Choose a new private question path")
    if (path.is_relative_to(MAIN.parent) or path.exists() or path.suffix != ".json"
            or SCHEMA != 13 or PATCH_RUNTIME is None or ACTIVE not in ({}, {"commit_smith": True})):
        raise ValueError("Use a new private report file and the standard Schema 13 input contract")
    path.parent.mkdir(parents=True, exist_ok=True)
    entry, late = read_slot(args.entry), read_slot(args.late)
    commands = verified_suffix(entry, late)
    offset = args.decision - 1
    if not 0 <= offset < len(commands) or not args.line:
        raise ValueError("Use a one-based decision within the recorded continuation")
    models = [*args.compare, args.checkpoint]
    if len({p.name for p in models}) != len(models):
        raise ValueError("Use distinct checkpoint names")
    if not ready(path.parent, args.min_gib):
        raise InterruptedError("Not enough memory or stopped")
    cfg = dict(entry=digest(args.entry), late=digest(args.late), policy_options=ACTIVE,
               models={p.name: digest(p) for p in models}, continuation=args.checkpoint.name,
               start=entry["episode"]["steps"], recorded=len(commands), decision=args.decision,
               limit=MAX_EPISODE, runtime=verify_runtime(PATCH_RUNTIME), code=digest(Path(__file__)))
    with TemporaryDirectory() as work:
        clone = build_clone_host(Path(work), host, runtime=PATCH_RUNTIME)
        with closing(Rollout(Path(work)/"game", act_list="seeded", process_host=clone)) as game:
            game._game.timeout = 30
            info, rows = lock(game, entry, late, commands, offset)
            scores = {}
            for ck in models:
                for mode in ("raw", "ema"):
                    if not ready(path.parent, args.min_gib):
                        raise InterruptedError("Not enough memory or stopped")
                    net = evaluation_weights(ck, mode)
                    scores[ck.name + "/" + mode] = estimates(net, rows)
            if args.line[0] == info["played"]:
                raise ValueError("Use an alternative first decision")
            arms = [("recorded_first", [info["played"]]), ("other_first", args.line[:1])]
            if args.all_first:
                arms.extend((f"action_{i}", [i]) for i in range(len(info["legal"]))
                            if i not in (info["played"], args.line[0]))
            if len(args.line) > 1:
                arms.append(("forced_line", args.line))
            results, job = {}, None
            for key, prefix in arms:
                choice = follow(game, start(game, entry), commands[:offset])
                if row_digest(choice[1]) != row_digest(rows["choice"]):
                    raise ValueError("Unmatched position before the first action")
                if slot is not None and job is None:
                    job = question(game, entry, commands[:offset], choice[1])
                # Last weights are the EMA of args.checkpoint for all continuations.
                results[key] = continuation(game, choice, prefix, MAX_EPISODE - cfg["start"] - offset,
                                            net, path.parent, args.min_gib)
    if any(digest(p) != cfg["models"][p.name] for p in models):
        raise ValueError("Checkpoint changed during the audit")
    if slot is not None:
        publish(slot, job)
        cfg["question"] = digest(slot)
    write(path, dict(settings=cfg, observed=info, estimates=scores, outcomes=results))
    for k, r in results.items():
        print(k, r["decisions"], r["phase"], r["at_limit"], r["hp"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "entry", "late", "checkpoint"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--decision", type=int, required=True, help="One-based command after the entry position")
    cli.add_argument("--line", type=int, nargs="+", required=True, help="Zero-based legal action indices")
    cli.add_argument("--compare", type=Path, nargs="*", default=[])
    cli.add_argument("--all-first", action="store_true", help="Also follow each remaining legal first move")
    cli.add_argument("--question", action="store_true", help="Save a private .z input next to the report")
    cli.add_argument("--min-gib", type=float, default=6.4)
    run(cli.parse_args())
