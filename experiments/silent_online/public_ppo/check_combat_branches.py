"""Replay held-out encounter snapshots on a disposable v0.114 host, with no learner."""

import argparse
from collections import Counter
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from policy_pilot import MAIN, digest, read, write


def snapshots(boundary):
    seen = set()
    for actor in boundary["actors"]:
        for lane in actor["lanes"]:
            ep = (lane or {}).get("ep") or {}
            save = (ep.get("replay_candidate") or {}).get("game")
            if not save or "continue_save" not in save or save["expected_digest"] in seen:
                continue
            seen.add(save["expected_digest"])
            yield "entry", save
            fork = lane.get("fork")
            if not fork or save["specification"] != fork["specification"]:
                continue
            commands = fork["history"]
            n = len(save["commands"])
            if not n:
                continue
            start = next((i for i in reversed(range(len(commands) - n + 1))
                          if commands[i:i+n] == save["commands"]), None)
            if start is None or start + n == len(commands) or fork["expected_digest"] in seen:
                continue
            seen.add(fork["expected_digest"])
            yield "later", dict(save, commands=commands[start:], expected_digest=fork["expected_digest"],
                                **{k: lane[k] for k in ("history", "macro", "previous", "selected", "cursor")})


def choices(game):
    if game.phase != "combat_play":
        return None, []
    ticket, _ = game.features(include_teacher=False)
    return ticket, game._pending[1]


def advance(game, kind, **args):
    ticket, actions = choices(game)
    i = next((i for i, a in enumerate(actions) if a.kind == kind and a.args == args), None)
    if i is None:
        return False
    game.step(ticket, i)
    return True


def outcome(game, turn):
    if game.phase == "game_over" and game._state.get("victory") is False:
        return "death", 0
    if game.phase == "combat_play" and game._state["round"] == turn + 1:
        return "next_turn", game._state["player"]["hp"]
    return game.phase, None


def verify_action(game, saved, action, pred, turn):
    from rollout import restore_game
    restore_game(game, deepcopy(saved))
    if not advance(game, action.kind, **action.args):
        raise ValueError("Restored action unavailable")
    if action.kind != "end_turn" and game.phase == "combat_play" and game._state["round"] == turn:
        advance(game, "end_turn")
    status, actual = outcome(game, turn)
    return dict(kind=action.kind, status=status, forecast=pred.status, uncertain=pred.uncertain,
                hp=actual, predicted=pred.final_hp, predicted_saved=pred.hp_saved)


def target_hp(game, ident):
    if game.phase in ("map_select", "card_reward"):
        return 0
    if game.phase != "combat_play":
        return None
    matches = [e for e in game._state["enemies"] if e["id"] == ident]
    return (matches[0]["hp"] if matches else 0) if len(matches) <= 1 else None


def verify_hand(game, saved, state, estimate):
    from rollout import restore_game
    enemy = next(e for e in state["enemies"] if e["index"] == estimate.target_index)
    ident = enemy["id"]
    row = dict(enemy=ident, lethal=estimate.estimated_lethal, predicted=estimate.hp_left,
               warnings=estimate.warnings, cards=len(estimate.plays), hp=None)
    row["sequence"] = [next(c["id"] for c in state["hand"] if c["index"] == play.card_index)
                       for play in estimate.plays]
    if sum(e["id"] == ident for e in state["enemies"]) != 1:
        return dict(row, status="ambiguous_target")
    if not estimate.plays and not estimate.poison_hp_loss:
        return dict(row, status="no_damage")
    restore_game(game, deepcopy(saved))
    hand = {c["index"]: (c["id"], c.get("upgrades")) for c in state["hand"]}
    actual = enemy["hp"]
    for play in estimate.plays:
        cards = game._state["hand"]
        if [(c["id"], c.get("upgrades")) for c in cards] != list(hand.values()):
            return dict(row, status="hand_changed")
        args = dict(card_index=cards[list(hand).index(play.card_index)]["index"])
        if play.target_index is not None:
            args["target_index"] = next(e["index"] for e in game._state["enemies"] if e["id"] == ident)
        if not advance(game, "play_card", **args):
            return dict(row, status="unavailable")
        del hand[play.card_index]
        actual = target_hp(game, ident)
        if actual is None:
            return dict(row, status=game.phase)
        if not actual:
            break
    row.update(direct_hp=actual, predicted_direct=enemy["hp"] - estimate.direct_hp_loss)
    if actual and estimate.poison_hp_loss:
        if not advance(game, "end_turn"):
            return dict(row, status="end_unavailable")
        actual = target_hp(game, ident)
    return dict(row, hp=actual, status="checked" if actual is not None else game.phase)


def check(game, saved):
    from end_turn_projection import project_end_turn
    from hand_damage import estimate_hand
    from numeric import candidate_fields
    from rollout import restore_game
    restore_game(game, deepcopy(saved))
    _, actions = choices(game)
    if not any(a.kind == "end_turn" for a in actions):
        return dict(skipped=game.phase)
    state = game._public_input
    forecast = project_end_turn(state, actions)
    estimates = estimate_hand(state)
    rows = [verify_action(game, saved, a, pred, state["round"])
            for a, pred in zip(actions, forecast.choices, strict=True)]
    base = next(r["hp"] for r in rows if r["kind"] == "end_turn")
    for action, row in zip(actions, rows, strict=True):
        bound = candidate_fields(state, action)
        row["item"] = (bound.get("card") or bound.get("potion") or {}).get("id")
        if row["hp"] is not None and base is not None:
            row["saved"] = row["hp"] - base
    hands = [verify_hand(game, saved, state, e) for e in estimates.values()]
    return dict(actions=rows, hands=hands, turn=state["round"],
                enemies=[e["id"] for e in state["enemies"]])


def errors(rows, truth, pred):
    diffs = [abs(r[truth] - r[pred]) for r in rows if r.get(truth) is not None and r.get(pred) is not None]
    return dict(n=len(diffs), exact=diffs.count(0), total_error=sum(diffs), worst=max(diffs, default=None))


def ranking(results):
    """Best-HP diagnostic among comparable actions only. No preference for menu position."""
    from itertools import combinations
    counts = Counter()
    for board in results:
        observed = [r for r in board.get("actions", ()) if r["hp"] is not None]
        rows = [r for r in observed if r["predicted"] is not None]
        if rows and max(r["hp"] for r in observed) > max(r["hp"] for r in rows):
            counts["better_unscored"] += 1
        if len(rows) < 2:
            continue
        counts["boards"] += 1
        best = max(r["hp"] for r in rows)
        if all(r["hp"] == best for r in rows):
            continue
        counts["informative"] += 1
        maximum = max(r["predicted"] for r in rows)
        chosen = [r["hp"] for r in rows if r["predicted"] == maximum]
        counts["best_in_tie"] += max(chosen) == best
        counts["all_tied_best"] += min(chosen) == best
        counts["worst_tie_loss_total"] += best - min(chosen)
        for a, b in combinations(rows, 2):
            actual = a["hp"] - b["hp"]
            if actual:
                product = actual * (a["predicted"] - b["predicted"])
                counts["correct" if product > 0 else "reversed" if product < 0 else "tie"] += 1
    return counts


def summarize(results):
    actions = [r for x in results for r in x.get("actions", ())]
    hands = [r for x in results for r in x.get("hands", ())]
    groups = {}
    for kind in sorted({r["kind"] for r in actions}):
        rows = [r for r in actions if r["kind"] == kind]
        groups[kind] = dict(total=len(rows), coverage=sum(r["predicted"] is not None for r in rows),
                            hp=errors(rows, "hp", "predicted"), saved=errors(rows, "saved", "predicted_saved"),
                            certain=errors([r for r in rows if not r["uncertain"]], "hp", "predicted"),
                            death_mismatch=sum((r["hp"] == 0) != (r["predicted"] == 0) for r in rows
                                               if r["hp"] is not None and r["predicted"] is not None),
                            outcomes=Counter(r["status"] for r in rows))
    return dict(boards=sum("actions" in x for x in results), skipped=Counter(x["skipped"] for x in results if "skipped" in x),
                actions=groups, ranking=ranking(results), hand=errors(hands, "hp", "predicted"),
                direct=errors(hands, "direct_hp", "predicted_direct"),
                hand_status=Counter(r["status"] for r in hands),
                lethal=Counter(("unknown" if r["hp"] is None else "false" if r["hp"] else "true")
                               for r in hands if r["lethal"]))


def main():
    from pimc_eval import build_clone_host, lower_priority
    from rollout import Rollout, PATCH_RUNTIME, host, native
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", nargs="+", type=int)
    args = parser.parse_args()
    lower_priority()
    with TemporaryDirectory() as work:
        helper = build_clone_host(Path(work), host, runtime=PATCH_RUNTIME)
        with closing(Rollout(Path(work) / "game", act_list="seeded", process_host=helper)) as game:
            for version in args.versions:
                path = MAIN / f"boundary-{version}.json"
                results = []
                for stage, saved in snapshots(read(path)):
                    try:
                        result = check(game, saved)
                    except native.NativeError as exc:
                        if "Encounter save restore diverged" not in str(exc):
                            raise
                        result = dict(skipped="digest_mismatch")
                    results.append(dict(result, stage=stage, digest=saved["expected_digest"]))
                summary = summarize(results)
                out = MAIN.parents[1] / "schema13-pilots" / f"combat-branches-v{version}.json"
                out.parent.mkdir(exist_ok=True)
                write(out, dict(version=version, boundary=digest(path), host=digest(PATCH_RUNTIME / "runtime.json"),
                                results=results, summary=summary))
                print(version, summary, flush=True)


if __name__ == "__main__":
    main()
