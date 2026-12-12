"""Evaluate frozen combat proposals without using holdout worlds for selection.

One process owns a warmed PIMC lane. Only public states enter the policy.
Each distinct plan receives the same world and continuation seed per pair.
"""
from collections import Counter
from copy import deepcopy
from math import exp, isfinite, sqrt
from statistics import fmean, stdev

import numpy as np
from expert_search import confirm
from expert_stream import row_digest
import pimc_v2 as v
from pipeline_state import REWARD_WEIGHTS, STEP_LIMIT_PENALTY
from ppo_actor import MAX_EPISODE, combat_active, distribution

PREFIX = "PIMC-02/v22016/"
WORLDS = 32
PROBES = 8
ARMS = ("sampled", "favorite", "standard", "locked", "deep", "adaptive", "win_head",
        "line", "terminal", "proposal")


def settings():
    return dict(arms=list(ARMS), holdout=WORLDS, terminal_check=PROBES, prefix=PREFIX,
                proposal=[0, 1], verification=[2, 3, 4, 5], gain=.005, se=1,
                win_margin=.00125, deep_turns=4, max_fight_steps=512, max_boss_steps=1024,
                continuation="sampled", certified_first=3, certified_second=2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def worlds(root, budget):
    def make(label, n):
        return [v.world_seed(PREFIX+label, root.digest, i) for i in range(n)]
    result = dict(standard=[v.world_seed(budget.experiment_salt, root.digest, i) for i in range(10)],
                  line=make("line", 1), terminal=make("terminal", PROBES), check_rng=make("check-rng", PROBES),
                  holdout=make("holdout", WORLDS), rng=make("sample-rng", WORLDS))
    ids = [seed for group in result.values() for seed in group]
    require(len(ids) == len(set(ids)), "World or RNG stream collision")
    return result


def aux_probability(w, row, expected):
    """Read EMA auxiliary logit 5 using the public NumPy context, never a future label.

    Deck cross-attention modifies action logits only. Reconstruct the native
    value on the same row to verify the shared representation at every probe.
    """
    import schema13_model as model
    weights = w.inference.forward.args[1]
    ctx = []

    def context(z):
        shared = np.tanh(z) + model.normalize(z) @ weights["ctx_skip"]
        ctx.append(shared)
        return shared

    width, heads = model.checkpoint_configuration(weights)
    arrays = model.collate([row])[:23]
    _, value, macro = model.s12._infer_arrays(
        weights, width, heads, int(weights["layers"]), arrays, weights["fields"],
        with_value=True, all_values=True, context=context)
    error = max(abs(float(value[0])-expected[1]), abs(float(macro[0])-expected[2]))
    require(isfinite(error) and error <= 5e-4, f"Native and NumPy critics disagree by {error}")
    logit = float(ctx[0][0] @ weights["aux_weight"][5] + weights["aux_bias"][5])
    require(isfinite(logit), "Invalid win output")
    return 1. / (1. + exp(-logit)), error


def certified(lane, action):
    return action.kind == "play_card" and (action.args["card_index"],
           action.args.get("target_index")) in lane.rules


def fingerprint(game, row):
    return row_digest(row), v.canonical(v.actions_signature(game._pending[1]))


def line_proposal(w, root, probs, baseline, seed, work):
    """Select a complete two-card plan along deterministic, same-turn edges."""
    lane, = w.search_lanes()
    game = lane.game
    start = root.observation["round"]
    lane.restore(root, seed, beam=True)
    order = sorted(range(len(probs)), key=lambda a: -probs[a])
    first = [a for a in order if a != baseline and certified(lane, root.actions[a])][:3]
    best, seen = None, set()
    for a in first:
        def after_first():
            ticket = lane.restore(root, seed, beam=True)
            require(certified(lane, root.actions[a]), "First edge certificate changed")
            game.step(ticket, a)
            work["line_steps"] += 1
            require(game.phase == "combat_play" and game._state["round"] == start, "First edge crossed a turn")
            return lane.features()
        ticket, row = after_first()
        proof = fingerprint(game, row)
        logits, _, _ = w.inference.run([row])[0]
        ranked = sorted(range(len(logits)), key=lambda j: -logits[j])
        seconds = [b for b in ranked if certified(lane, game._pending[1][b])][:2]
        for j, b in enumerate(seconds):
            if j:
                ticket, row = after_first()
            require(fingerprint(game, row) == proof and certified(lane, game._pending[1][b]),
                    "Second edge certificate changed")
            game.step(ticket, b)
            work["line_steps"] += 1
            require(game.phase == "combat_play" and game._state["round"] == start, "Second edge crossed a turn")
            _, leaf = lane.features()
            key = fingerprint(game, leaf)
            if key in seen:
                continue
            seen.add(key)
            _, score, _ = w.inference.run([leaf])[0]
            if best is None or score > best[0]:
                best = (score, (a, b), proof)
    work["line_leaves"] = len(seen)
    return (None, None) if best is None else best[1:]


def choice(plan, step, game, row, proof):
    if step == 1:
        require(proof is not None and proof == fingerprint(game, row), "Public sequence changed across worlds")
    return plan[step]


def forecast(w, root, plan, seed, proof, *, depth=4, win=False):
    """Play one greedy forecast, reading both two- and four-turn estimates."""
    lane, = w.search_lanes()
    game = lane.game
    ticket = lane.restore(root, seed)
    ep = deepcopy(root.episode)
    start = game._state["round"]
    move = plan[0]
    value = 0.
    combat = True
    resolving = False
    result = {}
    limit = w.budget.max_rollout_decisions
    for step in range(1, limit+1):
        game.step(ticket, move)
        ep.steps += 1
        event = ep.observe(game, was_in_combat=combat)
        value += sum(x*y for x,y in zip(REWARD_WEIGHTS, event, strict=True))
        terminal = game.phase == "game_over"
        if terminal or ep.steps >= MAX_EPISODE:
            require(terminal or not win, "Censored win forecast")
            value += 0 if terminal else STEP_LIMIT_PENALTY
            result.setdefault("two", value)
            if win:
                result.setdefault("p", float(ep.won))
            return dict(result, end=value, steps=step)
        combat = combat_active(game)
        ctx = game._state.get("context") or {}
        if root.stage == "act3_boss2" and not combat:
            resolving |= bool(ctx.get("schema12_final_boss_cleared")) or (
                game.phase == "card_reward" and ctx.get("room_type") == "Boss")
        turns = (game._state.get("combat_state") or game._state).get("round", 0) - start
        ticket, row = lane.features()
        pred = w.inference.run([row])[0]
        if not resolving and (not combat or turns >= 2 or step == limit):
            score = value + pred[1 if combat else 2]
            if "two" not in result:
                result["two"] = score
                if win:
                    result["p"], result["error"] = aux_probability(w, row, pred)
            if not combat or turns >= depth or step == limit:
                return dict(result, end=score, steps=step)
        move = choice(plan, step, game, row, proof) if step < len(plan) else int(pred[0].argmax())
    raise ValueError("Unresolved final reward")


def follow(w, root, plan, seed, rng_seed, proof, check):
    """No search or leaf scoring. Apply the plan, then sample the actual policy."""
    lane, = w.search_lanes()
    game = lane.game
    ticket = lane.restore(root, seed)
    ep = deepcopy(root.episode)
    rng = np.random.default_rng(rng_seed)
    boss = root.stage != "other"
    combat = True
    fight = None
    move = plan[0]
    for step in range(1, min(1024, MAX_EPISODE-ep.steps)+1):
        if step % 128 == 0:
            check()
        game.step(ticket, move)
        ep.steps += 1
        ep.observe(game, was_in_combat=combat)
        terminal = game.phase == "game_over"
        combat = combat_active(game)
        if fight is None and (terminal or not combat):
            player = game._state.get("player") or {}
            alive = not terminal or ep.won
            used = sum(c.get("action") == "use_potion" for c in game._game.history)
            fight = dict(alive=bool(alive), hp=int(player["hp"]) if alive else 0,
                         used=used, left=len(player.get("potions") or ()), fight_steps=step)
        if terminal or (fight is not None and not boss):
            require(step >= len(plan), "Plan ended before the last move")
            return dict(fight, won=bool(ep.won) if boss else None, steps=step, capped=False)
        if step >= 512 and fight is None:
            break
        ticket, row = lane.features()
        logits, _, _ = w.inference.run([row])[0]
        # Consume a policy draw also at a prescribed second move. Later
        # decisions use the same ordinal stream in every continuation.
        sampled = int(rng.choice(len(logits), p=distribution(logits)))
        move = choice(plan, step, game, row, proof) if step < len(plan) else sampled
    if fight is None:
        fight = dict(alive=None, hp=None, used=None, left=None, fight_steps=None)
    return dict(fight, won=None, steps=step, capped=True)


def margin(deltas):
    require(len(deltas) > 1 and all(map(isfinite, deltas)), "Invalid paired deltas")
    return fmean(deltas) - stdev(deltas) / sqrt(len(deltas))


def plan_name(plan):
    return ",".join(map(str, plan))


def decide(w, root, probs, job, seeds, check):
    """Lock the selected move before using verification worlds or scoring worlds."""
    baseline = job["baseline"]
    screen, matched = job["rounds"][:2]
    pair = confirm((screen, matched), baseline, .005)
    a, b = (baseline,), (pair["winner"],)
    locked = b if pair["reason"] == "confirmed" else a
    moves = dict(sampled=a, favorite=(int(np.argmax(probs)),), standard=(job["standard"],),
                 locked=locked, proposal=b)
    work = Counter(standard_trees=sum(len(x["candidates"])*len(x["world_indices"]) for x in job["rounds"]),
                   proposal_trees=2*len(screen["candidates"]), confirm_trees=8)
    line, proof = line_proposal(w, root, probs, baseline, seeds["line"][0], work)
    table = {}
    for i, world in enumerate(seeds["standard"][:6]):
        check()
        for plan in (a, b, line):
            if plan is None:
                continue
            initial = i < 2 or len(plan) > 1
            r = forecast(w, root, plan, world, proof, depth=2 if initial else 4, win=not initial)
            table[plan, i] = r
            work["diagnostic_forecast_steps"] += r["steps"]
            work["diagnostic_forecast_trees"] += 1
    def differences(plan, key, ids=range(2, 6)):
        return [table[plan, i][key] - table[a, i][key] for i in ids]
    require(np.allclose(differences(b, "two", range(2)), screen["paired_deltas"][str(b[0])],
                        atol=1e-6, rtol=0), "Proposal does not reproduce")
    two = differences(b, "two")
    require(np.allclose(two, pair["worlds"], atol=1e-6, rtol=0), "Independent forecasts differ from search")
    deep = differences(b, "end")
    win = differences(b, "p")
    permitted = pair["screen"] >= .005
    moves["deep"] = b if permitted and margin(deep) >= .005 else a
    kinds = [root.actions[i].kind for i in (baseline, b[0])]
    risky = root.stage != "other" or "use_potion" in kinds
    moves["adaptive"] = moves["deep"] if risky else locked
    moves["win_head"] = b if permitted and margin(win) >= .00125 else a
    moves["line"] = locked
    info = dict(verify=pair, deep=deep, win=win, risky=risky, kinds=kinds,
                aux_max_error=max(r.get("error", 0.) for r in table.values()),
                estimates={plan_name(plan):[table[plan, i]["p"] for i in range(2,6)] for plan in (a,b)})
    if line is not None:
        initial = fmean(differences(line, "two", range(2)))
        adv = differences(line, "two")
        info["line"] = dict(plan=line, screen=initial, matched=adv)
        if initial >= .005 and margin(adv) > max(.005, pair["margin"] if locked == b else 0.):
            moves["line"] = line
    moves["terminal"] = locked
    if root.stage != "other" and permitted:
        scores = []
        for seed, rng in zip(seeds["terminal"], seeds["check_rng"], strict=True):
            check()
            left, right = [follow(w, root, plan, seed, rng, proof, check) for plan in (a, b)]
            work["terminal_steps"] += left["steps"] + right["steps"]
            work["terminal_trees"] += 2
            if left["capped"] or right["capped"]:
                work["terminal_capped_pairs"] += 1
            else:
                scores.append(int(right["won"]) - int(left["won"]))
        info["terminal"] = scores
        moves["terminal"] = b if len(scores) == PROBES and margin(scores) > 0 else a
    require(set(moves) == set(ARMS), "Missing plan")
    return moves, proof, dict(work), info


def score(w, root, probs, job, check):
    require(w.budget.gamma == 1. and w.budget.lanes == 1 and not w.budget.greedy, "Unexpected PIMC budget")
    seeds = worlds(root, w.budget)
    moves, proof, work, info = decide(w, root, probs, job, seeds, check)
    unique = sorted(set(moves.values()))
    outcomes = {plan_name(p): [] for p in unique}
    for seed, rng in zip(seeds["holdout"], seeds["rng"], strict=True):
        check()
        for plan in unique:
            outcomes[plan_name(plan)].append(follow(w, root, plan, seed, rng, proof, check))
        w.profile.samples.clear()
    board = root.observation
    return dict(moves={k: plan_name(moves[k]) for k in ARMS}, outcomes=outcomes, work=work, audit=info,
                top_p=float(max(probs)), sampled_p=float(probs[job["baseline"]]),
                round=board["round"], hp=board["player"]["hp"],
                enemies=[e["id"] for e in board["enemies"]])
