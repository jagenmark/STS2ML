"""Private PIMC-04. Commit to one opening, then consult only the visible response."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from statistics import fmean

import numpy as np
from expert_search import challenger_from
import pimc_quality_eval as study
import pimc_v2 as v
from ppo_actor import MAX_EPISODE, combat_active, distribution
from rollout import snapshot_memory

require = study.require
SALT = "PIMC-04/v22016/"
WORLDS = 32
GAIN = 0.005


def streams(root, budget):
    previous = study.worlds(root, budget)

    def seeds(label, n):
        return [v.world_seed(SALT + label, root.digest, i) for i in range(n)]

    fresh = [
        seeds("propose", 2),
        seeds("confirm", 4),
        seeds("evaluate", WORLDS),
        seeds("policy", WORLDS),
    ]
    values = [x for group in [*previous.values(), *fresh] for x in group]
    require(len(values) == len(set(values)), "Repeated world or policy stream")
    return fresh


def public_key(game, row):
    """Match the public board, memory, ordered actions and actor input, never a world ID."""
    encoded, actions = study.fingerprint(game, row)
    body = v.canonical(
        [game._public_input, snapshot_memory(game), encoded, actions.decode("utf-8")]
    )
    return hashlib.sha256(body).hexdigest()


@dataclass(frozen=True)
class Plan:
    opening: int
    second: int
    public_key: str

    def execute(self, game, row, start_round, sampled):
        """Called only after playing the opening. The ordinary draw is already consumed."""
        if (
            game.phase != "combat_play"
            or game._state.get("round") != start_round
            or public_key(game, row) != self.public_key
        ):
            return sampled, False
        legal = game._pending[1]
        require(
            0 <= self.second < len(legal) and legal[self.second].kind == "play_card",
            "A matched public menu lost its proposed second card",
        )
        return self.second, True


def card_id(board, action):
    return next(c["id"] for c in board["hand"] if c["index"] == action.args["card_index"])


def alternatives(actions, logits):
    """Exclude the default greedy continuation even if the opening changed."""
    greedy = int(np.argmax(logits))
    return [
        j
        for j in sorted(range(len(logits)), key=lambda k: -logits[k])
        if j != greedy and actions[j].kind == "play_card"
    ][:2]


def response(w, root, opening, seed, work, *, rank=False):
    (lane,) = w.search_lanes()
    game = lane.game
    ticket = lane.restore(root, seed)
    game.step(ticket, opening)
    work["public_probes"] += 1
    if game.phase != "combat_play" or game._state.get("round") != root.observation["round"]:
        return None
    _, row = lane.features()
    data = {"key": public_key(game, row), "proof": study.fingerprint(game, row)}
    if rank:
        logits, _, _ = w.inference.run([row])[0]
        actions = game._pending[1]
        data["alternatives"] = [
            (j, card_id(game._state, actions[j])) for j in alternatives(actions, logits)
        ]
    return data


def choose(w, root, job, pilot, confirmation, check):
    """Score only public contingencies. Confirmation never changes the challenger."""
    sample, reference = job["baseline"], job["standard"]
    challenger, _ = challenger_from(job["rounds"][0], sample)
    work, failures = Counter(), Counter()
    proposals, proofs, controls = [], {}, {}
    info = dict(
        candidates=proposals,
        openings=[sample, challenger],
        standard=reference,
        failures=failures,
        work=work,
        reason="unavailable",
    )

    def estimate(plan, world, proof=None):
        forecast = study.forecast(w, root, plan, world, proof, depth=2)
        work["forecast_steps"] += forecast["steps"]
        work["forecasts"] += 1
        return forecast["two"]

    def gains(pair, proof, worlds):
        deltas = []
        for seed in worlds:
            check()
            if seed not in controls:
                controls[seed] = estimate((reference,), seed)
            deltas.append(estimate(pair, seed, proof) - controls[seed])
        return deltas

    for a in (sample, challenger):
        check()
        if root.actions[a].kind != "play_card":
            failures["non_card"] += 1
            continue
        left = response(w, root, a, pilot[0], work, rank=True)
        if left is None or not left["alternatives"]:
            failures["no_alternative"] += 1
            continue
        right = response(w, root, a, pilot[1], work)
        if right is None or left["key"] != right["key"]:
            failures["different_response"] += 1
            continue
        proofs[a] = left["proof"]
        for b, second in left["alternatives"]:
            proposals.append(
                dict(
                    first=a,
                    second=b,
                    key=left["key"],
                    cards=[card_id(root.observation, root.actions[a]), second],
                    pilot=gains((a, b), left["proof"], pilot),
                )
            )
    if not proposals:
        return None, info
    selected = max(range(len(proposals)), key=lambda j: fmean(proposals[j]["pilot"]))
    info["selected"] = selected
    best = proposals[selected]
    if fmean(best["pilot"]) < GAIN:
        info["reason"] = "screen"
        return None, info
    plan = Plan(best["first"], best["second"], best["key"])
    for seed in confirmation:
        check()
        other = response(w, root, plan.opening, seed, work)
        if other is None or other["key"] != plan.public_key:
            info["reason"] = "confirmation_menu"
            return None, info
    pair = plan.opening, plan.second
    info["matched"] = gains(pair, proofs[plan.opening], confirmation)
    if study.margin(info["matched"]) < GAIN:
        info["reason"] = "weak"
        return None, info
    info["reason"] = "confirmed"
    return plan, info


def conditional(w, root, plan, seed, rng_seed, check, trace):
    """Play from the root once. Second-action selection never simulates past that decision."""
    (lane,) = w.search_lanes()
    game = lane.game
    ticket = lane.restore(root, seed)
    ep = deepcopy(root.episode)
    rng = np.random.default_rng(rng_seed)
    boss = root.stage != "other"
    combat, applied = True, False
    fight = None
    move = plan.opening
    for step in range(1, min(1024, MAX_EPISODE - ep.steps) + 1):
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
            fight = dict(
                alive=bool(alive),
                hp=int(player["hp"]) if alive else 0,
                used=used,
                left=len(player.get("potions") or ()),
                fight_steps=step,
            )
        if terminal or (fight is not None and not boss):
            return dict(
                fight, won=bool(ep.won) if boss else None, steps=step, capped=False
            ), applied
        if step >= 512 and fight is None:
            break
        ticket, row = lane.features()
        logits, _, _ = w.inference.run([row])[0]
        move = int(rng.choice(len(logits), p=distribution(logits)))
        if step == 1:
            trace["sample"] = move
            move, applied = plan.execute(game, row, root.observation["round"], move)
            trace["choice"] = move
    if fight is None:
        fight = dict(alive=None, hp=None, used=None, left=None, fight_steps=None)
    return dict(fight, won=None, steps=step, capped=True), applied


def recheck(w, root, plan, seed, rng, check, original, planned, trace):
    """Verify one actual follow-up and a forced miss after the scored decision."""
    check()
    verification = Counter()
    actual = response(w, root, plan.opening, seed, verification)
    require(
        actual is not None and actual["key"] == plan.public_key, "Cannot reproduce visible response"
    )
    fixed = study.follow(w, root, (plan.opening, plan.second), seed, rng, actual["proof"], check)
    require(fixed == planned and trace["choice"] == plan.second, "Forced continuation changed")
    check()
    # Flip a bit of the expected public key. Neither the world nor the sampled
    # stream changes. A different choice here would indicate accidental commitment.
    missed = Plan(plan.opening, plan.second, f"{int(plan.public_key, 16) ^ 1:064x}")
    other = {}
    fallback, applied = conditional(w, root, missed, seed, rng, check, other)
    require(
        not applied
        and fallback == original
        and other["sample"] == other["choice"] == trace["sample"],
        "Forced mismatch changed the sampled policy",
    )
    return verification["public_probes"] + fixed["steps"] + fallback["steps"]


def score(w, root, job, check):
    require(
        w.budget.gamma == 1.0 and not w.budget.greedy and w.budget.lanes == 1,
        "Changed search budget",
    )
    pilot, verify, holdout, rngs = streams(root, w.budget)
    plan, audit = choose(w, root, job, pilot, verify, check)
    rows = []
    if plan is not None:
        audit["replayed"] = None
        for i, (seed, rng) in enumerate(zip(holdout, rngs, strict=True)):
            check()
            moves = tuple(dict.fromkeys([job["standard"], plan.opening]))

            # Alternate execution order while holding the gameplay streams fixed.
            def controls():
                return {a: study.follow(w, root, (a,), seed, rng, None, check) for a in moves}

            if i % 2 == 0:
                refs = controls()
            trace = {}
            result, applied = conditional(w, root, plan, seed, rng, check, trace)
            if i % 2 == 1:
                refs = controls()
            changed = applied and trace["sample"] != plan.second
            require(not applied or trace["choice"] == plan.second, "Wrong second action")
            if not changed:
                require(
                    result == refs[plan.opening], "Unchanged actions diverged from sampled play"
                )
            if applied and audit["replayed"] is None:
                audit["work"]["verification_steps"] = recheck(
                    w, root, plan, seed, rng, check, refs[plan.opening], result, trace
                )
                audit["replayed"] = i
            audit["work"]["continuations"] += len(refs) + 1
            audit["work"]["continuation_steps"] += result["steps"] + sum(
                r["steps"] for r in refs.values()
            )
            rows.append(
                dict(
                    standard=refs[job["standard"]],
                    opening=refs[plan.opening],
                    result=result,
                    applied=applied,
                    second=trace,
                )
            )
            w.profile.samples.clear()
    return dict(case=job["case"], audit=audit, rows=rows)
