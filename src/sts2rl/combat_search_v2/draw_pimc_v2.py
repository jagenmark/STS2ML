"""Paired public draw scenarios and bounded continuations for draw v91b v2."""

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import blake2b
from random import Random

from . import silent_cards
from .draw_pimc import _discard_priority
from .state import END_TURN, HAND_CAP
from .transitions import _drain, advance, boundary, legal
from .value import UNRESOLVED, VICTORY, interim, leaf_value

DECISION_ADVANCES = 240
EXACT_SUPPORT = 6
SCENARIO_LENGTH = 2 * HAND_CAP
DISCARD_PROMPTS = frozenset({"ACROBATICS", "DAGGER_THROW", "HIDDEN_DAGGERS", "PREPARED", "SURVIVOR", "TOOLS_OF_THE_TRADE"})


def qualified(state):
    b = state.boundary
    return bool(b and b.reason == "draw" and b.count > 0 and b.draw_effect and (state.draw or state.discard))


def equivalent(state):
    """Normalize physical hand IDs while retaining hand and pending effect order."""
    slots = {card.slot: i for i, card in enumerate(state.hand)}
    pending = {}
    queue = []
    for event in state.queue:
        play = event.play
        if play:
            slot = play.card.slot
            if slot not in slots:
                pending.setdefault(slot, -2 - len(pending))
            play = replace(play, card=replace(play.card, slot=slots.get(slot, pending.get(slot))))
        refs = tuple(slots[s] for s in event.slots) if event.kind == "discard" else event.slots
        queue.append(replace(event, play=play, slots=refs))
    prompt = state.prompt
    if prompt and not state.curse_options:
        prompt = replace(prompt, candidates=tuple(slots[s] for s in prompt.candidates))

    def physical(v):
        if v.pending_sly_slot != -1:
            return replace(v, pending_sly_slot=pending.get(v.pending_sly_slot, v.pending_sly_slot))
        return v

    return replace(state, hand=tuple(replace(c, slot=i, variant=physical(c.variant)) for i, c in enumerate(state.hand)),
                   draw=tuple(sorted(map(physical, state.draw))) if pending else state.draw,
                   discard=tuple(sorted(map(physical, state.discard))) if pending else state.discard,
                   next_slot=len(state.hand), queue=tuple(queue), prompt=prompt)


def selection_key(state, move):
    selected = set(move.selection)
    # Discard effects, including Sly, run in hand order. The remaining hand's
    # order matters for any subsequent selection as well.
    return (tuple(c.variant for c in state.hand if c.slot in selected),
            tuple(c.variant for c in state.hand if c.slot not in selected))


def adjacent_copies(hand):
    return {card.slot for i, card in enumerate(hand) if i and card.variant == hand[i - 1].variant}


def _scenarios(state, count):
    public_key = (state.act, state.floor, state.round, state.hp, state.block, state.energy,
                  state.draw, state.discard, tuple(sorted(c.variant for c in state.hand)))
    rng = Random(int.from_bytes(blake2b(repr(public_key).encode(), digest_size=8).digest(), "little"))
    return tuple(tuple(rng.random() for _ in range(SCENARIO_LENGTH)) for _ in range(count))


def realization(state, scenario, cursor=0, forced_index=None, *, draw_limit=None):
    """Run one draw and all its mandatory queued continuations in this scenario."""
    forced = forced_index
    while qualified(state) and not state.outcome and draw_limit != 0:
        b = state.boundary
        if cursor + b.count > len(scenario):
            break
        if draw_limit is not None:
            draw_limit -= 1
        state = replace(state, boundary=None)
        for _ in range(b.count):
            if reason := silent_cards.draw_reveal_reason(state):
                return boundary(state, reason), cursor
            pile = state.draw or state.discard
            index = int(scenario[cursor] * len(pile)) if forced is None else forced
            forced = None
            cursor += 1
            state = silent_cards.reveal_card(state, index, b.draw_effect)
            if state.outcome or state.boundary:
                return state, cursor
        state = _drain(state)
    return state, cursor


def _moves(state, nested):
    moves = legal(state)
    if state.prompt:
        if state.prompt.operation not in DISCARD_PROMPTS:
            return moves
        unique = {}
        for move in moves:
            unique.setdefault(selection_key(state, move), move)
        ranked = sorted(unique.values(), key=lambda m: _discard_priority(state, m.selection), reverse=True)
        skip = next((move for move in ranked if not move.selection), None)
        keep = ranked[:8]
        if skip is not None and skip not in keep:
            keep[-1] = skip
        return keep
    hand = {c.slot: c.variant for c in state.hand}
    # Only adjacent identical cards can be removed without changing hand order.
    copies = adjacent_copies(state.hand)
    playable = [m for m in moves if m.kind == "play_card" and m.slot not in copies]
    if nested:
        playable.sort(key=lambda m: hand[m.slot].name != "ADRENALINE")
    return playable


@dataclass(frozen=True, slots=True)
class DrawEstimate:
    score: tuple[int, float]
    unresolved: int
    mass: int
    exact_next_card: bool


class DrawDecision:
    def __init__(self, state, config, model, boss_safe, *, advance_budget=DECISION_ADVANCES,
                 trial_budget=None, exact_support=EXACT_SUPPORT):
        self.config = config
        self.model = model
        self.boss_safe = boss_safe
        self.advance_budget = advance_budget
        self.trial_budget = config.draw_trial_advances_v91b_v2 if trial_budget is None else trial_budget
        self.exact_support = exact_support
        self.scenarios = _scenarios(state, config.pimc_samples)
        self.cache = {}
        self.leaves = {}
        self.advances = self.leaf_evals = self.model_calls = self.cache_hits = 0

    def leaf(self, state):
        # The evaluator can recursively invoke the leaf model for encounter
        # adjustments. Count each invocation as well as each evaluated leaf.
        self.model_calls += 1
        return self.model.leaf(state)

    def score(self, state):
        key = equivalent(state)
        if key not in self.leaves:
            c = self.config
            self.leaf_evals += 1
            self.leaves[key] = leaf_value(
                state, c.potion_reserve, self if self.model is not None else None, c.value_win_weight,
                boss_safe=self.boss_safe, power_leaf_v62=c.power_leaf_v62, value_v68=c.value_v68,
                kaiser_scaling_v69=c.kaiser_scaling_v69, kaiser_pure_neural_v69=c.kaiser_pure_neural_v69,
            )
        return self.leaves[key]

    def _beam(self, start, scenario, cursor, budget):
        if start.outcome:
            return self.score(start)
        if start.boundary or (start.queue and not start.prompt):
            return None
        attempts, best = 0, None
        frontier, seen = [(start, cursor, False)], set()
        c = self.config

        def step(state, move):
            nonlocal attempts
            attempts += 1
            self.advances += 1
            return advance(state, move)

        def finish(state):
            nonlocal best
            if not state.outcome and not state.prompt and not state.queue and not state.boundary and attempts < budget:
                state = step(state, END_TURN)
            if state.outcome:
                score = self.score(state)
                if best is None or score > best:
                    best = score

        finish(start)
        for _ in range(5):
            if not frontier or attempts >= budget:
                break
            nxt = []
            for state, position, used in frontier:
                nested = c.draw_nested_adrenaline_v91b_v2 and not used
                hand = {card.slot: card.variant.name for card in state.hand} if nested else {}
                moves = _moves(state, nested)
                if nested:
                    copies = sum(hand.get(move.slot) == "ADRENALINE" for move in moves)
                    # Reserve an advance and a comparison for each alternative.
                    # If the node cannot afford a fair trial, leave its draw unresolved.
                    nested = attempts + 2 * copies <= budget
                    if not nested:
                        hand = {}
                        moves = _moves(state, False)
                # Expand every distinct legal Adrenaline at this node before
                # spending remaining advances on their end-turn comparators.
                children = []
                pending_finishes = []
                for move in moves:
                    if pending_finishes and hand.get(move.slot) != "ADRENALINE":
                        for pending in pending_finishes:
                            finish(pending)
                        pending_finishes.clear()
                    if attempts >= budget:
                        break
                    child = step(state, move)
                    next_position, next_used = position, used
                    if nested and hand.get(move.slot) == "ADRENALINE" and qualified(child):
                        child, next_position = realization(child, scenario, position, draw_limit=1)
                        next_used = True
                    if child.outcome:
                        finish(child)
                    elif not child.boundary and (not child.queue or child.prompt):
                        key = (equivalent(child), next_position, next_used)
                        if key not in seen:
                            seen.add(key)
                            children.append((child, next_position, next_used))
                            # Keep the fast end-turn comparison interleaved for
                            # ordinary plays. Give nested copies their own trial.
                            if nested and hand.get(move.slot) == "ADRENALINE":
                                pending_finishes.append(child)
                            else:
                                finish(child)
                for pending in pending_finishes:
                    finish(pending)
                for child, position_after, used_after in children:
                    score = interim(child, c.potion_reserve, boss_safe=self.boss_safe,
                                    power_leaf_v62=c.power_leaf_v62, value_v68=c.value_v68,
                                    kaiser_scaling_v69=c.kaiser_scaling_v69)
                    nxt.append((score, child, position_after, used_after))
            nxt.sort(key=lambda n: n[0], reverse=True)
            frontier = [(st, position, used) for _, st, position, used in nxt[:4]]
        return best

    def _trials(self, state):
        pile = state.draw or state.discard
        support = Counter(pile) if state.boundary.count == 1 else ()
        if support and len(support) <= self.exact_support:
            return tuple((0, pile.index(card), weight) for card, weight in support.items()), True
        return tuple((scenario, None, 1) for scenario in range(len(self.scenarios))), False

    def evaluate(self, states):
        unique = {}
        keys = []
        for state in states:
            if not qualified(state):
                raise ValueError("Expected a qualified draw boundary")
            key = equivalent(state)
            keys.append(key)
            if key not in unique:
                unique[key] = (state, *self._trials(state))
        if not unique:
            return []
        count = sum(len(trials) for _, trials, _ in unique.values())
        budget = min(self.trial_budget, (self.advance_budget - self.advances) // count)
        estimates = {}
        for key, (state, trials, exact) in unique.items():
            mass = sum(weight for _, _, weight in trials)
            unresolved = utility = 0
            category = VICTORY
            for scenario_index, forced, weight in trials:
                cache_key = (key, scenario_index, 0, forced, budget)
                if cache_key not in self.cache:
                    scenario = self.scenarios[scenario_index]
                    realized, position = realization(state, scenario, forced_index=forced)
                    self.cache[cache_key] = self._beam(realized, scenario, position, budget)
                else:
                    self.cache_hits += 1
                score = self.cache[cache_key]
                if score is None or score[0] == UNRESOLVED:
                    unresolved += weight
                    score = self.score(state)
                else:
                    category = min(category, score[0])
                utility += weight * score[1]
            category = UNRESOLVED if unresolved else min(category, VICTORY)
            estimates[key] = DrawEstimate((category, round(utility / mass, 8)), unresolved, mass, exact)
        self.cache_hits += len(keys) - len(unique)
        return [estimates[key] for key in keys]
