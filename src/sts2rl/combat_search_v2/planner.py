"""Fixed-work whole-turn beam over the immutable public state."""
from dataclasses import dataclass, replace
import math
from time import perf_counter_ns

from .encounters import encounter_reason
from .state import END_TURN, Move, State
from .transitions import admission, advance, legal
from .value import DEAD, SURVIVED, UNRESOLVED, interim, leaf_value


@dataclass(frozen=True, slots=True)
class Config:
    version: int = 1
    width: int = 8
    depth: int = 10
    children: int = 256
    potion_reserve: float = 7.0
    value_win_weight: float = 0.0
    v6_late_coverage: bool = False
    v61_act2_hallways_act3: bool = False
    v61_boss_safe: bool = False
    power_leaf_v62: bool = False
    early_escape_v62: bool = False
    kaiser_v63: bool = False
    wax_fan_v64: bool = False
    silent_cards_v66: bool = False
    silent_cards_v67: bool = False
    draw_pimc_v68: bool = False
    value_v68: bool = False
    pimc_samples: int = 6
    kaiser_scaling_v69: bool = False
    kaiser_pure_neural_v69: bool = False
    resilient_search_v72: bool = False
    uncertified_pass_v85: bool = False
    encounters_complete_v91: bool = False
    combat_bugs_v91b: bool = False
    card_fidelity_v91b: bool = False
    draw_select_v91b_v2: bool = False
    draw_select_reach_v91b_v2: bool = False
    draw_nested_adrenaline_v91b_v2: bool = False
    draw_trial_advances_v91b_v2: int = 40
    potion_early_v92: bool = False

    def late_root(self, act, room):
        if act == 3:
            return self.v6_late_coverage or self.v61_act2_hallways_act3 or self.v61_boss_safe
        if act == 2 and room == "Boss":
            return self.v6_late_coverage or self.v61_boss_safe
        return act == 2 and room in ("Monster", "Elite") and (self.v61_act2_hallways_act3 or self.v61_boss_safe)

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.version, self.width, self.depth, self.children, self.pimc_samples,
                                            self.draw_trial_advances_v91b_v2))
                or any(type(v) is not bool for v in (self.v6_late_coverage, self.v61_act2_hallways_act3,
                                                      self.v61_boss_safe, self.power_leaf_v62, self.early_escape_v62,
                                                      self.kaiser_v63, self.wax_fan_v64, self.silent_cards_v66,
                                                      self.silent_cards_v67, self.draw_pimc_v68, self.value_v68,
                                                      self.kaiser_scaling_v69, self.kaiser_pure_neural_v69,
                                                      self.resilient_search_v72, self.uncertified_pass_v85,
                                                      self.encounters_complete_v91, self.combat_bugs_v91b,
                                                      self.card_fidelity_v91b,
                                                      self.draw_select_v91b_v2, self.draw_select_reach_v91b_v2,
                                                      self.draw_nested_adrenaline_v91b_v2, self.potion_early_v92))
                or self.version != 1 or not 2 <= self.width <= 32 or not 2 <= self.depth <= 10
                or not self.width <= self.children <= 1024
                or not 2 <= self.pimc_samples <= 16
                or not 1 <= self.draw_trial_advances_v91b_v2 <= 240
                or type(self.potion_reserve) not in (int, float)
                or not math.isfinite(self.potion_reserve) or self.potion_reserve < 0
                or type(self.value_win_weight) not in (int, float)
                or not math.isfinite(self.value_win_weight) or self.value_win_weight < 0):
            raise ValueError("Invalid combat search v2 configuration")
        if self.silent_cards_v67:
            object.__setattr__(self, "silent_cards_v66", True)


@dataclass(frozen=True, slots=True)
class Line:
    state: State
    path: tuple[Move, ...]
    score: tuple[int, float]
    root: int


@dataclass(frozen=True, slots=True)
class Result:
    choice: Move
    line: Line | None = None
    root_scores: tuple[tuple[int, float] | None, ...] = ()
    no_potion: Line | None = None
    with_potion: Line | None = None
    root_count: int = 0
    covered_roots: int = 0
    attempts: int = 0
    duplicates: int = 0
    width_pruned: int = 0
    reached_depth: int = 0
    child_cap: bool = False
    depth_cap: bool = False
    fallback: str = ""
    boundary_counts: tuple[tuple[str, int], ...] = ()
    leaf_ns: int | None = None
    uncertified_pass_reason: str | None = None
    draw_work: tuple[tuple[str, int], ...] = ()
    draw_estimates: tuple[tuple[int, str, tuple[int, float], int, int, bool], ...] = ()


@dataclass(frozen=True, slots=True)
class _Node:
    state: State
    path: tuple[Move, ...]
    root: int
    priority: tuple[float, float]


class _Search:
    def __init__(self, root_moves, champion, config, model, record_timing, boss_safe, curse_preferences):
        self.config = config
        self.champion = champion
        self.root_moves = root_moves
        self.attempts = self.duplicates = self.width_pruned = self.reached_depth = 0
        self.child_cap = self.depth_cap = False
        self.boundaries = {}
        self.scores = [None] * len(root_moves)
        self.certified = [None] * len(root_moves)
        self.strata = [None, None]
        self.seen = {}
        self.model = model
        self.record_timing = record_timing
        self.leaf_ns = None
        self.kaiser = False
        self.room = "Monster"
        self.boss_safe = boss_safe
        self.curse_preferences = curse_preferences
        self.child_limit = config.children
        self.draw_requests = []
        self.draw_work = ()
        self.draw_estimates = ()

    def continuations(self, state):
        if self.boss_safe and state.curse_options:
            if self.curse_preferences is None:
                return ()
            other = state.curse_options[1][0]
            index = int(other in self.curse_preferences)
            return (Move("select_cards", selection=(index,)),)
        moves = legal(state)
        if not self.config.resilient_search_v72 or len(moves) <= 2:
            return moves
        # Exact symmetry breaking: skip duplicate identical card/potion/selection copies
        # so multi-target & Shiv hands (Blade Dance, 3x Defend, 2x Strike) don't burn
        # the child budget exploring identical states before beam() deduplicates them.
        hand_by_slot = {c.slot: c.variant for c in state.hand}
        pot_by_slot = {p.slot: (p.name, p.stats) for p in state.potions}
        if state.draw_select_v91b_v2:
            from .draw_pimc_v2 import DISCARD_PROMPTS, adjacent_copies, selection_key

            copies = adjacent_copies(state.hand)
        seen_keys = set()
        deduped = []
        for m in moves:
            if m.kind == "play_card":
                if state.draw_select_v91b_v2:
                    if m.slot in copies:
                        continue
                    key = m
                else:
                    key = ("play_card", hand_by_slot.get(m.slot), m.target)
            elif m.kind == "select_cards":
                if state.draw_select_v91b_v2:
                    key = ("select_cards", selection_key(state, m)) if state.prompt.operation in DISCARD_PROMPTS else m
                else:
                    key = ("select_cards", tuple(sorted(hand_by_slot.get(s) for s in m.selection)))
            elif m.kind == "use_potion":
                key = ("use_potion", pot_by_slot.get(m.slot), m.target)
            else:
                key = m
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(m)
        living = [e for e in state.enemies if e.hp > 0]
        if len(living) >= 2:
            enemy_by_slot = {e.slot: e for e in living}
            queen_fight = (
                state.act == 3
                and state.room == "Boss"
                and any(e.name == "QUEEN" for e in living)
                and any(e.name == "TORCH_HEAD_AMALGAM" for e in living)
            )

            def _move_order(m):
                if m == END_TURN:
                    return (9, 0, 0, 0)
                if m.kind == "play_card":
                    v = hand_by_slot.get(m.slot)
                    cost = v.cost if v is not None else 1
                    if m.target >= 0 and m.target in enemy_by_slot:
                        en = enemy_by_slot[m.target]
                        if queen_fight:
                            t_prio = (0 if en.name == "QUEEN" else 1, en.hp)
                        else:
                            atk = sum((i.damage or 0) * i.hits for i in en.intents)
                            # Prioritize low-HP attacking enemies first so lethal focus lines
                            # on slot 2/3 aren't cut off by child_cap in multi-enemy fights!
                            t_prio = (0 if atk > 0 else 1, en.hp)
                        return (1 if cost <= 0 else 2, t_prio[0], t_prio[1], m.slot)
                    return (0 if cost <= 0 else 1, 0, 0, m.slot)
                return (3, 0, 0, m.slot)

            deduped.sort(key=_move_order)
        return tuple(deduped)

    def key(self, line):
        return line.score, line.root == self.champion, -line.root, -len(line.path)

    def leaf(self, state, path, root):
        if state.boundary and not state.outcome:
            reason = state.boundary.reason
            self.boundaries[reason] = self.boundaries.get(reason, 0) + 1
            if self.config.draw_select_v91b_v2:
                selection_reach = (self.config.draw_select_reach_v91b_v2
                                   and len(path) == 2 and path[0].kind == "select_cards")
                if reason == "draw" and state.boundary.draw_effect and (len(path) == 1 or selection_reach):
                    self.draw_requests.append((state, path, root))
            elif self.config.draw_pimc_v68 and reason == "draw" and len(path) == 1:
                from .draw_pimc import evaluate_draw_pimc

                pimc_score = evaluate_draw_pimc(state, root, self.config, self.model, self.boss_safe)
                if pimc_score is not None:
                    line = Line(state, path, pimc_score, root)
                    previous = self.scores[root]
                    if previous is None or self.key(line) > self.key(previous):
                        self.scores[root] = line
                    previous = self.certified[root]
                    if previous is None or self.key(line) > self.key(previous):
                        self.certified[root] = line
                    stratum = int(state.spent > 0)
                    previous = self.strata[stratum]
                    if previous is None or self.key(line) > self.key(previous):
                        self.strata[stratum] = line
                    return
        started = (perf_counter_ns() if self.record_timing and self.leaf_ns is None
                   and state.outcome == "completed" else None)
        score = leaf_value(state, self.config.potion_reserve, self.model, self.config.value_win_weight,
                           boss_safe=self.boss_safe, power_leaf_v62=self.config.power_leaf_v62,
                           value_v68=self.config.value_v68, kaiser_scaling_v69=self.config.kaiser_scaling_v69,
                           kaiser_pure_neural_v69=self.config.kaiser_pure_neural_v69)
        if started is not None:
            self.leaf_ns = perf_counter_ns() - started
        line = Line(state, path, score, root)
        previous = self.scores[root]
        if previous is None or self.key(line) > self.key(previous):
            self.scores[root] = line
        if line.score[0] == UNRESOLVED:
            return
        previous = self.certified[root]
        if previous is None or self.key(line) > self.key(previous):
            self.certified[root] = line
        stratum = int(state.spent > 0)
        previous = self.strata[stratum]
        if previous is None or self.key(line) > self.key(previous):
            self.strata[stratum] = line

    def child(self, state, path, root, move):
        if len(path) >= self.config.depth:
            self.depth_cap = True
            return None
        if self.attempts >= self.child_limit:
            self.child_cap = True
            return None
        self.attempts += 1
        path = (*path, move)
        self.reached_depth = max(self.reached_depth, len(path))
        successor = (advance(state, move, potion_early_v92=True)
                     if self.config.potion_early_v92 and move.kind == "use_potion" else advance(state, move))
        if successor.boundary or successor.outcome:
            self.leaf(successor, path, root)
            return None
        priority = interim(successor, self.config.potion_reserve, boss_safe=self.boss_safe,
                           power_leaf_v62=self.config.power_leaf_v62, value_v68=self.config.value_v68,
                           kaiser_scaling_v69=self.config.kaiser_scaling_v69)
        return _Node(successor, path, root, priority)

    def finish(self, node):
        if node.state.prompt is None:
            pending = self.child(node.state, node.path, node.root, END_TURN)
            if pending and pending.state.curse_options:
                for move in self.continuations(pending.state):
                    self.child(pending.state, pending.path, pending.root, move)

    def _rank(self, node, axis=0):
        return (*node.priority[axis:], *node.priority[:axis], node.root == self.champion, -node.root)

    def beam(self, frontier):
        unique = {}
        for node in frontier:
            old = unique.get(node.state)
            if old is not None:
                self.duplicates += 1
            if old is None or self._rank(node) > self._rank(old):
                unique[node.state] = node
        available = []
        for node in unique.values():
            previous = self.seen.get(node.state)
            rank = (len(node.path), node.root != self.champion, node.root)
            if previous is not None and previous <= rank:
                self.duplicates += 1
            else:
                available.append(node)
        safety = sorted(available, key=self._rank, reverse=True)
        progress = sorted(available, key=lambda node: self._rank(node, 1), reverse=True)
        width = self.config.width
        retained = []
        retained_states = set()

        def take(ordered, quota, predicate):
            for node in ordered:
                if quota == 0 or len(retained) == width:
                    break
                if node.state not in retained_states and predicate(node):
                    retained.append(node)
                    retained_states.add(node.state)
                    quota -= 1

        # Guaranteed continuation slots, charged to the same fixed total cap.
        take(safety, 1, lambda n: n.root == self.champion)
        for spent, quota in ((False, (width + 1) // 2), (True, width // 2)):
            def predicate(node):
                return bool(node.state.spent) == spent

            quota -= sum(predicate(n) for n in retained)
            if quota > 0:
                take(safety, (quota + 1) // 2, predicate)
                take(progress, quota // 2, predicate)
        take(progress, (width - len(retained) + 1) // 2, lambda n: True)
        take(safety, width, lambda n: True)
        self.width_pruned += len(available) - len(retained)
        for node in retained:
            self.seen[node.state] = (len(node.path), node.root != self.champion, node.root)
        return retained

    def run(self, state):
        self.kaiser = state.kaiser_v63
        self.room = state.room
        if self.config.resilient_search_v72 and sum(1 for e in state.enemies if e.hp > 0) >= 2:
            self.child_limit = min(1024, max(self.config.children, 768))
        frontier = []
        order = sorted(range(len(self.root_moves)), key=lambda i: i != self.champion)
        # Give every root a first-step trial before extending an individual root.
        for root in order:
            node = self.child(state, (), root, self.root_moves[root])
            if node:
                frontier.append(node)
        # Each root gets a completed-turn comparator where a stable state is
        # reachable directly. Pending operations receive their own first trial
        # before global pruning, including the mandatory End Turn afterward.
        for node in frontier:
            if node.state.prompt is None:
                self.finish(node)
                continue
            for move in self.continuations(node.state):
                child = self.child(node.state, node.path, node.root, move)
                if child:
                    self.finish(child)
                if self.scores[node.root] is not None or self.child_cap:
                    break

        for _ in range(1, self.config.depth):
            if not frontier or self.child_cap:
                break
            parents = self.beam(frontier)
            frontier = []
            # Round-robin widths preserve the reserved nodes under a late cap.
            moves = [iter(move for move in self.continuations(node.state) if move != END_TURN) for node in parents]
            active = list(zip(parents, moves))
            while active and not self.child_cap:
                remaining = []
                for node, choices in active:
                    move = next(choices, None)
                    if move is not None:
                        child = self.child(node.state, node.path, node.root, move)
                        if child:
                            frontier.append(child)
                            self.finish(child)
                        remaining.append((node, choices))
                    if self.child_cap:
                        break
                active = remaining

        return self.result(state)

    def _sampled(self, state):
        if not self.draw_requests:
            return ()
        from .draw_pimc_v2 import DrawDecision

        solver = DrawDecision(state, self.config, self.model, self.boss_safe)
        genuine = [request for request in self.draw_requests if len(request[1]) == 1]
        reach = [request for request in self.draw_requests if len(request[1]) > 1]
        requests = [*genuine, *reach]
        estimates = solver.evaluate([board for board, _, _ in genuine])
        if reach:
            estimates += solver.evaluate([board for board, _, _ in reach])
        self.draw_work = tuple((name, getattr(solver, name)) for name in
                               ("advances", "leaf_evals", "model_calls", "cache_hits"))
        if self.record_timing:
            self.draw_estimates = tuple((root, board.boundary.draw_effect.source, e.score, e.unresolved,
                                         e.mass, e.exact_next_card)
                                        for (board, _, root), e in zip(requests, estimates, strict=True))
        return tuple(Line(board, path, e.score, root)
                     for (board, path, root), e in zip(requests, estimates, strict=True)
                     if e.unresolved == 0)

    def result(self, state):
        champion = self.root_moves[self.champion]
        known = [line for line in self.certified if line is not None]
        best = max(known, key=self.key, default=None)
        champion_known = self.certified[self.champion]
        fallback = ""
        if self.config.resilient_search_v72:
            if (champion.kind == "use_potion" and champion_known is None
                    and self.room in ("Boss", "Elite")
                    and not (best is not None and best.state.outcome == "victory")):
                # Never suppress champion from drinking an unmodeled scaling/utility
                # potion (e.g. Power Potion, Clarity, Fysh Oil, Fortifier) in Bosses
                # or Elites unless we already have certified lethal victory.
                fallback = "boss/elite unmodeled potion"
            elif best is not None and best.score[0] >= SURVIVED:
                if (best.state.spent > 0 and self.strata[0] is None
                        and self.root_moves[self.champion].kind != "use_potion"
                        and (champion_known is None or champion_known.score[0] != DEAD)):
                    fallback = "no no-potion comparison"
            elif champion_known is not None and champion_known.score[0] == DEAD:
                unresolved = [line for line in self.scores if line is not None and line.score[0] == UNRESOLVED]
                if unresolved:
                    best = max(unresolved, key=self.key)
                else:
                    fallback = "no certified survival"
            else:
                fallback = "no certified survival"
        elif best is None or best.score[0] < SURVIVED:
            fallback = "no certified survival"
        elif self.kaiser and best.state.outcome == "victory":
            pass
        elif self.kaiser and champion_known is not None and champion_known.state.outcome == "dead":
            # A witnessed surviving alternative beats the champion's best certified death.
            pass
        elif champion_known is None:
            fallback = "champion continuation unresolved"
        elif (self.child_cap or self.depth_cap) and not self.kaiser and any(line is None for line in self.certified):
            fallback = "uncertified root at cap"
        elif any(line is None for line in self.scores):
            fallback = "uncompared root at cap" if self.child_cap or self.depth_cap else "uncompared root"
        elif self.root_moves[self.champion].kind == "use_potion" and self.strata[0] is None:
            fallback = "no no-potion comparison"
        if fallback:
            best = self.scores[self.champion]
        choice = self.root_moves[best.root] if best and not fallback else champion
        pass_reason = None
        if (self.config.uncertified_pass_v85 and not fallback and champion.kind == "play_card"
                and champion_known is None and choice == END_TURN and len(known) == 1 and best.score[0] == SURVIVED):
            legacy_line = self.scores[self.champion]
            if legacy_line and legacy_line.state.boundary:
                pass_reason = legacy_line.state.boundary.reason
            else:
                pass_reason = "uncertified continuation"
        sampled = self._sampled(state)
        for line in sampled:
            previous = self.scores[line.root]
            if previous is None or self.key(line) > self.key(previous):
                self.scores[line.root] = line
        if sampled and fallback in ("", "no certified survival"):
            eligible = (line for line in sampled if line.score[0] >= SURVIVED and (
                not line.state.spent or self.strata[0] is not None or champion.kind == "use_potion"
                or (champion_known is not None and champion_known.score[0] == DEAD)
            ))
            contender = max(eligible, key=self.key, default=None)
            if contender is not None and (fallback or best is None or self.key(contender) > self.key(best)):
                best, choice, fallback, pass_reason = contender, self.root_moves[contender.root], "", None
        return Result(choice, best, tuple(line.score if line else None for line in self.scores),
                      *self.strata, len(self.root_moves), sum(line is not None for line in self.scores),
                      self.attempts, self.duplicates, self.width_pruned, self.reached_depth,
                      self.child_cap, self.depth_cap, fallback, tuple(sorted(self.boundaries.items())),
                      self.leaf_ns, pass_reason, self.draw_work, self.draw_estimates)


def search(projected, roots, champion, config=Config(), *, model=None, record_timing=False, curse_preferences=None):
    """Only a projection and local action coordinates enter the online kernel."""
    state = projected.state
    late = config.late_root(state.act, state.room)
    v61_rules = late and (config.v61_act2_hallways_act3 or config.v61_boss_safe)
    kaiser = config.kaiser_v63 and late and state.act == 2 and state.room == "Boss" and bool(state.enemies) and all(
        e.name in ("CRUSHER", "ROCKET") for e in state.enemies)
    resilient = config.resilient_search_v72
    if (state.late != late or state.v61_rules != v61_rules or state.kaiser_v63 != kaiser
            or state.silent_cards_v66 != config.silent_cards_v66 or state.silent_cards_v67 != config.silent_cards_v67
            or state.resilient_v72 != resilient or state.draw_select_v91b_v2 != config.draw_select_v91b_v2):
        projected = replace(projected, state=replace(state, late=late, v61_rules=v61_rules, kaiser_v63=kaiser,
                                                     silent_cards_v66=config.silent_cards_v66, silent_cards_v67=config.silent_cards_v67,
                                                     resilient_v72=resilient, draw_select_v91b_v2=config.draw_select_v91b_v2))
    boss_safe = config.v61_boss_safe and state.act == 2 and state.room == "Boss"
    if boss_safe and state.curse_options:
        return Result(champion, root_count=len(roots), fallback="champion knowledge curse")
    if reason := encounter_reason(projected.state) or admission(projected):
        return Result(champion, root_count=len(roots), fallback=reason)
    if champion not in roots or (not resilient and roots != legal(projected.state)):
        return Result(champion, root_count=len(roots), fallback="root legal mismatch")
    if len(roots) < 2:
        return Result(champion, root_count=len(roots), fallback="forced")
    if len(roots) > config.children:
        return Result(champion, root_count=len(roots), fallback="root exceeds child cap", child_cap=True)
    return _Search(roots, roots.index(champion), config, model, record_timing, boss_safe, curse_preferences).run(projected.state)
