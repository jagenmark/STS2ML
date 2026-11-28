"""Opt-in bridge from stamped public choices to the pure beam."""
from collections import Counter
from copy import copy, deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

from ..native import NativeError, runtime_identity
from .encounters import encounter_reason
from . import encounters_v91, encounters_v91b, late_encounters
from .end_turn import attack_amount
from .planner import Config, search
from .state import SCHEMA, Unsupported, entry, project, root_move
from .transitions import admission, advance, legal


def _variant_key(variant, outside_actionable_hand=False):
    # Hidden-pile resolved costs can reflect the last hand discount, preview
    # history, or the next reveal. Their card identities remain comparable.
    cost = None if outside_actionable_hand and variant.name != "FRANTIC_ESCAPE" else variant.cost
    target = None if outside_actionable_hand and variant.name == "SHIV" else variant.target
    return (variant.name, variant.kind, cost, target, variant.upgrade,
            variant.keywords, variant.modifier)


def _zone(cards):
    return Counter(_variant_key(card, outside_actionable_hand=True) for card in cards)


def _board(state):
    relics = state.relics
    if state.melted_slots:
        physical = list(relics)
        for i, relic in state.melted_slots:
            physical.insert(i, relic)
        relics = tuple(physical)
    return (state.hp, state.max_hp, state.block, state.energy, state.max_energy,
            state.round, state.powers, relics,
            tuple((e.name, e.hp, e.max_hp, e.block, e.powers) for e in state.enemies if e.hp > 0),
            tuple((p.name, p.target, p.usable, p.stats) for p in state.potions), state.seal_gold)


def _positions(state):
    return (tuple(_variant_key(c.variant) for c in state.hand), _zone(state.draw),
            _zone(state.discard), _zone(state.exhaust), _zone(state.play))


def _intents(state, *, native=False):
    return tuple(tuple((i.kind, i.hits, i.damage if native and e.name in encounters_v91.PROFILES
                        else attack_amount(state, e, i) if i.damage is not None else None)
                       for i in e.intents) for e in state.enemies if e.hp > 0)


def _prompt_signature(state):
    if state.prompt is None:
        return None
    prompt = state.prompt
    if prompt.operation == "KNOWLEDGE_CURSE":
        return (prompt.operation, state.curse_options, prompt.minimum, prompt.maximum)
    positions = {c.slot: i for i, c in enumerate(state.hand)}
    return (prompt.operation, tuple(positions[i] for i in prompt.candidates),
            prompt.minimum, prompt.maximum)


def _normalized_legal(state):
    hand = {c.slot: i for i, c in enumerate(state.hand)}
    enemies = {e.slot: i for i, e in enumerate(e for e in state.enemies if e.hp > 0)}
    potions = {p.slot: i for i, p in enumerate(state.potions)}
    return tuple((m.kind, hand[m.slot] if m.kind == "play_card" else potions.get(m.slot, -1)
                  if m.kind == "use_potion" else -1, enemies.get(m.target, -1),
                  m.selection if state.curse_options else tuple(hand[i] for i in m.selection)) for m in legal(state))


def _native_legal(projected, actions):
    return tuple(root_move(projected, action.kind, action.args) for action in actions)


def _completed_zones(state):
    return (_zone((*state.draw, *state.discard, *(c.variant for c in state.hand))),
            _zone(state.exhaust), _zone(state.play))


def _deadline_escape(public, enumerate_actions):
    if public.get("decision") != "combat_play":
        return None
    ctx = public.get("context") or {}
    if ctx.get("act") != 2 or ctx.get("room_type") != "Boss":
        return None
    if not any(e["id"] == "MONSTER.THE_INSATIABLE" and e["hp"] > 0 and any(
            p["id"] == "POWER.SANDPIT_POWER" and 0 < p["amount"] <= 2 for p in e.get("powers") or ())
            for e in public["enemies"]):
        return None
    escapes = [c for c in public["hand"] if c["id"] == "CARD.FRANTIC_ESCAPE" and c["can_play"]]
    if escapes:
        slot = min(escapes, key=lambda c: (c["cost"], c["index"]))["index"]
        return next(a for a in enumerate_actions(public) if a.kind == "play_card" and a.args["card_index"] == slot)
    return None


def _after_draw_prompt(suspended, public):
    """Resume only the witnessed discard prompt of this just-executed play."""
    if (suspended.boundary.reason != "draw" or public.get("decision") != "card_select"
            or not suspended.queue or suspended.queue[0].kind != "prompt"):
        return None
    current = project(public, late_prompts=suspended.late, silent_cards_v66=suspended.silent_cards_v66,
                      silent_cards_v67=suspended.silent_cards_v67, melted_relics={r.name for _, r in suspended.melted_slots},
                      encounters_complete_v91=suspended.encounters_complete_v91,
                      combat_bugs_v91b=suspended.combat_bugs_v91b,
                      card_fidelity_v91b=suspended.card_fidelity_v91b,
                      draw_select_v91b_v2=suspended.draw_select_v91b_v2,
                      reattach_phases=encounters_v91b.segment_phases(suspended)
                      if suspended.draw_select_v91b_v2 else ()).state
    if suspended.encounters_complete_v91:
        current = encounters_v91.carry_counters(current, suspended)
    event, *tail = suspended.queue
    if (current.prompt.operation != event.play.card.variant.name or not tail
            or any(op.kind not in ("after_play", "finish") for op in tail)
            or current.prompt.minimum != current.prompt.maximum
            or current.prompt.minimum != min(len(current.hand), event.amount)
            or _board(suspended) != _board(current) or _intents(suspended) != _intents(current)
            or len(current.hand) != len(suspended.hand) + suspended.boundary.count
            or _completed_zones(suspended) != _completed_zones(current)):
        return None
    # The draw is now public. The queued after-play/finish operations refer
    # only to the source card. Use its public play-zone variant when finishing.
    source, = current.play
    return replace(current, queue=tuple(replace(op, play=replace(op.play,
                   card=replace(op.play.card, variant=source))) for op in tail))


def _difference(predicted, actual):
    """Compare deterministic attributes. Completed turns cross the native reveal."""
    for name, expected, observed in zip(
        ("hp", "max_hp", "block", "energy", "max_energy", "round", "powers", "relics", "enemies", "potions", "seal_gold"),
        _board(predicted), _board(actual),
    ):
        if name == "energy" and predicted.outcome == "completed":
            continue
        if name == "enemies" and predicted.encounters_complete_v91:
            expected = encounters_v91.expected_board(predicted, actual, expected)
        if name == "enemies" and predicted.combat_bugs_v91b and encounters_v91b.same_board(predicted, expected, observed):
            continue
        if expected != observed:
            return f"board/{name}"
    if predicted.outcome == "completed":
        if predicted.silent_cards_v67 and predicted.nightmare_card:
            # BeforeHandDraw puts the three clones immediately after retained cards.
            # Check their location as well as the ordinary conservation of pile contents.
            start = len(predicted.hand) - 3
            observed = tuple(_variant_key(c.variant, True) for c in actual.hand[start:start + 3])
            if observed != (_variant_key(predicted.nightmare_card, True),) * 3:
                return "nightmare hand copies"
        if predicted.late and (chains := dict(predicted.powers).get("CHAINS_OF_BINDING")):
            count = sum(late_encounters.bound(c.variant) for c in actual.hand)
            if count != min(chains, predicted.boundary.count):
                return "drawn bound count"
            actual = replace(actual, hand=tuple(replace(c, variant=late_encounters.unbind(c.variant))
                                                for c in actual.hand))
        if _completed_zones(predicted) != _completed_zones(actual):
            return "completed zones"
        if predicted.encounters_complete_v91 and not encounters_v91.same_moves(predicted, actual):
            return "next intent"
        if predicted.combat_bugs_v91b and not encounters_v91b.same_moves(predicted, actual):
            return "next intent"
        return ""
    if predicted.silent_cards_v66 and [c.variant.flags for c in predicted.hand] != [c.variant.flags for c in actual.hand]:
        return "hand flags"
    if _positions(predicted) != _positions(actual):
        return "zones"
    if _intents(predicted) != _intents(actual, native=predicted.encounters_complete_v91):
        return "intent"
    if _prompt_signature(predicted) != _prompt_signature(actual):
        return "prompt"
    return ""


@lru_cache(maxsize=8)
def _load_value(path, sha256):
    from .artifact import CombatValueModel

    return CombatValueModel.load(path)


class CombatSearchV2:
    def __init__(self, config=Config(), *, shadow=False, record=False, model=None, model_sha256=None):
        self.config = config
        self.shadow = shadow
        self.records = [] if record else None
        self.model = model
        self.model_sha256 = model_sha256
        self.last_fallback = None
        self.last_uncertified_pass = None
        self._prompt = None
        self._nightmare = None
        self._decision = None
        self._round_key = None
        self._plays = -1
        self._played_from = None
        self._bound_used = False
        self._aeon_plays = -1
        self._remnant_start_hp = None
        self._puzzle_triggered_at = None
        self._free_skill_hand = None
        self._wax_queue = ()
        self._toy_counter = None
        self._melted_fan = False
        self._melted_relics = frozenset()
        self._skip_strict_oracle = False
        self._v91_previous = None
        self._reattach_witness = None

    def _reattach_phases(self, view):
        if self._reattach_witness is None:
            return ()
        key, phases = self._reattach_witness
        ctx = view.get("context") or {}
        return phases if key == (ctx.get("act"), ctx.get("floor"), view.get("round")) else ()

    def clone(self):
        clone = copy(self)
        clone.records = deepcopy(self.records)
        return clone

    @classmethod
    def from_options(cls, options, *, record=False):
        act = options.get("combat_search_v2", False)
        shadow = options.get("combat_search_v2_shadow", False)
        if act and shadow:
            raise ValueError("Choose either active or shadow combat search v2")
        path = options.get("combat_search_v2_config")
        config = Config(**json.loads(Path(path).read_bytes())) if path else Config()
        model_path = options.get("combat_value_v2")
        sha256 = hashlib.sha256(Path(model_path).read_bytes()).hexdigest() if model_path else None
        model = _load_value(Path(model_path).resolve(), sha256) if model_path else None
        return cls(config, shadow=shadow, record=record, model=model, model_sha256=sha256)

    def _record(self, record):
        if self.records is not None:
            self.records.append(record)

    def write(self, folder):
        if self.records is None:
            return
        config = asdict(self.config)
        for switch in ("v6_late_coverage", "v61_act2_hallways_act3", "v61_boss_safe",
                       "power_leaf_v62", "early_escape_v62", "kaiser_v63", "wax_fan_v64",
                       "silent_cards_v66", "silent_cards_v67", "draw_pimc_v68", "value_v68",
                       "kaiser_scaling_v69", "kaiser_pure_neural_v69", "resilient_search_v72",
                       "uncertified_pass_v85", "encounters_complete_v91", "combat_bugs_v91b",
                       "card_fidelity_v91b",
                       "draw_select_v91b_v2", "draw_select_reach_v91b_v2", "draw_nested_adrenaline_v91b_v2",
                       "potion_early_v92"):
            if not config[switch]:
                del config[switch]
        if not (self.config.draw_pimc_v68 or self.config.draw_select_v91b_v2) and "pimc_samples" in config:
            del config["pimc_samples"]
        if not self.config.draw_select_v91b_v2:
            del config["draw_trial_advances_v91b_v2"]
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        metadata = {"schema": SCHEMA, "config": config, "config_sha256": hashlib.sha256(canonical).hexdigest(),
                    "mode": "shadow" if self.shadow else "act"}
        if self.model_sha256 is not None:
            metadata["combat_value_v2_sha256"] = self.model_sha256
        with (Path(folder) / "combat-search-v2.jsonl").open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(metadata, separators=(",", ":")) + "\n")
            for row in self.records:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    def choose(self, public, champion, enumerate_actions, *, facing=None, curse_preferences=None):
        started = perf_counter_ns() if self.records is not None else 0
        projected = None
        previous_prompt, self._prompt = self._prompt, None
        free_hand, self._free_skill_hand = self._free_skill_hand, None
        self._decision = None
        self._skip_strict_oracle = False
        result = None
        fallback = ""
        pass_reason = None
        changed = False
        actual = champion
        try:
            if public.get("runtime_identity") != runtime_identity(10):
                raise Unsupported("runtime")
            ctx = public.get("combat_state", public).get("context") or {}
            late_root = self.config.late_root(ctx.get("act"), ctx.get("room_type"))
            view_check = public.get("combat_state", public)
            if self.config.resilient_search_v72 and (view_check.get("orbs") or (view_check.get("osty") or {}).get("alive")):
                self._skip_strict_oracle = True
            projected = project(public, late_prompts=late_root, silent_cards_v66=self.config.silent_cards_v66,
                                silent_cards_v67=self.config.silent_cards_v67, melted_relics=self._melted_relics,
                                resilient_v72=self.config.resilient_search_v72,
                                encounters_complete_v91=self.config.encounters_complete_v91,
                                combat_bugs_v91b=self.config.combat_bugs_v91b,
                                card_fidelity_v91b=self.config.card_fidelity_v91b,
                                draw_select_v91b_v2=self.config.draw_select_v91b_v2,
                                reattach_phases=self._reattach_phases(view_check))
            state = projected.state
            if state.encounters_complete_v91:
                state = encounters_v91.carry_counters(state, self._v91_previous)
                projected = replace(projected, state=state)
                self._v91_previous = state
            if self.config.silent_cards_v67 and self._nightmare:
                key, card = self._nightmare
                if key == (state.act, state.floor, state.round) and dict(state.powers).get("NIGHTMARE") == 3:
                    state = replace(state, nightmare_card=card)
                    projected = replace(projected, state=state)
                else:
                    self._nightmare = None
            if free_hand and self.config.silent_cards_v66:
                key, hand = free_hand
                if key == (state.act, state.floor, state.round) and (
                    tuple(_variant_key(c.variant) for c in state.hand) == tuple(_variant_key(c.variant) for c in hand)
                ):
                    state = replace(state, hand=tuple(replace(c, variant=replace(c.variant,
                                    free_skill_cost=old.variant.free_skill_cost,
                                    bullet_time_free=old.variant.bullet_time_free)) for c, old in zip(state.hand, hand)))
                    projected = replace(projected, state=state)
            if self.config.wax_fan_v64 and self._melted_fan:
                state = replace(state, melted_fan=True)
                projected = replace(projected, state=state)
            if (late_root or self.config.v6_late_coverage or self.config.v61_boss_safe
                    or self.config.v61_act2_hallways_act3) and any(v.name == "RIGHT_HAND_HAND" for v in state.discard):
                state = replace(state, right_hand_return=True)
                projected = replace(projected, state=state)
            if late_root:
                key = (state.act, state.floor, state.round)
                side = projected.enemy_indices.index(facing) if facing in projected.enemy_indices else -1
                if len(state.enemies) == 1 and state.enemies[0].name in ("CRUSHER", "ROCKET"):
                    side = 0
                plays = self._plays if self._round_key == key else -1
                if (self.config.kaiser_v63 and state.act == 2 and state.room == "Boss" and state.enemies
                        and all(e.name in ("CRUSHER", "ROCKET") for e in state.enemies)):
                    state = replace(state, kaiser_v63=True, puzzle_triggered=self._puzzle_triggered_at == key[:2])
                self._played_from = state
                floor = None
                if (self._round_key == key and self._remnant_start_hp is not None and
                        any(r.name == "BEATING_REMNANT" for r in state.relics)):
                    floor = max(0, self._remnant_start_hp - 20)
                projected = replace(projected, state=replace(state, late=True, facing=side, preview_facing=side,
                                                             sloth_plays=plays, bound_used=self._bound_used,
                                                             aeon_plays=self._aeon_plays, tender_plays=plays,
                                                             remnant_floor=floor, v61_rules=self.config.v61_act2_hallways_act3
                                                             or self.config.v61_boss_safe))
                if self.config.silent_cards_v66:
                    self._played_from = projected.state
            if projected.state.prompt:
                if previous_prompt is None or _difference(previous_prompt, projected.state):
                    if self.config.v61_boss_safe and state.act == 2 and state.room == "Boss" and state.curse_options:
                        raise Unsupported("champion knowledge curse")
                    if not self.config.resilient_search_v72:
                        raise Unsupported("unreconciled prompt")
                else:
                    projected = replace(projected, state=replace(previous_prompt, spent=0, spent_cost=0.0,
                                                                 melted_fan=state.melted_fan,
                                                                 kaiser_v63=state.kaiser_v63,
                                                                 puzzle_triggered=state.puzzle_triggered,
                                                                 resilient_v72=self.config.resilient_search_v72))
            actions = enumerate_actions(public)
            moves = _native_legal(projected, actions)
            primary = root_move(projected, champion.kind, champion.args)
            result = search(projected, moves, primary, self.config, model=self.model,
                            record_timing=self.records is not None, curse_preferences=curse_preferences)
            fallback = result.fallback
            changed = result.choice != primary
            if changed and not self.shadow and not fallback:
                actual = actions[moves.index(result.choice)]
            if (state.encounters_complete_v91 or (state.draw_select_v91b_v2 and state.combat_bugs_v91b
                    and any(e.name in encounters_v91b.SEGMENTS for e in state.enemies)) or result.attempts
                    or result.fallback in ("forced", "champion knowledge curse")) and primary in moves:
                self._decision = projected, moves
        except (Unsupported, NativeError, KeyError, TypeError, ValueError) as error:
            fallback = str(error) if isinstance(error, Unsupported) else f"projection/{type(error).__name__}"
        if (self.config.v61_boss_safe and not self.shadow and public.get("runtime_identity") == runtime_identity(10)
                and not (result and not fallback and result.line and len(result.line.path) == 1
                         and result.line.state.outcome == "victory")):
            escape = _deadline_escape(public, enumerate_actions)
            if escape is not None and escape != actual:
                actual, changed, fallback = escape, escape != champion, "sandpit deadline"
        if (result and result.uncertified_pass_reason and not fallback and public.get("decision") == "combat_play"
                and (self.shadow or actual.kind == "end_turn")):
            actual, changed = champion, False
            pass_reason = result.uncertified_pass_reason
        if self.records is not None:
            view = public.get("combat_state", public)
            formation = [entry(e["id"]) for e in view.get("enemies", ())]
            row = {
                "act": (view.get("context") or {}).get("act"), "formation": formation,
                "decision": public.get("decision"), "fallback": fallback, "changed": changed,
                "ns": perf_counter_ns() - started, "attempts": result.attempts if result else 0,
            }
            if result is not None:
                row.update(roots=result.root_count, covered_roots=result.covered_roots,
                           child_cap=result.child_cap, depth_cap=result.depth_cap,
                           depth=result.reached_depth, dedup=result.duplicates,
                           width_pruned=result.width_pruned, boundaries=dict(result.boundary_counts),
                           no_potion=result.no_potion.score if result.no_potion else None,
                           with_potion=result.with_potion.score if result.with_potion else None)
                if result.leaf_ns is not None:
                    row["leaf_ns"] = result.leaf_ns
                if result.draw_work:
                    row["draw_work"] = dict(result.draw_work)
            if pass_reason is not None:
                row["uncertified_pass_reason"] = pass_reason
            self._record(row)
        self.last_fallback = fallback
        self.last_uncertified_pass = pass_reason
        return actual

    def audit_right_hand(self, action, after, enumerate_actions):
        """Evaluate the independent v6 card rule on a frozen choice without updating this controller."""
        if self._decision is None:
            return None
        projected, moves = self._decision
        if not any(v.name == "RIGHT_HAND_HAND" for v in projected.state.discard):
            return None
        observer = copy(self)
        observer.records = [{}]
        observer._decision = replace(projected, state=replace(projected.state, right_hand_return=True)), moves
        observer.observe(action, after, enumerate_actions)
        return observer.records[0].get("oracle")

    def _observe_wax(self, public):
        # The host displays melted relics with their last counter and Normal status.
        # Toy Box grants its wax batch consecutively and melts the leftmost every wrap.
        relics = public.get("combat_state", public).get("player", {}).get("relics")
        if relics is None:
            return
        for index, box in enumerate(relics):
            if box["id"] != "RELIC.TOY_BOX":
                continue
            counter = box.get("counter")
            if self._toy_counter is None:
                count = (box.get("vars") or {}).get("Relics", 0)
                self._wax_queue = tuple(r["id"] for r in relics[index + 1:index + 1 + count])
            elif (counter == 0 or (self.config.silent_cards_v67 and box.get("is_used_up") and counter is None)
                  ) and self._toy_counter > 0 and self._wax_queue:
                present = {r["id"] for r in relics}
                pending = tuple(name for name in self._wax_queue if name in present)
                if pending:
                    self._melted_fan |= pending[0] == "RELIC.ORNAMENTAL_FAN"
                    if self.config.silent_cards_v67:
                        self._melted_relics |= {entry(pending[0])}
                    self._wax_queue = pending[1:]
            self._toy_counter = counter
            return
        self._toy_counter = None
        self._wax_queue = ()
        self._melted_fan = False
        self._melted_relics = frozenset()
        if not self.config.combat_bugs_v91b:
            self._skip_strict_oracle = False

    def observe(self, action, after, enumerate_actions):
        if self.config.wax_fan_v64 or self.config.silent_cards_v67:
            self._observe_wax(after)
        if self.config.v6_late_coverage or self.config.v61_act2_hallways_act3 or self.config.v61_boss_safe:
            prior, self._played_from = self._played_from, None
            view = after.get("combat_state", after)
            ctx = view.get("context") or {}
            key = (ctx.get("act"), ctx.get("floor"), view.get("round"))
            if (prior and prior.kaiser_v63 and key[:2] == (prior.act, prior.floor)
                    and view.get("player", {}).get("hp", prior.hp) < prior.hp
                    and any(r.name == "CENTENNIAL_PUZZLE" for r in prior.relics)):
                self._puzzle_triggered_at = key[:2]
            uncertain = action.kind == "play_card" and (
                prior is None or late_encounters.untracked_plays(prior, prior.hand[action.args["card_index"]].variant))
            if self.config.v61_act2_hallways_act3 or self.config.v61_boss_safe:
                if key != self._round_key:
                    # The cap resets at player-side start. Only witness an
                    # ordinary new turn with no start-turn self-damage.
                    witnessed = ((key[-1] == 1 or (action.kind == "end_turn" and prior and
                                  not dict(prior.powers).get("POISON"))) and
                                 any(r["id"] == "RELIC.BEATING_REMNANT" for r in view.get("player", {}).get("relics", ())))
                    self._remnant_start_hp = view["player"]["hp"] if witnessed else None
                elif self._remnant_start_hp is not None and (uncertain or prior is None or
                        action.kind == "use_potion" or view["player"]["hp"] != prior.hp):
                    self._remnant_start_hp = None
            tender_count = None
            if (self.config.silent_cards_v66 and prior and prior.hallway and dict(prior.powers).get("TENDER")
                    and action.kind == "play_card" and after.get("decision") == "combat_play" and key == self._round_key):
                card = prior.hand[action.args["card_index"]].variant
                if card.name in ("PREPARED", "ACROBATICS", "DAGGER_THROW"):
                    from .silent_cards import tender_discard_plays
                    tender_count = tender_discard_plays(prior, view)
            if key != self._round_key:
                self._plays = 0
                self._bound_used = False
            elif tender_count is not None:
                if self._plays >= 0:
                    self._plays += tender_count
            elif (self.config.silent_cards_v66 and prior and prior.prompt and
                  prior.prompt.operation == "TOOLS_OF_THE_TRADE" and action.kind == "select_cards"):
                selected = [prior.hand[int(i)].variant for i in action.args["indices"].split(",")]
                sly = [c for c in selected if "Sly" in c.keywords or "sly_this_turn" in c.flags]
                if any(late_encounters.untracked_plays(prior, c) for c in sly):
                    self._plays = self._aeon_plays = -1
                else:
                    if self._plays >= 0:
                        self._plays += len(sly)
                    if self._aeon_plays >= 0:
                        self._aeon_plays += len(sly)
            elif ((self.config.v61_boss_safe or self.config.v61_act2_hallways_act3)
                  and prior and prior.prompt and action.kind == "select_cards"
                  and prior.prompt.operation in ("ACROBATICS", "PREPARED", "SURVIVOR", "DAGGER_THROW", "HIDDEN_DAGGERS")
                  and any("Sly" in c.variant.keywords or "sly_this_turn" in c.variant.flags for c in prior.hand)):
                # A newly drawn Sly card can auto-play inside this selection.
                # Resume count-dependent mechanics at their next witnessed reset.
                self._plays = self._aeon_plays = -1
            elif action.kind == "play_card" and self._plays >= 0:
                # Automatic plays and replays may count towards Sloth. Resume at
                # the next observed turn start if their count was not witnessed.
                if uncertain:
                    self._plays = -1
                else:
                    self._plays += 1
            if action.kind == "play_card" and prior and key == self._round_key:
                card = prior.hand[action.args["card_index"]].variant
                self._bound_used |= late_encounters.bound(card)
            if (self._round_key is None or key[:2] != self._round_key[:2]
                    or (view.get("round") == 1 and self._round_key[-1] is None)):
                self._aeon_plays = 0 if view.get("round") == 1 else -1
            elif action.kind == "play_card" and self._aeon_plays >= 0:
                if uncertain:
                    self._aeon_plays = -1
                else:
                    self._aeon_plays += 1
            self._round_key = key
        context, self._decision = self._decision, None
        self._prompt = None
        if self.config.encounters_complete_v91 and not after.get("in_combat"):
            self._v91_previous = None
        if not after.get("in_combat"):
            self._reattach_witness = None
        if context is None:
            return
        projected, moves = context
        state = projected.state
        was_resilient = state.resilient_v72
        segments = (state.draw_select_v91b_v2 and state.combat_bugs_v91b
                    and any(e.name in encounters_v91b.SEGMENTS for e in state.enemies))
        if (state.encounters_complete_v91 or segments) and after.get("in_combat"):
            try:
                move = root_move(projected, action.kind, action.args)
                if move in moves:
                    predicted = advance(state, move)
                    if state.encounters_complete_v91:
                        self._v91_previous = encounters_v91.observe_counters(state, predicted, move, after)
                    if segments:
                        self._reattach_witness = encounters_v91b.observe_reattach(state, predicted, after)
            except (Unsupported, ValueError, KeyError):
                pass
        if was_resilient:
            # Verify strict native oracle parity only on strictly-admitted states;
            # approximate resilient states (and unreconciled prompts / orbs / resilient potions) bypass strict rules.
            _res_potions = (
                "FLEX_POTION", "REGEN_POTION", "CUNNING_POTION", "POWDERED_DEMISE",
                "FYSH_OIL", "FORTIFIER", "POTION_SHAPED_ROCK", "POTION_OF_BINDING",
                "LUCKY_TONIC", "MAZALETHS_GIFT", "SHACKLING_POTION", "RADIANT_TINCTURE",
                "CLARITY", "CURE_ALL", "SHIP_IN_A_BOTTLE", "AMBERGRIS", "FRUIT_JUICE", "FOUL_POTION",
            )
            _res_powers = frozenset({
                "FLEX_POTION", "REGEN", "BUFFER", "RITUAL", "RADIANCE", "CLARITY",
                "DEMISE", "PIERCING_WAIL", "SKITTISH",
            })
            if (self._skip_strict_oracle or (state.prompt and not state.queue)
                    or any(p.name in _res_potions for p in state.potions)
                    or any(pn in _res_powers for pn, _ in state.powers)
                    or any(pn in _res_powers and not (state.encounters_complete_v91 and pn == "SKITTISH")
                           for e in state.enemies for pn, _ in e.powers)):
                return
            strict_state = replace(state, resilient_v72=False)
            strict_proj = replace(projected, state=strict_state)
            if encounter_reason(strict_state) or admission(strict_proj):
                return
            state = strict_state
            projected = strict_proj
        elif encounter_reason(state) or admission(projected):
            return
        try:
            move = root_move(projected, action.kind, action.args)
            if move not in moves:
                return
            predicted = advance(state, move)
        except (Unsupported, ValueError, KeyError):
            return
        evidence = ""
        reason = ""
        if predicted.boundary and not predicted.outcome:
            evidence = "unresolved"
            reason = predicted.boundary.reason
            if reason == "draw" and after.get("decision") == "card_select":
                try:
                    self._prompt = _after_draw_prompt(predicted, after)
                    if self._prompt and predicted.late:
                        self._prompt = replace(self._prompt, late=True, facing=predicted.facing,
                                               preview_facing=predicted.facing, sloth_plays=self._plays,
                                               bound_used=self._bound_used, aeon_plays=self._aeon_plays,
                                               tender_plays=predicted.tender_plays,
                                               remnant_floor=predicted.remnant_floor,
                                               v61_rules=predicted.v61_rules,
                                               right_hand_return=predicted.right_hand_return)
                except (Unsupported, ValueError, KeyError, TypeError):
                    self._prompt = None
        elif predicted.outcome in ("victory", "dead", "escaped"):
            matches = (after.get("decision") == "game_over" and after["player"]["hp"] == 0
                       if predicted.outcome == "dead" else not after.get("in_combat"))
            evidence = "match" if matches else "mismatch"
            reason = "" if matches else "outcome"
        elif (self.records is not None or predicted.prompt or predicted.nightmare_card
              or (predicted.combat_bugs_v91b and any(c.variant.bullet_time_free for c in predicted.hand))
              or (predicted.silent_cards_v66 and
              dict(predicted.powers).get("FREE_SKILL")) or ((predicted.late or predicted.silent_cards_v66) and predicted.outcome == "completed"
                and after.get("decision") == "card_select")):
            try:
                actual = project(after, late_prompts=predicted.late, silent_cards_v66=predicted.silent_cards_v66,
                                silent_cards_v67=predicted.silent_cards_v67, melted_relics=self._melted_relics,
                                encounters_complete_v91=predicted.encounters_complete_v91,
                                combat_bugs_v91b=predicted.combat_bugs_v91b,
                                card_fidelity_v91b=predicted.card_fidelity_v91b,
                                draw_select_v91b_v2=predicted.draw_select_v91b_v2,
                                reattach_phases=self._reattach_phases(after.get("combat_state", after)))
                if predicted.late:
                    actual = replace(actual, state=replace(actual.state, late=True, facing=predicted.facing,
                                     preview_facing=predicted.facing, sloth_plays=self._plays,
                                     bound_used=self._bound_used, aeon_plays=self._aeon_plays,
                                     v61_rules=predicted.v61_rules, tender_plays=self._plays))
                reason = _difference(predicted, actual.state)
                if not reason and not predicted.outcome:
                    expected = _normalized_legal(predicted)
                    native = _native_legal(actual, enumerate_actions(after))
                    if native != legal(actual.state) or expected != _normalized_legal(actual.state):
                        reason = "legality"
                evidence = "mismatch" if reason else "match"
                if not reason and not predicted.outcome and predicted.nightmare_card:
                    self._nightmare = (predicted.act, predicted.floor, predicted.round), predicted.nightmare_card
                if (not reason and predicted.silent_cards_v66 and not predicted.outcome and
                        any(c.variant.free_skill_cost >= 0 for c in predicted.hand)):
                    self._free_skill_hand = (predicted.act, predicted.floor, predicted.round), predicted.hand
                if ((predicted.late or predicted.silent_cards_v66) and predicted.outcome == "completed" and not reason and actual.state.prompt
                        and actual.state.prompt.operation in ("TOASTY_MITTENS", "TOOLS_OF_THE_TRADE")):
                    self._prompt = actual.state
                elif predicted.prompt and not reason:
                    self._prompt = predicted
            except Unsupported as error:
                if was_resilient:
                    return
                evidence, reason = "mismatch", str(error)
            except (NativeError, KeyError, ValueError, TypeError) as error:
                evidence, reason = "mismatch", str(error)
        if self.records is not None and evidence:
            mechanic = move.kind
            if move.kind == "play_card":
                mechanic = next(c.variant.name for c in state.hand if c.slot == move.slot)
            elif move.kind == "use_potion":
                mechanic = next(p.name for p in state.potions if p.slot == move.slot)
            elif move.kind == "select_cards":
                mechanic = state.prompt.operation + "/discard"
            self.records[-1]["oracle"] = [mechanic, evidence, reason]
            if evidence == "mismatch":
                # Post-action diagnostics only. The after-board deliberately
                # omits hands, energy and intentions across a turn boundary.
                def summary(board):
                    return {"hp": board.hp, "block": board.block, "powers": board.powers,
                            "enemies": [(e.name, e.hp, e.block, e.powers) for e in board.enemies if e.hp > 0],
                            "relics": [(r.name, r.counter, r.status) for r in board.relics]}

                details = {"floor": state.floor, "round": state.round, "root": summary(state),
                           "expected": summary(predicted), "decision": after.get("decision")}
                try:
                    details["observed"] = summary(project(after).state)
                except (Unsupported, KeyError, ValueError, TypeError):
                    pass
                self.records[-1]["difference"] = details


def choose_encounter(mode, encounter, public, policy, enumerate_actions):
    """Preserve the legacy boss observer if the opt-in arm changes its proposal."""
    if public["decision"] == "combat_play" and not mode.shadow:
        encounter.prepare(public, policy)
    tactics = encounter.boss_tactics
    original_facing = tactics.facing if tactics is not None else None
    champion = encounter.choose(public, policy)
    if mode.config.v61_boss_safe:
        preferences = tactics.plan.get("curse") if tactics is not None else None
        action = mode.choose(public, champion, enumerate_actions, facing=original_facing, curse_preferences=preferences)
    elif mode.config.v6_late_coverage:
        action = mode.choose(public, champion, enumerate_actions, facing=original_facing)
    else:
        action = mode.choose(public, champion, enumerate_actions)
    if (mode.config.early_escape_v62 and not mode.shadow and mode.last_fallback
            and mode.last_fallback != "sandpit deadline" and public["decision"] == "combat_play"
            and public["context"]["act"] == 2 and public["context"]["room_type"] == "Boss"
            and tactics is not None and tactics.plan.get("escape") == "cheap"
            and any(c["id"] == "CARD.FRANTIC_ESCAPE" and c["can_play"] for c in public["hand"])):
        # Keep the original champion inside search. Re-run legacy survival
        # planning with the earlier reservation only on an executed fallback.
        action = encounter.choose(public, policy, bank_earlier=True)
        if mode.records:
            mode.records[-1]["changed"] = action != champion
    if tactics is not None and action is not champion:
        tactics.facing = original_facing
        tactics.observe(action)
    return action
