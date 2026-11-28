"""Hot positional State copies. Dataclass keyword replacement covers other shapes."""

from dataclasses import replace

from .state import State

_UNCHANGED = object()


def with_queue(state, *, queue):
    if type(state) is not State:
        return replace(state, queue=queue)
    return State(
        state.hp, state.max_hp, state.block, state.energy, state.max_energy, state.round,
        state.act, state.room, state.powers, state.enemies, state.hand, state.draw,
        state.discard, state.exhaust, state.play, state.potions, state.relics,
        state.next_slot, state.preview_vulnerable, state.preview_intangible, state.prompt,
        queue, state.boundary, state.outcome, state.spent, state.schema, state.floor,
        state.seal_gold, state.additional_public_energy, state.late, state.facing,
        state.preview_facing, state.sloth_plays, state.right_hand_return, state.bound_used,
        state.aeon_plays, state.curse_number, state.curse_options, state.tender_plays,
        state.reattach_pending, state.remnant_floor, state.v61_rules, state.kaiser_v63,
        state.puzzle_triggered, state.melted_fan, state.silent_cards_v66,
        state.silent_cards_v67, state.attacks_this_turn, state.discards_this_turn,
        state.draws_this_combat, state.shivs_this_turn, state.nightmare_card,
        state.melted_slots, state.resilient_v72, state.spent_cost, state.encounters_complete_v91,
        state.combat_bugs_v91b, state.combat_ascension,
        state.card_fidelity_v91b,
        state.draw_select_v91b_v2,
    )


def with_state(
    state, *,
    hp=_UNCHANGED, block=_UNCHANGED, energy=_UNCHANGED, max_energy=_UNCHANGED,
    round=_UNCHANGED, powers=_UNCHANGED, enemies=_UNCHANGED, hand=_UNCHANGED,
    draw=_UNCHANGED, discard=_UNCHANGED, exhaust=_UNCHANGED, play=_UNCHANGED,
    relics=_UNCHANGED, prompt=_UNCHANGED, boundary=_UNCHANGED, outcome=_UNCHANGED,
    additional_public_energy=_UNCHANGED, sloth_plays=_UNCHANGED,
    attacks_this_turn=_UNCHANGED,
):
    if type(state) is not State:
        changes = {
            "hp": hp,
            "block": block,
            "energy": energy,
            "max_energy": max_energy,
            "round": round,
            "powers": powers,
            "enemies": enemies,
            "hand": hand,
            "draw": draw,
            "discard": discard,
            "exhaust": exhaust,
            "play": play,
            "relics": relics,
            "prompt": prompt,
            "boundary": boundary,
            "outcome": outcome,
            "additional_public_energy": additional_public_energy,
            "sloth_plays": sloth_plays,
            "attacks_this_turn": attacks_this_turn,
        }
        return replace(state, **{key: value for key, value in changes.items() if value is not _UNCHANGED})
    return State(
        state.hp if hp is _UNCHANGED else hp, state.max_hp,
        state.block if block is _UNCHANGED else block,
        state.energy if energy is _UNCHANGED else energy,
        state.max_energy if max_energy is _UNCHANGED else max_energy,
        state.round if round is _UNCHANGED else round, state.act, state.room,
        state.powers if powers is _UNCHANGED else powers,
        state.enemies if enemies is _UNCHANGED else enemies,
        state.hand if hand is _UNCHANGED else hand,
        state.draw if draw is _UNCHANGED else draw,
        state.discard if discard is _UNCHANGED else discard,
        state.exhaust if exhaust is _UNCHANGED else exhaust,
        state.play if play is _UNCHANGED else play, state.potions,
        state.relics if relics is _UNCHANGED else relics, state.next_slot,
        state.preview_vulnerable, state.preview_intangible,
        state.prompt if prompt is _UNCHANGED else prompt, state.queue,
        state.boundary if boundary is _UNCHANGED else boundary,
        state.outcome if outcome is _UNCHANGED else outcome, state.spent, state.schema,
        state.floor, state.seal_gold,
        state.additional_public_energy if additional_public_energy is _UNCHANGED else additional_public_energy,
        state.late, state.facing, state.preview_facing,
        state.sloth_plays if sloth_plays is _UNCHANGED else sloth_plays,
        state.right_hand_return, state.bound_used, state.aeon_plays, state.curse_number,
        state.curse_options, state.tender_plays, state.reattach_pending, state.remnant_floor,
        state.v61_rules, state.kaiser_v63, state.puzzle_triggered, state.melted_fan,
        state.silent_cards_v66, state.silent_cards_v67,
        state.attacks_this_turn if attacks_this_turn is _UNCHANGED else attacks_this_turn,
        state.discards_this_turn, state.draws_this_combat, state.shivs_this_turn,
        state.nightmare_card, state.melted_slots, state.resilient_v72, state.spent_cost,
        state.encounters_complete_v91, state.combat_bugs_v91b, state.combat_ascension,
        state.card_fidelity_v91b,
        state.draw_select_v91b_v2,
    )
