"""Acquisition scoring for Bubble Bubble without an existing poison source."""

from .run_policy import _card_id

_POISON_SOURCES = frozenset({
    "DEADLY_POISON", "POISONED_STAB", "SNAKEBITE", "BOUNCING_FLASK", "HAZE",
    "OUTBREAK", "NOXIOUS_FUMES", "ENVENOM", "CORROSIVE_WAVE",
})


def unsupported_bubble(card, player, *, deck=None):
    if _card_id(card) != "BUBBLE_BUBBLE":
        return False
    if any(_card_id(c) in _POISON_SOURCES for c in (player["deck"] if deck is None else deck)):
        return False
    return not any(
        (relic.get("id") or relic.get("name") or "").removeprefix("RELIC.").upper()
        .replace(" ", "_") == "TWISTED_FUNNEL"
        for relic in player.get("relics", ())
    )


def cap_bubble_value(card, score, player, *, deck=None):
    return min(score, -0.01) if unsupported_bubble(card, player, deck=deck) else score


def bubble_reward_scores(state, actions, scores, *, prefer_skip=False):
    if (
        not state.get("can_skip")
        or state.get("from_event")
        or state.get("in_combat")
        or "combat_state" in state
    ):
        return scores
    cards = {card["index"]: card for card in state["cards"]}
    adjusted = [
        cap_bubble_value(cards[action.args["card_index"]], score, state["player"])
        if action.kind == "select_card_reward" else score
        for action, score in zip(actions, scores, strict=True)
    ]
    if state["context"]["act"] == 1:
        def winner(values):
            return max(range(len(values)), key=lambda i: (
                values[i], prefer_skip and actions[i].kind == "skip_card_reward"
            ))

        best = winner(scores)
        # Preserve the original pick if the cap would only replace it with a skip.
        if scores[best] != adjusted[best] and actions[winner(adjusted)].kind == "skip_card_reward":
            return scores
    return adjusted
