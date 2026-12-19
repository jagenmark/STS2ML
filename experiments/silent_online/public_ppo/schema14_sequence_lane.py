"""ARCH-15 v0.114 adapter. Preserve the combat-v2 state hashed by seeded and practice replay."""
from schema14_env import Lane


def project(lane, state, public, menu, *, curses):
    """Apply the same ordered public extensions in collection and evaluation."""
    from schema14_sequencing import enrich
    preview = getattr(lane, "sequence_state", None)
    enrich(preview(state) if preview else state, public, menu)
    if curses:
        from schema14_curses import enrich as enrich_curses
        enrich_curses(state, public, menu)


def _detach_hand(state):
    # Lane._decision owns the decoded hand (or copied it for an external
    # caller). Hand cards are never public-row cache entries. Keep the
    # original hand for projection and copy only cards with extra fields.
    hand = state.get("hand")
    clean = None
    for i, card in enumerate(hand or ()):
        if "sequence" in card:
            if clean is None:
                clean = hand.copy()
            clean[i] = card.copy()
            del clean[i]["sequence"]
    if clean is not None:
        state["hand"] = clean
        return hand
    return None


class SequenceLane(Lane):
    @classmethod
    def deployed(cls, folder, *, combat_v2=True, save_bundle=None, desktop=False):
        from pathlib import Path
        from schema14_cpu import ART
        from schema14_sequence_bundle import NAME

        expected = ART / NAME
        if not combat_v2 or (save_bundle is not None and Path(save_bundle) != expected):
            raise ValueError("Sequencing requires the matching combat-v2 adapter")
        return cls.fast18b(folder, combat_v2=True, save_bundle=expected, desktop=desktop)

    def _decision(self, reply):
        self._preview = None
        state = super()._decision(reply)
        # Strip before Lane publishes the frame or computes its transcript.
        # Nested hands describe a different prompt and never supply actions.
        nested = state.get("combat_state")
        while nested:
            _detach_hand(nested)
            nested = nested.get("combat_state")
        hand = _detach_hand(state)
        if hand is not None and state["decision"] == "combat_play":
            self._preview = (state, hand)
        return state

    def sequence_state(self, state):
        if self._preview is None:
            return state
        original, hand = self._preview
        if original is not state:
            raise ValueError("Stale sequencing preview")
        return dict(state, hand=hand)
