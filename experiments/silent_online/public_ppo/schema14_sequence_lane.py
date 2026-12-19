"""Offline v0.114 adapter. Preserve the combat-v2 state hashed by seeded and practice replay."""
from copy import deepcopy

from schema14_env import Lane


def _without_preview(reply):
    # Card selection prompts can carry another combat hand. Its previews
    # never describe the current prompt's actions.
    if reply.get("combat_state"):
        nested, _ = _without_preview(reply["combat_state"])
        reply = dict(reply, combat_state=nested)
    if not any("sequence" in c for c in reply.get("hand") or ()):
        return reply, None
    hand = [dict(c) for c in reply["hand"]]
    preview = [deepcopy(c.pop("sequence", None)) for c in hand]
    return dict(reply, hand=hand), preview


class SequenceLane(Lane):
    def _decision(self, reply):
        # The preview belongs to the model menu digest. Leave the existing
        # host command transcript intact.
        self._preview = None
        clean, preview = _without_preview(reply)
        state = super()._decision(clean)
        if preview is not None and state["decision"] == "combat_play":
            self._preview = (state, preview)
        return state

    def sequence_state(self, state):
        if self._preview is None:
            return state
        original, preview = self._preview
        if original is not state:
            raise ValueError("Stale sequencing preview")
        return dict(state, hand=[dict(c, sequence=p) if p is not None else c
                                 for c, p in zip(state["hand"], preview, strict=True)])
