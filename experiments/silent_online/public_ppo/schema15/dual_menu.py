"""Phase 3 public command and referent contract, also used in Torch-free workers."""

import numpy as np
from .accelerated import FastRows


class Addresses(FastRows):
    def projectors(self, refs):
        self.local = refs
        return super().projectors(refs)


def align(actions, obs, batch, d, addresses, mode):
    """Compare host addresses, never absolute offsets in different board layouts."""
    menu = obs.actions
    n = len(actions)
    if (
        not n
        or len(d.menu) != n
        or len(menu["refs"]) != n
        or len(batch["refs"]) != n
        or obs.public["macro"] != d.macro
        or bool(batch["macro"][0]) != d.macro
        or not mode == d.mode == obs.public["mode"] == int(batch["mode"][0])
        or not np.array_equal(batch.get("legal", np.ones(n, bool)), np.ones(n, bool))
        or not np.array_equal(
            batch.get("event_bias", np.zeros(n, "f")), np.array(d.event_bias, "f")
        )
        or any(
            a is not b or a is not c
            for a, b, c in zip(actions, menu["bindings"], d.bindings, strict=True)
        )
    ):
        raise ValueError("Command, filter, mask, mode or bias drift")
    refs = {i: k for k, i in obs.public["refs"].items() if k[0] != "potion_slot"}
    for a, pair, student in zip(actions, menu["refs"], d.refs, strict=True):
        expected = tuple(-1 if i == -1 else addresses[refs[i]] for i in pair)
        if a.kind == "select_cards":
            # A two-card subset is unordered. Schema 15 canonicalizes by public key.
            expected = tuple(sorted(expected))
            student = tuple(sorted(student))
        if a.kind == "choose_option" and student[1] >= 0:
            # S14 attaches sacrifice identity to the option. S15 also gathers that slot.
            option = d.board[student[0]]
            losses = [
                c.identity
                for c in option.children
                if c.role == "event_lose_item" and c.identity.startswith(("POTION.", "RELIC."))
            ]
            if losses != [d.board[student[1]].identity]:
                raise ValueError("Unresolved event sacrifice")
            student = student[0], -1
        if expected != student:
            raise ValueError("Resolved referent mismatch")
