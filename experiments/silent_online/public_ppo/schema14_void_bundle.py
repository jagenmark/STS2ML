"""Build the event host with an automatic end-turn decision barrier."""
import hashlib
import json

import schema14_event_bundle as events
import schema14_sequence_bundle as seq

NAME = "perf06-events-void-v1"
SIGNATURE = "bc9239f1fb1e7d591be589eeace3105801e02a354e72ab46b28d0dce24e15aad"
CHANGES = (
    ("private Dictionary<string, object?> DoPlayCard(", """// Preserve the barrier across intervening selection prompts.
    private object? _endingCombat;
    private int _endingRound;

    private Dictionary<string, object?> DoPlayCard("""),
    ("RunManager.Instance.ActionQueueSet.EnqueueWithoutSynchronizing(playAction);", """if (card.Id.Entry == "VOID_FORM")
        {
            var current = CombatManager.Instance.DebugOnlyGetState()
                ?? throw new InvalidOperationException("Void Form outside combat");
            _endingCombat = current;
            _endingRound = current.RoundNumber;
        }
        RunManager.Instance.ActionQueueSet.EnqueueWithoutSynchronizing(playAction);"""),
    ("var deadline = Environment.TickCount64 + (entering ? 5000 : 100);",
     """var awaitingTurn = _endingCombat != null && ReferenceEquals(_endingCombat, combat.DebugOnlyGetState());
            var deadline = Environment.TickCount64 + (entering || awaitingTurn ? 5000 : 100);"""),
    ("""if (IsPlayPhase())
                        return PendingSelectionState(player) ?? CombatPlayState(player);""",
     """if (IsPlayPhase() && (!awaitingTurn || combat.DebugOnlyGetState()?.RoundNumber > _endingRound))
                    {
                        _endingCombat = null;
                        return PendingSelectionState(player) ?? CombatPlayState(player);
                    }"""),
)


def patch(project, simulator):
    events.patch(project, simulator)
    source = simulator.read_text(encoding="utf8")
    for anchor, replacement in CHANGES:
        if source.count(anchor) != 1:
            raise ValueError(f"Ambiguous turn barrier anchor {anchor}")
        source = source.replace(anchor, replacement)
    simulator.write_text(source, encoding="utf8")


def inputs():
    return dict(events.inputs(), turn_barrier=hashlib.sha256(json.dumps(CHANGES).encode()).hexdigest())


def verify(folder):
    if (folder.name != NAME or seq.fingerprint(folder) != SIGNATURE
            or json.loads((folder / "sequence.json").read_bytes()) != inputs()):
        raise ValueError("Unverified turn barrier host")
    return folder / "host" / seq.bundle.BINARY


if __name__ == "__main__":
    print(seq.stage(seq._COMBAT_RUNTIME.parent / NAME, name_override=NAME, extension=patch, inputs=inputs))
