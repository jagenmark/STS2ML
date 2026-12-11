"""One-process offline timing and coverage on the frozen local v16916 capture."""

from collections import deque
from pathlib import Path
import pickle
from statistics import median
from time import perf_counter_ns

from hand_damage import estimate_hand


class _Record:
    """Inert stand-in for history and action objects in this capture."""


class _Capture(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in (("schema12_features", "CommandHistory"), ("sts2rl.native", "Action")):
            return _Record
        if (module, name) == ("collections", "deque"):
            return deque
        raise pickle.UnpicklingError((module, name))


def _boards():
    capture = Path(__file__).resolve().parents[3] / "artifacts/pimc-tuning-v16916/inputs.pkl"
    with capture.open("rb") as stream:
        while True:
            try:
                (state, actions), _ = _Capture(stream).load()
            except EOFError:
                return
            if state["decision"] == "combat_play":
                yield state, {(a.args["card_index"], a.args.get("target_index"))
                              for a in actions if a.kind == "play_card"}


def main():
    boards = list(_boards())
    targets = []
    attacks = matched = 0
    for board, legal in boards:
        results = estimate_hand(board)
        for row in results.values():
            assert all(play in legal for play in row.plays)
            assert row.energy_spent <= board["energy"] and row.stars_spent <= board.get("stars", 0)
            targets.append(row)
        for card in board["hand"]:
            if card["type"] != "Attack" or not card["can_play"]:
                continue
            for idx in results:
                if (card["index"], idx) in legal or (card["index"], None) in legal:
                    attacks += 1
                    matched += sum(p["target_index"] == idx and "damage" in p
                                   for p in card.get("damage_by_target") or ()) == 1
    print(f"{len(boards)} boards, {len(targets)} targets, {matched}/{attacks} attack-target previews")
    print(f"{sum(bool(r.plays) for r in targets)} nonempty plans, "
          f"{sum(not r.hp_left for r in targets)} zero HP, "
          f"{sum(r.estimated_lethal for r in targets)} estimated lethal "
          f"({sum(r.estimated_lethal and not r.plays for r in targets)} passive only)")
    samples = []
    for _ in range(7):
        start = perf_counter_ns()
        for board, _legal in boards:
            estimate_hand(board)
        samples.append((perf_counter_ns() - start) / len(boards) / 1000)
    print(f"Median of 7 passes: {median(samples):.1f} us/board, "
          f"range {min(samples):.1f}-{max(samples):.1f}")


if __name__ == "__main__":
    main()
