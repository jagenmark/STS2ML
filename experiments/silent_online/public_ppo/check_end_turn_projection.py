"""Replay the trusted local v16916 public-input cache on CPU, without a host.

From the repo root, set PYTHONPATH to src and run this file with Python 3.14.
Only the check reads subsequent states. It compares next-round HP, which can
also include start-of-turn effects outside the projection horizon.
"""

from collections import Counter
from pathlib import Path
import pickle
from statistics import median
from time import thread_time_ns

from end_turn_projection import project_end_turn


CACHE = Path(__file__).resolve().parents[3] / "artifacts/pimc-tuning-v16916/inputs.pkl"


def load_cases():
    cases = []
    with CACHE.open("rb") as stream:
        while stream.peek():
            (state, actions), _ = pickle.load(stream)
            if state["decision"] == "combat_play":
                cases.append((state, actions))
    return cases


def match(before, actions, after):
    """Require a single appended command, allowing history truncation at 16."""
    history = after["observed_history"].export()
    if not history or before["context"] != after["context"]:
        return None
    if (before["observed_history"].export() + [history[-1]])[-16:] != history:
        return None
    kind, command = history[-1]
    if command["round"] != before["round"] or after["round"] != before["round"] + (kind == "end_turn"):
        return None
    indices = [i for i, a in enumerate(actions) if a.kind == kind and a.args.items() <= command.items()]
    return indices[0] if len(indices) == 1 else None


def check(cases):
    coverage, transitions = Counter(), Counter()
    selected = [match(s, actions, t) for (s, actions), (t, _) in zip(cases, cases[1:])] + [None]
    for j, (s, actions) in enumerate(cases):
        board = project_end_turn(s, actions)
        for action, row in zip(actions, board.choices, strict=True):
            coverage[action.kind, row.status if row.final_hp is None else
                     "uncertain" if row.uncertain else "unflagged"] += 1
        i = selected[j]
        if i is None:
            continue
        row = board.choices[i]
        following = cases[j + 1][0]["player"]
        if actions[i].kind == "end_turn":
            transitions["end_now", row.final_hp == following["hp"]] += 1
            continue
        if row.immediate_hp is not None:
            observed = following["hp"], following["block"]
            transitions["immediate", (row.immediate_hp, row.immediate_block) == observed] += 1
        k = selected[j + 1]
        if k is not None and cases[j + 1][1][k].kind == "end_turn":
            actual = cases[j + 2][0]["player"]["hp"]
            outcome = "missing" if row.final_hp is None else row.final_hp == actual
            transitions[actions[i].kind + "_then_end", outcome] += 1
    print("Boards", len(cases))
    print("Coverage", coverage)
    print("Observed matches", transitions)


if __name__ == "__main__":
    cases = load_cases()
    check(cases)
    timings = []
    for _ in range(5):
        start = thread_time_ns()
        for _ in range(3):
            for state, actions in cases:
                project_end_turn(state, actions)
        timings.append((thread_time_ns() - start) / (3 * len(cases) * 1000))
    print("Median thread CPU microseconds per board", round(median(timings), 1))
