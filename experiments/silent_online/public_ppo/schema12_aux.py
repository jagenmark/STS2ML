"""Schema 12 auxiliary targets from shard transitions and completed episodes."""

from base64 import b64decode, b64encode
from itertools import groupby

import numpy as np


AUX_FIELDS = ("aux_target", "aux_mask")
AUX_OUTPUTS = 6
MAX_BACKFILL_PER_LANE = 64
BACKFILL_FIELDS = ("backfill_x", "backfill_xo", "backfill_a", "backfill_ao",
                   "backfill_target", "backfill_mask")
AUX_WEIGHTS = {
    "end_of_combat_hp": 0.06,
    "incoming_damage_next_2": 0.03,
    "floors_remaining": 0.015,
    "clear_next_boss": 0.03,
    "win_run": 0.03,
}


def combat_round(state):
    if state["decision"] == "combat_play" or state.get("in_combat"):
        return (state.get("combat_state") or state).get("round", 0)
    return 0


def observe_transition(before, after, *, floor, final_floor, terminal, won):
    current_round, following_round = combat_round(before), combat_round(after)
    before_player, player = before.get("player") or {}, after.get("player") or {}
    fight_end = bool(current_round and not following_round)
    end_hp = player.get("schema12_end_combat_hp") if fight_end else None
    damage = 0
    if current_round:
        start_loss = before_player.get("schema12_enemy_hp_loss")
        end_loss = player.get("schema12_enemy_hp_loss")
        if start_loss is not None and end_loss is not None and end_loss >= start_loss:
            damage = end_loss - start_loss
    boss = (before.get("context") or {}).get("room_type") == "Boss"
    return dict(round=current_round, round_end=current_round != following_round and bool(current_round),
                fight_end=fight_end, end_hp=end_hp, damage=damage,
                boss_clear=fight_end and boss and (not terminal or won),
                no_next_boss=bool((before.get("context") or {}).get("schema12_final_boss_cleared")),
                floor=floor, final_floor=final_floor, won=bool(won))


def targets_for_lane(records):
    # There is no future context beyond a shard cut (horizon, replay
    # truncation, or host failure). A completed fight or boss within an
    # otherwise unfinished episode still supplies its own target.
    values = np.zeros((len(records), AUX_OUTPUTS), np.float32)
    known = np.zeros_like(values, dtype=bool)

    def label(row, head, value):
        if value is not None:
            values[row, head] = value
            known[row, head] = True

    for j in range(len(records) - 1, -1, -1):
        row = records[j]
        state = row["aux_transition"]
        turn = state["round"]
        if row["cut"]:
            completed_rounds = {}
            pending_damage = 0
            round_complete = False
            end_hp = final_floor = win_run = next_boss = None
        if row["done"] and not row.get("interrupted"):
            # Isolated encounters stop on survival, so only deaths would
            # otherwise teach the model how a full run ends.
            if not row.get("isolated_encounter"):
                final_floor, win_run = state["final_floor"], state["won"]
            next_boss = False
        if state["boss_clear"]:
            next_boss = True
        if state["no_next_boss"]:
            next_boss = False
        if state["fight_end"] or not turn:
            completed_rounds.clear()
            pending_damage = 0
            round_complete = False
            end_hp = state["end_hp"]
        if turn:
            if state["round_end"]:
                pending_damage = 0
                round_complete = True
            pending_damage += state["damage"]
            if round_complete:
                completed_rounds[turn] = np.arcsinh(pending_damage)
            label(j, 0, end_hp)
            label(j, 1, completed_rounds.get(turn + 1))
            label(j, 2, completed_rounds.get(turn + 2))
        if final_floor is not None:
            label(j, 3, np.arcsinh(max(0, final_floor - state["floor"])))
        if not row.get("isolated_encounter") or row.get("practice_boss"):
            label(j, 4, next_boss)
        label(j, 5, win_run)

    return values, known


class EpisodeBackfill:
    """Keep one compact macro observation per floor for the active episode."""

    def __init__(self):
        self.seed = None
        self.pending = []

    def collect(self, records, known):
        completed = []
        for seed, group in groupby(enumerate(records), key=lambda item: item[1]["seed"]):
            if seed != self.seed:
                self.seed = seed
                self.pending.clear()
            shard = list(group)
            last = shard[-1][1]
            if last.get("interrupted") or (last.get("isolated_encounter") and not last.get("practice_boss")):
                # All three long-term targets are censored for non-boss practice.
                # Also discard rows buffered before upgrading a running checkpoint.
                self.pending.clear()
                continue
            boss_cleared = any(rec["aux_transition"]["boss_clear"] for _, rec in shard)
            if last["done"]:
                outcome = last["aux_transition"]
                full_run = not last.get("isolated_encounter")
                for row, floor, needs_boss, cleared in self.pending:
                    if not full_run and not needs_boss:
                        continue
                    completed.append((
                        row, (0, 0, 0, np.arcsinh(max(0, outcome["final_floor"] - floor)),
                              cleared or boss_cleared, outcome["won"]),
                        (False, False, False, full_run, needs_boss, full_run),
                    ))
                self.pending.clear()
                continue
            if boss_cleared:
                self.pending = [(row, floor, needs_boss, True) for row, floor, needs_boss, _ in self.pending]
            previous_floor = self.pending[-1][1] if self.pending else -1
            for i, rec in shard:
                if len(self.pending) == MAX_BACKFILL_PER_LANE:
                    break
                # Only macro rows can be backfilled. Combat boards can be
                # compressed while waiting for the actor to publish the shard.
                if rec.get("combat"):
                    continue
                state, actions = rec["row"][:2]
                floor = rec["aux_transition"]["floor"]
                if not state[0] and floor > previous_floor:
                    self.pending.append(((state, actions[0]), floor, not bool(known[i, 4]), False))
                    previous_floor = floor
        return completed

    def snapshot(self):
        return [[b64encode(state).decode("ascii"), b64encode(action).decode("ascii"), floor, needs_boss, cleared]
                for (state, action), floor, needs_boss, cleared in self.pending]

    def restore(self, seed, items):
        self.seed = seed
        self.pending = [((b64decode(state), b64decode(action)), floor, needs_boss, cleared)
                        for state, action, floor, needs_boss, cleared in items]


def pack_backfill(entries):
    from numeric import pack

    rows, target, mask = zip(*entries, strict=True)
    state, action = zip(*rows, strict=True)
    x, xo = pack(state)
    a, ao = pack(action)
    return dict(zip(BACKFILL_FIELDS, (x, xo, a, ao, np.asarray(target, np.float32), np.asarray(mask, bool)),
                    strict=True))
