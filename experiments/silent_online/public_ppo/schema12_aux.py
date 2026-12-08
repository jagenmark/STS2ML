"""Auxiliary targets visible by the end of one Schema 12 actor shard."""

import numpy as np


AUX_FIELDS = ("aux_target", "aux_mask")
AUX_OUTPUTS = 6
AUX_WEIGHTS = {
    "end_of_combat_hp": 0.02,
    "incoming_damage_next_2": 0.01,
    "floors_remaining": 0.005,
    "clear_next_boss": 0.01,
    "win_run": 0.01,
}


def combat_round(state):
    if state["decision"] == "combat_play" or state.get("in_combat"):
        return (state.get("combat_state") or state).get("round", 0)
    return 0


def observe_transition(before, after, *, floor, final_floor, terminal, won):
    current_round, following_round = combat_round(before), combat_round(after)
    before_player, player = before.get("player") or {}, after.get("player") or {}
    fight_end = bool(current_round and not following_round)
    end_hp = None
    if fight_end and player.get("max_hp") and player.get("hp") is not None:
        end_hp = player["hp"] / player["max_hp"]
    damage = 0
    if current_round:
        start_loss = before_player.get("schema12_combat_hp_loss")
        end_loss = player.get("schema12_combat_hp_loss")
        if start_loss is not None and end_loss is not None and end_loss >= start_loss:
            damage = end_loss - start_loss
        else:
            damage = max(0, before_player.get("hp", 0) - player.get("hp", before_player.get("hp", 0)))
    boss = (before.get("context") or {}).get("room_type") == "Boss"
    return dict(round=current_round, round_end=current_round != following_round and bool(current_round),
                fight_end=fight_end, end_hp=end_hp, damage=damage,
                boss_clear=(fight_end and boss and (not terminal or won)) or won,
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
        if row["done"]:
            final_floor, win_run = state["final_floor"], state["won"]
            next_boss = False
        if state["boss_clear"]:
            next_boss = True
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
        label(j, 4, next_boss)
        label(j, 5, win_run)

    return values, known
