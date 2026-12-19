"""Private, one-lane combat targets. Never modify a public observation.

Columns are (known, value) pairs. The units are fractions of the HP bar.
A positive difference denotes loss and a negative one denotes healing.
"""
from dataclasses import dataclass

from schema14_env import _MAX_STEPS
from schema14_practice import combat

HORIZON = 12
FIGHT_GUARD = 128
BOSS_GUARD = 256
ONGOING, WON, LOST = range(3)
DIED_FIRST, DIED_SECOND, VICTORY = range(3)


def _hp(player):
    hp, maximum = player.get("hp"), player.get("max_hp")
    if type(hp) is int and type(maximum) is int and maximum > 0 and 0 <= hp <= maximum:
        return hp / maximum
    return None


def _enemies(board):
    """Only compare HP on stable rosters. Indices may be reused on a phase change."""
    roster = []
    total = maximum = 0
    for enemy in board.get("enemies") or ():
        key, hp, cap = enemy.get("id"), enemy.get("hp"), enemy.get("max_hp")
        if (not key or enemy.get("is_reviving") or type(hp) is not int or
                type(cap) is not int or not 0 < hp <= cap):
            return None
        roster.append((key, cap, enemy.get("form")))
        total += hp
        maximum += cap
    return (tuple(roster), total / maximum) if roster else None


@dataclass(slots=True)
class _Decision:
    trajectory: int
    step: int
    mode: int
    fight: tuple | None
    boss: int
    hp: float | None
    enemies: tuple | None
    status: int | None = None
    next_hp: float | None = None
    next_enemies: tuple | None = None
    terminal: bool = False
    result: int | None = None


def _targets(rows, fight_guard, boss_guard):
    """Reserve outcome-independent tails for the two unbounded objectives.

    Near a cut, fast deaths are more likely to have labels than long wins.
    Apply both rollout and step-limit guards *even when an outcome is known*.
    Fights/chains longer than their guard can still be right-censored. Missing
    labels remain unknown, and only the emitted masks count towards coverage.
    """
    out = [[0] * 12 for _ in rows]
    result = finish = None
    # Inclusive end of the currently verified segment, capped by the first
    # roster change for the enemy target. Compute backwards in linear time.
    through = stable = len(rows) - 1
    for i in reversed(range(len(rows))):
        row = rows[i]
        if row.terminal:
            result = row.result
        if not row.fight or row.status is None:
            finish = None
            through = stable = i - 1
            continue
        target = out[i]
        remaining = min(len(rows) - i, _MAX_STEPS - row.step)
        if row.boss == 1 and remaining > boss_guard and result is not None:
            target[10:] = 1, result

        # A chained practice step can finish one fight and enter the next.
        # The raw response closes the current fight even if terminal is false.
        if row.status != ONGOING:
            finish = through = i
        if remaining > fight_guard and finish is not None:
            end = rows[finish]
            survived = end.status == WON
            target[:2] = 1, int(survived)
            if survived and row.hp is not None and end.next_hp is not None:
                target[2:4] = 1, row.hp - end.next_hp

        if (not row.enemies or not row.next_enemies
                or row.enemies[0] != row.next_enemies[0]):
            stable = i - 1
        last = i + HORIZON - 1
        # Drop the same right fringe even for short fights. Otherwise these
        # positions would train only quick outcomes and never "ongoing".
        if last >= len(rows) or row.step + HORIZON >= _MAX_STEPS:
            continue
        if finish is not None:
            last = min(last, finish)
        if last > through:
            continue
        end = rows[last]
        target[4:6] = 1, end.status
        if row.hp is not None and end.next_hp is not None:
            target[6:8] = 1, row.hp - end.next_hp
        if last <= stable:
            target[8:10] = 1, row.enemies[1] - end.next_enemies[1]
    return out


class Trace:
    """Collect scalar facts on the two sides of the practice bridge."""

    def __init__(self, *, fight_guard=FIGHT_GUARD, boss_guard=BOSS_GUARD):
        # Only isolated tests with tiny synthetic episodes reduce these.
        if (type(fight_guard) is not int or not 0 <= fight_guard <= FIGHT_GUARD
                or type(boss_guard) is not int or not 0 <= boss_guard <= BOSS_GUARD):
            raise ValueError("Invalid auxiliary censoring guard")
        self._fight_guard = fight_guard
        self._boss_guard = boss_guard
        self._rows = []
        self._pending = None
        self._observed = False

    def before(self, frame, env, practice, trajectory, step):
        if self._rows is None or self._pending is not None or frame.done or frame.steps != step:
            raise ValueError("Unexpected auxiliary decision")
        active = practice.active if practice is not None else None
        mode = int(active is None)
        if self._rows:
            prev = self._rows[-1]
            if (trajectory != prev.trajectory + int(prev.terminal)
                    or step != (0 if prev.terminal else prev.step + 1)
                    or (not prev.terminal and mode != prev.mode)):
                raise ValueError("Discontinuous auxiliary decisions")
        state = frame.state
        board = state.get("combat_state") or state
        ctx = state.get("context") or board.get("context") or {}
        fight = combat(state)
        boss = 0
        if active is not None:
            # Single-fight practice has a synthetic terminal and no run label.
            if active.get("chain"):
                boss = 1 if practice.second is None else 2
        elif ctx.get("act") == 3:
            if ctx.get("room_type") == "Boss":
                boss = 2 if env._progress.paid_first else 1
            elif state.get("decision") == "map_select" and env._progress.paid_first:
                # The sole remaining A10 map edge can lose at boss-two entry.
                boss = 2
        identity = (ctx.get("act"), ctx.get("floor"), ctx.get("room_type")) if fight else None
        self._pending = _Decision(trajectory, step, mode, identity, boss,
                                  _hp(board.get("player") or {}) if fight else None,
                                  _enemies(board) if fight else None)

    def raw(self, frame):
        row = self._pending
        if row is None or self._observed or frame.steps != row.step + 1:
            raise ValueError("Unexpected raw auxiliary transition")
        self._observed = True
        if not row.fight or frame.step_limit:
            return
        state = frame.state
        if frame.done or not combat(state):
            if frame.done and getattr(frame, "won", None) is None:
                return
            row.status = LOST if frame.done and not frame.won else WON
            # The post-fight player may already have healed or entered a new
            # act. Only CombatEnded reports the actual fraction at fight end.
            # The pinned host does not export a settled enemy board.
            # TrainingSupport.CountSchema12EnemyHpLoss counts damage inflicted
            # BY enemies on the player. Never infer enemy HP from it or a win.
            hp = (state.get("player") or {}).get("schema12_end_combat_hp")
            if row.status == LOST:
                row.next_hp = 0.
            elif type(hp) in (int, float) and 0 <= hp <= 1:
                row.next_hp = hp
        else:
            board = state.get("combat_state") or state
            ctx = state.get("context") or board.get("context") or {}
            if row.fight != (ctx.get("act"), ctx.get("floor"), ctx.get("room_type")):
                return  # Unobserved room boundary. Never look through it.
            row.status = ONGOING
            row.next_hp = _hp(board.get("player") or {})
            row.next_enemies = _enemies(board)

    def after(self, frame):
        row = self._pending
        if not self._observed or frame.steps != row.step + 1:
            raise ValueError("Unexpected final auxiliary transition")
        row.terminal = frame.done
        if frame.done:
            if row.status == ONGOING:
                row.status = None
            if (not frame.step_limit and frame.state.get("decision") == "game_over"
                    and type(getattr(frame, "won", None)) is bool):
                if frame.won:
                    row.result = VICTORY
                elif row.boss == 1 and row.status == LOST:
                    row.result = DIED_FIRST
                elif row.boss == 2 and row.fight:
                    row.result = DIED_SECOND
                elif row.boss == 2 or (row.boss == 1 and row.status == WON and not row.mode):
                    # Require evidence that a map/bridge loss reached the boss room.
                    ctx = frame.state.get("context") or {}
                    if ctx.get("act") == 3 and ctx.get("room_type") == "Boss":
                        row.result = DIED_SECOND
        self._rows.append(row)
        self._pending = None
        self._observed = False

    def finish(self):
        if self._pending is not None or self._rows is None:
            raise ValueError("Incomplete or consumed auxiliary trace")
        rows, self._rows = self._rows, None
        return dict(trajectory=[r.trajectory for r in rows], step=[r.step for r in rows],
                    terminal=[r.terminal for r in rows], mode=[r.mode for r in rows],
                    targets=_targets(rows, self._fight_guard, self._boss_guard))
