"""CPU actors for the Silent PPO pilot. No teacher labels enter the rollout."""

import json
import os
import sys
import time
from collections import Counter
from importlib import import_module
from random import Random
from numeric import SCHEMA, pack
import prior_withdrawal
from concurrent.futures import ThreadPoolExecutor
from pipeline_state import (
    ACT3_FIRST_BOSS_REWARD_UNITS, ACT_CLEAR_REWARD_UNITS, GenerationFaults, HORIZON,
    LANES as TOTAL_LANES, REWARD_WEIGHTS, STEP_LIMIT_PENALTY,
)
from pathlib import Path
from queue import Empty, SimpleQueue

from settings import OUTPUT  # configure single-threaded BLAS before importing numpy
import numpy as np
from numeric import infer_np
from encounter_replay import EncounterPool, ReplayConfig, SAVE_REPLAY_KIND, SeedReplayConfig, SeedReplayPool
from rollout import (
    Rollout, capture_continue_save, materialize_encounter, native, restore_game, snapshot_game,
    snapshot_saved_encounter,
)

LANES = 2
GENERATIONS = 32
EVAL_SEEDS = int(os.getenv("PUBLIC_EVAL_SEEDS", "192"))
MAX_EPISODE = 3000
INITIAL = OUTPUT / "weights.npz"
SAVE_CAPTURE_ERRORS = (native.NativeError, OSError, json.JSONDecodeError)
SAVE_RESTORE_ERRORS = (*SAVE_CAPTURE_ERRORS, KeyError, TypeError, ValueError, AttributeError, IndexError)


def combat_active(game):
    return game.phase == "combat_play" or bool(game._state.get("in_combat", False))


def capped_combat(state, *, encounter=None):
    """Public position at the cap. No pile order, history, RNG or training features."""
    board = state.get("combat_state") or state
    player = board.get("player") or state.get("player") or {}
    enemies = board.get("enemies") or []
    if not enemies or board.get("round") is None:
        return None
    summary = dict(encounter=encounter or encounter_identity(state), turn=board["round"],
                   hp=player.get("hp"), block=player.get("block"),
                   enemies=[[e.get("id"), e.get("hp"), e.get("block")] for e in enemies[:8]],
                   powers=sorted(p["id"] for p in (board.get("player_powers") or []) if p.get("id"))[:24],
                   exhausted=board.get("exhaust_pile_count"))
    piles = ("hand", "draw_pile", "discard_pile", "play_pile")
    if all(isinstance(board.get(k), list) and board.get(k + "_count", len(board[k])) == len(board[k])
           for k in piles):
        cards = [c for k in piles for c in board[k]]
        counts = Counter(c.get("id") or "?" for c in cards)
        # A skill or a power can still deal damage. This is a count by card
        # type, never a proof of stalemate or a reason to stop the game.
        summary.update(cards=len(cards), attacks=sum(c.get("type") == "Attack" for c in cards),
                       remaining=sorted(counts.items())[:16], omitted_kinds=max(0, len(counts) - 16))
    return summary


def step_limit_context(before, after, history, *, encounter=None):
    """Public, bounded diagnostics for capped training episodes only.

    Compare complete host commands, including their arguments, but record only
    names. A recurring suffix does not prove that the game state was identical.
    """
    period = repetitions = 0
    for size in range(1, min(8, len(history) // 3) + 1):
        i = len(history) - size
        pattern = history[i:]
        while i >= size and history[i-size:i] == pattern:
            i -= size
        count = (len(history) - i) // size
        if count >= 3 and size * count > period * repetitions:
            period, repetitions = size, count
    result = dict(room=(before.get("context") or {}).get("room_type"),
                  before=before.get("decision"), after=after.get("decision"),
                  selection=(before.get("card_selection") or after.get("card_selection") or {}).get("kind"),
                  commands=len(history), tail=[cmd["action"] for cmd in history[-8:]],
                  period=period, repetitions=repetitions)
    combat = capped_combat(after, encounter=encounter) or capped_combat(before, encounter=encounter)
    if combat is not None:
        result["combat"] = combat
    return result


def encounter_identity(state):
    board = state.get("combat_state") or state
    ident = (board.get("encounter_id") or state.get("encounter_id")
             or (board.get("context") or {}).get("encounter_id") or (state.get("context") or {}).get("encounter_id"))
    monsters = sorted(enemy["id"] for enemy in board.get("enemies") or ()
                      if (enemy.get("id") or "").startswith("MONSTER."))
    return ident or "+".join(monsters) or None


def evaluation_weights(path, mode):
    with np.load(path) as checkpoint:
        if mode == "raw":
            return {key: checkpoint[key] for key in checkpoint.files if not key.startswith("ema__")}
        schema = int(checkpoint.get("schema", 0))
        if mode != "ema" or schema not in (10, 11, 12, 13) or "ema_steps" not in checkpoint:
            raise ValueError("EMA evaluation requires a schema 10–13 checkpoint with EMA weights")
        model = import_module(f"schema{schema}_model")
        if schema >= 11:
            weights = model.load_weights(checkpoint, ema=True)
            if prior_withdrawal.KEY in checkpoint:
                weights[prior_withdrawal.KEY] = checkpoint[prior_withdrawal.KEY]
            return weights
        parameters = model.shapes(int(checkpoint["width"]), int(checkpoint.get("layers", model.DEFAULT_LAYERS)))
        result = {key: checkpoint[key] for key in checkpoint.files
                  if key not in parameters and not key.startswith("ema__")}
        for name, shape in parameters.items():
            key = f"ema__{name}"
            if key not in checkpoint or checkpoint[key].shape != shape:
                raise ValueError(f"Missing or incompatible EMA tensor {name}")
            result[name] = checkpoint[key]
        return result


def distribution(logits):
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


class Episode:
    def __init__(self, seed, rng):
        self.seed = seed
        self.rng = rng
        self.floors = [0, 0, 0]
        self.act = 1
        self.act1_name = None
        self.bosses = set()
        self.act3_boss1_paid = False
        self.act3_boss1_pending = False
        self.steps = 0
        self.won = False

    def observe(self, game, *, was_in_combat=False):
        act, floor, room, victory, abandoned = game.progress()
        act = self.act if act is None else act
        if act == 1 and self.act1_name is None:
            self.act1_name = getattr(game, "act_name", None)
        if act not in (1, 2, 3) or act < self.act or act > self.act + 1:
            raise ValueError("Unexpected act sequence")
        if act > self.act and not any(a == self.act for a, f in self.bosses):
            raise ValueError("Act advance without observed boss")
        old = self.floors[act - 1]
        self.floors[act - 1] = max(old, floor or 0)
        boss_units = ACT_CLEAR_REWARD_UNITS[act - 2] if act > self.act else 0
        self.act = act
        if room == "Boss" and game.phase == "combat_play":
            self.bosses.add((act, self.floors[act - 1]))
        if act == 3 and not self.act3_boss1_paid and (
            self.act3_boss1_pending or game.act3_boss1_cleared
            or self.boss1_reward_screen(game, was_in_combat, floor, room)
        ):
            boss_units += ACT3_FIRST_BOSS_REWARD_UNITS
            self.act3_boss1_paid = True
            self.act3_boss1_pending = False
        terminal = game.phase == "game_over"
        if terminal and (abandoned or type(victory) is not bool):
            raise ValueError("Unverified terminal")
        self.won = terminal and victory
        if self.won and len({f for a, f in self.bosses if a == 3}) < 2:
            raise ValueError("Missing A10 double boss proof")
        return (self.floors[act - 1] - old, boss_units, int(self.won), int(terminal and not victory))

    def restore_boss_credit(self, snapshot, game):
        if "act3_boss1_paid" in snapshot:
            self.act3_boss1_paid = snapshot["act3_boss1_paid"]
            self.act3_boss1_pending = snapshot.get("act3_boss1_pending", False)
        else:
            # Legacy lanes paid on entering boss two. Keep any earlier clear
            # until the next rollout step, even if its observation drops the signal.
            self.act3_boss1_paid = sum(act == 3 for act, _ in self.bosses) >= 2
            self.act3_boss1_pending = not self.act3_boss1_paid and game.act3_boss1_cleared

    def observe_act1_elite(self, game, combat_floor):
        if combat_floor is not None:
            self.act1_elite_floor = combat_floor
        pending = self.act1_elite_floor
        if pending is None:
            return False
        act, floor, room, _, abandoned = game.progress()
        same_floor = (act, floor) == (1, pending)
        phase = game.phase
        if abandoned or phase == "game_over" or not same_floor:
            self.act1_elite_floor = None
            return False
        if not combat_active(game) and (
            phase == "map_select" or (phase == "card_reward" and room == "Elite" and not game._state.get("from_event"))
        ):
            # The host publishes the combat reward or returns to the map after a win.
            # Keep the pending floor across selection prompts until one of those arrives.
            self.act1_elite_floor = None
            return True
        return False

    @property
    def replays_boss1(self):
        return (self.replay_kind == SAVE_REPLAY_KIND and self.replay_act == 3
                and self.replay_room == "Boss" and not self.replay_boss2)

    def boss1_reward_screen(self, game, was_in_combat, floor, room):
        # A card reward immediately after combat in the same boss room is
        # generated by the host only after victory. Credit the combat action
        # even if this host defers its explicit confirmation until the map.
        return (was_in_combat and self.replays_boss1 and (floor, room) == (self.replay_floor, "Boss")
                and game.phase == "card_reward" and not combat_active(game))

    @property
    def isolated_encounter(self):
        # Both Act 3 boss starts play to the actual episode outcome.
        return self.replay_kind == SAVE_REPLAY_KIND and not (
            self.replay_room == "Boss" and self.replay_act == 3
        )

    def replay_survived(self, game):
        if not self.isolated_encounter:
            return False
        if game.progress()[:3] != (self.replay_act, self.replay_floor, self.replay_room):
            return True
        return self.replay_room != "Boss" and not combat_active(game)

    def receipt(self, status):
        result = dict(
            seed=self.seed,
            status=status,
            steps=self.steps,
            act=self.act,
            act1_name=self.act1_name,
            act_floor=self.floors[self.act - 1],
            floor=sum(self.floors),
            floors=self.floors,
            reached_a1_boss=any(act == 1 for act, floor in self.bosses),
            a1=self.act >= 2,
            a2=self.act >= 3,
            win=bool(self.won),
        )
        if self.replayed:
            result.update(replayed=True, replay_act=self.replay_act, replay_floor=self.replay_floor,
                          source=self.source, replay_kind=self.replay_kind)
            if self.replay_kind == "seed":
                result.update(target_act=self.target["act"], target_floor=self.target["floor"],
                              target_encounter=self.target["encounter"], target_outcome=self.target_outcome)
            else:
                fights = self.replay_fights or []
                result["encounter_id"] = next((f["encounter_id"] for f in fights
                                               if (f["act"], f["floor"]) == (self.replay_act, self.replay_floor)), None)
                result["replay_fights"] = fights
        return result

    replay_fights = None

    def observe_replay_fight(self, game):
        state = game._state
        if not (game.phase == "combat_play" or state.get("combat_state") or state.get("in_combat")):
            return
        act, floor, room, _, _ = game.progress()
        if act is None or floor is None:
            return
        if self.replay_fights is None:
            self.replay_fights = []
        if not self.replay_fights or (self.replay_fights[-1]["act"], self.replay_fights[-1]["floor"]) != (act, floor):
            self.replay_fights.append(dict(act=act, floor=floor, room=room, encounter_id=None))
        fight = self.replay_fights[-1]
        if fight["encounter_id"] is None:
            fight["encounter_id"] = encounter_identity(state)

    replay_kind = "encounter"  # Legacy active replay lanes are encounter restores.
    start_digest = None
    active_fight = None
    act1_elite_floor = None
    replayed = False
    replay_candidate = None
    replay_map_save = None
    replay_skip_encounter = None


class Actor:
    lanes = LANES
    compress_combat = False
    shard_publisher = None

    def __init__(self, actor, work, folder, *, replay=None, replay_pool=None, seed_replay=None, seed_pool=None,
                 save_replay_host=None, act1_elite_bonus=0.0):
        self.i = actor
        self.work = Path(work)
        self.folder = folder
        self.generations = [0] * self.lanes
        self.bound_prior = None
        self.games = [None] * self.lanes
        self.episodes = [None] * self.lanes
        self.ordinal = [0] * self.lanes
        self.pool = ThreadPoolExecutor(self.lanes)
        self.receipts = []
        self.replay_restore_seconds = [0.0] * self.lanes
        self.save_replay_failures = [Counter() for _ in range(self.lanes)]
        self.save_replay_host = save_replay_host
        self.act1_elite_bonus = act1_elite_bonus
        self.replay = ReplayConfig.resolve() if replay is None else replay
        self.seed_replay = SeedReplayConfig.resolve() if seed_replay is None else seed_replay
        self.seed_replay.validate_mix(self.replay)
        self.seed_pool = seed_pool if seed_pool is not None else SeedReplayPool(self.seed_replay)
        self.recovery_receipts = []
        self.replay_pool = None
        if SCHEMA >= 12:
            from schema12_aux import EpisodeBackfill

            self.aux_backfill = [EpisodeBackfill() for _ in range(self.lanes)]
        if self.replay.fraction:
            self.replay_pool = (replay_pool if replay_pool is not None else
                                EncounterPool(self.replay.pool_size, self.replay.max_uses))
        for j in range(self.lanes):
            self.replace(j)

    def bind_prior(self, weights):
        bound = prior_withdrawal.bind(weights)
        if bound == self.bound_prior:
            return
        self.bound_prior = bound
        for game in self.games:
            if game is not None:
                game.bound_prior = self.bound_prior

    def replace(self, j):
        if self.games[j] is not None:
            self.games[j].close()
        self.generations[j] += 1
        options = {"process_host": self.save_replay_host} if self.save_replay_host is not None else {}
        self.games[j] = Rollout(self.work / f"game-{j}-{self.generations[j]}", **options)
        self.games[j].bound_prior = self.bound_prior
        self.episodes[j] = None

    def reset(self, j, split, index):
        seed = f"PPO1129_{split}_{index:07d}"
        rng = np.random.default_rng(
            np.random.SeedSequence([1129, 1 if split == "TRAIN" else 2, index])
        )
        ep = Episode(seed, rng)
        self.reset_game(j, ep, split)

    def reset_game(self, j, ep, split, *, fresh=False):
        if not fresh and split == "TRAIN" and (self.replay.fraction or self.seed_replay.fraction):
            rng = Random(ep.seed)
            draw = rng.random()
            if draw < self.replay.fraction:
                if self.start_replay(j, ep, rng):
                    return
            elif draw < self.replay.fraction + self.seed_replay.fraction:
                if self.start_seed_replay(j, ep, rng):
                    return
        self.games[j].reset(ep.seed)
        ep.observe(self.games[j])
        self.episodes[j] = ep
        if split == "TRAIN":
            ep.start_digest = self.games[j]._game._observation_digest()
            self.observe_seed_fight(self.games[j], ep)
        if split == "TRAIN" and self.replay_pool is not None:
            ep.replay_candidate = None
            self.observe_encounter(self.games[j], ep)

    def start_seed_replay(self, j, ep, rng):
        target = self.seed_pool.take(rng.random(), rng.random())
        if target is None:
            return False
        game = self.games[j]
        try:
            game.reset(target["source"])
            if game._game._observation_digest() != target["digest"]:
                self.seed_pool.invalidate(target["source"])
                return False
        except (native.NativeError, TimeoutError):
            self.replace(j)
            return False
        ep.observe(game)
        ep.replayed = True
        ep.replay_kind = "seed"
        ep.replay_act = ep.act
        ep.replay_floor = ep.floors[ep.act - 1]
        ep.source = target["source"]
        ep.target = {key: target[key] for key in ("act", "floor", "room", "encounter")}
        ep.target_outcome = "unseen"
        self.episodes[j] = ep
        self.observe_seed_fight(game, ep)
        return True

    def start_replay(self, j, ep, rng):
        snapshot = self.replay_pool.take(rng.random())
        if snapshot is None:
            return False
        save_backed = self.replay.save_backed
        started = time.perf_counter()
        try:
            saved = snapshot["game"]
            save_backed = save_backed or "continue_save" in saved
            spec = saved["specification"] if save_backed else saved["fork"]["specification"]
            source = spec["seed"]
            act, floor, floors = snapshot["act"], snapshot["floor"], snapshot["floors"]
            act1_name = snapshot["act1_name"]
            bosses = {(boss_act, boss_floor) for boss_act, boss_floor in snapshot["bosses"]}
            if save_backed:
                room = snapshot["room"]
                if "continue_save" not in saved:
                    raise KeyError("continue_save")
            restore_game(self.games[j], saved)
        except (SAVE_RESTORE_ERRORS if save_backed else (native.NativeError, TimeoutError)) as error:
            if save_backed:
                self.record_save_replay_failure(j, "restore", error, snapshot=snapshot, seed=ep.seed)
                self.replay_pool.discard(snapshot)
            if not save_backed or self.games[j]._game.closed:
                self.replace(j)
            return False
        finally:
            self.replay_restore_seconds[j] += time.perf_counter() - started
        # Keep the new lane seed and step counter for learner bookkeeping.
        ep.source = source
        ep.act = ep.replay_act = act
        ep.replay_floor = floor
        ep.floors = floors
        ep.act1_name = act1_name
        ep.bosses = bosses
        ep.restore_boss_credit(snapshot, self.games[j])
        ep.replayed = True
        ep.replay_kind = SAVE_REPLAY_KIND if save_backed else "encounter"
        if save_backed:
            ep.replay_room = room
            ep.replay_boss2 = ep.replay_room == "Boss" and ep.act == 3 and ep.act3_boss1_paid
        self.episodes[j] = ep
        return True

    def observe_seed_fight(self, game, ep, *, terminal=False, died=False):
        if ep.start_digest is None and not (ep.replayed and ep.replay_kind == "seed"):
            return  # Practice, evaluation, encounter replay or a pre-observer boundary.
        state = game._state
        board = state.get("combat_state") or state
        context = state.get("context") or {}
        if board is not state:
            context = {**context, **(board.get("context") or {})}
        room = context.get("room_type")
        position = (context.get("act"), context.get("floor"), room)
        combat = not terminal and (game.phase == "combat_play" or bool(state.get("combat_state"))
                                    or state.get("in_combat", False))
        active = ep.active_fight
        if active is not None:
            same = position == (active["act"], active["floor"], active["room"])
            if not (same and combat):
                lost = bool(terminal and died and same)
                if ep.replayed:
                    if active == ep.target:
                        ep.target_outcome = "died" if lost else "survived"
                else:
                    # Even an unidentified fight occupies its place in the rolling window.
                    self.seed_pool.observe(active, ep.seed if lost else None, ep.start_digest if lost else None)
                ep.active_fight = active = None
        if combat and all(value is not None for value in position):
            if active is None:
                active = ep.active_fight = dict(act=position[0], floor=position[1], room=room, encounter=None)
            if active["encounter"] is None:
                active["encounter"] = encounter_identity(state)

    def record_save_replay_failure(self, j, phase, error, *, snapshot=None, seed=None):
        counts = self.save_replay_failures[j]
        counts[phase] += 1
        if counts[phase] == 1:
            detail = ""
            if isinstance(snapshot, dict):
                # The pool drops rejected entries and temporary engine logs do not
                # survive shutdown. Keep provenance even for malformed snapshots.
                saved = snapshot.get("game")
                spec = saved.get("specification") if isinstance(saved, dict) else None
                source = spec.get("seed") if isinstance(spec, dict) else None
                detail = (f" source={source} seed={seed} act={snapshot.get('act')}"
                          f" floor={snapshot.get('floor')} room={snapshot.get('room')}"
                          f" boss1_paid={snapshot.get('act3_boss1_paid')}")
            print(f"Encounter save {phase} failed on actor {self.i} lane {j}: {error}{detail}",
                  file=sys.stderr, flush=True)

    def capture_encounter(self, j, game, ep, action):
        if (game.phase != "map_select" or ep.act < self.replay.min_act or ep.replayed
                or getattr(ep, "source", ep.seed) != ep.seed):
            return None
        node = game._pending[1][action].args
        if "row" not in node or "col" not in node:
            return None  # Using a potion on the map does not enter a room.
        room = next((choice["type"] for choice in game._state["choices"]
                     if (choice["row"], choice["col"]) == (node["row"], node["col"])), None)
        rooms = ("Boss",) if self.replay.boss_only else ("Boss", "Elite", "Monster", "Unknown")
        if room not in rooms:
            return None
        session = game._game
        try:
            save = capture_continue_save(game, self.work / f"encounter-{j}.json")
        except SAVE_CAPTURE_ERRORS as error:
            self.record_save_replay_failure(j, "capture", error)
            if session.closed:
                if isinstance(error, (native.NativeError, TimeoutError)):
                    raise
                raise native.NativeError(str(error)) from error
            return None
        return save, len(session.history), room

    def observe_encounter(self, game, ep, *, terminal=False, died=False, captured=None):
        if ep.replayed or getattr(ep, "source", ep.seed) != ep.seed:
            return
        state = game._state
        act, floor = ep.act, ep.floors[ep.act - 1]
        in_combat = not terminal and combat_active(game)
        encounter = (act, floor) if in_combat else None
        snapshot = ep.replay_candidate
        if snapshot is not None and encounter != (snapshot["act"], snapshot["floor"]):
            lost_hp = snapshot["start_hp"] - state["player"]["hp"]
            if snapshot["act"] >= self.replay.min_act and (
                (died and self.replay.on_death) or lost_hp >= self.replay.min_hp_loss
            ):
                self.replay_pool.add(materialize_encounter(snapshot))
            ep.replay_candidate = snapshot = None
        if ep.replay_skip_encounter is not None:
            if tuple(ep.replay_skip_encounter) == encounter:
                return
            ep.replay_skip_encounter = None
        if snapshot is not None or act < self.replay.min_act:
            return
        room = game.progress()[2]
        if self.replay.save_backed:
            if captured is not None:
                ep.replay_map_save = captured
            pending = ep.replay_map_save
            if pending is None:
                return
            if terminal or in_combat or game.phase == "map_select":
                ep.replay_map_save = None
            if not in_combat or pending[2] not in ("Unknown", room):
                return
            save, start, _ = pending
            saved = snapshot_saved_encounter(game, save, start)
            if room == "Boss":
                ep.bosses.add((act, floor))
        else:
            if game.phase != "combat_play" or (self.replay.boss_only and room != "Boss"):
                return
            saved = snapshot_game(game, defer_prefix=True)
        ep.replay_candidate = dict(
            game=saved, start_hp=state["player"]["hp"], act=act, floor=floor, floors=ep.floors.copy(),
            act1_name=ep.act1_name, bosses=list(ep.bosses), act3_boss1_paid=ep.act3_boss1_paid, room=room,
        )

    def finish(self, j, status):
        receipt = self.episodes[j].receipt(status)
        self.receipts.append(receipt)
        self.episodes[j] = None
        return receipt

    def collect(self, version, w, *, rollout=None, offer=None):
        self.bind_prior(w)
        self.replay_restore_seconds = [0.0] * self.lanes
        from online_prefight import ENABLED as prefight_enabled, observe as observe_prefight, pack_labels
        fight_labels = [[] for _ in range(self.lanes)]
        records = [[] for _ in range(self.lanes)]
        self.receipts, self.recovery_receipts = self.recovery_receipts, []
        generation_faults = GenerationFaults()
        if self.compress_combat:
            from rollout_shard import CompressedBoard
        if self.shard_publisher is not None:
            from sparse_wire import SparseBoard

            self.shard_publisher.begin()
        if SCHEMA >= 12:
            from schema12_aux import observe_transition, pack_backfill, targets_for_lane

        ready = SimpleQueue()
        responses = [SimpleQueue() for _ in records]
        cancelled = object()
        lane_timings = [dict(features=0., response=0., step=0.) for _ in records]

        def request(j, row, bootstrap=False):
            start = time.perf_counter()
            ready.put((j, row, bootstrap))
            result = responses[j].get()
            lane_timings[j]["response"] += time.perf_counter() - start
            if result is cancelled:
                raise RuntimeError("Actor inference stopped")
            return result

        def collect_lane(j):
            def features():
                start = time.perf_counter()
                result = game.features(include_teacher=False, share_history=SCHEMA == 9)
                lane_timings[j]["features"] += time.perf_counter() - start
                return result

            prepared = None
            replay_enabled = self.replay_pool is not None
            save_enabled = replay_enabled and self.replay.save_backed
            while len(records[j]) < HORIZON:
                if self.episodes[j] is None:
                    lane = self.lanes * self.i + j
                    index = self.ordinal[j] * TOTAL_LANES + lane
                    self.ordinal[j] += 1
                    try:
                        self.reset(j, "TRAIN", index)
                    except (native.NativeError, TimeoutError) as error:
                        self.receipts.append(dict(
                            status="host_error", phase="reset", lane=lane,
                            seed_index=index, steps=0, error=str(error),
                        ))
                        if generation_faults.exceeded():
                            raise
                        self.replace(j)
                        continue
                ep = self.episodes[j]
                game = self.games[j]
                rs = records[j]
                bootstrap = None
                try:
                    ticket, row = prepared or features()
                    prepared = None
                    if ep.replayed and ep.replay_kind != "seed":
                        ep.observe_replay_fight(game)
                    action, prob, value, macro_value = request(j, row)
                    if offer is not None and j == offer.lane:
                        offer.observe(j, len(rs), game, row, ep)
                    extra = dict(combat=bool(row[0][0]), macro_v=macro_value) if SCHEMA >= 10 else {}
                    bootstrap = {"next_v": value}
                    if SCHEMA >= 10:
                        bootstrap.update(next_combat=extra["combat"], next_macro_v=extra["macro_v"])
                    captured = self.capture_encounter(j, game, ep, action) if save_enabled else None
                    was_in_combat = save_enabled and ep.replays_boss1 and combat_active(game)
                    bonus_eligible = (self.act1_elite_bonus > 0 and ep.act == 1 and not ep.replayed
                                      and getattr(ep, "source", ep.seed) == ep.seed)
                    elite_floor = None
                    if bonus_eligible and combat_active(game):
                        act, floor, room, _, _ = game.progress()
                        if act == 1 and room == "Elite":
                            elite_floor = floor
                    if SCHEMA >= 12:
                        before = game._state
                        current_floor = sum(ep.floors)
                    supervised = prefight_enabled and not ep.replayed and getattr(ep, "source", ep.seed) == ep.seed
                    room = None
                    if (supervised and before["decision"] == "map_select"
                            and "row" in game._pending[1][action].args):
                        dest_args = game._pending[1][action].args
                        room = next(c["type"] for c in before["choices"] if all(
                            c[k] == dest_args[k] for k in ("row", "col")))
                    step_start = time.perf_counter()
                    cmd, digest = game.step(ticket, action)
                    lane_timings[j]["step"] += time.perf_counter() - step_start
                    game_over = game.phase == "game_over"
                    if supervised:
                        label = observe_prefight(ep, game, row, action, before, room, game_over)
                        if label is not None:
                            fight_labels[j].append(label)
                    truncated = not game_over and ep.replay_survived(game)
                    step_limit = not (game_over or truncated) and ep.steps + 1 >= MAX_EPISODE
                    terminal = game_over or step_limit
                    if not terminal and game.phase == "card_select":
                        prepared = features()
                    last = None
                    if not terminal and (truncated or len(rs) + 1 == HORIZON):
                        _, last = prepared or features()
                except (native.NativeError, TimeoutError) as error:
                    # Preserve a real successor if inference already saw it.
                    if rs and not rs[-1]["cut"] and rs[-1]["seed"] == ep.seed:
                        previous = rs[-1]
                        if bootstrap is None:
                            previous["done"] = True
                            bootstrap = {"next_v": 0.0}
                            if SCHEMA >= 10:
                                bootstrap.update(next_combat=False, next_macro_v=0.0)
                        previous.update(cut=True, interrupted=True, **bootstrap)
                    prepared = None
                    self.finish(j, "host_error")["error"] = str(error)
                    if not (
                        getattr(self, "continue_selection_cuts", False)
                        and str(error)
                        == "Selection requires a sequential decoder; no truncation"
                    ):
                        if generation_faults.exceeded():
                            raise
                    self.replace(j)
                    continue
                ep.steps += 1
                components = ep.observe(game, was_in_combat=was_in_combat)
                self.observe_seed_fight(game, ep, terminal=game_over, died=bool(components[3]))
                if replay_enabled:
                    self.observe_encounter(game, ep, terminal=game_over, died=bool(components[3]), captured=captured)
                if rs and not rs[-1]["cut"]:
                    rs[-1].update(bootstrap)
                reward = float(np.dot(components, REWARD_WEIGHTS))
                elite_clear = bonus_eligible and ep.observe_act1_elite(game, elite_floor)
                if elite_clear:
                    reward += self.act1_elite_bonus
                if step_limit:
                    reward += STEP_LIMIT_PENALTY
                origin = "encounter" if ep.replay_kind == SAVE_REPLAY_KIND else ep.replay_kind
                if self.shard_publisher is not None and extra["combat"]:
                    row = (SparseBoard.pack(row[0]), *row[1:])
                elif self.compress_combat and extra["combat"]:
                    row = (CompressedBoard.pack(row[0]), *row[1:])
                rec = dict(
                    row=row,
                    action=action,
                    logp=float(np.log(prob)),
                    value=value,
                    reward=reward,
                    parts=components,
                    done=terminal,
                    cut=terminal,
                    step_limit=step_limit,
                    next_v=0.0 if terminal else None,
                    seed=ep.seed,
                    origin=(origin if ep.replayed else
                            "practice" if getattr(ep, "source", ep.seed) != ep.seed else "fresh"),
                    episode_step=ep.steps,
                    command=cmd.decode(),
                    digest=digest,
                    **extra,
                )
                if self.act1_elite_bonus:
                    rec["act1_elite_clear"] = elite_clear
                if SCHEMA >= 12:
                    if ep.isolated_encounter:
                        rec["isolated_encounter"] = True
                        rec["practice_boss"] = ep.replay_room == "Boss"
                    rec["aux_transition"] = observe_transition(
                        before, game._state, floor=current_floor, final_floor=sum(ep.floors),
                        terminal=game_over, won=ep.won,
                    )
                rs.append(rec)
                if terminal:
                    if SCHEMA >= 10:
                        rec.update(next_combat=False, next_macro_v=0.0)
                    if step_limit:
                        rec["interrupted"] = True  # No observed win or death for auxiliary labels.
                    prepared = None
                    receipt = self.finish(j, "step_limit" if step_limit else "terminal")
                    if step_limit and SCHEMA == 13:
                        encounter = (ep.active_fight or {}).get("encounter") or receipt.get("encounter_id")
                        receipt["step_limit_context"] = step_limit_context(
                            before, game._state, game._game.history, encounter=encounter)
                elif last is not None:
                    next_v, next_macro_v = request(j, last, bootstrap=True)
                    rec.update(cut=True, next_v=next_v)
                    if SCHEMA >= 10:
                        rec.update(next_combat=bool(last[0][0]), next_macro_v=next_macro_v)
                    if truncated:
                        rec["interrupted"] = True
                        prepared = None
                        self.finish(j, "truncated")

        def run_lane(j):
            try:
                collect_lane(j)
            finally:
                ready.put((j, None, False))

        tasks = [self.pool.submit(run_lane, j) for j in range(self.lanes)]
        self.inference_batches = [0] * self.lanes
        infer_start = time.thread_time()
        idle = forward = 0.
        remaining = len(tasks)
        try:
            while remaining:
                wait_start = time.perf_counter()
                requests = [ready.get()]
                idle += time.perf_counter() - wait_start
                for _ in range(self.lanes - 1 if SCHEMA >= 10 else 0):
                    try:
                        requests.append(ready.get_nowait())
                    except Empty:
                        break
                pending = sorted((entry for entry in requests if entry[1] is not None))
                remaining -= len(requests) - len(pending)
                if pending:
                    self.inference_batches[len(pending) - 1] += 1
                    forward_start = time.perf_counter()
                    result = infer_np(w, [row for _, row, _ in pending], with_value=True,
                                      paired_value=not pending[0][2], all_values=SCHEMA >= 10, borrow=True)
                    forward += time.perf_counter() - forward_start
                    for k, (j, row, bootstrap) in enumerate(pending):
                        value = float(result[1][k])
                        macro_value = float(result[2][k]) if SCHEMA >= 10 else None
                        if bootstrap:
                            responses[j].put((value, macro_value))
                        else:
                            p = distribution(result[0][k, :len(row[1])])
                            action = int(self.episodes[j].rng.choice(len(p), p=p))
                            responses[j].put((action, p[action], value, macro_value))
        finally:
            for response in responses:
                response.put(cancelled)
        for task in tasks:
            task.result()
        # Lane wall times overlap one another and the inference thread.
        self.timing = dict(inference_thread_cpu=time.thread_time() - infer_start, forward=forward, idle=idle,
                           **{key: sum(t[key] for t in lane_timings) / self.lanes for key in lane_timings[0]})
        recs = sum(records, [])
        assert all(r["next_v"] is not None for r in recs)
        publish_start = time.perf_counter()
        dest = self.folder / f"g{version:03d}-actor{self.i:02d}.npz"
        from entity import pack_board_states, pack_states

        if SCHEMA == 13:
            from rollout_shard import save_shard

            payload = dict(rows=[r["row"] for r in recs])
        else:
            pack_state = pack_board_states if SCHEMA == 9 else pack_states if SCHEMA == 8 else pack
            x, xo = pack_state([r["row"][0] for r in recs])
            a, ao = pack([doc for r in recs for doc in r["row"][1]])
            payload = dict(x=x, xo=xo, a=a, ao=ao)
            save_shard = np.savez
        aux = {}
        if SCHEMA >= 12:
            targets, masks = zip(*(targets_for_lane(lane) for lane in records), strict=True)
            aux = dict(aux_target=np.concatenate(targets), aux_mask=np.concatenate(masks))
            backfill = [entry for pending, lane, mask in zip(self.aux_backfill, records, masks, strict=True)
                        for entry in pending.collect(lane, mask)]
            if backfill:
                aux.update(pack_backfill(backfill))
            if prefight_enabled and any(fight_labels):
                aux.update(pack_labels([label for lane in fight_labels for label in lane]))
        payload.update(
            schema=SCHEMA,
            p=np.concatenate([r["row"][2] for r in recs]),
            offsets=np.cumsum([0] + [len(r["row"][1]) for r in recs]),
            lane=np.repeat(range(self.lanes * self.i, self.lanes * (self.i + 1)), HORIZON),
            version=version,
            **(rollout.header(self.i) if rollout else {}),
            **aux,
            **{
                k: np.asarray([r[k] for r in recs])
                for k in (
                    "action",
                    "logp",
                    "value",
                    "reward",
                    "parts",
                    "done",
                    "cut",
                    "step_limit",
                    "next_v",
                    "seed",
                    "episode_step",
                    "origin",
                    "command",
                    "digest",
                    *(("act1_elite_clear",) if self.act1_elite_bonus else ()),
                    *(("combat", "macro_v", "next_combat", "next_macro_v") if SCHEMA >= 10 else ()),
                )
            },
        )
        if self.shard_publisher is not None:
            self.shard_info = self.shard_publisher.save(dest, **payload)
        else:
            save_shard(dest.with_suffix(".tmp.npz"), **payload)
            dest.with_suffix(".tmp.npz").replace(dest)
            size = dest.stat().st_size
            self.shard_info = dict(shared=None, size=size, raw_size=size)
        self.shard_info["seconds"] = time.perf_counter() - publish_start
        return self.receipts

    def evaluate(self, w, *, seed_indices=None, select_action=None):
        self.bind_prior(w)
        # The same independent game seeds and sampling uniforms are reused by every checkpoint.
        self.receipts = []
        if seed_indices is None:
            first = self.lanes * self.i
            assigned = [range(first + j, EVAL_SEEDS, TOTAL_LANES) for j in range(self.lanes)]
        else:
            assigned = [[] for _ in range(self.lanes)]
            for index in seed_indices:
                owner, lane = divmod(index % TOTAL_LANES, self.lanes)
                if owner != self.i or not 0 <= index < EVAL_SEEDS:
                    raise ValueError(f"Eval seed {index} does not belong to actor {self.i}")
                assigned[lane].append(index)
        queues = list(map(iter, assigned))
        self.episodes = [None] * self.lanes
        exhausted = set()
        while len(exhausted) < self.lanes:
            for j in range(self.lanes):
                if j not in exhausted and self.episodes[j] is None:
                    i = next(queues[j], None)
                    if i is None:
                        exhausted.add(j)
                    else:
                        self.reset(j, "EVAL", i)
            ids, pairs = [], []
            for j in range(self.lanes):
                if j in exhausted:
                    continue
                try:
                    pair = self.games[j].features(include_teacher=False)
                except (native.NativeError, TimeoutError) as error:
                    self.finish(j, "host_error")["error"] = str(error)
                    self.replace(j)
                    continue
                ids.append(j)
                pairs.append(pair)
            if not pairs:
                continue
            logits = infer_np(w, [row for _, row in pairs])
            futures = []
            for i, j in enumerate(ids):
                p = distribution(logits[i, : len(pairs[i][1][1])])
                ep = self.episodes[j]
                a = (int(ep.rng.choice(len(p), p=p)) if select_action is None
                     else select_action(ep, self.games[j], p))
                futures.append(self.pool.submit(self.games[j].step, pairs[i][0], a))
            for j, f in zip(ids, futures):
                try:
                    f.result()
                    if self.episodes[j].steps + 1 < MAX_EPISODE and self.games[j].phase == "card_select":
                        self.games[j].features(include_teacher=False)
                except (native.NativeError, TimeoutError) as e:
                    self.finish(j, "host_error")["error"] = str(e)
                    self.replace(j)
                    continue
                ep = self.episodes[j]
                ep.steps += 1
                ep.observe(self.games[j])
                if self.games[j].phase == "game_over":
                    self.finish(j, "terminal")
                elif ep.steps >= MAX_EPISODE:
                    self.finish(j, "step_limit")
        return self.receipts

    def close(self):
        self.pool.shutdown()
        for g in self.games:
            g.close()
