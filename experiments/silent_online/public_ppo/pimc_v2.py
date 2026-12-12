"""Paired CPU-only PIMC evaluation on the frozen Silent A10 seed panel."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace
from functools import partial
import hashlib
from importlib.util import find_spec
from itertools import count
import json
import marshal
from math import isfinite
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from statistics import mean, stdev
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

from pimc_eval import (
    ARTIFACTS, GAMMA as LEGACY_GAMMA, PairDiverged, check_pair_prefix, lower_priority,
    metrics, paired_progress, public_draw_count, write_result,
)
from pimc_process_lanes import ProcessLanes, validate as validate_process_lanes


BASE_RUNTIME = ARTIFACTS / "public-ppo-pimc-v2-staging"
PREFIX_RUNTIME = ARTIFACTS / "pimc-restore-opt-safe"
COMPACT_RUNTIME = ARTIFACTS / "pimc-restore-fast"
EXACT_RUNTIME = ARTIFACTS / "pimc-restore-fast3"
WAKE_RUNTIME = ARTIFACTS / "pimc-restore-fast5"
MAP_RUNTIME = ARTIFACTS / "pimc-restore-fast5-map"
SETTLED_RUNTIME = ARTIFACTS / "pimc-restore-fast7"
FAST_RUNTIME = ARTIFACTS / "pimc-restore-fast8"
CARDS_RUNTIME = ARTIFACTS / "pimc-restore-fast8-cards"
SETUP_RUNTIME = ARTIFACTS / "pimc-restore-fast9-cards"
SETTLED_MAP_RUNTIME = ARTIFACTS / "pimc-restore-fast10-cards"
PATHS_RUNTIME = ARTIFACTS / "pimc-restore-fast11-cards"
PILE_RUNTIME = ARTIFACTS / "pimc-restore-fast12-cards"
MELTED_RUNTIME = ARTIFACTS / "pimc-restore-fast15-cards"
DIRECT_RUNTIME = ARTIFACTS / "pimc-restore-fast16-cards"


def preferred_runtime(candidate, compact=None, exact=None, wake=None, map_odds=None, settled=None,
                      fast=None, cards=None, setup=None, settled_map=None, paths=None, pile=None, melted=None,
                      direct=None):
    """Choose the newest explicitly tagged host. --runtime still pins a build."""
    required = []
    levels = []
    for path, additions in (
        (candidate, ("pimc_v2", "pimc_prefix")),
        (compact, ("pimc_compact",)),
        (exact, ("pimc_exact_restore",)),
        (wake, ("turn_wake", "pimc_save_copy")),
        (map_odds, ("pimc_map_odds",)),
        (settled, ("throughput_v4", "action_listener_buffers", "settled_combat")),
        (fast, ("throughput_v5",)),
        (cards, ("pimc_public_cards",)),
        (setup, ("first_turn_setup",)),
        (settled_map, ("settled_map_entry",)),
        (paths, ("segment_paths",)),
        (pile, ("direct_pile_lookup",)),
        (melted, ("melted_turn_counters", "skip_mock_progress", "reuse_public_rows")),
        (direct, ("direct_hooks",)),
    ):
        required.extend(additions)
        levels.append((path, tuple(required)))
    for path, required in reversed(levels):
        if path is None or not (path / "runtime.json").is_file():
            continue
        flags = json.loads((path / "runtime.json").read_text(encoding="utf-8-sig"))
        if all(flags.get(name) == 1 for name in required):
            return path
    return BASE_RUNTIME


RUNTIME = preferred_runtime(PREFIX_RUNTIME, COMPACT_RUNTIME, EXACT_RUNTIME, WAKE_RUNTIME, MAP_RUNTIME,
                            SETTLED_RUNTIME, FAST_RUNTIME, CARDS_RUNTIME, SETUP_RUNTIME, SETTLED_MAP_RUNTIME,
                            PATHS_RUNTIME, PILE_RUNTIME, MELTED_RUNTIME, DIRECT_RUNTIME)
CHECKPOINT = ARTIFACTS / "public-ppo-schema12-fp32/warm-start-s12-from-s11.npz"
BOSS_STAGES = ("act3_boss1", "act3_boss2", "other")
STAGE_COUNTS = ("eligible", "searched", "budget_blocked")
SWITCH_NOISE_FLOOR = 0.001
GAMMA = 1.0  # Current Schema 13 main. Older checkpoints use --gamma 0.995.


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def world_seed(salt, digest, index):
    return int.from_bytes(hashlib.blake2b(canonical([salt, digest, index]), digest_size=8).digest(), "little")


def configure_runtime(checkpoint, runtime=RUNTIME, dll=None, priority="below_normal"):
    """Choose the public wire and native actor before importing any rollout modules."""
    if priority == "below_normal":
        lower_priority()
    runtime = runtime.resolve(strict=True)
    if json.loads((runtime / "runtime.json").read_text(encoding="utf-8-sig")).get("pimc_v2") != 1:
        raise ValueError("PIMC requires the isolated eval host")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      PUBLIC_PATCH_RUNTIME=str(runtime), PUBLIC_ACT_LIST="seeded",
                      DOTNET_TieredCompilation="0", STS2_PIMC_V2="1", PYTHONDONTWRITEBYTECODE="1")
    os.environ.pop("STS2_FULL_JSON", None)
    import numpy as np

    with np.load(checkpoint, allow_pickle=False) as archive:
        schema = int(archive["schema"])
        if schema not in (11, 12, 13):
            raise ValueError("PIMC requires a Schema 11, 12 or 13 checkpoint")
        for key in ("width", "heads", "layers"):
            os.environ[f"PUBLIC_MODEL_{key.upper()}"] = str(int(archive[key]))
    if "numeric" in sys.modules and sys.modules["numeric"].SCHEMA != schema:
        raise ValueError("Configure PIMC before importing numeric or rollout")
    name = f"schema{schema}_actor.dll"
    training_dll = ARTIFACTS / f"public-ppo-schema{schema}-fp32" / name
    if dll is None:
        dll = runtime / name if schema >= 12 else training_dll
    dll = dll.resolve(strict=True)
    protected = [training_dll]
    if schema == 13:
        protected.extend(training_dll.parent.glob("schema13_tokens*.dll"))
    if schema >= 12 and any(path.exists() and dll.samefile(path) for path in protected):
        raise ValueError(f"Use a separate Schema {schema} actor DLL for PIMC")
    # Schema 13 uses the same host observations as Schema 12.
    os.environ.update(PUBLIC_MODEL_SCHEMA=str(schema), STS2_OBSERVATION_SCHEMA=str(min(schema, 12)))
    os.environ[f"PUBLIC_SCHEMA{schema}_DLL"] = str(dll)
    os.environ[f"PUBLIC_SCHEMA{schema}_INFERENCE"] = "native"
    if (schema == 13 and sys.version_info[:2] == (3, 14)
            and any(find_spec(module) is not None
                    for module in ("_schema12_wire_v4", "_schema12_wire_v3", "_schema12_wire_v2", "_schema12_wire"))):
        os.environ.setdefault("PUBLIC_SCHEMA13_FASTWIRE", "1")
        # A lane reads its own response. Keep the text bridge available for
        # diagnostics and leave normal PPO launch environments unchanged.
        if os.name == "nt" and os.environ["PUBLIC_SCHEMA13_FASTWIRE"] == "1":
            os.environ.setdefault("PUBLIC_SCHEMA13_DIRECT_PIPE", "1")
    return schema, dll


@dataclass(frozen=True)
class Budget:
    acts: tuple = (2, 3)
    rooms: tuple = ("Boss", "Elite")
    boss_p1_threshold: float = 0.90
    elite_margin_threshold: float = 0.25
    max_roots_per_fight: int = 1
    max_roots_per_seed: int = 3
    reserve_act3_bosses: int = 1
    boss_per_round: bool = False
    beam_width: int = 4
    beam_depth: int = 0
    beam_node_cap: int = 24
    halving_schedule: tuple = ((4, 2), (2, 4))
    close_gap: float = 0.02
    extra_worlds: int = 4
    min_switch_gain: float = 0.005
    switch_se: float = 0.0
    boss_extra_turns: int = 1
    rollout_turns: int = 2
    max_rollout_decisions: int = 48
    lanes: int = 4
    batch_size: int = 4
    experiment_salt: str = "PIMC-v2"
    gamma: float = GAMMA
    stream_lanes: bool = True
    greedy: bool = False

    def __post_init__(self):
        if not 0 < self.gamma <= 1:
            raise ValueError("PIMC gamma must be in (0, 1]")
        if not 0 <= self.switch_se < float("inf"):
            raise ValueError("Switch SE must be finite and nonnegative")


@dataclass(frozen=True, kw_only=True)
class StageBudget(Budget):
    """Keep the original budget and close-result extension for the final boss."""

    nonfinal_schedule: tuple

    def at_stage(self, stage):
        if stage not in BOSS_STAGES:
            raise ValueError(f"Unknown PIMC boss stage {stage!r}")
        if stage == "act3_boss2":
            return self
        return replace(self, halving_schedule=self.nonfinal_schedule, close_gap=0.)


@dataclass(frozen=True, kw_only=True)
class EarlyStopBudget(Budget):
    """Optionally keep the policy move after small paired gains outside the final boss."""

    nonfinal_stop_gain: float

    def __post_init__(self):
        super().__post_init__()
        if not (isfinite(self.nonfinal_stop_gain)
                and 0 <= self.nonfinal_stop_gain < max(SWITCH_NOISE_FLOOR, self.min_switch_gain)):
            raise ValueError("The early stopping gain must be nonnegative and below the switch threshold")

    def at_stage(self, stage):
        if stage not in BOSS_STAGES:
            raise ValueError(f"Unknown PIMC boss stage {stage!r}")
        if stage != "act3_boss2":
            return self
        # Strip only the optional rule, retaining the salt, horizons and close-result extension.
        options = asdict(self)
        del options["nonfinal_stop_gain"]
        return Budget(**options)


def checkpoint_gamma(checkpoint, schema):
    if schema < 13:
        return LEGACY_GAMMA
    if checkpoint.parent == ARTIFACTS / "public-ppo-schema13-v114-main/train":
        version = checkpoint.stem.removeprefix("v")
        if version.isdecimal() and int(version) < 11801:
            return LEGACY_GAMMA
    return GAMMA


def inference_batch_size(schema, workers, stream_lanes, requested=None):
    """A single S13 worker can run native inference directly inside each search lane."""
    if requested is not None:
        return requested
    return 1 if schema == 13 and workers == 1 and stream_lanes else Budget.batch_size


def eligible(game, probabilities, budget):
    act, _, room, *_ = game.progress()
    if game.phase != "combat_play" or act not in budget.acts or room not in budget.rooms or len(probabilities) < 2:
        return False
    p1, p2 = sorted(probabilities, reverse=True)[:2]
    return (p1 < budget.boss_p1_threshold if room == "Boss" else
            p1 - p2 < budget.elite_margin_threshold if room == "Elite" else True)


def boss_stage(act, room, episode):
    if act == 3 and room == "Boss":
        return "act3_boss2" if episode.act3_boss1_paid else "act3_boss1"
    return "other"


class RootBudget:
    def __init__(self, budget):
        self.budget = budget
        self.attempts = Counter()
        self.spent = Counter()
        self.by_stage = {stage: dict.fromkeys(STAGE_COUNTS, 0) for stage in BOSS_STAGES}
        reserve = budget.reserve_act3_bosses if 3 in budget.acts and "Boss" in budget.rooms else 0
        first = min(reserve, budget.max_roots_per_seed)
        self.reserved = dict(act3_boss1=first, act3_boss2=min(reserve, budget.max_roots_per_seed - first))

    def consider(self, stage, fight, round_number):
        self.by_stage[stage]["eligible"] += 1
        if stage != "other" and self.budget.boss_per_round:
            return self._allows(stage, (*fight, round_number), 1)
        return self._allows(stage, fight, self.budget.max_roots_per_fight)

    def _allows(self, stage, key, limit):
        protected = sum(max(0, slots - self.spent[boss]) for boss, slots in self.reserved.items()
                        if boss != stage and (stage != "act3_boss2" or boss != "act3_boss1"))
        if self.attempts[key] < limit and sum(self.spent.values()) < self.budget.max_roots_per_seed - protected:
            return key
        self.by_stage[stage]["budget_blocked"] += 1
        return None

    def charge(self, stage, key):
        self.attempts[key] += 1
        self.spent[stage] += 1


def paired_boss_summary(pairs):
    stages = {stage: dict.fromkeys(STAGE_COUNTS, 0) for stage in BOSS_STAGES}
    for pair in pairs:
        for stage, counts in pair["boss_stages"].items():
            for name, value in counts.items():
                stages[stage][name] += value
    outcomes = {}
    for name in ("act3_boss1_clear", "win"):
        counts = Counter((pair["baseline"][name], pair["pimc"][name]) for pair in pairs)
        outcomes[name] = dict(both=counts[True, True], baseline_only=counts[True, False],
                              pimc_only=counts[False, True], neither=counts[False, False])
    return stages, outcomes


def sequential_halving(candidates, budget, digest, evaluate, *, baseline, act3_boss=False):
    schedule = budget.halving_schedule
    survivors = list(candidates[:schedule[0][0]])
    if baseline not in survivors:
        survivors[-1] = baseline
    scores, rounds = {}, []
    world_index = 0

    def sample(contenders, indices, extra_turns=0):
        actions = list(dict.fromkeys([*contenders, baseline]))
        worlds = [world_seed(budget.experiment_salt, digest, index) for index in indices]
        jobs = [(action, world) for world in worlds for action in actions]
        returns = {action: [] for action in actions}
        for (action, _), value in zip(jobs, evaluate(jobs, extra_turns), strict=True):
            returns[action].append(value)
        deltas = {action: [value - reference for value, reference in zip(values, returns[baseline], strict=True)]
                  for action, values in returns.items() if action != baseline}
        rounds.append(dict(candidates=actions, world_indices=list(indices), extra_turns=extra_turns,
                           paired_deltas=deltas))
        return returns

    if len(survivors) == 1:
        return baseline, {}, rounds, dict(reason="baseline_best")
    stop_gain = budget.nonfinal_stop_gain if isinstance(budget, EarlyStopBudget) else None
    stopped = False
    for stage, (_, worlds) in enumerate(schedule):
        indices = range(world_index, world_index + worlds)
        for action, values in sample(survivors, indices).items():
            scores.setdefault(action, []).extend(values)
        world_index += worlds
        ranked = sorted(survivors, key=lambda action: mean(scores[action]), reverse=True)
        if stop_gain is not None and world_index >= 2:
            # Compare each remaining move to the policy on every shared world, including
            # previous rounds. A single promising outcome keeps the ordinary search alive.
            stopped = all(isfinite(delta := value - ref) and delta <= stop_gain
                          for action in survivors if action != baseline
                          for value, ref in zip(scores[action], scores[baseline], strict=True))
            if stopped:
                break
        if stage + 1 < len(schedule):
            keep = min(max(2, (len(ranked) + 1) // 2), schedule[stage + 1][0])
            survivors = ranked[:keep]
    finalists = ranked[:2]
    gap = mean(scores[finalists[0]]) - mean(scores[finalists[1]])
    if stopped and stage + 1 == len(schedule):
        # Report an early stop only if it actually skipped a round.
        stopped = gap < budget.close_gap and bool(budget.extra_worlds or (act3_boss and budget.boss_extra_turns))
    if not stopped and gap < budget.close_gap:
        extra_turns = budget.boss_extra_turns if act3_boss else 0
        if budget.extra_worlds or extra_turns:
            extra_indices = range(world_index, world_index + budget.extra_worlds) if budget.extra_worlds else indices
            for action, values in sample(finalists, extra_indices, extra_turns).items():
                # Compare finalists on the same horizons as the baseline.
                scores[action] = values if extra_turns else scores[action] + values
    challenger = max((action for action in finalists if action != baseline), key=lambda action: mean(scores[action]))
    differences = [value - reference for value, reference in zip(scores[challenger], scores[baseline], strict=True)]
    gain = mean(differences)
    threshold = max(SWITCH_NOISE_FLOOR, budget.min_switch_gain)
    switch = gain >= threshold
    detail = {}
    if budget.switch_se:
        # A conservative heuristic, not a confidence interval. The challenger
        # was selected using these worlds. Only compare matching horizons.
        se = stdev(differences) / len(differences)**0.5 if len(differences) > 1 else None
        switch = se is not None and gain - budget.switch_se * se >= threshold
        detail = dict(paired_se=se, paired_worlds=len(differences))
    reason = "switch" if switch else "insufficient_gain" if gain > 0 else "baseline_best"
    if stopped:
        switch = False
        reason = "early_baseline"
        detail["paired_worlds"] = world_index
    return (challenger if switch else baseline, {action: mean(values) for action, values in scores.items()}, rounds,
            dict(challenger=challenger, paired_mean_gain=gain, finalist_gap=gap, reason=reason, **detail))


class Profile:
    def __init__(self):
        self.samples = defaultdict(list)

    def add(self, name, started):
        self.samples[name].append((perf_counter() - started) * 1000)

    def host(self, fields, started):
        if fields is None:
            return
        for key, value in fields.items():
            self.samples[key].append(value)
        engine = fields.get("engine_ms", fields.get("restore_ms", 0) + fields.get("world_ms", 0))
        self.samples["json_ipc_ms"].append(max(0.0, (perf_counter() - started) * 1000 - engine))

    def summary(self):
        result = {}
        for name, samples in sorted(self.samples.items()):
            ordered = sorted(samples)
            high = (95 * len(ordered) + 99) // 100 - 1
            result[name] = dict(count=len(ordered), p50=mean(ordered[(len(ordered) - 1) // 2:len(ordered) // 2 + 1]),
                                p95=ordered[high], mean=mean(ordered))
        return result


class Inference:
    """Share read-only weights. Native workspaces are local to the calling thread."""

    def __init__(self, weights, batch_size, profile):
        from importlib import import_module
        actor = import_module(f"schema{int(weights['schema'])}_native")
        self.dll = actor.library()
        self.forward = partial(actor.infer_native, self.dll, weights, with_value=True, all_values=True, borrow=True)
        self.batch_size = min(batch_size, self.dll.max_batch)
        self.profile = profile

    def run(self, rows, *, profile=True):
        result = []
        for start in range(0, len(rows), self.batch_size):
            batch = rows[start:start + self.batch_size]
            started = perf_counter()
            logits, combat, macro = self.forward(batch)
            if profile:
                self.profile.add("dll_ms", started)
                self.profile.samples["batch_size"].append(len(batch))
            result.extend((logits[i, :len(row[1])].copy(), float(combat[i]), float(macro[i]))
                          for i, row in enumerate(batch))
        return result


def actions_signature(actions):
    return [(action.kind, action.args) for action in actions]


class PairedPrefix(list):
    """Keep predictions for one frozen-policy pair, never between seeds or retries."""

    def __init__(self):
        super().__init__()
        self.predictions = {}

    @staticmethod
    def combat_key(game, actions):
        from rollout import snapshot_memory

        # Preserve dict order and FP bits. Version 2 does not encode Python
        # object identity. The public session fingerprint is checked separately.
        inputs = game._state, actions_signature(actions), snapshot_memory(game)
        return hashlib.sha256(marshal.dumps(inputs, 2)).digest()

    @staticmethod
    def menu_key(row):
        # Menus can include map RPCs, previous choices and extra filters.
        # Run their normal encoder and match the actual wire bytes.
        return hashlib.sha256(marshal.dumps((row[0], row[1], row[2].tobytes()), 2)).digest()


def combat_ticket(game, legal):
    from rollout import numeric

    ticket = object()
    keys = getattr(game._game, "_pile_keys", None)
    game._public_input = numeric.public_board(game._state, pile_key=keys.key if keys else None)
    game._pending = ticket, legal
    return ticket


@dataclass
class Root:
    observation: dict
    public: dict
    actions: list
    row: tuple
    memory: dict
    episode: object
    path: Path | None
    prefix: list
    digest: str
    save_json: str | None = None

    @property
    def stage(self):
        context = self.observation.get("context") or {}
        return boss_stage(context.get("act"), context.get("room_type"), self.episode)

    @classmethod
    def capture(cls, game, row, episode, path, prefix):
        from rollout import snapshot_memory
        memory = deepcopy(snapshot_memory(game))
        actions = game._pending[1]
        digest = hashlib.sha256(canonical([game._public_input, actions_signature(actions), memory])).hexdigest()
        return cls(game._state, game._public_input, actions, row, memory, episode, path, prefix, digest)


def same_memory(actual, expected):
    # Fast match for two plain, ordered exports. The normal canonical comparison
    # still handles reordered mappings or list/tuple changes after JSON export.
    try:
        if marshal.dumps(actual, 2) == marshal.dumps(expected, 2):
            return True
    except (TypeError, ValueError):
        pass
    return canonical(actual) == canonical(expected)


def install(game, observation, memory, *, fingerprint=None):
    from rollout import MacroMemory, PublicHistory, native
    session = game._game
    session._install_observation(observation, fingerprint or native.digest(observation))
    game._state, game._pending = observation, None
    # PublicHistory already copies each restored entry.
    game.observed_history = PublicHistory(memory["history"])
    game.macro = MacroMemory(observation)
    game.macro.restore(deepcopy(memory["macro"]))
    game.selected, game.cursor = list(memory["selected"]), memory["cursor"]
    game.previous_choice = memory["previous"]


class Lane:
    def __init__(self, game, profile, *, test_probe_rng=False):
        self.game, self.profile = game, profile
        self.cached_root = None
        self.cached_observation = None
        self.bodies = None
        if os.getenv("PUBLIC_PIMC_BODY_CACHE") == "1" and os.getenv("PUBLIC_MODEL_SCHEMA") == "13":
            from pimc_bodies import combat_cache
            self.bodies = combat_cache()
        self.test_probe_rng = test_probe_rng
        self.rules = set()
        self.beam_blocker = None
        self.test_rng = None
        self.collect_rules = False
        self.rpc = self.game._game._request
        self.read = self.game._game._read
        self.game._game._request = self.request
        self.game._game._read = self.read_response

    def request(self, command):
        if command["cmd"] == "action":
            command = dict(command, _pimc=self.collect_rules)
        started = perf_counter()
        result = self.rpc(command)
        self.profile.host(self.host_fields, started)
        return result

    def read_response(self):
        # Remove host telemetry before NativeSession fingerprints the response.
        # Actions must only depend on the public observation, never host timings.
        result = self.read()
        self.host_fields = result.pop("_pimc_profile", None)
        self.rules = {(edge["card_index"], edge.get("target_index")) for edge in result.pop("_pimc_rules", [])}
        self.beam_blocker = result.pop("_pimc_beam_blocker", None)
        if "_pimc_test_rng" in result:
            self.test_rng = result.pop("_pimc_test_rng")
        return result

    def restore(self, root, seed, *, beam=False):
        from rollout import legal_view, snapshot_memory
        self.collect_rules = beam
        command = dict(cmd="pimc_v2_restore", root_id=root.digest, world_seed=seed, beam=beam)
        if root is not self.cached_root:
            if self.bodies is not None:
                self.bodies.clear()
            source = (dict(save_json=root.save_json) if getattr(root, "save_json", None) is not None
                      else dict(path=str(root.path)))
            command["root"] = dict(source, observation=root.observation, prefix=root.prefix, act_list="seeded")
        elif not beam:
            command["compact"] = True
        if self.test_probe_rng:
            command["test_probe_rng"] = True
        observation = self.request(command)
        game, session = self.game, self.game._game
        if observation.get("type") == "pimc_restored":
            # Only the owning host may acknowledge an identical verified root.
            if not command.get("compact") or observation.get("root_id") != root.digest:
                raise ValueError("Unexpected PIMC restore acknowledgement")
            observation, fingerprint = self.cached_observation
        else:
            fingerprint = session._response_digest
        install(game, observation, root.memory, fingerprint=fingerprint)
        session.history, session.sampled = [], True
        ordered = legal_view(session, observation, game.selected, game.cursor)
        if (observation != root.observation or actions_signature(ordered) != actions_signature(root.actions)
                or not same_memory(snapshot_memory(game), root.memory)):
            raise ValueError("PIMC restore did not reproduce the public root, ordered actions and memory")
        self.cached_root = root
        self.cached_observation = observation, fingerprint
        game._public_input = root.public
        ticket = object()
        game._pending = ticket, ordered
        return ticket

    def features(self):
        started = perf_counter()
        if self.bodies is None:
            result = self.game.features(include_teacher=False)
        else:
            result = self.game.features(include_teacher=False, combat_cache=self.bodies)
        self.profile.add("features_ms", started)
        return result

    def rollout(self, root, candidate, seed, budget, trace=None, *, prefixes=None):
        from pipeline_state import REWARD_WEIGHTS, STEP_LIMIT_PENALTY
        from ppo_actor import MAX_EPISODE, combat_active
        from rollout import legal_view, numeric

        game = self.game
        episode = copy(root.episode)
        episode.floors = root.episode.floors.copy()
        episode.bosses = root.episode.bosses.copy()
        ticket = self.restore(root, seed)
        first_round = game._state["round"]
        stop_round = first_round + budget.rollout_turns
        final_boss = root.stage == "act3_boss2"
        total, discount = 0.0, 1.0
        resolving_final_boss = False
        is_combat = True
        for depth in count(1):
            game.step(ticket, candidate)
            episode.steps += 1
            event = episode.observe(game, was_in_combat=is_combat)
            terminal = game.phase == "game_over"
            step_limit = not terminal and episode.steps >= MAX_EPISODE
            reward = sum(weight * count for weight, count in zip(REWARD_WEIGHTS, event, strict=True))
            if step_limit:
                reward += STEP_LIMIT_PENALTY
            total += discount * reward
            discount *= budget.gamma
            if trace is not None:
                trace.append((candidate, numeric.public_board(game._state)))
            if terminal or step_limit:
                return total
            is_combat = combat_active(game)
            context = game._state.get("context") or {}
            # The host can offer a card reward before reporting A10 victory.
            # A reward in this boss room also identifies the clear in Schema 11.
            if final_boss and not is_combat:
                resolving_final_boss |= bool(context.get("schema12_final_boss_cleared")) or (
                    game.phase == "card_reward" and context.get("room_type") == "Boss")
            round_number = (game._state.get("combat_state") or game._state).get("round", 0)
            leaf = not resolving_final_boss and (
                not is_combat or depth >= budget.max_rollout_decisions or round_number >= stop_round
            )
            # Share only the greedy choice along an identical public prefix.
            # Each sampled world still executes every command on its own host.
            if leaf or game.phase != "combat_play":
                prefixes = None
            if prefixes is not None:
                key = candidate, game._game._observation_digest()
                hit = prefixes.get(key)
                if hit is not None:
                    candidate, prefixes = hit
                    ticket = combat_ticket(game, legal_view(game._game, game._state, game.selected, game.cursor))
                    self.profile.samples["cached_prefix_moves"].append(1)
                    continue
            if (not leaf and is_combat and game.phase == "combat_play"
                    and not any(card["can_play"] for card in game._state["hand"])):
                # Potions can still be legal even if the whole hand is disabled.
                legal = legal_view(game._game, game._state, game.selected, game.cursor)
                if len(legal) == 1:
                    candidate = 0
                    if prefixes is not None:
                        _, prefixes = prefixes.setdefault(key, (0, {}))
                    ticket = combat_ticket(game, legal)
                    self.profile.samples["forced_moves"].append(1)
                    continue
            ticket, row = self.features()
            # Forced moves need no policy evaluation. Leaves still need their value.
            if is_combat and not leaf and len(row[1]) == 1:
                candidate = 0
            else:
                logits, combat, macro = yield row
                if leaf:
                    return total + discount * (combat if is_combat else macro)
                candidate = int(logits.argmax())
            if prefixes is not None:
                _, prefixes = prefixes.setdefault(key, (candidate, {}))


def resume(generator, response):
    try:
        return False, generator.send(response)
    except StopIteration as finished:
        return True, finished.value


def drive(lanes, jobs, inference, executor, make_rollout, *, stream=True):
    """Advance the ready simulator lanes and drain their encoded rows in batches."""
    if stream:
        if getattr(inference, "batch_size", None) == 1:
            return drive_unbatched(lanes, jobs, inference, executor, make_rollout)
        return drive_ready(lanes, jobs, inference, executor, make_rollout)
    scores = []
    for start in range(0, len(jobs), len(lanes)):
        live = {}
        for index, (lane, job) in enumerate(zip(lanes, jobs[start:start + len(lanes)]), start):
            path = make_rollout(lane, *job)
            live[index] = path, executor.submit(resume, path, None)
        completed = {}
        while live:
            ready, rows = [], []
            wait([response for _, response in live.values()])
            for index, (path, response) in live.items():
                done, value = response.result()
                if done:
                    completed[index] = value
                else:
                    ready.append((index, path))
                    rows.append(value)
            live = {index: (path, executor.submit(resume, path, result))
                    for (index, path), result in zip(ready, inference.run(rows), strict=True)}
        scores.extend(completed[index] for index in sorted(completed))
    return scores


def drive_unbatched(lanes, jobs, inference, executor, make_rollout):
    """For single-row inference, keep the rollout on its host thread between steps."""
    pending = count(len(lanes))
    scores = [None] * len(jobs)
    stopping = Event()

    def run(lane, index):
        while index < len(jobs) and not stopping.is_set():
            path = make_rollout(lane, *jobs[index])
            response = None
            while not stopping.is_set():
                done, value = resume(path, response)
                if done:
                    scores[index] = value
                    index = next(pending)
                    break
                response, = inference.run([value])

    live = []
    try:
        for index, lane in enumerate(lanes[:len(jobs)]):
            live.append(executor.submit(run, lane, index))
        for future in as_completed(live):
            future.result()
    finally:
        stopping.set()
        wait(live)
    return scores


def drive_ready(lanes, jobs, inference, executor, make_rollout):
    """Keep one task per host in flight and return scores in world/action order."""
    pending = iter(enumerate(jobs))
    scores = [None] * len(jobs)
    live = {}
    completed = SimpleQueue()

    def submit(task, response):
        future = executor.submit(resume, task[2], response)
        live[future] = task
        future.add_done_callback(completed.put)

    def start(lane):
        job = next(pending, None)
        if job is not None:
            index, (candidate, seed) = job
            path = make_rollout(lane, candidate, seed)
            submit((index, lane, path), None)

    try:
        for lane in lanes:
            start(lane)
        while live:
            future = completed.get()
            ready, rows = [], []
            while True:
                index, lane, path = live.pop(future)
                finished, value = future.result()
                if finished:
                    scores[index] = value
                    start(lane)
                else:
                    ready.append((index, lane, path))
                    rows.append(value)
                try:
                    future = completed.get_nowait()
                except Empty:
                    break
            if ready:
                for task, result in zip(ready, inference.run(rows), strict=True):
                    submit(task, result)
    finally:
        # A failed RPC invalidates the search. No host may still be stepping
        # when Worker closes/recycles its lanes or retries the pair.
        if live:
            wait(live)
    return scores


@dataclass
class BeamNode:
    observation: dict
    public: dict
    memory: dict
    actions: list
    ranked: list
    rules: set[tuple[int, int | None]]
    commands: tuple = ()
    proof: tuple = ()
    root_action: int | None = None


def card_variant(card):
    return {key: value for key, value in card.items() if key != "index"}


def rule_transition(root_digest, remaining, node, action):
    """Canonical bytes preserve the certified play order and exact rule state."""
    index = action.args["card_index"]
    hand = node.observation["hand"]
    card = next(card for card in hand if card["index"] == index)
    proof = (*node.proof, (card_variant(card), action.args.get("target_index")))
    # Omitting the played instance's positional index is safe only when the
    # remaining ordered hand and the certified played variant are equal.
    # Retain all other raw fields, including counters and inactive powers.
    state = dict(node.observation, hand=[card_variant(card) for card in hand if card["index"] != index])
    return (root_digest, remaining, canonical([state, proof])), proof


def beam_search(root, probabilities, root_value, budget, lanes, inference, executor, profile, report=None):
    from numeric import candidate, public_board
    from ppo_actor import MAX_EPISODE
    from rollout import snapshot_memory

    rank = sorted(range(len(root.actions)), key=lambda index: -probabilities[index])
    if not budget.beam_depth or not budget.beam_node_cap:
        if report is not None:
            report.update(root_edges=0, expanded_edges=0, blocker="beam disabled by budget")
        return rank
    depth_limit = min(budget.beam_depth, MAX_EPISODE - root.episode.steps - 1)
    if depth_limit < 1:
        if report is not None:
            report.update(root_edges=0, expanded_edges=0, blocker="episode step limit")
        return rank
    # Certified edges neither inspect the sampled order nor advance any RNG.
    seed = world_seed(budget.experiment_salt, root.digest, -1)
    lanes[0].restore(root, seed, beam=True)
    root_rules = lanes[0].rules
    blocker = lanes[0].beam_blocker
    root_edges = sum(action.kind == "play_card" and
                     (action.args["card_index"], action.args.get("target_index")) in root_rules
                     for action in root.actions)
    if not root_edges and blocker is None:
        blocker = "no certified edge matches a legal action"
    if report is not None:
        report.update(root_edges=root_edges, expanded_edges=0, blocker=blocker)
    if root_edges == 0:
        return rank
    frontier = [BeamNode(root.observation, root.public, root.memory, root.actions, rank, root_rules)]
    best, transitions = {}, {}
    expanded = 0
    for depth in range(depth_limit):
        branches = []
        needed = {}
        for node in frontier:
            for index in node.ranked:
                action = node.actions[index]
                if (action.kind != "play_card" or
                        (action.args["card_index"], action.args.get("target_index")) not in node.rules):
                    continue
                first = index if node.root_action is None else node.root_action
                key, proof = rule_transition(root.digest, depth_limit - depth - 1, node, action)
                commands = (*node.commands, action.command())
                branches.append((node, action, first, key, proof, commands))
                if key not in transitions:
                    needed.setdefault(key, commands)
                expanded += 1
                if expanded >= budget.beam_node_cap:
                    break
            if expanded >= budget.beam_node_cap:
                break
        if not branches:
            break
        profile.samples["beam_cache_hits"].append(len(branches) - len(needed))

        def transition(lane, commands):
            lane.restore(root, seed, beam=True)
            for command in commands:
                observation = lane.request(command)
            if (observation.get("decision") != "combat_play" or
                    observation.get("round") != root.observation["round"]):
                raise RuntimeError("Certified PIMC transition crossed an in-turn boundary")
            return observation, lane.rules

        missing = list(needed.items())
        for start in range(0, len(missing), len(lanes)):
            pending = {key: executor.submit(transition, lane, commands)
                       for lane, (key, commands) in zip(lanes, missing[start:start + len(lanes)])}
            wait(pending.values())
            transitions.update((key, future.result()) for key, future in pending.items())

        children, rows = [], []
        lane = lanes[0]
        game = lane.game
        for parent, action, first, key, proof, commands in branches:
            observation, rules = transitions[key]
            started = perf_counter()
            install(game, observation, parent.memory)
            game.previous_choice = json.loads(candidate(parent.public, action))
            game.observed_history.observe(parent.public, action.command())
            game.macro.observe(parent.public, action, observation)
            _, row = lane.features()
            profile.add("beam_row_ms", started)
            rows.append(row)
            children.append(BeamNode(observation, public_board(observation), snapshot_memory(game),
                                     game._pending[1], [], rules, commands, proof, first))
        ranked_nodes = []
        for node, (logits, value, _) in zip(children, inference.run(rows), strict=True):
            score = budget.gamma ** (depth + 1) * value
            best[node.root_action] = max(score, best.get(node.root_action, -float("inf")))
            node.ranked = sorted(range(len(node.actions)), key=lambda index: -logits[index])
            ranked_nodes.append((score, node))
        ranked_nodes.sort(key=lambda pair: pair[0], reverse=True)
        frontier = [node for _, node in ranked_nodes[:budget.beam_width]]
        if expanded >= budget.beam_node_cap:
            break
    if report is not None:
        report["expanded_edges"] = expanded
    return sorted(rank, key=lambda index: best.get(index, root_value), reverse=True)


def search(root, probabilities, root_value, budget, lanes, inference, executor, profile, traces=None,
           *, baseline, beam_report=None):
    started = perf_counter()
    if isinstance(budget, (StageBudget, EarlyStopBudget)):
        budget = budget.at_stage(root.stage)
    loaded = set()
    if isinstance(lanes, ProcessLanes):
        validate_process_lanes(budget, len(lanes.processes))
    ranked = beam_search(root, probabilities, root_value, budget, lanes, inference, executor, profile, beam_report)
    prefixes = {} if budget.stream_lanes else None

    def evaluate(jobs, extra_turns):
        horizon = replace(budget, rollout_turns=budget.rollout_turns + extra_turns) if extra_turns else budget
        if isinstance(lanes, ProcessLanes):
            return lanes.evaluate(root, jobs, horizon, profile, prefixes, loaded, traces)

        def rollout(lane, candidate, seed):
            trace = None if traces is None else traces.setdefault((candidate, seed), [])
            return lane.rollout(root, candidate, seed, horizon, trace, prefixes=prefixes)

        return drive(lanes, jobs, inference, executor, rollout, stream=budget.stream_lanes)

    result = sequential_halving(ranked, budget, root.digest, evaluate, baseline=baseline,
                                act3_boss=root.stage != "other")
    profile.add("search_ms", started)
    return result


class Worker:
    def __init__(self, checkpoint, budget, directory, priority, *, lane_processes=1):
        from ppo_actor import evaluation_weights
        validate_process_lanes(budget, lane_processes)
        self.checkpoint = checkpoint
        self.lane_processes = lane_processes
        self.process_group = None
        self.profile = Profile()
        from prior_withdrawal import bind
        weights = evaluation_weights(checkpoint, "ema")
        self.bound_prior = bind(weights)
        self.inference = Inference(weights, budget.batch_size, self.profile)
        self.budget, self.directory, self.priority = budget, directory, priority
        self.serial = count(1)
        self.executor = ThreadPoolExecutor(max_workers=budget.lanes)
        self.lanes = []
        self.warming = []
        self.game = None

    def game_open(self):
        from rollout import Rollout
        game = Rollout(self.directory / str(next(self.serial)), act_list="seeded")
        game.bound_prior = self.bound_prior
        if self.priority == "below_normal" and os.name == "nt":
            import ctypes
            get_priority = ctypes.WinDLL("kernel32", use_last_error=True).GetPriorityClass
            get_priority.argtypes = [ctypes.c_void_p]
            get_priority.restype = ctypes.c_uint32
            if get_priority(int(game._game.process._handle)) != 0x4000:
                game.close()
                raise RuntimeError("The evaluation host did not inherit BelowNormal priority")
        return game

    def warm_lane(self):
        # Exercise the actual load-save, replay and world-sampling paths on a
        # deterministic probe before any measured root arrives.
        started = perf_counter()
        game = self.game_open()
        lane = Lane(game, Profile())
        try:
            game.reset("PIMC-V2-WARMUP")
            for _ in range(10):
                if game.phase == "map_select":
                    break
                game.step(game.features(include_teacher=False)[0], 0)
            if game.phase != "map_select":
                raise RuntimeError("The lane warmup did not reach the starting map")
            path = game._game.folder / "warmup.json"
            result = game._game._request(dict(cmd="pimc_v2_checkpoint", path=str(path)))
            if not result.get("success"):
                raise RuntimeError("The lane warmup could not save the starting map")
            prefix_start = len(game._game.history)
            game.step(game.features(include_teacher=False)[0], 0)
            if game.phase != "combat_play":
                raise RuntimeError("The lane warmup did not enter the starting combat")
            _, row = lane.features()
            root = Root.capture(game, row, None, path, game._game.history[prefix_start:])
            game.step(lane.restore(root, seed=0), 0)
        except BaseException:
            game.close()
            raise
        lane.cached_root = None
        lane.profile = self.profile
        return lane, (perf_counter() - started) * 1000

    def start_lanes(self):
        if self.lane_processes > 1:
            if self.process_group is None:
                work = self.directory / f"lanes-{next(self.serial)}"
                self.process_group = self.executor.submit(
                    ProcessLanes, self.checkpoint, self.budget, work, self.priority, self.lane_processes)
            return
        if not self.lanes and not self.warming:
            self.warming = [self.executor.submit(self.warm_lane) for _ in range(self.budget.lanes)]

    def search_lanes(self):
        if self.lane_processes > 1:
            self.start_lanes()
            started = perf_counter()
            lanes = self.process_group.result()
            if lanes.warmup_ms:
                self.profile.add("lane_wait_ms", started)
                self.profile.samples["lane_warmup_ms"].extend(lanes.warmup_ms)
                lanes.warmup_ms.clear()
            return lanes
        if not self.lanes:
            self.start_lanes()
            started = perf_counter()
            wait(self.warming)
            self.profile.add("lane_wait_ms", started)
            futures, self.warming = self.warming, []
            try:
                for future in futures:
                    if future.exception() is None:
                        lane, elapsed = future.result()
                        self.lanes.append(lane)
                        self.profile.samples["lane_warmup_ms"].append(elapsed)
                for future in futures:
                    future.result()
            except BaseException:
                self.close_lanes()
                raise
        return self.lanes

    def close_lanes(self):
        if self.process_group is not None:
            group, self.process_group = self.process_group, None
            if not group.cancelled() and group.exception() is None:
                group.result().close()
        wait(self.warming)
        for future in self.warming:
            if future.exception() is None:
                self.lanes.append(future.result()[0])
        self.warming.clear()
        for lane in self.lanes:
            lane.game.close()
        self.lanes.clear()

    def close(self):
        self.executor.shutdown()
        self.close_lanes()
        if self.game is not None:
            self.game.close()

    def policy_step(self, game, step, record, match):
        """Replay a prediction only while the independently played prefixes still match."""
        from rollout import legal_view

        cached = match.predictions.get(step) if isinstance(match, PairedPrefix) else None
        combat = game.phase == "combat_play"
        if cached is not None and combat:
            legal = legal_view(game._game, game._state, game.selected, game.cursor)
            if cached[0] == PairedPrefix.combat_key(game, legal):
                self.profile.samples["paired_combat_hits"].append(1)
                return combat_ticket(game, legal), None, cached[1]
        ticket, row = game.features(include_teacher=False)
        if cached is not None and not combat and cached[0] == PairedPrefix.menu_key(row):
            self.profile.samples["paired_menu_hits"].append(1)
            return ticket, row, cached[1]
        prediction = self.inference.run([row], profile=False)[0]
        if isinstance(record, PairedPrefix):
            key = record.combat_key(game, game._pending[1]) if combat else record.menu_key(row)
            record.predictions[step] = key, prediction
        return ticket, row, prediction

    def episode(self, index, *, record=None, match=None, collection_seed=None, on_root=None, fight_probe=None,
                collect_only=False, probe_first=False, policy_replay=False):
        import numpy as np
        from ppo_actor import MAX_EPISODE, Episode, combat_active, distribution
        from rollout import native

        budget = self.budget
        game = self.game
        if probe_first and (record is None or policy_replay or match is not None or on_root is not None):
            raise ValueError("Search-first needs a separate prefix")
        if policy_replay and (not match or record is not None or on_root is not None):
            raise ValueError("Policy replay needs a nonempty prefix ending on the switch")
        search_episode = probe_first or (match is not None and not policy_replay) or on_root is not None
        if (collection_seed is None) != (on_root is None):
            raise ValueError("Offline collection requires a seed and root sink together")
        if collect_only and (on_root is None or match is not None or record is not None):
            raise ValueError("Collect-only mode requires a separate offline episode")
        seed = collection_seed or f"TIME1129_EVAL_{index:07d}"
        entropy = ([21129, 2, index] if collection_seed is None
                   else world_seed("offline-episode-policy", collection_seed, index))
        episode = Episode(seed, np.random.default_rng(np.random.SeedSequence(entropy)))
        game.reset(seed)
        episode.observe(game)
        limits = RootBudget(budget)
        skipped, roots = Counter(), []
        checkpoint = self.directory / "pre-room.json"
        # Offline sinks keep their file reference. Ordinary searches can use
        # the private serialized save without including it in policy inputs.
        inline = on_root is None and getattr(game._game, "inline_save", False) is True
        save_json = None
        prefix_start, switched = None, False
        for _ in range(MAX_EPISODE):
            ticket, row, (logits, combat, macro) = self.policy_step(
                game, episode.steps, record, None if switched else match)
            probabilities = distribution(logits)
            baseline = int(logits.argmax() if budget.greedy else episode.rng.choice(len(probabilities), p=probabilities))
            if record is not None or (match is not None and not switched):
                entry = game._game._observation_digest(), baseline
                if record is not None:
                    record.append(entry)
                if match is not None:
                    check_pair_prefix(seed, episode.steps, entry, match)
            choice = baseline
            act, floor, room, *_ = game.progress()
            in_target = fight_probe.enter(game) if fight_probe is not None else True
            if search_episode:
                if game.phase == "map_select":
                    prefix_start = None
                    # The prior act's last map node may enter the next act
                    # directly. Saving these maps also supports that room.
                    if (sum(limits.spent.values()) < budget.max_roots_per_seed and
                            (act in budget.acts or act + 1 in budget.acts)):
                        source = dict(inline_save=True) if inline else dict(path=str(checkpoint))
                        result = game._game._request(dict(cmd="pimc_v2_checkpoint", **source))
                        if result.get("success"):
                            if inline:
                                from rollout import inline_save_text
                                save_json = inline_save_text(result)
                            prefix_start = len(game._game.history)
                        else:
                            skipped["save_unavailable"] += 1
                if in_target and eligible(game, probabilities, budget):
                    fight = act, floor, room
                    stage = boss_stage(act, room, episode)
                    round_number = game._state["round"]
                    key = limits.consider(stage, fight, round_number)
                    support = game._state.get("act1_search_support", {})
                    if key is None:
                        pass  # The eligible decision was counted as budget-blocked.
                    elif prefix_start is None:
                        skipped["no_map_checkpoint"] += 1
                    elif support.get("draw_knowledge_risks"):
                        skipped["remembered_draw_order"] += 1
                    else:
                        limits.charge(stage, key)
                        if row is None:
                            ticket, row = game.features(include_teacher=False)
                        public_draw_count(game._public_input)
                        root = Root.capture(game, row, episode, checkpoint, game._game.history[prefix_start:])
                        if inline:
                            root = replace(root, path=None, save_json=save_json)
                        beam = {}
                        try:
                            if collect_only:
                                # Keep the original policy trajectory for every search variant.
                                scores, rounds, gate = {}, [], {"reason": "collect_only"}
                            else:
                                choice, scores, rounds, gate = search(
                                    root, probabilities, combat, budget, self.search_lanes(), self.inference,
                                    self.executor, self.profile, baseline=baseline, beam_report=beam)
                        except (native.NativeError, TimeoutError, json.JSONDecodeError) as error:
                            skipped[f"clone:{error}"] += 1
                            self.close_lanes()
                        else:
                            if not collect_only:
                                limits.by_stage[stage]["searched"] += 1
                            evidence = dict(step=episode.steps, digest=root.digest, fight=fight, baseline=baseline,
                                            round=round_number, boss_stage=stage, choice=choice, scores=scores,
                                            rounds=rounds, switch_gate=gate, beam=beam)
                            roots.append(evidence)
                            if on_root is not None:
                                on_root(root, evidence, probabilities, combat, macro)
            switched |= choice != baseline
            if probe_first and switched:
                # The last recorded sample is the policy's choice at the first intervention.
                record = None
            if policy_replay and match is not None and episode.steps + 1 == len(match):
                # Reuse nothing past this decision, even if a later state looks similar.
                match = None
            was_in_combat = combat_active(game)
            if fight_probe is not None and in_target:
                fight_probe.action(game._pending[1][choice])
            game.step(ticket, choice)
            if fight_probe is not None and in_target:
                fight_probe.after(game)
            episode.steps += 1
            episode.observe(game, was_in_combat=was_in_combat)
            terminal = game.phase == "game_over"
            if terminal or episode.steps >= MAX_EPISODE:
                entry = game._game._observation_digest(), None
                if record is not None:
                    record.append(entry)
                if match is not None and not switched:
                    check_pair_prefix(seed, episode.steps, entry, match)
                receipt = episode.receipt("terminal" if terminal else "step_limit")
                receipt.update(reached_a2_boss=any(a == 2 for a, _ in episode.bosses),
                               reached_a3_boss=any(a == 3 for a, _ in episode.bosses),
                               act3_boss1_clear=episode.act3_boss1_paid)
                if fight_probe is not None:
                    receipt["probe"] = fight_probe.result
                return receipt, roots, dict(skipped), limits.by_stage
        raise RuntimeError(f"{seed}: exceeded {MAX_EPISODE} decisions")

    def pair(self, index, *, share=False):
        from rollout import native
        started = perf_counter()
        retry_errors = []
        for attempt in range(3):
            self.profile.samples.clear()
            attempt_started = perf_counter()
            if self.budget.max_roots_per_seed and (self.budget.max_roots_per_fight or self.budget.boss_per_round):
                self.start_lanes()
            if self.game is None:
                self.game = self.game_open()
            prefix = PairedPrefix()
            try:
                shared = False
                if share:
                    pimc, roots, skipped, stages = self.episode(index, record=prefix, probe_first=True)
                    if any(root["choice"] != root["baseline"] for root in roots):
                        baseline, _, _, _ = self.episode(index, match=prefix, policy_replay=True)
                    else:
                        # The policy would have taken exactly the same sampled actions.
                        # This deliberately omits an independent determinism check.
                        baseline = deepcopy(pimc)
                        shared = True
                else:
                    baseline, _, _, _ = self.episode(index, record=prefix)
                    pimc, roots, skipped, stages = self.episode(index, match=prefix)
                finished = perf_counter()
                return (dict(baseline=baseline, pimc=pimc, roots=roots, skipped=skipped, retries=attempt,
                             shared_episode=shared, boss_stages=stages, retry_errors=retry_errors, seconds=finished - started,
                             attempt_seconds=finished - attempt_started, retry_seconds=attempt_started - started),
                        dict(self.profile.samples))
            except (native.NativeError, TimeoutError, json.JSONDecodeError, PairDiverged) as error:
                self.game.close()
                self.game = None
                if attempt == 2:
                    raise
                retry_errors.append(f"{type(error).__name__}: {error}")
                print(f"Retrying seed {index}: {retry_errors[-1]}", flush=True)


def initialize_worker(checkpoint, budget, work, priority, lane_processes=1):
    from multiprocessing.util import Finalize
    global WORKER
    if priority == "below_normal":
        lower_priority()
    WORKER = Worker(checkpoint, budget, work / str(os.getpid()), priority, lane_processes=lane_processes)
    Finalize(None, WORKER.close, exitpriority=10)


def evaluate_pair(index, share=False):
    return WORKER.pair(index, share=share)


def parse_schedule(value):
    try:
        rounds = tuple(tuple(map(int, item.lower().split("x"))) for item in value.split(","))
        if len(rounds) == 0 or any(candidates < 2 or worlds < 1 for candidates, worlds in rounds):
            raise ValueError
        if any(following[0] != (previous[0] + 1) // 2 for previous, following in zip(rounds, rounds[1:])):
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use candidate/world rounds such as 4x2,2x4") from error
    return rounds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--actor-dll", type=Path)
    parser.add_argument("--output", type=Path, default=BASE_RUNTIME / "pimc-v2-eval.json")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lane-processes", type=int, default=1,
                        help="Split the search lanes of each game worker across processes. "
                             "Trades RAM for lower latency. Try --workers 1 --lanes 4 --lane-processes 2.")
    parser.add_argument("--share-unchanged", action="store_true",
                        help="Play search first and reuse its episode if no action changed. "
                             "Omit for independent replay checks.")
    parser.add_argument("--priority", choices=("below_normal", "normal"), default="below_normal")
    defaults = Budget()
    parser.add_argument("--acts", type=int, nargs="+", choices=(1, 2, 3), default=defaults.acts)
    parser.add_argument("--rooms", nargs="+", choices=("Boss", "Elite", "Monster"), default=defaults.rooms)
    parser.add_argument("--halving-schedule", type=parse_schedule, default=defaults.halving_schedule)
    nonfinal = parser.add_mutually_exclusive_group()
    nonfinal.add_argument("--nonfinal-schedule", type=parse_schedule,
                          help="Override all fights except the second Act 3 boss, without the close-result "
                               "extension. For example, 8x1,4x1,2x2.")
    nonfinal.add_argument("--nonfinal-stop-gain", type=float,
                          help="Keep the policy move if every surviving alternative gained at most this much "
                               "on every paired world after at least two worlds. Never shorten the final boss.")
    parser.add_argument("--experiment-salt", default=defaults.experiment_salt)
    parser.add_argument("--gamma", type=float, help="Override the discount, e.g. 0.995 for archived policies")
    parser.add_argument("--stream-lanes", action=argparse.BooleanOptionalAction, default=defaults.stream_lanes)
    parser.add_argument("--batch-size", type=int,
                        help="Maximum inference batch. Defaults to 1 for one streaming Schema 13 worker "
                             "(one native workspace per lane thread), otherwise 4.")
    parser.add_argument("--greedy", action="store_true", help="Use greedy actions in both arms outside search")
    parser.add_argument("--switch-se", type=float, default=defaults.switch_se,
                        help="Subtract this many paired standard errors before switching (0 disables)")
    for name in ("boss_p1_threshold", "elite_margin_threshold", "close_gap", "min_switch_gain"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    for name in ("max_roots_per_fight", "max_roots_per_seed", "beam_width", "beam_depth", "beam_node_cap",
                 "rollout_turns", "max_rollout_decisions", "lanes", "extra_worlds", "boss_extra_turns"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    parser.add_argument("--reserve-act3-bosses", type=int, nargs="?", const=1, default=defaults.reserve_act3_bosses,
                        help="Reserve this many slots per Act 3 boss within the seed cap (0 disables)")
    parser.add_argument("--boss-per-round", action="store_true", default=defaults.boss_per_round,
                        help="Allow one root per round for Act 3 bosses within the seed cap")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve(strict=True)
    schema, dll = configure_runtime(checkpoint, args.runtime, args.actor_dll, args.priority)
    if args.lane_processes > 1 and args.batch_size is None:
        args.batch_size = 1
    args.batch_size = inference_batch_size(schema, args.workers, args.stream_lanes, args.batch_size)
    if args.gamma is None:
        args.gamma = checkpoint_gamma(checkpoint, schema)
    try:
        budget = Budget(**{key: getattr(args, key) for key in asdict(defaults)})
        validate_process_lanes(budget, args.lane_processes)
        if args.nonfinal_schedule:
            budget = StageBudget(**asdict(budget), nonfinal_schedule=args.nonfinal_schedule)
        if args.nonfinal_stop_gain is not None:
            budget = EarlyStopBudget(**asdict(budget), nonfinal_stop_gain=args.nonfinal_stop_gain)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= args.seed_start < args.seed_start + args.seeds <= 192:
        parser.error("Choose a nonempty seed range within the 192-seed frozen panel")
    if min(args.workers, budget.lanes, budget.batch_size, budget.beam_width,
           budget.rollout_turns, budget.max_rollout_decisions) < 1:
        parser.error("Worker, lane, batch, width and rollout limits must be positive")
    if min(budget.max_roots_per_fight, budget.max_roots_per_seed, budget.beam_depth, budget.beam_node_cap,
           budget.reserve_act3_bosses, budget.extra_worlds, budget.boss_extra_turns) < 0:
        parser.error("Search limits must be nonnegative")
    if any(not 0 <= value <= 1 for value in (budget.boss_p1_threshold, budget.elite_margin_threshold)):
        parser.error("Trigger thresholds must be within [0, 1]")
    if any(not 0 <= value < float("inf") for value in (budget.close_gap, budget.min_switch_gain)):
        parser.error("Close gap and minimum switch gain must be finite and nonnegative")
    from policy_options import ACTIVE
    from prior_withdrawal import options as prior_options
    from settings import runtime_host
    host = runtime_host(args.runtime)
    started = perf_counter()
    results, profile = [], Profile()
    with TemporaryDirectory(prefix="sts2-pimc-v2-") as work, ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker,
        initargs=(checkpoint, budget, Path(work), args.priority, args.lane_processes),
    ) as pool:
        futures = [pool.submit(evaluate_pair, index, args.share_unchanged)
                   for index in range(args.seed_start, args.seed_start + args.seeds)]
        for future in as_completed(futures):
            pair, samples = future.result()
            results.append(pair)
            for name, values in samples.items():
                profile.samples[name].extend(values)
            base, pimc = pair["baseline"], pair["pimc"]
            print(f"{len(results)}/{args.seeds} {base['seed']} floors {base['floor']} -> {pimc['floor']} "
                  f"roots {len(pair['roots'])} {pair['seconds']:.1f}s {pair['skipped']}", flush=True)
    wall = perf_counter() - started
    results.sort(key=lambda pair: pair["baseline"]["seed"])
    baseline = [pair["baseline"] for pair in results]
    pimc = [pair["pimc"] for pair in results]
    roots = [root for pair in results for root in pair["roots"]]
    worker_seconds = sum(pair["seconds"] for pair in results)
    profile.samples["pair_ms"].extend(pair["attempt_seconds"] * 1000 for pair in results)
    skipped = Counter()
    for pair in results:
        skipped.update(pair["skipped"])
        if pair["retries"]:
            profile.samples["retry_ms"].append(pair["retry_seconds"] * 1000)
    stages, outcomes = paired_boss_summary(results)
    switches = sum(root["choice"] != root["baseline"] for root in roots)
    retries = sum(pair["retries"] for pair in results)
    beam_blockers = Counter(root["beam"]["blocker"] for root in roots if not root["beam"]["root_edges"])
    summary = dict(schema=schema, checkpoint=checkpoint.name, policy_options=prior_options(checkpoint, ACTIVE),
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   runtime=args.runtime.name, runtime_sha256=hashlib.sha256(host.read_bytes()).hexdigest(),
                   native_actor_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
                   workers=args.workers, lane_processes=args.lane_processes, priority=args.priority,
                   budget=asdict(budget), seeds=len(results),
                   share_unchanged=args.share_unchanged, shared_episodes=sum(r["shared_episode"] for r in results),
                   wall_seconds=wall, worker_seconds=worker_seconds,
                   estimate_192_seconds=worker_seconds * 192 / (len(results) * args.workers),
                   profile=profile.summary(), baseline=metrics(baseline), pimc=metrics(pimc),
                   paired_progress=paired_progress(baseline, pimc), pair_retries=retries,
                   boss_stages=stages, paired_boss_outcomes=outcomes,
                   roots=len(roots), switches=switches, fallbacks=len(roots) - switches,
                   errors=retries + sum(count for key, count in skipped.items() if key.startswith("clone:")),
                   beam_roots=sum(bool(root["beam"]["root_edges"]) for root in roots),
                   beam_root_edges=sum(root["beam"]["root_edges"] for root in roots),
                   beam_expanded_edges=sum(root["beam"]["expanded_edges"] for root in roots),
                   beam_blockers=dict(beam_blockers),
                   skipped=dict(skipped))
    write_result(args.output.resolve(), dict(summary, pairs=results))
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
