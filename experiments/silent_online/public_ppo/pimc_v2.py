"""Paired CPU-only PIMC evaluation on the frozen Silent A10 seed panel."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from pimc_eval import (
    ARTIFACTS, GAMMA, PairDiverged, check_pair_prefix, lower_priority,
    metrics, paired_progress, public_draw_count, write_result,
)


RUNTIME = ARTIFACTS / "public-ppo-pimc-v2-staging"
CHECKPOINT = ARTIFACTS / "public-ppo-schema12-fp32/warm-start-s12-from-s11.npz"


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
    if schema >= 12 and training_dll.exists() and dll.samefile(training_dll):
        raise ValueError(f"Use a separate Schema {schema} actor DLL for PIMC")
    # Schema 13 uses the same host observations as Schema 12.
    os.environ.update(PUBLIC_MODEL_SCHEMA=str(schema), STS2_OBSERVATION_SCHEMA=str(min(schema, 12)))
    os.environ[f"PUBLIC_SCHEMA{schema}_DLL"] = str(dll)
    os.environ[f"PUBLIC_SCHEMA{schema}_INFERENCE"] = "native"
    return schema, dll


@dataclass(frozen=True)
class Budget:
    acts: tuple = (2, 3)
    rooms: tuple = ("Boss", "Elite")
    boss_p1_threshold: float = 0.90
    elite_margin_threshold: float = 0.25
    max_roots_per_fight: int = 1
    max_roots_per_seed: int = 3
    beam_width: int = 4
    beam_depth: int = 4
    beam_node_cap: int = 24
    halving_schedule: tuple = ((4, 2), (2, 4))
    rollout_turns: int = 2
    max_rollout_decisions: int = 48
    lanes: int = 4
    batch_size: int = 4
    experiment_salt: str = "PIMC-v2"


def eligible(game, probabilities, budget):
    act, _, room, *_ = game.progress()
    if game.phase != "combat_play" or act not in budget.acts or room not in budget.rooms or len(probabilities) < 2:
        return False
    p1, p2 = sorted(probabilities, reverse=True)[:2]
    return (p1 < budget.boss_p1_threshold if room == "Boss" else
            p1 - p2 < budget.elite_margin_threshold if room == "Elite" else True)


def sequential_halving(candidates, schedule, salt, digest, evaluate):
    survivors = list(candidates[:schedule[0][0]])
    scores = {candidate: [] for candidate in survivors}
    rounds = []
    world_index = 0
    for stage, (_, count) in enumerate(schedule):
        if len(survivors) == 1:
            break
        indices = range(world_index, world_index + count)
        worlds = [world_seed(salt, digest, index) for index in indices]
        jobs = [(candidate, world) for world in worlds for candidate in survivors]
        for (candidate, _), score in zip(jobs, evaluate(jobs), strict=True):
            scores[candidate].append(score)
        rounds.append(dict(candidates=survivors, world_indices=list(indices)))
        world_index += count
        ranked = sorted(survivors, key=lambda candidate: mean(scores[candidate]), reverse=True)
        keep = min((len(ranked) + 1) // 2, schedule[stage + 1][0]) if stage + 1 < len(schedule) else 1
        survivors = ranked[:keep]
    return survivors[0], {action: mean(values) for action, values in scores.items() if values}, rounds


class Profile:
    def __init__(self):
        self.samples = defaultdict(list)

    def add(self, name, started):
        self.samples[name].append((perf_counter() - started) * 1000)

    def host(self, result, started):
        fields = result.pop("_pimc_profile", None)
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
    """Owns the borrowed native workspace on the worker's main thread."""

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


@dataclass
class Root:
    observation: dict
    public: dict
    actions: list
    row: tuple
    memory: dict
    episode: object
    path: Path
    prefix: list
    digest: str

    @classmethod
    def capture(cls, game, row, episode, path, prefix):
        from rollout import snapshot_memory
        memory = deepcopy(snapshot_memory(game))
        actions = game._pending[1]
        digest = hashlib.sha256(canonical([game._public_input, actions_signature(actions), memory])).hexdigest()
        return cls(game._state, game._public_input, actions, row, memory, episode, path, prefix, digest)


def install(game, observation, memory):
    from rollout import MacroMemory, PublicHistory, native
    session = game._game
    session._install_observation(observation, native.digest(observation))
    game._state, game._pending = observation, None
    game.observed_history = PublicHistory(deepcopy(memory["history"]))
    game.macro = MacroMemory(observation)
    game.macro.restore(deepcopy(memory["macro"]))
    game.selected, game.cursor = list(memory["selected"]), memory["cursor"]
    game.previous_choice = memory["previous"]


class Lane:
    def __init__(self, game, profile, *, test_probe_rng=False):
        self.game, self.profile = game, profile
        self.cached_root = None
        self.test_probe_rng = test_probe_rng
        self.rules = set()
        self.beam_blocker = None
        self.test_rng = None
        self.collect_rules = False
        self.rpc = self.game._game._request
        self.game._game._request = self.request

    def request(self, command):
        from rollout import native
        if command["cmd"] == "action":
            command = dict(command, _pimc=self.collect_rules)
        started = perf_counter()
        result = self.rpc(command)
        decorated = "_pimc_profile" in result
        self.profile.host(result, started)
        self.rules = {(edge["card_index"], edge.get("target_index")) for edge in result.pop("_pimc_rules", [])}
        self.beam_blocker = result.pop("_pimc_beam_blocker", None)
        if "_pimc_test_rng" in result:
            self.test_rng = result.pop("_pimc_test_rng")
        if decorated:
            self.game._game._response_digest = native.digest(result)
        return result

    def restore(self, root, seed, *, beam=False):
        from rollout import legal_view, snapshot_memory
        self.collect_rules = beam
        command = dict(cmd="pimc_v2_restore", root_id=root.digest, world_seed=seed, beam=beam)
        if root is not self.cached_root:
            command["root"] = dict(path=str(root.path), observation=root.observation, prefix=root.prefix, act_list="seeded")
        if self.test_probe_rng:
            command["test_probe_rng"] = True
        observation = self.request(command)
        self.cached_root = root
        game, session = self.game, self.game._game
        install(game, observation, root.memory)
        session.history, session.sampled = [], True
        ordered = legal_view(session, observation, game.selected, game.cursor)
        if (observation != root.observation or actions_signature(ordered) != actions_signature(root.actions)
                or canonical(snapshot_memory(game)) != canonical(root.memory)):
            raise ValueError("PIMC restore did not reproduce the public root, ordered actions and memory")
        game._public_input = root.public
        ticket = object()
        game._pending = ticket, ordered
        return ticket

    def features(self):
        started = perf_counter()
        result = self.game.features(include_teacher=False)
        self.profile.add("features_ms", started)
        return result

    def rollout(self, root, candidate, seed, budget, trace=None):
        from pipeline_state import REWARD_WEIGHTS, STEP_LIMIT_PENALTY
        from ppo_actor import MAX_EPISODE, combat_active

        game = self.game
        episode = copy(root.episode)
        episode.floors = root.episode.floors.copy()
        episode.bosses = root.episode.bosses.copy()
        ticket = self.restore(root, seed)
        stop_round = game._state["round"] + budget.rollout_turns
        total, discount = 0.0, 1.0
        for depth in range(1, budget.max_rollout_decisions + 1):
            game.step(ticket, candidate)
            episode.steps += 1
            event = episode.observe(game, was_in_combat=True)
            terminal = game.phase == "game_over"
            step_limit = not terminal and episode.steps >= MAX_EPISODE
            reward = sum(weight * count for weight, count in zip(REWARD_WEIGHTS, event, strict=True))
            if step_limit:
                reward += STEP_LIMIT_PENALTY
            total += discount * reward
            discount *= GAMMA
            if trace is not None:
                from numeric import public_board
                trace.append((candidate, public_board(game._state)))
            if terminal or step_limit:
                return total
            ticket, row = self.features()
            logits, combat, macro = yield row
            is_combat = combat_active(game)
            round_number = (game._state.get("combat_state") or game._state).get("round", 0)
            if (not is_combat or depth == budget.max_rollout_decisions or
                    round_number >= stop_round):
                return total + discount * (combat if is_combat else macro)
            candidate = int(logits.argmax())


def resume(generator, response):
    try:
        return False, generator.send(response)
    except StopIteration as finished:
        return True, finished.value


def drive(lanes, jobs, inference, executor, make_rollout):
    """Advance the ready simulator lanes and drain their encoded rows in batches."""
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
            score = GAMMA ** (depth + 1) * value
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


def search(root, probabilities, root_value, budget, lanes, inference, executor, profile, traces=None, *, beam_report=None):
    started = perf_counter()
    ranked = beam_search(root, probabilities, root_value, budget, lanes, inference, executor, profile, beam_report)

    def rollout(lane, candidate, seed):
        trace = None if traces is None else traces.setdefault((candidate, seed), [])
        return lane.rollout(root, candidate, seed, budget, trace)

    result = sequential_halving(ranked, budget.halving_schedule, budget.experiment_salt, root.digest,
                                lambda jobs: drive(lanes, jobs, inference, executor, rollout))
    profile.add("search_ms", started)
    return result


class Worker:
    def __init__(self, checkpoint, budget, directory, priority):
        from ppo_actor import evaluation_weights
        self.profile = Profile()
        self.inference = Inference(evaluation_weights(checkpoint, "ema"), budget.batch_size, self.profile)
        self.budget, self.directory, self.priority = budget, directory, priority
        self.serial = 0
        self.executor = ThreadPoolExecutor(max_workers=budget.lanes)
        self.lanes = []
        self.game = None

    def game_open(self):
        from rollout import Rollout
        self.serial += 1
        game = Rollout(self.directory / str(self.serial), act_list="seeded")
        if self.priority == "below_normal" and os.name == "nt":
            import ctypes
            get_priority = ctypes.WinDLL("kernel32", use_last_error=True).GetPriorityClass
            get_priority.argtypes = [ctypes.c_void_p]
            get_priority.restype = ctypes.c_uint32
            if get_priority(int(game._game.process._handle)) != 0x4000:
                game.close()
                raise RuntimeError("The evaluation host did not inherit BelowNormal priority")
        return game

    def search_lanes(self):
        while len(self.lanes) < self.budget.lanes:
            self.lanes.append(Lane(self.game_open(), self.profile))
        return self.lanes

    def close_lanes(self):
        for lane in self.lanes:
            lane.game.close()
        self.lanes.clear()

    def close(self):
        self.executor.shutdown()
        self.close_lanes()
        if self.game is not None:
            self.game.close()

    def episode(self, index, *, record=None, match=None):
        import numpy as np
        from ppo_actor import MAX_EPISODE, Episode, combat_active, distribution
        from rollout import native

        budget = self.budget
        game = self.game
        seed = f"TIME1129_EVAL_{index:07d}"
        episode = Episode(seed, np.random.default_rng(np.random.SeedSequence([21129, 2, index])))
        game.reset(seed)
        episode.observe(game)
        attempts, skipped, roots = Counter(), Counter(), []
        checkpoint = self.directory / "pre-room.json"
        prefix_start, switched = None, False
        for _ in range(MAX_EPISODE):
            ticket, row = game.features(include_teacher=False)
            # Keep the paired-policy work in the worker's same packed workspace.
            logits, combat, _ = self.inference.run([row], profile=False)[0]
            probabilities = distribution(logits)
            baseline = int(episode.rng.choice(len(probabilities), p=probabilities))
            if record is not None or (match is not None and not switched):
                entry = game._game._observation_digest(), baseline
                if record is not None:
                    record.append(entry)
                if match is not None:
                    check_pair_prefix(seed, episode.steps, entry, match)
            choice = baseline
            act, floor, room, *_ = game.progress()
            if match is not None and sum(attempts.values()) < budget.max_roots_per_seed:
                if game.phase == "map_select":
                    prefix_start = None
                    # The prior act's last map node may enter the next act
                    # directly. Saving these maps also supports that room.
                    if act in budget.acts or act + 1 in budget.acts:
                        result = game._game._request({"cmd": "pimc_v2_checkpoint", "path": str(checkpoint)})
                        if result.get("success"):
                            prefix_start = len(game._game.history)
                        else:
                            skipped["save_unavailable"] += 1
                if eligible(game, probabilities, budget):
                    fight = act, floor, room
                    support = game._state.get("act1_search_support", {})
                    if prefix_start is None:
                        skipped["no_map_checkpoint"] += 1
                    elif support.get("draw_knowledge_risks"):
                        skipped["remembered_draw_order"] += 1
                    elif attempts[fight] < budget.max_roots_per_fight:
                        attempts[fight] += 1
                        public_draw_count(game._public_input)
                        root = Root.capture(game, row, episode, checkpoint, game._game.history[prefix_start:])
                        beam = {}
                        try:
                            choice, scores, rounds = search(root, probabilities, combat, budget,
                                                            self.search_lanes(), self.inference,
                                                            self.executor, self.profile, beam_report=beam)
                        except (native.NativeError, TimeoutError, json.JSONDecodeError) as error:
                            skipped[f"clone:{error}"] += 1
                            self.close_lanes()
                        else:
                            roots.append(dict(step=episode.steps, digest=root.digest, fight=fight, baseline=baseline,
                                              choice=choice, scores=scores, rounds=rounds, beam=beam))
            switched |= choice != baseline
            was_in_combat = combat_active(game)
            game.step(ticket, choice)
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
                return receipt, roots, dict(skipped)
        raise RuntimeError(f"{seed}: exceeded {MAX_EPISODE} decisions")

    def pair(self, index):
        from rollout import native
        self.profile.samples.clear()
        started = perf_counter()
        retry_errors = []
        for attempt in range(3):
            if self.game is None:
                self.game = self.game_open()
            prefix = []
            try:
                baseline, _, _ = self.episode(index, record=prefix)
                pimc, roots, skipped = self.episode(index, match=prefix)
                return (dict(baseline=baseline, pimc=pimc, roots=roots, skipped=skipped, retries=attempt,
                             retry_errors=retry_errors, seconds=perf_counter() - started),
                        dict(self.profile.samples))
            except (native.NativeError, TimeoutError, json.JSONDecodeError, PairDiverged) as error:
                self.game.close()
                self.game = None
                if attempt == 2:
                    raise
                retry_errors.append(f"{type(error).__name__}: {error}")
                print(f"Retrying seed {index}: {retry_errors[-1]}", flush=True)


def initialize_worker(checkpoint, budget, work, priority):
    from multiprocessing.util import Finalize
    global WORKER
    if priority == "below_normal":
        lower_priority()
    WORKER = Worker(checkpoint, budget, work / str(os.getpid()), priority)
    Finalize(None, WORKER.close, exitpriority=10)


def evaluate_pair(index):
    return WORKER.pair(index)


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
    parser.add_argument("--output", type=Path, default=RUNTIME / "pimc-v2-eval.json")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--priority", choices=("below_normal", "normal"), default="below_normal")
    defaults = Budget()
    parser.add_argument("--acts", type=int, nargs="+", choices=(1, 2, 3), default=defaults.acts)
    parser.add_argument("--rooms", nargs="+", choices=("Boss", "Elite", "Monster"), default=defaults.rooms)
    parser.add_argument("--halving-schedule", type=parse_schedule, default=defaults.halving_schedule)
    parser.add_argument("--experiment-salt", default=defaults.experiment_salt)
    for name in ("boss_p1_threshold", "elite_margin_threshold"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    for name in ("max_roots_per_fight", "max_roots_per_seed", "beam_width", "beam_depth", "beam_node_cap",
                 "rollout_turns", "max_rollout_decisions", "lanes", "batch_size"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    args = parser.parse_args(argv)
    budget = Budget(**{key: getattr(args, key) for key in asdict(defaults)})
    if not 0 <= args.seed_start < args.seed_start + args.seeds <= 192:
        parser.error("Choose a nonempty seed range within the 192-seed frozen panel")
    if min(args.workers, budget.lanes, budget.batch_size, budget.beam_width,
           budget.rollout_turns, budget.max_rollout_decisions) < 1:
        parser.error("Worker, lane, batch, width and rollout limits must be positive")
    if min(budget.max_roots_per_fight, budget.max_roots_per_seed, budget.beam_depth, budget.beam_node_cap) < 0:
        parser.error("Search limits must be nonnegative")
    if any(not 0 <= value <= 1 for value in (budget.boss_p1_threshold, budget.elite_margin_threshold)):
        parser.error("Trigger thresholds must be within [0, 1]")
    checkpoint = args.checkpoint.resolve(strict=True)
    schema, dll = configure_runtime(checkpoint, args.runtime, args.actor_dll, args.priority)
    from settings import runtime_host
    host = runtime_host(args.runtime)
    started = perf_counter()
    results, profile = [], Profile()
    with TemporaryDirectory(prefix="sts2-pimc-v2-") as work, ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker,
        initargs=(checkpoint, budget, Path(work), args.priority),
    ) as pool:
        futures = [pool.submit(evaluate_pair, index) for index in range(args.seed_start, args.seed_start + args.seeds)]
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
    profile.samples["pair_ms"].extend(pair["seconds"] * 1000 for pair in results)
    skipped = Counter()
    for pair in results:
        skipped.update(pair["skipped"])
    beam_blockers = Counter(root["beam"]["blocker"] for root in roots if not root["beam"]["root_edges"])
    summary = dict(schema=schema, checkpoint=checkpoint.name,
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                   runtime=args.runtime.name, runtime_sha256=hashlib.sha256(host.read_bytes()).hexdigest(),
                   native_actor_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
                   workers=args.workers, priority=args.priority, budget=asdict(budget), seeds=len(results),
                   wall_seconds=wall, worker_seconds=worker_seconds,
                   estimate_192_seconds=worker_seconds * 192 / (len(results) * args.workers),
                   profile=profile.summary(), baseline=metrics(baseline), pimc=metrics(pimc),
                   paired_progress=paired_progress(baseline, pimc), pair_retries=sum(r["retries"] for r in results),
                   roots=len(roots), switches=sum(root["choice"] != root["baseline"] for root in roots),
                   beam_roots=sum(bool(root["beam"]["root_edges"]) for root in roots),
                   beam_root_edges=sum(root["beam"]["root_edges"] for root in roots),
                   beam_expanded_edges=sum(root["beam"]["expanded_edges"] for root in roots),
                   beam_blockers=dict(beam_blockers),
                   skipped=dict(skipped))
    write_result(args.output.resolve(), dict(summary, pairs=results))
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
