"""CPU-only, paired test-time PIMC on the frozen TIME1129 Silent A10 panel."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import ctypes
from dataclasses import dataclass, field
from functools import partial
import hashlib
from itertools import count
import json
import os
from pathlib import Path
from random import Random
import re
from statistics import mean, median
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter


REPO = Path(__file__).resolve().parents[3]
ARTIFACTS = REPO / "artifacts"
RUN = ARTIFACTS / "public-ppo-schema11-v114-main"
RUNTIME = ARTIFACTS / "public-ppo-schema11-v114-parity4-staging"
ACTOR_DLL = ARTIFACTS / "public-ppo-schema11-fp32/schema11_actor.dll"
GAMMA = 0.995
NEAR_TIE = 0.03
MAX_EPISODE = 3000
MAX_ROLLOUT = 80
DRAW_TEXT = re.compile(r"\bdraw\b(?!\s+pile\b)", re.IGNORECASE)

# Reuse the stock host's command handlers in a temporary process that restores
# the checkpoint and its room prefix in a single request.
CLONE_HOST = r"""
using System.Reflection;
using System.Runtime.Loader;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

var output = Console.OpenStandardOutput();
Console.SetOut(Console.Error);
var host = /* staging host */;
var hostDirectory = Path.GetDirectoryName(host)!;
AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY", hostDirectory + Path.DirectorySeparatorChar);
var directories = new[] { hostDirectory, Environment.GetEnvironmentVariable("STS2_LIB")! };
AssemblyLoadContext.Default.Resolving += (ctx, name) => {
    foreach (var directory in directories) {
        var path = Path.Combine(directory, name.Name + ".dll");
        if (File.Exists(path)) return ctx.LoadFromAssemblyPath(path);
    }
    return null;
};
var assembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(host);
var simulator = assembly.GetType("Sts2Headless.RunSimulator", true)!;
var program = assembly.GetType("Sts2Headless.Program", true)!;
// The optimized training host owns a reusable UTF-8 output buffer. Keep
// older hosts and explicit full-JSON requests on the original code path.
var writeTraining = Environment.GetEnvironmentVariable("STS2_TRAINING") == "1"
    && Environment.GetEnvironmentVariable("STS2_FULL_JSON") != "1"
    && assembly.GetType("Sts2Headless.TrainingJson") != null
    ? program.GetMethod("WriteLine", BindingFlags.Static | BindingFlags.NonPublic)
        ?.CreateDelegate<Action<Dictionary<string, object?>>>()
    : null;
// This training process calls HandleCommand directly, bypassing Program.Main.
// Only external action responses can use references. Prefix replay stays full.
var writeResponse = writeTraining == null ? null
    : program.GetMethod("WriteResponse", BindingFlags.Static | BindingFlags.NonPublic)
        ?.CreateDelegate<Action<Dictionary<string, object?>, bool>>();
var handle = program.GetMethod("HandleCommand",
    BindingFlags.Static | BindingFlags.NonPublic)!;
var clean = simulator.GetMethod("CleanUp")!;
var trainingRestore = simulator.GetMethod("TrainingRestore")!;
var details = simulator.GetMethod("AddTrainingDecisionDetails")!;
var identity = simulator.GetMethod("RuntimeIdentity")!;
var actList = simulator.GetField("_actList", BindingFlags.Instance | BindingFlags.NonPublic)!;
var opts = new JsonSerializerOptions {
    PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
};
object? sim = null;
void ResetSimulator() {
    if (sim != null) clean.Invoke(sim, null);
    sim = Activator.CreateInstance(simulator)!;
}
Dictionary<string, object?> Command(JsonElement command) {
    var result = (Dictionary<string, object?>)handle.Invoke(null, new object?[] { sim, command })!;
    details.Invoke(sim, new object[] { result });
    return result;
}
object Property(object target, string name) => target.GetType().GetProperty(name)!.GetValue(target)!;
object CurrentRun() => simulator.GetField("_runState", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(sim)!;
object[] MapRelics(object run) {
    var player = ((System.Collections.IEnumerable)Property(run, "Players")).Cast<object>().Single();
    return ((System.Collections.IEnumerable)Property(player, "Relics")).Cast<object>().ToArray();
}
// Toy Box can interrupt turn callbacks before the counter has reset.
// Read the actual stored count at the map, not the modulo display amount.
FieldInfo? MeltedTurnCounter(object relic) {
    if (!(bool)Property(relic, "IsMelted")) return null;
    var name = Property(relic, "Id").ToString() switch {
        "RELIC.LETTER_OPENER" => "_skillsPlayedThisTurn",
        "RELIC.ORNAMENTAL_FAN" or "RELIC.KUNAI" or "RELIC.SHURIKEN" or "RELIC.KUSARIGAMA" => "_attacksPlayedThisTurn",
        "RELIC.BRILLIANT_SCARF" or "RELIC.POCKETWATCH" => "_cardsPlayedThisTurn",
        _ => null
    };
    return name is null ? null : relic.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
        ?? throw new InvalidOperationException("Melted relic turn counter unavailable");
}
void RestoreMapState(JsonElement load, JsonElement savedRelics) {
    // The pinned host re-enters the act to regenerate the map. This resets
    // unknown-room odds even though the continue save contains their exact values.
    // Relic status, on the other hand, is absent from the game's save entirely.
    var run = CurrentRun();
    var relics = MapRelics(run);
    if (relics.Length != savedRelics.GetArrayLength())
        throw new InvalidOperationException("Encounter map relic count mismatch");
    var updates = new List<(object Relic, PropertyInfo Property, object Value)>();
    for (int i = 0; i < relics.Length; i++) {
        var saved = savedRelics[i];
        var status = relics[i].GetType().GetProperty("Status")!;
        if (saved.GetArrayLength() is not (2 or 3) || Property(relics[i], "Id").ToString() != saved[0].GetString()
            || !Enum.TryParse(status.PropertyType, saved[1].GetString(), out var value)
            || !Enum.IsDefined(status.PropertyType, value!) || value!.ToString() != saved[1].GetString())
            throw new InvalidOperationException("Encounter map relic identity or status mismatch");
        if (!Equals(status.GetValue(relics[i]), value)) updates.Add((relics[i], status, value));
    }
    for (int i = 0; i < relics.Length; i++) {
        if (savedRelics[i].GetArrayLength() != 3) continue;
        if (MeltedTurnCounter(relics[i]) is not { } field || !savedRelics[i][2].TryGetInt32(out int count) || count < 0)
            throw new InvalidOperationException("Invalid melted relic turn counter");
        field.SetValue(relics[i], count);
    }
    foreach (var update in updates) update.Property.SetValue(update.Relic, update.Value);
    using var save = JsonDocument.Parse(load.GetProperty("json").GetString()!);
    var odds = save.RootElement.GetProperty("odds");
    var unknown = Property(Property(run, "Odds"), "UnknownMapPoint");
    foreach (var kind in new[] { "Monster", "Elite", "Treasure", "Shop" }) {
        var key = "unknown_map_point_" + kind.ToLowerInvariant() + "_odds_value";
        unknown.GetType().GetProperty(kind + "Odds")!.SetValue(unknown, odds.GetProperty(key).GetSingle());
    }
}
void Write(string json) {
    output.Write(Encoding.UTF8.GetBytes(json + "\n"));
    output.Flush();
}
Write("{\"type\":\"ready\"}");
while (Console.ReadLine() is { } line) {
    Dictionary<string, object?> result;
    bool publicRows = false;
    try {
        using var request = JsonDocument.Parse(line);
        var command = request.RootElement;
        publicRows = writeResponse != null && command.TryGetProperty("_public_rows_v1", out var flag)
            && flag.ValueKind == JsonValueKind.True && command.GetProperty("cmd").ValueEquals("action");
        switch (command.GetProperty("cmd").GetString()) {
            case "training_restore":
                ResetSimulator();
                result = (Dictionary<string, object?>)trainingRestore.Invoke(sim, new object[] { command })!;
                details.Invoke(sim, new object[] { result });
                break;
            case "training_trim":
                // Half-speed only. This control is issued once at the shard
                // boundary and never dispatches a game action or updates labels.
                if (Environment.GetEnvironmentVariable("STS2_TRAINING") != "1" ||
                    Environment.GetEnvironmentVariable("STS2_TRAINING_TRIM") != "1")
                    throw new InvalidOperationException("Training trim disabled");
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
                result = new() { ["type"] = "trim_result", ["success"] = true };
                break;
            case "training_encounter_label":
                var run = simulator.GetField("_runState", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(sim)!;
                var room = run.GetType().GetProperty("CurrentRoom")!.GetValue(run)!;
                var encounter = room.GetType().GetProperty("Encounter")!.GetValue(room)!;
                var id = encounter.GetType().GetProperty("Id")!.GetValue(encounter)!;
                result = new() { ["encounter_id"] = id.GetType().GetProperty("Entry")!.GetValue(id) };
                break;
            case "write_continue_save":
                result = Command(command);
                if (Equals(result.GetValueOrDefault("success"), true)) {
                    bool all = command.TryGetProperty("capture_melted_counters", out var capture) && capture.GetBoolean();
                    if (all || (command.TryGetProperty("capture_letter_opener", out var legacy) && legacy.GetBoolean()))
                        result[all ? "melted_counters" : "letter_counters"] = MapRelics(CurrentRun())
                            .Select(r => all || Property(r, "Id").ToString() == "RELIC.LETTER_OPENER"
                                ? MeltedTurnCounter(r)?.GetValue(r) : null).ToArray();
                }
                // A failed save does not alter the current decision or its action ticket.
                if (Equals(result.GetValueOrDefault("type"), "error"))
                    result = new() { ["type"] = "save_result", ["success"] = false,
                        ["message"] = result.GetValueOrDefault("message") };
                break;
            case "save_restore":
            case "pimc_restore":
                ResetSimulator();
                actList.SetValue(sim, command.TryGetProperty("act_list", out var mode) ? mode.GetString() : "seeded");
                result = Command(command.GetProperty("load"));
                // Legacy saves lack map_relics and keep their original restore path.
                if (command.TryGetProperty("map_relics", out var relics)
                    && !Equals(result.GetValueOrDefault("type"), "error")) {
                    var first = command.GetProperty("prefix")[0];
                    if (!Equals(result.GetValueOrDefault("decision"), "map_select")
                        || first.GetProperty("cmd").GetString() != "action"
                        || first.GetProperty("action").GetString() != "select_map_node")
                        throw new InvalidOperationException("Encounter save must start at a map choice");
                    RestoreMapState(command.GetProperty("load"), relics);
                }
                foreach (var action in command.GetProperty("prefix").EnumerateArray()) {
                    if (Equals(result.GetValueOrDefault("type"), "error")) break;
                    result = Command(action);
                }
                break;
            default:
                result = Command(command);
                break;
        }
        result["runtime_identity"] = identity.Invoke(sim, null);
    } catch (Exception ex) {
        result = new() { ["type"] = "error", ["message"] = ex.GetBaseException().Message };
    }
    if (writeTraining == null) Write(JsonSerializer.Serialize(result, opts));
    else if (publicRows) writeResponse!(result, true);
    else writeTraining(result);
    if (Equals(result.GetValueOrDefault("type"), "quit_result")) break;
}
"""


def lower_priority():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError(ctypes.get_last_error())
    elif os.nice(0) < 10:
        os.nice(10 - os.nice(0))


def build_clone_host(work, staging_host, *, runtime=None):
    if runtime is None:
        os.environ["PIMC_STAGING_HOST"] = str(staging_host)
        host_expression = 'Environment.GetEnvironmentVariable("PIMC_STAGING_HOST")!'
    else:
        host_expression = json.dumps(str(staging_host.resolve()))
    source = work / "PimcClone.cs"
    source.write_text(CLONE_HOST.replace("/* staging host */", host_expression), encoding="utf-8")
    project = work / "PimcClone.csproj"
    project.write_text('''<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net9.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
    <UseSharedCompilation>false</UseSharedCompilation>
  </PropertyGroup>
</Project>''', encoding="utf-8")
    dotnet = (runtime or RUNTIME) / "client/artifacts/tools/dotnet" / ("dotnet.exe" if os.name == "nt" else "dotnet")
    output = work / "host"
    subprocess.run([str(dotnet), "build", str(project), "-c", "Release", "-o", str(output),
                    "--nologo", "--disable-build-servers"], cwd=work, check=True)
    return output / "PimcClone.dll"


def public_draw_count(obs):
    """Validate the public draw pile without merging distinct card instances."""
    if obs.get("pile_order") != "unordered" or "draw_pile" not in obs:
        raise ValueError("An explicitly unordered public draw pile is required")
    cards = obs["draw_pile"]
    if len(cards) != obs["draw_pile_count"]:
        raise ValueError("Incomplete public draw pile")
    return len(cards)


def sample_worlds(rng, count=16):
    return [rng.getrandbits(64) for _ in range(count)]


def candidate_indices(probabilities, limit=3, threshold=0.03):
    ranked = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)
    return [i for i in ranked[:limit] if probabilities[i] >= threshold]


def choose_action(candidates, worlds, evaluate, has_draw):
    scores = {candidate: [] for candidate in candidates}

    def score(batch):
        for world in batch:
            for candidate in candidates:
                scores[candidate].append(evaluate(candidate, world))
        return sorted(candidates, key=lambda candidate: mean(scores[candidate]), reverse=True)

    ranked = score(worlds[:8])
    gap = mean(scores[ranked[0]]) - mean(scores[ranked[1]])
    if has_draw or gap <= NEAR_TIE:
        ranked = score(worlds[8:16])
    return ranked[0], len(scores[ranked[0]])


def eligible(game, scope, probabilities):
    act, _, room, *_ = game.progress()
    if game.phase != "combat_play" or act not in (2, 3) or len(probabilities) < 2:
        return False
    if scope == "late":
        return room == "Boss" or (act == 3 and room == "Elite")
    return room in ("Boss", "Elite") or max(probabilities) < 0.75


def is_draw_action(action, state):
    if action.kind == "play_card":
        source = next(card for card in state["hand"] if card["index"] == action.args["card_index"])
    elif action.kind == "use_potion":
        source = next(p for p in state["player"]["potions"] if p["index"] == action.args["potion_index"])
    else:
        return False
    description = source.get("description") or ""
    if isinstance(description, dict):
        description = description.get("en", "")
    return bool(DRAW_TEXT.search(description) or (source.get("stats") or {}).get("draw"))


@dataclass
class SearchStats:
    decisions: int = 0
    switched: int = 0
    differs_from_top1: int = 0
    expanded: int = 0
    restore_ms: list = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)


class RestoreMismatch(RuntimeError):
    pass


class PairDiverged(RuntimeError):
    pass


def check_pair_prefix(seed, step, signature, prefix):
    if step >= len(prefix) or signature != prefix[step]:
        raise PairDiverged(f"{seed}: baseline and PIMC diverged before an intervention at step {step}")


class Search:
    def __init__(self, clone, weights, stats, turns):
        from numeric import infer_np
        from rollout import MacroMemory, PublicHistory

        self.clone, self.weights, self.stats, self.turns = clone, weights, stats, turns
        self.infer = infer_np
        self.memory, self.history = MacroMemory, PublicHistory

    def restore(self, root, checkpoint, prefix, memory, history):
        clone, session = self.clone, self.clone._game
        started = perf_counter()
        state, fingerprint = session._request_observation({
            "cmd": "pimc_restore", "load": {"cmd": "load_save", "path": str(checkpoint)},
            "prefix": prefix,
        })
        if state != root._state:
            keys = sorted(k for k in state.keys() | root._state.keys() if state.get(k) != root._state.get(k))
            if os.getenv("PIMC_DEBUG_RESTORE"):
                print("Restore mismatch", {k: (root._state.get(k), state.get(k)) for k in keys
                                           if k in ("context", "decision", "round")}, flush=True)
            raise RestoreMismatch(",".join(keys))
        session._install_observation(state, fingerprint)
        session.history = []
        clone._state, clone._pending = state, None
        clone.observed_history = self.history(history)
        clone.macro = self.memory(state)
        clone.macro.restore(deepcopy(memory))
        clone.selected, clone.cursor, clone.previous_choice = [], 0, root.previous_choice
        self.stats.restore_ms.append((perf_counter() - started) * 1000)

    def evaluate(self, root, checkpoint, prefix, memory, history, draw_count, candidate, shuffle_seed):
        self.restore(root, checkpoint, prefix, memory, history)
        clone = self.clone
        result = clone._game._request({
            "cmd": "pimc_world", "shuffle_seed": shuffle_seed,
        })
        if result["draw_pile_count"] != draw_count:
            raise ValueError("The clone did not confirm the public draw pile size")
        # The host command changes only hidden order and future shuffle RNG.
        # Root action indices and public feature inputs are already validated.
        clone._public_input = root._public_input
        clone._pending = root._pending
        act, floor, room, *_ = clone.progress()
        stop_round = clone._state["round"] + self.turns
        choice, ticket = candidate, root._pending[0]
        for step in range(1, MAX_ROLLOUT + 1):
            clone.step(ticket, choice)
            moved = clone.progress()[:3] != (act, floor, room)
            if clone.phase == "game_over":
                victory, abandoned = clone.progress()[3:]
                if abandoned or type(victory) is not bool:
                    raise ValueError("Unverified terminal rollout")
                return GAMMA ** (step - 1) * (5.0 if victory else -1.0)
            ticket, row = clone.features(include_teacher=False)
            logits, values = self.infer(self.weights, [row], with_value=True, borrow=True)
            if moved or not clone._state.get("in_combat") or step == MAX_ROLLOUT or (
                clone.phase == "combat_play" and clone._state["round"] >= stop_round
            ):
                transition = 0.0
                next_act, next_floor, *_ = clone.progress()
                if next_act == act + 1:
                    transition = (0.50 if act == 1 else 1.25) + 0.05 * next_floor
                elif moved and next_act == act and next_floor > floor:
                    transition = 0.05 * (next_floor - floor)
                    if act == 3 and room == "Boss":
                        transition += 2.0
                return GAMMA ** (step - 1) * (transition + GAMMA * float(values[0]))
            choice = int(logits[0, :len(row[1])].argmax())
        raise AssertionError("Missing rollout score")

    def choose(self, root, checkpoint, prefix, probabilities, baseline, rng):
        candidates = candidate_indices(probabilities)
        if len(candidates) < 2:
            self.stats.skipped["one_candidate"] += 1
            return baseline
        draw_count = public_draw_count(root._public_input)
        memory = root.macro.snapshot()
        history = root.observed_history.export()
        evaluate = partial(self.evaluate, root, checkpoint, prefix, memory, history, draw_count)
        has_draw = any(is_draw_action(root._pending[1][i], root._state) for i in candidates)
        try:
            winner, count = choose_action(candidates, sample_worlds(rng), evaluate, has_draw)
        except RestoreMismatch as error:
            self.stats.skipped[f"restore_mismatch:{error}"] += 1
            return baseline
        self.stats.decisions += 1
        self.stats.expanded += count == 16
        self.stats.switched += winner != baseline
        self.stats.differs_from_top1 += winner != candidates[0]
        return winner


def configure_runtime(checkpoint):
    lower_priority()
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        PUBLIC_PATCH_RUNTIME=str(RUNTIME), PUBLIC_SCHEMA11_DLL=str(ACTOR_DLL),
        PUBLIC_MODEL_SCHEMA="11", PUBLIC_SCHEMA11_INFERENCE="native",
        PUBLIC_ACT_LIST="seeded", DOTNET_TieredCompilation="0",
        PYTHONDONTWRITEBYTECODE="1",
    )
    os.environ.pop("STS2_FULL_JSON", None)
    import numpy as np

    with np.load(checkpoint) as weights:
        if int(weights["schema"]) != 11:
            raise ValueError("Schema 11 EMA checkpoint required")
        for key in ("width", "heads", "layers"):
            os.environ[f"PUBLIC_MODEL_{key.upper()}"] = str(int(weights[key]))


def initialize_worker(checkpoint, helper, work):
    lower_priority()
    from ppo_actor import evaluation_weights
    from rollout import PrivateSession, Rollout, with_session_globals

    class CloneSession(PrivateSession):
        def __init__(self, root, folder, *, host_path, act_list):
            super().__init__(root, folder, host_path=helper, act_list=act_list)

    class CloneRollout(Rollout):
        __init__ = with_session_globals(Rollout.__init__, PrivateSession=CloneSession)

    def checked_game(cls, kind):
        game = cls(WORK / f"{kind}-{next(serial)}", act_list="seeded")
        game.bound_prior = bind(WEIGHTS)
        if os.name == "nt":
            get_priority = ctypes.WinDLL("kernel32", use_last_error=True).GetPriorityClass
            get_priority.argtypes = [ctypes.c_void_p]
            get_priority.restype = ctypes.c_uint32
            if get_priority(int(game._game.process._handle)) != 0x4000:
                game.close()
                raise RuntimeError("The evaluator host did not inherit BelowNormal priority")
        return game

    global BASE, CLONE, WEIGHTS, WORK, NEW_BASE, NEW_CLONE
    from prior_withdrawal import bind
    WEIGHTS = evaluation_weights(checkpoint, "ema")
    WORK = work / str(os.getpid())
    serial = count()
    NEW_BASE = partial(checked_game, Rollout, "base")
    NEW_CLONE = partial(checked_game, CloneRollout, "clone")
    BASE = NEW_BASE()
    try:
        CLONE = NEW_CLONE()
    except Exception:
        BASE.close()
        raise
    import atexit
    from multiprocessing.util import Finalize

    def close():
        CLONE.close()
        BASE.close()

    atexit.register(close)
    Finalize(None, close, exitpriority=10)


def run_episode(index, scope, turns, *, single_search=False, root_limit=None,
                record_prefix=None, match_prefix=None):
    import numpy as np
    from numeric import infer_np
    from ppo_actor import Episode, distribution
    from rollout import native

    global CLONE
    game = BASE
    seed = f"TIME1129_EVAL_{index:07d}"
    episode = Episode(seed, np.random.default_rng(np.random.SeedSequence([21129, 2, index])))
    worlds = Random(f"PIMC/{seed}")
    game.reset(seed)
    episode.observe(game)
    stats = SearchStats()
    search = Search(CLONE, WEIGHTS, stats, turns) if scope else None
    checkpoint = WORK / "pre-room.json"
    start = None
    opportunities = Counter()
    searched_rooms = Counter()
    measured_seconds = None
    for _ in range(MAX_EPISODE):
        ticket, row = game.features(include_teacher=False)
        logits = infer_np(WEIGHTS, [row], borrow=True)
        probabilities = distribution(logits[0, :len(row[1])])
        baseline = int(episode.rng.choice(len(probabilities), p=probabilities))
        if record_prefix is not None or (match_prefix is not None and not stats.switched):
            signature = game._game._observation_digest(), baseline
            if record_prefix is not None:
                record_prefix.append(signature)
            if match_prefix is not None:
                check_pair_prefix(seed, episode.steps, signature, match_prefix)
        choice = baseline
        act, floor, room, *_ = game.progress()
        if eligible(game, "broad", probabilities) and len(candidate_indices(probabilities)) >= 2:
            opportunities["broad"] += 1
            opportunities["late"] += eligible(game, "late", probabilities)
        if search and (not single_search or not stats.decisions):
            if game.phase == "map_select" and act in (2, 3):
                result = game._game._request({"cmd": "write_continue_save", "path": str(checkpoint)})
                if not result.get("success"):
                    raise ValueError("The host did not save its pre-room checkpoint")
                start = len(game._game.history)
            if eligible(game, scope, probabilities):
                fight = (act, floor, room)
                if start is None:
                    stats.skipped["no_map_checkpoint"] += 1
                elif root_limit and searched_rooms[fight] >= root_limit:
                    stats.skipped["fight_budget"] += 1
                else:
                    prefix = game._game.history[start:]
                    started = perf_counter()
                    before = stats.decisions
                    try:
                        choice = search.choose(game, checkpoint, prefix, probabilities, baseline, worlds)
                    except (native.NativeError, TimeoutError, json.JSONDecodeError) as error:
                        # A failed world invalidates that root's entire CRN batch.
                        # Keep playing the baseline action on the untouched main episode.
                        stats.skipped[f"clone_failure:{type(error).__name__}"] += 1
                        print(f"{seed} clone failed at {fight}: {error}", flush=True)
                        CLONE.close()
                        CLONE = search.clone = NEW_CLONE()
                    searched_rooms[fight] += stats.decisions - before
                    if stats.decisions and measured_seconds is None:
                        measured_seconds = perf_counter() - started
        # A map save RPC leaves the observation and its action ticket intact.
        game.step(ticket, choice)
        episode.steps += 1
        episode.observe(game)
        if game.phase == "game_over":
            signature = game._game._observation_digest(), None
            if record_prefix is not None:
                record_prefix.append(signature)
            if match_prefix is not None and not stats.switched:
                check_pair_prefix(seed, episode.steps, signature, match_prefix)
            receipt = episode.receipt("terminal")
            receipt.update(
                reached_a2_boss=any(a == 2 for a, _ in episode.bosses),
                reached_a3_boss=any(a == 3 for a, _ in episode.bosses),
                act3_boss1_clear=episode.won or sum(a == 3 for a, _ in episode.bosses) >= 2,
            )
            return receipt, stats, dict(opportunities), measured_seconds
    raise RuntimeError(f"{seed}: exceeded {MAX_EPISODE} decisions")


def evaluate_pair(index, scope, turns, root_limit):
    from rollout import native

    global BASE
    started = perf_counter()
    for attempt in range(3):
        try:
            prefix = []
            baseline, _, _, _ = run_episode(index, None, turns, record_prefix=prefix)
            pimc, stats, _, _ = run_episode(index, scope, turns, root_limit=root_limit,
                                            match_prefix=prefix)
            return baseline, pimc, stats, perf_counter() - started, attempt
        except (native.NativeError, TimeoutError, json.JSONDecodeError, PairDiverged) as error:
            if attempt == 2:
                raise
            print(f"Retrying seed {index}: {error}", flush=True)
            BASE.close()
            BASE = NEW_BASE()


def metrics(receipts):
    keys = dict(act1_clear="a1", act2_boss="reached_a2_boss", act2_clear="a2",
                act3_boss="reached_a3_boss", act3_boss1_clear="act3_boss1_clear", wins="win")
    return dict(mean_floor=mean(r["floor"] for r in receipts),
                **{name: sum(r[key] for r in receipts) for name, key in keys.items()})


def paired_progress(baseline, pimc):
    outcome = Counter()
    for before, after in zip(baseline, pimc, strict=True):
        if before["seed"] != after["seed"]:
            raise ValueError("Mismatched paired seed")
        left, right = (before["win"], before["floor"]), (after["win"], after["floor"])
        outcome["better" if right > left else "worse" if right < left else "same"] += 1
    return {key: outcome[key] for key in ("better", "worse", "same")}


def timing(samples):
    return dict(count=len(samples), mean=mean(samples), median=median(samples),
                p95=sorted(samples)[int(0.95 * (len(samples) - 1))],
                min=min(samples), max=max(samples)) if samples else None


def write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", suffix=".tmp",
                            delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "train/v125197.npz")
    parser.add_argument("--output", type=Path, default=RUN / "pimc-eval-v125197-64.json")
    parser.add_argument("--seeds", type=int, default=64, choices=range(1, 193), metavar="1..192")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--turns", type=int, default=1, choices=(1, 2))
    parser.add_argument("--scope", choices=("auto", "broad", "late"), default="auto")
    parser.add_argument("--max-roots-per-fight", type=int, help="Limit PIMC decisions per eligible fight")
    parser.add_argument("--smoke", action="store_true", help="Run one seed and time its first late search")
    parser.add_argument("--smoke-seed", type=int, default=1, choices=range(192), metavar="0..191")
    args = parser.parse_args()
    if args.max_roots_per_fight is not None and args.max_roots_per_fight < 1:
        parser.error("--max-roots-per-fight must be positive")
    checkpoint = args.checkpoint.resolve(strict=True)
    configure_runtime(checkpoint)
    from settings import runtime_host

    with TemporaryDirectory(prefix="sts2-pimc-") as temporary:
        work = Path(temporary)
        staging_host = runtime_host(RUNTIME)
        helper = build_clone_host(work, staging_host)
        initialize_worker(checkpoint, helper, work)
        try:
            started = perf_counter()
            smoke_base, _, visits, _ = run_episode(args.smoke_seed, None, args.turns)
            baseline_seconds = perf_counter() - started
            _, smoke_stats, _, first_search = run_episode(args.smoke_seed, "late", args.turns, single_search=True)
        finally:
            BASE.close()
            CLONE.close()
        smoke = dict(seed=smoke_base["seed"], baseline_seconds=baseline_seconds,
                     eligible_baseline_roots=visits, search_seconds=first_search,
                     restore_ms=timing(smoke_stats.restore_ms), skipped=dict(smoke_stats.skipped),
                     baseline=smoke_base)
        print(json.dumps({"smoke": smoke}), flush=True)
        if first_search is None:
            raise RuntimeError("The smoke seed yielded no validated PIMC decision")
        if args.smoke:
            return
        # Exclude first-use JIT warmup from the per-root cost estimate. Use two
        # eligible fights per seed when budgeting a narrowed search.
        restore = smoke_stats.restore_ms
        warm_search = first_search - max(0.0, max(restore) - median(restore)) / 1000
        projected = {scope: (2 * baseline_seconds + warm_search * visits.get(scope, 0))
                     * args.seeds / args.workers for scope in ("broad", "late")}
        scope = args.scope
        root_limit = args.max_roots_per_fight
        if scope == "auto":
            scope = "late" if projected["broad"] > 12 * 60 else "broad"
            if scope == "late" and projected["late"] > 12 * 60 and root_limit is None:
                search_budget = 12 * 60 * args.workers / args.seeds - 2 * baseline_seconds
                root_limit = max(1, int(search_budget / (2 * warm_search)))
        print(f"Scope {scope}, max roots per fight {root_limit}, "
              f"smoke projections in seconds {projected}", flush=True)
        started = perf_counter()
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                                 initargs=(checkpoint, helper, work)) as pool:
            futures = {pool.submit(evaluate_pair, index, scope, args.turns, root_limit): index
                       for index in range(args.seeds)}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                base, pimc, stats, seconds, _ = result
                print(f"{len(results):2}/{args.seeds} {base['seed']} floors {base['floor']} -> "
                      f"{pimc['floor']} PIMC {stats.decisions}/{stats.switched} changed "
                      f"{seconds:.1f}s {dict(stats.skipped)}", flush=True)
        seconds = perf_counter() - started
        results.sort(key=lambda result: result[0]["seed"])
        baseline, pimc, stats, pair_seconds, retries = zip(*results, strict=True)
        skipped = Counter()
        for item in stats:
            skipped.update(item.skipped)
        summary = dict(
            checkpoint=checkpoint.stem, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            runtime=RUNTIME.name, runtime_sha256=hashlib.sha256(staging_host.read_bytes()).hexdigest(),
            native_actor_sha256=hashlib.sha256(ACTOR_DLL.read_bytes()).hexdigest(),
            act_list="seeded", ascension=10, weights="ema", workers=args.workers, scope=scope,
            max_roots_per_fight=root_limit,
            pilot_seconds=seconds, estimate_seconds=projected, smoke=smoke, rollout_turns=args.turns,
            restore_method="pre-map checkpoint + room action prefix in a persistent staging simulator clone",
            baseline=metrics(baseline), pimc=metrics(pimc), paired_progress=paired_progress(baseline, pimc),
            pair_prefix="observation digests and sampled actions match up to the first switch",
            pair_retries=sum(retries),
            switch_reference="paired sampled baseline action", pair_progress_order=["win", "floor"],
            decisions=sum(s.decisions for s in stats), switches=sum(s.switched for s in stats),
            differs_from_top1=sum(s.differs_from_top1 for s in stats), expanded=sum(s.expanded for s in stats),
            skipped=dict(skipped), restore_ms=timing([ms for s in stats for ms in s.restore_ms]),
            seed_count=len(results), pairs=[dict(baseline=b, pimc=p, decisions=s.decisions,
                                                switches=s.switched, skipped=dict(s.skipped), seconds=t, retries=r)
                                          for b, p, s, t, r in zip(baseline, pimc, stats, pair_seconds,
                                                                   retries, strict=True)],
        )
        write_result(args.output.resolve(), summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "pairs"}), flush=True)


if __name__ == "__main__":
    main()
