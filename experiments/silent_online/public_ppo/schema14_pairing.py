"""ARCH-09 link to card_branch_pilot. Only --replay-prefixes launches one historical host."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import strategy_cases as cases
import strategy_probe as probe
from strategy_cases import require


ARTIFACTS = cases.REPO / "artifacts"
PILOT = ARTIFACTS / "card-branches-v10941"
CHECKPOINT = ARTIFACTS / "public-ppo-schema13-v114-main/train/v10941.npz"
RUNTIME = ARTIFACTS / "public-ppo-schema11-v114-parity4-staging"
DLL = ARTIFACTS / "public-ppo-schema13-fp32/schema13_actor.dll"
IDENTITY = dict(
    checkpoint="723084d2093307911ca9cbfb8c9cca0c5b42d68e571ef063d27e5db1a376044c",
    runtime="3b44a04a0b5467a8d2892e66ab81811a16eae0cd44f314b902a4be12da4d3f8a",
    dll="e704205bab84e58023ae5032219420a73bb665b68383923ef96e75e063530990",
    branches="0a7de3d71e83720e956977f42a146c7371d97ea5985fad3e3ad6a1bff698b5ce",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def roots():
    digest = hashlib.sha256()
    rows = []
    for i in range(24):
        data = (PILOT / f"seed-{i:03}.json").read_bytes()
        digest.update(hashlib.sha256(data).digest())
        r = json.loads(data)
        require(r["status"] == "complete" and r["index"] == i and r["seed"] == f"CARDPILOT10941_{i:06}"
                and r["reward"] == 1 + i % 3 and r["checkpoint_sha256"] == IDENTITY["checkpoint"]
                and len(r["actions"]) == len(set(r["actions"])) == len(r["outcomes"]) == 4
                and r["actions"][-1] == "skip_card_reward", "Unexpected pilot root")
        for arm in r["outcomes"]:
            require(len(arm) == 2 and all(type(o["win"]) is bool and type(o["a1"]) is bool
                    and (not o["win"] or o["a1"]) and 0 < o["steps"] <= 3000 for o in arm),
                    "Incomplete branch pair")
        rows.append(r)
    require(digest.hexdigest() == IDENTITY["branches"], "Changed historical branch archive")
    return rows


def verify_observation(root, state):
    # These three fields are public actor memory and features added by Rollout.features.
    observation = {k: v for k, v in state.items() if k not in ("macro_context", "root_signals", "observed_history")}
    raw = json.dumps(observation, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(hashlib.sha256(raw).hexdigest() == root["digest"], "Changed host observation")
    require(state["decision"] == "card_reward" and state["context"]["act"] == 1
            and state["can_skip"] and not state.get("reward_alternatives")
            and [c["index"] for c in state["cards"]] == [0, 1, 2]
            and [c["id"] for c in state["cards"]] == root["actions"][:3]
            and all(state["player"][k] == root[k] for k in ("hp", "deck", "relics")),
            "Changed player or menu")


def reward_input(game):
    """Keep the original encoder and legal menu, including the actor's public memory."""
    encode = game._encode
    state = None

    def remember(view, *args, **kwargs):
        nonlocal state
        state = dict(view, observed_history=view["observed_history"].export())
        return encode(view, *args, **kwargs)

    game._encode = remember
    try:
        ticket, row = game.features(include_teacher=False)
    finally:
        game._encode = encode
    require(state is not None, "Missing reward input")
    return ticket, row, state


def prefix(game, weights, root, guard):
    """Replay the pilot prefix only. Collect the encoder input before the forced action."""
    import numpy as np
    from numeric import infer_np
    from ppo_actor import distribution

    rng = np.random.default_rng([10941, root["index"], 0])
    count = 0
    guard()
    game.reset(root["seed"])
    for step in range(3000):
        guard()
        act, floor, *_ = game.progress()
        require(act == 1 and game.phase != "game_over", "Ended before the pilot offer")
        if game.phase == "card_reward":
            ticket, row, state = reward_input(game)
        else:
            ticket, row = game.features(include_teacher=False)
        logits = infer_np(weights, [row], borrow=True)
        p = distribution(logits[0, :len(row[1])])
        if game.phase == "card_reward" and len(p) > 1:
            count += 1
            if count == root["reward"]:
                verify_observation(root, state)
                legal = [(a.kind, a.args) for a in game._pending[1]]
                expected = [("select_card_reward", {"card_index": j}) for j in range(3)]
                require(legal == expected + [("skip_card_reward", {})] and floor == root["floor"]
                        and game._game._observation_digest() == root["digest"]
                        and np.array_equal(p, root["probability"]), "Pilot replay mismatch")
                return dict(index=root["index"], steps=step, state=state, wire=probe.digest_row(row))
        game.step(ticket, int(rng.choice(len(p), p=p)))
    raise ValueError("Prefix step limit")


def replay(path):
    import psutil
    start = time.monotonic()

    next_check = 0

    def guard():
        nonlocal next_check
        require(time.monotonic() - start < 480, "Prefix replay budget reached")
        if time.monotonic() < next_check:
            return
        next_check = time.monotonic() + 1
        require(not any((p.info["name"] or "").lower() == "league of legends.exe"
                        for p in psutil.process_iter(["name"])), "Game active")

    guard()
    require(not path.exists() and not path.resolve().is_relative_to(cases.REPO)
            and shutil.disk_usage(path.parent).free > 11 * 2**30, "Use a fresh external output with space")
    require(sha(CHECKPOINT) == IDENTITY["checkpoint"] and sha(RUNTIME / "runtime.json") == IDENTITY["runtime"]
            and sha(DLL) == IDENTITY["dll"] and cases.SOURCE.is_dir(), "Missing or changed replay dependency")
    historical = roots()
    probe.offline_process()
    # The historical pre-SMITH pilot used the original DLL, runtime and default menu rules.
    os.environ.pop("PUBLIC_COMMIT_SMITH", None)
    os.environ.update(PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_DLL=str(DLL),
                      PUBLIC_PATCH_RUNTIME=str(RUNTIME), PUBLIC_MODEL_WIDTH="256",
                      PUBLIC_MODEL_HEADS="8", PUBLIC_MODEL_LAYERS="4", DOTNET_TieredCompilation="0",
                      DOTNET_PROCESSOR_COUNT="1")
    from policy_options import ACTIVE
    from ppo_actor import evaluation_weights
    from rollout import Rollout, host, runtime_manifest
    require(not ACTIVE and sha(host) == runtime_manifest["files"][host.relative_to(RUNTIME).as_posix()],
            "Different historical host or policy options")
    weights = evaluation_weights(CHECKPOINT, "ema")
    next_check = 0
    guard()
    with tempfile.TemporaryDirectory(dir=path.parent) as temp, closing(
            Rollout(Path(temp) / "host", act_list="seeded")) as game:
        psutil.Process(game._game.process.pid).nice(psutil.IDLE_PRIORITY_CLASS)
        entries = [prefix(game, weights, root, guard) for root in historical]
    guard()
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(dict(identity=IDENTITY, entries=entries), out, allow_nan=False)
    print("Matched", len(entries), "pilot roots in", round(time.monotonic() - start, 1), "seconds")


def stable_top(logits):
    import numpy as np
    require(logits.shape == (6, 4) and np.isfinite(logits).all(), "Require all aligned displays")
    winner = int(logits[0].argmax())
    return winner if (logits[:, winner] > np.delete(logits, winner, axis=1).max(1)).all() else None


def comparison(root, predictions):
    """Take the original winner against skip or its best card. Never select by outcomes."""
    logits = predictions["baseline"]
    winner = stable_top(logits)
    if winner is None:
        return None
    other = 3 if winner != 3 else int(logits[0, :3].argmax())
    switches = {name: stable_top(predictions[name]) == other for name in ("context", "candidate")}
    a, b = [root["outcomes"][i] for i in (winner, other)]
    outcomes = {k: [int(y[k]) - int(x[k]) for x, y in zip(a, b, strict=True)] for k in ("win", "a1")}
    return dict(outcomes, switches=switches, top_skip=winner == 3)


def paired_counts(rows):
    results = [r for r in rows if r is not None]
    stats = dict(roots=len(rows), stable=len(results), top_skip=sum(r["top_skip"] for r in results))
    for arm in ("context", "candidate"):
        changed = [r for r in results if r["switches"][arm]]
        stats[arm] = dict(stable_switches=len(changed), alternative_won_both=sum(r["win"] == [1, 1]
                                                                              for r in changed))
    for k in ("win", "a1"):
        pairs = [r[k] for r in results]
        delta = [v for pair in pairs for v in pair]
        stats[k] = dict(alternative_won=delta.count(1), top_won=delta.count(-1), tied=delta.count(0),
                        alternative_both=pairs.count([1, 1]), top_both=pairs.count([-1, -1]),
                        split=pairs.count([1, -1]) + pairs.count([-1, 1]))
    return stats


def paired_report(path, score):
    import numpy as np
    import schema13_model as model
    capture = json.loads(path.read_bytes())
    require(capture["identity"] == IDENTITY and sha(CHECKPOINT) == IDENTITY["checkpoint"],
            "Wrong historical capture")
    with np.load(CHECKPOINT, allow_pickle=False) as archive:
        weights = model.load_weights(archive, ema=True)
    records = roots()
    errors = []
    for r, entry in zip(records, capture["entries"], strict=True):
        state = entry["state"]
        verify_observation(r, state)
        keys, _, row = cases.encode(state)
        require(entry["index"] == r["index"] and probe.digest_row(row) == entry["wire"]
                and keys == r["actions"][:3] + ["skip"], "Changed encoder or action links")
        p = probe.distribution(model.infer_numpy(weights, [row])[0].astype(np.float64))
        error = float(abs(p - r["probability"]).max())
        require(error <= 2e-5 and p.argmax() == np.argmax(r["probability"]), "Historical EMA mismatch")
        errors.append(error)
    # Verify the full join before consulting any outcomes.
    predicted = [score(entry["state"]) for entry in capture["entries"]]
    result = dict(identity=IDENTITY, max_historical_p_error=max(errors), branches=len(records) * 8,
                  prefix_steps=sum(e["steps"] for e in capture["entries"]))
    for mode in ("ema", "raw"):
        rows = [comparison(r, z[mode]) for r, z in zip(records, predicted, strict=True)]
        result[mode] = dict(discovery=paired_counts(rows[:12]), holdout=paired_counts(rows[12:]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-prefixes", required=True, type=Path, help="Fresh private output path")
    replay(parser.parse_args().replay_prefixes)
