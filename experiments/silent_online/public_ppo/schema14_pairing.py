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


def observation_digest(state):
    # These three fields are public actor memory and features added by Rollout.features.
    observation = {k: v for k, v in state.items() if k not in ("macro_context", "root_signals", "observed_history")}
    raw = json.dumps(observation, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def verify_observation(root, state):
    require(observation_digest(state) == root["digest"], "Changed host observation")
    require(state["decision"] == "card_reward" and state["context"]["act"] == 1
            and state["can_skip"] and not state.get("reward_alternatives")
            and [c["index"] for c in state["cards"]] == [0, 1, 2]
            and [c["id"] for c in state["cards"]] == root["actions"][:3]
            and all(state["player"][k] == root[k] for k in ("hp", "deck", "relics")),
            "Changed player or menu")


def check_archive():
    """Test the old actor on its own public menus before considering a prefix replay."""
    probe.offline_process()
    os.environ.update(PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_DLL=str(DLL))
    import numpy as np
    import schema13_model as model

    folder = CHECKPOINT.parent.parent / "ema-eval/v10941"
    macro, choices = folder / "macro-states.json", folder / "choices.json"
    require(sha(CHECKPOINT) == IDENTITY["checkpoint"] and sha(DLL) == IDENTITY["dll"]
            and sha(macro) == "bbf0129c25363315978117bd8a049f940ccc8ab59e6cfdaf88194944e701f397"
            and sha(choices) == "ed16ed3bac6b6e21e2d1a088fff5f30cc085f836ffa0215b6c5457a2f1b6d1f7",
            "Changed v10941 archive or policy")
    with np.load(CHECKPOINT, allow_pickle=False) as archive:
        weights = model.load_weights(archive, ema=True)
    receipts = json.loads(choices.read_bytes())
    expected = {r["digest"] for r in roots()}
    errors = []
    matches = 0
    for item in json.loads(macro.read_bytes()):
        state = item["state"]
        if state["decision"] != "card_reward":
            continue
        matches += observation_digest(state) in expected
        ids = [card["id"] for card in state["cards"]]
        if len(set(ids)) != 3 or len(ids) != 3 or not state["can_skip"] or state.get("reward_alternatives"):
            continue
        record, = (r for r in receipts[item["seed"]]["card_reward"] if r["act"] == item["act"]
                   and ids == [c["id"] for c in r["cards"]])
        _, _, row = cases.encode(state)
        p = probe.distribution(model.infer(weights, [row])[0].astype(np.float64))
        q = probe.distribution(model.infer_numpy(weights, [row])[0].astype(np.float64))
        require(p.max() == record["max_probability"] and abs(p - q).max() <= 2e-5,
                "Historical actor or reference drift")
        errors.append(float(abs(p - q).max()))
    return dict(exact_archived_maxima=len(errors), max_numpy_error=max(errors), matching_pilot_digests=matches)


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
    return dict(outcomes, switches=switches, top_skip=winner == 3, winner=winner, other=other)


def uncertainty(pairs):
    """Exploratory paired differences, resampling whole roots after averaging repeats."""
    import numpy as np
    if len(pairs) < 2:
        return None
    means = np.mean(pairs, axis=1)
    draws = np.random.default_rng(1409).choice(means, (20000, len(means))).mean(1)
    loo = (means.sum() - means) / (len(means) - 1)
    return dict(mean=float(means.mean()), bootstrap95=np.quantile(draws, [.025, .975]).tolist(),
                leave_one_out=[float(loo.min()), float(loo.max())])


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
                        split=pairs.count([1, -1]) + pairs.count([-1, 1]), uncertainty=uncertainty(pairs))
    return stats


def paired_report(path, score):
    import numpy as np
    import schema13_model as model
    data = path.read_bytes()
    capture = json.loads(data)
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
    result = dict(identity=IDENTITY, capture_sha256=hashlib.sha256(data).hexdigest(),
                  max_historical_p_error=max(errors), branches=len(records) * 8,
                  prefix_steps=sum(e["steps"] for e in capture["entries"]))
    for mode in ("ema", "raw"):
        rows = [comparison(r, z[mode]) for r, z in zip(records, predicted, strict=True)]
        repeated = []
        for root, entry, row, logits in zip(records, capture["entries"], rows, predicted, strict=True):
            if row is None or row["win"] != [1, 1]:
                continue
            i, j = row["winner"], row["other"]
            margins = {}
            for name, z in logits[mode].items():
                gap = z[:, i].astype(np.float64) - z[:, j]
                margins[name] = [float(gap.min()), float(gap.max())]
            repeated.append(dict(index=root["index"], wire=entry["wire"], floor=root["floor"], hp=root["hp"],
                                 winner=root["actions"][i], alternative=root["actions"][j], margins=margins))
        result[mode] = dict(discovery=paired_counts(rows[:12]), holdout=paired_counts(rows[12:]),
                            repeated_win_losses=repeated)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-archive", action="store_true", help="Native CPU scoring only, no game host")
    mode.add_argument("--replay-prefixes", type=Path, help="Launch one host and write a fresh private output")
    args = parser.parse_args()
    if args.check_archive:
        print(json.dumps(check_archive(), allow_nan=False))
    else:
        replay(args.replay_prefixes)
