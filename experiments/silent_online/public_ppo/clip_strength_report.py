"""Verify the frozen REG-02 hour pair and its CPU receipts. No launch or model change."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from clip_reference_cost import read, rows, single
from clip_strength import BLOCK, FIRST, GROUP, SECONDS, SEEDS, START, Window, compare, finite
from decision_report import load_panel
from frozen_win_audit import check_standard, same
from policy_pilot import MAIN, digest
from win_trend import counts

SOURCE_ID = "40a13cb646a60db8d8f6de12e4bf80fafc6c272aaa54a5d4f2f8a0015f2a522a"
GIB = 1 << 30
EVAL_FILES = ("decision_panel.py", "ppo_actor.py", "rollout.py", "schema13_features.py",
              "schema13_native.py", "policy_options.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_window(data, arm, sources, result):
    window = Window(arm, sources)
    ends = [window.append(r) for r in data]
    endpoint = window.result()
    n = endpoint["updates"]
    require(result["endpoint"] == endpoint and result["tag"] == arm and result["complete"],
            "Unexpected eligible weights")
    require(result["last"] == ends[n-1] <= SECONDS < ends[n] == result["after"],
            "Cutoff did not straddle the chosen endpoint")
    return window, endpoint


def timing(selected):
    """Descriptive timing only. Exclude first dispatch for phase means."""
    warm = selected[1:]
    return dict(
        observations=len(warm),
        diagnostic_updates=sum("behavior_logp_max_error" in r for r in warm),
        learner_mean_s=mean(r["learner_end"]-r["learner_start"] for r in warm),
        actor_mean_s=mean(r["barrier"]-r["dispatch"] for r in warm),
        before_mean_s=mean(r["learner_timing_seconds"]["before"] for r in warm),
        prepass_mean_s=mean(r.get("clip_reference", {}).get("seconds", 0.) for r in warm),
        epochs_mean_s=mean(r["learner_timing_seconds"]["epochs"] for r in warm),
        clip_wait_mean_s=mean(r["learner_submission_seconds"]["clip_and_wait"] for r in warm),
        cache_releases=sum("learner_cache_release_seconds" in r for r in warm),
        learner_last=sum(x["learner_end"] > y["barrier"] for x, y in zip(warm, warm[1:])),
    )


def training(base, arm, plan):
    trial = base / arm
    train = trial / "train"
    result = read(base / f"{arm}-result.json")
    finite(result)
    metrics, episodes = single(train, "metrics-*.jsonl"), single(train, "episodes-*.jsonl")
    require(digest(metrics) == result["metrics"] and digest(episodes) == result["events"],
            "Training logs changed")
    data = rows(metrics)
    window, endpoint = verify_window(data, arm, plan["source"], result)
    n = endpoint["updates"]
    v = endpoint["version"]
    for i in (v-1, v):
        require(digest(base / ("selected-" + arm) / f"v{i}.npz") == window.chain[i],
                "Selected pair changed")
    highest = max(window.chain)
    require(set(result["hashes"]) == {str(j) for j in window.chain if j in (START, highest) or j % 512 == 0},
            "Unexpected saved boundaries")
    for key, hashes in result["hashes"].items():
        j = int(key)
        marker = train / f"boundary-{j}.json"
        require(digest(marker) == hashes["marker"] and digest(train / f"opt-{j}.pt") == hashes["optimizer"],
                "Checkpoint digest changed")
        saved = read(marker)
        require(saved["version"] == j and len(saved["actors"]) == 12 and saved["marks"][-1] == j,
                "Invalid boundary")
        for role, k in (("current", j), ("previous", j-1)):
            require(saved["weights"][role] == {"version": k, "sha256": window.chain[k]}
                    and digest(train / f"v{k}.npz") == window.chain[k], "Checkpoint pin changed")
    for name in ("protocol.json", f"boundary-{START}.json", f"opt-{START}.pt",
                 f"v{START-1}.npz", f"v{START}.npz"):
        require(digest(train / name) == plan["source"][name], "Initial state changed")
    segments = rows(trial / "segments.jsonl")
    require([r["event"] for r in segments] == ["supervisor", "start", "boundary_requested", "end"],
            "Unexpected segment history")
    first, _, request, end = segments
    same(first, dict(generation=START, checkpoint_every=512, schema=13, commit_smith=True,
                     act1_elite_bonus=0., available_gib=3., private_gib=16., inference="native"),
         ("generation", "checkpoint_every", "schema", "commit_smith", "act1_elite_bonus",
          "available_gib", "private_gib", "inference"))
    require(request["reason"] == end["reason"] == "user" and end["returncode"] == 0 and not end["emergency"]
            and end["end_generation"] == highest and end["start_generation"] == START,
            "Unexpected stop")
    argv = read(base / f"{arm}-argv.json")
    flags = argv["cmd"]
    require(Path(flags[3]).parent == base.parent / arm and Path(flags[4]) == trial
            and "--continue" not in flags and "--previous-runtime" not in flags
            and flags[flags.index("--max-restarts")+1] == "0"
            and flags[flags.index("--resume-generation")+1] == str(START)
            and Path(flags[flags.index("--resume-from")+1]) == MAIN, "Incorrect private resume")
    pre = argv["preflight"]
    require(len(set(result["actors"])) == 8 and pre["disk_gib"] >= (12.25 if arm == "A" else 11.80)
            and pre["available_gib"] >= 11 and pre["commit_free_gib"] >= 20.5
            and not any(pre["before"][k] for k in ("learner", "game", "dotnet", "evaluations"))
            and min(pre["cpu_load"]) <= 25
            and all(rate <= 15 for row in pre["graphics"] for key, rate in row.items()
                    if not key.startswith("Video")), "Invalid preflight")
    mem = rows(trial / "ram.jsonl")
    minima = result["min_free"]
    require(minima[0] >= 10.72 and minima[1] >= 2.7 and minima[2] >= 3.2 and
            max(r["private"] for r in mem)/GIB == result["peak_private"], "Resource guard failed")
    status = Counter()
    with episodes.open("rb") as stream:
        for line in stream:
            status[json.loads(line)["status"]] += 1
    require(not status["host_error"] and status == result["episodes"], "Host or episode check failed")
    selected = data[:n]
    orders = [r["minibatch_order_sha256"] for r in selected]
    summary = dict(endpoint=endpoint, elapsed=result["last"], next_elapsed=result["after"],
                   warm=timing(selected), preflight_gib=[pre[k] for k in ("disk_gib", "available_gib", "commit_free_gib")],
                   decisions_per_second=endpoint["decisions"]/SECONDS,
                   process_seconds=end["seconds"], started=argv["started"], finished=result["finished"],
                   min_disk_gib=minima[0], min_ram_gib=minima[1], min_commit_gib=minima[2],
                   peak_private_gib=result["peak_private"], disk_shards=result["disk_shards"],
                   metrics_sha=result["metrics"], episodes_sha=result["events"], boundaries=result["hashes"],
                   order_sha=hashlib.sha256("".join(orders).encode("ascii")).hexdigest(),
                   first_combat=selected[0]["combat_decisions"], max_grad_all=result["max_gradient"],
                   median_preclip_gradient=median(r["gradient_norm_max"] for r in selected),
                   step_limits=sum(r["step_limits"] for r in selected),
                   combat_decisions=sum(r["combat_decisions"] for r in selected),
                   mean_update_s=sum(r["update_seconds"] for r in selected)/n)
    if arm == "B":
        prepass = [r["clip_reference"] for r in data]
        ess = [r["relative_ess"] for r in prepass]
        require(result["min_ess"] == min(ess), "ESS check failed")
        summary.update(min_ess_all=min(ess), below_80_all=sum(e < .8 for e in ess),
                       max_weight_all=max(r["maximum"] for r in prepass),
                       min_weight_all=min(r["minimum"] for r in prepass),
                       median_ess=median(ess[:n]), mean_prepass_s=sum(r["seconds"] for r in prepass[:n])/n)
    return summary, orders, (flags[:3]+flags[5:], argv["env"], first)


def double_check(rows_a, rows_b, result):
    flags = [dict((r["seed"], r["win"]) for r in games) for games in (rows_a, rows_b)]
    require(len(flags[0]) == SEEDS and flags[0].keys() == flags[1].keys(), "Different seed sets")
    table = Counter((a, flags[1][k]) for k, a in flags[0].items())
    require([table[pair] for pair in ((False, False), (False, True), (True, False), (True, True))]
            == [result[k] for k in ("neither", "gained", "lost", "both")], "Discordance mismatch")


def evaluation(base, arm, report, design, source, *, directory="eval"):
    select = report["endpoint"]
    model = base / ("selected-"+arm) / f"v{select['version']}.npz"
    require(design["endpoints"][arm] == select, "Different endpoint in evaluation plan")
    games, proofs = [], []
    for first in range(FIRST, FIRST+SEEDS, GROUP):
        folder = base / directory / f"{arm}-{first}"
        cfg, panel = load_panel(folder)
        check_standard(cfg, "ema")
        expected = dict(checkpoint_sha256=select["current"], checkpoint=str(model), lanes=2, block=BLOCK,
                        seed_start=first, seeds=GROUP, action_selection={"sample": [1., 1.]},
                        host_sha256=design["host"], actor_dll_sha256=design["dll"],
                        runtime_sha256=source["source"]["runtime.json"],
                        source={k: source["code"]["A"][k] for k in EVAL_FILES})
        same(cfg, expected, expected)
        require("swap" not in cfg and len(list(folder.glob("sample-*.json"))) == GROUP//BLOCK,
                "Incorrect evaluation group")
        proofs.append(digest(folder / "manifest.json"))
        for index in range(first, first+GROUP, BLOCK):
            proofs.append(digest(folder / f"sample-{index:07d}.json"))
        games.extend(panel["sample"])
    finite(games)
    digits = "".join(str(sum(counts(r))-1) for r in games)
    totals = [sum(counts(r)[j] for r in games) for j in range(6)]
    require(totals == [sum(int(c) >= j for c in digits) for j in range(6)], "Invalid stage ordering")
    report.update(counts=totals, caps=sum(r["status"] == "step_limit" for r in games),
                  stages=digits, eval_sha=hashlib.sha256("".join(proofs).encode("ascii")).hexdigest())
    return games


def audit(base):
    plan = read(base / "plan.json")
    parent = base.parent
    require(digest(parent/"manifest.json") == plan["frozen_manifest"] == SOURCE_ID,
            "Changed source tree manifest")
    source = read(parent/"manifest.json")
    require(plan["source"] == source["source"] and plan["order"] == ["A", "B"]
            and plan["seconds"] == SECONDS and plan["pairs"] == SEEDS and plan["first"] == FIRST,
            "Different design")
    design = read(base/"eval/design.json")
    require(design["plan"] == digest(base/"plan.json") and design["first"] == FIRST and design["n"] == SEEDS
            and design["dll"] == source["templates"]["mapped/trial8.dll"]
            and design["host"] == source["source"]["Sts2Headless.dll"]
            and design["evaluator"] == source["code"]["A"]["decision_panel.py"]
            and design["weights"] == "ema" and design["lanes"] == 2, "Evaluation protocol mismatch")
    a, left, before = training(base, "A", plan)
    b, right, after = training(base, "B", plan)
    common = min(len(left), len(right))
    require(before == after and left[:common] == right[:common], "Different settings or shuffles")
    old = evaluation(base, "A", a, design, source)
    new = evaluation(base, "B", b, design, source)
    result = compare(old, new)
    double_check(old, new, result)
    conditions = read(parent / "strength-conditions.json")
    finite(conditions)
    budget = conditions["B_budget"]
    require(budget["free"] >= budget["required"] and
            budget["required"] == 10 + (2.25 - budget["assigned_A"]) + budget["logs"]
            and b["preflight_gib"][0] >= budget["required"], "Missing allowance for temporary logs")
    return dict(plan=plan, evaluation=design, A=a, B=b, common_orders=common, primary=result,
                conditions=conditions,
                draws=20_000, bootstrap_seed=17664)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = audit(args.base.resolve(strict=True))
    print(json.dumps(result["primary"], indent=2))
    if args.out:
        if args.out.resolve().is_relative_to(MAIN.parent) or args.out.suffix != ".json":
            cli.error("Use a new report file outside the main run")
        with args.out.open("x", encoding="utf-8") as file:
            file.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
