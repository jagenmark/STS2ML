"""Pure evidence checks and decision rules for the private PERF-04 crossover."""

from hashlib import file_digest, sha256
import json
import math
import re

from perf04_probe import GRAD_LIMIT


START, BATCH, INTERVAL = 21618, 24576, 128
ORDER = ("A1", "B1", "B2", "A2")
SECONDS, CAP, RESUME, SMOKE = 1800, 512, 4, 3
GIB = 1 << 30
FIELDS = {"command", "seed", "digest", "action", "logp", "value", "macro_v",
          "reward", "next_v", "done", "episode_step"}
LIMITS = dict(private=16, available=3, commit=5, temp=2, disk=13, initial_ram=11, initial_commit=20.5)
HEX = re.compile("[0-9a-f]{64}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def stamp(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    data = path.read_bytes()
    require(not data or data.endswith(b"\n"), f"Partial log {path}")
    return [json.loads(line) for line in data.splitlines()]


def budget(remaining=4, *, pilot=True):
    # Each retained block includes the starting copy, up to 4 periodic
    # publications, a final publication and a second supervised endpoint.
    return dict(reserve=10, retained=remaining * (7 * .1875 + .375),
                pilot=.625 if pilot else 0, code_and_receipts=.25,
                temp_hosts=LIMITS["temp"], two_disk_batches=2 * .875,
                publication=.5, stop_margin=.75)


def resources(sample, *, initial=None):
    json.dumps(sample, allow_nan=False)
    require(not sample["conflicts"], f"Other workload {sample['conflicts']}")
    require(0 <= sample["private"] < LIMITS["private"] and sample["available"] >= LIMITS["available"]
            and sample["commit"] >= LIMITS["commit"], "RAM or commit guard")
    require(sample["temp"] < LIMITS["temp"] and sample["disk"] >= LIMITS["disk"], "Temporary or disk guard")
    if initial:
        require(sample["disk"] >= sum(initial.values()), "Insufficient space for remaining stages")
        require(sample["available"] >= LIMITS["initial_ram"] and sample["commit"] >= LIMITS["initial_commit"]
                and sample["cpu"] <= 25 and sample["graphics"] <= 15, "Machine is not idle or lacks headroom")


def actors(stats, candidate, dll):
    reader = "ResponsePipe" if candidate else "TextIOWrapper"
    require(len(stats) == len({s["pid"] for s in stats}) == 8 and
            all(s["readers"] == [reader] * 3 and s["dll"] == dll
                and s["restores"] >= 0 and HEX.fullmatch(s["replay_sha"]) for s in stats),
            "Wrong actor, reader, lane count or replay audit")


def actor_gate(records, dlls):
    require(len(records) == 6, "Actor gate needs both complete trials")
    reference = []
    for i, row in enumerate(records):
        variant = "AB"[i // 3]
        group = row["actors"]
        require(row["name"] == variant and row["window"] == i % 3 and not row["differences"]
                and row["decisions"] == 24 * 128 and [a["actor"] for a in group] == list(range(8)),
                "Actor mismatch or incomplete coverage")
        stats = [a["perf04"] for a in group]
        actors(stats, variant == "B", dlls[variant])
        menus = [s["menus"] for s in stats]
        require(all(set(m) == {"a", "p", "offsets"} and all(HEX.fullmatch(v) for v in m.values())
                    for m in menus), "Missing action menu or prior")
        hashes = [h for a in group for h in a["hashes"]]
        require(len(hashes) == 24 and all(set(h) == FIELDS and all(HEX.fullmatch(v) for v in h.values())
                                         for h in hashes), "Missing action binding or actor output")
        if variant == "A":
            reference.append((row["ordinal"], hashes, menus))
        else:
            require((row["ordinal"], hashes, menus) == reference[i % 3], "Actor outputs differ")
    return dict(paired_decisions=3 * 24 * 128, digest=stamp(reference))


def check_gradient(probe, *, ordinary=False):
    variant = "ordinary" if ordinary else "gather"
    require(probe["exact_forward"] is True and probe["elements"] > 0
            and all(0 <= probe[key] <= GRAD_LIMIT for key in ("repeat", variant)), "Gradient gate failed")


class Chain:
    """Consume only complete lines. Identical validation during and after a run."""

    def __init__(self, start, hashes, candidate, dll, objective, *, smoke=False, ordinary_gradient=False):
        self.start = start
        self.chain = {v: hashes[f"v{v}.npz"] for v in (start - 1, start)}
        self.candidate, self.dll, self.objective = candidate, dll, objective
        self.smoke = smoke
        self.ordinary_gradient = ordinary_gradient
        self.data = []
        self.bad_ess = 0

    def append(self, r):
        json.dumps(r, allow_nan=False)
        v = self.start + len(self.data)
        require(r["version"] == r["rollout_id"] == v and r["behavior_version"] == v - 1
                and r["behavior_sha"] == self.chain[v - 1] and HEX.fullmatch(r["sha"])
                and HEX.fullmatch(r["minibatch_order_sha256"]), f"Broken policy chain at {v}")
        require(r["unique"] == r["combat_decisions"] + r["macro_decisions"] == BATCH
                and r["horizon"] == r["minibatch"] == 1024 and r["epochs"] == 2
                and r["optimizer_steps"] == 48 and r["ema_steps"] == (v + 1) * 48
                and r["learning_rate"] == .00005 and r["gamma"] == 1 and r["gae_lambda"] == .95
                and r["learner_fast_packed"] and "pacing_wait_seconds" not in r
                and all(math.isfinite(r[k]) for k in ("gradient_norm_max", "policy_grad_norm", "value_grad_norm",
                                                       "entropy", "loss_mean", "hl_gauss_loss")),
                f"Training settings or metrics at {v}")
        require(not any(r[k] for k in ("segment_restore_resets", "replay_save_capture_failures",
                                       "replay_save_restore_failures")), f"Replay failure at {v}, preserve segment log")
        require(r["dispatch"] <= r["barrier"] <= r["learner_start"] < r["learner_end"]
                and (not self.data or self.data[-1]["learner_end"] <= r["learner_start"]),
                "Invalid clocks")
        require(0 <= r["shared_shards"] <= 8 and 0 < r["shard_bytes"] <= .875 * GIB, "Unbudgeted shards")
        actors(r["perf04"], self.candidate, self.dll)
        panels = (["publisher"] + ["reader"] * 7) if self.candidate else ["private"] * 8
        require(sorted(r["actor_panel_status"]) == panels and
                (r["learner_gather_plans"] >= 48 if self.candidate and not self.ordinary_gradient else r["learner_gather_plans"] == 0),
                f"Panel or gather mismatch at {v}")
        if "next_prefetch_ready" in r:
            require(self.candidate and (v + 1) % INTERVAL and
                    0 <= r["next_prefetch_ready"] <= r["next_prefetch_submitted"] <= 8 - r["next_prefetch_deferred"]
                    and r["next_prefetch_deferred"] >= 0, "Invalid early reads")
        if v == self.start or (v + 1) % 16 == 0 or "behavior_logp_max_error" in r:
            require(0 <= r["behavior_logp_max_error"] <= .0005
                    and 0 <= r["behavior_value_max_error"] <= .001
                    and 0 <= r["behavior_macro_value_max_error"] <= .001, "Behavior parity failed")
        require(("clip_reference" in r) == (self.objective == "learner"), "Wrong clipping objective")
        if "clip_reference" in r:
            q = r["clip_reference"]
            require(q["learner"] == v and q["actor"] == v - 1 and q["rows"] == BATCH
                    and 0 < q["seconds"] < r["update_seconds"] and 0 <= q["outside"] <= 1
                    and 0 < q["minimum"] <= q["mean"] <= q["maximum"]
                    and .60 <= q["relative_ess"] <= 1.00001, "Invalid reference receipt")
            self.bad_ess = self.bad_ess + 1 if q["relative_ess"] < .80 else 0
            require(self.bad_ess < 3, "Three low ESS updates")
        if self.smoke:
            check_gradient(r["perf04_gradient"], ordinary=self.ordinary_gradient)
        self.chain[v + 1] = r["sha"]
        self.data.append(r)

    def finish(self, end, loaded, *, timed):
        require(self.data and end == self.start + len(self.data)
                and loaded["generation"] == self.start and loaded["ema_steps"] == self.start * 48
                and min(loaded["adam"], loaded["prefight_adam"], loaded["shadow"]) > 0, "Incomplete resume")
        if self.candidate:
            require(all("next_prefetch_ready" in r or (r["version"] + 1) % INTERVAL == 0
                        for r in self.data[:-1]), "Missing early read instrumentation")
        if timed:
            require(end // INTERVAL - self.start // INTERVAL >= 2 and end < START + CAP,
                    "Insufficient rotation or generation cap reached")
            require(sum(r["prefight_rows"] for r in self.data) > 0 and
                    sum(s["restores"] for s in self.data[-1]["perf04"]) > 0, "Missing pre-fight or replay coverage")
            if self.candidate:
                require(any(r.get("next_prefetch_ready", 0) for r in self.data), "Early reads inactive")


def background(samples, begin, end):
    covered = busy = 0.
    for a, b in zip(samples, samples[1:]):
        seconds = b["t"] - a["t"]
        require(seconds > 0, "Non-monotone monitoring clock")
        duration = min(end, b["t"]) - max(begin, a["t"])
        if duration > 0 and seconds <= 3 and b["tree_cpu"] >= a["tree_cpu"]:
            other = b["busy_cpu"] - a["busy_cpu"] - (b["tree_cpu"] - a["tree_cpu"])
            covered += duration
            busy += max(0., other) * duration / seconds
    return dict(coverage=covered / (end - begin), other_cores=busy / covered if covered else None)


def crossover(blocks):
    """Match complete warm positions across all four arms, including saves and diagnostics."""
    require(list(blocks) == list(ORDER), "Wrong crossover order")
    n = min(len(blocks[tag]["metrics"]) for tag in ORDER)
    require(n >= 3, "No matched intervals")
    report = {}
    orders = None
    for tag, block in blocks.items():
        data, samples, wall = block["metrics"], block["samples"], block["wall"]
        current = [r["minibatch_order_sha256"] for r in data[:n]]
        require(orders is None or orders == current, "Unmatched minibatches")
        orders = current
        begin, end = data[1]["learner_start"], data[n-1]["learner_start"]
        require(wall >= SECONDS and 0 < end - begin < wall, "Incomplete elapsed clock")
        report[tag] = dict(
            seconds=wall, updates=len(data), full_dps=len(data) * BATCH / wall,
            warm_dps=(n-2) * BATCH / (end-begin), warm_seconds=end-begin,
            disk_shards=sum(8-r["shared_shards"] for r in data),
            prefetch={k: sum(r.get("next_prefetch_" + k, 0) for r in data)
                      for k in ("ready", "submitted", "deferred")},
            restores=sum(s["restores"] for s in data[-1]["perf04"]),
            replay_digest=stamp([s["replay_sha"] for s in data[-1]["perf04"]]),
            max_logp_error=max(r.get("behavior_logp_max_error", 0) for r in data),
            **background(samples, begin, end))
    gains = {}
    for pair in ("1", "2"):
        a, b = report["A"+pair], report["B"+pair]
        load = (min(a["coverage"], b["coverage"]) > .9 and max(a["other_cores"], b["other_cores"]) <= 2
                and abs(a["other_cores"] - b["other_cores"]) <= .75)
        gains[pair] = dict(load_ok=load, full_pct=100*(b["full_dps"]/a["full_dps"]-1),
                           warm_pct=100*(b["warm_dps"]/a["warm_dps"]-1))
    eligible = all(g["load_ok"] and min(g["full_pct"], g["warm_pct"]) > 0 for g in gains.values())
    return dict(warm_intervals=n-2, blocks=report, by_order=gains,
                decision="request_separate_review" if eligible else "retain_saved_settings")
