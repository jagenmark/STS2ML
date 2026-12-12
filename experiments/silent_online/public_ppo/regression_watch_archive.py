"""Build the small RL-04 validation input from three closed, local archives."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from regression_watch import STAGES, WIDTH


ROOT = Path(__file__).resolve().parents[3]
# Locked in 2a23598. No discovery of runs or substitution of checkpoints.
COHORTS = {
    10: (1755, 47261, (15476, 38687, 41373, 42309)),
    11: (125443, 167769, (128326, 131975, 135635, 137963, 141320, 142355,
                         144388, 150708, 157050, 160638, 164335, 167700)),
    12: (0, 9345, (3110, 6191, 9119)),
}
QUARTER = WIDTH // 4
SEEDS = 192


class Sources:
    """Fingerprint complete named files, including any superseded log tails."""

    def __init__(self, base):
        self.base = base
        self.sha = hashlib.sha256()
        self.bytes = 0

    def read(self, path):
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Expected an ordinary archive file: {path}")
        size = path.stat().st_size
        self.bytes += size
        if self.bytes > 512 * 2**20:
            raise ValueError("Exceeded the extraction read budget")
        data = path.read_bytes()
        if len(data) != size:
            raise ValueError(f"Archive changed during validation: {path}")
        self.sha.update(path.relative_to(self.base).as_posix().encode() + b"\0")
        self.sha.update(hashlib.sha256(data).digest())
        return data


def segments(folder, start, stop):
    paths = {}
    for path in folder.glob("metrics-*-*.jsonl"):
        v = int(path.name.split("-")[1])
        if start <= v < stop and path.stat().st_size:
            if v in paths:
                raise ValueError(f"Ambiguous log start at v{v}")
            paths[v] = path
    if start not in paths:
        raise ValueError(f"Missing log at v{start}")
    bounds = sorted(paths) + [stop]
    for a, b in zip(bounds, bounds[1:]):
        yield a, b, paths[a]


def prefix(raw, a, b):
    # A resumed segment replaces older rows starting at its own boundary.
    last = a
    for line in raw.splitlines():
        row = json.loads(line)
        v = row["version"]
        if type(v) is not int or v < last:
            raise ValueError(f"Unordered receipts in segment v{a}")
        if v >= b:
            break
        last = v
        yield row


def counts(e):
    """Match win_trend.counts without importing the learner or NumPy."""
    act, floors, win = e["act"], e["floors"], e["win"]
    if (type(act) is not int or act not in (1, 2, 3) or type(win) is not bool
            or e["a1"] is not (act >= 2) or e["a2"] is not (act >= 3)
            or len(floors) != 3 or any(type(f) is not int or f < 0 for f in floors)
            or e["act_floor"] != floors[act-1] or (act != 3 and (win or floors[2]))
            or e["seed"] != e["source"] or e["start_floor"] != 1
            or e.get("replay_kind") or e.get("replayed")
            or type(e["steps"]) is not int
            or not (e["status"] == "terminal" and 0 < e["steps"] <= 3000 or
                    e["status"] == "step_limit" and e["steps"] == 3000 and not win)):
        raise ValueError(f"Invalid fresh receipt at v{e.get('version')}")
    return (1, e["a1"], e["a2"], win or floors[2] >= 15, win or floors[2] >= 16,
            win, e["status"] == "step_limit")


def training(source, schema, folder, seen):
    start, stop, _ = COHORTS[schema]
    first = start + (-start % QUARTER)
    end = stop - stop % QUARTER
    cells = {v: [0]*7 for v in range(first, end, QUARTER)}
    edge = [0]*7
    excluded = Counter()
    budgets = Counter()
    namespace = "PPO10_31129_TRAIN_" if schema == 10 else "TIME1129_TRAIN_"
    n = 0
    for a, b, path in segments(folder, start, stop):
        n += 1
        metrics = list(prefix(source.read(path), a, b))
        if [m["version"] for m in metrics] != list(range(a, b)):
            raise ValueError(f"Incomplete or repeated updates at v{a}")
        terminals = Counter()
        episodes = path.with_name(path.name.replace("metrics-", "episodes-"))
        for e in prefix(source.read(episodes), a, b):
            v, status = e["version"], e["status"]
            if status not in ("terminal", "step_limit", "host_error", "truncated"):
                raise ValueError(f"Unknown episode status at v{v}")
            terminals[v] += status == "terminal"
            if e.get("replayed"):
                excluded[f"{e.get('replay_kind', 'replay')}_{status}"] += 1
                continue
            if status == "host_error":
                excluded["host_error"] += 1
                continue
            seed = e["seed"]
            if not seed.startswith(namespace) or seed in seen:
                raise ValueError(f"Unexpected or repeated training seed at v{v}")
            seen.add(seed)
            cell = cells.get(v - v % QUARTER, edge)
            for i, count in enumerate(counts(e)):
                cell[i] += count
        # The older schemas logged true terminals only. Caps had no separate metric.
        for m in metrics:
            v = m["version"]
            if (m["terminal"] != terminals[v] or m["unique"] <= 0
                    or m["unique"] != m["combat_decisions"] + m["macro_decisions"]):
                raise ValueError(f"Unreconciled training update at v{v}")
            budgets[str(m["unique"])] += 1
    return dict(segments=n, updates_by_decisions=dict(budgets), excluded=dict(excluded),
                partial_edges=edge, quarters=[[v, *cell] for v, cell in cells.items()])


def evaluation(source, folder, schema, version):
    info = json.loads(source.read(folder / f"ema-eval-v{version}.json"))
    rows = json.loads(source.read(folder / "ema-eval" / f"v{version}" / "receipts.json"))
    if (info["checkpoint"] != f"v{version}" or info["weights"] != "ema"
            or info["panel"] != "TIME1129_EVAL" or info["seeds"] != SEEDS
            or info.get("schema", 10) != schema
            or (schema != 10 and info["act_list"] != "seeded")):
        raise ValueError(f"Incompatible evaluation at v{version}")
    by_seed = {}
    caps = 0
    for e in rows:
        seed = e["seed"]
        if seed in by_seed:
            raise ValueError(f"Repeated evaluation seed at v{version}")
        if e["status"] == "host_error":
            by_seed[seed] = None
            continue
        counts(e)
        by_seed[seed] = e["win"]
        caps += e["status"] == "step_limit"
    errors = sum(w is None for w in by_seed.values())
    if (set(by_seed) != {f"TIME1129_EVAL_{i:07d}" for i in range(SEEDS)}
            or info["host_errors"] != errors or info["step_limits"] != caps
            or info["terminal_runs"] != SEEDS-caps-errors):
        raise ValueError(f"Unreconciled EMA receipts at v{version}")
    return info["runtime"], caps, by_seed


def paired_counts(old, new):
    complete = [s for s in old if old[s] is not None and new[s] is not None]
    return dict(paired=len(complete), before=sum(old[s] for s in complete),
                after=sum(new[s] for s in complete),
                lost=sum(old[s] and not new[s] for s in complete),
                gained=sum(new[s] and not old[s] for s in complete),
                missing=[[old[s], new[s]] for s in sorted(old.keys() - set(complete))])


def extract():
    source = Sources(ROOT / "artifacts")
    runs, seen = {}, set()
    for schema, (start, stop, checkpoints) in COHORTS.items():
        folder = source.base / f"public-ppo-schema{schema}-v114-main"
        run = training(source, schema, folder / "train", seen)
        panels = [evaluation(source, folder, schema, v) for v in checkpoints]
        if len({runtime for runtime, _, _ in panels}) != 1:
            raise ValueError(f"Different evaluation hosts within Schema {schema}")
        # Keep sufficient statistics only. Seed-level records remain local.
        pairs = [paired_counts(old[2], new[2]) for old, new in zip(panels, panels[1:])]
        runs[str(schema)] = dict(start=start, stop=stop, **run, ema_versions=checkpoints,
                                 runtime=panels[0][0], ema_caps=[p[1] for p in panels],
                                 ema_pairs=pairs)
    return dict(stages=STAGES, width=QUARTER, bytes=source.bytes,
                sha256=source.sha.hexdigest(), runs=runs)


if __name__ == "__main__":
    print(json.dumps(extract(), separators=(",", ":")))
