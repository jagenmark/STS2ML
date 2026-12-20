"""CPU-only v32096 EMA extraction, sizing and T=1 collection. No live-run writes."""

import argparse
from collections import Counter, deque
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from schema14_collect import _sample
from schema14_cpu import configure
from schema14_curriculum import Report, bank_practice
from schema14_ema_archive import FORMAT, _install, load_ema
from schema14_env import _codec
from schema14_event_probe import transfer_gain
from schema14_heads import PublicPolicy
from schema14_main import CALC_MANIFEST, OUT, actor_dll
from schema14_model import PublicTrunk
from schema14_native import NativeActor
from schema14_packed import Encoder
from schema14_practice import Practice, combat
from schema14_private import from_initial_save
from schema14_report import value_reader
from schema14_save import SaveCache

from . import bundle, distill_shards as ds
from .accelerated import FastRows, kernels
from .calc import Facts
from .calc_macro import filter_rest
from .fast_search import Native
from .overlap_collect import Control, Lane, host, project_student, student_event
from .routes import RouteHistory
from .trace import guard

VERSION = 32096
NAME = f"v{VERSION}.pt"


def verify(saved):
    c, t = saved["contract"], saved["training"]
    if (
        t["version"] != VERSION
        or t["manifest"] != CALC_MANIFEST
        or hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() != CALC_MANIFEST
        or t["vocab"] != c["vocab"]
        or ds.sha(actor_dll(CALC_MANIFEST)) != c["dll"]
        or "value_head" not in t
        or len(c["private_vocab"]) != 167
        or c["slots"] != 1152
    ):
        raise ValueError("Wrong ARCH-16 contract or checkpoint")
    weights = t["ema"]
    if {k.partition(".")[0] for k in weights} != {"actor", "critic"} or any(
        not torch.isfinite(v).all() for v in weights.values()
    ):
        raise ValueError("Invalid frozen EMA")
    return c, t


def extract(root, source=OUT / "train" / NAME):
    """Use the archive format directly. Extraction has no paired evaluation report."""
    folder = root / "teacher"
    folder.mkdir(exist_ok=True)
    path = folder / NAME
    if not path.exists():
        ds.reserve(folder, 128 * 2**20)
        source_hash = ds.sha(source)
        full = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
        t = full["training"]
        slim = {k: t[k] for k in ("version", "decisions", "manifest", "vocab", "value_head")}
        slim["plan"] = dict(half_life=t["plan"]["half_life"])
        slim["ema"] = {k: v for k, v in t["ema"].items() if not k.startswith("aux_heads.")}
        saved = dict(format=FORMAT, contract=full["contract"], training=slim)
        verify(saved)
        _install(path, lambda f: torch.save(saved, f))
        ds.write_json(
            path.with_suffix(".json"),
            dict(
                format=FORMAT,
                checkpoint=path.stem,
                timestamp=time.time(),
                sha256=ds.sha(path),
                source_sha256=source_hash,
                manifest=CALC_MANIFEST,
                decisions=t["decisions"],
            ),
        )
        restored = load_ema(path)
        got = restored["training"]["ema"]
        if (
            restored["contract"] != saved["contract"]
            or got.keys() != slim["ema"].keys()
            or any(
                v.dtype != got[k].dtype or not torch.equal(v, got[k])
                for k, v in slim["ema"].items()
            )
        ):
            raise ValueError("Frozen EMA readback mismatch")
    verify(load_ema(path))
    if ds.read(path.with_suffix(".json"))["source_sha256"] != ds.sha(source):
        raise ValueError("Full resume no longer matches frozen teacher")
    return path


class Teacher:
    def __init__(self, path):
        c, t = verify(load_ema(path))
        self.teachers = [dict(hash=ds.sha(path), weight=1.0)]
        self.contract = c
        with torch.device("meta"):
            trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
            policy = PublicPolicy(trunk.width)
        weights = {
            k.removeprefix("actor."): v for k, v in t["ema"].items() if k.startswith("actor.")
        }
        self.actor = NativeActor(actor_dll(CALC_MANIFEST), trunk, policy, behavior=weights)
        self.critic = value_reader(c, t)
        self.encoder = Encoder(c["vocab"])
        configure(self.encoder, c["vocab"], bundle.ROOT / "perf06-s14-20261216-opt4-mode")

    @torch.no_grad()
    def labels(self, result, obs, decision, choice, seed, opening):
        ctx = torch.from_numpy(result["context"])
        domain = torch.tensor([decision.macro])
        n = 1 if decision.macro else 2
        public = torch.cat(self.critic.public_values(ctx, domain)[:n]).numpy()
        private, probs, expected = (), None, None
        if obs.future_ids:
            private = obs.future_ids, obs.future_slots
            v, cont, z = self.critic(
                ctx,
                domain,
                future_ids=torch.tensor([obs.future_ids]),
                future_slots=torch.tensor([obs.future_slots]),
                with_logits=True,
            )
            probs = torch.cat(z[:n]).float().softmax(-1).numpy()
            expected = torch.cat((v, cont)[:n]).numpy()
        logp = torch.from_numpy(result["logits"]).float().log_softmax(0).numpy()
        return ds.Row(
            decision,
            seed,
            seed,
            obs.trajectory,
            obs.step,
            opening,
            0,
            choice,
            logp,
            public,
            private,
            probs,
            expected,
        )


class Addresses(FastRows):
    def projectors(self, refs):
        self.local = refs
        return super().projectors(refs)


def align(actions, obs, batch, d, addresses, mode):
    """Compare host addresses, never absolute offsets in different board layouts."""
    menu = obs.actions
    n = len(actions)
    if (
        not n
        or len(d.menu) != n
        or len(menu["refs"]) != n
        or len(batch["refs"]) != n
        or obs.public["macro"] != d.macro
        or bool(batch["macro"][0]) != d.macro
        or not mode == d.mode == obs.public["mode"] == int(batch["mode"][0])
        or not np.array_equal(batch.get("legal", np.ones(n, bool)), np.ones(n, bool))
        or not np.array_equal(
            batch.get("event_bias", np.zeros(n, "f")), np.array(d.event_bias, "f")
        )
        or any(
            a is not b or a is not c
            for a, b, c in zip(actions, menu["bindings"], d.bindings, strict=True)
        )
    ):
        raise ValueError("Command, filter, mask, mode or bias drift")
    refs = {i: k for k, i in obs.public["refs"].items() if k[0] != "potion_slot"}
    for a, pair, student in zip(actions, menu["refs"], d.refs, strict=True):
        expected = tuple(-1 if i == -1 else addresses[refs[i]] for i in pair)
        if a.kind == "select_cards":
            # A two-card subset is unordered. Schema 15 canonicalizes by public key.
            expected = tuple(sorted(expected))
            student = tuple(sorted(student))
        if a.kind == "choose_option" and student[1] >= 0:
            # S14 attaches sacrifice identity to the option. S15 also gathers that slot.
            option = d.board[student[0]]
            losses = [
                c.identity
                for c in option.children
                if c.role == "event_lose_item" and c.identity.startswith(("POTION.", "RELIC."))
            ]
            if losses != [d.board[student[1]].identity]:
                raise ValueError("Unresolved event sacrifice")
            student = student[0], -1
        if expected != student:
            raise ValueError("Resolved referent mismatch")


class Dual:
    def __init__(self, env, teacher):
        self.teacher = teacher
        self.env = env
        c = teacher.contract
        self.control = Control(
            env,
            lane=0,
            seed=1532096,
            vocab=c["vocab"],
            private_vocab=c["private_vocab"],
            manifest=CALC_MANIFEST,
            capture_private=True,
        )
        self.control._gain = transfer_gain(VERSION, 30096)
        self.control.practice = bank_practice()(
            self.control, [], Report(), openings=True, cache=SaveCache()
        )
        self.facts = Facts(search=Native(solve=kernels().solve))

    def start(self, seed, episode, entry=None, *, evaluate=False):
        env, c = self.env, self.control
        self.cache = Addresses(_codec().json.encode, self.teacher.encoder.encode_actions)
        c._trajectory = episode
        p = c.practice
        p.active = p.second = None
        if entry is None:
            frame = env.reset(seed)
            # MapMemory remains enabled for ARCH-16. Keep independent student history.
            env.route = RouteHistory()
            env.route.observe(frame.state)
            c._record = from_initial_save(
                None if evaluate else env.initial_save(),
                lane=c.lane,
                trajectory=episode,
                vocab=c.private_vocab,
            )
        else:
            env.route = None
            if (
                entry["seed"] != seed
                or entry["group"][:3] != [3, "Boss", 1]
                or not entry.get("chain")
                or "synthetic" in entry
                or not p.start(entry)
            ):
                raise ValueError("Unverified boss-one restore")
            frame = env.frame
        return frame

    def observe(self, frame):
        c, env = self.control, self.env
        c._step, c._frame = frame.steps, frame
        obs, batch, _ = c._observe(self.teacher.encoder)
        state = frame.state
        mode = int(c.practice.active is None)
        view = (
            student_event(env.event_state(state))
            if state["decision"] == "event_choice"
            else env.sequence_state(state)
        )
        d = project_student(
            view,
            frame.actions,
            mode=mode,
            selection_source=env.source,
            calculate=True,
            cache=self.cache,
            facts=env.route_facts(self.facts)
            if state["decision"] in ("map_select", "rest_site")
            else self.facts,
        )
        align(filter_rest(state, frame.actions), obs, batch, d, self.cache.local, mode)
        return obs, batch, d

    def offer(self, frame):
        ctx = frame.state.get("context", {})
        if ctx.get("room_type") != "Boss" or ctx.get("act") != 3 or self.env._progress.paid_first:
            return None
        p = self.control.practice
        Practice.offer(p, frame)
        if p.queue:
            entry = p.queue.pop()
            entry["chain"] = True
            return entry
        return None

    def step(self, action):
        frame = self.env.step(action)
        p = self.control.practice
        if p.active:
            # The verified bridge drains rewards and the sole boss edge inside the host.
            frame = p.bridge(frame)
            if (frame.done and frame.won and p.second is None) or (
                not frame.done and not combat(frame.state)
            ):
                raise ValueError("Broken boss chain")
        return frame


@contextmanager
def session(root, teacher):
    binary = bundle.verify(bundle.ROOT / bundle.NAME)
    with (
        tempfile.TemporaryDirectory(dir=root) as work,
        closing(Lane(host(Path(work), binary))) as env,
    ):
        yield Dual(env, teacher)


def generate(dual, stream, total, stats):
    rng = np.random.default_rng(1532096)
    banks = {key: deque(maxlen=128) for key in ("train", "validation")}
    fresh = episode = 0
    split_rows = Counter()
    while stats["rows"] < total:
        # Keep the 20% target separately within each split. Never cross-fill an empty bank.
        due = [k for k in banks if banks[k] and split_rows[k] > 5 * split_rows[k + "-practice"]]
        entry = None
        if due:
            part = due[0]
            entry = banks[part][int(rng.integers(len(banks[part])))]
            seed = entry["seed"]
        else:
            seed = f"S15_{stream}_{fresh:08d}"
            fresh += 1
        part = ds.split(seed, seed, stream)
        opening = entry["digest"] if entry else None
        frame = dual.start(seed, episode, entry)
        stats[f"{part}_practice_starts" if entry else f"{part}_fresh_starts"] += 1
        episode += 1
        while not frame.done:
            if stats["rows"] % 128 == 0:
                guard()
            obs, batch, d = dual.observe(frame)
            result = dual.teacher.actor.forward(batch)
            result["logits"] += np.asarray(d.event_bias, dtype="f")
            choice, _ = _sample(result["logits"], rng)
            row = dual.teacher.labels(result, obs, d, choice, seed, opening)
            before = frame
            second = dual.control.practice.second is not None
            frame = dual.step(d.bindings[choice])
            if not entry and not frame.done and not combat(before.state) and combat(frame.state):
                ticket = dual.offer(frame)
                if ticket:
                    banks[part].append(ticket)
                    stats["openings"] += 1
            stats["rows"] += 1
            stats[f"{part}_rows"] += 1
            split_rows[part] += 1
            if entry:
                split_rows[part + "-practice"] += 1
                stats["practice"] += 1
                stats["boss2_rows"] += int(second)
                stats["boss2_entries"] += int(
                    not second and dual.control.practice.second is not None
                )
            stats["private_rows"] += int(bool(row.private))
            stats["macro"] += int(d.macro)
            stats["choices"] += int(len(d.menu) > 1)
            stats["macro_choices"] += int(d.macro and len(d.menu) > 1)
            if frame.done:
                stats["wins" if frame.won else "losses"] += 1
            yield part, row
            if stats["rows"] == total:
                return


def collect(root, total, sizing):
    guard()
    torch.set_num_threads(1)
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("Use CPU Python for collection")
    root.mkdir(exist_ok=True, parents=True)
    seeds = ds.freeze_seeds(root)
    teacher = Teacher(extract(root))
    stream = "SIZE" if sizing else "FIT"
    folder = root / stream.lower()
    if not sizing:
        sample = ds.read(root / "size" / "index.json")
        if (
            sample["stats"]["rows"] != 50000
            or sample["contract"] != ds.contract()
            or sample["teachers"] != teacher.teachers
            or sample["seeds"] != seeds
        ):
            raise ValueError("Require matching 50k sizing sample")
        # No allocation for a 10M extension. Check that the volume could hold it.
        sample_items = sample["items"]["train"] + sample["items"]["validation"]
        if (
            sample["stream"] != "SIZE"
            or sum(i["rows"] for i in sample_items) != 50000
            or any(
                ds.sha(root / "size" / i["name"]) != i["sha256"]
                or (root / "size" / i["name"]).stat().st_size != i["bytes"]
                for i in sample_items
            )
        ):
            raise ValueError("Invalid sizing data")
        ds.reserve(
            root, int(ds.estimate(sample_items)["bytes_per_row"] * 10_000_000 * 1.1) + ds.GIB
        )
    folder.mkdir()
    stats = Counter()
    parts = ("train", "validation")
    buffers = {k: [] for k in parts}
    items = {k: [] for k in parts}
    openings = {}

    def flush(k):
        rows = buffers[k]
        if rows:
            h = ds.header(teacher.teachers, stream, k)
            item = ds.save_shard(folder, h, len(items[k]), rows)
            if not items[k]:
                ds.load_shard(folder, h, item)
            items[k].append(item)
            rows.clear()

    with session(root, teacher) as dual:
        for part, row in generate(dual, stream, total, stats):
            if row.opening is not None and openings.setdefault(row.opening, row.seed) != row.seed:
                raise ValueError("Opening reused across seed lineages")
            buffers[part].append(row)
            if len(buffers[part]) >= 1024:
                flush(part)
            if stats["rows"] % 10000 == 0:
                print(dict(stats), flush=True)
    for k in parts:
        flush(k)
    estimate = ds.estimate(items["train"] + items["validation"])
    stats["macro_share"] = stats["macro"] / total
    stats["macro_choice_share"] = stats["macro_choices"] / max(1, stats["choices"])
    stats["practice_share"] = stats["practice"] / total
    ds.write_json(
        folder / "index.json",
        dict(
            contract=ds.contract(),
            seeds=seeds,
            teachers=teacher.teachers,
            stream=stream,
            stats=stats,
            estimate=estimate,
            openings=openings,
            items=items,
        ),
    )
    print(stats, estimate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ds.ROOT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--size-sample", type=int, choices=[50000])
    group.add_argument("--rows", type=int, choices=[5000000])
    args = parser.parse_args()
    collect(args.root, args.size_sample or args.rows, bool(args.size_sample))


if __name__ == "__main__":
    main()
