"""AUX-01. Reconstruct long-label eligibility on three existing fresh panels only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from schema12_aux import EpisodeBackfill, MAX_BACKFILL_PER_LANE, targets_for_lane

EVIDENCE = Path(__file__).resolve().parents[3] / "docs" / "evidence"
VERSIONS = (21119, 21160, 21292)
WIDTH = 1024
FIELDS = ("reward", "actual", "episode_step", "seed", "done", "combat", "next_combat", "cut", "step_limit")
# Integer cents. Payout order, number of +2 transitions since the preceding payout.
MILESTONES = (10, 50, 150, 400)
FLOORS = (16, 16, 15, 1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_panel(folder, version):
    ref = json.loads((EVIDENCE / f"critic-targets-v{version}.json").read_text(encoding="utf-8"))
    cfg, receipt = ref["config"], ref["capture"]
    for filename, key in (("shadow.npz", "arrays"), ("manifest.json", "manifest")):
        with (folder / filename).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == receipt[key], f"Wrong {filename}")
    require(json.loads((folder / "manifest.json").read_text()) == cfg
            and json.loads((folder / "capture.json").read_text()) == receipt
            and cfg["behavior"] == version and cfg["gamma"] == 1 and not cfg["replay"]
            and not cfg["elite_bonus"] and cfg["width"] == WIDTH and cfg["lanes"] == 2
            and cfg["blocks"] == 12 and receipt["blocks"] == 13, "Unexpected panel protocol")
    with np.load(folder / "shadow.npz", allow_pickle=False) as archive:
        data = {field: archive[field] for field in FIELDS}
        require("aux_mask" not in archive and data["done"].shape == (2, 12 * WIDTH), "Unexpected archive")
    return data, receipt["arrays"]


def validate(data, width):
    done = data["done"]
    require(done.ndim == 2 and done.size and done.shape[1] % width == 0
            and all(data[k].shape == done.shape for k in FIELDS), "Panel shape")
    require(all(data[k].dtype == np.bool_ for k in ("combat", "next_combat", "cut", "done", "step_limit"))
            and not data["step_limit"].any(), "Require clean fresh episodes without caps")
    require(np.array_equal(data["cut"], done | (np.arange(done.shape[1]) % width == width-1)), "Unexpected cut")
    same = data["seed"][:, 1:] == data["seed"][:, :-1]
    steps = data["episode_step"]
    require(np.array_equal(same, ~done[:, :-1]) and (steps[:, 0] == 1).all()
            and np.array_equal(steps[:, 1:], np.where(same, steps[:, :-1]+1, 1)), "Broken episode")
    starts = data["seed"][steps == 1].tolist()
    require(len(set(starts)) == len(starts), "Repeated episode seed")
    require(np.array_equal(data["next_combat"][:, :-1], same & data["combat"][:, 1:])
            and not data["next_combat"][done].any(), "Wrong successor")
    reward, actual = data["reward"], data["actual"]
    require(np.allclose(actual[done], reward[done], atol=1e-6, rtol=0)
            and np.allclose(actual[:, :-1], reward[:, :-1]+same*actual[:, 1:], atol=1e-6, rtol=0),
            "Return recursion")
    cents = np.rint(reward * 100).astype(int)
    require(np.allclose(reward, cents/100, atol=1e-6, rtol=0)
            and np.isin(cents, (0, 2, *MILESTONES)).all() and np.isin(cents[done], (0, 2, 400)).all()
            and not ((cents == 400) & ~done).any(), "Unknown reward")
    return cents, set(starts)


def episode(cents, combat, total, closed, followup):
    """Decode pre-command progress. Require the exact progression seen on these panels."""
    changes = np.flatnonzero(cents > 2)
    floors = np.r_[0, np.cumsum(cents == 2)]
    require(tuple(cents[changes]) == MILESTONES[:len(changes)]
            and tuple(np.diff(np.r_[0, floors[changes]])) == FLOORS[:len(changes)], "Unexpected milestone")
    stage = len(changes)
    if stage < 4:
        require(floors[-1] <= sum(FLOORS[:stage+1]), "Unexplained floor advance")
    advance = np.isin(cents, (10, 50))
    act = 1 + np.cumsum(advance) - advance
    clear = np.zeros(len(cents), bool)
    for t in changes:
        # The first two payouts come on the macro choice after combat in all three panels.
        exit_row = t - int(cents[t] in (10, 50))
        require(exit_row >= 0 and combat[exit_row] and (exit_row == t or not combat[t]), "Unresolved boss exit")
        clear[exit_row] = True
    if closed:
        return act, floors, clear, cents[-1] == 400
    # flatten() required an end by the last captured block. Bound cap risk
    # independently, then match the full inclusive return to possible outcomes.
    require(len(cents)+followup < 3000, "Censored episode might hit the cap")
    losses = {sum(MILESTONES[:s])+2*f for s in range(stage, 4)
              for f in range(max(int(floors[-1]), sum(FLOORS[:s])), sum(FLOORS[:s+1])+1)}
    victory = sum(MILESTONES)+2*sum(FLOORS)
    require(abs(total*100-round(total*100)) < 1e-4 and round(total*100) in losses | {victory},
            "Cannot decode tail outcome")
    return act, floors, clear, round(total*100) == victory


def reconstruct(data, width=WIDTH, followup=WIDTH):
    """Use the production mask and backfill code on minimal reconstructed transitions."""
    cents, seeds = validate(data, width)
    done, combat = data["done"], data["combat"]
    act = np.zeros(done.shape, int)
    won, tail, clear, first = [np.zeros_like(done) for _ in range(4)]
    direct_chance = np.zeros(done.shape)
    before, after = np.zeros_like(act), np.zeros_like(act)
    direct, added = [np.zeros((*done.shape, 3), bool) for _ in range(2)]
    pending = np.zeros_like(done)
    emitted = np.zeros((done.shape[1]//width, 4), int)
    for lane in range(len(done)):
        starts = np.flatnonzero(data["episode_step"][lane] == 1)
        for start, stop in zip(starts, [*starts[1:], done.shape[1]], strict=True):
            ix = lane, slice(start, stop)
            closed = done[lane, stop-1]
            acts, f, exits, win = episode(cents[ix], combat[ix], data["actual"][lane, start], closed, followup)
            act[ix], before[ix], after[ix], clear[ix], won[ix], tail[ix] = acts, f[:-1], f[1:], exits, win, not closed
            # With no buffer overflow the first macro command per floor is
            # either already direct, or eligible for a later backfill.
            macro = np.flatnonzero(~combat[ix])
            _, indices = np.unique(f[macro], return_index=True)
            require(len(indices) <= MAX_BACKFILL_PER_LANE, "Backfill can overflow")
            first[lane, start + macro[indices]] = True
            if closed:
                # Average analytically across all offsets of the horizon grid.
                distance = stop - 1 - np.arange(start, stop)
                direct_chance[ix] = np.maximum(0, width - distance) / width
        buffer = EpisodeBackfill()
        for start in range(0, done.shape[1], width):
            rows = []
            for t in range(start, start+width):
                i = lane, t
                # Action is a row id for attribution. Short-horizon targets are unused.
                state = dict(round=0, fight_end=False, end_hp=None, no_next_boss=False,
                             boss_clear=clear[i], floor=before[i], final_floor=after[i], won=done[i] and won[i])
                rows.append(dict(seed=data["seed"][i], cut=data["cut"][i], done=done[i], combat=combat[i],
                                 row=((int(combat[i]),), (t,)), aux_transition=state))
            targets, known = targets_for_lane(rows)
            block = lane, slice(start, start+width)
            direct[block] = known[:, 3:]
            # Independent check of same-shard terminal eligibility.
            hit = np.maximum.accumulate(done[block][::-1])[::-1]
            require(np.array_equal(known[:, 3], hit) and np.array_equal(known[:, 5], hit)
                    and np.array_equal(targets[:, 5], hit & won[block]), "Terminal mask mismatch")
            for (_, t), target, mask in buffer.collect(rows, known):
                i = lane, t
                require(t < start and not combat[i] and not added[i].any() and not tail[i]
                        and target[5] == won[i] and not (direct[i] & mask[3:]).any(), "Duplicate or wrong backfill")
                added[i] = mask[3:]
                emitted[start//width] += (*mask[3:], target[5])
        for (_, t), *_ in buffer.pending:
            require(tail[lane, t] and not direct[lane, t, 2], "Invalid pending row")
            pending[lane, t] = True
    require(np.array_equal(first & ~direct[:, :, 2], added[:, :, 2] | pending)
            and np.array_equal(added[:, :, 0], added[:, :, 2]), "First macro per floor mismatch")
    return dict(act=act, won=won, tail=tail, direct=direct, added=added, pending=pending,
                emitted=emitted, combat=combat, done=done, chance=direct_chance, first=first), seeds


def summarize(x, width=WIDTH):
    d, a, win, combat = (x[k] for k in ("direct", "added", "won", "combat"))
    closed = ~x["tail"]

    def counts(take):
        eligible = take & closed
        chance = x["chance"][eligible]
        expected = ([float(chance.sum()), float((1-chance)[x["first"][eligible]].sum())]
                    if eligible.any() else [None, None])
        return [int(take.sum()), int(d[take, 2].sum()), int(a[take, 2].sum()),
                int(d[take, 1].sum()), int(a[take, 1].sum()), int(x["pending"][take].sum()), *expected]

    def strata(take):
        return {key: counts(take & mask) for key, mask in (
            ("all", np.ones_like(win)), ("win", win), ("loss", ~win),
            ("combat_win", combat & win), ("combat_loss", combat & ~win),
            ("macro_win", ~combat & win), ("macro_loss", ~combat & ~win))}

    blocks = []
    for j, backfill in enumerate(x["emitted"]):
        sl = slice(j*width, (j+1)*width)

        def aggregate(take):
            direct = d[:, sl][take]
            return dict(rows=int(take.sum()), known=direct.sum(0).tolist(),
                        win_positive=int((win[:, sl][take] & direct[:, 2]).sum()))

        blocks.append(dict(block=j+1, caps=0, combat=aggregate(combat[:, sl]), macro=aggregate(~combat[:, sl]),
                           backfill=dict(rows=int(backfill[2]), known=backfill[:3].tolist(),
                                         win_positive=int(backfill[3]))))
    return dict(observed=dict(rows=int(win.size), terminals=int(x["done"].sum()),
                              open_rows=int(x["tail"].sum()), combat_rows=int(combat.sum())),
                reconstructed=dict(terminal_wins=int((win & x["done"]).sum()),
                                   inferred_open_win_rows=int((win & ~closed).sum()),
                                   closed=strata(closed), open=strata(~closed),
                                   by_act_closed={str(i): strata(closed & (x["act"] == i)) for i in (1, 2, 3)},
                                   per_emission_block=blocks))


def prefight_counts(backfill, fights):
    """Lengths of the pre-fight suffixes of NumPy's 24 contiguous extra chunks."""
    require(backfill >= 0 and fights >= 0, "Negative counts")
    q, remainder = divmod(backfill + fights, 24)
    ends = np.arange(25)*q + np.minimum(np.arange(25), remainder)
    return np.diff(np.maximum(ends-backfill, 0))


def historical_weights(train):
    """Read only two small closed segments pinned in the published trend report."""
    refs = json.loads((EVIDENCE / "decision-win-trend-v21594.json").read_text(encoding="utf-8"))["sources"]
    result = []
    for version, split in ((20122, 20314), (20492, 20570)):
        ref, = (r for r in refs if r["start"] == version)
        path = train / ref["file"]
        require(path.stat().st_size <= 3*2**20, "Oversized segment")
        with path.open("rb") as source:
            require(hashlib.file_digest(source, "sha256").hexdigest() == ref["metrics_sha256"], "Wrong segment")
            source.seek(0)
            rows = [json.loads(line) for line in source]
        require([r["version"] for r in rows] == list(range(version, ref["end_exclusive"]))
                and all((r["unique"], r["epochs"], r["optimizer_steps"], r["minibatch"])
                        == (24576, 2, 48, 1024) for r in rows), "Unexpected update layout")
        for group in (rows[:split-version], rows[split-version:]):
            b = [m["aux_backfill_rows"] for m in group]
            f = [m["prefight_rows"] for m in group]
            sizes = np.stack([prefight_counts(x, y) for x, y in zip(b, f, strict=True)])
            k = (sizes > 0).sum(1)
            require((sizes[:, -1] > 0).all(), "Expected an active final step")
            # Relative to the mean coefficient per fight within this update.
            smallest = np.where(sizes > 0, sizes, np.inf).min(1)
            relative = np.asarray(f)/(k*smallest)
            worst = int(relative.argmax())
            result.append(dict(
                start=group[0]["version"], stop_exclusive=group[-1]["version"], source=ref["metrics_sha256"],
                observed=dict(updates=len(group), backfill=sum(b), prefight=sum(f),
                              deaths=sum(r["prefight_deaths"] for r in group)),
                reconstructed=dict(mean_active=float(k.mean()), mean_risk_weight=float(.01*k.mean()/24),
                                   last_active=int((sizes[:, -1] > 0).sum()), singleton=int((smallest == 1).sum()),
                                   peak_vs_mean=float(relative[worst]), peak_version=group[worst]["version"],
                                   peak_backfill=b[worst], peak_prefight=f[worst], peak_layout=sizes[worst].tolist())))
    return result


def check_sample(folder, sha, direct):
    """Recreate the earlier critic_step sample and verify three independent row fingerprints."""
    ref = json.loads((EVIDENCE / "critic-step-v21293.json").read_text())
    require(ref["capture"]["arrays"] == sha and ref["sample_rows"] == 1024, "Wrong step sample")
    take = np.zeros(direct.shape[:2], bool)
    take.flat[np.random.default_rng(21618).choice(take.size, 1024, replace=False)] = True

    def blocks(a):
        return a.reshape(2, 12, WIDTH).transpose(1, 0, 2)

    with np.load(folder / "shadow.npz", allow_pickle=False) as archive:
        for field, key in (("combat", "combat"), ("action", "action"), ("logp", "old")):
            sample = blocks(archive[field])[blocks(take)]
            require(hashlib.sha256(sample.tobytes()).hexdigest() == ref["policy_inputs"][key],
                    f"Wrong sample order for {field}")
    expected = direct[take].sum(0).tolist()
    observed = ref["aux_counts"][3:]
    require(expected == observed, "Earlier direct mask counts differ")
    return dict(rows=1024, observed=observed, reconstructed=expected, seed=21618)


def compare_blocks(counts, panel):
    """Read REG-02's optional aggregate export without importing or starting its runner."""
    require(counts["behavior"] == 21292 and counts["arrays"] == panel["arrays"]
            and counts["known_fields"] == ["floors", "boss", "win"], "Wrong block capture")
    expected = panel["reconstructed"]["per_emission_block"]
    require(len(counts["blocks"]) == len(expected), "Wrong block count")
    for index, (actual, predicted) in enumerate(zip(counts["blocks"], expected, strict=True)):
        require(actual == predicted, f"Actor counts differ in block {index+1}: {actual} vs {predicted}")
    return len(expected)


def report(root, train=None, actor_counts=None):
    panels, seeds = {}, {}
    for version in VERSIONS:
        data, sha = load_panel(root / f"targets-{version}", version)
        values, seeds[version] = reconstruct(data)
        panels[str(version)] = dict(arrays=sha, seeds=len(seeds[version]), **summarize(values))
        if version == 21292:
            panel = panels[str(version)]
            panel["direct_mask_check"] = check_sample(root / f"targets-{version}", sha, values["direct"])
            if actor_counts:
                counts = json.loads(actor_counts.read_text(encoding="utf-8"))
                panel["matching_actor_blocks"] = compare_blocks(counts, panel)
                panel["actor_counts_sha256"] = hashlib.sha256(actor_counts.read_bytes()).hexdigest()
    require(not (seeds[21292] & (seeds[21119] | seeds[21160])), "Expected independent seed prefix")
    return dict(experiment="AUX-01", historical_weights=historical_weights(train) if train else None,
                shared_21119_21160=len(seeds[21119] & seeds[21160]),
                unique_seeds=len(set.union(*seeds.values())),
                coverage_columns=["rows", "direct_win_and_floor", "added_win_and_floor",
                                  "direct_next_boss_proxy", "added_next_boss_proxy", "pending_macro",
                                  "uniform_phase_direct", "uniform_phase_added"],
                emission_columns=["floor", "next_boss_proxy", "win", "positive_win"], panels=panels)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--train", type=Path, help="Optional two pinned historical metrics segments")
    cli.add_argument("--actor-counts", type=Path, help="Optional v21292 REG-02 block summaries")
    args = cli.parse_args()
    if args.output.suffix != ".json" or args.output.resolve().is_relative_to(
            EVIDENCE.parents[1] / "artifacts" / "public-ppo-schema13-v114-main"):
        cli.error("Use a new JSON path outside the training run")
    result = report(args.root, args.train, args.actor_counts)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
