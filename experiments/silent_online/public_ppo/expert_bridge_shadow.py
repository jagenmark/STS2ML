"""Replay tiny EI-02 fixtures only. No engine, external inputs or project checkpoints."""

import argparse
import base64
from concurrent.futures import wait
from hashlib import sha256
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import numpy as np

from expert_bridge import Bridge
from expert_search import budget, confirm
from expert_stream import FORMAT, canonical, encode_target, publish, row_digest


CASES = Path(__file__).with_name("expert_bridge_cases.json")
VERSION = 10


def fixture(case):
    """Make an encoded three-action combat row with no game dependency."""
    from schema10_features import ADDRESS, HEADER
    from schema13_features import record

    number = case["id"]
    roots = (record("phase/combat_play", {}), record("player", {"hp": 42 - number}))
    board = HEADER.pack(1, len(roots), 0) + struct.pack("<HH", 1, 1) + b"".join(roots)
    actions = [("play_card", {"card_index": 0}), ("end_turn", {}), ("play_card", {"card_index": 1})]
    docs = [ADDRESS.pack(-1, -1) + record("action/" + kind, args) for kind, args in actions]
    prior = np.log(np.array(case["student"], np.float32))
    row = board, docs, prior
    seed = f"PPO1129_TRAIN_{number:07d}"
    save = base64.b64encode(zlib.compress(canonical(dict(rng=dict(seed=seed))))).decode()
    digest = sha256(canonical([row_digest(row), actions])).hexdigest()
    job = dict(format=FORMAT, generation=VERSION, digest=digest, actions=actions,
               row_digest=row_digest(row), save=save)
    return seed, job, row


class FixtureTeacher:
    """Fixed paired returns, processed through the actual search and wire gates."""

    synthetic = True
    version = VERSION

    def __init__(self, cases):
        self.sha = sha256(canonical(cases)).hexdigest()
        self.inputs = {}
        self.cache = {}
        self.train = []
        for case in cases:
            seed, job, row = fixture(case)
            self.train.append(seed)
            self.inputs[job["digest"]] = job, row, case
            self.cache[job["row_digest"]] = row, case["ema"], row[2]

    def propose(self, job):
        saved, row, case = self.inputs[job["digest"]]
        if canonical(job["actions"]) != canonical(saved["actions"]):
            raise ValueError("Reordered menu")
        rounds = [
            dict(candidates=[0, 1, 2], world_indices=[0, 1], extra_turns=0,
                 paired_deltas={1: [.11, .13], 2: [.01, .02]}),
            dict(candidates=[0, 1], world_indices=[2, 3, 4, 5], extra_turns=0,
                 paired_deltas={1: case.get("confirmation", [.09, .11, .08, .10])}),
        ]
        evidence = confirm(rounds, 0, budget().min_switch_gain)
        stats = dict(evidence, digest=job["digest"], search_digest=job["digest"], trees=14)
        target = None
        if evidence["reason"] == "confirmed":
            target = encode_target(job, row, case["ema"], evidence, self.version, self.sha)
        return stats, target

    def compare(self, job, root, checks, games):
        _, _, case = self.inputs[root]
        potions = case.get("used", [0, 0, 0])
        return ({(a, s): case["deep"][a] for a, s in checks},
                {(a, s): dict(complete=True, dead=case["hp"][a] == 0, hp=case["hp"][a], used=potions[a])
                 for a, s in games})

    def cleanup(self, failed):
        pass


def drain(bridge, generation, current):
    """Only the offline harness waits. A learner calls take() once and moves on."""
    items = []
    while bridge.future is not None:
        done, _ = wait([bridge.future], timeout=10)
        if not done:
            raise TimeoutError("Fixture worker did not finish")
        items.extend(bridge.take(generation, current))
    return items


def replay(teacher, mode="shadow", selector="selective", trees=256, current=lambda row: row[2],
           *, scheduling="fifo"):
    with Bridge(teacher, mode=mode, train=teacher.train, excluded=["TIME1129_EVAL_0000001"],
                selector=selector, trees=trees, scheduling=scheduling) as bridge:
        items = []
        if mode != "off":
            with TemporaryDirectory(prefix="expert_bridge-") as path:
                folder = Path(path)
                for i, (job, _, _) in enumerate(teacher.inputs.values()):
                    publish(folder / f"offer-{i:02d}.z", job)
                    bridge.ingest(folder, VERSION, teacher.cache.__getitem__)
                    items.extend(drain(bridge, VERSION, current))
        return dict(bridge.report(), fixture_sha=teacher.sha), items


def probe(teacher, selector="selective", trees=256):
    """One same-start PPO policy step per arm, using only local CPU tensors."""
    import torch
    from expert_learning import PairBatch
    from pimc_expert_student import TRAINABLE
    from schema13_features import collate
    from schema13_torch import Net13

    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1302)
        net = Net13(128, 4, layers=1)
    with torch.no_grad():
        # The initial logits exactly reproduce the fixtures' log-priors.
        net.policy_out[1].zero_()
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(name in TRAINABLE)
    initial = {k: v.detach().clone() for k, v in net.named_parameters()}

    def logits(rows):
        arrays = collate(rows)
        if not arrays[14].all() or not arrays[13].all():
            raise ValueError("Require complete combat menus in this fixture")
        return net(*map(torch.from_numpy, arrays))[0]

    def current(row):
        with torch.no_grad():
            return logits([row])[0].numpy()

    reports, arms = {}, {"control": []}
    for mode in ("off", "shadow", "probe"):
        reports[mode], arms[mode] = replay(teacher, mode, selector, trees, current)
    items = arms["probe"]
    if not items:
        raise ValueError("No verified advice within the selected probe budget")
    # Isolate the first correction from cross-root interference.
    arms["probe"] = items[:1]
    row, _, (winner, other), _ = items[0]
    _, _, live = fixture(dict(id=30, student=[.5, .25, .25]))
    states, gaps = {}, {}
    for mode, pairs in arms.items():
        net.load_state_dict(initial)
        trainable = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=5e-5, eps=1e-5)
        optimizer.zero_grad(set_to_none=True)
        logp = logits([live]).log_softmax(-1)
        ratio = (logp[0, 0] - logp[0, 0].detach()).exp()
        # One positive-advantage sample and the combat entropy bonus.
        loss = -torch.minimum(ratio, ratio.clamp(.8, 1.2)) + .01 * (logp.exp() * logp).sum()
        if pairs:
            batch = PairBatch(pairs, "cpu")
            loss = loss + batch.loss(logits(batch.rows), live=1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, .5, error_if_nonfinite=True)
        optimizer.step()
        for name, param in net.named_parameters():
            old = initial[name]
            frozen = torch.equal(param[0], old[0]) if name in TRAINABLE else torch.equal(param, old)
            if not frozen:
                raise AssertionError(f"Unexpected parameter change in {name}")
        # Include both Adam moments and the step counter in the control check.
        states[mode] = [t.detach().numpy().tobytes() for p in trainable
                        for t in (p, *optimizer.state[p].values())]
        values = current(row)
        gaps[mode] = float(values[winner] - values[other])
    parity = {m: states[m] == states["control"] for m in ("off", "shadow")}
    gain = gaps["probe"] - gaps["control"]
    if not all(parity.values()) or not gain > 0:
        raise AssertionError("Failed the synthetic step gate")
    return dict(reports["probe"], control_equal=parity, first_pair=[winner, other],
                first_gap=gaps, gap_gain_vs_control=gain)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("off", "shadow", "probe"), default="off")
    cli.add_argument("--selector", choices=("selective", "all"), default="selective")
    cli.add_argument("--scheduling", choices=("fifo", "fresh"), default="fifo")
    cli.add_argument("--trees", type=int, default=256)
    args = cli.parse_args()
    if args.trees < 0:
        cli.error("Use a nonnegative tree budget")
    if args.scheduling != "fifo" and args.mode != "shadow":
        cli.error("Fresh scheduling is for shadow checks only")
    teacher = FixtureTeacher(json.loads(CASES.read_bytes()))
    if args.mode == "probe":
        report = probe(teacher, args.selector, args.trees)
    else:
        report, _ = replay(teacher, args.mode, args.selector, args.trees, scheduling=args.scheduling)
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
