"""CPU-only EVENT-04 rehearsal. Run from the repository root with a pinned checkpoint."""
import argparse
import csv
from contextlib import closing
from pathlib import Path
import tempfile

import numpy as np
import torch

from event_sensitivity import BASE, RELICS, NativeActor, PublicTrunk, PublicPolicy, Encoder, legal_actions
from schema14_cpu import configure
from schema14_env import _Fast18b
from schema14_event_bundle import NAME
from schema14_event_migrate import change
from schema14_event_rules import ANCIENTS, RULES, SPECIAL
from schema14_events import encode
from schema14_main import MODE_DLL
from schema14_event_probe import aliases, explore, share
from schema14_events import MARKER
from schema14_native import checked_bf16
from schema14_sequence_bundle import NAME as OLD
from schema14_sequence_lane import SequenceLane, project
from schema14_tensor import collate_public


def fixture(host, event, seed="EVENT-MAP"):
    host.reset(seed)
    host.request(dict(cmd="set_player", hp=50, gold=350,
                      deck=BASE + ["DASH", "LEG_SWEEP", "NOXIOUS_FUMES", "BACKFLIP", "PIERCING_WAIL"],
                      relics=["RING_OF_THE_SNAKE"] + RELICS, potions=["FLEX_POTION", "FAIRY_IN_A_BOTTLE"]))
    return host.request(dict(cmd="enter_room", type="event", event=event))


def actor(state, dll):
    c = state["contract"]
    with torch.device("meta"):
        trunk = PublicTrunk(len(c["vocab"]), **c["shape"])
        policy = PublicPolicy(trunk.width)
    return NativeActor(dll, trunk, policy, behavior=state["training"]["behavior"])


def packed(state):
    vocab = state["contract"]["vocab"]
    enc = Encoder(vocab)
    configure(enc, vocab, Path("artifacts/perf06-s14-20261216-opt4-mode").resolve())
    return enc


def batch(lane, raw, enc, events):
    state = lane._decision(raw)
    actions = legal_actions(state)
    public = enc.compiled.encode_public(state)
    public["mode"] = 1
    menu = enc.encode_actions(state, actions, public)
    project(lane, state, public, menu, curses=True, events=events)
    result = enc(public, menu)
    if events and state["decision"] == "event_choice":
        p, m = encode(lane.event_state(state), actions)
        p["mode"] = 1
        assert p["records"] == public["records"] and m["refs"] == menu["refs"]
        assert not any(row.get("event.missing") for row in p["records"]), state["event_id"]
        reference = collate_public([(p, m)], enc.event_vocab)
        for key in result:
            np.testing.assert_array_equal(result[key], reference[key].numpy())
    return state, result


def sensitivity(actor, batch, mapping, offer):
    def probabilities(data):
        z = actor.forward(data)["logits"].astype(float).flatten()
        p = np.exp(z - z.max())
        return p / p.sum()

    p = probabilities(batch)
    result = dict(buttons=len(p), top=p.argmax(), probability=p.max(), proposed=explore(p)[p.argmax()])
    for gain in (0.1, 0.25, 0.5, 1.0):
        trial = share(batch, mapping, offer, gain)
        q = probabilities(trial)
        result[f"tv_{gain}"] = abs(p - q).sum() / 2
        result[f"top_{gain}"] = q.argmax()
    return result


def training_probe(converted):
    """Fresh CPU lane at full transfer strength. No updates or published samples."""
    from schema14_collect import Collector, FrozenBehavior, _digest
    from schema14_eval import budget
    from schema14_main import configure_practice
    from schema14_packed import GpuGeneration
    from schema14_pipeline import Shape, _factory
    from schema14_shard import encode as wire, decode_flat, FlatBatch
    from schema14_workers import _NativeQueue, _interleaved

    budget()
    configure_practice(sequencing=True, events=True)
    t, c = converted["training"], converted["contract"]
    vocab = c["vocab"]
    behavior = FrozenBehavior(actor(converted, checked_bf16()), t["version"] - 1, t["manifest"], _digest(vocab))
    with tempfile.TemporaryDirectory() as folder, closing(SequenceLane.deployed(Path(folder), events=True)) as lane:
        collector = Collector(lane, lane=0, seed=612493, vocab=vocab, manifest=t["manifest"],
                              capture_private=True, private_vocab=c["private_vocab"])
        (_, rows, stream), = list(_interleaved({0: collector}, 128, behavior, packed(converted),
                                               None, _NativeQueue(behavior.actor)))
        shard, _ = decode_flat(wire(rows, stream), 0, behavior.version, behavior.manifest)
    if shard.event_bias is None:
        raise ValueError("No exploration in this fixture")
    budget()
    flat = FlatBatch([shard])
    indices = torch.from_numpy(np.flatnonzero(flat.event_bias[flat.act_starts[:128]]))
    model = _factory(vocab, len(c["private_vocab"]), Shape(), mode_emb=True, hl_gauss=True)
    # Exercise the PPO branch alone. Auxiliary combat heads have no event targets.
    model.load_state_dict({k: v for k, v in t["raw"].items() if not k.startswith("aux_heads.")})
    generation = GpuGeneration(flat, "cpu")
    targets = model.targets(flat, behavior_version=behavior.version, batch_size=16,
                            gamma=1., combat_lambda=.95, macro_lambda=.95, gpu_gen=generation)
    checks = []
    loss, stats = model.loss(flat, targets, indices, prepared=generation.slice(indices), checks=checks)
    loss.mean().backward()
    gradients = model.actor.trunk.feature.weight.grad
    if not all(checks) or not torch.isfinite(gradients).all() or not gradients.norm():
        raise ValueError("Invalid event gradient")
    print(dict(rows=len(rows), explored=len(indices), entropy=stats["entropy"].mean().item(),
               gradient_norm=gradients.norm().item()))


def rehearsal(source, replay_lanes=False, probe=None, training=False):
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("Use CPU Torch")
    torch.set_num_threads(1)
    original = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
    converted = change(original)
    old, new = packed(original), packed(converted)
    new.event_vocab = converted["contract"]["vocab"]
    actors = [(actor(original, dll), actor(converted, dll)) for dll in (MODE_DLL, checked_bf16()) if dll]
    count = menus = 0
    rows = []
    mapping = aliases(new.event_vocab) if probe else None
    with tempfile.TemporaryDirectory() as folder:
        def host(name):
            return closing(_Fast18b(Path(folder), combat_v2=True, save_bundle=Path("artifacts", name).resolve()))
        with host(OLD) as left, host(NAME) as right:
            before, after = SequenceLane(left), SequenceLane(right)
            for event in sorted(RULES.keys() | ANCIENTS | SPECIAL.keys()):
                a, b = fixture(left, event), fixture(right, event)
                assert a["decision"] == b["decision"] == ("shop" if event == "FAKE_MERCHANT" else "event_choice")
                if event != "FAKE_MERCHANT":
                    assert a["event_id"] == b["event_id"] == "EVENT." + event
                for step in range(6):
                    sa, x = batch(before, a, old, False)
                    sb, y = batch(after, b, new, True)
                    assert sa == sb, event
                    for first, second in actors:
                        np.testing.assert_array_equal(first.forward(x)["logits"], second.forward(y)["logits"])
                    if probe:
                        stats = sensitivity(actors[0][1], y, mapping, new.event_vocab[MARKER])
                        rows.append(dict(event=event, page=step, **stats))
                    menus += 1
                    route = {"MUSEUM_OF_TORTURE": [0, 0], "DOLL_ROOM": [2], "TRIAL": [0],
                             "TINKER_TIME": [0, 0], "TABLET_OF_TRUTH": [0] * 4}.get(event, [])
                    if step >= len(route):
                        break
                    cmd = dict(cmd="action", action="choose_option", args={"option_index": route[step]})
                    a, b = left.request(cmd), right.request(cmd)
                count += 1
    if probe:
        with probe.open("w", newline="", encoding="utf8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if training:
        training_probe(converted)
    if replay_lanes:
        from schema14_sequence_replay import replay
        with tempfile.TemporaryDirectory(dir="artifacts") as folder:
            copy = Path(folder) / source.name
            torch.save(converted, copy)
            print(replay(copy, deployed=True))
    print(dict(classes=count, menus=menus, native_actors=len(actors), terms=len(new.event_vocab),
               version=original["training"]["version"], manifest=converted["training"]["manifest"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    rehearsal(args.source, args.replay, args.probe, args.training)
