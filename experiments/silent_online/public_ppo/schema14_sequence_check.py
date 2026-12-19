"""Frozen ARCH-15 forward passes. Optional GPU mode requires an exclusive owned pause."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import time
from types import SimpleNamespace

import numpy as np
import torch

from schema14_cpu import configure
from schema14_env import legal_actions
from schema14_gfx import DeviceActor
from schema14_gfx_build import BUNDLE, check_deployment, packer
from schema14_heads import configure_heads
from schema14_main import MODE_DLL, OUT, ROOT, guard, stopped
from schema14_native import NativeActor, checked_bf16
from schema14_packed import Encoder, GpuGeneration, compact
from schema14_pipeline import Shape, _factory
from schema14_rows import Decision, Observation
from schema14_shard import FlatBatch, decode_flat, encode as write_shard
from schema14_sequence_migrate import change
from schema14_sequencing import enrich, encode
from schema14_tensor import collate_public
from schema14_workers import overlap_extension


def project(encoder, state, actions, mode, enabled):
    public = encoder.compiled.encode_public(state)
    menu = encoder.encode_actions(state, actions, public)
    if enabled:
        enrich(state, public, menu)
    public["mode"] = mode
    return public, menu, encoder(public, menu)


def inputs(vocab, panel, enabled):
    encoder = Encoder(vocab)
    configure(encoder, vocab, ROOT / "artifacts/perf06-s14-20261216-opt4-mode")
    records, batches = [], []
    for state, actions, mode in panel:
        public, menu, batch = project(encoder, state, actions, mode, enabled)
        ref, legal = encode(state, actions, **({} if enabled else {"groups": ()}))
        ref["mode"] = mode
        if public != ref or menu != legal:
            raise ValueError("Compiled projection differs from Python")
        dense = collate_public([(ref, legal)], vocab)
        for key, array in batch.items():
            np.testing.assert_array_equal(array, dense[key].numpy())
        obs = Observation(0, len(records), 0, public, menu, (), ())
        records.append(compact(obs, batch))
        batches.append(batch)
    return encoder, records, batches


def native(actor, batches):
    with closing(overlap_extension().Scorer(actor)) as q:
        jobs, scores = [], []
        for i, batch in enumerate(batches):
            scores.append(actor._score_encoded(batch))
            menu = SimpleNamespace(batch=batch, forced=None)
            jobs.append((i, menu, q.start(actor, menu)))
            if len(jobs) == 2:
                got, = q.finish([jobs.pop(0)])
                np.testing.assert_array_equal(got, scores[-2])
        got, = q.finish(jobs)
        np.testing.assert_array_equal(got, scores[-1])
    return np.concatenate(scores)


def desktop(actor, batches, gpu):
    codec = packer(check_deployment(BUNDLE))
    buf = np.empty(DeviceActor.WORDS, np.int32)
    packets = []
    for batch in batches:
        n = codec.pack([batch], actor.vocab, buf)
        packets.append(buf[:n].copy())
    codec.assemble(packets, actor.vocab, buf)
    if gpu:
        modes = [int(x["mode"][0]) for x in batches]
        with closing(DeviceActor(BUNDLE, actor, torch.cuda.Stream())) as device:
            features, _, _ = device.execute(packets, modes=modes)
            domains = np.concatenate([b["macro"][b["owner"]] for b in batches])
            return actor.score(features, domains)


def measure(pair, panel):
    # Alternate which side goes first. Include compiled projection and native scoring.
    times = [[], []]
    for i in range(66):
        for side in (i % 2, 1 - i % 2):
            actor, encoder = pair[side]
            start = time.perf_counter()
            for state, actions, mode in panel:
                _, _, batch = project(encoder, state, actions, mode, side)
                actor._score_encoded(batch)
            if i >= 2:
                times[side].append((time.perf_counter() - start) * 1e6 / len(panel))
    return [round(median(t), 1) for t in times]


@torch.no_grad()
def check(source, states, gpu=False):
    if OUT.resolve() in source.resolve(strict=True).parents:
        raise ValueError("Use an offline copy")
    base = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
    panel = [(s, legal_actions(s), m) for s in states for m in (0, 1)]
    if not panel or any(s["decision"] != "combat_play" for s in states):
        raise ValueError("Expected public combat decisions")
    reference = {}
    report = dict(version=base["training"]["version"], menus=len(panel),
                  actions=sum(len(a) for _, a, _ in panel), gpu=gpu)
    pair = []
    baseline_size = len(base["contract"]["vocab"])
    for enabled, state in enumerate((base, change(base))):
        c, t = state["contract"], state["training"]
        encoder, records, batches = inputs(c["vocab"], panel, enabled)
        if enabled:
            used = set()
            for b in batches:
                for key in ("public_ids", "action_ids"):
                    used.update(b[key][b[key] >= baseline_size].tolist())
            if used != set(range(baseline_size, len(c["vocab"]))):
                raise ValueError("Panel misses sequencing terms")
        model = _factory(c["vocab"], len(c["private_vocab"]), Shape(), mode_emb=True, hl_gauss=True)
        model.eval()
        results = {}
        for name, dll in (("fp32", MODE_DLL), ("bf16", checked_bf16())):
            actor = NativeActor(dll, model.actor.trunk, model.actor.policy, behavior=t["behavior"])
            results[name] = native(actor, batches)
            if name == "fp32":
                logits = desktop(actor, batches, gpu)
                if gpu:
                    results["desktop"] = logits
                    report[f"desktop_native_{enabled}"] = float(np.max(np.abs(logits - results[name])))
            else:
                pair.append((actor, encoder))
        if gpu:
            model.cuda()
            for block in model.actor.trunk.blocks:
                block.bf16 = True
            configure_heads(model, True)
        if enabled:
            # A zero-only check cannot detect an actor silently dropping all added IDs.
            probe = dict(t["behavior"])
            table = probe["trunk.feature.weight"].clone()
            table[baseline_size:] = table[1:1 + len(table) - baseline_size]
            probe["trunk.feature.weight"] = table
            for name, dll in (("fp32", MODE_DLL), ("bf16", checked_bf16())):
                actor = NativeActor(dll, model.actor.trunk, model.actor.policy, behavior=probe)
                changed = native(actor, batches)
                if not np.isfinite(changed).all() or np.array_equal(results[name], changed):
                    raise ValueError(f"{name} insensitive to added terms")
                if gpu and name == "fp32":
                    test = desktop(actor, batches, True)
                    if np.array_equal(test, results["desktop"]):
                        raise ValueError("Desktop actor insensitive to added terms")
                    report["probe_native_error"] = float(np.max(np.abs(test - changed)))
            del probe, table, actor
        indices = torch.arange(len(records))
        # Use independent terminal fixture rows. No behavior samples, targets or steps.
        rows = [Decision(obs, 0, 0, 0., 0., terminal=True) for obs in records]
        wire = write_shard(rows, dict(lane=0, last_version=0, manifest=t["manifest"]))
        shard, _ = decode_flat(wire, 0, 0, t["manifest"])
        flat = FlatBatch([shard])
        flat.validate(0)
        report[f"wire_bytes_{enabled}"] = len(wire)
        generation = GpuGeneration(flat, next(model.parameters()).device)
        prepared = generation.slice(indices)
        for branch in ("raw", "ema"):
            model.load_state_dict(t[branch])
            if not gpu:
                dense, value, cont = model(records)
                results[branch + "_dense_logits"] = torch.cat(dense).numpy()
                results[branch + "_dense_value"] = value.numpy()
                results[branch + "_dense_continuation"] = cont.numpy()
            checks = []
            padded, values, cont = model._prepared(prepared, checks)
            if not all(checks):
                raise ValueError("Nonfinite prepared output")
            logits = [row[:len(record.actions["bindings"])]
                      for row, record in zip(padded, records, strict=True)]
            for key, out in (("logits", torch.cat(logits)), ("value", values), ("continuation", cont)):
                results[branch + "_" + key] = out.cpu().numpy()
        if not enabled:
            reference = results
        else:
            for name, x in results.items():
                if not np.isfinite(x).all():
                    raise ValueError(name)
                report[name] = float(np.max(np.abs(x - reference[name])))
                if not name.endswith(("value", "continuation")):
                    bounds = np.cumsum([len(a) for _, a, _ in panel])[:-1]
                    for current, old in zip(np.split(x, bounds), np.split(reference[name], bounds), strict=True):
                        if current.argmax() != old.argmax():
                            raise ValueError(f"{name} changed the selected action")
                np.testing.assert_array_equal(x, reference[name], err_msg=name)
        del model
    if gpu:
        if max(report["desktop_native_0"], report["desktop_native_1"], report["probe_native_error"]) > 1e-3:
            raise ValueError(f"Desktop vs native mismatch: {report}")
    if not gpu:
        report["bf16_us"] = measure(pair, panel)
    return report


def run(args):
    torch.set_num_threads(1)
    states = json.loads(args.panel.read_bytes())
    if not args.gpu_stop_sha256:
        return check(args.source, states)
    def owned():
        marker = (OUT / "STOP").read_bytes()
        if (not marker.startswith(b"ARCH-15 ") or
                hashlib.sha256(marker).hexdigest() != args.gpu_stop_sha256):
            raise RuntimeError("Private GPU pause changed")
        guard()
        stopped()
    owned()
    lock = os.open(ROOT / "artifacts/s14-cpu.lock",
                   os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        owned()
        result = check(args.source, states, gpu=True)
        torch.cuda.synchronize()
        owned()
        return result
    finally:
        os.close(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--gpu-stop-sha256")
    print(json.dumps(run(parser.parse_args())))
