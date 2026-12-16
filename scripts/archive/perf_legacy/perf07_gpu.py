"""Screen the private HIP public actor in the same exclusive slot as the frozen workers."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from perf06_bench import frozen_rows
from perf07_window import exclusive
from perf07_workers import arm, pipeline


def emit(**event):
    print(json.dumps(event, allow_nan=False), flush=True)


def fixtures(p, actor, guard, per_lane=256):
    from schema14_cpu import configure
    from schema14_packed import Encoder
    import os
    vocab = p.contract["vocab"]
    encoder = Encoder(vocab)
    configure(encoder, vocab, os.environ["STS2_S14_CPU"], single=True)
    samples = []
    for lane in (0, 4, 17):
        guard()
        rows, _ = frozen_rows(lane)
        for i, row in enumerate(rows[:per_lane]):
            if not i % 64:
                guard()
            obs = row.observation
            batch = encoder(obs.public, obs.actions)
            samples.append((batch, actor.forward(batch)))
        del rows
    return samples


def packets_for(codec, vocab, samples):
    import numpy as np
    packets = []
    for start in range(0, len(samples), 3):
        wire = np.empty(2**19, dtype=np.int32)
        size = codec.pack([x[0] for x in samples[start:start+3]], vocab, wire)
        packets.append(wire[:size].copy())
    return packets


def check_samples(samples, device, actor, guard):
    import numpy as np
    from schema14_collect import _sample

    def prob(z):
        u = np.exp(z.astype(np.float64) - z.max())
        return u / u.sum()

    worst = dict(candidate=0., logit=0., probability=0., logp=0.)
    exact = dict(candidate=0, logit=0, logp=0)
    rng1, rng2 = np.random.default_rng(614), np.random.default_rng(614)
    actions = bad_argmax = bad_action = history = macro_count = 0
    for start in range(0, len(samples), 24):
        guard()
        subset = samples[start:start+24]
        packets = packets_for(device.codec, actor.vocab, subset)
        data, menus, groups = device.execute(packets)
        if sum(groups) != len(data):
            raise RuntimeError("Misaligned worker responses")
        for (batch, ref), (_, pos, n, macro) in zip(subset, menus, strict=True):
            if n != len(batch["refs"]) or macro != batch["macro"][0]:
                raise ValueError("Changed public menu")
            history += int(batch["history_age"].any())
            macro_count += int(macro)
            feat = data[pos:pos+n]
            old = ref["logits"]
            got = actor.score(feat, np.full(n, macro, np.bool_))
            choice1, lp1 = _sample(old, rng1)
            choice2, lp2 = _sample(got, rng2)
            bad_argmax += int(old.argmax() != got.argmax())
            bad_action += int(choice1 != choice2)
            actions += n
            exact["candidate"] += int(feat.tobytes() == ref["candidates"].tobytes())
            exact["logit"] += int(old.tobytes() == got.tobytes())
            exact["logp"] += int(lp1.hex() == lp2.hex())
            worst["candidate"] = max(worst["candidate"], float(abs(feat-ref["candidates"]).max()))
            worst["logit"] = max(worst["logit"], float(abs(old-got).max()))
            worst["probability"] = max(worst["probability"], float(abs(prob(old)-prob(got)).max()))
            worst["logp"] = max(worst["logp"], abs(lp1-lp2))
    same = rng1.bit_generator.state == rng2.bit_generator.state
    passed = (same and not bad_action and not bad_argmax and worst["candidate"] <= 1e-5
              and worst["logit"] <= 1e-5 and worst["probability"] <= 2e-5)
    emit(event="parity", menus=len(samples), actions=actions, history=history, macro=macro_count,
         worst=worst, exact_menus=exact, same_rng=same, changed_argmax=bad_argmax,
         changed_actions=bad_action, passed=passed)
    return passed and exact["logit"] == len(samples) and exact["logp"] == len(samples)


def time_device(samples, device, actor, guard):
    """Include assembly, transfers, kernels and synchronization. Time the final host work separately."""
    import numpy as np
    nonforced = [sample for sample in samples if len(sample[0]["refs"]) > 1]
    rates = {}
    for n in (1, 3, 6, 12, 24):
        inputs = [nonforced[i:i+n] for i in range(0, len(nonforced)-n+1, n)][:48]
        work = [packets_for(device.codec, actor.vocab, group) for group in inputs]
        if not work:
            raise ValueError("Not enough samples")
        for packets in work[:4]:
            device.execute(packets)
        elapsed, host = [], []
        for i in range(96):
            if i % 16 == 0:
                guard()
            start = time.perf_counter()
            features, menus, _ = device.execute(work[i % len(work)])
            end = time.perf_counter()
            for _, first, count, macro in menus:
                actor.score(features[first:first+count], np.full(count, macro, np.bool_))
            host.append(time.perf_counter()-end)
            elapsed.append(end-start)
        rates[n] = n*len(elapsed)/sum(elapsed)
        emit(event="screen", nonforced_per_batch=n, calls=len(elapsed), unique_batches=len(work),
             mean_ms=float(np.mean(elapsed))*1000, p95_ms=float(np.quantile(elapsed,.95))*1000,
             native_heads_ms=float(np.mean(host))*1000, service_menus_per_second=rates[n])
    return rates


def main(args):
    if args.seconds is None:
        args.seconds = 48 if args.desktop_reference else (220 if args.joint else 128)
    with exclusive(args.stop_sha, args.seconds) as guard:
        import torch
        from schema14_gfx import DeviceActor
        from schema14_gfx_queue import Broker
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.version.hip:
            raise RuntimeError("Expected the ROCm learner environment")
        if args.joint:
            from perf07_joint import screen
            return screen(args, guard, emit, fixtures, check_samples, time_device)
        p, behavior = pipeline(args.checkpoint, torch)
        actor = behavior.actor
        if args.desktop_reference:
            from perf07_joint import desktop_reference
            from schema14_gfx_build import check_deployment
            folder = check_deployment(args.folder)
            controls = desktop_reference(args.desktop_reference, behavior.version)
            guard()
            with closing(DeviceActor(folder, actor, torch.cuda.Stream())) as device:
                arm(p, behavior, guard, "desktop-gpu", [128, 512], controls, broker=Broker(folder, device))
            return
        samples = fixtures(p, actor, guard)
        stream = torch.cuda.Stream()
        emit(event="device", name=torch.cuda.get_device_name(), behavior=behavior.version, free=guard())
        with closing(DeviceActor(args.folder, actor, stream)) as device:
            ok = check_samples(samples, device, actor, guard)
            if not ok:
                emit(event="retain_native", reason="frozen public scores differ")
                return
            rates = time_device(samples, device, actor, guard)
            del samples
            if args.workers:
                counts = [128, 256, 256]
                control = arm(p, behavior, guard, "full", counts)
                for mode in ("full", "desktop"):
                    samples = arm(p, behavior, guard, mode+"-gpu", counts, control,
                                  broker=Broker(args.folder, device))
                    warm = samples[1:]
                    emit(event="connected", mode=mode, nonforced_ceiling=rates[24 if mode=="full" else 12],
                         decisions_per_second=sum(x["rows"] for x in warm)/sum(x["seconds"] for x in warm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("stop_sha")
    parser.add_argument("--seconds", type=int, help="Local guard deadline, at most 240 seconds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--workers", action="store_true")
    mode.add_argument("--joint", action="store_true")
    mode.add_argument("--desktop-reference", type=Path, help="Complete joint JSONL with matched desktop CPU cuts")
    main(parser.parse_args())
