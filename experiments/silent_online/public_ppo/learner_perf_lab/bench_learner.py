"""Reproducible CPU-only benchmark + explicit opt-in guarded offline ROCm benchmark CLI.

SAFETY:
- Defaults strictly to CPU-only, 1 thread, low process priority.
- NEVER imports CUDA/ROCm or queries GPU properties in CPU mode.
- ROCm mode requires BOTH --allow-rocm-offline-window AND STS2_OFFLINE_ROCM_WINDOW=EXCLUSIVE,
  plus explicit live-run pause confirmation (--confirm-live-paused) and memory headroom guards.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import ctypes
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

PPO_ROOT = Path(__file__).resolve().parents[1]
if str(PPO_ROOT) not in sys.path:
    sys.path.insert(0, str(PPO_ROOT))

from schema15 import mix
from schema15.block_transfer import Bounds, Transfers
from schema15.model import SHAPES
from schema15.overlap_collect import ForestBlock
from schema15.packed_batch import PackedBatch
from schema15.packed_learner import ScratchLearner, target_pass
from schema15.packed_model import PackedSchema15Model
from schema15.tests.fixtures import event, fight, macro_states, view

from learner_perf_lab.fast_learner import (
    DenseCache,
    bf16_weight_cache,
    fast_policy,
    fast_scatter,
    fast_step,
    fast_target_pass,
    merge_packed_batches,
)
from learner_perf_lab.native_merge import build_extension, create_merged_handle, merge_native

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "sts2ml-learner-perf-lab-493075bc"
GIB = 2**30


def _set_low_priority():
    if os.name == "nt":
        try:
            BELOW_NORMAL = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL)
        except Exception:
            pass


def _headroom():
    free_disk = shutil.disk_usage(Path.cwd()).free / GIB
    if os.name == "nt":
        status = (ctypes.c_ulonglong * 8)()
        status[0] = ctypes.sizeof(status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return dict(
            free_ram_gib=round(status[2] / GIB, 2),
            free_commit_gib=round(status[4] / GIB, 2),
            free_disk_gib=round(free_disk, 2),
        )
    return dict(free_disk_gib=round(free_disk, 2))


def _summarize(samples: list[float]) -> dict:
    s = sorted(samples)
    n = len(s)
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    return dict(
        median_ms=round(statistics.median(s) * 1000.0, 3),
        iqr_ms=round((q3 - q1) * 1000.0, 3),
        min_ms=round(s[0] * 1000.0, 3),
        max_ms=round(s[-1] * 1000.0, 3),
        rounds=n,
    )


def _paired_bench(fns: dict, *, warmup: int = 2, rounds: int = 7, seed: int = 17, sync_fn=None, setup_fn=None):
    rng = random.Random(seed)
    names = list(fns)
    for _ in range(warmup):
        for name in names:
            arg = setup_fn(name) if setup_fn else None
            if sync_fn:
                sync_fn()
            fns[name]() if setup_fn is None else fns[name](arg)
            if sync_fn:
                sync_fn()
    results = {name: [] for name in names}
    for _ in range(rounds):
        order = names[:]
        rng.shuffle(order)
        for name in order:
            arg = setup_fn(name) if setup_fn else None
            if sync_fn:
                sync_fn()
            t0 = perf_counter()
            fns[name]() if setup_fn is None else fns[name](arg)
            if sync_fn:
                sync_fn()
            results[name].append(perf_counter() - t0)
    return {name: _summarize(v) for name, v in results.items()}


def _build_synthetic_group_blocks(*, block_size: int = 256, n_blocks: int = 12, realistic_width: bool = False):
    """Build realistic mixed combat/macro ForestBlocks without any simulator or GPU.

    When realistic_width=True, expands combat deck/hand/history lists so average board
    tokens match live S15 rollouts (~36-40 tokens/dec instead of fixture ~12 tokens/dec).
    """
    base_fight = fight()
    if realistic_width:
        f = deepcopy(base_fight)
        card = f["hand"][0]
        skill = f["hand"][1]
        f["player"]["deck"] = [card, skill] * 14
        f["player"]["deck_size"] = 28
        f["draw_pile"] = [card, skill] * 5
        f["discard_pile"] = [card, skill] * 4
        f["hand"] = [dict(card, index=i) for i in range(6)] + [dict(skill, index=6 + i) for i in range(3)]
        f["player"]["relics"] = f["player"]["relics"] * 6
        foe = f["enemies"][0]
        f["enemies"] = [dict(foe, index=10 + i * 10, hp=8 + i) for i in range(4)]
        f["public_combat_history"] = [dict(round=r + 1, enemies=[foe]) for r in range(6)]
        c = view(f, calculate=True)
    else:
        c = view(base_fight, calculate=True)
    c_prac = replace(c, mode=0)
    e = replace(view(event()), event_bias=(0.125, -0.25))
    macros = [view(s) for s in macro_states()]
    pool = [c, c, c_prac, c, c, c_prac, e, *macros[:3]]
    rng = np.random.default_rng(1515)
    blocks = []
    for _ in range(n_blocks):
        rows = [pool[int(i)] for i in rng.integers(0, len(pool), size=block_size)]
        blocks.append(ForestBlock(rows))
    return blocks


def _make_sidecars(rng, n, menus, pw=16, device="cpu"):
    choices = torch.tensor([int(rng.integers(0, m)) for m in menus], dtype=torch.long, device=device)
    private = (
        torch.tensor(rng.integers(1, 168, size=(n, pw)), dtype=torch.long, device=device),
        torch.tensor(rng.integers(0, 1152, size=(n, pw)), dtype=torch.long, device=device),
    )
    aux = torch.tensor(rng.random((n, 12)), dtype=torch.float32, device=device)
    aux[:, ::2] = (aux[:, ::2] > 0.3).float()
    aux[:, 1] = aux[:, 1].round()
    aux[:, [5, 11]] = (aux[:, [5, 11]] * 3).floor()
    beh = torch.tensor(-rng.random(n) - 0.1, dtype=torch.float32, device=device)
    adv = torch.tensor(rng.normal(0.0, 1.0, size=n), dtype=torch.float32, device=device)
    ret = torch.tensor(rng.normal(0.0, 1.0, size=n), dtype=torch.float32, device=device)
    rem = torch.tensor(rng.normal(0.0, 1.0, size=n), dtype=torch.float32, device=device)
    start_lp = (beh + torch.tensor(rng.normal(0.0, 0.05, size=n), dtype=torch.float32, device=device)).clamp_max(-1e-4)
    start_v = ret + torch.tensor(rng.normal(0.0, 0.1, size=n), dtype=torch.float32, device=device)
    targets = torch.stack((beh, adv, ret, rem, start_lp, start_v), dim=1)
    return choices, private, aux, targets


def run_cpu_benchmark(args) -> dict:
    torch.set_num_threads(1)
    _set_low_priority()
    ext_path = build_extension()
    report = dict(
        mode="cpu_only",
        torch_threads=torch.get_num_threads(),
        extension=str(ext_path),
        headroom_before=_headroom(),
        caveat="CPU-only bounded timings. GPU timings remain PENDING until an authorized exclusive ROCm window.",
    )

    # 1. Merge + Public Slice + Bounds + Flat Pack benchmark (1 group = 12 blocks)
    blocks = _build_synthetic_group_blocks(
        block_size=args.block_size, n_blocks=args.n_blocks, realistic_width=args.realistic_width
    )
    total_n = args.block_size * args.n_blocks
    rng = np.random.default_rng(2026)
    ids = rng.permutation(total_n)
    bounds = Bounds()
    flat_buf = bytearray(32 * 1024 * 1024)
    ref_merged = mix.merge(blocks, ids)
    nat_merged = merge_native(blocks, ids)
    nat_handle = create_merged_handle(blocks, ids)
    slice_size = min(args.slice_size, total_n)
    n_slices = total_n // slice_size
    avg_board_tokens = float(ref_merged.lengths.mean())
    avg_menu_tokens = float(ref_merged.menus.mean())
    report["workload"] = dict(
        n_blocks=args.n_blocks,
        block_size=args.block_size,
        total_rows_per_group=total_n,
        slice_size=slice_size,
        n_slices=n_slices,
        realistic_width=args.realistic_width,
        avg_board_tokens=round(avg_board_tokens, 2),
        avg_menu_tokens=round(avg_menu_tokens, 2),
    )

    def ref_merge_and_slice():
        m = mix.merge(blocks, ids)
        for s in range(0, n_slices * slice_size, slice_size):
            bounds.check(m.public(s, s + slice_size), "ref")

    def ref_merge_slice_and_transfer():
        pool = Transfers("cpu", prefetch=False)
        try:
            m = mix.merge(blocks, ids)
            for s in range(0, n_slices * slice_size, slice_size):
                pool.move(bounds.check(m.public(s, s + slice_size), "ref"))
        finally:
            pool.close()

    def handle_merge_and_slice():
        h = create_merged_handle(blocks, ids)
        for s in range(0, n_slices * slice_size, slice_size):
            h.public_slice(s, s + slice_size)

    def handle_merge_and_flat():
        h = create_merged_handle(blocks, ids)
        for s in range(0, n_slices * slice_size, slice_size):
            h.public_flat_into(s, s + slice_size, flat_buf)

    def handle_merge_and_paired_flat():
        h = create_merged_handle(blocks, ids)
        for s in range(0, n_slices * slice_size, 2 * slice_size):
            e2 = min(s + 2 * slice_size, n_slices * slice_size)
            h.public_flat_into(s, e2, flat_buf)

    report["merge_only"] = _paired_bench(
        {
            "ref_mix_merge": lambda: mix.merge(blocks, ids),
            "native_cpp_merge": lambda: merge_native(blocks, ids),
            "native_handle_merge": lambda: create_merged_handle(blocks, ids),
        },
        warmup=args.warmup,
        rounds=args.rounds,
    )
    report["slice_only"] = _paired_bench(
        {
            "ref_public_and_bounds": lambda: [
                bounds.check(ref_merged.public(s, s + slice_size), "ref")
                for s in range(0, n_slices * slice_size, slice_size)
            ],
            "native_public_fast": lambda: [
                nat_merged.public_fast(s, s + slice_size)
                for s in range(0, n_slices * slice_size, slice_size)
            ],
            "handle_public_slice": lambda: [
                nat_handle.public_slice(s, s + slice_size)
                for s in range(0, n_slices * slice_size, slice_size)
            ],
            "handle_public_flat_into": lambda: [
                nat_handle.public_flat_into(s, s + slice_size, flat_buf)
                for s in range(0, n_slices * slice_size, slice_size)
            ],
        },
        warmup=args.warmup,
        rounds=args.rounds,
    )
    report["merge_plus_slice"] = _paired_bench(
        {
            "ref_merge_public_bounds": ref_merge_and_slice,
            "ref_merge_public_bounds_transfers": ref_merge_slice_and_transfer,
            "handle_merge_public_slice": handle_merge_and_slice,
            "handle_merge_public_flat_into": handle_merge_and_flat,
            "handle_merge_paired2x_flat_into": handle_merge_and_paired_flat,
        },
        warmup=args.warmup,
        rounds=args.rounds,
    )

    # 2. Compute projected full-update (98,304 rows = 8 groups) CPU-stage estimate
    scale_to_98k = 98304.0 / (8.0 * total_n)
    mps = report["merge_plus_slice"]
    report["extrapolated_98k_cpu_stage_s_ESTIMATE"] = dict(
        scale_factor=round(scale_to_98k, 2),
        ref_no_transfer_8g_s=round(8.0 * mps["ref_merge_public_bounds"]["median_ms"] * scale_to_98k / 1000.0, 3),
        ref_with_transfer_8g_s=round(8.0 * mps["ref_merge_public_bounds_transfers"]["median_ms"] * scale_to_98k / 1000.0, 3),
        handle_slice_8g_s=round(8.0 * mps["handle_merge_public_slice"]["median_ms"] * scale_to_98k / 1000.0, 3),
        handle_flat_8g_s=round(8.0 * mps["handle_merge_public_flat_into"]["median_ms"] * scale_to_98k / 1000.0, 3),
        handle_paired2x_flat_8g_s=round(8.0 * mps["handle_merge_paired2x_flat_into"]["median_ms"] * scale_to_98k / 1000.0, 3),
        note="Linear extrapolation from synthetic blocks. Live 98k timings include DMA/ROCm and must be measured in an exclusive window.",
    )

    # 2b. Measure redundant S16 SHA-256 _digest() cost on these exact blocks (read-only!)
    try:
        from schema16.forest import _digest, Columns
        empty_col = Columns(np.empty(0, np.int32), np.empty(0, np.uint16), np.empty(0, np.float32))
        s16_sha_times = []
        for _ in range(args.rounds):
            t0 = perf_counter()
            for bi, blk in enumerate(blocks):
                _digest((0, 0, bi), blk, empty_col, empty_col)
            s16_sha_times.append(perf_counter() - t0)
        s16_sha_summary = _summarize(s16_sha_times)
        report["s16_base_sha256_overhead"] = dict(
            per_group_ms=s16_sha_summary,
            extrapolated_8groups_one_pass_s_ESTIMATE=round(8.0 * s16_sha_summary["median_ms"] * scale_to_98k / 1000.0, 3),
            note="Read-only timing of schema16.forest._digest() on base DAG only (excludes macro Columns, so real S16 double-hash is >= this).",
        )
    except Exception as exc:
        report["s16_base_sha256_overhead"] = dict(error=str(exc))

    # 3. PyTorch eager model & step microbatch benchmark (CPU 1-thread, compact shape)
    shape = SHAPES[0]
    m_ref = PackedSchema15Model(shape)
    micro_n = args.micro_rows
    n_micros = args.micro_count
    micros = []
    for k in range(n_micros):
        st = k * micro_n
        pub = nat_merged.public_fast(st, st + micro_n)
        ch, priv, aux, tgt = _make_sidecars(rng, micro_n, nat_merged.menus[st : st + micro_n].tolist(), pw=16)
        micros.append(PackedBatch(pub, ch, priv, aux, tgt))

    merged_pairs = [merge_packed_batches(micros[i : i + 2])[0] for i in range(0, len(micros), 2)]
    dense_ref = [b.public.sparse.scatter() for b in micros]
    cache_bytes = sum(t.numel() * t.element_size() for t in dense_ref)
    report["scatter_only"] = _paired_bench(
        {
            "ref_sparse_scatter": lambda: [b.public.sparse.scatter() for b in micros],
            "fast_scatter": lambda: [fast_scatter(b.public.sparse) for b in micros],
        },
        warmup=args.warmup,
        rounds=args.rounds,
    )
    report["dense_cache_bytes_per_micro_avg"] = round(cache_bytes / len(micros))
    report["dense_cache_est_192_micros_mib"] = round((cache_bytes / len(micros)) * 192 / (1024 * 1024), 1)

    with torch.no_grad():
        report["target_pass_cpu"] = _paired_bench(
            {
                "ref_target_pass_split": lambda: [target_pass(m_ref, b) for b in micros],
                "fast_target_pass_split": lambda: [fast_target_pass(m_ref, b) for b in micros],
                "fast_target_pass_paired2x": lambda: [fast_target_pass(m_ref, b) for b in merged_pairs],
                "fast_target_pass_cached_dense": lambda: [
                    fast_target_pass(m_ref, b, d) for b, d in zip(micros, dense_ref, strict=True)
                ],
            },
            warmup=1,
            rounds=args.rounds,
        )

    # Full optimizer step comparison (deepcopy/setup excluded from timed window!)
    base_state = {k: v.clone() for k, v in m_ref.state_dict().items()}
    learner_pool = ScratchLearner(deepcopy(m_ref), seed=17, effective_rows=4096, practice_lanes=6)

    def setup_step(_name):
        learner_pool.model.load_state_dict(base_state, strict=True)
        learner_pool.optimizer.state.clear()
        learner_pool.controller = type(learner_pool.controller)(17)
        learner_pool.begin_update()
        return learner_pool

    def run_step(learner, pair_size, use_fast, use_cache=False):
        if use_fast:
            cache = DenseCache() if use_cache else None
            keys = list(range(len(micros))) if use_cache else None
            fast_step(learner, micros, pair_size=pair_size, dense_cache=cache, batch_keys=keys)
        else:
            learner.step(micros)
        learner.end_update()

    step_fns = {
        "ref_step_1x": lambda l: run_step(l, 1, False),
        "fast_step_1x": lambda l: run_step(l, 1, True, False),
        "fast_step_1x_cached_dense": lambda l: run_step(l, 1, True, True),
        "fast_step_2x_paired": lambda l: run_step(l, 2, True, False),
        "fast_step_2x_paired_cached": lambda l: run_step(l, 2, True, True),
    }
    if len(micros) >= 4 and len(micros) % 4 == 0:
        step_fns["fast_step_4x_paired"] = lambda l: run_step(l, 4, True, False)

    report["learner_step_cpu"] = _paired_bench(
        step_fns, warmup=1, rounds=max(3, args.rounds // 2 + 1), setup_fn=setup_step
    )
    report["headroom_after"] = _headroom()
    return report


def run_rocm_offline_benchmark(args) -> dict:
    """Explicit opt-in offline ROCm benchmark (512 vs 1024 vs 2048). NEVER invoked automatically."""
    if not args.allow_rocm_offline_window:
        raise SystemExit("Refusing GPU access: pass --allow-rocm-offline-window during an authorized exclusive window.")
    if os.environ.get("STS2_OFFLINE_ROCM_WINDOW") != "EXCLUSIVE":
        raise SystemExit("Refusing GPU access: set STS2_OFFLINE_ROCM_WINDOW=EXCLUSIVE only when live training is paused.")
    if not args.confirm_live_paused:
        raise SystemExit("Refusing GPU access: pass --confirm-live-paused after verifying live S15/S16 stopped cleanly.")

    hr = _headroom()
    if hr["free_disk_gib"] < 15 or hr.get("free_ram_gib", 99) < 4 or hr.get("free_commit_gib", 99) < 7.5:
        raise RuntimeError(f"Insufficient headroom for offline ROCm benchmark: {hr}")

    import torch as _t
    if not _t.version.hip or not _t.cuda.is_available():
        raise RuntimeError("Expected a ROCm device")
    device = _t.device("cuda")
    sync = lambda: _t.cuda.synchronize(device)

    # One synthetic 8,192-row step, excluding staging and transfers.
    from schema15.block_transfer import Transfers

    blocks = _build_synthetic_group_blocks(block_size=1024, n_blocks=12, realistic_width=True)
    rng = np.random.default_rng(1515)
    ids = rng.permutation(12 * 1024)
    handle = create_merged_handle(blocks, ids)
    m_base = PackedSchema15Model(SHAPES[1], bf16=True).to(device)
    base_state = {k: v.clone() for k, v in m_base.state_dict().items()}
    learner_pool = ScratchLearner(deepcopy(m_base), seed=9, effective_rows=4096, practice_lanes=6)

    # Transfer 16x512 micros (and pre-paired 8x1024 micros built on CPU -> ZERO GPU torch.cat!)
    pool = Transfers(device, prefetch=True)
    micros, cpu_paired_1024, sidecars_16 = [], [], []
    try:
        for k in range(16):
            st = k * 512
            pub_cpu = handle.public_slice(st, st + 512)
            ch, priv, aux, tgt = _make_sidecars(rng, 512, [int(pub_cpu.menu.offsets[i + 1] - pub_cpu.menu.offsets[i]) for i in range(512)], pw=24)
            sidecars_16.append((ch, priv, aux, tgt))
            c_d, p_d, a_d, t_d = pool.move((ch, priv, aux, tgt))
            pub_d = pool.move(pub_cpu)
            micros.append(PackedBatch(pub_d, c_d, p_d, a_d, t_d))
        for k in range(8):
            r0 = (k * 2 * 512, (k * 2 + 1) * 512)
            r1 = ((k * 2 + 1) * 512, (k * 2 + 2) * 512)
            pub_cpu = handle.public_ranges((r0, r1))
            s0, s1 = sidecars_16[k * 2], sidecars_16[k * 2 + 1]
            ch = torch.cat((s0[0], s1[0]))
            priv = (torch.cat((s0[1][0], s1[1][0])), torch.cat((s0[1][1], s1[1][1])))
            aux = torch.cat((s0[2], s1[2]))
            tgt = torch.cat((s0[3], s1[3]))
            c_d, p_d, a_d, t_d = pool.move((ch, priv, aux, tgt))
            pub_d = pool.move(pub_cpu)
            cpu_paired_1024.append(PackedBatch(pub_d, c_d, p_d, a_d, t_d))
    finally:
        pool.close()

    def setup_rocm(_name):
        learner_pool.model.load_state_dict(base_state, strict=True)
        learner_pool.optimizer.state.clear()
        learner_pool.controller = type(learner_pool.controller)(9)
        learner_pool.begin_update()
        for g in learner_pool.optimizer.param_groups:
            g["lr"] = 1.5e-4
        return learner_pool

    # Measure reuse of immutable public features after target preparation.
    # Keep separate key spaces for the two different packing layouts.
    warm_dense = {}
    for paired, batches in ((False, micros), (True, cpu_paired_1024)):
        cache = warm_dense[paired] = DenseCache()
        for i, batch in enumerate(batches):
            cache.get(i, batch.public.sparse)

    def bench_step(learner, pair_size, use_fast, use_cache, split_query, prepaired=False):
        if prepaired:
            fast_step(
                learner, cpu_paired_1024, pair_size=1, logical_micro_rows=512, split_query=split_query,
                dense_cache=warm_dense[True] if use_cache else None,
                batch_keys=list(range(len(cpu_paired_1024))) if use_cache else None,
            )
        elif use_fast:
            fast_step(
                learner, micros, pair_size=pair_size, split_query=split_query,
                dense_cache=warm_dense[False] if use_cache else None,
                batch_keys=list(range(len(micros))) if use_cache else None,
            )
        else:
            learner.step(micros)
        if learner.end_update()["aux_microbatches"] != 16:
            raise RuntimeError("Changed the 16 logical microbatches in one optimizer step")

    # Target-pass apples-to-apples (16x512 uncached vs bf16_weight_cache vs 8x1024 cached)
    tp_results = _paired_bench(
        {
            "ref_target_16x512_uncached": lambda: [target_pass(m_base, b) for b in micros],
            "fast_target_16x512_bf16cache": lambda: (
                _run_with_bf16_cache(m_base, micros)
            ),
            "fast_target_8x1024_bf16cache": lambda: (
                _run_with_bf16_cache(m_base, cpu_paired_1024)
            ),
        },
        warmup=2,
        rounds=args.rounds,
        sync_fn=sync,
    )

    _t.cuda.reset_peak_memory_stats(device)
    out = dict(
        mode="rocm_offline_exclusive",
        device=_t.cuda.get_device_name(0),
        headroom_before=hr,
        warm_dense_bytes_by_rows={512: warm_dense[False].nbytes(), 1024: warm_dense[True].nbytes()},
        target_pass_results=tp_results,
        step_results=_paired_bench(
            {
                "ref_512_x16": lambda l: bench_step(l, 1, False, False, False),
                "fast_512_x16": lambda l: bench_step(l, 1, True, False, False),
                "fast_512_x16_cached_dense": lambda l: bench_step(l, 1, True, True, False),
                "fast_gpu_paired_1024_x8": lambda l: bench_step(l, 2, True, False, False),
                "fast_cpu_prepaired_1024_x8": lambda l: bench_step(l, 1, True, False, False, prepaired=True),
                "fast_cpu_prepaired_1024_x8_cached_dense": lambda l: bench_step(l, 1, True, True, False, prepaired=True),
                "fast_cpu_prepaired_1024_x8_split_query": lambda l: bench_step(l, 1, True, True, True, prepaired=True),
                "fast_gpu_paired_2048_x4": lambda l: bench_step(l, 4, True, False, False),
            },
            warmup=2,
            rounds=args.rounds,
            sync_fn=sync,
            setup_fn=setup_rocm,
        ),
        peak_allocated_gib=round(_t.cuda.max_memory_allocated(device) / GIB, 3),
        peak_reserved_gib=round(_t.cuda.max_memory_reserved(device) / GIB, 3),
        headroom_after=_headroom(),
        caveat="Synthetic realistic-width 8192-row effective step. Validate on saved live 98k rollout before adoption.",
    )
    return out


def _run_with_bf16_cache(model, batches):
    layers = tuple(m for m in model.modules() if getattr(m, "bf16", False) and hasattr(m, "weight"))
    with bf16_weight_cache(layers):
        return [fast_target_pass(model, b) for b in batches]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-only", action="store_true", help="Run bounded CPU-only benchmark (default)")
    p.add_argument("--realistic-width", action="store_true", help="Expand synthetic combat boards closer to live ~36-40 tokens")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--n-blocks", type=int, default=6)
    p.add_argument("--slice-size", type=int, default=256)
    p.add_argument("--micro-rows", type=int, default=32)
    p.add_argument("--micro-count", type=int, default=4)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--out", type=Path, default=None)
    # Explicit guarded ROCm flags (never run without exclusive window!)
    p.add_argument("--allow-rocm-offline-window", action="store_true")
    p.add_argument("--confirm-live-paused", action="store_true")
    args = p.parse_args()

    if args.allow_rocm_offline_window:
        res = run_rocm_offline_benchmark(args)
    else:
        res = run_cpu_benchmark(args)

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.out or (DEFAULT_OUT_DIR / f"bench-{res['mode']}.json")
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
