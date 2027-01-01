"""Guarded offline ROCm correctness, gradient, VRAM, and synchronized timing harness.

SAFETY:
- Default mode (--compile-only / --cpu-verify) NEVER imports/initializes CUDA/ROCm or probes GPUs.
- ROCm execution requires ALL THREE explicit guards:
    1. --allow-rocm-offline-window
    2. STS2_OFFLINE_ROCM_WINDOW=EXCLUSIVE
    3. --confirm-live-paused
  plus host headroom >= 4 GiB RAM / >= 7.5 GiB commit / >= 15 GiB disk.
- Reports exact measured numbers separately from estimates and NEVER claims bitwise equivalence
  for changed floating-point reduction orders.
- Never modifies schema15/, schema16/, checkpoints, or live training.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import ctypes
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

from schema15.model import SHAPES
from schema15.packed_batch import PackedBatch, SparseSlice, scale_table
from schema15.packed_learner import ScratchLearner, aux_scale, ppo_loss, target_pass
from schema15.packed_model import PackedSchema15Model

from learner_perf_lab.bench_learner import _build_synthetic_group_blocks, _make_sidecars
from learner_perf_lab.fast_learner import (
    DenseCache,
    bf16_weight_cache,
    combine_chunked,
    fast_policy,
    fast_scatter,
    fast_step,
    fast_target_pass,
)
from learner_perf_lab.hip_ops import (
    DEFAULT_ARCH,
    EXPECTED_KERNELS,
    KERNEL_KERNARG_FORMATS,
    N_LAYOUTS,
    compile_hip_hsaco,
    hip_bias_gelu,
    hip_fused_forward,
    hip_fused_policy,
    hip_layernorm_d256,
    hip_scatter,
    inspect_hsaco_metadata,
)
from learner_perf_lab.native_merge import create_merged_handle

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "sts2ml-hip-fusion-lab"
GIB = 2**30


def _set_low_priority() -> None:
    if os.name == "nt":
        try:
            BELOW_NORMAL = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL)
        except Exception:
            pass


def _headroom() -> dict:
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
    return dict(
        median_ms=round(statistics.median(s) * 1000.0, 4),
        iqr_ms=round((s[(3 * n) // 4] - s[n // 4]) * 1000.0, 4),
        min_ms=round(s[0] * 1000.0, 4),
        max_ms=round(s[-1] * 1000.0, 4),
        rounds=n,
    )


def _paired_bench(fns: dict, *, warmup: int = 3, rounds: int = 9, seed: int = 17, sync_fn=None, setup_fn=None) -> dict:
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


def _err_stats(ref: torch.Tensor, cand: torch.Tensor) -> dict:
    rf = ref.detach().float()
    cf = cand.detach().float()
    diff = (cf - rf).abs()
    denom = rf.norm().clamp_min(1e-12)
    return dict(
        max_abs=float(diff.max().item()) if diff.numel() else 0.0,
        rel_l2=float((cf - rf).norm().item() / denom.item()) if diff.numel() else 0.0,
        exact_equal=bool(torch.equal(ref, cand)),
    )


def _make_synthetic_sparse(n_rows: int, target_nnz: int, seed: int, device: torch.device) -> SparseSlice:
    rng = np.random.default_rng(seed)
    if n_rows == 0:
        return SparseSlice(
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.uint16, device=device),
            torch.empty(0, dtype=torch.uint8, device=device),
            torch.empty(0, dtype=torch.uint8, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
        )
    if target_nnz == 0:
        return SparseSlice(
            torch.zeros(n_rows + 1, dtype=torch.int32, device=device),
            torch.tensor(rng.integers(0, N_LAYOUTS, size=n_rows), dtype=torch.uint16, device=device),
            torch.tensor(rng.integers(0, 32, size=n_rows), dtype=torch.uint8, device=device),
            torch.empty(0, dtype=torch.uint8, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
        )
    counts = np.minimum(40, rng.poisson(target_nnz / n_rows, size=n_rows)).astype(np.int32)
    offsets = np.empty(n_rows + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    nnz = int(offsets[-1])
    ords = np.empty(nnz, dtype=np.uint8)
    rows = np.empty(nnz, dtype=np.int32)
    for r in range(n_rows):
        c = int(counts[r])
        if c:
            s = int(offsets[r])
            ords[s : s + c] = np.sort(rng.choice(40, size=c, replace=False)).astype(np.uint8)
            rows[s : s + c] = r
    vals = rng.normal(0.0, 12.0, size=nnz).astype(np.float32)
    # Inject edge values (-0.0, clamp extremes)
    if nnz >= 4:
        vals[0] = -0.0
        vals[1] = 1e6
        vals[2] = -1e6
        vals[3] = 0.0
    return SparseSlice(
        torch.from_numpy(offsets).to(device),
        torch.tensor(rng.integers(0, N_LAYOUTS, size=n_rows), dtype=torch.uint16, device=device),
        torch.tensor(rng.integers(0, 32, size=n_rows), dtype=torch.uint8, device=device),
        torch.from_numpy(ords).to(device),
        torch.from_numpy(vals).to(device),
        torch.from_numpy(rows).to(device),
    )


def _hip_step(learner, batches, *, dense_cache=None, batch_keys=None, logical_micro_rows=None):
    """Drop-in exclusive-harness step using hip_fused_forward + hip_scatter."""
    batches = tuple(batches)
    labels = torch.cat([b.aux for b in batches])
    scale = aux_scale(labels)
    learner.optimizer.zero_grad(set_to_none=True)
    checks = []
    with bf16_weight_cache(learner._bf16_layers):
        for idx, batch in enumerate(batches):
            if dense_cache is not None and batch_keys is not None:
                dense = dense_cache.get(batch_keys[idx], batch.public.sparse, scatter_fn=hip_scatter)
            else:
                dense = hip_scatter(batch.public.sparse) if batch.public.sparse is not None else None
            policy, distributions = hip_fused_forward(learner.model, batch, dense)
            ppo, ratio = ppo_loss(
                learner.model.critic,
                policy.logits,
                distributions,
                batch.public.macro,
                batch.choices,
                batch.targets,
                learner.diagnostics,
                learner.warming,
                temperature=learner.temperature,
                entropy_bonus=getattr(getattr(learner, "fading", None), "entropy_bonus", True),
            )
            tasks = learner.model.auxiliary(policy, batch, scale)
            n = len(batch.choices)
            sub_sizes = (
                (logical_micro_rows,) * (n // logical_micro_rows)
                if logical_micro_rows is not None
                else (n,)
            )
            loss = combine_chunked(learner.controller, ppo, tasks, learner.probe_params, sub_sizes)
            cursor = 0
            for sz in sub_sizes:
                learner.losses.append(loss.detach()[cursor : cursor + sz].mean())
                cursor += sz
            ok = loss.isfinite().all() & ratio.isfinite().all() & batch.targets.isfinite().all()
            for t in tasks:
                ok = ok & t.isfinite().all()
            checks.append(ok)
            (loss.sum() / len(labels)).backward()
            del dense, policy, distributions, loss, ppo, tasks, ratio
    if not torch.stack(checks).all():
        raise ValueError("Nonfinite loss, ratio or labels")
    norm = torch.nn.utils.clip_grad_norm_(learner.model.parameters(), 0.5, error_if_nonfinite=True)
    learner.optimizer.step()
    learner.norms.append(norm.detach())
    return norm


def run_compile_only(arch: str) -> dict:
    _set_low_priority()
    hsaco = compile_hip_hsaco(arch=arch)
    meta = inspect_hsaco_metadata(hsaco)
    missing = [k for k in EXPECTED_KERNELS if k not in meta]
    if missing:
        raise RuntimeError(f"Missing expected kernels in {hsaco}: {missing}")
    kernarg_mismatches = {}
    for k, (_, exp_sz) in KERNEL_KERNARG_FORMATS.items():
        if meta[k].kernarg_segment_size != exp_sz:
            kernarg_mismatches[k] = dict(actual=meta[k].kernarg_segment_size, expected=exp_sz)
    if kernarg_mismatches:
        raise RuntimeError(f"Kernarg ABI size mismatch: {kernarg_mismatches}")
    return dict(
        mode="compile_only",
        arch=arch,
        hsaco_path=str(hsaco),
        hsaco_bytes=hsaco.stat().st_size,
        headroom=_headroom(),
        kernels={
            name: dict(
                vgprs=m.vgpr_count,
                sgprs=m.sgpr_count,
                vgpr_spills=m.vgpr_spill_count,
                sgpr_spills=m.sgpr_spill_count,
                lds_bytes=m.group_segment_fixed_size,
                scratch_bytes=m.private_segment_fixed_size,
                kernarg_bytes=m.kernarg_segment_size,
                wavefront_size=m.wavefront_size,
            )
            for name, m in meta.items()
        },
        note="Offline compilation succeeded with zero GPU access. ROCm execution remains PENDING exclusive window.",
    )


def run_rocm_exclusive(args) -> dict:
    if not args.allow_rocm_offline_window:
        raise SystemExit("Refusing GPU access: pass --allow-rocm-offline-window during an authorized exclusive window.")
    if os.environ.get("STS2_OFFLINE_ROCM_WINDOW") != "EXCLUSIVE":
        raise SystemExit("Refusing GPU access: set STS2_OFFLINE_ROCM_WINDOW=EXCLUSIVE only when live training is paused.")
    if not args.confirm_live_paused:
        raise SystemExit("Refusing GPU access: pass --confirm-live-paused after verifying live training stopped cleanly.")

    hr = _headroom()
    if hr["free_disk_gib"] < 15 or hr.get("free_ram_gib", 99) < 4 or hr.get("free_commit_gib", 99) < 7.5:
        raise RuntimeError(f"Insufficient headroom for exclusive ROCm harness: {hr}")

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Expected an available ROCm device")
    device = torch.device("cuda")
    sync = lambda: torch.cuda.synchronize(device)
    hsaco = compile_hip_hsaco(arch=args.arch)
    report: dict = dict(
        mode="rocm_offline_exclusive",
        device=torch.cuda.get_device_name(0),
        torch_version=torch.__version__,
        hip_version=torch.version.hip,
        arch=args.arch,
        hsaco_path=str(hsaco),
        headroom_before=hr,
        disclaimer="Do not assume bitwise equivalence for changed FP32 reduction order.",
    )

    # 1. Fused sparse-to-dense scatter correctness & timing
    scatter_cases = [
        ("empty_0", 0, 0),
        ("zero_nnz_512", 512, 0),
        ("fixture_338_538", 338, 538),
        ("live_2048_6000", 2048, 6000),
        ("live_4096_16000", 4096, 16000),
    ]
    scatter_out = {}
    for label, nr, nnz in scatter_cases:
        sp = _make_synthetic_sparse(nr, nnz, seed=101 + nr, device=device)
        d_ref = sp.scatter()
        d_fast = fast_scatter(sp)
        d_hip = hip_scatter(sp, arch=args.arch)
        sync()
        scatter_out[label] = dict(
            parity_vs_ref=_err_stats(d_ref, d_hip),
            parity_vs_fast=_err_stats(d_fast, d_hip),
            timing=_paired_bench(
                {
                    "ref_scatter": lambda s=sp: s.scatter(),
                    "fast_scatter": lambda s=sp: fast_scatter(s),
                    "hip_scatter": lambda s=sp: hip_scatter(s, arch=args.arch),
                },
                warmup=args.warmup,
                rounds=args.rounds,
                sync_fn=sync,
            ),
            dense_kib=round(d_ref.numel() * 4 / 1024.0, 2),
        )
    report["sparse_scatter"] = scatter_out

    # 2. Fused bias + exact GELU (+ BF16 RNE) correctness/grad & timing
    bg_out = {}
    for n_rows in (12059, 18688, 20600, 37376):
        torch.manual_seed(42)
        x = torch.randn(n_rows, 768, device=device, requires_grad=True)
        b = torch.randn(768, device=device, requires_grad=True)
        g = torch.randn(n_rows, 768, device=device)
        # Reference
        y_ref = torch.nn.functional.gelu(x + b, approximate="none")
        y_ref.backward(g)
        dx_ref, db_ref = x.grad.clone(), b.grad.clone()
        x.grad = b.grad = None
        # HIP FP32
        y_hip = hip_bias_gelu(x, b, out_bf16=False, arch=args.arch)
        y_hip.backward(g)
        dx_hip, db_hip = x.grad.clone(), b.grad.clone()
        x.grad = b.grad = None
        # HIP BF16
        yb_hip = hip_bias_gelu(x, b, out_bf16=True, arch=args.arch)
        yb_hip.float().backward(g)
        sync()
        bg_out[f"n{n_rows}x768"] = dict(
            fwd_f32=_err_stats(y_ref, y_hip),
            fwd_bf16=_err_stats(y_ref.bfloat16(), yb_hip),
            dx_f32=_err_stats(dx_ref, dx_hip),
            db_f32=_err_stats(db_ref, db_hip),
            timing_fwd_bwd=_paired_bench(
                {
                    "eager_f32": lambda: _run_bg_eager(x, b, g, False),
                    "eager_bf16": lambda: _run_bg_eager(x, b, g, True),
                    "hip_f32": lambda: _run_bg_hip(x, b, g, False, args.arch),
                    "hip_bf16": lambda: _run_bg_hip(x, b, g, True, args.arch),
                },
                warmup=args.warmup,
                rounds=args.rounds,
                sync_fn=sync,
            ),
        )
    report["bias_gelu"] = bg_out

    # 3. Fused residual + bias + LayerNorm (D=256) correctness/grad & timing
    ln_out = {}
    for n_rows in (5678, 12059, 18688, 20600, 37376):
        torch.manual_seed(77)
        x = torch.randn(n_rows, 256, device=device, requires_grad=True)
        res = torch.randn(n_rows, 256, device=device, requires_grad=True)
        lb = torch.randn(256, device=device, requires_grad=True)
        gm = torch.randn(256, device=device, requires_grad=True)
        bt = torch.randn(256, device=device, requires_grad=True)
        gy = torch.randn(n_rows, 256, device=device)
        gr = torch.randn(n_rows, 256, device=device)
        t_ref = x + res + lb
        y_ref = torch.nn.functional.layer_norm(t_ref, (256,), gm, bt, eps=1e-5)
        (y_ref * gy + t_ref * gr).sum().backward()
        ref_grads = (x.grad.clone(), gm.grad.clone(), bt.grad.clone(), lb.grad.clone())
        for p in (x, res, lb, gm, bt):
            p.grad = None
        y_h, r_h = hip_layernorm_d256(x, gm, bt, residual=res, lin_bias=lb, eps=1e-5, arch=args.arch)
        (y_h * gy + r_h * gr).sum().backward()
        sync()
        ln_out[f"n{n_rows}x256"] = dict(
            fwd_y=_err_stats(y_ref, y_h),
            fwd_res=_err_stats(t_ref, r_h),
            dx=_err_stats(ref_grads[0], x.grad),
            dgamma=_err_stats(ref_grads[1], gm.grad),
            dbeta=_err_stats(ref_grads[2], bt.grad),
            dbias=_err_stats(ref_grads[3], lb.grad),
            timing_fwd_bwd=_paired_bench(
                {
                    "eager_res_bias_ln": lambda: _run_ln_eager(x, res, lb, gm, bt, gy, gr),
                    "hip_res_bias_ln": lambda: _run_ln_hip(x, res, lb, gm, bt, gy, gr, args.arch),
                },
                warmup=args.warmup,
                rounds=args.rounds,
                sync_fn=sync,
            ),
        )
    report["res_bias_layernorm_d256"] = ln_out

    # 4. End-to-end 8192-row step comparison (512x16 and CPU-prepaired 1024x8) with VRAM tracking
    from schema15.block_transfer import Transfers

    blocks = _build_synthetic_group_blocks(block_size=1024, n_blocks=12, realistic_width=True)
    rng = np.random.default_rng(1515)
    ids = rng.permutation(12 * 1024)
    handle = create_merged_handle(blocks, ids)
    m_base = PackedSchema15Model(SHAPES[1], bf16=True).to(device)
    base_state = {k: v.clone() for k, v in m_base.state_dict().items()}
    learner_pool = ScratchLearner(deepcopy(m_base), seed=9, effective_rows=4096, practice_lanes=6)

    pool = Transfers(device, prefetch=True)
    micros, prepaired_1024, sidecars = [], [], []
    try:
        for k in range(16):
            st = k * 512
            pub_cpu = handle.public_slice(st, st + 512)
            ch, priv, aux, tgt = _make_sidecars(
                rng, 512, [int(pub_cpu.menu.offsets[i + 1] - pub_cpu.menu.offsets[i]) for i in range(512)], pw=24
            )
            sidecars.append((ch, priv, aux, tgt))
            c_d, p_d, a_d, t_d = pool.move((ch, priv, aux, tgt))
            pub_d = pool.move(pub_cpu)
            micros.append(PackedBatch(pub_d, c_d, p_d, a_d, t_d))
        for k in range(8):
            r0 = (k * 2 * 512, (k * 2 + 1) * 512)
            r1 = ((k * 2 + 1) * 512, (k * 2 + 2) * 512)
            pub_cpu = handle.public_ranges((r0, r1))
            s0, s1 = sidecars[k * 2], sidecars[k * 2 + 1]
            ch = torch.cat((s0[0], s1[0]))
            priv = (torch.cat((s0[1][0], s1[1][0])), torch.cat((s0[1][1], s1[1][1])))
            aux = torch.cat((s0[2], s1[2]))
            tgt = torch.cat((s0[3], s1[3]))
            c_d, p_d, a_d, t_d = pool.move((ch, priv, aux, tgt))
            pub_d = pool.move(pub_cpu)
            prepaired_1024.append(PackedBatch(pub_d, c_d, p_d, a_d, t_d))
    finally:
        pool.close()

    warm_dense = {512: DenseCache(), 1024: DenseCache()}
    for i, b in enumerate(micros):
        warm_dense[512].get(i, b.public.sparse, scatter_fn=hip_scatter)
    for i, b in enumerate(prepaired_1024):
        warm_dense[1024].get(i, b.public.sparse, scatter_fn=hip_scatter)

    # Correctness parity of hip_fused_policy vs ref on one micro
    with torch.no_grad():
        p_ref = m_base.policy(micros[0].public)
        p_hip = hip_fused_policy(m_base.actor, micros[0].public)
        sync()
    report["policy_parity_bf16"] = dict(
        logits=_err_stats(p_ref.logits[micros[0].public.legal], p_hip.logits[micros[0].public.legal]),
        masks_equal=bool(torch.equal(micros[0].public.legal, p_hip.logits.isfinite())),
        context=_err_stats(p_ref.context, p_hip.context),
    )

    def setup_step(_name):
        learner_pool.model.load_state_dict(base_state, strict=True)
        learner_pool.optimizer.state.clear()
        learner_pool.controller = type(learner_pool.controller)(9)
        learner_pool.begin_update()
        for g_opt in learner_pool.optimizer.param_groups:
            g_opt["lr"] = 1.5e-4
        return learner_pool

    torch.cuda.reset_peak_memory_stats(device)
    layers = tuple(m for m in m_base.modules() if getattr(m, "bf16", False) and hasattr(m, "weight"))

    def run_tp(kind):
        if kind == "ref":
            return [target_pass(m_base, b) for b in micros]
        if kind == "fast_bf16cache":
            with bf16_weight_cache(layers):
                return [fast_target_pass(m_base, b) for b in micros]
        if kind == "hip_512_uncached":
            with bf16_weight_cache(layers):
                return [_hip_tp(m_base, b, None) for b in micros]
        if kind == "hip_512_cached":
            with bf16_weight_cache(layers):
                return [_hip_tp(m_base, b, warm_dense[512].get(i, b.public.sparse)) for i, b in enumerate(micros)]
        with bf16_weight_cache(layers):
            return [_hip_tp(m_base, b, warm_dense[1024].get(i, b.public.sparse)) for i, b in enumerate(prepaired_1024)]

    report["target_pass_results"] = _paired_bench(
        {
            "ref_512x16": lambda: run_tp("ref"),
            "fast_512x16_bf16cache": lambda: run_tp("fast_bf16cache"),
            "hip_512x16_uncached": lambda: run_tp("hip_512_uncached"),
            "hip_512x16_cached": lambda: run_tp("hip_512_cached"),
            "hip_1024x8_cached": lambda: run_tp("hip_1024_cached"),
        },
        warmup=2,
        rounds=args.rounds,
        sync_fn=sync,
    )
    report["step_results"] = _paired_bench(
        {
            "ref_512x16": lambda l: (l.step(micros), l.end_update()),
            "fast_512x16_cached": lambda l: (
                fast_step(l, micros, dense_cache=warm_dense[512], batch_keys=list(range(16))),
                l.end_update(),
            ),
            "hip_512x16_uncached": lambda l: (_hip_step(l, micros), l.end_update()),
            "hip_512x16_cached": lambda l: (
                _hip_step(l, micros, dense_cache=warm_dense[512], batch_keys=list(range(16))),
                l.end_update(),
            ),
            "hip_1024x8_cached": lambda l: (
                _hip_step(
                    l, prepaired_1024, dense_cache=warm_dense[1024], batch_keys=list(range(8)), logical_micro_rows=512
                ),
                l.end_update(),
            ),
        },
        warmup=2,
        rounds=args.rounds,
        sync_fn=sync,
        setup_fn=setup_step,
    )
    report["vram"] = dict(
        dense_cache_512_mib=round(warm_dense[512].nbytes() / (1024 * 1024), 2),
        dense_cache_1024_mib=round(warm_dense[1024].nbytes() / (1024 * 1024), 2),
        peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / GIB, 3),
        peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / GIB, 3),
    )
    report["headroom_after"] = _headroom()
    return report


def _run_bg_eager(x, b, g, out_bf16):
    x.grad = b.grad = None
    y = torch.nn.functional.gelu(x + b, approximate="none")
    if out_bf16:
        y = y.bfloat16()
        y.backward(g.bfloat16())
    else:
        y.backward(g)


def _run_bg_hip(x, b, g, out_bf16, arch):
    x.grad = b.grad = None
    y = hip_bias_gelu(x, b, out_bf16=out_bf16, arch=arch)
    y.backward(g)


def _run_ln_eager(x, res, lb, gm, bt, gy, gr):
    for p in (x, res, lb, gm, bt):
        p.grad = None
    t = x + res + lb
    y = torch.nn.functional.layer_norm(t, (256,), gm, bt, eps=1e-5)
    (y * gy + t * gr).sum().backward()


def _run_ln_hip(x, res, lb, gm, bt, gy, gr, arch):
    for p in (x, res, lb, gm, bt):
        p.grad = None
    y, r = hip_layernorm_d256(x, gm, bt, residual=res, lin_bias=lb, eps=1e-5, arch=arch)
    (y * gy + r * gr).sum().backward()


@torch.no_grad()
def _hip_tp(model, batch, dense):
    policy, (z, c) = hip_fused_forward(model, batch, dense)
    chosen = policy.logits.log_softmax(1).gather(1, batch.choices[:, None]).squeeze(1)
    v = model.critic.expectation(z)
    continuation = torch.where(batch.public.macro, v, model.critic.expectation(c))
    return torch.stack((chosen, v, continuation), 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile-only", action="store_true", help="Offline compile gfx1201 .hsaco and inspect metadata (zero GPU access)")
    p.add_argument("--arch", default=DEFAULT_ARCH)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--out", type=Path, default=None)
    # Strict exclusive ROCm guards
    p.add_argument("--allow-rocm-offline-window", action="store_true")
    p.add_argument("--confirm-live-paused", action="store_true")
    args = p.parse_args()

    if args.allow_rocm_offline_window:
        res = run_rocm_exclusive(args)
    else:
        res = run_compile_only(args.arch)

    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.out or (DEFAULT_OUT_DIR / f"hip-bench-{res['mode']}.json")
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
