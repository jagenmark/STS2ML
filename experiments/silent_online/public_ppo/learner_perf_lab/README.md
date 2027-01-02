# Isolated Learner Performance Lab (`learner_perf_lab`)

Self-contained CPU-verified prototype targeting S15/S16 learner overhead (~24.2–25.7 s toward <20 s / <19 s) without touching `schema15/`, `schema16/`, shared modules, checkpoints, or live training.

> **Status:** CPU correctness and bounded CPU timings verified (`10/10` pytest passing, zero warnings under `-std=c++20 -O3 -Wall -Wextra -Werror`). **All GPU/ROCm timings remain PENDING** until an authorized exclusive window.

## Components

- [native_merge.cpp](native_merge.cpp) + [native_merge.py](native_merge.py): C++20 single-pass replacement for `schema15/mix.py:merge()` (O(N) bitmap permutation check), persistent generation-stamped `NativeMergedHandle` (eliminates per-slice `PyObject_GetBuffer` reparsing and `n_all` realloc/memset), arbitrary non-adjacent `public_ranges()` for zero-GPU-`cat` same-group `1024+` pairing, inline `Bounds.check`, optional 256-byte-aligned `public_ranges_flat_into()` packer (zeroes alignment gaps inline), and S16 base-DAG/owner-map helper reusing S16's existing `public_codec`.
- [fast_learner.py](fast_learner.py): Keeps `PackedSchema15Model` and `packed_learner` untouched as reference. Adds `bf16_weight_cache` for `target_pass` (~4,800 fewer BF16 casts/update on ROCm), `fast_scatter`, opt-in `DenseCache`, `F.embedding_bag(..., padding_idx=0)` fusion in `fast_fuse`, optional `split_query`, `fast_s16_policy`, `merge_packed_batches` (public/private strictly separated, ragged private padded with `0`), `combine_chunked` (exact `WeightController`/`AuxController` `_BLOCK=32` clock and 512-row sub-slice probing), and `plan_epoch_pairs` (exact SCRATCH-04 `mix.epochs()` same-group pairing).
- [bench_learner.py](bench_learner.py): Reproducible 1-thread low-priority CPU benchmark and explicit opt-in guarded offline ROCm benchmark CLI.
- [tests/test_lab.py](tests/test_lab.py): 10 CPU correctness, adversarial/ragged, S16, gradient, `AuxController`, and `plan_epoch_pairs` tests.
- [hip_kernels.hip](hip_kernels.hip): Pure HIP device kernels targeting AMD RX 9070 XT `gfx1201` (RDNA4 wave32, zero NVIDIA deps, zero float atomics, zero VGPR/SGPR spills):
  1. `fused_sparse_scatter_f32`: wave32-per-row CSR scatter with LDS write-once coalesced `float4` stores (presence, clamped `x/scale`, signed `log1p`, 5 flag bits, strict zeros).
  2. `fused_bias_gelu_*` (scalar + `vec4`, FP32/BF16 RNE output, inference skip of `pre_out`, fused BF16-grad backward + deterministic 2-stage `dbias` reduction) targeting encoder `fc1` (`256 -> 768`).
  3. `layernorm_d256_*` (wave32-per-row register-resident `2 x float4`) with plain, `residual + LN`, `residual + lin_bias + LN`, and `LN + GELU` forward/backward + deterministic 2-stage `dgamma`/`dbeta`/`dbias` reduction.
- [hip_ops.py](hip_ops.py): Offline `amdclang++` + `clang-offload-bundler` `gfx1201` `.hsaco` builder (works **without MSVC / Windows Kits**), lazy `ctypes` `amdhip64_7.dll` launcher on caller's device and current HIP stream, fail-closed validation, exact PyTorch fallbacks, and opt-in `hip_fused_fuse` / `hip_fused_encode` / `hip_fused_policy` / `hip_fused_forward`.
- [bench_hip_rocm.py](bench_hip_rocm.py): Safe `--compile-only` offline builder/ISA inspector plus strictly guarded exclusive ROCm correctness, gradient, VRAM, and synchronized timing harness vs original and prior `fast_learner` paths.
- [tests/test_hip_lab.py](tests/test_hip_lab.py): 4 CPU-only tests verifying offline `gfx1201` ELF64 compilation + wave32 + zero spills + exact kernarg ABI, a compiled C++20 CPU oracle mirroring the kernel math/reductions, full policy/backward/mask/boundary parity, fail-closed validation, and unguarded ROCm refusal.

## Verified CPU & Offline `gfx1201` Findings (Safe While Live Training Runs)

- **Workstation toolchain:** `torch 2.14.0+rocm10.1.0` (`hip 7.16.26385`), `amdclang++ 24.0.0git`, `clang-offload-bundler`, `llvm-readobj`, `amdhip64_7.dll` present in `.venv/rocm/Lib/site-packages/_rocm_sdk_core`. **No Visual Studio / MSVC `cl.exe` or Windows Kits installed**, so compiling raw `elf64-amdgpu` `.hsaco` device code objects with `-nogpuinc` and launching via `amdhip64_7.dll` bypasses MSVC cleanly.
- **Offline `gfx1201` build:** `hip_kernels.hip` compiles cleanly with `-std=c++20 -O3 -Wall -Wextra -Werror` to a `59,808`-byte ELF64 `.hsaco` containing all 16 kernels, all `wavefront_size=32`, **0 VGPR/SGPR spills**, **0 scratch bytes**, exact kernarg ABI offsets matching `hip_ops.py`, and forward kernels using 12–32 VGPRs (0 B LDS except `2,048` B in scatter).
- **Incremental value vs `DenseCache` (from saved `s15-phase2a` `4x256x768` timings & realistic-width CSR stats):**
  - `scatter` took `0.206 s` in training (`~0.31 s` including target pass) and fixture 512-row slices average only `338` records / `538` nnz (`50.3%` empty rows). With `DenseCache` skipping 2/3 of scatter calls, fused `hip_scatter` gives a modest incremental gain (`~0.07–0.15 s` estimate) plus removes `DenseCache` VRAM overhead when uncached.
  - Surviving `DenseCache`: encoder `fc1` `bias + gelu + bf16_cast` (`(12k–20k, 768) × 4` blocks) and `9` `residual + bias + layernorm(D=256)` boundaries dominate non-GEMM/non-attention HBM traffic across both `forward` (`4.00 s` in `s15-phase2a`), `targets` (`1.80 s`), and `backward` (`9.78 s`). These are **estimates only** until measured on `gfx1201`; reaching `<19 s` from `~24.2–25.7 s` live will likely also depend on pairing/CPU staging wins from `native_merge` + `bf16_weight_cache` + `DenseCache`.
- **Tests:** `test_hip_lab.py` (`4/4` passed) + `test_lab.py` (`10/10` passed).

```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
.venv/cpu/Scripts/python.exe -m pytest experiments/silent_online/public_ppo/learner_perf_lab/tests/test_lab.py experiments/silent_online/public_ppo/learner_perf_lab/tests/test_hip_lab.py -v
.venv/cpu/Scripts/python.exe experiments/silent_online/public_ppo/learner_perf_lab/bench_learner.py --cpu-only --realistic-width --block-size 256 --n-blocks 12 --slice-size 256 --micro-rows 32 --micro-count 4 --warmup 2 --rounds 5
.venv/cpu/Scripts/python.exe experiments/silent_online/public_ppo/learner_perf_lab/bench_hip_rocm.py --compile-only --out "$env:TEMP\sts2ml-hip-fusion-lab\compile-only-gfx1201.json"
```

## Guarded Offline ROCm Commands (NEVER Run While Live Training Is Active)

Only run during an explicitly authorized exclusive GPU window after confirming the live S15/S16 supervisor has exited cleanly via its `STOP` file and memory headroom passes `>=4 GiB RAM / >=7.5 GiB commit / >=15 GiB disk`:

```powershell
$env:STS2_OFFLINE_ROCM_WINDOW = 'EXCLUSIVE'
.venv/rocm/Scripts/python.exe experiments/silent_online/public_ppo/learner_perf_lab/bench_learner.py `
  --allow-rocm-offline-window `
  --confirm-live-paused `
  --rounds 7 `
  --out "$env:TEMP\sts2ml-learner-perf-lab-493075bc\bench-rocm-exclusive.json"
.venv/rocm/Scripts/python.exe experiments/silent_online/public_ppo/learner_perf_lab/bench_hip_rocm.py `
  --allow-rocm-offline-window `
  --confirm-live-paused `
  --rounds 9 `
  --out "$env:TEMP\sts2ml-hip-fusion-lab\hip-bench-rocm-exclusive.json"
```

*(Note: verify the exact ROCm venv path on the host before launching. Also note that `bench_learner.py` uses synthetic realistic-width boards; follow any promising win with a saved real 98k-row rollout replay and interleaved live A/B before any adoption decision.)*
