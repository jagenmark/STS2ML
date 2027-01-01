"""CPU-only correctness, adversarial, S16, gradient, AuxController, and resume parity tests.

Strictly CPU-only, 1 thread. Never imports or initializes CUDA/ROCm.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PPO_ROOT = Path(__file__).resolve().parents[2]
if str(PPO_ROOT) not in sys.path:
    sys.path.insert(0, str(PPO_ROOT))

torch.set_num_threads(1)

from schema15 import mix
from schema15.block_transfer import Bounds
from schema15.model import SHAPES
from schema15.overlap_collect import ForestBlock
from schema15.packed_batch import PackedBatch, PublicBatch, collate
from schema15.packed_learner import Learner, ScratchLearner, target_pass
from schema15.packed_model import PackedSchema15Model
from schema15.tests.fixtures import event, fight, macro_states, view

from learner_perf_lab.fast_learner import (
    DenseCache,
    fast_forward,
    fast_policy,
    fast_s16_policy,
    fast_scatter,
    fast_step,
    fast_target_pass,
    merge_packed_batches,
    merge_public_batches,
)
from learner_perf_lab.native_merge import (
    N_LAYOUTS,
    build_extension,
    create_merged_handle,
    load_extension,
    merge_native,
    merge_s16_base_only,
)


def _sample_decisions():
    c = view(fight(), calculate=True)
    c_prac = replace(c, mode=0)
    e = replace(view(event()), event_bias=(0.125, -0.25))
    macros = [view(s) for s in macro_states()]
    return c, c_prac, e, macros


def _make_block(decisions):
    return pickle.loads(pickle.dumps(ForestBlock(decisions), protocol=5))


def _assert_blocks_equal(ref, cand):
    for l in range(6):
        for j in range(4):
            np.testing.assert_array_equal(ref.levels[l][j], cand.levels[l][j])
    for name in (
        "targets", "links", "offsets", "layouts", "flags", "ordinals", "values",
        "tag_ids", "tags", "prior_ids", "priors", "live", "hist", "act", "refs",
        "groups", "order", "routes", "scale", "bias", "lengths", "menus", "macro", "mode",
    ):
        a = getattr(ref, name)
        b = getattr(cand, name)
        assert a.dtype == b.dtype, f"{name} dtype mismatch: {a.dtype} vs {b.dtype}"
        assert a.shape == b.shape, f"{name} shape mismatch: {a.shape} vs {b.shape}"
        np.testing.assert_array_equal(a, b, err_msg=f"Mismatch in {name}")


def _assert_public_equal(ref: PublicBatch, cand: PublicBatch):
    for name in ("offsets", "layout_id", "flags", "ordinals", "values"):
        assert torch.equal(getattr(ref.sparse, name), getattr(cand.sparse, name)), f"sparse.{name}"
    if ref.sparse.rows is not None and cand.sparse.rows is not None:
        assert torch.equal(ref.sparse.rows, cand.sparse.rows), "sparse.rows"
    for name in (
        "tags", "prior", "prior_dst", "prior_index", "live", "history",
        "history_group", "history_scale", "board_order", "actions", "owner",
        "refs", "event_bias", "mode", "macro", "tag_index", "score_source", "non_cls",
    ):
        ra = getattr(ref, name)
        ca = getattr(cand, name)
        if ra is None or ca is None:
            assert ra is None and ca is None, f"{name} None mismatch"
        else:
            assert ra.dtype == ca.dtype, f"{name} dtype"
            assert ra.shape == ca.shape, f"{name} shape"
            assert torch.equal(ra, ca), f"{name} values"
    for sp_name in ("board", "menu", "memory"):
        rs = getattr(ref, sp_name)
        cs = getattr(cand, sp_name)
        assert rs.total == cs.total, f"{sp_name}.total"
        assert torch.equal(rs.offsets, cs.offsets), f"{sp_name}.offsets"
        assert torch.equal(rs.slots, cs.slots), f"{sp_name}.slots"
        assert torch.equal(rs.valid, cs.valid), f"{sp_name}.valid"
    for l in range(6):
        rl, cl = ref.levels[l], cand.levels[l]
        for fname in ("records", "parents", "weights", "target_rows", "target_link", "children"):
            ra = getattr(rl, fname)
            ca = getattr(cl, fname)
            if ra is None or ca is None:
                assert ra is None and ca is None, f"level[{l}].{fname} None"
            else:
                assert torch.equal(ra, ca), f"level[{l}].{fname}"
    for rname in ("action_routes", "routes"):
        for d in (0, 1):
            assert torch.equal(getattr(ref, rname)[d], getattr(cand, rname)[d]), f"{rname}[{d}]"


def _make_sidecars(rng, n, menus, pw=16):
    choices = torch.tensor([int(rng.integers(0, m)) for m in menus], dtype=torch.long)
    private = (
        torch.tensor(rng.integers(1, 168, size=(n, pw)), dtype=torch.long),
        torch.tensor(rng.integers(0, 1152, size=(n, pw)), dtype=torch.long),
    )
    aux = torch.tensor(rng.random((n, 12)), dtype=torch.float32)
    aux[:, ::2] = (aux[:, ::2] > 0.3).float()
    aux[:, 1] = aux[:, 1].round()
    aux[:, [5, 11]] = (aux[:, [5, 11]] * 3).floor()
    beh = torch.tensor(-rng.random(n) - 0.1, dtype=torch.float32)
    adv = torch.tensor(rng.normal(0.0, 1.0, size=n), dtype=torch.float32)
    ret = torch.tensor(rng.normal(0.0, 1.0, size=n), dtype=torch.float32)
    rem = torch.tensor(rng.normal(0.0, 1.0, size=n), dtype=torch.float32)
    start_lp = beh + torch.tensor(rng.normal(0.0, 0.05, size=n), dtype=torch.float32)
    start_lp = start_lp.clamp_max(-1e-4)
    start_v = ret + torch.tensor(rng.normal(0.0, 0.1, size=n), dtype=torch.float32)
    targets = torch.stack((beh, adv, ret, rem, start_lp, start_v), dim=1)
    return choices, private, aux, targets


def test_native_merge_exact_parity_mixed_and_ragged():
    build_extension()
    c, c_prac, e, macros = _sample_decisions()
    b0 = _make_block([c, e, macros[0], c_prac, macros[2]])
    b1 = _make_block([macros[1], macros[3], macros[4]])  # macro-only block (empty history!)
    b2 = _make_block([c, c_prac, c, c])                  # combat-only block
    b3 = _make_block([macros[5], macros[6], macros[7], e, c])
    rng = np.random.default_rng(42)
    total = sum(len(b.macro) for b in (b0, b1, b2, b3))
    for _ in range(4):
        ids = rng.permutation(total)
        ref = mix.merge([b0, b1, b2, b3], ids)
        cand = merge_native([b0, b1, b2, b3], ids)
        _assert_blocks_equal(ref, cand)
        # Verify writable zero-copy output buffers
        assert cand.lengths.flags.writeable and cand.values.flags.writeable
        # Verify fused public_slice + Bounds.check across ragged slices
        bounds = Bounds()
        for start, end in ((0, total), (0, 1), (total - 1, total), (2, 7), (5, 13)):
            pub_ref = bounds.check(ref.public(start, end), f"ref_{start}_{end}")
            pub_cand = cand.public_fast(start, end)
            _assert_public_equal(pub_ref, pub_cand)
            # Also verify flat 256-byte-aligned pack matches byte-for-byte
            flat_buf = bytearray(2 * 1024 * 1024)
            written, pub_flat = cand.public_flat_into(start, end, flat_buf)
            assert written > 0 and written % 256 == 0
            _assert_public_equal(pub_ref, pub_flat)
            # Check trailing alignment padding bytes are strictly zeroed
            flat_buf2 = bytearray([0xAA] * (2 * 1024 * 1024))
            written2, pub_flat2 = cand.public_flat_into(start, end, flat_buf2)
            assert written2 == written
            assert flat_buf2[:written2] == flat_buf[:written2]
            _assert_public_equal(pub_ref, pub_flat2)


def test_native_merge_varying_tag_widths_and_noncontiguous():
    c, c_prac, e, macros = _sample_decisions()
    b0 = _make_block([c, macros[0]])
    b1 = _make_block([e, macros[7]])
    # Artificially widen b0.tags to stress tag right-padding in C++
    b0_wide = deepcopy(b0)
    b0_wide.tags = np.pad(b0.tags, ((0, 0), (0, 5)))
    ids = np.array([3, 1, 0, 2], dtype=np.int64)
    ref = mix.merge([b0_wide, b1], ids)
    cand = merge_native([b0_wide, b1], ids)
    _assert_blocks_equal(ref, cand)
    # Non-contiguous ids array
    ids_nc = np.array([3, 99, 1, 99, 0, 99, 2], dtype=np.int64)[::2]
    assert not ids_nc.flags.c_contiguous
    cand_nc = merge_native([b0_wide, b1], ids_nc)
    _assert_blocks_equal(ref, cand_nc)


def test_native_merge_rejects_adversarial_inputs():
    ext = load_extension()
    c, _, e, macros = _sample_decisions()
    b0 = _make_block([c, e, macros[0]])
    # Duplicate index
    with pytest.raises(ValueError, match="permutation"):
        merge_native([b0], np.array([0, 0, 1], dtype=np.int64))
    # Out of range negative
    with pytest.raises(ValueError, match="permutation"):
        merge_native([b0], np.array([0, -1, 2], dtype=np.int64))
    # Out of range >= total
    with pytest.raises(ValueError, match="permutation"):
        merge_native([b0], np.array([0, 1, 3], dtype=np.int64))
    # Wrong length
    with pytest.raises(ValueError, match="permutation"):
        merge_native([b0], np.array([0, 1], dtype=np.int64))
    # Empty block list
    with pytest.raises(ValueError, match="Empty"):
        ext.merge_blocks((), np.empty(0, dtype=np.int64), False)
    # Invalid Bounds caught inline by public_slice
    merged = merge_native([b0], np.array([0, 1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="bounds"):
        merged.public_fast(2, 1)
    with pytest.raises(ValueError, match="bounds"):
        merged.public_fast(0, 4)
    # Corrupt CSR layout_id must fail inline Bounds check
    bad = deepcopy(merged)
    bad.layouts[0] = N_LAYOUTS + 5
    bad._packed_cache = None
    with pytest.raises(ValueError, match="layout_id"):
        bad.public_fast(0, 3)
    # Corrupt CSR ordinal must fail inline Bounds check
    bad2 = deepcopy(merged)
    if bad2.ordinals.size:
        bad2.ordinals[0] = 40
        bad2._packed_cache = None
        with pytest.raises(ValueError, match="ordinal"):
            bad2.public_fast(0, 3)
    # Tiny flat buffer must fail closed
    with pytest.raises(ValueError, match="capacity"):
        merged.public_flat_into(0, 3, bytearray(128))


def test_native_merge_s16_owner_maps_and_policy_parity():
    c, c_prac, e, macros = _sample_decisions()
    b0 = _make_block([c, e, macros[0], c_prac])
    b1 = _make_block([macros[1], macros[2], c])
    rng = np.random.default_rng(7)
    ids = rng.permutation(len(b0.macro) + len(b1.macro))
    ref_base = mix.merge([b0, b1], ids)
    active = np.concatenate([b0.macro, b1.macro])
    menus = np.concatenate([b0.menus, b1.menus])
    ref_ctx = (np.cumsum(active) - 1)[ids[ref_base.macro]]
    ref_act, _ = mix.expand(menus[active], ref_ctx)

    class _FakeS16:
        def __init__(self, base):
            self.base = base

    cand_base, cand_ctx, cand_act = merge_s16_base_only(
        [_FakeS16(b0), _FakeS16(b1)], [0, 1], ids
    )
    _assert_blocks_equal(ref_base, cand_base)
    np.testing.assert_array_equal(ref_ctx, cand_ctx)
    np.testing.assert_array_equal(ref_act, cand_act)

    # S16 fast policy parity check (non-zero adapter weights!)
    from schema16 import model as s16_model

    # Use schema16.model.PackedModel with synthetic Side on macro rows
    pub = ref_base.public(0, len(ref_base.macro))
    n_mac = int(pub.routes[1].numel())
    n_mac_act = int(pub.action_routes[1].numel())
    m_s16 = s16_model.PackedModel(SHAPES[0])
    with torch.no_grad():
        torch.manual_seed(123)
        m_s16.actor.s16.context.normal_(0, 0.05)
        m_s16.actor.s16.action.normal_(0, 0.05)
    side = s16_model.Side(
        torch.randn(n_mac, m_s16.actor.s16.context.size(1)),
        torch.randn(n_mac_act, m_s16.actor.s16.action.size(0)),
        torch.repeat_interleave(
            torch.arange(n_mac, dtype=torch.long),
            pub.menu.offsets.diff()[pub.routes[1]],
        ),
    )
    s16_pub = s16_model.PublicBatch(**vars(pub), side=side)
    with torch.no_grad():
        p_ref = s16_model.packed_policy(m_s16.actor, s16_pub)
        p_fast = fast_s16_policy(m_s16.actor, s16_pub)
        p_split = fast_s16_policy(m_s16.actor, s16_pub, split_query=True)
    torch.testing.assert_close(p_ref.logits, p_fast.logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(p_ref.context, p_fast.context, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(p_ref.logits, p_split.logits, atol=2e-6, rtol=1e-5)


def test_fast_scatter_fuse_query_and_dense_cache_parity():
    torch.manual_seed(11)
    c, c_prac, e, macros = _sample_decisions()
    rows = [c, e, macros[0], c_prac, macros[1], macros[5]]
    block = _make_block(rows)
    pub = block.public(0, len(rows))
    model = PackedSchema15Model(SHAPES[0])
    # Exact scatter parity
    d_ref = pub.sparse.scatter()
    d_fast = fast_scatter(pub.sparse)
    assert torch.equal(d_ref, d_fast)
    # DenseCache hit/miss & byte accounting
    cache = DenseCache()
    d1 = cache.get(0, pub.sparse)
    d2 = cache.get(0, pub.sparse)
    assert d1 is d2 and cache.misses == 1 and cache.hits == 1
    assert cache.nbytes() == d_ref.numel() * 4
    # Forward parity (mixed, combat-only, macro-only)
    for start, end in ((0, 6), (0, 1), (2, 3), (1, 3)):
        sl = block.public(start, end)
        with torch.no_grad():
            p_ref = model.policy(sl)
            p_fast = fast_policy(model.actor, sl, split_query=False)
            p_split = fast_policy(model.actor, sl, split_query=True)
        assert torch.equal(sl.legal, p_fast.logits.isfinite())
        torch.testing.assert_close(p_ref.logits, p_fast.logits, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(p_ref.context, p_fast.context, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(p_ref.features, p_fast.features, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(p_ref.logits, p_split.logits, atol=2e-6, rtol=1e-5)
        assert p_fast.logits[~sl.legal].isneginf().all()


def test_paired_microbatches_preserve_masks_targets_gradients_and_aux_clock():
    """Verify pairing 2x and 4x microbatches matches 1x step EXACTLY:
    - logits, value, continuation, target_pass
    - gradients on EVERY parameter (including embedding, final_norm, critic, aux_heads)
    - AuxController microbatches counter, _offset, _probes count, _sampled_rows, next weights
    - ragged private widths & mixed/single-domain batches
    - strict public/private storage separation
    """
    torch.manual_seed(99)
    rng = np.random.default_rng(99)
    c, c_prac, e, macros = _sample_decisions()
    b_mixed = _make_block([c, e, macros[0], c_prac])
    b_combat = _make_block([c, c_prac, c, c])
    b_macro = _make_block([macros[1], macros[2], macros[3], macros[4]])
    b_ragged = _make_block([e, macros[5], macros[6], macros[7]])

    # Build 4 microbatches with DIFFERENT private widths & domain mixes
    raw_batches = []
    for blk, pw in ((b_mixed, 6), (b_combat, 14), (b_macro, 3), (b_ragged, 10)):
        pub = blk.public(0, len(blk.macro))
        n = len(blk.macro)
        ch, priv, aux, tgt = _make_sidecars(rng, n, blk.menus.tolist(), pw=pw)
        raw_batches.append(PackedBatch(pub, ch, priv, aux, tgt))

    # Also test target_pass equivalence on merged pair
    m_base = PackedSchema15Model(SHAPES[0])
    with torch.no_grad():
        tp_ref = torch.cat([target_pass(m_base, b) for b in raw_batches])
        merged_all, _ = merge_packed_batches(raw_batches)
        tp_fast = fast_target_pass(m_base, merged_all)
    torch.testing.assert_close(tp_ref, tp_fast, atol=2e-6, rtol=1e-5)

    # Verify strict public/private separation in merged_all
    pub_ptrs = {merged_all.public.sparse.values.untyped_storage().data_ptr(),
                merged_all.public.tags.untyped_storage().data_ptr(),
                merged_all.public.owner.untyped_storage().data_ptr()}
    priv_ptrs = {merged_all.private[0].untyped_storage().data_ptr(),
                 merged_all.private[1].untyped_storage().data_ptr(),
                 merged_all.aux.untyped_storage().data_ptr(),
                 merged_all.targets.untyped_storage().data_ptr(),
                 merged_all.choices.untyped_storage().data_ptr()}
    assert pub_ptrs.isdisjoint(priv_ptrs)

    # Verify full Learner.step() parity for pair_size=1, pair_size=2, pair_size=4
    def run_variant(pair_size, use_fast, use_cache=False):
        m = deepcopy(m_base)
        learner = ScratchLearner(m, seed=17, effective_rows=4096, practice_lanes=6)
        # Force AuxController._offset to hit index 1 (inside first merged pair!) AND index 3
        learner.begin_update()
        learner.controller.control._offset = 1
        if use_fast and pair_size == "prepacked":
            paired = [merge_packed_batches(raw_batches[i:i+2])[0] for i in (0, 2)]
            norm = fast_step(learner, paired, logical_micro_rows=4)
            assert len(learner.losses) == 4
        elif use_fast:
            cache = DenseCache() if use_cache else None
            keys = list(range(len(raw_batches))) if use_cache else None
            norm = fast_step(learner, raw_batches, pair_size=pair_size, dense_cache=cache, batch_keys=keys)
        else:
            norm = learner.step(raw_batches)
        grads = {k: (None if p.grad is None else p.grad.clone()) for k, p in m.named_parameters()}
        metrics = learner.metrics()
        aux_state = learner.end_update()
        ctrl_sd = learner.controller.state_dict()
        weights = {k: v.clone() for k, v in m.state_dict().items()}
        return norm, grads, metrics, aux_state, ctrl_sd, weights

    ref_norm, ref_g, ref_m, ref_aux, ref_ctrl, ref_w = run_variant(1, False)
    for pair_size, use_cache in ((1, True), (2, False), (2, True), (4, False), ("prepacked", False)):
        c_norm, c_g, c_m, c_aux, c_ctrl, c_w = run_variant(pair_size, True, use_cache=use_cache)
        # Exact AuxController clock & probe accounting (resume compatibility!)
        assert c_aux["aux_microbatches"] == ref_aux["aux_microbatches"] == 4
        assert c_aux["aux_grad_samples"] == ref_aux["aux_grad_samples"] == 1
        assert c_aux["aux_grad_rows"] == ref_aux["aux_grad_rows"] == 4
        assert c_ctrl["completed"] == ref_ctrl["completed"]
        assert c_ctrl["controller"]["microbatches"] == ref_ctrl["controller"]["microbatches"]
        assert c_ctrl["controller"]["weights"] == ref_ctrl["controller"]["weights"]
        # Exact gradient parity on every parameter
        for name in ref_g:
            if ref_g[name] is None:
                assert c_g[name] is None, f"pair={pair_size} {name} unexpectedly got grad"
            else:
                assert c_g[name] is not None, f"pair={pair_size} {name} missing grad"
                torch.testing.assert_close(
                    c_g[name], ref_g[name], atol=2e-6, rtol=2e-5,
                    msg=f"pair={pair_size} grad mismatch on {name}",
                )
        # Exact loss / KL / clip diagnostics & post-step weights
        assert c_m["loss"] == pytest.approx(ref_m["loss"], abs=2e-6)
        assert c_m["approximate_kl"] == pytest.approx(ref_m["approximate_kl"], abs=2e-6)
        assert c_m["combat_value_drift"] == pytest.approx(ref_m["combat_value_drift"], abs=2e-6)
        assert c_m["macro_value_drift"] == pytest.approx(ref_m["macro_value_drift"], abs=2e-6)
        torch.testing.assert_close(c_norm, ref_norm, atol=2e-6, rtol=2e-5)
        for name in ref_w:
            torch.testing.assert_close(c_w[name], ref_w[name], atol=5e-6, rtol=5e-5)


def test_combine_chunked_crosses_block32_boundary_identically():
    """Ensure a merged batch straddling _BLOCK=32 rotates _offset identically to micro=1."""
    torch.manual_seed(7)
    m1 = PackedSchema15Model(SHAPES[0])
    m2 = deepcopy(m1)
    l1 = Learner(m1, seed=23)
    l2 = Learner(m2, seed=23)
    l1.begin_update()
    l2.begin_update()
    # Advance both to microbatch 30 (2 away from _BLOCK=32 boundary!)
    l1.controller.control.microbatches = 30
    l2.controller.control.microbatches = 30
    l1.controller.control._start = 0
    l2.controller.control._start = 0
    l1.controller.control._offset = 31
    l2.controller.control._offset = 31

    x = torch.randn(4, 16, requires_grad=True)
    w = torch.randn(16, requires_grad=True)
    ppo = (x * w).sum(1)
    t1 = (x * (w * 0.5)).sum(1)
    t2 = (x * (w * -0.3)).sum(1)
    t3 = (x * (w * 0.2)).sum(1)

    # Reference: 4 separate calls (microbatches 30, 31, 32, 33)
    outs = []
    for i in range(4):
        outs.append(l1.controller.combine(ppo[i : i + 1], (t1[i : i + 1], t2[i : i + 1], t3[i : i + 1]), (w,)))
    ref_out = torch.cat(outs)

    # Chunked: 1 call covering [30, 31, 32, 33]
    from learner_perf_lab.fast_learner import combine_chunked

    cand_out = combine_chunked(l2.controller, ppo, (t1, t2, t3), (w,), (1, 1, 1, 1))
    torch.testing.assert_close(cand_out, ref_out, atol=1e-7, rtol=1e-6)
    assert l2.controller.control.microbatches == l1.controller.control.microbatches == 34
    assert l2.controller.control._offset == l1.controller.control._offset
    assert l2.controller.control._sampled_rows == l1.controller.control._sampled_rows
    assert len(l2.controller.control._probes) == len(l1.controller.control._probes)
    for p_ref, p_cand in zip(l1.controller.control._probes, l2.controller.control._probes, strict=True):
        torch.testing.assert_close(p_cand, p_ref, atol=1e-7, rtol=1e-6)


def test_merged_handle_contiguous_and_nonadjacent_ranges_parity():
    """Verify persistent MergedState handle matches reference for:
    - contiguous slices (including single-row, mixed, single-domain)
    - non-adjacent & reversed (start, end) pairs (zero-GPU-cat same-group pairing!)
    - flat 256-byte-aligned packing with inline zeroing
    - exact policy logit parity vs merge_public_batches([ref.public(s0, e0), ref.public(s1, e1)])
    """
    torch.manual_seed(31)
    c, c_prac, e, macros = _sample_decisions()
    b0 = _make_block([c, e, macros[0], c_prac, macros[2], c])
    b1 = _make_block([macros[1], c, macros[3], macros[4], c_prac])
    b2 = _make_block([macros[5], macros[6], macros[7], e, c])
    rng = np.random.default_rng(31)
    total = len(b0.macro) + len(b1.macro) + len(b2.macro)
    ids = rng.permutation(total)
    ref = mix.merge([b0, b1, b2], ids)
    handle = create_merged_handle([b0, b1, b2], ids)
    bounds = Bounds()
    model = PackedSchema15Model(SHAPES[0])

    # Contiguous slices
    for start, end in ((0, total), (0, 1), (total - 1, total), (2, 9)):
        pub_ref = bounds.check(ref.public(start, end), f"h_ref_{start}_{end}")
        pub_h = handle.public_slice(start, end)
        _assert_public_equal(pub_ref, pub_h)
        flat = bytearray(2 * 1024 * 1024)
        written, pub_flat = handle.public_flat_into(start, end, flat)
        assert written > 0 and written % 256 == 0
        _assert_public_equal(pub_ref, pub_flat)

    # Non-adjacent & reversed pairs (exact same-group pairing from different positions in merged block!)
    for ranges in (((0, 3), (9, 13)), ((11, 16), (1, 4)), ((0, 2), (5, 7), (12, 15))):
        pub_h = handle.public_ranges(ranges)
        pub_ref = merge_public_batches([ref.public(s, e) for s, e in ranges])
        with torch.no_grad():
            p_h = model.policy(pub_h)
            p_ref = model.policy(pub_ref)
        assert torch.equal(pub_h.legal, pub_ref.legal)
        torch.testing.assert_close(p_h.logits, p_ref.logits, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(p_h.context, p_ref.context, atol=1e-6, rtol=1e-5)
        # Verify flat pack matches too
        flat = bytearray(2 * 1024 * 1024)
        written, pub_flat = handle.public_ranges_flat_into(ranges, flat)
        assert written > 0 and written % 256 == 0
        _assert_public_equal(pub_h, pub_flat)

    # Adversarial checks
    with pytest.raises(ValueError, match="bounds"):
        handle.public_ranges(((0, 2), (3, total + 1)))
    with pytest.raises(ValueError, match="Empty"):
        handle.public_ranges(())
    with pytest.raises(ValueError, match="capacity"):
        handle.public_ranges_flat_into(((0, 3), (9, 13)), bytearray(64))


def test_plan_epoch_pairs_exact_scratch04_coverage():
    """Verify SCRATCH-04 (192 micros, 8192 eff rows, 24 steps, 2 epochs) exact membership."""
    from learner_perf_lab.fast_learner import plan_epoch_pairs

    version = 6145
    size = 192  # 24 micros/group x 8 groups = 98,304 rows
    raw_steps = list(mix.epochs(size, version, effective_rows=8192))
    paired_steps = plan_epoch_pairs(size, version, effective_rows=8192)
    assert len(raw_steps) == len(paired_steps) == 24
    for raw_step, pairs in zip(raw_steps, paired_steps, strict=True):
        assert len(pairs) == 8
        groups_seen = [g for g, _ in pairs]
        assert groups_seen == list(range(8))
        flat_paired = [i for _, (a, b) in pairs for i in (a, b)]
        assert sorted(flat_paired) == sorted(raw_step)
        # Verify each pair belongs to the same group
        for g, (a, b) in pairs:
            assert a // 24 == g and b // 24 == g
    # Verify each epoch covers all 192 micros exactly once
    for ep in (0, 1):
        ep_ids = [i for pairs in paired_steps[ep * 12 : (ep + 1) * 12] for _, ab in pairs for i in ab]
        assert sorted(ep_ids) == list(range(size))


def test_bf16_weight_cache_clears_on_exception():
    from types import SimpleNamespace
    from learner_perf_lab.fast_learner import bf16_weight_cache

    # Exercise the accelerator branch with a CPU-backed conversion stub.
    weight = torch.ones(4, 4)
    dummy = SimpleNamespace(weight=SimpleNamespace(is_cuda=True, detach=weight.detach), _bf16_w=None)
    with pytest.raises(RuntimeError, match="boom"):
        with bf16_weight_cache((dummy,)):
            assert dummy._bf16_w.dtype == torch.bfloat16
            raise RuntimeError("boom")
    assert dummy._bf16_w is None
