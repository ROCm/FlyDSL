# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""gfx950 DUALWAVE_SWP FP8 flash attention."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.experimental import register_allocation as reg
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.runtime.device import get_rocm_arch as get_hip_arch
from kernels.attention.flash_attn_utils import (
    MIN_Q_BLOCKS_XCD_SWIZZLE,
    NUM_XCD_GFX950,
    DualwaveFp8GemmHelper,
    DualwaveFp8KernelContext,
    DualwaveFp8KvGmemToLdsLoader,
    DualwaveFp8KvLdsToVgprLoader,
    DualwaveFp8QLoader,
    DualwaveFp8SoftmaxHelper,
    DualwaveFp8StoreHelper,
    DualwaveSplitKCombineContext,
    DualwaveSplitKCombineHelper,
    _make_dualwave_swp_fp8_traits,
    _s_setprio,
    _stagger_extra_barrier_if_one,
    _stagger_extra_barrier_if_zero,
    _waitcnt_vm_n,
    daz_denormal_attr,
    dualwave_fp8_dma_per_iter,
    dualwave_splitk_workspace_elems,  # noqa: F401
)
from kernels.common.kernels_common import dtype_to_elem_type
from kernels.common.tensor_shim import _run_compiled


def build_flash_attn_dualwave_swp_fp8_module(
    num_heads,
    head_dim,
    head_dim_v=None,
    causal=True,
    dtype_str="bf16",
    num_kv_heads=None,
    waves_per_eu=2,
    daz=True,
    dualwave_swp_lazy_rescale=True,
    rescale_threshold=6.0,
    dualwave_swp_setprio=True,
    dualwave_swp_debug_lazy_counts=False,
    dualwave_swp_enable_stagger=True,
    num_kv_splits=1,
    varlen=False,
    cross_seqlen=False,
    block_m=256,
    _xcd_swizzle=False,
    batch_interleave_group=1,
):
    """Build the gfx950 dual-wave fp8 launcher (dense, packed varlen, or split-K)."""
    gpu_arch = get_hip_arch()

    if not gpu_arch.startswith("gfx950"):
        raise RuntimeError(f"flash_attn_dualwave_swp requires gfx950+ (uses ds_read_tr16_b64), got {gpu_arch}")
    if head_dim_v is None:
        head_dim_v = head_dim
    if dtype_str not in ("bf16", "f16", "fp8"):
        raise RuntimeError(f"flash_attn_dualwave_swp supports bf16/f16/fp8 only, got dtype={dtype_str}")

    if num_kv_heads is None:
        num_kv_heads = num_heads
    assert num_heads % num_kv_heads == 0
    NUM_KV_SPLITS = int(num_kv_splits)
    assert NUM_KV_SPLITS >= 1

    # All compile-time tile/layout constants live in the fp8 traits object.
    traits = _make_dualwave_swp_fp8_traits(
        num_heads,
        num_kv_heads,
        head_dim,
        head_dim_v=head_dim_v,
        block_m=block_m,
        causal=causal,
        waves_per_eu=waves_per_eu,
        daz=daz,
        dualwave_swp_lazy_rescale=dualwave_swp_lazy_rescale,
        rescale_threshold=rescale_threshold,
        dualwave_swp_setprio=dualwave_swp_setprio,
        dualwave_swp_debug_lazy_counts=dualwave_swp_debug_lazy_counts,
        dualwave_swp_enable_stagger=dualwave_swp_enable_stagger,
        num_kv_splits=num_kv_splits,
        varlen=varlen,
        cross_seqlen=cross_seqlen,
        xcd_swizzle=_xcd_swizzle,
        batch_interleave_group=batch_interleave_group,
    )
    # Builder-level aliases used by SharedStorage and the launch/compile wrappers.
    SPLITK = traits.SPLITK
    BLOCK_M = traits.BLOCK_M
    BLOCK_SIZE = traits.BLOCK_SIZE
    HEAD_DIM = traits.HEAD_DIM
    NUM_HEADS_Q = traits.NUM_HEADS_Q
    BATCH_INTERLEAVE_GROUP = traits.BATCH_INTERLEAVE_GROUP
    CAUSAL_PAIR = traits.CAUSAL_PAIR
    DEFAULT_STRIDE_Q_N = traits.DEFAULT_STRIDE_Q_N
    DEFAULT_STRIDE_O_N = traits.DEFAULT_STRIDE_O_N
    DEFAULT_STRIDE_KV_N = traits.DEFAULT_STRIDE_KV_N
    _dualwave_swp_fp8_cache_tag = traits.cache_tag
    _lds_elem_dtype = dtype_to_elem_type(traits.DTYPE_STR)

    # fx.Array rejects a length of 0.
    _q_lds_elems = BLOCK_M * HEAD_DIM if (traits.QLDS and not traits.Q_REUSE_KV_LDS) else 16

    @fx.struct
    class SharedStorage:
        kv: fx.Array[_lds_elem_dtype, traits.LDS_KV_TOTAL_SIZE, 16]
        vt: fx.Array[fx.BFloat16, traits.VT_BF16_TOTAL, 16]
        q: fx.Array[_lds_elem_dtype, _q_lds_elems, 16]

    # BN128: two BLOCK_N=64 KV tiles per iteration, one merged softmax correction.
    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def flash_attn_dualwave_swp_fp8_bn128_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,  # noqa: E741
        DebugCounts: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        head_dim_runtime: fx.Int32,
    ):
        ctx = DualwaveFp8KernelContext(
            traits,
            Q,
            K,
            V,
            O,
            DebugCounts,
            CuSeqQ,
            CuSeqKv,
            QDescale,
            KDescale,
            VDescale,
            seq_len,
            seq_len_kv,
            stride_q_n,
            stride_kv_n,
            head_dim_runtime,
        )
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_lds(SharedStorage)
        ctx.init_thread_mapping()
        if const_expr(traits.CAUSAL and not CAUSAL_PAIR):
            ctx.init_causal_lpt_order()
        ctx.init_sequence_lengths()
        ctx.init_descriptors()
        ctx.init_atoms_and_lds_ptrs()
        ctx.init_dma_thread_offsets()
        ctx.init_descale()
        ctx.init_tile_bounds()
        ctx.init_workspace_io()

        BN = traits.BLOCK_N
        D_CHUNKS = traits.D_CHUNKS
        NPF = const_expr(traits.NUM_PREFETCH_K)
        NPF_I = const_expr(fx.Index(NPF))

        AGPR_Q = const_expr(traits.BLOCK_M == 256)
        USE_NPF4 = const_expr(NPF == 4 and not SPLITK and not traits.VARLEN)
        DMA_PER_ITER = const_expr(dualwave_fp8_dma_per_iter(traits))

        def _pp_prio(v):
            if const_expr(traits.DUALWAVE_SWP_SETPRIO):
                _s_setprio(v)

        def _phase_bar():
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def _iter_end_bar():
            _waitcnt_vm_n(DMA_PER_ITER)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def _ring_wrap(x):
            if const_expr(NPF == 8):
                return x & fx.Index(7)
            return (x >= NPF_I).select(x - NPF_I, x)

        def _run_q_block():
            q_loader = DualwaveFp8QLoader(ctx)
            gemm_helper = DualwaveFp8GemmHelper(ctx)
            softmax_helper = DualwaveFp8SoftmaxHelper(ctx)
            kv_gmem_to_lds = DualwaveFp8KvGmemToLdsLoader(ctx)
            kv_lds_to_regs = DualwaveFp8KvLdsToVgprLoader(ctx)
            output_store = DualwaveFp8StoreHelper(ctx)
            t0 = ctx.split_t0
            t_end = ctx.split_t_end

            def _softmax_part(v_s, l_row, m_new):
                v_s = softmax_helper.sub_m(v_s, m_new)
                v_p = softmax_helper.exp2(v_s, 0, 16)
                v_p = softmax_helper.exp2(v_p, 16, 16)
                l_row = softmax_helper.reduce_sum_local(l_row, v_p)
                v_p = gemm_helper.cast_p_fp8_direct(v_p)
                return v_p, l_row

            def _pv_part(v_p, v_v, v_o):
                v_o = gemm_helper.pv(v_p, v_v, v_o)
                return softmax_helper.anchor_v_o(v_o)

            def _mask_sub(v_s, tile_idx):
                if const_expr(traits.CAUSAL):
                    return v_s
                return softmax_helper.seq_pad_mask_if_needed(v_s, tile_idx)

            def _mask_pair(v_s_a, v_s_b, j):
                if const_expr(traits.CAUSAL):
                    return softmax_helper.causal_mask_pair_if_needed(v_s_a, v_s_b, j)
                return v_s_a, v_s_b

            def _correct_o(v_o, m_row, l_row, m_tile):
                if const_expr(traits.DUALWAVE_SWP_LAZY_RESCALE):
                    return softmax_helper.lazy_correct_o(v_o, m_row, l_row, m_tile)
                m_new, corr = softmax_helper.rescale_from_tile_max(m_row, m_tile)
                softmax_helper.scale_o(v_o, corr)
                return v_o, m_new, softmax_helper.apply_l_rescale(l_row, corr)

            def _merge_tile_max(v_s_a, v_s_b):
                m_tile = softmax_helper.reduce_max_pair(v_s_a, v_s_b)
                if const_expr(traits.CAUSAL):
                    m_tile = softmax_helper.floor_masked_max(m_tile)
                return m_tile

            def _load_q_regs():
                ctx.init_q_row()
                qw = gemm_helper.load_q_wide()
                if const_expr(AGPR_Q):
                    qw = [reg.rocdl.AGPR32[ws * 8 : (ws + 1) * 8](qw[ws]) for ws in range_constexpr(len(qw))]
                return ctx.q_row, qw

            if const_expr(not traits.QLDS):
                q_row, q_wide = _load_q_regs()
                kv_gmem_to_lds.load_k(t0 * BN, t0 % fx.Index(NPF))
            elif const_expr(traits.Q_REUSE_KV_LDS):
                # Stage Q into kv[0..32KB], load to VGPRs, then barrier before K/V DMAs reuse kv.
                q_loader.stage_q_to_lds()
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                q_row, q_wide = _load_q_regs()
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                kv_gmem_to_lds.load_k(t0 * BN, t0 % fx.Index(NPF))
            else:
                q_row, q_wide = None, None
                kv_gmem_to_lds.load_k(t0 * BN, t0 % fx.Index(NPF))
                q_loader.stage_q_to_lds()
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                q_row, q_wide = _load_q_regs()

            if const_expr(USE_NPF4):
                # NPF=4 double-buffered pair schedule (64.5 KB LDS -> 2 WGs/CU for BLOCK_M=128).
                # Prologue waits only for pair (0, 1) and launches pair (2, 3) asynchronously.
                kv_gmem_to_lds.load_k((t0 + 1) * BN, (t0 + 1) & fx.Index(3))
                kv_gmem_to_lds.load_v(t0 * BN, t0 & fx.Index(3))
                kv_gmem_to_lds.load_v((t0 + 1) * BN, (t0 + 1) & fx.Index(3))
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)
                kv_gmem_to_lds.load_k((t0 + 2) * BN, (t0 + 2) & fx.Index(3))
                kv_gmem_to_lds.load_k((t0 + 3) * BN, (t0 + 3) & fx.Index(3))
                kv_gmem_to_lds.load_v((t0 + 2) * BN, (t0 + 2) & fx.Index(3))
                kv_gmem_to_lds.load_v((t0 + 3) * BN, (t0 + 3) & fx.Index(3))
            else:
                kv_gmem_to_lds.load_k((t0 + 1) * BN, (t0 + 1) % fx.Index(NPF))
                kv_gmem_to_lds.load_v(t0 * BN, t0 % fx.Index(NPF))
                kv_gmem_to_lds.load_v((t0 + 1) * BN, (t0 + 1) % fx.Index(NPF))
                kv_gmem_to_lds.load_k((t0 + 2) * BN, (t0 + 2) % fx.Index(NPF))
                kv_gmem_to_lds.load_k((t0 + 3) * BN, (t0 + 3) % fx.Index(NPF))
                kv_gmem_to_lds.load_v((t0 + 2) * BN, (t0 + 2) % fx.Index(NPF))
                kv_gmem_to_lds.load_v((t0 + 3) * BN, (t0 + 3) % fx.Index(NPF))
                if const_expr(traits.QLDS):
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                else:
                    _waitcnt_vm_n(DMA_PER_ITER)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            m_row = ctx.c_neg_inf
            l_row = ctx.c_zero_f
            v_o = [ctx.c_zero_v16f32 for _ in range_constexpr(D_CHUNKS)]

            if const_expr(USE_NPF4):

                def _run_npf4_iter(j, loop_args, do_causal_mask):
                    m_row = loop_args[0]
                    l_row = loop_args[1]
                    v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]
                    a_buf = loop_args[2 + D_CHUNKS]
                    b_buf = (a_buf + fx.Index(1)) & fx.Index(3)
                    nn_a_buf = (a_buf + fx.Index(2)) & fx.Index(3)

                    v_k_a = kv_lds_to_regs.load_k(a_buf)
                    v_k_b = kv_lds_to_regs.load_k(b_buf)
                    v_s_a = gemm_helper.qk(v_k_a, q_wide)
                    v_s_b = gemm_helper.qk(v_k_b, q_wide)
                    v_v_a = kv_lds_to_regs.load_v(a_buf)
                    v_v_b = kv_lds_to_regs.load_v(b_buf)

                    v_s_a = _mask_sub(v_s_a, j)
                    v_s_b = _mask_sub(v_s_b, j + fx.Index(1))
                    if const_expr(do_causal_mask):
                        v_s_a, v_s_b = _mask_pair(v_s_a, v_s_b, j)
                    m_tile = _merge_tile_max(v_s_a, v_s_b)
                    v_o, m_new, l_row = _correct_o(v_o, m_row, l_row, m_tile)
                    v_o = softmax_helper.anchor_v_o(v_o)

                    # Wait for LDS reads of a_buf/b_buf before overwriting them with (j+4, j+5) DMAs.
                    v_s_a = softmax_helper.sub_m(v_s_a, m_new)
                    v_p_a_f32 = softmax_helper.exp2(v_s_a, 0, 16)
                    v_p_a_f32 = softmax_helper.exp2(v_p_a_f32, 16, 16)
                    v_p_a = gemm_helper.cast_p_fp8_direct(v_p_a_f32)
                    fx.rocdl.s_waitcnt(traits.LGKMCNT_0_ONLY)
                    _phase_bar()

                    kv_gmem_to_lds.load_k((j + fx.Index(4)) * BN, a_buf)
                    kv_gmem_to_lds.load_k((j + fx.Index(5)) * BN, b_buf)
                    kv_gmem_to_lds.load_v((j + fx.Index(4)) * BN, a_buf)
                    kv_gmem_to_lds.load_v((j + fx.Index(5)) * BN, b_buf)

                    v_o = _pv_part(v_p_a, v_v_a, v_o)
                    l_row = softmax_helper.reduce_sum_local(l_row, v_p_a_f32)

                    v_s_b = softmax_helper.sub_m(v_s_b, m_new)
                    v_p_b_f32 = softmax_helper.exp2(v_s_b, 0, 16)
                    v_p_b_f32 = softmax_helper.exp2(v_p_b_f32, 16, 16)
                    v_p_b = gemm_helper.cast_p_fp8_direct(v_p_b_f32)
                    v_o = _pv_part(v_p_b, v_v_b, v_o)
                    l_row = softmax_helper.reduce_sum_local(l_row, v_p_b_f32)
                    m_row = m_new

                    _iter_end_bar()
                    return [m_row, l_row] + v_o + [nn_a_buf]

                init_args = [m_row, l_row] + v_o + [t0 & fx.Index(3)]
                loop_results = init_args
                if const_expr(traits.CAUSAL):
                    raw_unmasked_i32 = fx.Int32(ctx.q_start) + ctx.delta_i32
                    pos_unmasked_i32 = (raw_unmasked_i32 > fx.Int32(0)).select(raw_unmasked_i32, fx.Int32(0))
                    unmasked_end = (fx.Index(pos_unmasked_i32) // fx.Index(2 * BN)) * fx.Index(2)
                    unmasked_end = (unmasked_end < fx.Index(t0)).select(fx.Index(t0), unmasked_end)
                    unmasked_end = (unmasked_end > t_end).select(t_end, unmasked_end)
                    for j, loop_args in range(fx.Index(t0), unmasked_end, fx.Index(2), init=init_args):
                        loop_results = yield _run_npf4_iter(j, loop_args, False)
                    tail_init = loop_results
                    for j, loop_args in range(unmasked_end, t_end, fx.Index(2), init=tail_init):
                        loop_results = yield _run_npf4_iter(j, loop_args, True)
                else:
                    for j, loop_args in range(fx.Index(t0), t_end, fx.Index(2), init=init_args):
                        loop_results = yield _run_npf4_iter(j, loop_args, False)
                m_row = loop_results[0]
                l_row = softmax_helper.finalize_l_row(loop_results[1])
                v_o = [loop_results[2 + i] for i in range_constexpr(D_CHUNKS)]
                _waitcnt_vm_n(0)
            else:
                _stagger_extra_barrier_if_one(ctx.stagger_i32)
                _pp_prio(1)

                init_args = [m_row, l_row] + v_o + [t0 % fx.Index(NPF)]

                def _run_iter(j, loop_args, do_causal_mask, skip_max=False, initialize=False):
                    m_row = loop_args[0]
                    l_row = loop_args[1]
                    v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]

                    a_buf = loop_args[2 + D_CHUNKS]
                    b_buf = _ring_wrap(a_buf + fx.Index(1))
                    nn_a_buf = _ring_wrap(a_buf + fx.Index(2))
                    f_a_buf = _ring_wrap(a_buf + fx.Index(4))
                    f_b_buf = _ring_wrap(a_buf + fx.Index(5))

                    v_k_a = kv_lds_to_regs.load_k(a_buf)
                    v_k_b = kv_lds_to_regs.load_k(b_buf)
                    v_s_a = gemm_helper.qk(v_k_a, q_wide)
                    v_s_b = gemm_helper.qk(v_k_b, q_wide)
                    v_v_a = kv_lds_to_regs.load_v(a_buf)

                    kv_gmem_to_lds.load_k((j + fx.Index(4)) * BN, f_a_buf)
                    kv_gmem_to_lds.load_k((j + fx.Index(5)) * BN, f_b_buf)
                    kv_gmem_to_lds.load_v((j + fx.Index(4)) * BN, f_a_buf)
                    kv_gmem_to_lds.load_v((j + fx.Index(5)) * BN, f_b_buf)

                    _phase_bar()
                    _pp_prio(0)
                    v_s_a = _mask_sub(v_s_a, j)
                    v_s_b = _mask_sub(v_s_b, j + fx.Index(1))
                    if const_expr(do_causal_mask):
                        v_s_a, v_s_b = _mask_pair(v_s_a, v_s_b, j)
                    if const_expr(initialize):
                        # Zero O/l need no rescaling; avoid folding -inf through fast math.
                        with fx.fastmath(None):
                            m_new = _merge_tile_max(v_s_a, v_s_b)
                    elif const_expr(skip_max):
                        m_new = m_row
                    else:
                        m_tile = _merge_tile_max(v_s_a, v_s_b)
                        v_o, m_new, l_row = _correct_o(v_o, m_row, l_row, m_tile)
                        v_o = softmax_helper.anchor_v_o(v_o)
                    v_p_a, l_row = _softmax_part(v_s_a, l_row, m_new)
                    _phase_bar()
                    _pp_prio(1)
                    v_v_b = kv_lds_to_regs.load_v(b_buf)
                    v_o = _pv_part(v_p_a, v_v_a, v_o)
                    _waitcnt_vm_n(DMA_PER_ITER)
                    _phase_bar()
                    _pp_prio(0)
                    v_p_b, l_row = _softmax_part(v_s_b, l_row, m_new)
                    m_row = m_new
                    _iter_end_bar()
                    _pp_prio(1)
                    v_o = _pv_part(v_p_b, v_v_b, v_o)

                    return [m_row, l_row] + v_o + [nn_a_buf]

                USE_BMAX = const_expr(
                    traits.HEAD_DIM == 128 and traits.DUALWAVE_SWP_LAZY_RESCALE and not SPLITK and not traits.VARLEN
                )
                loop_results = init_args
                if const_expr(USE_BMAX):
                    # E4M3FN finite keys satisfy |K_i| <= 448; 1.01 * 448 * sum(|Q_i|) bounds every
                    # FP32 dot product (IEEE-754 summation error <= 128 * 2^-24 < 1e-5 << 0.01).
                    max_key = fx.full(8, 0x7E7E7E7E, fx.Int32)
                    bound_tile = ctx.c_zero_v16f32
                    for ws in range_constexpr(2):
                        abs_q = fx.Vector(q_wide[ws]) & fx.Int32(0x7F7F7F7F)
                        bound_tile = gemm_helper._mfma_acc_fp8_wide(max_key, abs_q, bound_tile)
                    with fx.fastmath(None):
                        upper_bound = fx.Float32(
                            softmax_helper.anchor_scalar_f32(fx.Vector(bound_tile)[0] * fx.Float32(1.01))
                        )
                    t0_i = fx.Index(t0)
                    first_end = ((t0_i + fx.Index(2)) < t_end).select(t0_i + fx.Index(2), t_end)
                    for j, loop_args in range(t0_i, first_end, fx.Index(2), init=init_args):
                        loop_results = yield _run_iter(j, loop_args, True, initialize=True)
                    with fx.fastmath(None):
                        safe = (
                            (upper_bound - fx.Float32(loop_results[0])) * ctx.c_logit_scale <= ctx.c_rescale_thr_f
                        ) & (ctx.c_logit_scale > 0)
                    unsafe = safe == fx.Boolean(False)
                    sealed = fx.Int64(rocdl.ballot(T.i64, _raw(unsafe))) == 0
                    fast_end = sealed.select(t_end, first_end)
                    slow_start = sealed.select(t_end, first_end)
                    if const_expr(traits.CAUSAL):
                        raw_unmasked_i32 = fx.Int32(ctx.q_start) + ctx.delta_i32
                        pos_unmasked_i32 = (raw_unmasked_i32 > fx.Int32(0)).select(raw_unmasked_i32, fx.Int32(0))
                        unmasked_cap = (fx.Index(pos_unmasked_i32) // fx.Index(2 * BN)) * fx.Index(2)
                        fast_unmasked = (unmasked_cap < first_end).select(first_end, unmasked_cap)
                        fast_unmasked = (fast_unmasked > fast_end).select(fast_end, fast_unmasked)
                        f0_init = loop_results
                        for j, loop_args in range(first_end, fast_unmasked, fx.Index(2), init=f0_init):
                            loop_results = yield _run_iter(j, loop_args, False, skip_max=True)
                        f1_init = loop_results
                        for j, loop_args in range(fast_unmasked, fast_end, fx.Index(2), init=f1_init):
                            loop_results = yield _run_iter(j, loop_args, True, skip_max=True)
                        s0_init = loop_results
                        slow_unmasked = (unmasked_cap < slow_start).select(slow_start, unmasked_cap)
                        slow_unmasked = (slow_unmasked > t_end).select(t_end, slow_unmasked)
                        for j, loop_args in range(slow_start, slow_unmasked, fx.Index(2), init=s0_init):
                            loop_results = yield _run_iter(j, loop_args, False, skip_max=False)
                        s1_init = loop_results
                        for j, loop_args in range(slow_unmasked, t_end, fx.Index(2), init=s1_init):
                            loop_results = yield _run_iter(j, loop_args, True, skip_max=False)
                    else:
                        f0_init = loop_results
                        for j, loop_args in range(first_end, fast_end, fx.Index(2), init=f0_init):
                            loop_results = yield _run_iter(j, loop_args, True, skip_max=True)
                        s0_init = loop_results
                        for j, loop_args in range(slow_start, t_end, fx.Index(2), init=s0_init):
                            loop_results = yield _run_iter(j, loop_args, True, skip_max=False)
                elif const_expr(traits.CAUSAL and not SPLITK and not traits.VARLEN):
                    raw_unmasked_i32 = fx.Int32(ctx.q_start) + ctx.delta_i32
                    pos_unmasked_i32 = (raw_unmasked_i32 > fx.Int32(0)).select(raw_unmasked_i32, fx.Int32(0))
                    unmasked_end = (fx.Index(pos_unmasked_i32) // fx.Index(2 * BN)) * fx.Index(2)
                    unmasked_end = (unmasked_end < fx.Index(t0)).select(fx.Index(t0), unmasked_end)
                    unmasked_end = (unmasked_end > t_end).select(t_end, unmasked_end)
                    for j, loop_args in range(fx.Index(t0), unmasked_end, fx.Index(2), init=init_args):
                        loop_results = yield _run_iter(j, loop_args, False)
                    tail_init = loop_results
                    for j, loop_args in range(unmasked_end, t_end, fx.Index(2), init=tail_init):
                        loop_results = yield _run_iter(j, loop_args, True)
                else:
                    for j, loop_args in range(fx.Index(t0), t_end, fx.Index(2), init=init_args):
                        loop_results = yield _run_iter(j, loop_args, True)
                _pp_prio(0)
                if const_expr(CAUSAL_PAIR):
                    _stagger_extra_barrier_if_zero(ctx.stagger_i32)
                    _waitcnt_vm_n(0)
                m_row = loop_results[0]
                l_row = softmax_helper.finalize_l_row(loop_results[1])
                v_o = [loop_results[2 + i] for i in range_constexpr(D_CHUNKS)]

            inv_l_rcp = rocdl.rcp(T.f32, _raw(l_row))
            inv_l = fx.Float32((fx.Float32(l_row) > ctx.c_zero_f).select(inv_l_rcp, ctx.c_zero_f))
            inv_l = inv_l * ctx.vd_fp8
            softmax_helper.scale_o(v_o, inv_l)
            rocdl.s_barrier()
            if const_expr(not SPLITK):
                output_store.store_final_o(v_o, q_row)
            else:
                output_store.store_splitk_partial_o(v_o, m_row, l_row, q_row)
                output_store.store_empty_split()

        if const_expr(CAUSAL_PAIR):
            pair_id = ctx.q_block_idx
            num_q_blocks = (ctx.seq_len_v + BLOCK_M - 1) // BLOCK_M
            q0 = pair_id
            q1 = num_q_blocks - fx.Index(1) - pair_id
            pair_iters = (q0 == q1).select(fx.Index(1), fx.Index(2))

            def _run_pair_step(pair_step):
                ctx.q_block_idx = (fx.Index(pair_step) == fx.Index(0)).select(q0, q1)
                ctx.q_start = ctx.q_block_idx * BLOCK_M
                ctx.q_gmem_elem_offset = (ctx.q_tok_base + ctx.q_start) * ctx.stride_q_n_v + ctx.q_head_idx * HEAD_DIM
                ctx.init_tile_bounds()
                _run_q_block()
                rocdl.s_barrier()

            for pair_step in range(fx.Index(0), pair_iters):
                _run_pair_step(pair_step)
        else:
            _run_q_block()

    # Combine kernel: out = sum_s w_s * O_s / sum_s w_s * l_s, w_s = exp2(m_s - m_max).
    # One wave row of 32 lanes covers a (b, h, s) row, 4 contiguous cols/lane.
    COMBINE_BLOCK = 256
    COMBINE_LANES_PER_ROW = traits.HEAD_DIM_V // 4
    COMBINE_ROWS_PER_BLOCK = COMBINE_BLOCK // COMBINE_LANES_PER_ROW

    @flyc.kernel(known_block_size=[COMBINE_BLOCK, 1, 1])
    def flash_attn_splitk_combine_kernel(
        O: fx.Tensor,  # noqa: E741
        WS: fx.Tensor,
        CuSeqQ: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        stride_o_n: fx.Int32,
    ):
        ctx = DualwaveSplitKCombineContext(traits, O, WS, batch_size, seq_len, stride_o_n, CuSeqQ=CuSeqQ)
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_thread_mapping(COMBINE_ROWS_PER_BLOCK, COMBINE_LANES_PER_ROW)
        ctx.init_workspace()
        ctx.init_descriptors()

        combine = DualwaveSplitKCombineHelper(ctx)
        m_s, l_s = combine.load_ml_rows()
        m_max = combine.reduce_m_max(m_s)
        acc, den = combine.accumulate_splits(m_s, l_s, m_max)
        o_pack = combine.pack_output(acc, den)
        combine.store_output(o_pack)

    @flyc.jit
    def launch_flash_attn_dualwave_swp(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,  # noqa: E741
        DebugCounts: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        head_dim_runtime: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        # Make shape/mode traits visible to the JIT cache key.
        _ = _dualwave_swp_fp8_cache_tag
        bs_idx = fx.Index(batch_size)
        sl_idx = fx.Index(seq_len)
        num_q_blocks = (sl_idx + BLOCK_M - 1) // BLOCK_M
        if const_expr(SPLITK):
            grid_z = bs_idx * NUM_KV_SPLITS
        elif const_expr(BATCH_INTERLEAVE_GROUP > 1):
            grid_z = bs_idx // BATCH_INTERLEAVE_GROUP
        else:
            grid_z = bs_idx

        passthrough_entries = (
            [
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(daz)
            else None
        )
        flash_attn_dualwave_swp_fp8_bn128_kernel(
            Q,
            K,
            V,
            O,
            DebugCounts,
            CuSeqQ,
            CuSeqKv,
            QDescale,
            KDescale,
            VDescale,
            seq_len,
            seq_len_kv,
            stride_q_n,
            stride_kv_n,
            head_dim_runtime,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
                "passthrough": passthrough_entries,
                "llvm.denormal_fpenv": (daz_denormal_attr() if const_expr(daz) else None),
            },
        ).launch(
            grid=(
                ((num_q_blocks + 1) // 2, NUM_HEADS_Q, grid_z)
                if const_expr(CAUSAL_PAIR)
                else (NUM_HEADS_Q * BATCH_INTERLEAVE_GROUP, num_q_blocks, grid_z)
            ),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )
        if const_expr(SPLITK):
            # One batch per y block keeps the combine kernel's O descriptor wave-uniform.
            combine_rows = NUM_HEADS_Q * sl_idx
            combine_blocks = (combine_rows + (COMBINE_ROWS_PER_BLOCK - 1)) // COMBINE_ROWS_PER_BLOCK
            if const_expr(traits.HEAD_DIM_V == HEAD_DIM):
                stride_o_n = stride_q_n
            else:
                stride_o_n = fx.Int32(DEFAULT_STRIDE_O_N)
            flash_attn_splitk_combine_kernel(O, DebugCounts, CuSeqQ, batch_size, seq_len, stride_o_n).launch(
                grid=(combine_blocks, bs_idx, 1),
                block=(COMBINE_BLOCK, 1, 1),
                stream=stream,
            )

    _dualwave_swp_llvm_options = {
        "enable-post-misched": False,
        "lsr-drop-solution": True,
        "disable-machine-sink": True,
    }

    _dualwave_swp_compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": _dualwave_swp_llvm_options,
    }

    def _launch(
        Q,
        K,
        V,
        O,  # noqa: E741
        batch_size,
        seq_len,
        stride_kv_n=None,
        stride_q_n=None,
        head_dim_runtime=None,
        debug_counts=None,
        *,
        seq_len_kv=None,
        workspace=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        stream=None,
    ):
        if stride_kv_n is None:
            stride_kv_n = DEFAULT_STRIDE_KV_N
        if stride_q_n is None:
            stride_q_n = DEFAULT_STRIDE_Q_N
        if head_dim_runtime is None:
            head_dim_runtime = HEAD_DIM
        # seq_len_kv defaults to seq_len (self-attention / equal Q,KV lengths).
        if seq_len_kv is None:
            seq_len_kv = seq_len
        if BATCH_INTERLEAVE_GROUP > 1 and batch_size % BATCH_INTERLEAVE_GROUP:
            raise ValueError(
                f"flash_attn_dualwave_swp fp8: batch_interleave_group={BATCH_INTERLEAVE_GROUP} requires "
                f"batch_size divisible by it, got batch_size={batch_size}"
            )
        if SPLITK:
            if workspace is None:
                raise ValueError("num_kv_splits > 1 requires a fp32 workspace (see dualwave_splitk_workspace_elems)")
            debug_counts = workspace
        if debug_counts is None:
            debug_counts = O
        # Dense launches still pass valid tensors for the (unused) cu_seqlens slots;
        # the kernel only reads them under const_expr(VARLEN). Use O as a placeholder.
        if cu_seqlens_q is None:
            cu_seqlens_q = O
        if cu_seqlens_kv is None:
            cu_seqlens_kv = O
        # Per-tensor fp8 descales (shape-[1] fp32). The kernel only reads them on
        # the fp8 path; bf16/f16 launches pass O as an unused placeholder.
        if q_descale is None:
            q_descale = O
        if k_descale is None:
            k_descale = O
        if v_descale is None:
            v_descale = O
        with CompilationContext.compile_hints(_dualwave_swp_compile_hints):
            return _run_compiled(
                launch_flash_attn_dualwave_swp,
                Q,
                K,
                V,
                O,
                debug_counts,
                cu_seqlens_q,
                cu_seqlens_kv,
                q_descale,
                k_descale,
                v_descale,
                batch_size,
                seq_len,
                seq_len_kv,
                stride_q_n,
                stride_kv_n,
                head_dim_runtime,
                fx.Stream(stream),
            )

    def _compile(
        Q,
        K,
        V,
        O,  # noqa: E741
        batch_size,
        seq_len,
        stride_kv_n=None,
        stride_q_n=None,
        head_dim_runtime=None,
        debug_counts=None,
        *,
        seq_len_kv=None,
        workspace=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        stream=None,
    ):
        if stride_kv_n is None:
            stride_kv_n = DEFAULT_STRIDE_KV_N
        if stride_q_n is None:
            stride_q_n = DEFAULT_STRIDE_Q_N
        if head_dim_runtime is None:
            head_dim_runtime = HEAD_DIM
        if seq_len_kv is None:
            seq_len_kv = seq_len
        if SPLITK:
            if workspace is None:
                raise ValueError("num_kv_splits > 1 requires a fp32 workspace (see dualwave_splitk_workspace_elems)")
            debug_counts = workspace
        if debug_counts is None:
            debug_counts = O
        if cu_seqlens_q is None:
            cu_seqlens_q = O
        if cu_seqlens_kv is None:
            cu_seqlens_kv = O
        if q_descale is None:
            q_descale = O
        if k_descale is None:
            k_descale = O
        if v_descale is None:
            v_descale = O
        with CompilationContext.compile_hints(_dualwave_swp_compile_hints):
            return flyc.compile(
                launch_flash_attn_dualwave_swp,
                Q,
                K,
                V,
                O,
                debug_counts,
                cu_seqlens_q,
                cu_seqlens_kv,
                q_descale,
                k_descale,
                v_descale,
                batch_size,
                seq_len,
                seq_len_kv,
                stride_q_n,
                stride_kv_n,
                head_dim_runtime,
                fx.Stream(stream),
            )

    _launch.compile = _compile

    if (
        not _xcd_swizzle
        and dtype_str == "fp8"
        and not causal
        and not varlen
        and NUM_KV_SPLITS == 1
        and num_heads % NUM_XCD_GFX950 == 0
    ):
        block_m = traits.BLOCK_M
        launch_xcd = build_flash_attn_dualwave_swp_fp8_module(
            num_heads,
            head_dim,
            head_dim_v=head_dim_v,
            causal=causal,
            dtype_str=dtype_str,
            block_m=block_m,
            num_kv_heads=num_kv_heads,
            waves_per_eu=waves_per_eu,
            daz=daz,
            dualwave_swp_lazy_rescale=dualwave_swp_lazy_rescale,
            rescale_threshold=rescale_threshold,
            dualwave_swp_setprio=dualwave_swp_setprio,
            dualwave_swp_debug_lazy_counts=dualwave_swp_debug_lazy_counts,
            dualwave_swp_enable_stagger=dualwave_swp_enable_stagger,
            num_kv_splits=num_kv_splits,
            varlen=varlen,
            cross_seqlen=cross_seqlen,
            batch_interleave_group=batch_interleave_group,
            _xcd_swizzle=True,
        )

        def _pick(seq_len):
            num_q_blocks = (int(seq_len) + block_m - 1) // block_m
            return launch_xcd if num_q_blocks >= MIN_Q_BLOCKS_XCD_SWIZZLE else _launch

        def _dispatch_launch(*args, **kwargs):
            seq_len = args[5] if len(args) > 5 else kwargs["seq_len"]
            return _pick(seq_len)(*args, **kwargs)

        def _dispatch_compile(*args, **kwargs):
            seq_len = args[5] if len(args) > 5 else kwargs["seq_len"]
            return _pick(seq_len).compile(*args, **kwargs)

        _dispatch_launch.compile = _dispatch_compile
        return _dispatch_launch

    return _launch
