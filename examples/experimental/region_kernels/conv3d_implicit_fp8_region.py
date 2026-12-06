# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Implicit-GEMM conv3d (FP8, CDNA4) on the ``fp8_gemm_8wave`` pipeline.

Only the A-operand loader is conv-specific: it computes im2col addresses into the
swizzled half-block LDS layout ``S2RLoader`` reads. B (weight) is a plain KTRSC
``(k, crs)`` matrix, so the GEMM loader is reused, in its region form
``RegionG2SLoader`` of ``loaders.py``.

x: (N, C, D, H, W) fp8 E4M3FN, weight: (K, C, T, R, S) fp8. Returns
(N, K, Do, Ho, Wo) bf16. No scales, no split-K. Requires ``c % 16 == 0``;
N-partial, K-partial and tiny-K shapes are handled via OOB/masked zeros.

Region form of ``compile_conv3d_implicit_fp8`` of ``kernels/conv/conv3d_implicit_fp8.py``: the K pipeline,
from the first load into LDS to the last MFMA, is one ``mode="manual"`` region, so the instruction order is the
order written here; the helpers come from ``kernels/`` unchanged (``loaders.py`` excepted). The host side (the
activation transpose, the weight reorder, the dispatch) is the one of ``kernels/conv/conv3d_implicit_fp8.py``.
"""

import functools
import os

from loaders import RegionG2SLoader, wait_barrier

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec
from kernels.conv.conv3d_implicit_fp8 import (
    BLOCK_K,
    BLOCK_M,
    BLOCK_N,
    BLOCK_THREADS,
    LDS_BLOCK_M,
    LDS_BLOCK_N,
    N_ACCUMS,
    N_LDS_ROUNDS,
    N_LDS_STEPS_A,
    N_LDS_STEPS_B,
    N_TILES_A,
    N_TILES_B,
    N_WAVES,
    WARP_SIZE,
    _global_ptr_from_addr,
    _make_fp8_buffer_tensor_from_addr,
)
from kernels.gemm.fp8_gemm_8wave import TiledMmaDriver
from kernels.gemm.fp8_gemm_utils import (
    S2RLoader,
    compute_global_swizzle,
    make_fp8_buffer_tensor,
    swizzle_128,
)


@functools.lru_cache(maxsize=256)
def compile_conv3d_implicit_fp8(
    n, c, d, h, width, k, kt, kh, kw, st, sh, sw, pt, ph, pw, has_bias=False, wgm=1, lock=False
):
    """``lock`` is the ``lock=`` of the K pipeline's region; every configuration keeps its own section in the lock.

    Off by default: the lock holds the configurations of ``cases.py`` only, and another shape has no section in it.
    """
    WGM = max(1, int(wgm))
    do = (d + 2 * pt - kt) // st + 1
    ho = (h + 2 * ph - kh) // sh + 1
    wo = (width + 2 * pw - kw) // sw + 1
    dhw = do * ho * wo
    hw_o = ho * wo
    npq = n * dhw
    crs = c * kt * kh * kw
    # K-partial: round the k-loop up to whole 128-wide tiles. The tail tile's columns in
    # [crs, crs_pad) are zeroed on A via the im2col mask and on B via a host zero-pad.
    # The 3-stage pipeline needs K_ITERS >= 2, so tiny-K is padded up to 2 tiles.
    crs_pad = max(2 * BLOCK_K, ((crs + BLOCK_K - 1) // BLOCK_K) * BLOCK_K)
    K_ITERS = crs_pad // BLOCK_K

    assert c % 16 == 0, f"FP8 needs C % 16 == 0, got C={c}"
    assert K_ITERS >= 2, f"pipeline needs crs_pad//128 >= 2, got {K_ITERS}"

    BIG_IN = (n * c * d * h * width) > 0x7FFFFFFF
    BIG_OUT = (n * k * do * ho * wo * 2) > 0x7FFFFFFF
    # When n == 1 the 4 accumulator rows a lane owns are contiguous in the output,
    # so one 4xbf16 store replaces four 16-bit stores. dhw % 4 == 0 keeps the
    # wave's row range 4-row-group aligned.
    _vec_store = (n == 1) and (dhw % 4 == 0) and (not BIG_OUT)
    temporal_only_fast = (
        kh == 1
        and kw == 1
        and st == 1
        and sh == 1
        and sw == 1
        and ph == 0
        and pw == 0
        and do == d
        and ho == h
        and wo == width
    )

    # A degenerate axis (size 1, no pad, stride 1, out==in) can never go out of bounds,
    # so skip its in_range check to trim VALU/cndmask pressure in the hot im2col path.
    need_t_check = not (kt == 1 and pt == 0 and st == 1 and do == d)
    need_h_check = not (kh == 1 and ph == 0 and sh == 1 and ho == h)
    need_w_check = not (kw == 1 and pw == 0 and sw == 1 and wo == width)

    grid_m = (npq + BLOCK_M - 1) // BLOCK_M
    grid_n = (k + BLOCK_N - 1) // BLOCK_N  # ceil: N-partial (k%256!=0) needs the tail n-tile

    a_lds_size = LDS_BLOCK_M * BLOCK_K  # 16384
    b_lds_size = LDS_BLOCK_N * BLOCK_K

    elem_ty = fx.Float8E4M3FN

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[elem_ty, a_lds_size, 16]
        A_lds_cur_1: fx.Array[elem_ty, a_lds_size, 16]
        A_lds_next_0: fx.Array[elem_ty, a_lds_size, 16]
        A_lds_next_1: fx.Array[elem_ty, a_lds_size, 16]
        B_lds_cur_0: fx.Array[elem_ty, b_lds_size, 16]
        B_lds_cur_1: fx.Array[elem_ty, b_lds_size, 16]
        B_lds_next_0: fx.Array[elem_ty, b_lds_size, 16]
        B_lds_next_1: fx.Array[elem_ty, b_lds_size, 16]

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def conv3d_implicit_fp8_kernel(y: fx.Tensor, x: fx.Tensor, weight: fx.Tensor, bias: fx.Tensor):
        f8_ir_t = elem_ty.ir_type
        # Sentinel offset for padded / OOB im2col taps; the hardware bounds check treats
        # it as unsigned, so it must exceed the BIG_IN resource's 2 GB num_records.
        # A value < 0x80000000 would be in-bounds there and read live data as padding.
        OOB_SENTINEL_ELEM = 0xF0000000

        y_div = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(y, max_size=False, num_records_bytes=npq * k * 2),
            fx.make_layout(1, 1),
        )
        y_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        y_reg_1 = fx.make_rmem_tensor(1, fx.BFloat16)
        if const_expr(_vec_store):
            y_atom_4 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)
            y_reg_4 = fx.make_rmem_tensor(4, fx.BFloat16)
        if const_expr(has_bias):
            bias_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(bias, max_size=False, num_records_bytes=k * 4),
                fx.make_layout(1, 1),
            )
            bias_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            bias_reg = fx.make_rmem_tensor(1, fx.Float32)

        x_buf = make_fp8_buffer_tensor(x, f8_ir_t)
        x_div = fx.logical_divide(x_buf, fx.make_layout(1, 1))
        w_buf = make_fp8_buffer_tensor(weight, f8_ir_t)
        b_div = fx.logical_divide(w_buf, fx.make_layout(1, 1))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_cur0 = lds.A_lds_cur_0
        a_cur1 = lds.A_lds_cur_1
        a_next0 = lds.A_lds_next_0
        a_next1 = lds.A_lds_next_1
        b_cur0 = lds.B_lds_cur_0
        b_cur1 = lds.B_lds_cur_1
        b_next0 = lds.B_lds_next_0
        b_next1 = lds.B_lds_next_1

        tid = fx.thread_idx.x
        lane_id = tid % WARP_SIZE
        wave_id = tid // WARP_SIZE
        wave_m = wave_id // 4
        wave_n = wave_id % 4
        if const_expr(WGM > 1):
            # Grouped-M L2-swizzle: visit WGM consecutive m-tiles across all n-tiles
            # before advancing, keeping the weight tile hot in L2. Mirrors the bf16 kernel.
            pid = fx.Int64(fx.block_idx.x) + fx.Int64(fx.block_idx.y) * fx.Int64(grid_m)
            blocks_per_group = fx.Int64(WGM * grid_n)
            group_id = pid // blocks_per_group
            first_m = group_id * fx.Int64(WGM)
            group_rows = fx.Int64(grid_m) - first_m
            group_rows = (group_rows < fx.Int64(WGM)).select(group_rows, fx.Int64(WGM))
            local = pid % blocks_per_group
            block_m = fx.Int64(first_m + (local % group_rows))
            block_n = fx.Int64(local // group_rows)
        else:
            block_m = fx.block_idx.x
            block_n = fx.block_idx.y

        m_offset = block_m * BLOCK_M

        # Rebase the activation buffer to this block's (nbase, base_t) origin so the
        # per-tile relative i32 element offsets do not overflow.
        if const_expr(BIG_IN):
            nbase = m_offset // dhw
            ot_base0 = (m_offset % dhw) // hw_o
            base_t = ot_base0 - fx.Int64(pt)
            base_t = (base_t < fx.Int64(0)).select(fx.Int64(0), base_t)
            x_base_byte = ((nbase * fx.Int64(d) + base_t) * fx.Int64(h)) * fx.Int64(width) * fx.Int64(c)
            x_addr = fx.Int64(fx.ptrtoint(fx.get_iter(x))) + fx.Int64(x_base_byte)
            x_div = fx.logical_divide(
                _make_fp8_buffer_tensor_from_addr(x_addr, f8_ir_t, x_buf),
                fx.make_layout(1, 1),
            )

        def in_range(v, hi):
            return (v >= fx.Int64(0)) & (v < fx.Int64(hi))

        # ---- im2col address for a (M-row, K-col) chunk of 16 contiguous channels ----
        # k_col is 16-aligned and c % 16 == 0, so the 16 elements at k_col are consecutive
        # channels of ONE (kt,kh,kw) tap: one spatial address + a contiguous channel base.
        #
        # The output-spatial decomposition of m_row is loop-invariant across the K loop
        # but costs 4 div/mods, so it is precomputed once per (half, step) and reused.
        def _spatial_of_row(m_row):
            row_valid = m_row < fx.Int64(npq)
            if const_expr(temporal_only_fast):
                out_t = (m_row // hw_o) % d
                return (row_valid, out_t, m_row)
            n_idx = m_row // dhw
            rem = m_row % dhw
            ot = rem // hw_o
            rem2 = rem % hw_o
            oh = rem2 // wo
            ow = rem2 % wo
            return (row_valid, n_idx, ot, oh, ow)

        K_PARTIAL = crs != crs_pad

        def im2col_safe_elem_pre(spatial, k_col, k_iter):
            cc = k_col % c
            # K-partial: only the tail tile can have columns >= crs (which decode a bogus
            # tap), so gate on k_iter and mask those to the OOB sentinel.
            k_in_range = True
            if const_expr(K_PARTIAL and k_iter == K_ITERS - 1):
                k_in_range = k_col < fx.Int64(crs)
            if const_expr(temporal_only_fast):
                row_valid, out_t, m_row = spatial
                kt_i = k_col // c
                temporal_delta = kt_i - pt
                in_t = out_t + temporal_delta
                valid = row_valid & in_range(in_t, d)
                if const_expr(K_PARTIAL and k_iter == K_ITERS - 1):
                    valid = valid & k_in_range
                if const_expr(BIG_IN):
                    g_elem = ((m_row + temporal_delta * hw_o) - (nbase * dhw + base_t * hw_o)) * c + cc
                else:
                    g_elem = (m_row + temporal_delta * hw_o) * c + cc
            else:
                row_valid, n_idx, ot, oh, ow = spatial
                ckk = k_col // c
                kw_i = ckk % kw
                ckk2 = ckk // kw
                kh_i = ckk2 % kh
                kt_i = ckk2 // kh
                in_t = ot * st + kt_i - pt
                in_h = oh * sh + kh_i - ph
                in_w = ow * sw + kw_i - pw
                valid = row_valid
                if const_expr(need_t_check):
                    valid = valid & in_range(in_t, d)
                if const_expr(need_h_check):
                    valid = valid & in_range(in_h, h)
                if const_expr(need_w_check):
                    valid = valid & in_range(in_w, width)
                if const_expr(K_PARTIAL and k_iter == K_ITERS - 1):
                    valid = valid & k_in_range
                if const_expr(BIG_IN):
                    di = n_idx - nbase
                    g_elem = (((di * d + (in_t - base_t)) * h + in_h) * width + in_w) * c + cc
                else:
                    g_elem = (((n_idx * d + in_t) * h + in_h) * width + in_w) * c + cc
            g_elem_i = fx.Int32(g_elem)
            return valid.select(g_elem_i, fx.Int32(OOB_SENTINEL_ELEM))

        # ---- conv A G2S: deposit im2col chunks into the GEMM half-block LDS layout ----
        # The physical LDS byte this lane owns equals the plain flatten of its logical
        # (row_g, col_g), so the element stored must be A[swizzle_128(row_g, col_g)] for
        # S2RLoader to round-trip. Mirrors G2SLoader._lds_dst_at exactly.
        g2s_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        LdsPtr_t = fx.PointerType.get(f8_ir_t, 2, 512)

        # Diagnostic only: swap the im2col address for a plain linear GEMM read to isolate
        # the pure-GEMM cost. Produces INCORRECT output.
        STRIP_IM2COL = os.environ.get("CONV_STRIP_IM2COL", "0") in ("1", "true", "yes")

        # Loop-invariant per (half, step): LDS byte offset and m_row's spatial decomposition.
        # Computed once here so the SSA values dominate every conv_a_g2s call.
        def _conv_a_g2s_pre(half):
            m_half_base = m_offset + fx.Int64(half * LDS_BLOCK_M)
            steps = []
            for step in range_constexpr(N_LDS_STEPS_A):
                row_g = lane_id // 8 + wave_id * 8 + step * (N_WAVES * 8)
                col_g = (lane_id % 8) * 16
                r, cc = swizzle_128(row_g, col_g)
                m_row = m_half_base + r
                step_off = wave_id * 1024 + step * (N_WAVES * 1024)
                if const_expr(STRIP_IM2COL):
                    steps.append((step_off, cc, m_row, None))
                else:
                    steps.append((step_off, cc, m_row, _spatial_of_row(m_row)))
            return steps

        _a_g2s_pre = [_conv_a_g2s_pre(0), _conv_a_g2s_pre(1)]

        def _a_dst_at(lds_dst, step_off):
            base_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr)) + fx.Int32(step_off)
            lds_ptr = fx.inttoptr(LdsPtr_t, base_i32)
            return fx.make_view(lds_ptr, fx.make_layout(1, 1))

        def conv_a_g2s(lds_dst, half, k_iter):
            manual = fx.region.current_mode() == "manual"
            k_base = fx.Int64(k_iter * BLOCK_K)
            for step_off, cc, m_row, spatial in _a_g2s_pre[half]:
                if const_expr(manual):
                    # M0 before the im2col address: that arithmetic fills the wait state a load into LDS needs
                    # after its M0 write, which the compiler would otherwise fill with a nop.
                    dst = _a_dst_at(lds_dst, step_off)
                    m0 = fx.rocdl.write_m0(dst)
                if const_expr(STRIP_IM2COL):
                    k_col = k_base + cc
                    lin = m_row * crs + k_col
                    safe = fx.Int32((m_row < fx.Int64(npq)).select(lin, fx.Int64(OOB_SENTINEL_ELEM)))
                else:
                    safe = im2col_safe_elem_pre(spatial, k_base + cc, k_iter)
                if const_expr(manual):
                    fx.copy(g2s_atom, fx.slice(x_div, (None, fx.Int32(safe))), dst, m0=m0)
                else:
                    dst = _a_dst_at(lds_dst, step_off)
                    fx.copy(g2s_atom, fx.slice(x_div, (None, fx.Int32(safe))), dst)

        # ---- B G2S: plain KTRSC (k, crs_pad) matrix -> the GEMM loader in its region form ----
        # Row stride is crs_pad, so the tail tile reads the host's zero-pad.
        gl_off_b = compute_global_swizzle(lane_id, wave_id, crs_pad, N_LDS_ROUNDS, preshuffled=False)
        b_g2s = RegionG2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, f8_ir_t, wave_id)
        B0_gl_offset = (block_n * BLOCK_N) * crs_pad
        B1_gl_offset = (block_n * BLOCK_N + LDS_BLOCK_N) * crs_pad

        def b_offset(half, k_iter):
            return (B1_gl_offset if half else B0_gl_offset) + k_iter * BLOCK_K

        def load_b(lds_dst, half, k_iter, m0=None, soffset=None, next_load=None):
            """Load one K tile of B; in manual code return the soffset of ``next_load`` (``(half, k_iter)``).

            The B loads issue in the order (0, k), (1, k), (0, k + 1), ... A load's second step needs an M0
            write right behind its first step and nothing of its own to put between them, so the scalar offset of
            the next B load is computed there; it fills the wait state the compiler would otherwise fill with a
            nop. ``m0`` is the result of ``b_g2s.write_m0(lds_dst)``, ``soffset`` the result of the load before.
            """
            if const_expr(fx.region.current_mode() != "manual"):
                b_g2s.load(lds_dst, b_offset(half, k_iter))
                return None
            if const_expr(m0 is None):
                m0 = b_g2s.write_m0(lds_dst)
            if const_expr(soffset is None):
                soffset = fx.Int32(b_offset(half, k_iter))
            b_g2s.load_one(lds_dst, soffset, 0, m0)
            m0 = b_g2s.write_m0(lds_dst, 1)
            next_soffset = None
            if const_expr(next_load is not None and next_load[1] < K_ITERS):
                next_soffset = fx.Int32(b_offset(*next_load))
            b_g2s.load_one(lds_dst, soffset, 1, m0)
            return next_soffset

        a_s2r = S2RLoader(wave_m, N_TILES_A)
        b_s2r = S2RLoader(wave_n, N_TILES_B)
        # Single 16x16x128 fp8 atom, built in-kernel (raw i32x8 operands need the
        # concrete tiled_mma; a tiled_mma kernel-arg fails cold-compile).
        tiled_mma = fx.make_tiled_mma(
            fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, elem_ty)),
            fx.make_layout((1, 1, 1), (0, 0, 0)),
        )
        mfma = TiledMmaDriver(tiled_mma, N_TILES_A, N_TILES_B)

        c00_frag = [mfma.zero_value] * N_ACCUMS
        c01_frag = [mfma.zero_value] * N_ACCUMS
        c10_frag = [mfma.zero_value] * N_ACCUMS
        c11_frag = [mfma.zero_value] * N_ACCUMS

        with fx.region("kpipe", mode="manual", lock=lock):
            # ---- prologue: fill cur (k=0) and next (k=1) ----
            load_b(b_cur0, 0, 0)
            conv_a_g2s(a_cur0, 0, 0)
            load_b(b_cur1, 1, 0)
            conv_a_g2s(a_cur1, 1, 0)

            if wave_m == 1:
                fx.rocdl.s_barrier()

            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)

            load_b(b_next0, 0, 1)
            conv_a_g2s(a_next0, 0, 1)
            soffset_b0 = load_b(b_next1, 1, 1, next_load=(0, 2))

            wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            # ---- main loop (mirror kernel_gemm, A loads swapped for conv_a_g2s) ----
            for ki in range_constexpr(K_ITERS - 2):
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                conv_a_g2s(a_next1, 1, ki + 1)
                fx.rocdl.s_barrier()

                # The first M0 write of a B load goes one stage ahead, before the MFMA in front of the load: there
                # it fills issue slots instead of a hazard nop right before the load.
                m0 = b_g2s.write_m0(b_cur0)
                c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

                b1_frag = b_s2r.load(b_cur1)
                soffset_b1 = load_b(b_cur0, 0, ki + 2, m0, soffset_b0, next_load=(1, ki + 2))
                fx.rocdl.s_barrier()

                c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

                a1_frag = a_s2r.load(a_cur1)
                conv_a_g2s(a_cur0, 0, ki + 2)
                fx.rocdl.s_barrier()

                m0 = b_g2s.write_m0(b_cur1)
                c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)

                soffset_b0 = load_b(b_cur1, 1, ki + 2, m0, soffset_b1, next_load=(0, ki + 3))
                wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)

                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)

                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

            # ---- step k = K_ITERS - 2 ----
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            fx.rocdl.s_barrier()

            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

            b1_frag = b_s2r.load(b_cur1)
            fx.rocdl.s_barrier()

            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

            a1_frag = a_s2r.load(a_cur1)
            conv_a_g2s(a_next1, 1, K_ITERS - 1)
            # The b_next0 read below and the a_cur0 read in the last step read the
            # last K tile's B0 and A0 halves, and the next vmcnt wait comes only
            # after both reads. Wait for those copies here (the tile's B1 and A1
            # copies may stay in flight), so every wave's copy has landed in LDS
            # before any wave reads it.
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)

            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag)

            b0_frag = b_s2r.load(b_next0)
            fx.rocdl.s_barrier()

            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag)

            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

            # ---- step k = K_ITERS - 1 ----
            a0_frag = a_s2r.load(a_cur0)
            wait_barrier(0)

            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag)

            b1_frag = b_s2r.load(b_cur1)
            fx.rocdl.s_barrier()

            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag)

            a1_frag = a_s2r.load(a_cur1)
            fx.rocdl.s_barrier()

            fx.rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, set_prio=False)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, set_prio=False)
            fx.rocdl.s_setprio(0)
            fx.rocdl.s_barrier()

        # ---- epilogue: direct store, map (M=npq row, N=k_out col) -> conv output ----
        if const_expr(BIG_OUT):
            y_elem_base = fx.Int64(fx.ptrtoint(fx.get_iter(y)))

        def _big_store(off_elem, value):
            addr = y_elem_base + fx.Int64(off_elem) * 2
            ptr = _global_ptr_from_addr(addr, fx.BFloat16.ir_type, y, alignment=2)
            fx.generic_store(ptr, value)

        def store_cfrag(c_frag, base_row, base_col):
            for ti in range_constexpr(N_TILES_A):
                for tj in range_constexpr(N_TILES_B):
                    col = base_col + fx.Int64(tj * 16) + lane_id % 16
                    col_valid = col < fx.Int64(k)
                    if const_expr(has_bias):
                        col_i = fx.Int32(col_valid.select(col, fx.Int64(0)))
                        fx.copy(bias_atom, fx.slice(bias_div, (None, col_i)), bias_reg)
                        bias_val = fx.memref_load_vec(bias_reg)[0]
                    vec_f32 = Vec(c_frag[mfma.idx(ti, tj)])
                    row_base = base_row + fx.Int64(ti * 16) + (lane_id // 16) * 4

                    if const_expr(_vec_store):
                        off0 = col * dhw + row_base
                        row_ok = col_valid & (row_base + fx.Int64(3) < fx.Int64(npq))
                        if row_ok:
                            vals = []
                            for i in range_constexpr(4):
                                o = vec_f32[i] + bias_val if const_expr(has_bias) else vec_f32[i]
                                vals.append(o.to(fx.BFloat16))
                            v4 = fx.Vector.from_elements(vals, dtype=fx.BFloat16)
                            fx.memref_store_vec(v4, y_reg_4)
                            fx.copy(y_atom_4, y_reg_4, fx.slice(y_div, (None, fx.Int32(off0))))
                        continue

                    for i in range_constexpr(4):
                        row = row_base + fx.Int64(i)
                        out = vec_f32[i]
                        if const_expr(has_bias):
                            out = out + bias_val
                        valid = col_valid & (row < fx.Int64(npq))
                        if const_expr(n == 1):
                            off_ncdhw = col * dhw + row
                        else:
                            n_idx = row // dhw
                            sp = row % dhw
                            off_ncdhw = n_idx * (k * dhw) + col * dhw + sp
                        if const_expr(BIG_OUT):
                            if valid:
                                _big_store(off_ncdhw, out.to(fx.BFloat16))
                        else:
                            # Route masked-off lanes one element past the end; the
                            # descriptor's num_records bound drops them in hardware.
                            off_i = fx.Int32(valid.select(off_ncdhw, fx.Int64(npq * k)))
                            fx.memref_store_vec(fx.full(1, out.to(fx.BFloat16), fx.BFloat16), y_reg_1)
                            fx.copy(y_atom_1, y_reg_1, fx.slice(y_div, (None, off_i)))

        wave_m_offset = wave_m * (N_TILES_A * 16)
        wave_n_offset = wave_n * (N_TILES_B * 16)
        base_row = m_offset + fx.Int64(wave_m_offset)
        base_col = block_n * BLOCK_N + fx.Int64(wave_n_offset)

        store_cfrag(c00_frag, base_row, base_col)
        store_cfrag(c01_frag, base_row, base_col + fx.Int64(LDS_BLOCK_N))
        store_cfrag(c10_frag, base_row + fx.Int64(LDS_BLOCK_M), base_col)
        store_cfrag(c11_frag, base_row + fx.Int64(LDS_BLOCK_M), base_col + fx.Int64(LDS_BLOCK_N))

    @flyc.jit
    def launch(y: fx.Tensor, x: fx.Tensor, weight: fx.Tensor, bias: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        conv3d_implicit_fp8_kernel(
            y,
            x,
            weight,
            bias,
            value_attrs={
                "rocdl.waves_per_eu": 2,
                "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}",
            },
        ).launch(grid=(grid_m, grid_n, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    return launch
