# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""MoE GEMM stage1 (gate-up MFMA) fp8/int8 kernel builder.

Layout-API pipeline: X/W are fp8 (E4M3) or int8 on CDNA3/CDNA4 (gfx94*/gfx95*).
int8 shares the fp8 path via an i32 MFMA acc (converted to f32 in dequant).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.experimental import register_allocation as reg
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.runtime.device import get_rocm_arch
from kernels.moe.moe_gemm_2stage import layout_helpers as fxh


def _build_moe_gemm1_fp8_gateup(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage1: bool,
    out_dtype: str,
    in_dtype: str = "fp8",
):
    """Native gate-up GEMM (B-first MFMA, fp8/int8): out[t,slot,inter] =
    silu(gate*sx*sw_g)*(up*sx*sw_u)[*routed], scattered by sorted token ids.

    int8 shares the fp8 pipeline; it only swaps the MFMA atom to an i32 accumulator
    and converts to f32 in dequant. ``int8smooth`` is int8 with slot-major
    activations (X/scale_x pre-expanded to [topk*tokens, ...], indexed
    row_ts = slot*tokens + token); it only changes the A-gather and act-scale load.
    """
    is_int4 = in_dtype == "int4"  # W4A8: int8 activations x packed-int4 weights
    is_int8smooth = in_dtype == "int8smooth"
    is_int8 = in_dtype == "int8" or is_int8smooth or is_int4
    _gpu_arch_pre = str(get_rocm_arch())
    use_mfma128 = (not is_int8) and _gpu_arch_pre.startswith("gfx95") and (int(tile_k) % 128 == 0)
    elem_t = fx.Int8 if is_int8 else (fx.Float8E4M3FN if use_mfma128 else fx.Float8E4M3FNUZ)
    acc_dtype = fx.Int32 if is_int8 else None
    MFMA_K = 128 if use_mfma128 else 32
    elem_bytes = elem_t.width // 8  # fp8/int8=1

    K = int(model_dim)
    N_e = int(2 * inter_dim)  # per-expert output cols (gate+up)
    BM = int(tile_m)
    BN = int(tile_n)
    TILE_K = int(tile_k)
    TOPK = int(topk)
    out_bf16 = out_dtype == "bf16"

    assert TILE_K in (128, 256), f"native gate-up needs tile_k in (128,256), got {TILE_K}"
    assert K % TILE_K == 0 and (K // TILE_K) % 2 == 0, f"K={K} must be an even multiple of TILE_K={TILE_K}"
    assert 64 <= BN <= 256 and BN % 64 == 0, f"tile_n must be in [64,256] multiple of 64, got {BN}"
    assert 16 <= BM <= 256 and BM % 16 == 0, f"tile_m must be a 16-multiple in [16,256], got {BM}"

    # 4 waves tile the N (channel) dim at 16 ch/wave/rep. fp8/int8 use a 128-channel
    # block (num_acc_n=2), not the older BN//2 tile: at tile_n=128 this halves the
    # grid (128->64 blocks/row), 2x fewer waves and less barrier/LDS-sync overhead
    # (fixed fp8 ~30% slowdown vs v0.3.0). Capped at 128 so tile_n=256 stays 2
    # blocks/row; a single 256-channel block regresses inter_dim=256 ~40% (grid too
    # small, register pressure). int4 keeps BN//2: its single just-in-time weight
    # buffer spills feeding a doubled per-block N (+63% at BN=128), so it stays 64.
    contiguous_n = max(BN // 2, 64) if is_int4 else min(max(BN, 64), 128)
    assert inter_dim % contiguous_n == 0, (
        f"inter_dim={inter_dim} must be divisible by the effective channel tile "
        f"contiguous_n={contiguous_n} (from tile_n={BN})"
    )

    in_t = elem_t
    _val_per_thr = 16 // elem_bytes  # elements per 128b buffer_load (fp8=16)
    _thrs_k = TILE_K // _val_per_thr
    _thrs_m = 256 // _thrs_k
    # The A-tile copy writes _thrs_m rows per pass (32 at tile_k=128), so each
    # LDS buffer must hold a whole number of passes. Sized BM * TILE_K, a copy
    # into a_ping at tile_m=16 (or 48, 80, ...) also overwrote a_pong while
    # other waves were still reading it.
    a_lds_rows = (BM + _thrs_m - 1) // _thrs_m * _thrs_m
    a_lds_size = a_lds_rows * TILE_K

    _keep_sorted_lds = use_mfma128 and (2 * a_lds_size * elem_bytes + 1024 <= 65536)

    def _make_shared_storage(cn_val):
        _region_bytes = max(2 * a_lds_size * elem_bytes, BM * cn_val * 2)

        if _keep_sorted_lds:

            @fx.struct
            class SharedStorage:
                region: fx.Array[fx.Int8, _region_bytes, 16]
                sorted_lds: fx.Array[fx.Int32, 256, 16]

            return SharedStorage

        @fx.union
        class SharedStorage:
            sorted_lds: fx.Array[fx.Int32, 256, 16]
            region: fx.Array[fx.Int8, _region_bytes, 16]

        return SharedStorage

    _k_blocks16 = (TILE_K * elem_bytes) // 16
    _swz_bits = _k_blocks16.bit_length() - 1
    _swz_shift = _swz_bits
    _swz_params = (_swz_bits, 4, _swz_shift)
    _m_per_wave = _thrs_m // 4
    _a_dma_passes = (BM + _thrs_m - 1) // _thrs_m

    def _make_tiled_mma():
        if const_expr(use_mfma128):
            atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, in_t))
            tmma = fx.make_tiled_mma(
                atom,
                fx.make_layout((4, 1, 1), (1, 0, 0)),
                fx.make_tile(None, None, fx.make_layout((32, 4), (1, 32))),
            )
            return atom, tmma
        return fxh.make_1x4_tiled_mma(in_t, acc_dtype)

    def _gemm_1x4(blk_n, arg_p_input, arg_p_weight, lds, M, expert_id, b_cache_mod=0, alt_ring=False, cn=contiguous_n):
        """B-first native-fp8 gate/up GEMM with A-gather + LDS ping-pong."""
        tid = gpu.thread_idx.x
        mma_atom, tiled_mma = _make_tiled_mma()

        # Record bound so sentinel-row gathers (token_id == M padding) read 0 via
        # hardware OOB. int8smooth covers all topk*M slot-major rows.
        a_rows = fx.Int64(TOPK) * fx.Int64(M) if const_expr(is_int8smooth) else fx.Int64(M)
        a_tensor = fx.rocdl.make_buffer_tensor(
            arg_p_input, max_size=False, num_records_bytes=a_rows * fx.Int64(K) * fx.Int64(elem_bytes)
        )
        b_tensor = fx.rocdl.make_buffer_tensor(arg_p_weight, max_size=False)

        use_a_dma = use_mfma128 and (not is_int8) and ((K // TILE_K) >= 2)
        # CDNA4 64-bank conflict-free 256B-paired LDS layout for TILE_K=128:
        # Swizzle(3,4,4) over (8, 2, BM//16)x128 maps lanes 0..7 to banks 0..31 and 8..15 to 32..63.
        use_paired_lds128 = use_a_dma and (TILE_K * elem_bytes == 128)

        buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), in_t)
        buf_cp_atom_b = (
            fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), in_t)
            if const_expr(b_cache_mod != 0)
            else buf_cp_atom_r
        )
        g2r_tv_layout = fx.make_layout(
            ((_thrs_k, _thrs_m), (1, _val_per_thr)),
            ((_thrs_m * _val_per_thr, 1), (1, _thrs_m)),
        )
        if const_expr(use_a_dma):
            # CDNA4 global->LDS async DMA writes 4096B linearly per pass;
            # pre-swizzle global column offsets to match the swizzled LDS view.
            _sorted_lds_v = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(256, 1))
            _dma_voffs = []
            _swz_mask_bits = ((1 << _swz_bits) - 1) << 4
            for _p in range_constexpr(_a_dma_passes):
                if const_expr(use_paired_lds128):
                    _w = tid // fx.Int32(64)
                    _l = tid % fx.Int32(64)
                    _r2 = fx.Int32(_p * 2) + (_w >> fx.Int32(1))
                    _r0 = ((_w & fx.Int32(1)) << fx.Int32(2)) + (_l >> fx.Int32(4))
                    _r1 = (_l >> fx.Int32(3)) & fx.Int32(1)
                    _row = (_r2 << fx.Int32(4)) + (_r1 << fx.Int32(3)) + _r0
                    _tok = _sorted_lds_v[_row] & fx.Int32(0xFFFFFF)
                    _gcol = ((_l & fx.Int32(7)) << fx.Int32(4)) ^ (_r0 << fx.Int32(4))
                else:
                    _row = fx.Int32(_p * _thrs_m) + (tid // fx.Int32(_thrs_k))
                    _tok = _sorted_lds_v[_row] & fx.Int32(0xFFFFFF)
                    _swz_m = ((_row * fx.Int32(TILE_K)) >> fx.Int32(_swz_shift)) & fx.Int32(_swz_mask_bits)
                    _gcol = ((tid % fx.Int32(_thrs_k)) * fx.Int32(16)) ^ _swz_m
                _dma_voffs.append(_tok * fx.Int32(K) + _gcol)
            _dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
            _a_dma_buf = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(fx.Int8, fx.get_iter(arg_p_input)),
                    fx.make_layout(1 << 30, 1),
                ),
                max_size=False,
                num_records_bytes=a_rows * fx.Int64(K) * fx.Int64(elem_bytes),
            )
            _a_dma_div = fx.logical_divide(_a_dma_buf, fx.make_layout(1, 1))
            _a_lds_i8_ptrs = [lds.region.ptr, lds.region.ptr + a_lds_size * elem_bytes]
            _wave_lds_off = rocdl.readfirstlane(fx.Int32.ir_type, (tid // fx.Int32(64)) * fx.Int32(1024))
            if const_expr(not _keep_sorted_lds):
                gpu.barrier()  # sorted_lds reads done before overwriting with A tile
        else:
            # A (activation): static (BM,K) fake keeps flat_divide static; rows gathered via index.
            a_size_buf = fx.rocdl.make_buffer_tensor(
                fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((BM, K), (K, 1))), max_size=False
            )
            a_tile = fx.flat_divide(a_size_buf, fx.make_tile(BM, TILE_K))[None, None, 0, None]
            a_mem_cp_g2r = fx.make_tiled_copy(buf_cp_atom_r, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K))
            cp_atom_sortid_a = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
            tiled_copy_sortid_a = fx.make_tiled_copy(
                cp_atom_sortid_a,
                fx.make_layout(((_thrs_k, _m_per_wave, 4), 1), ((0, 1, _m_per_wave), 0)),
                fx.make_tile(_thrs_m),
            )
            a_index_frag = fxh.read_sorted_index(tiled_copy_sortid_a, tid, lds.sorted_lds, BM)
            a_idx = fxh.make_tensor_with_index(
                a_tensor,
                BM,
                TILE_K,
                a_index_frag,
                a_mem_cp_g2r,
                tid,
                TOPK,
                token_slot_tokens=(M if is_int8smooth else None),
            )
            a_mem_thr = a_mem_cp_g2r.get_slice(tid).partition_S(a_tile)
            a_cp_frag = fx.make_fragment_like(a_mem_thr[None, None, None, 0])
            gpu.barrier()  # sorted_lds reads done before overwriting with A tile

        # 2-stage A LDS ping-pong: overlap the next K-tile's global load + LDS write
        # with the current tile's MFMA. a_ping/a_pong alternate each K-tile.
        swz = fx.SwizzleType.get(3, 4, 4) if const_expr(use_paired_lds128) else fx.SwizzleType.get(*_swz_params)
        uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), in_t)
        a_lds_bufs = []
        a_lds_w_bufs = []
        a_lds_r_bufs = []
        a_frag_bufs = []
        a_frag_retile_bufs = []
        for _buf_ptr in (lds.region.ptr, lds.region.ptr + a_lds_size * elem_bytes):
            if const_expr(use_paired_lds128):
                _a_lds_base_lay = fx.make_layout(((8, 2, BM // 16), TILE_K), ((256, 128, 2048), 1))
            else:
                _a_lds_base_lay = fx.make_ordered_layout((BM, TILE_K), order=(1, 0))
            a_lds = fx.make_view(
                fx.recast_iter(in_t, _buf_ptr),
                fx.make_composed_layout(fx.static(swz), _a_lds_base_lay),
            )
            a_lds_bufs.append(a_lds)
            if const_expr(not use_a_dma):
                a_r2s = fx.make_tiled_copy(uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)).get_slice(tid)
                a_lds_w_bufs.append(a_r2s.partition_D(a_lds))
            a_lds_r_bufs.append(fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid).partition_S(a_lds))
            a_frag = tiled_mma.make_fragment_B(a_lds)
            a_frag_bufs.append(a_frag)
            a_frag_retile_bufs.append(fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid).retile(a_frag))
        if const_expr(not use_a_dma):
            # Per-stage A gather staging fragments (one per in-flight buffer).
            a_cp_frag_bufs = [a_cp_frag, fx.make_fragment_like(a_mem_thr[None, None, None, 0])]
            a_cp_frag_retile_bufs = [
                fx.make_tiled_copy(uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)).get_slice(tid).retile(f)
                for f in a_cp_frag_bufs
            ]

        # B (weight gate/up): direct global->register, prefetched one K-tile ahead
        # into a ping-pong pair of fragments so weight VMEM overlaps the MFMA.
        _ki_reps = TILE_K // 64  # 64-byte K super-steps per tile
        if const_expr(is_int4):
            # W4A8: packed int4 (2 nibbles/byte). The int8 MFMA A-fragment reads K in
            # ki-SEPARATED kpack groups that a generic half-width tiled_copy cannot
            # reproduce, so use the explicit ki-correct loader (load_weight_int4_frag).
            # Gate/up are separate channel ranges (col_gate, col_up = +inter_dim).
            # Read as i32 dwords (4 packed bytes = 8 int4); recast the align-1 int8
            # iter to an align-4 i32 pointer so the dword buffer_load is legal.
            _w_i8_iter = fx.get_iter(arg_p_weight)
            _w_i32_ptr = fx.PointerType.get(fx.Int32.ir_type, _w_i8_iter.memspace, 4)
            b_raw = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(_w_i32_ptr, _w_i8_iter),
                    fx.make_layout((experts * N_e * (K // 2) // 4,), (1,)),
                ),
                max_size=False,
            )
            b_layout_i4 = fxh.make_preshuffle_b_layout_int4(N_e, K)
            _expert_off = expert_id * fx.Int32((N_e * K) // 8)  # dwords per expert slab
            _col_gate = blk_n * fx.Int32(contiguous_n)
            _col_up = _col_gate + fx.Int32(inter_dim)
            # Fragment shape from a fake int8 (contiguous_n, TILE_K) weight tile.
            _wfake = fx.rocdl.make_buffer_tensor(
                fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((contiguous_n, TILE_K), (TILE_K, 1))),
                max_size=False,
            )
            _wtile = fx.flat_divide(_wfake, fx.make_tile(contiguous_n, TILE_K))[None, None, 0, 0]
            # Single weight buffer (no B ping-pong): a second buffer only inflates VGPR
            # (occupancy-bound) without overlap. A-LDS keeps its ping-pong; the tile's
            # weight is loaded just-in-time before its MFMA.
            bl_frag_bufs = [tiled_mma.make_fragment_A(_wtile)]
            br_frag_bufs = [tiled_mma.make_fragment_A(_wtile)]
            _b_loads_per_tile = 0  # A-gather-only wait (int4 weight loaded just-in-time)
        else:
            bl_tile = fx.flat_divide(b_tensor, fx.make_tile(cn, TILE_K))[None, None, blk_n * 2 + 0, None]
            br_tile = fx.flat_divide(b_tensor, fx.make_tile(cn, TILE_K))[None, None, blk_n * 2 + 1, None]
            b_g2r = fx.make_tiled_copy_A(buf_cp_atom_r, tiled_mma).get_slice(tid)
            bl_g2r = b_g2r.partition_S(bl_tile)
            br_g2r = b_g2r.partition_S(br_tile)
            bl_frag_bufs = [tiled_mma.make_fragment_A(bl_tile[None, None, 0]) for _ in range(2)]
            br_frag_bufs = [tiled_mma.make_fragment_A(br_tile[None, None, 0]) for _ in range(2)]
            bl_ret_bufs = [b_g2r.retile(f) for f in bl_frag_bufs]
            br_ret_bufs = [b_g2r.retile(f) for f in br_frag_bufs]

            # 128b B (gate+up) loads/thread; feeds the s_waitcnt that awaits only the
            # A-gather while B stays in flight to overlap the MFMA. gate+up => x2.
            _b_loads_per_tile = 2 * (fx.size(fx.get_shape(bl_frag_bufs[0])).to_py_value() // _val_per_thr)

        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((cn, BM), (BM, 1))), max_size=False
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(cn, BM))[None, None, 0, 0]
        c_gate = tiled_mma.make_fragment_C(c_fake)
        c_up = tiled_mma.make_fragment_C(c_fake)
        c_gate.fill(0)
        c_up.fill(0)

        k_iters = TILE_K // MFMA_K if use_mfma128 else TILE_K // (2 * MFMA_K)
        num_tiles = K // TILE_K

        def _load_gmem(kt, s):
            """A-gather (+ B gate/up loads for non-int4) for K-tile kt, stage s."""
            kb = fx.Int32(kt)
            a_idx.copy(buf_cp_atom_r, kb, a_cp_frag_bufs[s])
            if const_expr(not is_int4):
                fx.copy(buf_cp_atom_r, bl_g2r[None, None, None, kb], bl_ret_bufs[s])
                fx.copy(buf_cp_atom_r, br_g2r[None, None, None, kb], br_ret_bufs[s])

        def _load_weight_i4(kt):
            """ki-correct packed-int4 gate/up weight load for K-tile kt (int4 only)."""
            kb = fx.Int32(kt)
            fxh.load_weight_int4_frag(b_raw, b_layout_i4, bl_frag_bufs[0], _expert_off, _col_gate, kb, tid, _ki_reps)
            fxh.load_weight_int4_frag(b_raw, b_layout_i4, br_frag_bufs[0], _expert_off, _col_up, kb, tid, _ki_reps)

        def _write_a_lds(s):
            fx.copy(uni_cp_atom, a_cp_frag_retile_bufs[s], a_lds_w_bufs[s])

        def _read_a_lds(s):
            """LDS A-reads issued ahead of the next MFMA so ds_read latency hides."""
            for ki in range_constexpr(k_iters):
                fx.copy(uni_cp_atom, a_lds_r_bufs[s][None, None, ki], a_frag_retile_bufs[s][None, None, ki])

        # int4 at inter_dim=8192: a K-major serpentine traversal hides MFMA
        # read-after-write hazards slightly better than the default schedule --
        # 22.05ms vs 22.40ms (~1.6%, reproducible, non-overlapping ranges), and is
        # neutral at inter_dim=256. fp8/int8 measured best at the default on both
        # shape families, so only int4 overrides.
        _g1_trav = "kmn_serpentine" if is_int4 else None

        def _mfma(s):
            # int4 uses a single weight buffer (bs=0); A keeps its ping-pong (s).
            bs = 0 if const_expr(is_int4) else s
            fx.gemm(mma_atom, c_gate, bl_frag_bufs[bs], a_frag_bufs[s], c_gate, traversal_order=_g1_trav)
            fx.gemm(mma_atom, c_up, br_frag_bufs[bs], a_frag_bufs[s], c_up, traversal_order=_g1_trav)

        if const_expr(use_mfma128 and num_tiles >= 2):
            # CDNA4 gfx950 MFMA_Scale(16, 16, 128) rolled 2-step ping-pong pipeline
            # with direct global->LDS async DMA (BufferLoadAsyncLDS128b) for A.
            def _dma_a_lds(kb_v, lds_s):
                s_off = kb_v * fx.Int32(TILE_K)
                lds_p = fx.add_offset(_a_lds_i8_ptrs[lds_s], _wave_lds_off)
                for _p in range_constexpr(_a_dma_passes):
                    if const_expr(_p > 0):
                        lds_p = fx.add_offset(lds_p, 4096)
                    dst = fx.make_view(lds_p, fx.make_layout(1, 1))
                    src = fx.slice(_a_dma_div, (None, _dma_voffs[_p]))
                    fx.copy(_dma_atom, src, dst, soffset=s_off)
                rocdl.asyncmark()

            def _read_a_ki128(lds_s, ki_v):
                fx.copy(uni_cp_atom, a_lds_r_bufs[lds_s][None, None, ki_v], a_frag_retile_bufs[0][None, None, 0])

            if const_expr(alt_ring):

                def _load_bl(kb_v, ki_v):
                    fx.copy(buf_cp_atom_b, bl_g2r[None, None, ki_v, kb_v], bl_ret_bufs[0][None, None, 0])

                def _load_br(kb_v, ki_v):
                    fx.copy(buf_cp_atom_b, br_g2r[None, None, ki_v, kb_v], br_ret_bufs[0][None, None, 0])

                def _tile_step_alt(kb_v, cur, nxt, has_next):
                    if const_expr(has_next):
                        _dma_a_lds(kb_v + fx.Int32(1), nxt)
                    for ki in range_constexpr(k_iters):
                        _read_a_ki128(cur, ki)
                        _load_br(kb_v, ki)
                        fx.gemm(
                            tiled_mma, c_gate, bl_frag_bufs[0][None, None, 0], a_frag_bufs[0][None, None, 0], c_gate
                        )
                        if const_expr(ki + 1 < k_iters):
                            _load_bl(kb_v, ki + 1)
                        elif const_expr(has_next):
                            _load_bl(kb_v + fx.Int32(1), 0)
                        fx.gemm(tiled_mma, c_up, br_frag_bufs[0][None, None, 0], a_frag_bufs[0][None, None, 0], c_up)
                    if const_expr(has_next):
                        rocdl.wait_asyncmark(0)
                        rocdl.sched_barrier(0)
                        gpu.barrier()
                    else:
                        rocdl.sched_barrier(0)

                _dma_a_lds(fx.Int32(0), 0)
                _load_bl(fx.Int32(0), 0)
                rocdl.wait_asyncmark(0)
                gpu.barrier()

                pairs = (num_tiles - 1) // 2
                for p in range(0, pairs, 1):
                    kb0 = fx.Int32(p) * fx.Int32(2)
                    _tile_step_alt(kb0, 0, 1, True)
                    _tile_step_alt(kb0 + fx.Int32(1), 1, 0, True)
                rem_start = pairs * 2
                if const_expr((num_tiles - 1) % 2 == 1):
                    _tile_step_alt(fx.Int32(rem_start), 0, 1, True)
                    _tile_step_alt(fx.Int32(rem_start + 1), 1, 0, False)
                else:
                    _tile_step_alt(fx.Int32(rem_start), 0, 1, False)
                return c_gate, c_up

            def _load_b_ki128(kb_v, ki_v, slot):
                fx.copy(buf_cp_atom_b, bl_g2r[None, None, ki_v, kb_v], bl_ret_bufs[slot][None, None, 0])
                fx.copy(buf_cp_atom_b, br_g2r[None, None, ki_v, kb_v], br_ret_bufs[slot][None, None, 0])

            def _mfma_ki128(slot):
                fx.gemm(tiled_mma, c_gate, bl_frag_bufs[slot][None, None, 0], a_frag_bufs[0][None, None, 0], c_gate)
                fx.gemm(tiled_mma, c_up, br_frag_bufs[slot][None, None, 0], a_frag_bufs[0][None, None, 0], c_up)

            def _tile_step_full(kb_v, cur, nxt, has_next, b_cur_init):
                if const_expr(has_next):
                    _dma_a_lds(kb_v + fx.Int32(1), nxt)
                for ki in range_constexpr(k_iters):
                    cs = (b_cur_init + ki) % 2
                    ns = (cs + 1) % 2
                    _read_a_ki128(cur, ki)
                    if const_expr(ki + 1 < k_iters):
                        _load_b_ki128(kb_v, ki + 1, ns)
                    elif const_expr(has_next):
                        _load_b_ki128(kb_v + fx.Int32(1), 0, ns)
                    _mfma_ki128(cs)
                if const_expr(has_next):
                    rocdl.wait_asyncmark(0)
                    rocdl.sched_barrier(0)
                    gpu.barrier()
                else:
                    rocdl.sched_barrier(0)

            _dma_a_lds(fx.Int32(0), 0)
            _load_b_ki128(fx.Int32(0), 0, 0)
            rocdl.wait_asyncmark(0)
            gpu.barrier()

            pairs = (num_tiles - 1) // 2
            for p in range(0, pairs, 1):
                kb0 = fx.Int32(p) * fx.Int32(2)
                _tile_step_full(kb0, 0, 1, True, 0)
                _tile_step_full(kb0 + fx.Int32(1), 1, 0, True, k_iters % 2)
            rem_start = pairs * 2
            if const_expr((num_tiles - 1) % 2 == 1):
                _tile_step_full(fx.Int32(rem_start), 0, 1, True, 0)
                _tile_step_full(fx.Int32(rem_start + 1), 1, 0, False, k_iters % 2)
            else:
                _tile_step_full(fx.Int32(rem_start), 0, 1, False, 0)
            return c_gate, c_up

        # CDNA3 / int8 / int8smooth: rolled 2-step ping-pong over streamed 2-slot B and
        # 1-slot A-LDS (158 VGPR = 3 blocks/CU, ~5x smaller ISA than full K-unrolling).
        if const_expr(is_int4 or num_tiles < 2 or k_iters < 2 or k_iters % 2 != 0):
            _load_gmem(0, 0)
            rocdl.s_waitcnt(vmcnt=_b_loads_per_tile)
            _write_a_lds(0)
            gpu.barrier()
            _read_a_lds(0)
            for kt in range_constexpr(num_tiles):
                cur = kt % 2
                if kt + 1 < num_tiles:
                    nxt = (kt + 1) % 2
                    _load_gmem(kt + 1, nxt)
                    rocdl.s_waitcnt(vmcnt=_b_loads_per_tile)
                    _write_a_lds(nxt)
                    if const_expr(is_int4):
                        _load_weight_i4(kt)
                    _mfma(cur)
                    gpu.barrier()
                    _read_a_lds(nxt)
                else:
                    if const_expr(is_int4):
                        _load_weight_i4(kt)
                    _mfma(cur)
            return c_gate, c_up

        bl_ki_frags = [fx.make_fragment_like(bl_frag_bufs[0][None, None, (None, 0)]) for _ in range_constexpr(2)]
        br_ki_frags = [fx.make_fragment_like(br_frag_bufs[0][None, None, (None, 0)]) for _ in range_constexpr(2)]
        bl_ki_rets = [b_g2r.retile(f)[None, None, 0] for f in bl_ki_frags]
        br_ki_rets = [b_g2r.retile(f)[None, None, 0] for f in br_ki_frags]
        _a_r_copy = fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid)
        a_ki_frag = fx.make_fragment_like(a_frag_bufs[0][None, None, (None, 0)])
        a_ki_ret = _a_r_copy.retile(a_ki_frag)[None, None, 0]
        _m_reps = fxh.reps(c_gate, 1)
        _n_reps = fxh.reps(c_gate, 2)

        def _load_b_ki(kb_v, ki_v, slot):
            fx.copy(buf_cp_atom_r, bl_g2r[None, None, ki_v, kb_v], bl_ki_rets[slot])
            fx.copy(buf_cp_atom_r, br_g2r[None, None, ki_v, kb_v], br_ki_rets[slot])

        def _write_a_lds_s0(lds_s):
            fx.copy(uni_cp_atom, a_cp_frag_retile_bufs[0], a_lds_w_bufs[lds_s])

        def _read_a_ki(lds_s, ki_v):
            fx.copy(uni_cp_atom, a_lds_r_bufs[lds_s][None, None, ki_v], a_ki_ret)

        def _mfma_ki(slot):
            for n in range_constexpr(_n_reps):
                for m in range_constexpr(_m_reps):
                    for k in range_constexpr(2):
                        fx.mma_atom_call(
                            mma_atom,
                            c_gate[None, m, n],
                            bl_ki_frags[slot][None, m, k],
                            a_ki_frag[None, n, k],
                            c_gate[None, m, n],
                        )
            for n in range_constexpr(_n_reps):
                for m in range_constexpr(_m_reps):
                    for k in range_constexpr(2):
                        fx.mma_atom_call(
                            mma_atom,
                            c_up[None, m, n],
                            br_ki_frags[slot][None, m, k],
                            a_ki_frag[None, n, k],
                            c_up[None, m, n],
                        )

        def _tile_step(kb_v, cur, nxt, has_next):
            for ki in range_constexpr(k_iters):
                cs = ki % 2
                ns = (ki + 1) % 2
                _read_a_ki(cur, ki)
                if const_expr(ki == 0 and has_next):
                    a_idx.copy(buf_cp_atom_r, kb_v + fx.Int32(1), a_cp_frag_bufs[0])
                if const_expr(ki + 1 < k_iters):
                    _load_b_ki(kb_v, ki + 1, ns)
                elif const_expr(has_next):
                    _load_b_ki(kb_v + fx.Int32(1), 0, 0)
                if const_expr(ki == 0 and has_next):
                    rocdl.sched_barrier(0)
                _mfma_ki(cs)
            if const_expr(has_next):
                _write_a_lds_s0(nxt)
                rocdl.sched_barrier(0)
                gpu.barrier()

        a_idx.copy(buf_cp_atom_r, fx.Int32(0), a_cp_frag_bufs[0])
        _load_b_ki(fx.Int32(0), 0, 0)
        _write_a_lds_s0(0)
        gpu.barrier()

        pairs = (num_tiles - 1) // 2
        for p in range(0, pairs, 1):
            kb0 = fx.Int32(p) * fx.Int32(2)
            _tile_step(kb0, 0, 1, True)
            _tile_step(kb0 + fx.Int32(1), 1, 0, True)
        rem_start = pairs * 2
        if const_expr((num_tiles - 1) % 2 == 1):
            _tile_step(fx.Int32(rem_start), 0, 1, True)
            _tile_step(fx.Int32(rem_start + 1), 1, 0, False)
        else:
            _tile_step(fx.Int32(rem_start), 0, 1, False)
        return c_gate, c_up

    _gemm_1x4 = ASTRewriter.transform(_gemm_1x4)

    def _apply_dequant(
        c_gate_frag, c_up_frag, tid, expert_id, blk_n, asc_idx, M, arg_scale_w, arg_scale_x, cn=contiguous_n
    ):
        # ptpc: per-channel weight scale (gate [0,inter), up [inter,2inter)), per-token
        # act scale. fp8 folds in place; int8 converts the i32 acc to fresh f32 frags.
        m_reps = fxh.reps(c_gate_frag, 1)
        n_reps = fxh.reps(c_gate_frag, 2)
        if const_expr(is_int8):
            og = fx.make_fragment_like(c_gate_frag, dtype=fx.Float32)
            ou = fx.make_fragment_like(c_up_frag, dtype=fx.Float32)
        else:
            og = c_gate_frag
            ou = c_up_frag
        sw_ptr = fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_w))
        scale_gate = fx.make_view(sw_ptr + expert_id * N_e + blk_n * cn, fx.make_layout(cn, 1))
        scale_up = fx.make_view(sw_ptr + expert_id * N_e + fx.Int32(inter_dim) + blk_n * cn, fx.make_layout(cn, 1))
        cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        scale_copy = fx.make_tiled_copy(
            cp_atom_scale, fx.make_layout(((16, 4, 4), 4), ((0, 4, 16), 1)), fx.make_tile(64)
        )
        sg_thr = scale_copy.get_slice(tid).partition_S(scale_gate)
        su_thr = scale_copy.get_slice(tid).partition_S(scale_up)
        gate_scale = fx.make_fragment_like(sg_thr)
        up_scale = fx.make_fragment_like(su_thr)
        fx.copy(cp_atom_scale, sg_thr, gate_scale)
        fx.copy(cp_atom_scale, su_thr, up_scale)

        # int8smooth: scale_x is [topk*M] slot-major (row = slot*tokens + token).
        asc_rows = fx.Int32(TOPK) * M if const_expr(is_int8smooth) else M
        a_scale_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_x)), fx.make_layout(asc_rows, 1)),
            max_size=False,
            num_records_bytes=fx.Int64(asc_rows) * 4,
        )
        if const_expr(is_int8smooth):
            a_sc_n = [
                a_scale_tensor[(asc_idx[0, n] >> 24) * M + (asc_idx[0, n] & 0xFFFFFF)] for n in range_constexpr(n_reps)
            ]
        else:
            a_sc_n = [a_scale_tensor[asc_idx[0, n] & 0xFFFFFF] for n in range_constexpr(n_reps)]
        for m in range_constexpr(m_reps):
            sg_v = gate_scale[None, m].load()
            su_v = up_scale[None, m].load()
            for n in range_constexpr(n_reps):
                a_sc = a_sc_n[n]
                cg = c_gate_frag[None, m, n].load()
                cu = c_up_frag[None, m, n].load()
                cg_items = []
                cu_items = []
                for v in range_constexpr(4):
                    g = cg[v].to(fx.Float32) if const_expr(is_int8) else cg[v]
                    u = cu[v].to(fx.Float32) if const_expr(is_int8) else cu[v]
                    cg_items.append(g * sg_v[v] * a_sc)
                    cu_items.append(u * su_v[v] * a_sc)
                og[None, m, n].store(fxh.Vec.from_elements(cg_items, fx.Float32))
                ou[None, m, n].store(fxh.Vec.from_elements(cu_items, fx.Float32))
        return og, ou

    _apply_dequant = ASTRewriter.transform(_apply_dequant)

    def _apply_dequant_silu(
        c_gate_frag, c_up_frag, tid, expert_id, blk_n, asc_idx, M, arg_scale_w, arg_scale_x, out_elem, cn=contiguous_n
    ):
        # Fused ptpc dequant + silu(gate)*up -> out_elem: reads AGPR accumulators once
        # (eliminates 128 epilogue v_accvgpr round-trip moves and cuts epilogue VGPR peak).
        from flydsl.expr.typing import T
        from kernels.common.kernels_common import LOG2E

        m_reps = fxh.reps(c_gate_frag, 1)
        n_reps = fxh.reps(c_gate_frag, 2)
        sw_ptr = fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_w))
        scale_gate = fx.make_view(sw_ptr + expert_id * N_e + blk_n * cn, fx.make_layout(cn, 1))
        scale_up = fx.make_view(sw_ptr + expert_id * N_e + fx.Int32(inter_dim) + blk_n * cn, fx.make_layout(cn, 1))
        cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        scale_copy = fx.make_tiled_copy(
            cp_atom_scale, fx.make_layout(((16, 4, 4), 4), ((0, 4, 16), 1)), fx.make_tile(64)
        )
        sg_thr = scale_copy.get_slice(tid).partition_S(scale_gate)
        su_thr = scale_copy.get_slice(tid).partition_S(scale_up)
        gate_scale = fx.make_fragment_like(sg_thr)
        up_scale = fx.make_fragment_like(su_thr)
        fx.copy(cp_atom_scale, sg_thr, gate_scale)
        fx.copy(cp_atom_scale, su_thr, up_scale)

        a_scale_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_x)), fx.make_layout(M, 1)),
            max_size=False,
            num_records_bytes=fx.Int64(M) * 4,
        )
        a_sc_n = [a_scale_tensor[asc_idx[0, n] & 0xFFFFFF] for n in range_constexpr(n_reps)]
        log2_exp1 = -LOG2E
        round_bit = fx.Uint32(0x8000)
        out_frag = fx.make_fragment_like(c_gate_frag, dtype=out_elem)
        for m in range_constexpr(m_reps):
            sg_v = gate_scale[None, m].load()
            su_v = up_scale[None, m].load()
            for n in range_constexpr(n_reps):
                a_sc = a_sc_n[n]
                cg = c_gate_frag[None, m, n].load()
                cu = c_up_frag[None, m, n].load()
                acc = []
                for v in range_constexpr(4):
                    g = cg[v] * sg_v[v] * a_sc
                    u = cu[v] * su_v[v] * a_sc
                    tmp = rocdl.exp2(T.f32, (g * log2_exp1).ir_value())
                    acc.append((g * rocdl.rcp(T.f32, 1.0 + tmp)) * u)
                acc_v = fxh.Vec.from_elements(acc, fx.Float32)
                if const_expr(out_elem == fx.BFloat16 and use_mfma128):
                    acc_v = acc_v.to(fx.BFloat16)
                elif const_expr(out_elem == fx.BFloat16):
                    acc_v = ((acc_v.bitcast(fx.Uint32) + round_bit) >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
                else:
                    acc_v = acc_v.to(out_elem)
                out_frag[None, m, n].store(acc_v)
        return out_frag

    _apply_dequant_silu = ASTRewriter.transform(_apply_dequant_silu)

    def _remap_xcd_wg(lin, nwgs, valid_gy, gx_py, use_2d=True):
        # Exact division-free 2D XCD L2 tiling (2-way M-split x gx/4 N-tiles/XCD) for
        # power-of-2 gx >= 8; keeps per-expert B reuse while raising A L2 reuse 4x-8x.
        if const_expr(use_2d and gx_py >= 8 and (gx_py & (gx_py - 1)) == 0):
            _np = (gx_py.bit_length() - 1) - 2
            _n_mask = (1 << _np) - 1
            _xcd = lin & fx.Int32(7)
            _in_xcd = lin >> fx.Int32(3)
            _q = nwgs >> fx.Int32(3)
            _n_group = _xcd >> fx.Int32(1)
            _m_part = _xcd & fx.Int32(1)
            _w = _m_part * _q + _in_xcd
            return (_n_group << fx.Int32(_np)) | (_w & fx.Int32(_n_mask)), _w >> fx.Int32(_np)
        _nxcd = fx.Int32(8)
        _q = nwgs // _nxcd
        _r = nwgs % _nxcd
        _xcd = lin % _nxcd
        _in_xcd = lin // _nxcd
        _clip = (_xcd < _r).select(_xcd, _r)
        _wgid = _xcd * _q + _clip + _in_xcd
        return _wgid // valid_gy, _wgid % valid_gy

    def _apply_doweight(c_gate_frag, c_up_frag, tid, e_idx, arg_sorted_weights):
        # Per-sorted-row routed weight (one per token_rep n), folded into gate.
        m_reps = fxh.reps(c_gate_frag, 1)
        n_reps = fxh.reps(c_gate_frag, 2)
        tw_frag = fxh.load_sorted_weight_frag(arg_sorted_weights, e_idx, BM, tid)
        for n in range_constexpr(n_reps):
            tw = tw_frag[0, n]
            for m in range_constexpr(m_reps):
                c_gate_frag[None, m, n].store(c_gate_frag[None, m, n].load() * tw)

    _apply_doweight = ASTRewriter.transform(_apply_doweight)

    def _make_kernel(b_cache_mod=0, alt_ring=False, use_xcd=False, cn=contiguous_n, use_2d_xcd=False):
        SharedStorage = _make_shared_storage(cn)

        @flyc.kernel
        def moe_gemm1_fp8_gateup(
            arg_out: fx.Tensor,
            arg_x: fx.Tensor,
            arg_w: fx.Tensor,
            arg_scale_x: fx.Tensor,
            arg_scale_w: fx.Tensor,
            arg_sorted_token_ids: fx.Tensor,
            arg_expert_ids: fx.Tensor,
            arg_sorted_weights: fx.Tensor,
            arg_max_token_ids: fx.Tensor,
            i32_tokens_in: fx.Int32,
            i32_inter_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            tid = gpu.thread_idx.x
            blk_n = gpu.block_idx.x  # tile along inter (channel/N)
            e_idx = gpu.block_idx.y  # expert-block id (sorted M-block)

            M = i32_tokens_in

            # Pointers / views.
            in_ptr = fx.recast_iter(in_t, fx.get_iter(arg_x))
            arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))

            max_valid_id = fxh.view_as_torch_tensor(fx.get_iter(arg_max_token_ids), (1,), fx.Int32)[0]

            if const_expr(use_xcd):
                _gx = fx.Int32(inter_dim // cn)
                _lin = e_idx * _gx + blk_n
                _raw_gy = (max_valid_id + fx.Int32(BM - 1)) // fx.Int32(BM)
                _valid_gy = _raw_gy if _raw_gy < i32_size_expert_ids_in else i32_size_expert_ids_in
                _nwgs = _gx * _valid_gy
                _in_bounds = _lin < _nwgs
            else:
                _in_bounds = e_idx * fx.Int32(BM) < max_valid_id

            if _in_bounds:
                if const_expr(use_xcd):
                    blk_n, e_idx = _remap_xcd_wg(_lin, _nwgs, _valid_gy, inter_dim // cn, use_2d=use_2d_xcd)
                lds = fx.SharedAllocator().allocate(SharedStorage)
                lds.sorted_lds = lds.sorted_lds.peek()
                lds.region = lds.region.peek()

                arg_p_sorted_ids = fx.make_view(
                    fx.recast_iter(fx.Int32, fx.get_iter(arg_sorted_token_ids) + e_idx * fx.Int32(BM)),
                    fx.make_layout(BM, 1),
                )
                expert_id = fxh.view_as_torch_tensor(fx.get_iter(arg_expert_ids), (1,), fx.Int32)[e_idx]

                w_ptr = fx.recast_iter(in_t, fx.get_iter(arg_w))
                if const_expr(is_int4):
                    # Packed-int4: raw byte view; the ki-correct loader indexes per-expert.
                    arg_p_weight = fx.make_view(w_ptr, fx.make_layout((experts * N_e * (K // 2),), (1,)))
                else:
                    arg_p_weight = fxh.make_gateup_weight_view(w_ptr, expert_id, cn, N_e, K)

                # BUG GUARD: the A-gather/scatter TV layouts read up to 256/(tile_k/16)
                # M-rows (32 at tile_k=128), EXCEEDING BM on decode (BM=16). Un-seeded
                # slots decode to a VALID token 0 / slot 0, piling garbage onto token 0.
                # Seed every readable slot (full 256 range, not just BM) with sentinel id
                # == M (out of range -> hardware OOB clamp drops it), then write real rows.
                sorted_ids_buf = fx.rocdl.make_buffer_tensor(arg_p_sorted_ids, max_size=False)
                sentinel_view = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(256, 1))
                sentinel_view[tid] = M
                gpu.barrier()
                if tid < fx.Int32(BM):
                    lds_view = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
                    lds_view[tid] = sorted_ids_buf[tid]
                gpu.barrier()

                # Output [M, TOPK, inter] fp16/bf16; scatter index from sorted_lds.
                out_elem = fx.BFloat16 if out_bf16 else fx.Float16
                arg_p_output = fx.make_view(
                    fx.recast_iter(out_elem, fx.get_iter(arg_out)),
                    fx.make_layout(
                        (M, fx.Int32(TOPK), fx.Int32(inter_dim)), (fx.Int32(TOPK * inter_dim), fx.Int32(inter_dim), 1)
                    ),
                )
                out_tensor = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)
                buf_atom_w128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), out_elem)
                # CShuffle read/scatter: channel-major for 256B/128B coalesced token stores
                # (16 lanes x 16B = full 256B row at cn>=128; 8 lanes x 16B = 128B at cn=64).
                if const_expr(cn >= 128):
                    c_rw_copy = fx.make_tiled_copy(
                        buf_atom_w128,
                        fx.make_layout(((16, 16), 8), ((128, 1), 16)),
                        fx.make_tile(16, 128),
                    )
                    c_index_copy = fx.make_tiled_copy(
                        fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                        fx.make_layout(((16, 16), 1), ((0, 1), 0)),
                        fx.make_tile(16),
                    )
                else:
                    c_rw_copy = fx.make_tiled_copy(
                        buf_atom_w128,
                        fx.make_layout(((8, 32), 8), ((256, 1), 32)),
                        fx.make_tile(32, 64),
                    )
                    c_index_copy = fx.make_tiled_copy(
                        fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                        fx.make_layout(((8, 32), 1), ((0, 1), 0)),
                        fx.make_tile(32),
                    )
                # Per-token activation scale index (ptpc): one id per token_rep.
                asc_index_copy = fx.make_tiled_copy(
                    fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                    fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                    fx.make_tile(16),
                )
                if const_expr(not _keep_sorted_lds):
                    c_out_index_frag = fxh.read_sorted_index(c_index_copy, tid, lds.sorted_lds, BM)
                    c_out = fxh.make_tensor_with_index(
                        out_tensor, BM, cn, c_out_index_frag, c_rw_copy, tid, TOPK, is_read_from_mem=False
                    )
                    asc_lds = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
                    asc_thr = asc_index_copy.get_slice(tid).partition_S(asc_lds)
                    asc_idx = fx.make_fragment_like(asc_thr)
                    fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr, asc_idx)

                c_gate_frag, c_up_frag = _gemm_1x4(
                    blk_n, arg_p_input, arg_p_weight, lds, M, expert_id, b_cache_mod, alt_ring, cn
                )

                if const_expr(_keep_sorted_lds):
                    c_out_index_frag = fxh.read_sorted_index(c_index_copy, tid, lds.sorted_lds, BM)
                    c_out = fxh.make_tensor_with_index(
                        out_tensor, BM, cn, c_out_index_frag, c_rw_copy, tid, TOPK, is_read_from_mem=False
                    )
                    asc_lds = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
                    asc_thr = asc_index_copy.get_slice(tid).partition_S(asc_lds)
                    asc_idx = fx.make_fragment_like(asc_thr)
                    fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr, asc_idx)

                # dequant + silu: fuse on fp8 without doweight_stage1 to read AGPR acc once.
                if const_expr((not is_int8) and (not doweight_stage1)):
                    c_out_bf16 = _apply_dequant_silu(
                        c_gate_frag,
                        c_up_frag,
                        tid,
                        expert_id,
                        blk_n,
                        asc_idx,
                        M,
                        arg_scale_w,
                        arg_scale_x,
                        out_elem,
                        cn,
                    )
                else:
                    c_gate_frag, c_up_frag = _apply_dequant(
                        c_gate_frag, c_up_frag, tid, expert_id, blk_n, asc_idx, M, arg_scale_w, arg_scale_x, cn
                    )
                    if const_expr(doweight_stage1):
                        _apply_doweight(c_gate_frag, c_up_frag, tid, e_idx, arg_sorted_weights)
                    c_out_bf16 = fxh.silu_pair_bf16(c_gate_frag, c_up_frag, out_dtype=out_elem)

                # CShuffle epilogue: stage silu to LDS (transpose, swz 3,3,3 or 4,3,4), read back
                # channel-contiguous, scatter to out[t, slot, inter] via sorted-id index.
                _, _tiled_mma = fxh.make_1x4_tiled_mma(in_t, acc_dtype)
                cshuf_atom_w = fx.make_copy_atom(fx.UniversalCopy64b(), out_elem)
                cshuf_atom_r = fx.make_copy_atom(fx.UniversalCopy128b(), out_elem)
                cshuf_ptr = fx.recast_iter(out_elem, lds.region.ptr)
                _c_swz_b = 4 if cn >= 256 else 3
                swz_c = fx.SwizzleType.get(_c_swz_b, 3, _c_swz_b)
                lds_c_store = fx.make_view(
                    cshuf_ptr,
                    fx.make_composed_layout(fx.static(swz_c), fx.make_ordered_layout((cn, BM), order=(0, 1))),
                )
                lds_c = fx.make_view(
                    cshuf_ptr,
                    fx.make_composed_layout(fx.static(swz_c), fx.make_ordered_layout((BM, cn), order=(1, 0))),
                )
                gpu.barrier()
                store_c = fx.make_tiled_copy_C(cshuf_atom_w, _tiled_mma).get_slice(tid)
                fx.copy(cshuf_atom_w, store_c.retile(c_out_bf16), store_c.partition_D(lds_c_store))
                gpu.barrier()
                rd = fx.make_fragment_like(c_rw_copy.get_slice(tid).partition_S(lds_c))
                fx.copy(cshuf_atom_r, c_rw_copy.get_slice(tid).partition_S(lds_c), rd)
                c_out.copy(buf_atom_w128, blk_n, rd)

        return moe_gemm1_fp8_gateup

    _use_fused_pair = (
        use_mfma128
        and (BM == 64)
        and (contiguous_n == 128)
        and (TILE_K == 128)
        and (not is_int8)
        and (not doweight_stage1)
        and ((K // TILE_K) >= 2)
    )

    def _make_fused_pair_kernel(cn=128, b_cache_mod=0):
        """2-M-block fused 128xcn super-block kernel for CDNA4 fp8: self-pairs
        consecutive same-expert M-blocks by exact run parity so W1 is loaded once
        into registers for 128 A-rows (2x less L2 weight traffic, 0 spills)."""
        _a_stage_bytes2 = 2 * a_lds_size * elem_bytes  # 16384B per stage (128x128)
        _region_bytes2 = 2 * _a_stage_bytes2  # 32768B (2-stage ping-pong)

        @fx.struct
        class SharedStorage2:
            region: fx.Array[fx.Int8, _region_bytes2, 16]
            sorted_lds: fx.Array[fx.Int32, 256, 16]

        @flyc.kernel
        def moe_gemm1_fp8_gateup_pair(
            arg_out: fx.Tensor,
            arg_x: fx.Tensor,
            arg_w: fx.Tensor,
            arg_scale_x: fx.Tensor,
            arg_scale_w: fx.Tensor,
            arg_sorted_token_ids: fx.Tensor,
            arg_expert_ids: fx.Tensor,
            arg_sorted_weights: fx.Tensor,
            arg_max_token_ids: fx.Tensor,
            i32_tokens_in: fx.Int32,
            i32_inter_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            tid = gpu.thread_idx.x
            blk_n = gpu.block_idx.x
            e_idx = gpu.block_idx.y
            M = i32_tokens_in

            in_ptr = fx.recast_iter(in_t, fx.get_iter(arg_x))
            arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))
            max_valid_id = fxh.view_as_torch_tensor(fx.get_iter(arg_max_token_ids), (1,), fx.Int32)[0]

            _gx = fx.Int32(inter_dim // cn)
            _raw_gy = (max_valid_id + fx.Int32(BM - 1)) // fx.Int32(BM)
            _valid_gy = _raw_gy if _raw_gy < i32_size_expert_ids_in else i32_size_expert_ids_in
            _nwgs = _gx * _valid_gy
            _lin = e_idx * _gx + blk_n

            if _lin < _nwgs:
                blk_n, e_idx = _remap_xcd_wg(_lin, _nwgs, _valid_gy, inter_dim // cn)

                exp_view = fxh.view_as_torch_tensor(fx.get_iter(arg_expert_ids), (1,), fx.Int32)
                exp0 = exp_view[e_idx]

                # Exact parity within this expert's contiguous M-block run (scalar L1 loop).
                run_parity = fx.Int32(0)
                probe = e_idx
                while probe > fx.Int32(0):
                    prev_exp = exp_view[probe - fx.Int32(1)]
                    if prev_exp == exp0:
                        run_parity = run_parity ^ fx.Int32(1)
                        probe = probe - fx.Int32(1)
                    else:
                        probe = fx.Int32(0)

                if run_parity == fx.Int32(0):
                    e1 = e_idx + fx.Int32(1)
                    has_e1 = e1 < _valid_gy
                    e1_safe = e1 if has_e1 else e_idx
                    exp1 = exp_view[e1_safe]
                    has_pair = has_e1 & (exp0 == exp1)
                    valid_rows = fx.Int32(2 * BM) if has_pair else fx.Int32(BM)

                    lds = fx.SharedAllocator().allocate(SharedStorage2)
                    lds.sorted_lds = lds.sorted_lds.peek()
                    lds.region = lds.region.peek()

                    # Seed all 256 sorted_lds slots with sentinel M; load 64 or 128 real ids.
                    arg_p_sids2 = fx.make_view(
                        fx.recast_iter(fx.Int32, fx.get_iter(arg_sorted_token_ids) + e_idx * fx.Int32(BM)),
                        fx.make_layout(2 * BM, 1),
                    )
                    sids_buf2 = fx.rocdl.make_buffer_tensor(
                        arg_p_sids2, max_size=False, num_records_bytes=fx.Int64(valid_rows) * fx.Int64(4)
                    )
                    sentinel_v = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(256, 1))
                    sentinel_v[tid] = M
                    gpu.barrier()
                    if tid < valid_rows:
                        lds_v2 = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(2 * BM, 1))
                        lds_v2[tid] = sids_buf2[tid]
                    gpu.barrier()

                    mma_atom, tiled_mma = _make_tiled_mma()
                    w_ptr = fx.recast_iter(in_t, fx.get_iter(arg_w))
                    arg_p_weight = fxh.make_gateup_weight_view(w_ptr, exp0, cn, N_e, K)
                    b_tensor = fx.rocdl.make_buffer_tensor(arg_p_weight, max_size=False)
                    buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), in_t)
                    buf_cp_atom_b = (
                        fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), in_t)
                        if const_expr(b_cache_mod != 0)
                        else buf_cp_atom_r
                    )
                    uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), in_t)

                    # 4 async DMA passes (128 rows x 128B = 16384B/stage) with 256B-paired 0-conflict LDS.
                    _sorted_lds_v = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(256, 1))
                    _w = tid // fx.Int32(64)
                    _l = tid % fx.Int32(64)
                    _r0 = ((_w & fx.Int32(1)) << fx.Int32(2)) + (_l >> fx.Int32(4))
                    _r1 = (_l >> fx.Int32(3)) & fx.Int32(1)
                    _gcol = ((_l & fx.Int32(7)) << fx.Int32(4)) ^ (_r0 << fx.Int32(4))
                    _dma_voffs2 = []
                    for _p in range_constexpr(4):
                        _r2 = fx.Int32(_p * 2) + (_w >> fx.Int32(1))
                        _row = (_r2 << fx.Int32(4)) + (_r1 << fx.Int32(3)) + _r0
                        _tok = _sorted_lds_v[_row] & fx.Int32(0xFFFFFF)
                        _dma_voffs2.append(_tok * fx.Int32(K) + _gcol)
                    _dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
                    _a_dma_buf = fx.rocdl.make_buffer_tensor(
                        fx.make_view(
                            fx.recast_iter(fx.Int8, fx.get_iter(arg_p_input)),
                            fx.make_layout(1 << 30, 1),
                        ),
                        max_size=False,
                        num_records_bytes=fx.Int64(M) * fx.Int64(K) * fx.Int64(elem_bytes),
                    )
                    _a_dma_div = fx.logical_divide(_a_dma_buf, fx.make_layout(1, 1))
                    _a_stage_ptrs = [lds.region.ptr + s * _a_stage_bytes2 for s in range_constexpr(2)]
                    _wave_lds_off = rocdl.readfirstlane(fx.Int32.ir_type, _w * fx.Int32(1024))

                    swz = fx.SwizzleType.get(3, 4, 4)
                    _a_base_lay = fx.make_layout(((8, 2, BM // 16), TILE_K), ((256, 128, 2048), 1))
                    _a_r_cp = fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid)
                    a_lds_r_lo = []
                    a_lds_r_hi = []
                    for _sp in _a_stage_ptrs:
                        _v_lo = fx.make_view(
                            fx.recast_iter(in_t, _sp), fx.make_composed_layout(fx.static(swz), _a_base_lay)
                        )
                        _v_hi = fx.make_view(
                            fx.recast_iter(in_t, _sp + a_lds_size * elem_bytes),
                            fx.make_composed_layout(fx.static(swz), _a_base_lay),
                        )
                        a_lds_r_lo.append(_a_r_cp.partition_S(_v_lo))
                        a_lds_r_hi.append(_a_r_cp.partition_S(_v_hi))

                    bl_tile = fx.flat_divide(b_tensor, fx.make_tile(cn, TILE_K))[None, None, blk_n * 2 + 0, None]
                    br_tile = fx.flat_divide(b_tensor, fx.make_tile(cn, TILE_K))[None, None, blk_n * 2 + 1, None]
                    b_g2r = fx.make_tiled_copy_A(buf_cp_atom_r, tiled_mma).get_slice(tid)
                    bl_g2r = b_g2r.partition_S(bl_tile)
                    br_g2r = b_g2r.partition_S(br_tile)

                    c_fake_buf = fx.rocdl.make_buffer_tensor(
                        fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((cn, BM), (BM, 1))), max_size=False
                    )
                    c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(cn, BM))[None, None, 0, 0]
                    c_gate0 = tiled_mma.make_fragment_C(c_fake)
                    c_up0 = tiled_mma.make_fragment_C(c_fake)
                    c_gate1 = tiled_mma.make_fragment_C(c_fake)
                    c_up1 = tiled_mma.make_fragment_C(c_fake)
                    _ap2 = (cn // 64) * 16  # 16 for cn=64 (64 AGPR), 32 for cn=128 (128 AGPR)
                    reg.register_place(c_gate0, reg.rocdl.AGPR32, start_idx=0)
                    reg.register_place(c_up0, reg.rocdl.AGPR32, start_idx=_ap2)
                    reg.register_place(c_gate1, reg.rocdl.AGPR32, start_idx=2 * _ap2)
                    reg.register_place(c_up1, reg.rocdl.AGPR32, start_idx=3 * _ap2)
                    c_gate0.fill(0)
                    c_up0.fill(0)
                    c_gate1.fill(0)
                    c_up1.fill(0)

                    _m_reps2 = fxh.reps(c_gate0, 1)
                    _n_reps2 = fxh.reps(c_gate0, 2)

                    def _dma_a2(kb_v, st):
                        s_off = kb_v * fx.Int32(TILE_K)
                        lds_p = fx.add_offset(_a_stage_ptrs[st], _wave_lds_off)
                        for _p in range_constexpr(4):
                            if const_expr(_p > 0):
                                lds_p = fx.add_offset(lds_p, 4096)
                            fx.copy(
                                _dma_atom,
                                fx.slice(_a_dma_div, (None, _dma_voffs2[_p])),
                                fx.make_view(lds_p, fx.make_layout(1, 1)),
                                soffset=s_off,
                            )
                        rocdl.asyncmark()

                    num_tiles = K // TILE_K
                    a_frag_lo = tiled_mma.make_fragment_B(
                        fx.make_view(
                            fx.recast_iter(in_t, _a_stage_ptrs[0]), fx.make_composed_layout(fx.static(swz), _a_base_lay)
                        )
                    )
                    a_frag_hi = tiled_mma.make_fragment_B(
                        fx.make_view(
                            fx.recast_iter(in_t, _a_stage_ptrs[0]), fx.make_composed_layout(fx.static(swz), _a_base_lay)
                        )
                    )
                    a_frag_lo_ret = _a_r_cp.retile(a_frag_lo)[None, None, 0]
                    a_frag_hi_ret = _a_r_cp.retile(a_frag_hi)[None, None, 0]
                    bl_frag = tiled_mma.make_fragment_A(bl_tile[None, None, 0])
                    br_frag = tiled_mma.make_fragment_A(br_tile[None, None, 0])
                    bl_ret = b_g2r.retile(bl_frag)
                    br_ret = b_g2r.retile(br_frag)

                    def _load_b2_all(kb_v):
                        for m in range_constexpr(_m_reps2):
                            fx.copy(buf_cp_atom_b, bl_g2r[None, m, 0, kb_v], bl_ret[None, m, 0])
                        for m in range_constexpr(_m_reps2):
                            fx.copy(buf_cp_atom_b, br_g2r[None, m, 0, kb_v], br_ret[None, m, 0])

                    def _step2(kb_v, cur, nxt, has_next):
                        if const_expr(has_next):
                            _dma_a2(kb_v + fx.Int32(1), nxt)
                        fx.copy(uni_cp_atom, a_lds_r_lo[cur][None, None, 0], a_frag_lo_ret)
                        fx.copy(uni_cp_atom, a_lds_r_hi[cur][None, None, 0], a_frag_hi_ret)
                        for m in range_constexpr(_m_reps2):
                            for n in range_constexpr(_n_reps2):
                                fx.mma_atom_call(
                                    mma_atom,
                                    c_gate0[None, m, n],
                                    bl_frag[None, m, 0],
                                    a_frag_lo[None, n, 0],
                                    c_gate0[None, m, n],
                                )
                            for n in range_constexpr(_n_reps2):
                                fx.mma_atom_call(
                                    mma_atom,
                                    c_gate1[None, m, n],
                                    bl_frag[None, m, 0],
                                    a_frag_hi[None, n, 0],
                                    c_gate1[None, m, n],
                                )
                            if const_expr(has_next):
                                fx.copy(buf_cp_atom_b, bl_g2r[None, m, 0, kb_v + fx.Int32(1)], bl_ret[None, m, 0])
                        for m in range_constexpr(_m_reps2):
                            for n in range_constexpr(_n_reps2):
                                fx.mma_atom_call(
                                    mma_atom,
                                    c_up0[None, m, n],
                                    br_frag[None, m, 0],
                                    a_frag_lo[None, n, 0],
                                    c_up0[None, m, n],
                                )
                            for n in range_constexpr(_n_reps2):
                                fx.mma_atom_call(
                                    mma_atom,
                                    c_up1[None, m, n],
                                    br_frag[None, m, 0],
                                    a_frag_hi[None, n, 0],
                                    c_up1[None, m, n],
                                )
                            if const_expr(has_next):
                                fx.copy(buf_cp_atom_b, br_g2r[None, m, 0, kb_v + fx.Int32(1)], br_ret[None, m, 0])
                        if const_expr(has_next):
                            rocdl.wait_asyncmark(0)
                            rocdl.sched_barrier(0)
                            gpu.barrier()
                        else:
                            rocdl.sched_barrier(0)

                    _dma_a2(fx.Int32(0), 0)
                    _load_b2_all(fx.Int32(0))
                    rocdl.wait_asyncmark(0)
                    gpu.barrier()

                    pairs = (num_tiles - 1) // 2
                    for p in range(0, pairs, 1):
                        kb0 = fx.Int32(p) * fx.Int32(2)
                        _step2(kb0, 0, 1, True)
                        _step2(kb0 + fx.Int32(1), 1, 0, True)
                    rem_start = pairs * 2
                    if const_expr((num_tiles - 1) % 2 == 1):
                        _step2(fx.Int32(rem_start), 0, 1, True)
                        _step2(fx.Int32(rem_start + 1), 1, 0, False)
                    else:
                        _step2(fx.Int32(rem_start), 0, 1, False)

                    # Share exp0 gate/up scales across e0 and e1; stream write-only outputs nt=2.
                    from flydsl.expr.typing import T
                    from kernels.common.kernels_common import LOG2E

                    out_elem = fx.BFloat16 if out_bf16 else fx.Float16
                    arg_p_output = fx.make_view(
                        fx.recast_iter(out_elem, fx.get_iter(arg_out)),
                        fx.make_layout(
                            (M, fx.Int32(TOPK), fx.Int32(inter_dim)),
                            (fx.Int32(TOPK * inter_dim), fx.Int32(inter_dim), 1),
                        ),
                    )
                    out_tensor = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)
                    buf_atom_w128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), out_elem)
                    if const_expr(cn >= 128):
                        c_rw_copy = fx.make_tiled_copy(
                            buf_atom_w128,
                            fx.make_layout(((16, 16), 8), ((128, 1), 16)),
                            fx.make_tile(16, 128),
                        )
                        c_index_copy = fx.make_tiled_copy(
                            fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                            fx.make_layout(((16, 16), 1), ((0, 1), 0)),
                            fx.make_tile(16),
                        )
                    else:
                        c_rw_copy = fx.make_tiled_copy(
                            buf_atom_w128,
                            fx.make_layout(((8, 32), 8), ((256, 1), 32)),
                            fx.make_tile(32, 64),
                        )
                        c_index_copy = fx.make_tiled_copy(
                            fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                            fx.make_layout(((8, 32), 1), ((0, 1), 0)),
                            fx.make_tile(32),
                        )
                    asc_index_copy = fx.make_tiled_copy(
                        fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                        fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                        fx.make_tile(16),
                    )
                    sw_ptr = fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_w))
                    scale_gate = fx.make_view(sw_ptr + exp0 * N_e + blk_n * cn, fx.make_layout(cn, 1))
                    scale_up = fx.make_view(
                        sw_ptr + exp0 * N_e + fx.Int32(inter_dim) + blk_n * cn, fx.make_layout(cn, 1)
                    )
                    cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
                    scale_copy = fx.make_tiled_copy(
                        cp_atom_scale, fx.make_layout(((16, 4, 4), 4), ((0, 4, 16), 1)), fx.make_tile(64)
                    )
                    sg_thr = scale_copy.get_slice(tid).partition_S(scale_gate)
                    su_thr = scale_copy.get_slice(tid).partition_S(scale_up)
                    gate_scale = fx.make_fragment_like(sg_thr)
                    up_scale = fx.make_fragment_like(su_thr)
                    fx.copy(cp_atom_scale, sg_thr, gate_scale)
                    fx.copy(cp_atom_scale, su_thr, up_scale)

                    a_scale_tensor = fx.rocdl.make_buffer_tensor(
                        fx.make_view(fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_x)), fx.make_layout(M, 1)),
                        max_size=False,
                        num_records_bytes=fx.Int64(M) * 4,
                    )
                    _, _tiled_mma_c = fxh.make_1x4_tiled_mma(in_t, acc_dtype)
                    cshuf_atom_w = fx.make_copy_atom(fx.UniversalCopy64b(), out_elem)
                    cshuf_atom_r = fx.make_copy_atom(fx.UniversalCopy128b(), out_elem)
                    cshuf_ptr = fx.recast_iter(out_elem, lds.region.ptr)
                    swz_c = fx.SwizzleType.get(3, 3, 3)
                    lds_c_store = fx.make_view(
                        cshuf_ptr,
                        fx.make_composed_layout(fx.static(swz_c), fx.make_ordered_layout((cn, BM), order=(0, 1))),
                    )
                    lds_c = fx.make_view(
                        cshuf_ptr,
                        fx.make_composed_layout(fx.static(swz_c), fx.make_ordered_layout((BM, cn), order=(1, 0))),
                    )
                    log2_exp1 = -LOG2E

                    for _h in range_constexpr(2):
                        if const_expr(_h == 0):
                            _do_h = fx.Int32(1) == fx.Int32(1)
                        else:
                            _do_h = has_pair
                        if _do_h:
                            _cg = c_gate0 if const_expr(_h == 0) else c_gate1
                            _cu = c_up0 if const_expr(_h == 0) else c_up1
                            _s_off = _h * BM
                            c_out_idx_h = fxh.read_sorted_index(
                                c_index_copy, tid, lds.sorted_lds, BM, index_offset=_s_off
                            )
                            c_out_h = fxh.make_tensor_with_index(
                                out_tensor, BM, cn, c_out_idx_h, c_rw_copy, tid, TOPK, is_read_from_mem=False
                            )
                            asc_lds_h = fx.make_view(lds.sorted_lds.ptr + _s_off, fx.make_layout(BM, 1))
                            asc_thr_h = asc_index_copy.get_slice(tid).partition_S(asc_lds_h)
                            asc_idx_h = fx.make_fragment_like(asc_thr_h)
                            fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr_h, asc_idx_h)
                            a_sc_n = [a_scale_tensor[asc_idx_h[0, n] & 0xFFFFFF] for n in range_constexpr(_n_reps2)]
                            out_frag_h = fx.make_fragment_like(_cg, dtype=out_elem)
                            for m in range_constexpr(_m_reps2):
                                sg_v = gate_scale[None, m].load()
                                su_v = up_scale[None, m].load()
                                for n in range_constexpr(_n_reps2):
                                    a_sc = a_sc_n[n]
                                    cg_v = _cg[None, m, n].load()
                                    cu_v = _cu[None, m, n].load()
                                    acc = []
                                    for v in range_constexpr(4):
                                        g = cg_v[v] * sg_v[v] * a_sc
                                        u = cu_v[v] * su_v[v] * a_sc
                                        tmp = rocdl.exp2(T.f32, (g * log2_exp1).ir_value())
                                        acc.append((g * rocdl.rcp(T.f32, 1.0 + tmp)) * u)
                                    acc_v = fxh.Vec.from_elements(acc, fx.Float32).to(out_elem)
                                    out_frag_h[None, m, n].store(acc_v)
                            gpu.barrier()
                            store_c = fx.make_tiled_copy_C(cshuf_atom_w, _tiled_mma_c).get_slice(tid)
                            fx.copy(cshuf_atom_w, store_c.retile(out_frag_h), store_c.partition_D(lds_c_store))
                            gpu.barrier()
                            rd_h = fx.make_fragment_like(c_rw_copy.get_slice(tid).partition_S(lds_c))
                            fx.copy(cshuf_atom_r, c_rw_copy.get_slice(tid).partition_S(lds_c), rd_h)
                            c_out_h.copy(buf_atom_w128, blk_n, rd_h)

        return moe_gemm1_fp8_gateup_pair

    def _make_fused_triple_kernel(cn=128, b_cache_mod=0):
        """3-M-block fused 192xcn super-block kernel for CDNA4 fp8:
        cn=128 uses 192A+64V (2w/SIMD); cn=64 uses 80A+88V (3w/SIMD, nt=2)."""
        _stage_bytes3 = 3 * a_lds_size * elem_bytes  # 24576B/stage (192x128)
        _region_bytes3 = 2 * _stage_bytes3  # 49152B (fits 3 WGs/CU in 160KB LDS)

        @fx.struct
        class SharedStorage3:
            region: fx.Array[fx.Int8, _region_bytes3, 16]
            sorted_lds: fx.Array[fx.Int32, 256, 16]

        @flyc.kernel
        def moe_gemm1_fp8_gateup_triple(
            arg_out: fx.Tensor,
            arg_x: fx.Tensor,
            arg_w: fx.Tensor,
            arg_scale_x: fx.Tensor,
            arg_scale_w: fx.Tensor,
            arg_sorted_token_ids: fx.Tensor,
            arg_expert_ids: fx.Tensor,
            arg_sorted_weights: fx.Tensor,
            arg_max_token_ids: fx.Tensor,
            i32_tokens_in: fx.Int32,
            i32_inter_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            tid = gpu.thread_idx.x
            blk_n = gpu.block_idx.x
            e_idx = gpu.block_idx.y
            M = i32_tokens_in

            in_ptr = fx.recast_iter(in_t, fx.get_iter(arg_x))
            arg_p_input = fx.make_view(in_ptr, fx.make_layout((M, K), (K, 1)))
            max_valid_id = fxh.view_as_torch_tensor(fx.get_iter(arg_max_token_ids), (1,), fx.Int32)[0]

            _gx = fx.Int32(inter_dim // cn)
            _raw_gy = (max_valid_id + fx.Int32(BM - 1)) // fx.Int32(BM)
            _valid_gy = _raw_gy if _raw_gy < i32_size_expert_ids_in else i32_size_expert_ids_in
            _nwgs = _gx * _valid_gy
            _lin = e_idx * _gx + blk_n

            if _lin < _nwgs:
                blk_n, e_idx = _remap_xcd_wg(_lin, _nwgs, _valid_gy, inter_dim // cn)

                exp_view = fxh.view_as_torch_tensor(fx.get_iter(arg_expert_ids), (1,), fx.Int32)
                exp0 = exp_view[e_idx]

                run_pos = fx.Int32(0)
                probe = e_idx
                while probe > fx.Int32(0):
                    prev_exp = exp_view[probe - fx.Int32(1)]
                    if prev_exp == exp0:
                        run_pos = run_pos + fx.Int32(1)
                        probe = probe - fx.Int32(1)
                    else:
                        probe = fx.Int32(0)

                if (run_pos % fx.Int32(3)) == fx.Int32(0):
                    n_avail = fx.Int32(1)
                    if e_idx + fx.Int32(1) < _valid_gy:
                        if exp_view[e_idx + fx.Int32(1)] == exp0:
                            n_avail = fx.Int32(2)
                            if e_idx + fx.Int32(2) < _valid_gy:
                                if exp_view[e_idx + fx.Int32(2)] == exp0:
                                    n_avail = fx.Int32(3)

                    lds = fx.SharedAllocator().allocate(SharedStorage3)
                    lds.sorted_lds = lds.sorted_lds.peek()
                    lds.region = lds.region.peek()

                    valid_rows = n_avail * fx.Int32(BM)
                    arg_p_sids3 = fx.make_view(
                        fx.recast_iter(fx.Int32, fx.get_iter(arg_sorted_token_ids) + e_idx * fx.Int32(BM)),
                        fx.make_layout(3 * BM, 1),
                    )
                    sids_buf3 = fx.rocdl.make_buffer_tensor(
                        arg_p_sids3, max_size=False, num_records_bytes=fx.Int64(valid_rows) * fx.Int64(4)
                    )
                    sentinel_v = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(256, 1))
                    sentinel_v[tid] = M
                    gpu.barrier()
                    if tid < valid_rows:
                        lds_v3 = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(3 * BM, 1))
                        lds_v3[tid] = sids_buf3[tid]
                    gpu.barrier()

                    mma_atom, tiled_mma = _make_tiled_mma()
                    w_ptr = fx.recast_iter(in_t, fx.get_iter(arg_w))
                    arg_p_weight = fxh.make_gateup_weight_view(w_ptr, exp0, cn, N_e, K)
                    b_tensor = fx.rocdl.make_buffer_tensor(arg_p_weight, max_size=False)
                    buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), in_t)
                    buf_cp_atom_b = (
                        fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), in_t)
                        if const_expr(b_cache_mod != 0)
                        else buf_cp_atom_r
                    )
                    uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), in_t)

                    # 6 async DMA passes (192x128 = 24576B/stage) with 256B-paired 0-conflict LDS.
                    _sorted_lds_v = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(256, 1))
                    _w = tid // fx.Int32(64)
                    _l = tid % fx.Int32(64)
                    _r0 = ((_w & fx.Int32(1)) << fx.Int32(2)) + (_l >> fx.Int32(4))
                    _r1 = (_l >> fx.Int32(3)) & fx.Int32(1)
                    _gcol = ((_l & fx.Int32(7)) << fx.Int32(4)) ^ (_r0 << fx.Int32(4))
                    _dma_voffs3 = []
                    for _p in range_constexpr(6):
                        _r2 = fx.Int32(_p * 2) + (_w >> fx.Int32(1))
                        _row = (_r2 << fx.Int32(4)) + (_r1 << fx.Int32(3)) + _r0
                        _tok = _sorted_lds_v[_row] & fx.Int32(0xFFFFFF)
                        _dma_voffs3.append(_tok * fx.Int32(K) + _gcol)
                    _dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
                    _a_dma_buf = fx.rocdl.make_buffer_tensor(
                        fx.make_view(
                            fx.recast_iter(fx.Int8, fx.get_iter(arg_p_input)),
                            fx.make_layout(1 << 30, 1),
                        ),
                        max_size=False,
                        num_records_bytes=fx.Int64(M) * fx.Int64(K) * fx.Int64(elem_bytes),
                    )
                    _a_dma_div = fx.logical_divide(_a_dma_buf, fx.make_layout(1, 1))
                    _a_stage_ptrs = [lds.region.ptr, lds.region.ptr + _stage_bytes3]
                    _wave_lds_off = rocdl.readfirstlane(fx.Int32.ir_type, _w * fx.Int32(1024))

                    swz = fx.SwizzleType.get(3, 4, 4)
                    _a_base_lay = fx.make_layout(((8, 2, BM // 16), TILE_K), ((256, 128, 2048), 1))
                    _a_r_cp = fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid)
                    a_lds_r3 = []
                    for _sp in _a_stage_ptrs:
                        _mbs = []
                        for _mb in range_constexpr(3):
                            _v = fx.make_view(
                                fx.recast_iter(in_t, _sp + _mb * a_lds_size * elem_bytes),
                                fx.make_composed_layout(fx.static(swz), _a_base_lay),
                            )
                            _mbs.append(_a_r_cp.partition_S(_v))
                        a_lds_r3.append(_mbs)

                    bl_tile = fx.flat_divide(b_tensor, fx.make_tile(cn, TILE_K))[None, None, blk_n * 2 + 0, None]
                    br_tile = fx.flat_divide(b_tensor, fx.make_tile(cn, TILE_K))[None, None, blk_n * 2 + 1, None]
                    b_g2r = fx.make_tiled_copy_A(buf_cp_atom_r, tiled_mma).get_slice(tid)
                    bl_g2r = b_g2r.partition_S(bl_tile)
                    br_g2r = b_g2r.partition_S(br_tile)

                    c_fake_buf = fx.rocdl.make_buffer_tensor(
                        fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((cn, BM), (BM, 1))), max_size=False
                    )
                    c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(cn, BM))[None, None, 0, 0]
                    c_gates = [tiled_mma.make_fragment_C(c_fake) for _ in range_constexpr(3)]
                    c_ups = [tiled_mma.make_fragment_C(c_fake) for _ in range_constexpr(3)]
                    _acc_per_frag = (cn // 64) * 16  # 16 for cn=64, 32 for cn=128
                    for _mb in range_constexpr(3):
                        reg.register_place(c_gates[_mb], reg.rocdl.AGPR32, start_idx=_mb * (2 * _acc_per_frag))
                        if const_expr(not (cn == 64 and _mb == 2)):
                            reg.register_place(
                                c_ups[_mb], reg.rocdl.AGPR32, start_idx=_mb * (2 * _acc_per_frag) + _acc_per_frag
                            )
                        c_gates[_mb].fill(0)
                        c_ups[_mb].fill(0)

                    _m_reps3 = fxh.reps(c_gates[0], 1)
                    _n_reps3 = fxh.reps(c_gates[0], 2)

                    def _dma_a3(kb_v, st):
                        s_off = kb_v * fx.Int32(TILE_K)
                        lds_p = fx.add_offset(_a_stage_ptrs[st], _wave_lds_off)
                        for _p in range_constexpr(6):
                            if const_expr(_p > 0):
                                lds_p = fx.add_offset(lds_p, 4096)
                            fx.copy(
                                _dma_atom,
                                fx.slice(_a_dma_div, (None, _dma_voffs3[_p])),
                                fx.make_view(lds_p, fx.make_layout(1, 1)),
                                soffset=s_off,
                            )
                        rocdl.asyncmark()

                    num_tiles = K // TILE_K
                    if const_expr(cn == 64):
                        # cn=64 keeps c_ups[2] in VGPRs so 80 AGPR + 88 VGPR fits 168 (3w/SIMD, 0 spills).
                        a_1_frag = fx.make_rmem_tensor(fx.make_layout((32, 1, 1), (1, 32, 32)), in_t)
                        a_1_ret = _a_r_cp.retile(a_1_frag)[None, 0, 0]
                        bl_frags = [tiled_mma.make_fragment_A(bl_tile[None, None, 0]) for _ in range_constexpr(2)]
                        br_frags = [tiled_mma.make_fragment_A(br_tile[None, None, 0]) for _ in range_constexpr(2)]
                        bl_rets = [b_g2r.retile(f) for f in bl_frags]
                        br_rets = [b_g2r.retile(f) for f in br_frags]

                        def _load_b3_db(kb_v, slot):
                            fx.copy(buf_cp_atom_b, bl_g2r[None, None, 0, kb_v], bl_rets[slot][None, None, 0])
                            fx.copy(buf_cp_atom_b, br_g2r[None, None, 0, kb_v], br_rets[slot][None, None, 0])

                        def _step3_db(kb_v, cur, nxt, has_next, cs, ns):
                            if const_expr(has_next):
                                _dma_a3(kb_v + fx.Int32(1), nxt)
                                _load_b3_db(kb_v + fx.Int32(1), ns)
                            for _mb in range_constexpr(3):
                                for n in range_constexpr(_n_reps3):
                                    fx.copy(uni_cp_atom, a_lds_r3[cur][_mb][None, n, 0], a_1_ret)
                                    fx.mma_atom_call(
                                        mma_atom,
                                        c_gates[_mb][None, 0, n],
                                        bl_frags[cs][None, 0, 0],
                                        a_1_frag[None, 0, 0],
                                        c_gates[_mb][None, 0, n],
                                    )
                                    fx.mma_atom_call(
                                        mma_atom,
                                        c_ups[_mb][None, 0, n],
                                        br_frags[cs][None, 0, 0],
                                        a_1_frag[None, 0, 0],
                                        c_ups[_mb][None, 0, n],
                                    )
                                rocdl.sched_barrier(0)
                            if const_expr(has_next):
                                rocdl.wait_asyncmark(0)
                                rocdl.sched_barrier(0)
                                gpu.barrier()

                        _dma_a3(fx.Int32(0), 0)
                        _load_b3_db(fx.Int32(0), 0)
                        rocdl.wait_asyncmark(0)
                        gpu.barrier()

                        pairs = (num_tiles - 1) // 2
                        for p in range(0, pairs, 1):
                            kb0 = fx.Int32(p) * fx.Int32(2)
                            _step3_db(kb0, 0, 1, True, 0, 1)
                            _step3_db(kb0 + fx.Int32(1), 1, 0, True, 1, 0)
                        rem_start = pairs * 2
                        if const_expr((num_tiles - 1) % 2 == 1):
                            _step3_db(fx.Int32(rem_start), 0, 1, True, 0, 1)
                            _step3_db(fx.Int32(rem_start + 1), 1, 0, False, 1, 0)
                        else:
                            _step3_db(fx.Int32(rem_start), 0, 1, False, 0, 1)
                    else:
                        # cn=128: 8-VGPR 1-n A-slice + 32-VGPR 4-chunk rolling B-ring (<=64 VGPR + 192 AGPR = 256, 0 spills).
                        a_1_frag = fx.make_rmem_tensor(fx.make_layout((32, 1, 1), (1, 32, 32)), in_t)
                        a_1_ret = _a_r_cp.retile(a_1_frag)[None, 0, 0]
                        bl_frag = tiled_mma.make_fragment_A(bl_tile[None, None, 0])
                        br_frag = tiled_mma.make_fragment_A(br_tile[None, None, 0])
                        bl_ret = b_g2r.retile(bl_frag)
                        br_ret = b_g2r.retile(br_frag)

                        def _load_b3_all(kb_v):
                            for m in range_constexpr(_m_reps3):
                                fx.copy(buf_cp_atom_b, bl_g2r[None, m, 0, kb_v], bl_ret[None, m, 0])
                            for m in range_constexpr(_m_reps3):
                                fx.copy(buf_cp_atom_b, br_g2r[None, m, 0, kb_v], br_ret[None, m, 0])

                        def _step3(kb_v, cur, nxt, has_next):
                            if const_expr(has_next):
                                _dma_a3(kb_v + fx.Int32(1), nxt)
                            for _mb in range_constexpr(3):
                                _is_last_mb = _mb == 2
                                for n in range_constexpr(_n_reps3):
                                    _is_last = _is_last_mb and (n == _n_reps3 - 1)
                                    fx.copy(uni_cp_atom, a_lds_r3[cur][_mb][None, n, 0], a_1_ret)
                                    for m in range_constexpr(_m_reps3):
                                        fx.mma_atom_call(
                                            mma_atom,
                                            c_gates[_mb][None, m, n],
                                            bl_frag[None, m, 0],
                                            a_1_frag[None, 0, 0],
                                            c_gates[_mb][None, m, n],
                                        )
                                        if const_expr(_is_last and has_next):
                                            fx.copy(
                                                buf_cp_atom_b,
                                                bl_g2r[None, m, 0, kb_v + fx.Int32(1)],
                                                bl_ret[None, m, 0],
                                            )
                                    for m in range_constexpr(_m_reps3):
                                        fx.mma_atom_call(
                                            mma_atom,
                                            c_ups[_mb][None, m, n],
                                            br_frag[None, m, 0],
                                            a_1_frag[None, 0, 0],
                                            c_ups[_mb][None, m, n],
                                        )
                                        if const_expr(_is_last and has_next):
                                            fx.copy(
                                                buf_cp_atom_b,
                                                br_g2r[None, m, 0, kb_v + fx.Int32(1)],
                                                br_ret[None, m, 0],
                                            )
                                if const_expr(not has_next):
                                    rocdl.sched_barrier(0)
                            if const_expr(has_next):
                                rocdl.wait_asyncmark(0)
                                rocdl.sched_barrier(0)
                                gpu.barrier()

                        _dma_a3(fx.Int32(0), 0)
                        _load_b3_all(fx.Int32(0))
                        rocdl.wait_asyncmark(0)
                        gpu.barrier()

                        pairs = (num_tiles - 1) // 2
                        for p in range(0, pairs, 1):
                            kb0 = fx.Int32(p) * fx.Int32(2)
                            _step3(kb0, 0, 1, True)
                            _step3(kb0 + fx.Int32(1), 1, 0, True)
                        rem_start = pairs * 2
                        if const_expr((num_tiles - 1) % 2 == 1):
                            _step3(fx.Int32(rem_start), 0, 1, True)
                            _step3(fx.Int32(rem_start + 1), 1, 0, False)
                        else:
                            _step3(fx.Int32(rem_start), 0, 1, False)

                    # Shared-scale epilogue across up to 3 M-blocks; stream write-only outputs nt=2.
                    from flydsl.expr.typing import T
                    from kernels.common.kernels_common import LOG2E

                    out_elem = fx.BFloat16 if out_bf16 else fx.Float16
                    arg_p_output = fx.make_view(
                        fx.recast_iter(out_elem, fx.get_iter(arg_out)),
                        fx.make_layout(
                            (M, fx.Int32(TOPK), fx.Int32(inter_dim)),
                            (fx.Int32(TOPK * inter_dim), fx.Int32(inter_dim), 1),
                        ),
                    )
                    out_tensor = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)
                    buf_atom_w128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), out_elem)
                    if const_expr(cn >= 128):
                        c_rw_copy = fx.make_tiled_copy(
                            buf_atom_w128,
                            fx.make_layout(((16, 16), 8), ((128, 1), 16)),
                            fx.make_tile(16, 128),
                        )
                        c_index_copy = fx.make_tiled_copy(
                            fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                            fx.make_layout(((16, 16), 1), ((0, 1), 0)),
                            fx.make_tile(16),
                        )
                    else:
                        c_rw_copy = fx.make_tiled_copy(
                            buf_atom_w128,
                            fx.make_layout(((8, 32), 8), ((256, 1), 32)),
                            fx.make_tile(32, 64),
                        )
                        c_index_copy = fx.make_tiled_copy(
                            fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                            fx.make_layout(((8, 32), 1), ((0, 1), 0)),
                            fx.make_tile(32),
                        )
                    asc_index_copy = fx.make_tiled_copy(
                        fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                        fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                        fx.make_tile(16),
                    )
                    sw_ptr = fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_w))
                    scale_gate = fx.make_view(sw_ptr + exp0 * N_e + blk_n * cn, fx.make_layout(cn, 1))
                    scale_up = fx.make_view(
                        sw_ptr + exp0 * N_e + fx.Int32(inter_dim) + blk_n * cn, fx.make_layout(cn, 1)
                    )
                    cp_atom_scale = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
                    scale_copy = fx.make_tiled_copy(
                        cp_atom_scale, fx.make_layout(((16, 4, 4), 4), ((0, 4, 16), 1)), fx.make_tile(64)
                    )
                    sg_thr = scale_copy.get_slice(tid).partition_S(scale_gate)
                    su_thr = scale_copy.get_slice(tid).partition_S(scale_up)
                    gate_scale = fx.make_fragment_like(sg_thr)
                    up_scale = fx.make_fragment_like(su_thr)
                    fx.copy(cp_atom_scale, sg_thr, gate_scale)
                    fx.copy(cp_atom_scale, su_thr, up_scale)

                    a_scale_tensor = fx.rocdl.make_buffer_tensor(
                        fx.make_view(fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_x)), fx.make_layout(M, 1)),
                        max_size=False,
                        num_records_bytes=fx.Int64(M) * 4,
                    )
                    _, _tiled_mma_c = fxh.make_1x4_tiled_mma(in_t, acc_dtype)
                    cshuf_atom_w = fx.make_copy_atom(fx.UniversalCopy64b(), out_elem)
                    cshuf_atom_r = fx.make_copy_atom(fx.UniversalCopy128b(), out_elem)
                    cshuf_ptr = fx.recast_iter(out_elem, lds.region.ptr)
                    swz_c = fx.SwizzleType.get(3, 3, 3)
                    lds_c_store = fx.make_view(
                        cshuf_ptr,
                        fx.make_composed_layout(fx.static(swz_c), fx.make_ordered_layout((cn, BM), order=(0, 1))),
                    )
                    lds_c = fx.make_view(
                        cshuf_ptr,
                        fx.make_composed_layout(fx.static(swz_c), fx.make_ordered_layout((BM, cn), order=(1, 0))),
                    )
                    log2_exp1 = -LOG2E

                    for _mb in range_constexpr(3):
                        if n_avail > fx.Int32(_mb):
                            _s_off = _mb * BM
                            c_out_idx_h = fxh.read_sorted_index(
                                c_index_copy, tid, lds.sorted_lds, BM, index_offset=_s_off
                            )
                            c_out_h = fxh.make_tensor_with_index(
                                out_tensor, BM, cn, c_out_idx_h, c_rw_copy, tid, TOPK, is_read_from_mem=False
                            )
                            asc_lds_h = fx.make_view(lds.sorted_lds.ptr + _s_off, fx.make_layout(BM, 1))
                            asc_thr_h = asc_index_copy.get_slice(tid).partition_S(asc_lds_h)
                            asc_idx_h = fx.make_fragment_like(asc_thr_h)
                            fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr_h, asc_idx_h)
                            a_sc_n = [a_scale_tensor[asc_idx_h[0, n] & 0xFFFFFF] for n in range_constexpr(_n_reps3)]
                            out_frag_h = fx.make_fragment_like(c_gates[_mb], dtype=out_elem)
                            for m in range_constexpr(_m_reps3):
                                sg_v = gate_scale[None, m].load()
                                su_v = up_scale[None, m].load()
                                for n in range_constexpr(_n_reps3):
                                    a_sc = a_sc_n[n]
                                    cg_v = c_gates[_mb][None, m, n].load()
                                    cu_v = c_ups[_mb][None, m, n].load()
                                    acc = []
                                    for v in range_constexpr(4):
                                        g = cg_v[v] * sg_v[v] * a_sc
                                        u = cu_v[v] * su_v[v] * a_sc
                                        tmp = rocdl.exp2(T.f32, (g * log2_exp1).ir_value())
                                        acc.append((g * rocdl.rcp(T.f32, 1.0 + tmp)) * u)
                                    acc_v = fxh.Vec.from_elements(acc, fx.Float32).to(out_elem)
                                    out_frag_h[None, m, n].store(acc_v)
                            gpu.barrier()
                            store_c = fx.make_tiled_copy_C(cshuf_atom_w, _tiled_mma_c).get_slice(tid)
                            fx.copy(cshuf_atom_w, store_c.retile(out_frag_h), store_c.partition_D(lds_c_store))
                            gpu.barrier()
                            rd_h = fx.make_fragment_like(c_rw_copy.get_slice(tid).partition_S(lds_c))
                            fx.copy(cshuf_atom_r, c_rw_copy.get_slice(tid).partition_S(lds_c), rd_h)
                            c_out_h.copy(buf_atom_w128, blk_n, rd_h)

        return moe_gemm1_fp8_gateup_triple

    _cached_cn = contiguous_n
    moe_gemm1_cached = _make_kernel(b_cache_mod=0, alt_ring=False, use_xcd=bool(use_mfma128), cn=_cached_cn)
    moe_gemm1_pair = _make_fused_pair_kernel(cn=128, b_cache_mod=0) if _use_fused_pair else None
    moe_gemm1_triple = _make_fused_triple_kernel(cn=128, b_cache_mod=0) if _use_fused_pair else None
    moe_gemm1_triple64_nt = _make_fused_triple_kernel(cn=64, b_cache_mod=2) if _use_fused_pair else None
    moe_gemm1_nt = (
        _make_kernel(b_cache_mod=2, alt_ring=True, use_xcd=bool(use_mfma128), cn=contiguous_n) if use_mfma128 else None
    )

    @flyc.jit
    def launch_moe_gemm1(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_scale_x: fx.Tensor,
        arg_scale_w: fx.Tensor,
        arg_sorted_token_ids: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_sorted_weights: fx.Tensor,
        arg_max_token_ids: fx.Tensor,
        i32_tokens_in: fx.Int32,
        i32_inter_in: fx.Int32,
        i32_k_in: fx.Int32,
        i32_size_expert_ids_in: fx.Int32,
        stream: fx.Stream,
    ):
        gx = fx.Int64(i32_inter_in) // fx.Int64(contiguous_n)
        gx_cached = fx.Int64(i32_inter_in) // fx.Int64(_cached_cn)
        gx_64 = fx.Int64(i32_inter_in) // fx.Int64(64)
        gy = fx.Int64(i32_size_expert_ids_in)
        if const_expr(use_mfma128):
            _wpe_nt = {"rocdl.waves_per_eu": 3} if const_expr(BM <= 64 and contiguous_n <= 128) else None
            _wpe_2 = {"rocdl.waves_per_eu": 2}
            # 4-regime CDNA4 dispatch by M-blocks/expert: <=1 (64x128 nt, 3w),
            # 1..2 (192x64 nt, 3w), 2..4 (128x128 cached, 2w), >4 (192x128 cached, 2w).
            if i32_tokens_in * fx.Int32(TOPK) <= fx.Int32(experts * BM):
                moe_gemm1_nt(
                    arg_out,
                    arg_x,
                    arg_w,
                    arg_scale_x,
                    arg_scale_w,
                    arg_sorted_token_ids,
                    arg_expert_ids,
                    arg_sorted_weights,
                    arg_max_token_ids,
                    i32_tokens_in,
                    i32_inter_in,
                    i32_k_in,
                    i32_size_expert_ids_in,
                    value_attrs=_wpe_nt,
                ).launch(grid=(gx, gy, 1), block=(256, 1, 1), stream=stream)
            else:
                if const_expr(_use_fused_pair):
                    if i32_tokens_in * fx.Int32(TOPK) <= fx.Int32(2 * experts * BM):
                        moe_gemm1_triple64_nt(
                            arg_out,
                            arg_x,
                            arg_w,
                            arg_scale_x,
                            arg_scale_w,
                            arg_sorted_token_ids,
                            arg_expert_ids,
                            arg_sorted_weights,
                            arg_max_token_ids,
                            i32_tokens_in,
                            i32_inter_in,
                            i32_k_in,
                            i32_size_expert_ids_in,
                            value_attrs=_wpe_nt,
                        ).launch(grid=(gx_64, gy, 1), block=(256, 1, 1), stream=stream)
                    else:
                        if i32_tokens_in * fx.Int32(TOPK) <= fx.Int32(4 * experts * BM):
                            moe_gemm1_pair(
                                arg_out,
                                arg_x,
                                arg_w,
                                arg_scale_x,
                                arg_scale_w,
                                arg_sorted_token_ids,
                                arg_expert_ids,
                                arg_sorted_weights,
                                arg_max_token_ids,
                                i32_tokens_in,
                                i32_inter_in,
                                i32_k_in,
                                i32_size_expert_ids_in,
                                value_attrs=_wpe_2,
                            ).launch(grid=(gx_cached, gy, 1), block=(256, 1, 1), stream=stream)
                        else:
                            moe_gemm1_triple(
                                arg_out,
                                arg_x,
                                arg_w,
                                arg_scale_x,
                                arg_scale_w,
                                arg_sorted_token_ids,
                                arg_expert_ids,
                                arg_sorted_weights,
                                arg_max_token_ids,
                                i32_tokens_in,
                                i32_inter_in,
                                i32_k_in,
                                i32_size_expert_ids_in,
                                value_attrs=_wpe_2,
                            ).launch(grid=(gx_cached, gy, 1), block=(256, 1, 1), stream=stream)
                else:
                    moe_gemm1_cached(
                        arg_out,
                        arg_x,
                        arg_w,
                        arg_scale_x,
                        arg_scale_w,
                        arg_sorted_token_ids,
                        arg_expert_ids,
                        arg_sorted_weights,
                        arg_max_token_ids,
                        i32_tokens_in,
                        i32_inter_in,
                        i32_k_in,
                        i32_size_expert_ids_in,
                        value_attrs=_wpe_nt,
                    ).launch(grid=(gx_cached, gy, 1), block=(256, 1, 1), stream=stream)
        else:
            moe_gemm1_cached(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
            ).launch(grid=(gx, gy, 1), block=(256, 1, 1), stream=stream)

    return launch_moe_gemm1


@functools.lru_cache(maxsize=1024)
def compile_moe_gemm1(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage1: bool,
    out_dtype: str = "f16",
    in_dtype: str = "fp8",
):
    """Compile stage1 gate-up kernel (``moe_gemm1``) and return the executable.

    X/W are fp8 (E4M3), int8, int8smooth, or int4 (W4A8) on gfx94*/gfx95*;
    ``out_dtype`` is f16/bf16. int8 variants share the fp8 pipeline (i32 MFMA acc,
    f32 dequant); int8smooth adds slot-major A/scale_x indexing; int4 swaps the
    weight load for the ki-correct packed-int4 loader (``load_weight_int4_frag``).
    """
    _arch = get_rocm_arch()
    if not ("gfx95" in _arch or "gfx94" in _arch):
        raise ValueError(f"moe_gemm_2stage supports gfx94*/gfx95* (CDNA3/CDNA4); got arch={_arch!r}")
    if out_dtype not in ("f16", "bf16"):
        raise ValueError(f"out_dtype must be 'f16' or 'bf16', got {out_dtype!r}")
    if in_dtype not in ("fp8", "int8", "int8smooth", "int4"):
        raise ValueError(f"in_dtype must be 'fp8', 'int8', 'int8smooth', or 'int4', got {in_dtype!r}")

    return _build_moe_gemm1_fp8_gateup(
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        doweight_stage1=doweight_stage1,
        out_dtype=out_dtype,
        in_dtype=in_dtype,
    )
