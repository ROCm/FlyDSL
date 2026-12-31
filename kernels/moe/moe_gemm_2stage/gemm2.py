# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""MoE GEMM stage2 (down-projection MFMA) fp8/int8 kernel builder.

Layout-API pipeline: A2/W are fp8 (E4M3) or int8 on CDNA3/CDNA4 (gfx94*/gfx95*).
int8 shares the fp8 path via an i32 MFMA acc (converted to f32 in dequant).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.experimental import register_allocation as reg
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.runtime.device import get_rocm_arch

try:
    from flydsl.runtime.device import (
        bf16_global_atomics_arch_description,
        supports_bf16_global_atomics,
    )
except ImportError:
    # Fallback for runtime.device versions exposing only get_rocm_arch.
    def supports_bf16_global_atomics(arch: str) -> bool:
        return str(arch).startswith(("gfx94", "gfx95", "gfx12"))

    def bf16_global_atomics_arch_description() -> str:
        return "gfx94+/gfx95+/gfx12+"


from kernels.moe.moe_gemm_2stage import layout_helpers as fxh


def _build_moe_gemm2_fp8(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage2: bool,
    out_dtype: str,
    accumulate: bool,
    in_dtype: str = "fp8",
):
    """Native stage2 down-projection (B-first MFMA, fp8/int8); out=(A2@W2^T)*a_scale*w_scale.
    Epilogue: atomic (f16/bf16/f32) or reduce (prefer reduce). int8 shares the fp8
    pipeline via an i32 MFMA acc converted to f32 in dequant. int8smooth bakes its
    smooth scale into A2 host-side, so stage2 sees plain int8 -- same path as int8.
    """
    is_int4 = in_dtype == "int4"  # W4A8: int8 activations x packed-int4 weights
    is_int8 = in_dtype in ("int8", "int8smooth") or is_int4
    _gpu_arch_pre = str(get_rocm_arch())
    use_mfma128 = (not is_int8) and _gpu_arch_pre.startswith("gfx95") and (int(tile_k) % 128 == 0)
    elem_t = fx.Int8 if is_int8 else (fx.Float8E4M3FN if use_mfma128 else fx.Float8E4M3FNUZ)
    acc_dtype = fx.Int32 if is_int8 else None
    MFMA_K = 128 if use_mfma128 else 32
    elem_bytes = elem_t.width // 8  # fp8/int8=1

    K = int(inter_dim)  # stage2 K dimension
    N = int(model_dim)  # stage2 output/N dimension
    BM = int(tile_m)
    BN = int(tile_n)
    TILE_K = int(tile_k)
    TOPK = int(topk)

    out_s = str(out_dtype).strip().lower()
    out_is_f32 = out_s in ("f32", "fp32", "float")
    out_is_bf16 = out_s in ("bf16", "bfloat16")
    out_elem = fx.Float32 if out_is_f32 else (fx.BFloat16 if out_is_bf16 else fx.Float16)
    out_bytes = 4 if out_is_f32 else 2

    # bf16 atomics: gfx95+/gfx12+ have buffer_atomic_pk_add_bf16; gfx942 has only
    # global_atomic_pk_add_bf16, so bf16+accumulate there uses GLOBAL (!llvm.ptr)
    # atomics. f16/f32 always use buffer atomics.
    _gpu_arch = get_rocm_arch()
    _has_buffer_atomic_bf16 = str(_gpu_arch).startswith(("gfx95", "gfx12"))
    _needs_global_atomic_bf16 = out_is_bf16 and accumulate and not _has_buffer_atomic_bf16
    if out_is_bf16 and accumulate and not supports_bf16_global_atomics(_gpu_arch):
        raise ValueError(
            f"out_dtype='bf16' with accumulate requires bf16 atomics "
            f"({bf16_global_atomics_arch_description()}), got arch={_gpu_arch!r}"
        )

    assert TILE_K in (128, 256), f"native stage2 needs tile_k in (128,256), got {TILE_K}"
    assert K % TILE_K == 0, f"K(inter_dim)={K} must be a multiple of TILE_K={TILE_K}"
    assert 64 <= BN <= 256 and BN % 64 == 0, f"tile_n must be in [64,256] multiple of 64, got {BN}"
    assert 16 <= BM <= 256 and BM % 16 == 0, f"tile_m must be a 16-multiple in [16,256], got {BM}"

    # B-first tiled_mma puts all 4 waves on the output (N) dim at 16 channels/wave,
    # so each block covers >=64 output channels (tile_n>=64 satisfies this).
    contiguous_n = BN
    assert contiguous_n % 64 == 0, f"tile_n={BN} must be a 64-multiple for the 4-wave B-first MMA"
    assert model_dim % contiguous_n == 0, f"model_dim={model_dim} must be divisible by tile_n={BN}"

    in_t = elem_t
    a_lds_bytes = BM * TILE_K * elem_bytes  # A LDS: BM*TILE_K activation elems
    # Pad CShuffle row stride by +4 bf16/f16 (+8B = 2 banks) on gfx950 so ds_write_b64
    # (16 lanes x 2 banks) hits all 32 banks with 0 conflicts and 0 swizzle VALU ops.
    _cshuf_pad = 4 if (use_mfma128 and out_bytes == 2) else 0
    _cshuf_stride = BN + _cshuf_pad
    cshuf_bytes = BM * _cshuf_stride * out_bytes  # CShuffle staging reuses the A LDS bytes
    # Single LDS region: A ping/pong (2*a_lds) in the loop, reused by the CShuffle
    # epilogue. max() must fit CDNA3 64KB / CDNA4 160KB. ping=region[0:], pong=+a_lds.
    region_bytes = max(2 * a_lds_bytes, cshuf_bytes)
    # Separate sorted_lds on CDNA4 when async DMA is active (BM*TILE_K % 4096 == 0)
    # so epilogue index fragments do not stay live across the K-loop.
    _sep_sorted_lds = bool(
        use_mfma128 and (K // TILE_K) >= 2 and (BM * TILE_K) % 4096 == 0 and region_bytes + 1024 <= 163840
    )
    # Fused 2xM-block same-expert kernel on CDNA4 (BM=64, 16b out): reuses W2 in
    # registers across 128 rows (128 AGPR + <=128 VGPR = 2w/SIMD, 66KB LDS = 2 WGs/CU).
    _pair_region_bytes = max(4 * a_lds_bytes, cshuf_bytes)
    _use_pair = bool(
        use_mfma128
        and (K // TILE_K) >= 2
        and BM == 64
        and (BM * TILE_K) % 4096 == 0
        and out_bytes == 2
        and (_pair_region_bytes + 1024 <= 163840)
    )

    @fx.struct
    class GemmBuffers:
        region: fx.Array[fx.Int8, region_bytes, 16]

    if _sep_sorted_lds:

        @fx.struct
        class SharedStorage:
            gemm: GemmBuffers
            sorted_lds: fx.Array[fx.Int32, 256, 16]

    else:

        @fx.union
        class SharedStorage:
            sorted_lds: fx.Array[fx.Int32, 256, 16]
            gemm: GemmBuffers

    if _use_pair:

        @fx.struct
        class PairGemmBuffers:
            region: fx.Array[fx.Int8, _pair_region_bytes, 16]

        @fx.struct
        class PairSharedStorage:
            gemm: PairGemmBuffers
            sorted_lds: fx.Array[fx.Int32, 64, 16]
            sorted_lds_1: fx.Array[fx.Int32, 64, 16]

    _val_per_thr = 16 // elem_bytes  # elements per 128b buffer_load (fp8=16)
    # Scale A-LDS swizzle width with TILE_K so 256B rows stay bank-conflict-free (4,4,4).
    _k_blocks16 = (TILE_K * elem_bytes) // 16
    _swz_bits = _k_blocks16.bit_length() - 1
    _swz_params = (_swz_bits, 4, _swz_bits)
    _thrs_k = TILE_K // _val_per_thr
    _thrs_m = 256 // _thrs_k
    _m_per_wave = _thrs_m // 4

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

    def _gemm_1x4(blk_n, arg_p_input, arg_p_weight, lds, M, expert_id, b_cache_mod=0, use_sched=False):
        """B-first native-fp8 down-projection GEMM with A-gather + LDS ping-pong."""
        tid = gpu.thread_idx.x
        mma_atom, tiled_mma = _make_tiled_mma()

        a_tensor = fx.rocdl.make_buffer_tensor(
            arg_p_input, max_size=False, num_records_bytes=fx.Int64(M) * fx.Int64(K) * fx.Int64(elem_bytes)
        )
        b_tensor = fx.rocdl.make_buffer_tensor(arg_p_weight, max_size=False)

        _use_a_dma = bool(use_mfma128 and (K // TILE_K) >= 2 and (BM * TILE_K) % 4096 == 0)

        a_size_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((BM, K), (K, 1))), max_size=False
        )
        a_tile = fx.flat_divide(a_size_buf, fx.make_tile(BM, TILE_K))[None, None, 0, None]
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
        if const_expr(not _use_a_dma):
            a_mem_cp_g2r = fx.make_tiled_copy(buf_cp_atom_r, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K))
            cp_atom_sortid_a = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
            tiled_copy_sortid_a = fx.make_tiled_copy(
                cp_atom_sortid_a,
                fx.make_layout(((_thrs_k, _m_per_wave, 4), 1), ((0, 1, _m_per_wave), 0)),
                fx.make_tile(_thrs_m),
            )
            a_index_frag = fxh.read_sorted_index(tiled_copy_sortid_a, tid, lds.sorted_lds, BM)
            a_idx = fxh.make_tensor_with_index(a_tensor, BM, TILE_K, a_index_frag, a_mem_cp_g2r, tid, TOPK)
            a_mem_thr = a_mem_cp_g2r.get_slice(tid).partition_S(a_tile)
            a_cp_frag = fx.make_fragment_like(a_mem_thr[None, None, None, 0])
            if const_expr(not _sep_sorted_lds):
                gpu.barrier()  # sorted_lds reads done before overwriting with A tile

        swz = fx.SwizzleType.get(*_swz_params)
        uni_cp_atom = fx.make_copy_atom(fx.UniversalCopy128b(), in_t)
        a_lds_bufs = []
        a_lds_w_bufs = []
        a_lds_r_bufs = []
        a_frag_bufs = []
        a_frag_retile_bufs = []
        for _buf_ptr in (lds.gemm.region.ptr, lds.gemm.region.ptr + a_lds_bytes):
            a_lds = fx.make_view(
                fx.recast_iter(in_t, _buf_ptr),
                fx.make_composed_layout(fx.static(swz), fx.make_ordered_layout((BM, TILE_K), order=(1, 0))),
            )
            a_lds_bufs.append(a_lds)
            if const_expr(not _use_a_dma):
                a_r2s = fx.make_tiled_copy(uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)).get_slice(tid)
                a_lds_w_bufs.append(a_r2s.partition_D(a_lds))
            a_lds_r_bufs.append(fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid).partition_S(a_lds))
            a_frag = tiled_mma.make_fragment_B(a_lds)
            a_frag_bufs.append(a_frag)
            a_frag_retile_bufs.append(fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid).retile(a_frag))
        if const_expr(not _use_a_dma):
            a_cp_frag_bufs = [a_cp_frag, fx.make_fragment_like(a_mem_thr[None, None, None, 0])]
            a_cp_frag_retile_bufs = [
                fx.make_tiled_copy(uni_cp_atom, g2r_tv_layout, fx.make_tile(_thrs_m, TILE_K)).get_slice(tid).retile(f)
                for f in a_cp_frag_bufs
            ]

        # B (weight): single tile per block; global->register, prefetched one K-tile
        # ahead into a ping-pong pair of fragments.
        _ki_reps = TILE_K // 64  # 64-byte K super-steps per tile
        if const_expr(is_int4):
            # W4A8: packed-int4 weight via the ki-correct loader (load_weight_int4_frag).
            # Read as i32 dwords (align-4) so each buffer_load pulls 4 packed bytes.
            _w_i8_iter = fx.get_iter(arg_p_weight)
            _w_i32_ptr = fx.PointerType.get(fx.Int32.ir_type, _w_i8_iter.memspace, 4)
            b_raw = fx.rocdl.make_buffer_tensor(
                fx.make_view(
                    fx.recast_iter(_w_i32_ptr, _w_i8_iter),
                    fx.make_layout((experts * N * (K // 2) // 4,), (1,)),
                ),
                max_size=False,
            )
            b_layout_i4 = fxh.make_preshuffle_b_layout_int4(N, K)
            _expert_off = expert_id * fx.Int32((N * K) // 8)  # dwords per expert slab
            _col_base = blk_n * fx.Int32(contiguous_n)
            _wfake = fx.rocdl.make_buffer_tensor(
                fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((contiguous_n, TILE_K), (TILE_K, 1))),
                max_size=False,
            )
            _wtile = fx.flat_divide(_wfake, fx.make_tile(contiguous_n, TILE_K))[None, None, 0, 0]
            b_frag_bufs = [tiled_mma.make_fragment_A(_wtile) for _ in range(2)]
            _b_loads_per_tile = 0  # int4 loads are scalar buffer reads, not prefetched dwordx4
        else:
            b_tile = fx.flat_divide(b_tensor, fx.make_tile(contiguous_n, TILE_K))[None, None, blk_n, None]
            b_g2r = fx.make_tiled_copy_A(buf_cp_atom_r, tiled_mma).get_slice(tid)
            b_g2r_s = b_g2r.partition_S(b_tile)
            b_frag_bufs = [tiled_mma.make_fragment_A(b_tile[None, None, 0]) for _ in range(2)]
            b_ret_bufs = [b_g2r.retile(f) for f in b_frag_bufs]

            _b_loads_per_tile = fx.size(fx.get_shape(b_frag_bufs[0])).to_py_value() // _val_per_thr

        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((contiguous_n, BM), (BM, 1))), max_size=False
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(contiguous_n, BM))[None, None, 0, 0]
        c_frag = tiled_mma.make_fragment_C(c_fake)
        if const_expr(_use_a_dma):
            reg.register_place(c_frag, reg.rocdl.AGPR32, start_idx=0)
        c_frag.fill(0)

        k_iters = TILE_K // MFMA_K if use_mfma128 else TILE_K // (2 * MFMA_K)
        num_tiles = K // TILE_K

        def _load_gmem(kb, s):
            a_idx.copy(buf_cp_atom_r, kb, a_cp_frag_bufs[s])
            if const_expr(is_int4):
                fxh.load_weight_int4_frag(b_raw, b_layout_i4, b_frag_bufs[s], _expert_off, _col_base, kb, tid, _ki_reps)
            else:
                fx.copy(buf_cp_atom_r, b_g2r_s[None, None, None, kb], b_ret_bufs[s])

        def _write_a_lds(s):
            fx.copy(uni_cp_atom, a_cp_frag_retile_bufs[s], a_lds_w_bufs[s])

        def _read_a_lds(s):
            for ki in range_constexpr(k_iters):
                fx.copy(uni_cp_atom, a_lds_r_bufs[s][None, None, ki], a_frag_retile_bufs[s][None, None, ki])

        _m_reps = fxh.reps(c_frag, 1)
        _n_reps = fxh.reps(c_frag, 2)

        # gemm2 keeps the explicit mma_atom_call loop: no single fx.gemm
        # traversal_order wins across dtypes. At the official big shape
        # kmn_serpentine matches the loop for fp8 (10.16 vs 10.23ms) but costs int4
        # 6.4% (10.85 vs 10.20), while knm wins int4 8.2% (9.36) and costs fp8 5.0%
        # (10.74). The loop is best-or-near-best on every cell, so it stays.
        def _mfma(s):
            for ki in range_constexpr(k_iters):
                for n in range_constexpr(_n_reps):
                    for m in range_constexpr(_m_reps):
                        for k in range_constexpr(2):
                            fx.mma_atom_call(
                                mma_atom,
                                c_frag[None, m, n],
                                b_frag_bufs[s][None, m, (k, ki)],
                                a_frag_bufs[s][None, n, (k, ki)],
                                c_frag[None, m, n],
                            )

        if const_expr(use_mfma128 and num_tiles >= 2):
            # CDNA4 gfx950 MFMA_Scale(16, 16, 128) runs at 2x FP8 rate over 16x16x32.
            # Double-buffer B one full ki ahead (512 cyc of MFMA latency hiding) over a
            # rolled 2-step A-LDS ping-pong with one barrier per K-tile.
            def _load_b_ki128(kb_v, ki_v, slot):
                fx.copy(buf_cp_atom_b, b_g2r_s[None, None, ki_v, kb_v], b_ret_bufs[slot][None, None, 0])

            def _read_a_ki128(lds_s, ki_v):
                fx.copy(uni_cp_atom, a_lds_r_bufs[lds_s][None, None, ki_v], a_frag_retile_bufs[0][None, None, 0])

            def _mfma_ki128(slot):
                fx.gemm(
                    tiled_mma,
                    c_frag,
                    b_frag_bufs[slot][None, None, 0],
                    a_frag_bufs[0][None, None, 0],
                    c_frag,
                )

            _a_vmem = (BM * TILE_K) // (256 * 16)
            _b_vmem_ki = _m_reps * 2
            _a_dsrd_ki = _n_reps * 2
            _mfma_ki_cnt = _m_reps * _n_reps

            if const_expr(_use_a_dma):
                # Async A-DMA + 2-slot A-fragment ring + 4-VGPR LDS base offsets
                # keep register usage <=168 (3w/SIMD on CDNA4).
                _rows_per_wave_pass = 1024 // TILE_K
                _rows_per_pass = 4 * _rows_per_wave_pass
                _n_dma = BM // _rows_per_pass
                _a_i8_ptr = fx.recast_iter(fx.Int8, fx.get_iter(arg_p_input))
                _a_flat = fx.rocdl.make_buffer_tensor(
                    fx.make_view(_a_i8_ptr, fx.make_layout(65536 * K, 1)),
                    max_size=False,
                    num_records_bytes=fx.Int64(M) * fx.Int64(K),
                )
                _a_flat_div = fx.logical_divide(_a_flat, fx.make_layout(1, 1))
                _dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
                _i8s = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 512)
                _sA_base_i8 = fx.recast_iter(_i8s, lds.gemm.region.ptr)
                _wave_s = fx.Int32(rocdl.readfirstlane(fxh.T.i32, (tid // fx.Int32(64)).ir_value()))
                _sA_wave_i8 = fx.add_offset(_sA_base_i8, _wave_s * fx.Int32(1024))
                _lane = tid % fx.Int32(64)
                _lane_m16 = _lane % fx.Int32(16)
                _lane_d16 = _lane // fx.Int32(16)
                _lds_local_row = _lane // fx.Int32(_k_blocks16)
                _lds_col_16b = _lane % fx.Int32(_k_blocks16)
                _row_in_pass = _wave_s * fx.Int32(_rows_per_wave_pass) + _lds_local_row
                _swz_col_byte = (_lds_col_16b ^ (_row_in_pass & fx.Int32(_k_blocks16 - 1))) * fx.Int32(16)
                _sorted_view = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
                _a_dma_voffs = []
                for _p in range_constexpr(_n_dma):
                    _packed = _sorted_view[fx.Int32(_p * _rows_per_pass) + _row_in_pass]
                    _tok = _packed & fx.Int32(0xFFFFFF)
                    _slot = (_packed >> fx.Int32(24)) & fx.Int32(0xFF)
                    _a_dma_voffs.append((_tok * fx.Int32(TOPK) + _slot) * fx.Int32(K) + _swz_col_byte)
                if const_expr(not _sep_sorted_lds):
                    gpu.barrier()

                # Precompute 2*k_iters base i32 LDS offsets (4 VGPRs for TILE_K=256);
                # n_rep and ping/pong slot become static ds_read_b128 immediate offsets.
                _sA_i32 = fx.recast_iter(fx.Int32, lds.gemm.region.ptr)
                _lds_rd128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
                _a_lds_base_ptrs = []
                _swz_mask = fx.Int32(_k_blocks16 - 1)
                _row_i32 = _lane_m16 * fx.Int32(TILE_K // 4)
                for _ki in range_constexpr(k_iters):
                    _pair = []
                    for _h in range_constexpr(2):
                        _c16 = fx.Int32(_ki * 8 + _h) + _lane_d16 * fx.Int32(2)
                        _sc16 = _c16 ^ (_lane_m16 & _swz_mask)
                        _pair.append(fx.add_offset(_sA_i32, _row_i32 + _sc16 * fx.Int32(4)))
                    _a_lds_base_ptrs.append(_pair)
                _n_step_i32 = (16 * TILE_K) // 4
                _slot_step_i32 = a_lds_bytes // 4

                def _read_a_n(lds_s, ki_v, n_v):
                    _imm = lds_s * _slot_step_i32 + n_v * _n_step_i32
                    _lo_t = fx.make_rmem_tensor(4, fx.Int32)
                    _hi_t = fx.make_rmem_tensor(4, fx.Int32)
                    fx.copy(
                        _lds_rd128,
                        fx.make_view(fx.add_offset(_a_lds_base_ptrs[ki_v][0], fx.Int32(_imm)), fx.make_layout(4, 1)),
                        _lo_t,
                    )
                    fx.copy(
                        _lds_rd128,
                        fx.make_view(fx.add_offset(_a_lds_base_ptrs[ki_v][1], fx.Int32(_imm)), fx.make_layout(4, 1)),
                        _hi_t,
                    )
                    return _lo_t.load().shuffle(_hi_t.load(), [0, 1, 2, 3, 4, 5, 6, 7])

                def _dma_a_lds(kb_v, lds_s):
                    _lds_p = fx.add_offset(_sA_wave_i8, fx.Int32(lds_s * a_lds_bytes))
                    _soff = fx.Int32(rocdl.readfirstlane(fxh.T.i32, (kb_v * fx.Int32(TILE_K)).ir_value()))
                    for _p in range_constexpr(_n_dma):
                        if const_expr(_p > 0):
                            _lds_p = fx.add_offset(_lds_p, fx.Int32(4096))
                        _dst = fx.make_view(_lds_p, fx.make_layout(1, 1))
                        _src = fx.slice(_a_flat_div, (None, _a_dma_voffs[_p]))
                        fx.copy(_dma_atom, _src, _dst, soffset=_soff)
                    rocdl.asyncmark()

                def _sched_ki_dma(has_b_next, has_a_dma):
                    # Front-load A-DMA and B-loads into the first half of the MFMAs and
                    # prefetch ds_read(n+1) ahead of n's MFMAs so tail MFMAs run stall-free.
                    vmem_tot = (_b_vmem_ki if has_b_next else 0) + (_a_vmem if has_a_dma else 0)
                    dsrd_tot = _a_dsrd_ki
                    mfma_tot = _mfma_ki_cnt
                    # Prefetch n=0 A-LDS + first VMEM batch before MFMA 0.
                    d_pre = min(2, dsrd_tot)
                    v_pre = min(4, vmem_tot)
                    if const_expr(d_pre > 0):
                        rocdl.sched_dsrd(d_pre)
                    if const_expr(v_pre > 0):
                        rocdl.sched_vmem(v_pre)
                    d_rem = dsrd_tot - d_pre
                    v_rem = vmem_tot - v_pre
                    v_window = max(1, mfma_tot // 2)
                    d_window = max(1, mfma_tot - _m_reps)
                    v_issued = 0
                    d_issued = 0
                    for idx in range_constexpr(mfma_tot):
                        rocdl.sched_mfma(1)
                        if const_expr(d_issued < d_rem and idx < d_window):
                            d_target = ((idx + 1) * d_rem + d_window - 1) // d_window
                            if const_expr(d_target > d_issued):
                                rocdl.sched_dsrd(d_target - d_issued)
                                d_issued = d_target
                        if const_expr(v_issued < v_rem and idx < v_window):
                            v_target = ((idx + 1) * v_rem + v_window - 1) // v_window
                            if const_expr(v_target > v_issued):
                                rocdl.sched_vmem(v_target - v_issued)
                                v_issued = v_target
                    if const_expr(d_issued < d_rem):
                        rocdl.sched_dsrd(d_rem - d_issued)
                    if const_expr(v_issued < v_rem):
                        rocdl.sched_vmem(v_rem - v_issued)
                    rocdl.sched_barrier(0)

                def _tile_step_128_dma(kb_v, cur, nxt, has_next, b_cur_init):
                    for ki in range_constexpr(k_iters):
                        cs = (b_cur_init + ki) % 2
                        ns = (cs + 1) % 2
                        _do_a_dma = (ki == 0) and has_next
                        _do_b_next = (ki + 1 < k_iters) or has_next
                        if const_expr(_do_a_dma):
                            _dma_a_lds(kb_v + fx.Int32(1), nxt)
                        if const_expr(ki + 1 < k_iters):
                            _load_b_ki128(kb_v, ki + 1, ns)
                        elif const_expr(has_next):
                            _load_b_ki128(kb_v + fx.Int32(1), 0, ns)
                        # Stream A across n_reps via a 2-slot ring (16 VGPRs vs 32).
                        a_cur = _read_a_n(cur, ki, 0)
                        for n in range_constexpr(_n_reps):
                            if const_expr(n + 1 < _n_reps):
                                a_nxt = _read_a_n(cur, ki, n + 1)
                            for m in range_constexpr(_m_reps):
                                b_v = b_frag_bufs[cs][None, m, 0].load().bitcast(fx.Int32)
                                c_in = c_frag[None, m, n].load()
                                c_out_v = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                    fxh.T.vec(4, fxh.T.f32),
                                    [b_v.ir_value(), a_cur.ir_value(), c_in.ir_value(), 0, 0, 0, 0, 0, 0],
                                )
                                c_frag[None, m, n].store(fxh.Vec(c_out_v, dtype=fx.Float32))
                            if const_expr(n + 1 < _n_reps):
                                a_cur = a_nxt
                        _sched_ki_dma(_do_b_next, _do_a_dma)
                    if const_expr(has_next):
                        rocdl.wait_asyncmark(0)
                        gpu.barrier()

                _dma_a_lds(fx.Int32(0), 0)
                _load_b_ki128(fx.Int32(0), 0, 0)
                rocdl.wait_asyncmark(0)
                gpu.barrier()

                pairs = (num_tiles - 1) // 2
                for p in range(0, pairs, 1):
                    kb0 = fx.Int32(p) * fx.Int32(2)
                    _tile_step_128_dma(kb0, 0, 1, True, 0)
                    _tile_step_128_dma(kb0 + fx.Int32(1), 1, 0, True, k_iters % 2)
                rem_start = pairs * 2
                if const_expr((num_tiles - 1) % 2 == 1):
                    _tile_step_128_dma(fx.Int32(rem_start), 0, 1, True, 0)
                    _tile_step_128_dma(fx.Int32(rem_start + 1), 1, 0, False, k_iters % 2)
                else:
                    _tile_step_128_dma(fx.Int32(rem_start), 0, 1, False, 0)
                return c_frag

            def _write_a_lds_s0(lds_s):
                fx.copy(uni_cp_atom, a_cp_frag_retile_bufs[0], a_lds_w_bufs[lds_s])

            def _sched_tile(has_next):
                mfma_tot = k_iters * _mfma_ki_cnt
                vmem_tot = k_iters * _b_vmem_ki + (_a_vmem if has_next else 0)
                dsrd_tot = k_iters * _a_dsrd_ki
                dswr_tot = _a_vmem if has_next else 0
                v_pre = min(4, vmem_tot)
                d_pre = min(4, dsrd_tot)
                if const_expr(v_pre > 0):
                    rocdl.sched_vmem(v_pre)
                if const_expr(d_pre > 0):
                    rocdl.sched_dsrd(d_pre)
                v_rem = vmem_tot - v_pre
                d_rem = dsrd_tot - d_pre
                v_issued = 0
                d_issued = 0
                w_issued = 0
                dswr_start = max(0, mfma_tot - dswr_tot - 2)
                for idx in range_constexpr(mfma_tot):
                    rocdl.sched_mfma(1)
                    d_target = ((idx + 1) * d_rem + mfma_tot - 1) // mfma_tot
                    if const_expr(d_target > d_issued):
                        rocdl.sched_dsrd(d_target - d_issued)
                        d_issued = d_target
                    v_target = ((idx + 1) * v_rem + mfma_tot - 1) // mfma_tot
                    if const_expr(v_target > v_issued):
                        rocdl.sched_vmem(v_target - v_issued)
                        v_issued = v_target
                    if const_expr(w_issued < dswr_tot and idx >= dswr_start):
                        rocdl.sched_dswr(1)
                        w_issued += 1
                if const_expr(w_issued < dswr_tot):
                    rocdl.sched_dswr(dswr_tot - w_issued)
                rocdl.sched_barrier(0)

            def _tile_step_128(kb_v, cur, nxt, has_next, b_cur_init):
                if const_expr(use_sched and has_next):
                    a_idx.copy(buf_cp_atom_r, kb_v + fx.Int32(1), a_cp_frag_bufs[0])
                for ki in range_constexpr(k_iters):
                    cs = (b_cur_init + ki) % 2
                    ns = (cs + 1) % 2
                    _read_a_ki128(cur, ki)
                    if const_expr((not use_sched) and ki == 0 and has_next):
                        a_idx.copy(buf_cp_atom_r, kb_v + fx.Int32(1), a_cp_frag_bufs[0])
                    if const_expr(ki + 1 < k_iters):
                        _load_b_ki128(kb_v, ki + 1, ns)
                    elif const_expr(has_next):
                        _load_b_ki128(kb_v + fx.Int32(1), 0, ns)
                    _mfma_ki128(cs)
                if const_expr(has_next):
                    _write_a_lds_s0(nxt)
                if const_expr(use_sched):
                    _sched_tile(has_next)
                if const_expr(has_next):
                    gpu.barrier()

            a_idx.copy(buf_cp_atom_r, fx.Int32(0), a_cp_frag_bufs[0])
            _load_b_ki128(fx.Int32(0), 0, 0)
            _write_a_lds_s0(0)
            gpu.barrier()

            pairs = (num_tiles - 1) // 2
            for p in range(0, pairs, 1):
                kb0 = fx.Int32(p) * fx.Int32(2)
                _tile_step_128(kb0, 0, 1, True, 0)
                _tile_step_128(kb0 + fx.Int32(1), 1, 0, True, k_iters % 2)
            rem_start = pairs * 2
            if const_expr((num_tiles - 1) % 2 == 1):
                _tile_step_128(fx.Int32(rem_start), 0, 1, True, 0)
                _tile_step_128(fx.Int32(rem_start + 1), 1, 0, False, k_iters % 2)
            else:
                _tile_step_128(fx.Int32(rem_start), 0, 1, False, 0)
            return c_frag

        if const_expr(use_mfma128):
            a_idx.copy(buf_cp_atom_r, fx.Int32(0), a_cp_frag_bufs[0])
            fx.copy(buf_cp_atom_b, b_g2r_s[None, None, None, 0], b_ret_bufs[0])
            _write_a_lds(0)
            gpu.barrier()
            _read_a_lds(0)
            fx.gemm(tiled_mma, c_frag, b_frag_bufs[0], a_frag_bufs[0], c_frag)
            return c_frag

        # CDNA3 / int8 / int8smooth TILE_K >= 256 (k_iters >= 4, even): stream B in a
        # 2-slot ki ring and A-LDS in a 1-slot fragment over a rolled 2-step A-LDS
        # ping-pong (160-162 VGPR = 3 blocks/CU, 1 barrier/tile).
        if const_expr(is_int4 or num_tiles < 2 or k_iters < 4 or k_iters % 2 != 0):
            for iv in range(0, num_tiles, 1):
                kb = fx.Int32(iv)
                _load_gmem(kb, 0)
                rocdl.s_waitcnt(vmcnt=_b_loads_per_tile)
                gpu.barrier()  # WAR: all waves finished reading the prior tile's A-LDS
                _write_a_lds(0)
                gpu.barrier()  # RAW: A-LDS write visible before the read below
                _read_a_lds(0)
                _mfma(0)
            return c_frag

        b_ki_frags = [fx.make_fragment_like(b_frag_bufs[0][None, None, (None, 0)]) for _ in range_constexpr(2)]
        b_ki_rets = [b_g2r.retile(f)[None, None, 0] for f in b_ki_frags]
        _a_r_copy = fx.make_tiled_copy_B(uni_cp_atom, tiled_mma).get_slice(tid)
        a_ki_frag = fx.make_fragment_like(a_frag_bufs[0][None, None, (None, 0)])
        a_ki_ret = _a_r_copy.retile(a_ki_frag)[None, None, 0]

        def _load_b_ki(kb_v, ki_v, slot):
            fx.copy(buf_cp_atom_r, b_g2r_s[None, None, ki_v, kb_v], b_ki_rets[slot])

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
                            c_frag[None, m, n],
                            b_ki_frags[slot][None, m, k],
                            a_ki_frag[None, n, k],
                            c_frag[None, m, n],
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
                _mfma_ki(cs)
            if const_expr(has_next):
                _write_a_lds_s0(nxt)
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
        return c_frag

    _gemm_1x4 = ASTRewriter.transform(_gemm_1x4)

    def _dequant_to_out_frag(
        c_frag, tid, expert_id, blk_n, asc_idx, M, arg_scale_w, arg_scale_x, e_idx, arg_sorted_weights
    ):
        # Fused ptpc dequant + routed weight + out_elem conversion: reads AGPR/VGPR
        # accumulator once and writes out_frag directly (avoids AGPR write-back roundtrip).
        round_bit = fx.Uint32(0x8000)
        m_reps = fxh.reps(c_frag, 1)
        n_reps = fxh.reps(c_frag, 2)
        out_frag = fx.make_fragment_like(c_frag, dtype=out_elem)
        sw_ptr = fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_w))
        scale_w_view = fx.make_view(sw_ptr + expert_id * N + blk_n * contiguous_n, fx.make_layout(contiguous_n, 1))
        scale_w = fx.rocdl.make_buffer_tensor(scale_w_view, max_size=False)
        cp_atom_scale = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        scale_copy = fx.make_tiled_copy(
            cp_atom_scale, fx.make_layout(((16, 4, 4), 4), ((0, 4, 16), 1)), fx.make_tile(64)
        )
        sw_thr = scale_copy.get_slice(tid).partition_S(scale_w)
        w_scale = fx.make_fragment_like(sw_thr)
        fx.copy(cp_atom_scale, sw_thr, w_scale)

        if const_expr(doweight_stage2):
            tw_frag = fxh.load_sorted_weight_frag(arg_sorted_weights, e_idx, BM, tid)

        tokens = M // TOPK
        a_scale_tensor = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.recast_iter(fx.Float32, fx.get_iter(arg_scale_x)), fx.make_layout(M, 1)),
            max_size=False,
            num_records_bytes=fx.Int64(M) * 4,
        )
        # Issue all a_scale buffer loads up front so VMEM batches them together.
        a_sc_raw = []
        a_sc_valid = []
        for n in range_constexpr(n_reps):
            packed = asc_idx[0, n]
            tok = packed & 0xFFFFFF
            slot = packed >> 24
            valid = tok < fx.Int32(tokens)
            row = valid.select(tok * fx.Int32(TOPK) + slot, fx.Int32(0))
            a_sc_valid.append(valid)
            a_sc_raw.append(a_scale_tensor[row])

        a_sc_n = []
        for n in range_constexpr(n_reps):
            sc = a_sc_valid[n].select(a_sc_raw[n], fx.Float32(0.0))
            if const_expr(doweight_stage2):
                sc = sc * tw_frag[0, n]
            a_sc_n.append(sc)

        for m in range_constexpr(m_reps):
            sw_v = w_scale[None, m].load()
            for n in range_constexpr(n_reps):
                a_sc = a_sc_n[n]
                c = c_frag[None, m, n].load()
                items = []
                for v in range_constexpr(4):
                    cv = c[v].to(fx.Float32) if const_expr(is_int8) else c[v]
                    items.append(cv * sw_v[v] * a_sc)
                acc = fxh.Vec.from_elements(items, fx.Float32)
                if const_expr(out_is_f32):
                    pass
                elif const_expr(out_is_bf16 and use_mfma128):
                    acc = acc.to(fx.BFloat16)
                elif const_expr(out_is_bf16):
                    acc = ((acc.bitcast(fx.Uint32) + round_bit) >> 16).to(fx.Uint16).bitcast(fx.BFloat16)
                else:
                    acc = acc.to(out_elem)
                out_frag[None, m, n].store(acc)
        return out_frag

    _dequant_to_out_frag = ASTRewriter.transform(_dequant_to_out_frag)

    def _make_kernel(b_cache_mod=0, use_xcd=False, use_sched=False):
        @flyc.kernel
        def moe_gemm2(
            arg_out: fx.Tensor,
            arg_x: fx.Tensor,
            arg_w: fx.Tensor,
            arg_scale_x: fx.Tensor,
            arg_scale_w: fx.Tensor,
            arg_sorted_token_ids: fx.Tensor,
            arg_expert_ids: fx.Tensor,
            arg_sorted_weights: fx.Tensor,
            arg_num_valid_ids: fx.Tensor,
            i32_tokens_in: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            tid = gpu.thread_idx.x
            tokens = i32_tokens_in
            M = tokens * fx.Int32(TOPK)

            in_ptr = fx.recast_iter(in_t, fx.get_iter(arg_x))
            # A2 is [tokens, topk, inter(K)] flattened. The A-gather decodes (token, slot),
            # so the view MUST be rank-3; a rank-2 view drops the slot and reads slot-0 of
            # every token. Row = token*topk + slot.
            arg_p_input = fx.make_view(
                in_ptr,
                fx.make_layout((tokens, fx.Int32(TOPK), fx.Int32(K)), (fx.Int32(TOPK * K), fx.Int32(K), 1)),
            )

            num_valid_id = fxh.view_as_torch_tensor(fx.get_iter(arg_num_valid_ids), (1,), fx.Int32)[0]
            blk_n = gpu.block_idx.x
            e_idx = gpu.block_idx.y
            if const_expr(use_xcd):
                _gx = fx.Int32(N // contiguous_n)
                _lin = e_idx * _gx + blk_n
                _valid_gy = (num_valid_id + fx.Int32(BM - 1)) // fx.Int32(BM)
                _nwgs = _gx * _valid_gy
                _in_bounds = _lin < _nwgs
            else:
                _in_bounds = e_idx * fx.Int32(BM) < num_valid_id

            if _in_bounds:
                if const_expr(use_xcd):
                    # M-chunked disjoint-N XCD remap: lock-steps XCDs on one M-chunk for
                    # MALL A2 reuse while keeping per-XCD disjoint N-tiles (0 cross-XCD atomics).
                    _nxcd = fx.Int32(8)
                    _gm_py = 2 if (N // contiguous_n) % 4 == 0 else (4 if (N // contiguous_n) % 2 == 0 else 8)
                    _gm = fx.Int32(_gm_py)
                    _chunk_wgs = _gm * _gx
                    _cid = _lin // _chunk_wgs
                    _m0 = _cid * _gm
                    _rem_m_raw = _valid_gy - _m0
                    _rem_m = _gm if _gm < _rem_m_raw else _rem_m_raw
                    _cwgs = _rem_m * _gx
                    _in_c = _lin - _cid * _chunk_wgs
                    _q = _cwgs // _nxcd
                    _r = _cwgs % _nxcd
                    _xcd = _in_c % _nxcd
                    _in_xcd = _in_c // _nxcd
                    _clip = _xcd if _xcd < _r else _r
                    _wgid = _xcd * _q + _clip + _in_xcd
                    if const_expr(_gm_py == 2):
                        _full = _rem_m == fx.Int32(2)
                        blk_n = _full.select(_wgid >> fx.Int32(1), _wgid)
                        e_idx = _m0 + _full.select(_wgid & fx.Int32(1), fx.Int32(0))
                    else:
                        blk_n = _wgid // _rem_m
                        e_idx = _m0 + (_wgid % _rem_m)
                lds = fx.SharedAllocator().allocate(SharedStorage)
                lds.sorted_lds = lds.sorted_lds.peek()
                lds.gemm = lds.gemm.peek()

                arg_p_sorted_ids = fx.make_view(
                    fx.recast_iter(fx.Int32, fx.get_iter(arg_sorted_token_ids) + e_idx * fx.Int32(BM)),
                    fx.make_layout(BM, 1),
                )
                expert_id = fxh.view_as_torch_tensor(fx.get_iter(arg_expert_ids), (1,), fx.Int32)[e_idx]

                w_ptr = fx.recast_iter(in_t, fx.get_iter(arg_w))
                if const_expr(is_int4):
                    # Packed-int4: raw byte view; the ki-correct loader indexes per-expert.
                    arg_p_weight = fx.make_view(w_ptr, fx.make_layout((experts * N * (K // 2),), (1,)))
                else:
                    arg_p_weight = fxh.make_weight_view(w_ptr, expert_id, N, K)

                # Seed sorted ids into LDS (A-gather + output scatter index).
                sorted_ids_buf = fx.rocdl.make_buffer_tensor(arg_p_sorted_ids, max_size=False)
                if tid < fx.Int32(BM):
                    lds_view = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
                    lds_view[tid] = sorted_ids_buf[tid]
                gpu.barrier()

                # Output: reduce -> [tokens*topk, model_dim] buffer for BufferCopy128b
                # stores; atomic -> rank-2 [tokens, model_dim] buffer resource (scatter via
                # buffer_atomic_add at explicit element indices; out_tensor supplies shape).
                out_atomic_rsrc = None
                if const_expr(accumulate):
                    out_atomic_rsrc = fx.rocdl.get_buffer_rsrc(
                        fx.get_iter(
                            fx.rocdl.make_buffer_tensor(
                                arg_out,
                                max_size=False,
                                num_records_bytes=(fx.Int64(tokens) * fx.Int64(N * out_bytes)),
                            )
                        )
                    )
                    arg_p_output = fx.make_view(
                        fx.recast_iter(out_elem, fx.get_iter(arg_out)),
                        fx.make_layout((tokens, fx.Int32(N)), (fx.Int32(N), 1)),
                    )
                else:
                    arg_p_output = fx.make_view(
                        fx.recast_iter(out_elem, fx.get_iter(arg_out)),
                        fx.make_layout((tokens, fx.Int32(TOPK), fx.Int32(N)), (fx.Int32(TOPK * N), fx.Int32(N), 1)),
                    )
                out_tensor = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)
                _c_vec = 128 // out_elem.width  # values per 128b atom (f16/bf16=8, f32=4)
                # BUG GUARD (#2): CShuffle read/scatter TV layout MUST be CHANNEL-MAJOR --
                # the 32 lanes each walk _e_vec contiguous channels of ONE row (max
                # coalescing); a row-major lane map straddles 16 rows/wave and destroys
                # atomic coalescing (4x traffic).
                _cshuffle_nlane = 32
                _n_row_thr = 256 // _cshuffle_nlane  # 8 threads on the row (token) dim
                # BUG GUARD (#1): e_vec MUST be NARROW (2) on the atomic path --
                # _buffer_atomic_pk emits ONE pk-pair/instruction, so e_vec=2 keeps the 32
                # lanes on 64 CONTIGUOUS channels; wider strides pairs apart -> uncoalesced
                # atomics (4.25x TCC_ATOMIC, 4.8x regression). reduce -> 8 when
                # contiguous_n%256==0 (wide coalesced store), else 2.
                if const_expr(accumulate):
                    _e_vec = 2
                else:
                    _e_vec = _c_vec if (contiguous_n % (_cshuffle_nlane * _c_vec) == 0) else 2
                _n_chan_tile = _cshuffle_nlane * _e_vec  # contiguous channels per copy tile
                assert (
                    contiguous_n % _n_chan_tile == 0
                ), f"tile_n={contiguous_n} must be a multiple of {_n_chan_tile} (32 lanes x {_e_vec} chan)"
                assert (
                    BM % _n_row_thr == 0
                ), f"tile_m={BM} must be a multiple of {_n_row_thr} for the channel-major epilogue"
                # Copy atoms sized to _e_vec (full 128b vector, or a narrower atom for e_vec==2).
                _epi_bits = _e_vec * out_elem.width
                _buf_atom_ctor = {
                    16: fx.rocdl.BufferCopy16b,
                    32: fx.rocdl.BufferCopy32b,
                    64: fx.rocdl.BufferCopy64b,
                    128: fx.rocdl.BufferCopy128b,
                }[_epi_bits]
                _uni_atom_ctor = {
                    16: fx.UniversalCopy16b,
                    32: fx.UniversalCopy32b,
                    64: fx.UniversalCopy64b,
                    128: fx.UniversalCopy128b,
                }[_epi_bits]
                _out_store_cache_mod = 2 if (use_mfma128 and not accumulate) else 0
                buf_atom_w128 = fx.make_copy_atom(_buf_atom_ctor(_out_store_cache_mod), out_elem)
                # tile = (rows=_n_row_thr, cols=_n_chan_tile); each lane steps e_vec columns,
                # each row-thr one row (channel-major, per BUG GUARD #2 above).
                c_rw_copy = fx.make_tiled_copy(
                    buf_atom_w128,
                    fx.make_layout(
                        ((_cshuffle_nlane, _n_row_thr), _e_vec),
                        ((_n_row_thr * _e_vec, 1), _n_row_thr),
                    ),
                    fx.make_tile(_n_row_thr, _n_chan_tile),
                )
                # Row (token) index copy: same row mapping as c_rw_copy; only the row-thread
                # part of tid selects the row, the 32 channel-lanes share it (stride 0).
                c_index_copy = fx.make_tiled_copy(
                    fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                    fx.make_layout(((_cshuffle_nlane, _n_row_thr), 1), ((0, 1), 0)),
                    fx.make_tile(_n_row_thr),
                )
                asc_index_copy = fx.make_tiled_copy(
                    fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                    fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                    fx.make_tile(16),
                )
                asc_lds = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
                if const_expr(not _sep_sorted_lds):
                    c_out_index_frag = fxh.read_sorted_index(c_index_copy, tid, lds.sorted_lds, BM)
                    c_out = fxh.make_tensor_with_index(
                        out_tensor, BM, contiguous_n, c_out_index_frag, c_rw_copy, tid, TOPK, is_read_from_mem=False
                    )
                    asc_thr = asc_index_copy.get_slice(tid).partition_S(asc_lds)
                    asc_idx = fx.make_fragment_like(asc_thr)
                    fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr, asc_idx)

                c_frag = _gemm_1x4(blk_n, arg_p_input, arg_p_weight, lds, M, expert_id, b_cache_mod, use_sched)

                if const_expr(_sep_sorted_lds):
                    asc_thr = asc_index_copy.get_slice(tid).partition_S(asc_lds)
                    asc_idx = fx.make_fragment_like(asc_thr)
                    fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr, asc_idx)

                # Fused dequant + routed weight + out_elem conversion (reads AGPR c_frag once).
                c_out_frag = _dequant_to_out_frag(
                    c_frag, tid, expert_id, blk_n, asc_idx, M, arg_scale_w, arg_scale_x, e_idx, arg_sorted_weights
                )

                if const_expr(_sep_sorted_lds):
                    c_out_index_frag = fxh.read_sorted_index(c_index_copy, tid, lds.sorted_lds, BM)
                    c_out = fxh.make_tensor_with_index(
                        out_tensor, BM, contiguous_n, c_out_index_frag, c_rw_copy, tid, TOPK, is_read_from_mem=False
                    )

                # CShuffle epilogue: stage output to LDS (transpose), read back
                # channel-contiguous, scatter via sorted-id index.
                _, _tiled_mma = _make_tiled_mma()
                cshuf_atom_w = fx.make_copy_atom(fx.UniversalCopy64b(), out_elem)
                cshuf_atom_r = fx.make_copy_atom(_uni_atom_ctor(), out_elem)
                cshuf_ptr = fx.recast_iter(out_elem, lds.gemm.region.ptr)
                if const_expr(_cshuf_pad > 0):
                    lds_c_store = fx.make_view(
                        cshuf_ptr,
                        fx.make_layout((contiguous_n, BM), (1, _cshuf_stride)),
                    )
                    lds_c = fx.make_view(
                        cshuf_ptr,
                        fx.make_layout((BM, contiguous_n), (_cshuf_stride, 1)),
                    )
                else:
                    _log2_vec = 3 if out_bytes == 2 else 2  # 8 (2B) or 4 (4B) elems per 128b
                    _c_swz_b = 4 if contiguous_n >= 256 else 3
                    swz_c = fx.SwizzleType.get(_c_swz_b, _log2_vec, _c_swz_b)
                    lds_c_store = fx.make_view(
                        cshuf_ptr,
                        fx.make_composed_layout(
                            fx.static(swz_c), fx.make_ordered_layout((contiguous_n, BM), order=(0, 1))
                        ),
                    )
                    lds_c = fx.make_view(
                        cshuf_ptr,
                        fx.make_composed_layout(
                            fx.static(swz_c), fx.make_ordered_layout((BM, contiguous_n), order=(1, 0))
                        ),
                    )
                gpu.barrier()
                store_c = fx.make_tiled_copy_C(cshuf_atom_w, _tiled_mma).get_slice(tid)
                fx.copy(cshuf_atom_w, store_c.retile(c_out_frag), store_c.partition_D(lds_c_store))
                gpu.barrier()
                rd = fx.make_fragment_like(c_rw_copy.get_slice(tid).partition_S(lds_c))
                fx.copy(cshuf_atom_r, c_rw_copy.get_slice(tid).partition_S(lds_c), rd)
                if const_expr(not accumulate):
                    c_out.copy(buf_atom_w128, blk_n, rd)
                else:
                    if const_expr(_needs_global_atomic_bf16):
                        _atomic_mode = "pk_global"
                    elif const_expr(out_is_f32):
                        _atomic_mode = "f32"
                    else:
                        _atomic_mode = "pk"
                    c_out.copy(
                        buf_atom_w128,
                        blk_n,
                        rd,
                        atomic=_atomic_mode,
                        atomic_rsrc=out_atomic_rsrc,
                        out_bytes=out_bytes,
                        row_stride=N,
                        row_limit=tokens,
                        atomic_dst=arg_p_output,
                    )

        return moe_gemm2

    def _gemm_pair_1x4(blk_n, arg_p_input, arg_p_weight, lds, M, b_cache_mod=0):
        """Fused 2xM-block (128x256) same-expert GEMM on CDNA4: loads W2 once into
        registers and computes both e0 (a[0:63]) and e1 (a[64:127]) -> 2x less L2 W2 traffic."""
        tid = gpu.thread_idx.x
        _, tiled_mma = _make_tiled_mma()

        b_tensor = fx.rocdl.make_buffer_tensor(arg_p_weight, max_size=False)
        buf_cp_atom_r = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), in_t)
        buf_cp_atom_b = (
            fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_cache_mod), in_t)
            if const_expr(b_cache_mod != 0)
            else buf_cp_atom_r
        )
        b_tile = fx.flat_divide(b_tensor, fx.make_tile(contiguous_n, TILE_K))[None, None, blk_n, None]
        b_g2r = fx.make_tiled_copy_A(buf_cp_atom_r, tiled_mma).get_slice(tid)
        b_g2r_s = b_g2r.partition_S(b_tile)
        b_frag_bufs = [tiled_mma.make_fragment_A(b_tile[None, None, 0]) for _ in range(2)]
        b_ret_bufs = [b_g2r.retile(f) for f in b_frag_bufs]

        c_fake_buf = fx.rocdl.make_buffer_tensor(
            fx.make_view(fx.get_iter(arg_p_input), fx.make_layout((contiguous_n, BM), (BM, 1))), max_size=False
        )
        c_fake = fx.flat_divide(c_fake_buf, fx.make_tile(contiguous_n, BM))[None, None, 0, 0]
        c_frag_0 = tiled_mma.make_fragment_C(c_fake)
        c_frag_1 = tiled_mma.make_fragment_C(c_fake)
        reg.register_place(c_frag_0, reg.rocdl.AGPR32, start_idx=0)
        reg.register_place(c_frag_1, reg.rocdl.AGPR32, start_idx=64)
        c_frag_0.fill(0)
        c_frag_1.fill(0)

        k_iters = TILE_K // MFMA_K
        num_tiles = K // TILE_K
        _m_reps = fxh.reps(c_frag_0, 1)
        _n_reps = fxh.reps(c_frag_0, 2)
        _a_vmem_pair = 2 * ((BM * TILE_K) // (256 * 16))
        _b_vmem_ki = _m_reps * 2
        _a_dsrd_pair = 2 * _n_reps * 2
        _mfma_pair_cnt = 2 * _m_reps * _n_reps

        _rows_per_wave_pass = 1024 // TILE_K
        _rows_per_pass = 4 * _rows_per_wave_pass
        _n_dma = BM // _rows_per_pass
        _a_i8_ptr = fx.recast_iter(fx.Int8, fx.get_iter(arg_p_input))
        _a_flat = fx.rocdl.make_buffer_tensor(
            fx.make_view(_a_i8_ptr, fx.make_layout(65536 * K, 1)),
            max_size=False,
            num_records_bytes=fx.Int64(M) * fx.Int64(K),
        )
        _a_flat_div = fx.logical_divide(_a_flat, fx.make_layout(1, 1))
        _dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
        _i8s = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 512)
        _sA_base_i8 = fx.recast_iter(_i8s, lds.gemm.region.ptr)
        _wave_s = fx.Int32(rocdl.readfirstlane(fxh.T.i32, (tid // fx.Int32(64)).ir_value()))
        _sA_wave_i8 = fx.add_offset(_sA_base_i8, _wave_s * fx.Int32(1024))
        _lane = tid % fx.Int32(64)
        _lane_m16 = _lane % fx.Int32(16)
        _lane_d16 = _lane // fx.Int32(16)
        _lds_local_row = _lane // fx.Int32(_k_blocks16)
        _lds_col_16b = _lane % fx.Int32(_k_blocks16)
        _row_in_pass = _wave_s * fx.Int32(_rows_per_wave_pass) + _lds_local_row
        _swz_col_byte = (_lds_col_16b ^ (_row_in_pass & fx.Int32(_k_blocks16 - 1))) * fx.Int32(16)

        _sorted_v0 = fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))
        _sorted_v1 = fx.make_view(lds.sorted_lds_1.ptr, fx.make_layout(BM, 1))
        _a_voffs_0 = []
        _a_voffs_1 = []
        for _p in range_constexpr(_n_dma):
            _idx = fx.Int32(_p * _rows_per_pass) + _row_in_pass
            _pk0 = _sorted_v0[_idx]
            _pk1 = _sorted_v1[_idx]
            _a_voffs_0.append(
                ((_pk0 & fx.Int32(0xFFFFFF)) * fx.Int32(TOPK) + ((_pk0 >> fx.Int32(24)) & fx.Int32(0xFF))) * fx.Int32(K)
                + _swz_col_byte
            )
            _a_voffs_1.append(
                ((_pk1 & fx.Int32(0xFFFFFF)) * fx.Int32(TOPK) + ((_pk1 >> fx.Int32(24)) & fx.Int32(0xFF))) * fx.Int32(K)
                + _swz_col_byte
            )

        _sA_i32 = fx.recast_iter(fx.Int32, lds.gemm.region.ptr)
        _lds_rd128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        _a_lds_base_ptrs = []
        _swz_mask = fx.Int32(_k_blocks16 - 1)
        _row_i32 = _lane_m16 * fx.Int32(TILE_K // 4)
        for _ki in range_constexpr(k_iters):
            _pair = []
            for _h in range_constexpr(2):
                _c16 = fx.Int32(_ki * 8 + _h) + _lane_d16 * fx.Int32(2)
                _sc16 = _c16 ^ (_lane_m16 & _swz_mask)
                _pair.append(fx.add_offset(_sA_i32, _row_i32 + _sc16 * fx.Int32(4)))
            _a_lds_base_ptrs.append(_pair)
        _n_step_i32 = (16 * TILE_K) // 4
        _half_step_i32 = a_lds_bytes // 4
        _pair_slot_step_i32 = (2 * a_lds_bytes) // 4

        def _read_a_pair(lds_s, ki_v, side, n_v):
            _imm = lds_s * _pair_slot_step_i32 + side * _half_step_i32 + n_v * _n_step_i32
            _lo_t = fx.make_rmem_tensor(4, fx.Int32)
            _hi_t = fx.make_rmem_tensor(4, fx.Int32)
            fx.copy(
                _lds_rd128,
                fx.make_view(fx.add_offset(_a_lds_base_ptrs[ki_v][0], fx.Int32(_imm)), fx.make_layout(4, 1)),
                _lo_t,
            )
            fx.copy(
                _lds_rd128,
                fx.make_view(fx.add_offset(_a_lds_base_ptrs[ki_v][1], fx.Int32(_imm)), fx.make_layout(4, 1)),
                _hi_t,
            )
            return _lo_t.load().shuffle(_hi_t.load(), [0, 1, 2, 3, 4, 5, 6, 7])

        def _dma_a_pair(kb_v, lds_s):
            _soff = fx.Int32(rocdl.readfirstlane(fxh.T.i32, (kb_v * fx.Int32(TILE_K)).ir_value()))
            _lds_p0 = fx.add_offset(_sA_wave_i8, fx.Int32(lds_s * 2 * a_lds_bytes))
            for _p in range_constexpr(_n_dma):
                if const_expr(_p > 0):
                    _lds_p0 = fx.add_offset(_lds_p0, fx.Int32(4096))
                fx.copy(
                    _dma_atom,
                    fx.slice(_a_flat_div, (None, _a_voffs_0[_p])),
                    fx.make_view(_lds_p0, fx.make_layout(1, 1)),
                    soffset=_soff,
                )
            _lds_p1 = fx.add_offset(_sA_wave_i8, fx.Int32(lds_s * 2 * a_lds_bytes + a_lds_bytes))
            for _p in range_constexpr(_n_dma):
                if const_expr(_p > 0):
                    _lds_p1 = fx.add_offset(_lds_p1, fx.Int32(4096))
                fx.copy(
                    _dma_atom,
                    fx.slice(_a_flat_div, (None, _a_voffs_1[_p])),
                    fx.make_view(_lds_p1, fx.make_layout(1, 1)),
                    soffset=_soff,
                )
            rocdl.asyncmark()

        def _load_b_ki128(kb_v, ki_v, slot):
            fx.copy(buf_cp_atom_b, b_g2r_s[None, None, ki_v, kb_v], b_ret_bufs[slot][None, None, 0])

        def _sched_ki_pair(has_b_next, has_a_dma):
            # Front-load all VMEM (A-DMAs + B-loads) into e0's 16 MFMAs so e1's 16 MFMAs
            # (512 cyc) run pure compute while VMEM returns.
            vmem_tot = (_b_vmem_ki if has_b_next else 0) + (_a_vmem_pair if has_a_dma else 0)
            dsrd_tot = _a_dsrd_pair
            mfma_tot = _mfma_pair_cnt
            d_pre = min(2, dsrd_tot)
            v_pre = min(4, vmem_tot)
            if const_expr(d_pre > 0):
                rocdl.sched_dsrd(d_pre)
            if const_expr(v_pre > 0):
                rocdl.sched_vmem(v_pre)
            d_rem = dsrd_tot - d_pre
            v_rem = vmem_tot - v_pre
            v_window = max(1, mfma_tot // 2)
            d_window = max(1, mfma_tot - _m_reps)
            v_issued = 0
            d_issued = 0
            for idx in range_constexpr(mfma_tot):
                rocdl.sched_mfma(1)
                if const_expr(d_issued < d_rem and idx < d_window):
                    d_target = ((idx + 1) * d_rem + d_window - 1) // d_window
                    if const_expr(d_target > d_issued):
                        rocdl.sched_dsrd(d_target - d_issued)
                        d_issued = d_target
                if const_expr(v_issued < v_rem and idx < v_window):
                    v_target = ((idx + 1) * v_rem + v_window - 1) // v_window
                    if const_expr(v_target > v_issued):
                        rocdl.sched_vmem(v_target - v_issued)
                        v_issued = v_target
            if const_expr(d_issued < d_rem):
                rocdl.sched_dsrd(d_rem - d_issued)
            if const_expr(v_issued < v_rem):
                rocdl.sched_vmem(v_rem - v_issued)
            rocdl.sched_barrier(0)

        def _tile_step_pair(kb_v, cur, nxt, has_next, b_cur_init):
            for ki in range_constexpr(k_iters):
                cs = (b_cur_init + ki) % 2
                ns = (cs + 1) % 2
                _do_a_dma = (ki == 0) and has_next
                _do_b_next = (ki + 1 < k_iters) or has_next
                if const_expr(_do_a_dma):
                    _dma_a_pair(kb_v + fx.Int32(1), nxt)
                if const_expr(ki + 1 < k_iters):
                    _load_b_ki128(kb_v, ki + 1, ns)
                elif const_expr(has_next):
                    _load_b_ki128(kb_v + fx.Int32(1), 0, ns)
                # Stream all 8 n-slices (e0: 0..3, e1: 4..7) via one 2-slot A-ring.
                a_cur = _read_a_pair(cur, ki, 0, 0)
                for sn in range_constexpr(2 * _n_reps):
                    if const_expr(sn + 1 < 2 * _n_reps):
                        a_nxt = _read_a_pair(cur, ki, (sn + 1) // _n_reps, (sn + 1) % _n_reps)
                    _side = sn // _n_reps
                    _n = sn % _n_reps
                    _cf = c_frag_0 if const_expr(_side == 0) else c_frag_1
                    for m in range_constexpr(_m_reps):
                        b_v = b_frag_bufs[cs][None, m, 0].load().bitcast(fx.Int32)
                        c_in = _cf[None, m, _n].load()
                        c_out_v = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            fxh.T.vec(4, fxh.T.f32),
                            [b_v.ir_value(), a_cur.ir_value(), c_in.ir_value(), 0, 0, 0, 0, 0, 0],
                        )
                        _cf[None, m, _n].store(fxh.Vec(c_out_v, dtype=fx.Float32))
                    if const_expr(sn + 1 < 2 * _n_reps):
                        a_cur = a_nxt
                _sched_ki_pair(_do_b_next, _do_a_dma)
            if const_expr(has_next):
                rocdl.wait_asyncmark(0)
                gpu.barrier()

        _dma_a_pair(fx.Int32(0), 0)
        _load_b_ki128(fx.Int32(0), 0, 0)
        rocdl.wait_asyncmark(0)
        gpu.barrier()

        pairs = (num_tiles - 1) // 2
        for p in range(0, pairs, 1):
            kb0 = fx.Int32(p) * fx.Int32(2)
            _tile_step_pair(kb0, 0, 1, True, 0)
            _tile_step_pair(kb0 + fx.Int32(1), 1, 0, True, k_iters % 2)
        rem_start = pairs * 2
        if const_expr((num_tiles - 1) % 2 == 1):
            _tile_step_pair(fx.Int32(rem_start), 0, 1, True, 0)
            _tile_step_pair(fx.Int32(rem_start + 1), 1, 0, False, k_iters % 2)
        else:
            _tile_step_pair(fx.Int32(rem_start), 0, 1, False, 0)
        return c_frag_0, c_frag_1

    _gemm_pair_1x4 = ASTRewriter.transform(_gemm_pair_1x4)

    def _make_pair_kernel(b_cache_mod=0, run_aligned=True):
        @flyc.kernel
        def moe_gemm2_pair(
            arg_out: fx.Tensor,
            arg_x: fx.Tensor,
            arg_w: fx.Tensor,
            arg_scale_x: fx.Tensor,
            arg_scale_w: fx.Tensor,
            arg_sorted_token_ids: fx.Tensor,
            arg_expert_ids: fx.Tensor,
            arg_sorted_weights: fx.Tensor,
            arg_num_valid_ids: fx.Tensor,
            i32_tokens_in: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            tid = gpu.thread_idx.x
            tokens = i32_tokens_in
            M = tokens * fx.Int32(TOPK)
            in_ptr = fx.recast_iter(in_t, fx.get_iter(arg_x))
            arg_p_input = fx.make_view(
                in_ptr,
                fx.make_layout((tokens, fx.Int32(TOPK), fx.Int32(K)), (fx.Int32(TOPK * K), fx.Int32(K), 1)),
            )

            num_valid_id = fxh.view_as_torch_tensor(fx.get_iter(arg_num_valid_ids), (1,), fx.Int32)[0]
            _gx = fx.Int32(N // contiguous_n)
            _valid_gy = (num_valid_id + fx.Int32(BM - 1)) // fx.Int32(BM)
            _grid_m = _valid_gy if const_expr(run_aligned) else ((_valid_gy + fx.Int32(1)) // fx.Int32(2))
            _lin = gpu.block_idx.y * _gx + gpu.block_idx.x
            _nwgs = _gx * _grid_m

            if _lin < _nwgs:
                _nxcd = fx.Int32(8)
                _gm_py = 2 if (N // contiguous_n) % 4 == 0 else (4 if (N // contiguous_n) % 2 == 0 else 8)
                _gm = fx.Int32(_gm_py)
                _chunk_wgs = _gm * _gx
                _cid = _lin // _chunk_wgs
                _m0 = _cid * _gm
                _rem_m_raw = _grid_m - _m0
                _rem_m = _gm if _gm < _rem_m_raw else _rem_m_raw
                _cwgs = _rem_m * _gx
                _in_c = _lin - _cid * _chunk_wgs
                _q = _cwgs // _nxcd
                _r = _cwgs % _nxcd
                _xcd = _in_c % _nxcd
                _in_xcd = _in_c // _nxcd
                _clip = _xcd if _xcd < _r else _r
                _wgid = _xcd * _q + _clip + _in_xcd
                if const_expr(_gm_py == 2):
                    _full = _rem_m == fx.Int32(2)
                    blk_n = _full.select(_wgid >> fx.Int32(1), _wgid)
                    _m_idx = _m0 + _full.select(_wgid & fx.Int32(1), fx.Int32(0))
                else:
                    blk_n = _wgid // _rem_m
                    _m_idx = _m0 + (_wgid % _rem_m)

                e0 = _m_idx if const_expr(run_aligned) else (_m_idx * fx.Int32(2))
                eids_view = fxh.view_as_torch_tensor(fx.get_iter(arg_expert_ids), (1,), fx.Int32)
                expert_id_0 = eids_view[e0]

                if const_expr(run_aligned):
                    # Exact expert-aligned run-offset parity (medium batch: zero 2x boundary stragglers).
                    _run_parity = fx.Int32(0)
                    _scan = e0
                    _keep = _scan > fx.Int32(0)
                    while _keep:
                        _prev = _scan - fx.Int32(1)
                        if eids_view[_prev] == expert_id_0:
                            _run_parity = _run_parity ^ fx.Int32(1)
                            _scan = _prev
                            _keep = _scan > fx.Int32(0)
                        else:
                            _keep = fx.Boolean(False)
                    _do_work = _run_parity == fx.Int32(0)
                else:
                    _do_work = fx.Boolean(True)

                if _do_work:
                    e1 = e0 + fx.Int32(1)
                    has_e1 = e1 < _valid_gy
                    expert_id_1 = eids_view[has_e1.select(e1, e0)]
                    same_expert = has_e1 & (expert_id_0 == expert_id_1)

                    lds = fx.SharedAllocator().allocate(PairSharedStorage).peek()
                    w_ptr = fx.recast_iter(in_t, fx.get_iter(arg_w))

                    # Shared epilogue views / atoms.
                    out_atomic_rsrc = None
                    if const_expr(accumulate):
                        out_atomic_rsrc = fx.rocdl.get_buffer_rsrc(
                            fx.get_iter(
                                fx.rocdl.make_buffer_tensor(
                                    arg_out,
                                    max_size=False,
                                    num_records_bytes=(fx.Int64(tokens) * fx.Int64(N * out_bytes)),
                                )
                            )
                        )
                        arg_p_output = fx.make_view(
                            fx.recast_iter(out_elem, fx.get_iter(arg_out)),
                            fx.make_layout((tokens, fx.Int32(N)), (fx.Int32(N), 1)),
                        )
                    else:
                        arg_p_output = fx.make_view(
                            fx.recast_iter(out_elem, fx.get_iter(arg_out)),
                            fx.make_layout((tokens, fx.Int32(TOPK), fx.Int32(N)), (fx.Int32(TOPK * N), fx.Int32(N), 1)),
                        )
                    out_tensor = fx.rocdl.make_buffer_tensor(arg_p_output, max_size=False)
                    _c_vec = 128 // out_elem.width
                    _cshuffle_nlane = 32
                    _n_row_thr = 256 // _cshuffle_nlane
                    _e_vec = 2 if accumulate else (_c_vec if (contiguous_n % (_cshuffle_nlane * _c_vec) == 0) else 2)
                    _n_chan_tile = _cshuffle_nlane * _e_vec
                    _epi_bits = _e_vec * out_elem.width
                    _buf_atom_ctor = {
                        32: fx.rocdl.BufferCopy32b,
                        64: fx.rocdl.BufferCopy64b,
                        128: fx.rocdl.BufferCopy128b,
                    }[_epi_bits]
                    _uni_atom_ctor = {32: fx.UniversalCopy32b, 64: fx.UniversalCopy64b, 128: fx.UniversalCopy128b}[
                        _epi_bits
                    ]
                    _out_store_cache_mod = 2 if (not accumulate) else 0
                    buf_atom_w128 = fx.make_copy_atom(_buf_atom_ctor(_out_store_cache_mod), out_elem)
                    c_rw_copy = fx.make_tiled_copy(
                        buf_atom_w128,
                        fx.make_layout(((_cshuffle_nlane, _n_row_thr), _e_vec), ((_n_row_thr * _e_vec, 1), _n_row_thr)),
                        fx.make_tile(_n_row_thr, _n_chan_tile),
                    )
                    c_index_copy = fx.make_tiled_copy(
                        fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                        fx.make_layout(((_cshuffle_nlane, _n_row_thr), 1), ((0, 1), 0)),
                        fx.make_tile(_n_row_thr),
                    )
                    asc_index_copy = fx.make_tiled_copy(
                        fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32),
                        fx.make_layout(((16, 4, 4), 1), ((1, 0, 0), 0)),
                        fx.make_tile(16),
                    )
                    _, _tiled_mma = _make_tiled_mma()
                    cshuf_atom_w = fx.make_copy_atom(fx.UniversalCopy64b(), out_elem)
                    cshuf_atom_r = fx.make_copy_atom(_uni_atom_ctor(), out_elem)
                    cshuf_ptr = fx.recast_iter(out_elem, lds.gemm.region.ptr)
                    lds_c_store = fx.make_view(cshuf_ptr, fx.make_layout((contiguous_n, BM), (1, _cshuf_stride)))
                    lds_c = fx.make_view(cshuf_ptr, fx.make_layout((BM, contiguous_n), (_cshuf_stride, 1)))

                    def _epilogue_one(c_f, exp_id, e_cur, sorted_lds_arr):
                        asc_lds_v = fx.make_view(sorted_lds_arr.ptr, fx.make_layout(BM, 1))
                        asc_thr = asc_index_copy.get_slice(tid).partition_S(asc_lds_v)
                        asc_idx = fx.make_fragment_like(asc_thr)
                        fx.copy(fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32), asc_thr, asc_idx)
                        c_out_f = _dequant_to_out_frag(
                            c_f, tid, exp_id, blk_n, asc_idx, M, arg_scale_w, arg_scale_x, e_cur, arg_sorted_weights
                        )
                        c_out_idx = fxh.read_sorted_index(c_index_copy, tid, sorted_lds_arr, BM)
                        c_out_t = fxh.make_tensor_with_index(
                            out_tensor, BM, contiguous_n, c_out_idx, c_rw_copy, tid, TOPK, is_read_from_mem=False
                        )
                        gpu.barrier()
                        store_c = fx.make_tiled_copy_C(cshuf_atom_w, _tiled_mma).get_slice(tid)
                        fx.copy(cshuf_atom_w, store_c.retile(c_out_f), store_c.partition_D(lds_c_store))
                        gpu.barrier()
                        rd = fx.make_fragment_like(c_rw_copy.get_slice(tid).partition_S(lds_c))
                        fx.copy(cshuf_atom_r, c_rw_copy.get_slice(tid).partition_S(lds_c), rd)
                        if const_expr(not accumulate):
                            c_out_t.copy(buf_atom_w128, blk_n, rd)
                        else:
                            _atomic_mode = "pk_global" if const_expr(_needs_global_atomic_bf16) else "pk"
                            c_out_t.copy(
                                buf_atom_w128,
                                blk_n,
                                rd,
                                atomic=_atomic_mode,
                                atomic_rsrc=out_atomic_rsrc,
                                out_bytes=out_bytes,
                                row_stride=N,
                                row_limit=tokens,
                                atomic_dst=arg_p_output,
                            )

                    if same_expert:
                        arg_sids_0 = fx.make_view(
                            fx.recast_iter(fx.Int32, fx.get_iter(arg_sorted_token_ids) + e0 * fx.Int32(BM)),
                            fx.make_layout(BM, 1),
                        )
                        arg_sids_1 = fx.make_view(
                            fx.recast_iter(fx.Int32, fx.get_iter(arg_sorted_token_ids) + e1 * fx.Int32(BM)),
                            fx.make_layout(BM, 1),
                        )
                        sbuf0 = fx.rocdl.make_buffer_tensor(arg_sids_0, max_size=False)
                        sbuf1 = fx.rocdl.make_buffer_tensor(arg_sids_1, max_size=False)
                        if tid < fx.Int32(BM):
                            fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))[tid] = sbuf0[tid]
                        elif tid < fx.Int32(2 * BM):
                            _t1 = tid - fx.Int32(BM)
                            fx.make_view(lds.sorted_lds_1.ptr, fx.make_layout(BM, 1))[_t1] = sbuf1[_t1]
                        gpu.barrier()
                        arg_p_w0 = fxh.make_weight_view(w_ptr, expert_id_0, N, K)
                        c_f0, c_f1 = _gemm_pair_1x4(blk_n, arg_p_input, arg_p_w0, lds, M, b_cache_mod)
                        _epilogue_one(c_f0, expert_id_0, e0, lds.sorted_lds)
                        gpu.barrier()
                        _epilogue_one(c_f1, expert_id_0, e1, lds.sorted_lds_1)
                    else:
                        arg_sids_0 = fx.make_view(
                            fx.recast_iter(fx.Int32, fx.get_iter(arg_sorted_token_ids) + e0 * fx.Int32(BM)),
                            fx.make_layout(BM, 1),
                        )
                        sbuf0 = fx.rocdl.make_buffer_tensor(arg_sids_0, max_size=False)
                        if tid < fx.Int32(BM):
                            fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))[tid] = sbuf0[tid]
                        gpu.barrier()
                        arg_p_w0 = fxh.make_weight_view(w_ptr, expert_id_0, N, K)
                        c_f0 = _gemm_1x4(blk_n, arg_p_input, arg_p_w0, lds, M, expert_id_0, b_cache_mod, False)
                        _epilogue_one(c_f0, expert_id_0, e0, lds.sorted_lds)
                        if const_expr(not run_aligned):
                            if has_e1:
                                gpu.barrier()
                                arg_sids_1 = fx.make_view(
                                    fx.recast_iter(fx.Int32, fx.get_iter(arg_sorted_token_ids) + e1 * fx.Int32(BM)),
                                    fx.make_layout(BM, 1),
                                )
                                sbuf1 = fx.rocdl.make_buffer_tensor(arg_sids_1, max_size=False)
                                if tid < fx.Int32(BM):
                                    fx.make_view(lds.sorted_lds.ptr, fx.make_layout(BM, 1))[tid] = sbuf1[tid]
                                gpu.barrier()
                                arg_p_w1 = fxh.make_weight_view(w_ptr, expert_id_1, N, K)
                                c_f1 = _gemm_1x4(blk_n, arg_p_input, arg_p_w1, lds, M, expert_id_1, b_cache_mod, False)
                                _epilogue_one(c_f1, expert_id_1, e1, lds.sorted_lds)

        return moe_gemm2_pair

    moe_gemm2_cached = _make_kernel(b_cache_mod=0, use_xcd=bool(use_mfma128), use_sched=False)
    moe_gemm2_pair_run_nt = _make_pair_kernel(b_cache_mod=2, run_aligned=True) if _use_pair else None
    moe_gemm2_pair_run = _make_pair_kernel(b_cache_mod=0, run_aligned=True) if _use_pair else None
    moe_gemm2_pair_half = _make_pair_kernel(b_cache_mod=0, run_aligned=False) if _use_pair else None
    moe_gemm2_nt = _make_kernel(b_cache_mod=2, use_xcd=bool(use_mfma128), use_sched=True) if use_mfma128 else None

    @flyc.jit
    def launch_moe_gemm2(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_scale_x: fx.Tensor,
        arg_scale_w: fx.Tensor,
        arg_sorted_token_ids: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_sorted_weights: fx.Tensor,
        arg_num_valid_ids: fx.Tensor,
        i32_tokens_in: fx.Int32,
        i32_n_in: fx.Int32,
        i32_k_in: fx.Int32,
        i32_size_expert_ids_in: fx.Int32,
        stream: fx.Stream,
    ):
        gx = fx.Int64(i32_n_in) // fx.Int64(contiguous_n)
        gy = fx.Int64(i32_size_expert_ids_in)
        if const_expr(use_mfma128):
            _wpe_attrs = (
                {"rocdl.waves_per_eu": 3}
                if const_expr((BM * TILE_K) % 4096 == 0 and (K // TILE_K) >= 2 and out_bytes == 2)
                else None
            )
            _pair_attrs = {"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "256,256"}
            # When <=1 M-block per expert on average, weights have no cross-block reuse;
            # stream weights non-temporally (nt=2) to preserve activations in L2/MALL.
            if i32_tokens_in * fx.Int32(TOPK) <= fx.Int32((experts * BM) // 2):
                moe_gemm2_nt(
                    arg_out,
                    arg_x,
                    arg_w,
                    arg_scale_x,
                    arg_scale_w,
                    arg_sorted_token_ids,
                    arg_expert_ids,
                    arg_sorted_weights,
                    arg_num_valid_ids,
                    i32_tokens_in,
                    i32_n_in,
                    i32_k_in,
                    i32_size_expert_ids_in,
                    value_attrs=_wpe_attrs,
                ).launch(grid=(gx, gy, 1), block=(256, 1, 1), stream=stream)
            else:
                if const_expr(_use_pair):
                    # Pair regimes by M-blocks/expert: <=2 (run-aligned nt=2),
                    # 2..4 (run-aligned cached), >4 (half-grid cached, 0 dummy WGs).
                    if i32_tokens_in * fx.Int32(TOPK) <= fx.Int32(2 * experts * BM):
                        moe_gemm2_pair_run_nt(
                            arg_out,
                            arg_x,
                            arg_w,
                            arg_scale_x,
                            arg_scale_w,
                            arg_sorted_token_ids,
                            arg_expert_ids,
                            arg_sorted_weights,
                            arg_num_valid_ids,
                            i32_tokens_in,
                            i32_n_in,
                            i32_k_in,
                            i32_size_expert_ids_in,
                            value_attrs=_pair_attrs,
                        ).launch(grid=(gx, gy, 1), block=(256, 1, 1), stream=stream)
                    elif i32_tokens_in * fx.Int32(TOPK) <= fx.Int32(4 * experts * BM):
                        moe_gemm2_pair_run(
                            arg_out,
                            arg_x,
                            arg_w,
                            arg_scale_x,
                            arg_scale_w,
                            arg_sorted_token_ids,
                            arg_expert_ids,
                            arg_sorted_weights,
                            arg_num_valid_ids,
                            i32_tokens_in,
                            i32_n_in,
                            i32_k_in,
                            i32_size_expert_ids_in,
                            value_attrs=_pair_attrs,
                        ).launch(grid=(gx, gy, 1), block=(256, 1, 1), stream=stream)
                    else:
                        gy_pair = (gy + fx.Int64(1)) // fx.Int64(2)
                        moe_gemm2_pair_half(
                            arg_out,
                            arg_x,
                            arg_w,
                            arg_scale_x,
                            arg_scale_w,
                            arg_sorted_token_ids,
                            arg_expert_ids,
                            arg_sorted_weights,
                            arg_num_valid_ids,
                            i32_tokens_in,
                            i32_n_in,
                            i32_k_in,
                            i32_size_expert_ids_in,
                            value_attrs=_pair_attrs,
                        ).launch(grid=(gx, gy_pair, 1), block=(256, 1, 1), stream=stream)
                else:
                    moe_gemm2_cached(
                        arg_out,
                        arg_x,
                        arg_w,
                        arg_scale_x,
                        arg_scale_w,
                        arg_sorted_token_ids,
                        arg_expert_ids,
                        arg_sorted_weights,
                        arg_num_valid_ids,
                        i32_tokens_in,
                        i32_n_in,
                        i32_k_in,
                        i32_size_expert_ids_in,
                        value_attrs=_wpe_attrs,
                    ).launch(grid=(gx, gy, 1), block=(256, 1, 1), stream=stream)
        else:
            moe_gemm2_cached(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                i32_tokens_in,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            ).launch(grid=(gx, gy, 1), block=(256, 1, 1), stream=stream)

    return launch_moe_gemm2


@functools.lru_cache(maxsize=1024)
def compile_moe_gemm2(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage2: bool,
    out_dtype: str = "f16",
    accumulate: bool = True,
    in_dtype: str = "fp8",
):
    """Compile stage2 down-projection kernel (``moe_gemm2``) and return it.

    A2/W are fp8 (E4M3), int8, int8smooth, or int4 (W4A8) on gfx94*/gfx95*; int8
    variants share the fp8 pipeline (i32 MFMA acc, f32 dequant), int4 swaps in the
    ki-correct packed-int4 loader. ``out_dtype``:
      - "f16": fp16 half2 atomics (fast, can overflow to +/-inf)
      - "bf16": bf16 atomics (buffer on gfx95+, global_atomic_pk_add_bf16 on gfx942)
      - "f32": fp32 scalar atomics (slower, avoids fp16 atomic overflow)

    ``accumulate=True`` uses atomics; ``accumulate=False`` writes per-(token,slot)
    partials for a separate reduce kernel and supports only f16/bf16 output.
    """
    _arch = get_rocm_arch()
    if not ("gfx94" in _arch or "gfx95" in _arch):
        raise ValueError(f"moe_gemm_2stage supports gfx94*/gfx95* (CDNA3/CDNA4); got arch={_arch!r}")
    _out_s = str(out_dtype).strip().lower()
    if _out_s not in ("f16", "fp16", "half", "bf16", "bfloat16", "f32", "fp32", "float"):
        raise ValueError(f"out_dtype must be 'f16', 'bf16', or 'f32', got {out_dtype!r}")
    if in_dtype not in ("fp8", "int8", "int8smooth", "int4"):
        raise ValueError(f"in_dtype must be 'fp8', 'int8', 'int8smooth', or 'int4', got {in_dtype!r}")
    if (not bool(accumulate)) and _out_s in ("f32", "fp32", "float"):
        raise ValueError("compile_moe_gemm2(accumulate=False) only supports out_dtype in {'f16','bf16'}")
    return _build_moe_gemm2_fp8(
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        doweight_stage2=doweight_stage2,
        out_dtype=out_dtype,
        accumulate=accumulate,
        in_dtype=in_dtype,
    )
