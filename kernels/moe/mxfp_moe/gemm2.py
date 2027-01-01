# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.experimental import register_allocation as reg
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .mxfp4_gemm_common import (
    _e8m0_from_amax,
    _e8m0_from_amax_fp8,
    _gep1,
    _global_base_ptr1,
    _global_i32_at,
    _global_i32_buffer_tiles,
    _inline_dpp_quad_amax,
    _lds_swizzle_mask,
    _raw,
    _scale_mma_atoms,
    _udiv,
    _umod,
    bq_bytes_for,
    bscale_bytes_for,
    global_typed_ptr,
    k_half_for,
    k_tiles_total_for,
    kas_per_chunk_dw_for,
    kbs_per_expert_dw_for,
    kBS_stride_k0_dw,
    kbs_stride_n0_dw_for,
    kmchunks_for,
    kStages,
    kunroll_for,
    lds_acc_bytes_for,
    lds_typed_ptr,
    lds_vec_load,
    num_n_blocks_for,
)

NUM_CU = 256

_A_STAGES_PIPELINED = 3
_A_STAGES_PIPELINED_NONATOMIC = 4


def aq_bytes_for(max_m, k):
    return max_m * k_half_for(k)


def saq_slot_bytes(BM, KH_TILE):
    return BM * KH_TILE


def tiling(BM):
    n_load_waves = min(4, BM // 8)
    rows_per_wave = BM // n_load_waves
    return n_load_waves, rows_per_wave, rows_per_wave // 8


def _issue_a_load_lds(aq_dma_tiles4, s_aq_i32x4_tiles, slot, kt, car, lane, slot_bytes, lds_row, KH_TILE, k_half):
    # A global->LDS async DMA (no register fragment), via BufferCopyLDS128b. Mirrors
    # gemm1's issue_a_load_lds: the BufferCopyLDS atom's soffset is an element count.
    lane_mod_8 = lane % fx.Int32(8)
    mask = _lds_swizzle_mask(lds_row + (lane // fx.Int32(8)))
    voffset = ((lane_mod_8 * fx.Int32(16)) ^ mask) + car * fx.Int32(k_half)
    off_i32 = fx.Int32(slot * slot_bytes) + lds_row * fx.Int32(KH_TILE)
    aq_dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), fx.Int32)
    fx.copy(
        aq_dma_atom,
        fx.slice(aq_dma_tiles4, (None, voffset // fx.Int32(16))),
        fx.slice(s_aq_i32x4_tiles, (None, off_i32 // fx.Int32(16))),
        soffset=fx.Int32(kt * KH_TILE) // 4,
    )


def compile_gemm2_a4w4_port(
    BM=32,
    use_nt=False,
    *,
    NE,
    N_OUT,
    epilog="atomic",
    D_INTER,
    D_INTER_REAL=None,
    BN=256,
    BK=256,
    xcd_swizzle=0,
):
    assert BN == 256 and BK == 256, f"only BN==BK==256 supported, got BN={BN} BK={BK}"
    KH_TILE = BK // 2
    _K = D_INTER
    _K_REAL = D_INTER if D_INTER_REAL is None else D_INTER_REAL
    assert _K % BK == 0, (
        f"D_INTER (gemm2 contraction K = inter_dim) must be a multiple of {BK}, "
        f"got {_K}; inter_dim not divisible by {BK} (e.g. 384/192) is not "
        f"supported by this BK={BK} kernel"
    )
    assert (
        _K_REAL % 128 == 0 and 0 < _K_REAL <= _K
    ), f"D_INTER_REAL={_K_REAL} must be a multiple of 128 and in (0, {_K}]"
    _K_HALF = k_half_for(_K)
    _K_TILES_TOTAL = k_tiles_total_for(_K, BK)
    _persistent = epilog == "nonatomic_mxfp4"
    _slot_bytes = saq_slot_bytes(BM, KH_TILE)
    _pipelined_stages = (
        _A_STAGES_PIPELINED_NONATOMIC
        if epilog in ("nonatomic", "nonatomic_cshuffle", "nonatomic_fp8") or (epilog == "atomic" and BM == 64)
        else _A_STAGES_PIPELINED
    )
    _aStages = kStages if _K_TILES_TOTAL <= kStages else _pipelined_stages
    _acc_rows = min(BM, 64) if epilog in ("nonatomic_cshuffle", "nonatomic_fp8") else BM
    if epilog == "atomic":
        # 2-pass padded f32 CShuffle (stride=BN+4 eliminates 4-way LDS bank conflicts
        # on ds_write_b32 and caps LDS at 33,280 B so 4 WG/CU fit in 160 KiB LDS).
        _atomic_pass_rows = min(BM, 32)
        _atomic_lds_bytes = _atomic_pass_rows * (BN + 4) * 4
        _lds_bytes = max(_atomic_lds_bytes, _aStages * _slot_bytes)
    else:
        _lds_bytes = (
            max(lds_acc_bytes_for(_acc_rows, BN), _aStages * _slot_bytes)
            if epilog != "nonatomic"
            else _aStages * _slot_bytes
        )
    _num_n_blocks = num_n_blocks_for(N_OUT, BN)
    _n_load_waves, _rows_per_wave, _kSubBlocks = tiling(BM)
    _epi_tag = {
        "atomic": "atomic",
        "nonatomic": "nonatomic",
        "nonatomic_mxfp4": "nonatomic_mxfp4",
        "nonatomic_cshuffle": "nonatomic_cshuffle",
        "nonatomic_fp8": "nonatomic_fp8",
    }[epilog]
    _rtag = "" if _K_REAL == _K else f"r{_K_REAL}"
    _tag = f"ne{NE}_h{N_OUT}_i{_K}{_rtag}_bm{BM}{'_nt' if use_nt else ''}_{_epi_tag}"
    if xcd_swizzle > 0:
        _tag += f"_xcd{xcd_swizzle}"
    _name = f"gemm2_a4w4_port_{_tag}"

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, _lds_bytes, 16]

    @flyc.kernel(name=_name, known_block_size=[256, 1, 1])
    def gemm2_kernel(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
    ):
        tx = gpu.thread_id("x")
        bx = gpu.block_id("x")
        tx_i32 = fx.Int32(tx)
        bx_i32 = fx.Int32(bx)

        lane = tx_i32 % 64
        wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)

        _aq_num_bytes = fx.Int64(i32_max_m_blocks) * fx.Int64(BM * _K_HALF)
        aq_dma_tiles4 = _global_i32_buffer_tiles(arg_aq, _aq_num_bytes, 4)
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        # s_aq as flat i32, divided into 4-element (128-bit) tiles for the LDS DMA dst.
        s_aq_i32_flat = fx.make_view(
            fx.recast_iter(fx.Int32, lds_raw_ptr),
            fx.make_layout(kStages * _slot_bytes // 4, 1),
        )
        s_aq_i32x4_tiles = fx.logical_divide(s_aq_i32_flat, fx.make_layout(4, 1))

        def _issue_all_a_loads(m_row0):
            for slot in range_constexpr(min(kStages, _K_TILES_TOTAL)):
                for sub in range_constexpr(_kSubBlocks):
                    lds_row = wave * fx.Int32(_rows_per_wave) + fx.Int32(sub * 8)
                    car = m_row0 + lds_row + (lane // 8)
                    _issue_a_load_lds(
                        aq_dma_tiles4,
                        s_aq_i32x4_tiles,
                        slot,
                        slot,
                        car,
                        lane,
                        _slot_bytes,
                        lds_row,
                        KH_TILE=KH_TILE,
                        k_half=_K_HALF,
                    )

        def _run_tile(tile_i32):
            _gemm2_body(
                lds_raw_ptr,
                arg_aq,
                arg_ascale,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_stids,
                arg_sweights,
                i32_M,
                i32_max_m_blocks,
                arg_out,
                arg_out_scale,
                tile_i32,
                lane,
                wave,
                BM,
                use_nt,
                NE,
                N_OUT,
                epilog,
                D_INTER=_K,
                D_INTER_REAL=_K_REAL,
                aStages=_aStages,
                BN=BN,
                BK=BK,
                KH_TILE=KH_TILE,
            )

        if const_expr(_persistent):
            cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
            total_m_blocks = _udiv(cumsum0, BM)
            bound = total_m_blocks * fx.Int32(_num_n_blocks)
            grid_nb = fx.Int32(gpu.grid_dim.x)

            _NXCD = 8
            _xq = _udiv(bound, _NXCD)
            _xr = _umod(bound, _NXCD)
            _SW = xcd_swizzle

            def _xcd(pid):
                xc = _umod(pid, _NXCD)
                wgid = xc * _xq + fx.min(xc, _xr) + _udiv(pid, _NXCD)
                if const_expr(_SW <= 0):
                    return wgid
                _ng = fx.Int32(_SW * _num_n_blocks)
                group_id = wgid // _ng
                first_pid_m = group_id * fx.Int32(_SW)
                remaining_m = total_m_blocks - first_pid_m
                group_size_m = fx.min(remaining_m, fx.Int32(_SW))
                wig = wgid % _ng
                m_block = first_pid_m + (wig % group_size_m)
                n_block = wig // group_size_m
                return m_block * fx.Int32(_num_n_blocks) + n_block

            if bx_i32 < bound:
                tile = _xcd(bx_i32)
                _issue_all_a_loads(_udiv(tile, _num_n_blocks) * fx.Int32(BM))
                rocdl.sched_barrier(0)
                _run_tile(tile)

            for iv in range(bx_i32 + grid_nb, bound, gpu.grid_dim.x):
                wu = fx.Int32(iv)
                gpu.barrier()
                tile = _xcd(wu)
                _issue_all_a_loads(_udiv(tile, _num_n_blocks) * fx.Int32(BM))
                _run_tile(tile)
        else:
            cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
            total_m_blocks = _udiv(cumsum0, BM)
            bound = total_m_blocks * fx.Int32(_num_n_blocks)

            # Non-persistent atomic path is HBM-bandwidth-bound (down-proj reads the
            # full fp4 weight column-block per tile, ~4% L2 reuse). A plain m-major
            # linear grid clusters consecutive tiles onto the same XCD/HBM channels;
            # round-robin the launch index across the 8 XCDs (bijective over [0,bound))
            # to balance channel utilization. Optional group swizzle (xcd_swizzle>0)
            # further improves per-XCD L2 locality along M.
            _NXCD = 8
            _xq = _udiv(bound, _NXCD)
            _xr = _umod(bound, _NXCD)
            _SW = xcd_swizzle

            def _xcd_np(pid):
                xc = _umod(pid, _NXCD)
                wgid = xc * _xq + fx.min(xc, _xr) + _udiv(pid, _NXCD)
                if const_expr(_SW <= 0):
                    return wgid
                _ng = fx.Int32(_SW * _num_n_blocks)
                group_id = wgid // _ng
                first_pid_m = group_id * fx.Int32(_SW)
                remaining_m = total_m_blocks - first_pid_m
                group_size_m = fx.min(remaining_m, fx.Int32(_SW))
                wig = wgid % _ng
                m_block = first_pid_m + (wig % group_size_m)
                n_block = wig // group_size_m
                return m_block * fx.Int32(_num_n_blocks) + n_block

            if bx_i32 < bound:
                tile = _xcd_np(bx_i32)
                m_row0 = _udiv(tile, _num_n_blocks) * fx.Int32(BM)
                if const_expr(_n_load_waves < 4):
                    if wave < fx.Int32(_n_load_waves):
                        _issue_all_a_loads(m_row0)
                else:
                    _issue_all_a_loads(m_row0)
                rocdl.sched_barrier(0)
                _run_tile(tile)

    @flyc.jit
    def launch_gemm2(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
        stream: fx.Stream,
    ):
        if const_expr(_persistent):
            tw = i32_max_m_blocks * fx.Int32(_num_n_blocks)
            grid_i32 = (tw > fx.Int32(NUM_CU * 4)).select(fx.Int32(NUM_CU), tw)
            grid_x = grid_i32
        else:
            grid_x = fx.Index(i32_max_m_blocks) * fx.Index(_num_n_blocks)
        gemm2_kernel(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            i32_M,
            i32_max_m_blocks,
            arg_out,
            arg_out_scale,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    if BM == 16:
        launch_gemm2.compile_hints["llvm_options"] = {"enable-post-misched": False}
    elif BM == 64 and epilog == "atomic" and _K_TILES_TOTAL > kStages:
        launch_gemm2.compile_hints["waves_per_eu"] = (4, 4)

    return launch_gemm2


@flyc.jit
def _gemm2_body(
    lds_raw_ptr,
    arg_aq,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_stids,
    arg_sweights,
    i32_M,
    i32_max_m_blocks,
    arg_out,
    arg_out_scale,
    bx_i32,
    lane,
    wave,
    BM,
    use_nt,
    NE,
    N_OUT,
    epilog,
    *,
    D_INTER,
    D_INTER_REAL=None,
    aStages=kStages,
    BN,
    BK,
    KH_TILE,
):
    _aStages = aStages
    _kFenceEvery = max(1, _aStages // 2)
    _kMChunks = kmchunks_for(BM)
    _slot_bytes = saq_slot_bytes(BM, KH_TILE)
    _K = D_INTER
    _K_HALF = k_half_for(_K)
    _K_TILES_TOTAL = k_tiles_total_for(_K, BK)
    _K_REAL = D_INTER if D_INTER_REAL is None else D_INTER_REAL
    _n_real_half = (_K_REAL + 127) // 128
    _kUnroll = kunroll_for(_K, BK)
    _kAS_per_chunk_dw = kas_per_chunk_dw_for(_K)
    _kBS_stride_n0_dw = kbs_stride_n0_dw_for(_K)
    _asc_chunk_div = 16 if const_expr(BM == 16) else 32
    _asc_per_mb = (BM // _asc_chunk_div) * _kAS_per_chunk_dw * 4
    _bq_bytes = bq_bytes_for(NE, N_OUT, _K)
    _bscale_bytes = bscale_bytes_for(NE, N_OUT, _K)
    _kbs_per_expert_dw = kbs_per_expert_dw_for(N_OUT, _K)
    _num_n_blocks = num_n_blocks_for(N_OUT, BN)
    _n_load_waves, _rows_per_wave, _kSubBlocks = tiling(BM)
    b_aux = 2 if use_nt else 0

    m_block_idx = _udiv(bx_i32, _num_n_blocks)
    n_block_idx = bx_i32 - m_block_idx * fx.Int32(_num_n_blocks)
    e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, m_block_idx)))
    m_row = m_block_idx * fx.Int32(BM)

    _asc_num_bytes = fx.Int64(i32_max_m_blocks) * fx.Int64(_asc_per_mb)
    ascale_tiles = _global_i32_buffer_tiles(arg_ascale, _asc_num_bytes, 1)
    bq_tiles = _global_i32_buffer_tiles(arg_bq, _bq_bytes, 4)
    bscale_tiles = _global_i32_buffer_tiles(arg_bscale, _bscale_bytes, 1)
    ascale_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    bscale_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    bq_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_aux), fx.Int32)
    bq_reg_lay = fx.make_layout(4, 1)
    scalar_reg_lay = fx.make_layout(1, 1)

    saq_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    lds_acc_base_i32 = saq_base_i32

    # A global->LDS DMA source (buffer tensor) + s_aq LDS dst tiles (flat i32, 128-bit).
    _aq_num_bytes = fx.Int64(i32_max_m_blocks) * fx.Int64(BM * _K_HALF)
    aq_dma_tiles4 = _global_i32_buffer_tiles(arg_aq, _aq_num_bytes, 4)
    s_aq_i32_flat = fx.make_view(
        fx.recast_iter(fx.Int32, lds_raw_ptr),
        fx.make_layout(_aStages * _slot_bytes // 4, 1),
    )
    s_aq_i32x4_tiles = fx.logical_divide(s_aq_i32_flat, fx.make_layout(4, 1))
    lds_a_read_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    lds_a_read_lay = fx.make_layout(4, 1)

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)

    b_load_s_base = []
    for j in range_constexpr(4):
        v = (e * fx.Int32(N_OUT) + n_block_idx * fx.Int32(BN) + wave * fx.Int32(BN // 4) + fx.Int32(j * 16)) * fx.Int32(
            _K_HALF
        )
        b_load_s_base.append(rocdl.readfirstlane(T.i32, v))

    mni_base = n_block_idx * fx.Int32(BN // 16 // 2) + wave * fx.Int32(BN // 64 // 2)
    b_scale_s_base = []
    for mw in range_constexpr(2):
        v = (e * fx.Int32(_kbs_per_expert_dw) + (mni_base + fx.Int32(mw)) * fx.Int32(_kBS_stride_n0_dw)) * fx.Int32(4)
        b_scale_s_base.append(rocdl.readfirstlane(T.i32, v))

    chunk_base = m_row // fx.Int32(16 if const_expr(BM == 16) else 32)
    a_scale_s_base = [
        rocdl.readfirstlane(
            T.i32,
            (chunk_base + fx.Int32(sub)) * fx.Int32(_kAS_per_chunk_dw) * fx.Int32(4),
        )
        for sub in range_constexpr(_kSubBlocks)
    ]

    v_voff_scale = ((lane_div_16 * fx.Int32(16)) + lane_mod_16) * fx.Int32(4)

    def load_a_scale_tile(kt):
        out = [None] * _kSubBlocks
        for sub in range_constexpr(_kSubBlocks):
            idx = (v_voff_scale + fx.Int32(kt * 256)) // fx.Int32(4)
            r = fx.make_rmem_tensor(scalar_reg_lay, fx.Int32)
            fx.copy(
                ascale_copy_atom,
                fx.slice(ascale_tiles, (None, idx)),
                r,
                soffset=a_scale_s_base[sub] // fx.Int32(4),
            )
            out[sub] = r.load()[0]
        return out

    def load_b_scale_tile(kt):
        imm = kt * (kBS_stride_k0_dw * 4)
        out = [None, None]
        for mw in range_constexpr(2):
            idx = (v_voff_scale + fx.Int32(imm)) // fx.Int32(4)
            r = fx.make_rmem_tensor(scalar_reg_lay, fx.Int32)
            fx.copy(
                bscale_copy_atom,
                fx.slice(bscale_tiles, (None, idx)),
                r,
                soffset=b_scale_s_base[mw] // fx.Int32(4),
            )
            out[mw] = r.load()[0]
        return out

    def load_b_half(b_slot, kt, half):
        if const_expr(kt * 2 + half >= _n_real_half):
            return
        v_voff_b = (lane_div_16 * fx.Int32(256)) + (lane_mod_16 * fx.Int32(16)) + fx.Int32(kt * 2048 + half * 1024)
        idx = v_voff_b // fx.Int32(16)
        for j in range_constexpr(4):
            r = fx.make_rmem_tensor(bq_reg_lay, fx.Int32)
            fx.copy(
                bq_copy_atom,
                fx.slice(bq_tiles, (None, idx)),
                r,
                soffset=b_load_s_base[j] // fx.Int32(4),
            )
            b_slot[j][half] = r

    def load_b_tile(kt):
        out = [[None, None] for _ in range(4)]
        for half in range_constexpr(2):
            load_b_half(out, kt, half)
        return out

    def issue_a_load_lds(slot, kt):
        for sub in range_constexpr(_kSubBlocks):
            lds_row = wave * fx.Int32(_rows_per_wave) + fx.Int32(sub * 8)
            car = m_row + lds_row + (lane // fx.Int32(8))
            _issue_a_load_lds(
                aq_dma_tiles4,
                s_aq_i32x4_tiles,
                slot,
                kt,
                car,
                lane,
                _slot_bytes,
                lds_row,
                KH_TILE=KH_TILE,
                k_half=_K_HALF,
            )

    A_SUBS = [[0]] if _kMChunks == 1 else [[2 * s, 2 * s + 1] for s in range(_kSubBlocks)]

    def issue_a_ds_read(slot, mchunks=None):
        sel = list(range(_kMChunks)) if mchunks is None else list(mchunks)
        lane_row = lane_mod_16
        lane_col = lane_div_16 * fx.Int32(16)
        mask = _lds_swizzle_mask(lane_row)
        a = [[None, None] for _ in range(_kMChunks)]
        for k in range_constexpr(2):
            lds_col = (lane_col + fx.Int32(k * 64)) ^ mask
            for i in sel:
                lds_row = lane_row + fx.Int32(i * 16)
                byte_off = fx.Int32(slot * _slot_bytes) + lds_row * fx.Int32(KH_TILE) + lds_col
                r = fx.make_rmem_tensor(lds_a_read_lay, fx.Int32)
                fx.copy(lds_a_read_atom, fx.slice(s_aq_i32x4_tiles, (None, byte_off // fx.Int32(16))), r)
                a[i][k] = r
        return a

    zero4 = fx.full(4, 0.0, fx.Float32)
    # Scaled down-proj MMA via fx.gemm + CDNA4 MFMA_Scale atoms (fp4 x fp4, e8m0
    # scales). opsel_a/opsel_b select the active 128-K half of the shared operand;
    # scale_a/scale_b carry the e8m0 words. Perf-neutral vs the raw
    # mfma_scale_f32_16x16x128_f8f6f4 intrinsic on gfx950.
    scale_atoms = _scale_mma_atoms("fp4")
    # accm[i][J] holds the running f32[4] accumulator as an rmem tensor.
    accm = [[None, None, None, None] for _ in range(_kMChunks)]

    def _mma(atom, cf, a_frag, b_frag, sa, sb):
        fx.gemm(atom, cf, a_frag, b_frag, cf, scale_a=sa, scale_b=sb)

    def mfma_sub(b_tile, a, a_scale_sub, b_scale_slot, init, sub, kt=0):
        _skip_h1 = (kt * 2 + 1) >= _n_real_half
        sa = a_scale_sub[sub]
        i0 = sub * 2
        i1 = sub * 2 + 1
        for J in range_constexpr(4):
            mni = J // 2
            in_b = J % 2
            sb = b_scale_slot[mni]
            b_J0 = b_tile[J][0]
            b_J1 = None if const_expr(_skip_h1) else b_tile[J][1]
            if const_expr(init):
                accm[i0][J] = fx.make_rmem_tensor(4, fx.Float32)
                accm[i0][J].store(zero4)
                if const_expr(_kMChunks > 1):
                    accm[i1][J] = fx.make_rmem_tensor(4, fx.Float32)
                    accm[i1][J].store(zero4)
            _mma(scale_atoms[(0, 0 + in_b)], accm[i0][J], a[i0][0], b_J0, sa, sb)
            if const_expr(_kMChunks > 1):
                _mma(scale_atoms[(1, 0 + in_b)], accm[i1][J], a[i1][0], b_J0, sa, sb)
            if const_expr(not _skip_h1):
                _mma(scale_atoms[(2, 2 + in_b)], accm[i0][J], a[i0][1], b_J1, sa, sb)
                if const_expr(_kMChunks > 1):
                    _mma(scale_atoms[(3, 2 + in_b)], accm[i1][J], a[i1][1], b_J1, sa, sb)

    def mfma_cluster(b_tile, a, a_scale_sub, b_scale_slot, init, kt=0):
        for sub in range_constexpr(len(A_SUBS)):
            mfma_sub(b_tile, a, a_scale_sub, b_scale_slot, init, sub, kt=kt)

    NSUB = len(A_SUBS)
    A_SUB_PREFETCH = 1

    def a_sub_walk(read_slot, mfma_body, after_last_read=None):
        frags = [None] * NSUB
        sched = [[] for _ in range_constexpr(NSUB)]
        for s in range_constexpr(NSUB):
            sched[max(0, s - A_SUB_PREFETCH)].append(s)
        for sub in range_constexpr(NSUB):
            for s in sched[sub]:
                frags[s] = issue_a_ds_read(read_slot, A_SUBS[s])
                if const_expr(s == NSUB - 1) and after_last_read is not None:
                    after_last_read()
            rocdl.sched_barrier(0)
            mfma_body(sub, frags[sub])
            rocdl.sched_barrier(0)

    def issue_a_ds_read_chunk_k(slot, i, k):
        lane_row = lane_mod_16
        lane_col = lane_div_16 * fx.Int32(16)
        mask = _lds_swizzle_mask(lane_row)
        lds_col = (lane_col + fx.Int32(k * 64)) ^ mask
        lds_row = lane_row + fx.Int32(i * 16)
        byte_off = fx.Int32(slot * _slot_bytes) + lds_row * fx.Int32(KH_TILE) + lds_col
        r = fx.make_rmem_tensor(lds_a_read_lay, fx.Int32)
        fx.copy(lds_a_read_atom, fx.slice(s_aq_i32x4_tiles, (None, byte_off // fx.Int32(16))), r)
        return r

    def mfma_chunk_k(b_tile, a_frag, a_scale_cur, b_scale_cur, init, sub, loc, k, kt=0):
        if const_expr(k == 1 and (kt * 2 + 1) >= _n_real_half):
            return
        osa = (0 if k == 0 else 2) + loc
        osb_base = 0 if k == 0 else 2
        sa = a_scale_cur[sub]
        i = sub * 2 + loc
        for J in range_constexpr(4):
            mni = J // 2
            in_b = J % 2
            sb = b_scale_cur[mni]
            b_Jk = b_tile[J][k]
            if const_expr(init and k == 0):
                accm[i][J] = fx.make_rmem_tensor(4, fx.Float32)
                accm[i][J].store(zero4)
            _mma(scale_atoms[(osa, osb_base + in_b)], accm[i][J], a_frag, b_Jk, sa, sb)

    def _kloop_fence():
        gpu.barrier()

    if const_expr(_K_TILES_TOTAL <= kStages):
        a_scale_v = [load_a_scale_tile(kt) for kt in range_constexpr(_K_TILES_TOTAL)]
        b_scale_v = [load_b_scale_tile(kt) for kt in range_constexpr(_K_TILES_TOTAL)]
        b = [load_b_tile(kt) for kt in range_constexpr(_K_TILES_TOTAL)]
        for S in range_constexpr(_K_TILES_TOTAL):
            kt = S
            slot = kt % kStages
            _kloop_fence()
            a = issue_a_ds_read(slot)
            a_scale_sub = [a_scale_v[kt][sub] for sub in range_constexpr(_kSubBlocks)]
            mfma_cluster(b[slot], a, a_scale_sub, b_scale_v[slot], init=(S == 0), kt=kt)
    elif const_expr(epilog == "atomic" and BM == 64):
        # Ping-pong B by half-tile (32 VGPRs) and stream A per M-chunk to stay
        # within 128 VGPRs (4w/SIMD); issue next B half=0 and scales before A DMA.
        b_cur = load_b_tile(0)
        as_cur = load_a_scale_tile(0)
        bs_cur = load_b_scale_tile(0)

        for kt in range_constexpr(_K_TILES_TOTAL):
            slot = kt % _aStages
            if const_expr(kt % _kFenceEvery == 0):
                _kloop_fence()

            for i in range_constexpr(_kMChunks):
                a_i = issue_a_ds_read_chunk_k(slot, i, 0)
                rocdl.sched_barrier(0)
                mfma_chunk_k(b_cur, a_i, as_cur, bs_cur, kt == 0, i // 2, i % 2, 0, kt=kt)
                rocdl.sched_barrier(0)

            # b_cur[J][0] is dead: reload next K-tile's half=0 AND scales FIRST in FIFO
            if const_expr(kt + 1 < _K_TILES_TOTAL):
                load_b_half(b_cur, kt + 1, 0)
                as_next = load_a_scale_tile(kt + 1)
                bs_next = load_b_scale_tile(kt + 1)

            for i in range_constexpr(_kMChunks):
                a_i = issue_a_ds_read_chunk_k(slot, i, 1)
                # Issue the next pair of A LDS slots ONLY on odd kt after the last
                # ds_read of the current pair so no ds_read follows buffer_load..lds
                # within the same barrier epoch (eliminates LLVM's vmcnt(0) stalls).
                if const_expr(i == _kMChunks - 1 and (kt % 2 == 1) and (kt + 1 < _K_TILES_TOTAL)):
                    issue_a_load_lds((kt + 1) % _aStages, kt + 1)
                    if const_expr(kt + 2 < _K_TILES_TOTAL):
                        issue_a_load_lds((kt + 2) % _aStages, kt + 2)
                rocdl.sched_barrier(0)
                mfma_chunk_k(b_cur, a_i, as_cur, bs_cur, False, i // 2, i % 2, 1, kt=kt)
                rocdl.sched_barrier(0)

            if const_expr(kt + 1 < _K_TILES_TOTAL):
                load_b_half(b_cur, kt + 1, 1)
                as_cur = as_next
                bs_cur = bs_next
    else:
        # Software-pipeline the B tiles instead of preloading all _K_TILES_TOTAL of
        # them: preloading all K tiles keeps every B fragment live across the whole
        # k-loop (>=384 VGPR for K=3072/BK=256), which forces the f32 accumulators
        # into AGPRs and drops occupancy to 1 wave/SIMD. Keeping only _bPF B tiles
        # resident (one-ahead prefetch) lets the accumulators stay in ArchVGPRs and
        # restores 2 waves/SIMD. A stays LDS-double-buffered as before.
        _bPF = 2
        b_pf = [load_b_tile(kt) for kt in range_constexpr(_bPF)]
        as_pf = [load_a_scale_tile(kt) for kt in range_constexpr(_bPF)]
        bs_pf = [load_b_scale_tile(kt) for kt in range_constexpr(_bPF)]

        for OFFSET in range_constexpr(_kUnroll):
            kt = OFFSET
            slot = kt % _aStages
            next_kt = kStages + OFFSET
            write_slot = next_kt % _aStages
            ring = kt % _bPF
            if const_expr(kt % _kFenceEvery == 0):
                _kloop_fence()
            b_cur = b_pf[ring]
            as_cur = as_pf[ring]
            bs_cur = bs_pf[ring]

            def _body(sub, a):
                mfma_sub(b_cur, a, as_cur, bs_cur, OFFSET == 0, sub)

            def _after_reads():
                issue_a_load_lds(write_slot, next_kt)

            a_sub_walk(slot, _body, _after_reads)

            b_next_kt = kt + _bPF
            if const_expr(b_next_kt < _K_TILES_TOTAL):
                b_pf[ring] = load_b_tile(b_next_kt)
                as_pf[ring] = load_a_scale_tile(b_next_kt)
                bs_pf[ring] = load_b_scale_tile(b_next_kt)

        for S in range_constexpr(kStages):
            kt = _K_TILES_TOTAL - kStages + S
            slot = kt % _aStages
            ring = kt % _bPF
            if const_expr(kt % _kFenceEvery == 0):
                _kloop_fence()
            b_cur = b_pf[ring]
            as_cur = as_pf[ring]
            bs_cur = bs_pf[ring]

            def _tail(sub, a):
                mfma_sub(b_cur, a, as_cur, bs_cur, False, sub)

            a_sub_walk(slot, _tail)

    # Materialize the f32[4] accumulators as raw vector values for the (raw) epilogs.
    accm = [[accm[i][J].load().ir_value() for J in range(4)] for i in range(_kMChunks)]

    if const_expr(epilog != "nonatomic"):
        gpu.barrier()

    if epilog == "nonatomic":
        _flat_bf16_epilog(accm, arg_out, m_row, n_block_idx, wave, lane, N_OUT, BN, _kMChunks)
    elif epilog == "nonatomic_cshuffle":
        _cshuffle_flat_bf16_epilog(
            lds_acc_base_i32,
            accm,
            arg_out,
            m_row,
            n_block_idx,
            wave,
            lane,
            BM,
            N_OUT,
            BN,
        )
    elif epilog == "nonatomic_fp8":
        tid_i32 = fx.Int32(gpu.thread_id("x"))
        _flat_mxfp8_epilog(
            accm,
            arg_out,
            arg_out_scale,
            m_row,
            n_block_idx,
            wave,
            lane,
            tid_i32,
            N_OUT,
            BN,
            lds_acc_base_i32,
            _kMChunks,
        )
    elif epilog == "nonatomic_mxfp4":
        tid_i32 = fx.Int32(gpu.thread_id("x"))
        _flat_mxfp4_epilog(
            accm,
            arg_out,
            arg_out_scale,
            m_row,
            n_block_idx,
            wave,
            lane,
            tid_i32,
            N_OUT,
            BN,
            lds_acc_base_i32,
            _kMChunks,
        )
    else:
        _atomic_bf16_epilog(
            lds_acc_base_i32,
            accm,
            arg_out,
            arg_stids,
            arg_sweights,
            m_row,
            n_block_idx,
            wave,
            lane,
            i32_M,
            BM,
            N_OUT,
            BN,
        )


def _flat_bf16_epilog(accm, arg_out, m_row, n_block_idx, wave, lane, N_OUT, BN, kMChunks):
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    row_base = m_row + lane_div_16 * fx.Int32(4)
    gn_base = n_block_idx * fx.Int32(BN) + wave * fx.Int32(BN // 4) + lane_mod_16
    byte_base = (fx.Int64(row_base) * fx.Int64(N_OUT) + fx.Int64(gn_base)) * 2
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(4):
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                const_off = ((i * 16 + v) * N_OUT + J * 16) * 2
                bf = fx.full(1, vec[v], fx.Float32).to(fx.BFloat16)
                fx.ptr_store(
                    bf, global_typed_ptr(arg_out, T.bf16, align=2, byte_offset=byte_base + fx.Int64(const_off))
                )


def _cshuffle_flat_bf16_epilog(lds_acc_base_i32, accm, arg_out, m_row, n_block_idx, wave, lane, BM, N_OUT, BN):
    _iC = BM // 16
    _REPS = BM // 8
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // 32
    n_lane = tx_i32 % 32
    col_start = n_lane * 2

    for i in range_constexpr(_iC):
        row_base = fx.Int32(i * 16) + lane_div_16 * fx.Int32(4)
        for J in range_constexpr(4):
            col = wave * fx.Int32(64) + fx.Int32(J * 16) + lane_mod_16
            bf4 = Vec(accm[i][J]).to(fx.BFloat16)
            for v in range_constexpr(4):
                idx = (row_base + fx.Int32(v)) * fx.Int32(BN) + col
                fx.ptr_store(bf4[v], lds_typed_ptr(lds_acc_base_i32, T.bf16, align=2, byte_offset=idx * fx.Int32(2)))
    gpu.barrier()
    for mr in range_constexpr(_REPS):
        row_local = fx.Int32(mr * 8) + m_lane
        sorted_row = m_row + row_local
        for s in range_constexpr(4):
            idx0 = row_local * fx.Int32(BN) + col_start + fx.Int32(s * 64)
            pk = lds_vec_load(lds_acc_base_i32, idx0 * 2, T.vec(2, T.bf16), T.bf16, align=4)
            n_col = n_block_idx * fx.Int32(BN) + col_start + fx.Int32(s * 64)
            elem = fx.Int64(sorted_row) * fx.Int64(N_OUT) + fx.Int64(n_col)
            fx.ptr_store(pk, global_typed_ptr(arg_out, T.bf16, align=4, byte_offset=elem * 2))


@flyc.jit
def _flat_mxfp8_epilog(
    accm,
    arg_out,
    arg_out_scale,
    m_row,
    n_block_idx,
    wave,
    lane,
    tid_i32,
    N_OUT,
    BN,
    lds_acc_base_i32,
    kMChunks,
):
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    NBLK = BN // 32
    m_lane = tid_i32 // fx.Int32(16)
    n_lane = tid_i32 % fx.Int32(16)
    wave_grp = n_lane // fx.Int32(4)
    kk = n_lane % fx.Int32(4)
    _m_base = m_row + m_lane
    _q_row0 = fx.Int64(_m_base) * fx.Int64(N_OUT)
    _s_row0 = fx.Int64(_m_base) * fx.Int64(N_OUT // 32)

    _MC_PER_PASS = min(kMChunks, 4)
    _NPASS = kMChunks // _MC_PER_PASS

    for p in range_constexpr(_NPASS):
        if const_expr(p > 0):
            gpu.barrier()
        for ii in range_constexpr(_MC_PER_PASS):
            i = p * _MC_PER_PASS + ii
            row_base = fx.Int32(ii * 16) + lane_div_16 * fx.Int32(4)
            for J in range_constexpr(4):
                col = wave * fx.Int32(BN // 4) + fx.Int32(J * 16) + lane_mod_16
                vec = Vec(accm[i][J])
                for v in range_constexpr(4):
                    idx = (row_base + fx.Int32(v)) * fx.Int32(BN) + col
                    fx.ptr_store(vec[v], lds_typed_ptr(lds_acc_base_i32, T.f32, byte_offset=idx * fx.Int32(4)))
        gpu.barrier()

        for ii in range_constexpr(_MC_PER_PASS):
            mr = p * _MC_PER_PASS + ii
            for half in range_constexpr(NBLK // 4):
                row_local = fx.Int32(ii * 16) + m_lane
                group = wave_grp + fx.Int32(half * 4)
                col0 = group * fx.Int32(32) + kk * fx.Int32(8)
                base_idx = row_local * fx.Int32(BN) + col0
                v0 = lds_vec_load(lds_acc_base_i32, base_idx * fx.Int32(4), T.vec(4, T.f32), T.f32, align=16)
                v1 = lds_vec_load(
                    lds_acc_base_i32, (base_idx + fx.Int32(4)) * fx.Int32(4), T.vec(4, T.f32), T.f32, align=16
                )
                r = [v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]]
                amax_f = fx.absf(r[0])
                for e in range_constexpr(1, 8):
                    amax_f = fx.maxnumf(amax_f, fx.absf(r[e]))
                amax = amax_f.bitcast(fx.Uint32) >> fx.Int32(16)
                amax_dpp = _inline_dpp_quad_amax(amax)
                f32b = amax_dpp << fx.Int32(16)
                e8m0, qscale_f = _e8m0_from_amax_fp8(f32b.bitcast(fx.Float32))
                e8 = _raw(e8m0)
                qscale = _raw(qscale_f)
                _v2i16 = T.vec(2, T.i16)
                _zero = _raw(fx.full(2, 0, fx.Int16))
                p0 = rocdl.cvt_scalef32_pk_fp8_f32(_v2i16, _zero, _raw(r[0]), _raw(r[1]), qscale, False)
                p0 = rocdl.cvt_scalef32_pk_fp8_f32(_v2i16, p0, _raw(r[2]), _raw(r[3]), qscale, True)
                p1 = rocdl.cvt_scalef32_pk_fp8_f32(_v2i16, _zero, _raw(r[4]), _raw(r[5]), qscale, False)
                p1 = rocdl.cvt_scalef32_pk_fp8_f32(_v2i16, p1, _raw(r[6]), _raw(r[7]), qscale, True)
                p0 = Vec(p0).bitcast(fx.Int32)[0]
                p1 = Vec(p1).bitcast(fx.Int32)[0]
                global_col = n_block_idx * fx.Int32(BN) + col0
                blk = n_block_idx * fx.Int32(NBLK) + group
                q_byte = _q_row0 + fx.Int64(mr * 16 * N_OUT) + fx.Int64(global_col)
                s_byte = _s_row0 + fx.Int64(mr * 16 * (N_OUT // 32)) + fx.Int64(blk)
                pk = Vec.from_elements([p0, p1], fx.Int32)
                fx.generic_store(global_typed_ptr(arg_out, T.i32, align=8, byte_offset=q_byte), pk, nontemporal=True)
                if kk == fx.Int32(0):
                    fx.ptr_store(fx.Int8(e8), global_typed_ptr(arg_out_scale, T.i8, align=1, byte_offset=s_byte))


@flyc.jit
def _flat_mxfp4_epilog(
    accm,
    arg_out,
    arg_out_scale,
    m_row,
    n_block_idx,
    wave,
    lane,
    tid_i32,
    N_OUT,
    BN,
    lds_acc_base_i32,
    kMChunks,
):
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    for i in range_constexpr(kMChunks):
        row_base = fx.Int32(i * 16) + lane_div_16 * fx.Int32(4)
        for J in range_constexpr(4):
            col = wave * fx.Int32(BN // 4) + fx.Int32(J * 16) + lane_mod_16
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                idx = (row_base + fx.Int32(v)) * fx.Int32(BN) + col
                fx.ptr_store(vec[v], lds_typed_ptr(lds_acc_base_i32, T.f32, byte_offset=idx * fx.Int32(4)))
    gpu.barrier()

    NBLK = BN // 32
    m_lane = tid_i32 // fx.Int32(16)
    n_lane = tid_i32 % fx.Int32(16)
    wave_grp = n_lane // fx.Int32(4)
    kk = n_lane % fx.Int32(4)
    _m_base = m_row + m_lane
    _q_row0 = fx.Int64(_m_base) * fx.Int64(N_OUT // 2)
    _s_row0 = fx.Int64(_m_base) * fx.Int64(N_OUT // 32)
    _blocks = [(mr, half) for mr in range(kMChunks) for half in range(NBLK // 4)]

    def _issue_load(mr, half):
        row_local = fx.Int32(mr * 16) + m_lane
        group = wave_grp + fx.Int32(half * 4)
        col0 = group * fx.Int32(32) + kk * fx.Int32(8)
        base_idx = row_local * fx.Int32(BN) + col0
        v0 = lds_vec_load(lds_acc_base_i32, base_idx * fx.Int32(4), T.vec(4, T.f32), T.f32, align=16)
        v1 = lds_vec_load(lds_acc_base_i32, (base_idx + fx.Int32(4)) * fx.Int32(4), T.vec(4, T.f32), T.f32, align=16)
        return [v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]], group, col0

    _r_next, _grp_next, _col0_next = _issue_load(*_blocks[0])
    for _bi in range_constexpr(len(_blocks)):
        mr, half = _blocks[_bi]
        r, group, col0 = _r_next, _grp_next, _col0_next
        if _bi + 1 < len(_blocks):
            _r_next, _grp_next, _col0_next = _issue_load(*_blocks[_bi + 1])
        if True:
            amax_f = fx.absf(r[0])
            for e in range_constexpr(1, 8):
                amax_f = fx.maxnumf(amax_f, fx.absf(r[e]))
            amax = amax_f.bitcast(fx.Uint32) >> fx.Int32(16)
            amax_dpp = _inline_dpp_quad_amax(amax)
            f32b = amax_dpp << fx.Int32(16)
            e8m0, qscale_f = _e8m0_from_amax(f32b.bitcast(fx.Float32))
            e8 = _raw(e8m0)
            qscale = _raw(qscale_f)
            packed = _raw(fx.Int32(0))
            packed = rocdl.cvt_scalef32_pk_fp4_f32(T.i32, packed, _raw(r[0]), _raw(r[1]), qscale, 0)
            packed = rocdl.cvt_scalef32_pk_fp4_f32(T.i32, packed, _raw(r[2]), _raw(r[3]), qscale, 1)
            packed = rocdl.cvt_scalef32_pk_fp4_f32(T.i32, packed, _raw(r[4]), _raw(r[5]), qscale, 2)
            packed = rocdl.cvt_scalef32_pk_fp4_f32(T.i32, packed, _raw(r[6]), _raw(r[7]), qscale, 3)
            global_col = n_block_idx * fx.Int32(BN) + col0
            blk = n_block_idx * fx.Int32(NBLK) + group
            q_byte = _q_row0 + fx.Int64(mr * 16 * (N_OUT // 2)) + fx.Int64(global_col // fx.Int32(2))
            s_byte = _s_row0 + fx.Int64(mr * 16 * (N_OUT // 32)) + fx.Int64(blk)
            fx.generic_store(global_typed_ptr(arg_out, T.i32, align=4, byte_offset=q_byte), packed, nontemporal=True)
            if kk == fx.Int32(0):
                fx.ptr_store(fx.Int8(e8), global_typed_ptr(arg_out_scale, T.i8, align=1, byte_offset=s_byte))


@flyc.jit
def _atomic_bf16_epilog(
    lds_acc_base_i32,
    accm,
    arg_out,
    arg_stids,
    arg_sweights,
    m_row,
    n_block_idx,
    wave,
    lane,
    i32_M,
    BM,
    N_OUT,
    BN,
):
    _kMChunks = kmchunks_for(BM)
    _pass_chunks = min(_kMChunks, 2)
    _n_passes = _kMChunks // _pass_chunks
    _pass_m_reps = (_pass_chunks * 16) // 8
    # Stride BN+4 (260 f32 = 1040 B): 4*260 % 32 == 16, so lanes 0..15 (row 0)
    # and lanes 16..31 (row 4) hit disjoint 16-bank halves (0% bank conflicts).
    _lds_stride = BN + 4
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)

    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // 32
    n_lane = tx_i32 % 32
    col_start = n_lane * 2
    stids_base = _global_base_ptr1(arg_stids)
    sweights_base = _global_base_ptr1(arg_sweights)

    M_REPS = BM // 8
    packed = []
    weight = []
    for mr in range_constexpr(M_REPS):
        sorted_pos = m_row + fx.Int32(mr * 8) + m_lane
        packed.append(llvm.load(T.i32, _gep1(stids_base, sorted_pos * fx.Int32(4)), invariant=True))
        weight.append(llvm.load(T.f32, _gep1(sweights_base, sorted_pos * fx.Int32(4)), invariant=True))
    rocdl.sched_barrier(0)

    for p in range_constexpr(_n_passes):
        if const_expr(p > 0):
            gpu.barrier()
        for ii in range_constexpr(_pass_chunks):
            i = p * _pass_chunks + ii
            row_base = fx.Int32(ii * 16) + lane_div_16 * fx.Int32(4)
            for J in range_constexpr(4):
                col = wave * fx.Int32(64) + fx.Int32(J * 16) + lane_mod_16
                vec = Vec(accm[i][J])
                for v in range_constexpr(4):
                    idx = (row_base + fx.Int32(v)) * fx.Int32(_lds_stride) + col
                    fx.ptr_store(vec[v], lds_typed_ptr(lds_acc_base_i32, T.f32, byte_offset=idx * fx.Int32(4)))

        gpu.barrier()
        if const_expr(p == 0):
            rocdl.s_waitcnt(vmcnt=0)

        for lm in range_constexpr(_pass_m_reps):
            mr = p * _pass_m_reps + lm
            row_in_pass = fx.Int32(lm * 8) + m_lane
            token_id = packed[mr] & fx.Int32(0x00FFFFFF)
            if token_id < i32_M:
                row_base_addr = token_id * fx.Int32(N_OUT) + n_block_idx * fx.Int32(BN) + col_start
                # Batch all 4 ds_read_b64 before global_atomic_pk_add_bf16 so
                # LLVM pipelines LDS reads instead of serializing 4x lgkmcnt(0).
                v2s = [
                    lds_vec_load(
                        lds_acc_base_i32,
                        (row_in_pass * fx.Int32(_lds_stride) + col_start + fx.Int32(s * 64)) * fx.Int32(4),
                        T.vec(2, T.f32),
                        T.f32,
                        align=8,
                    )
                    for s in range_constexpr(4)
                ]
                for s in range_constexpr(4):
                    v2 = v2s[s]
                    pk = Vec.from_elements([v2[0] * weight[mr], v2[1] * weight[mr]], fx.Float32).to(fx.BFloat16)
                    off = (row_base_addr + fx.Int32(s * 64)) * fx.Int32(2)
                    out_ptr = global_typed_ptr(arg_out, T.bf16, align=4, byte_offset=off)
                    fx.atomic_add(out_ptr, pk, syncscope="agent")


@flyc.jit
def _atomic_bf16_epilog_agpr(
    lds_acc_base_i32,
    accm,
    arg_out,
    arg_stids,
    arg_sweights,
    m_row,
    n_block_idx,
    wave,
    lane,
    i32_M,
    BM_EFF,
    N_OUT,
    BN,
):
    _kMChunks = kmchunks_for(BM_EFF)
    # 64 rows per pass (stride=BN+4=260 f32 -> 66,560 B, 0% LDS bank conflicts,
    # 0 v_accvgpr reads since ds_write_b32 stores directly from AGPR on gfx950).
    _pass_chunks = min(_kMChunks, 4)
    _n_passes = _kMChunks // _pass_chunks
    _pass_m_reps = (_pass_chunks * 16) // 8
    _lds_stride = BN + 4
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)

    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // 32
    n_lane = tx_i32 % 32
    col_start = n_lane * 2
    stids_base = _global_base_ptr1(arg_stids)
    sweights_base = _global_base_ptr1(arg_sweights)

    M_REPS = BM_EFF // 8
    packed = []
    weight = []
    for mr in range_constexpr(M_REPS):
        sorted_pos = m_row + fx.Int32(mr * 8) + m_lane
        packed.append(llvm.load(T.i32, _gep1(stids_base, sorted_pos * fx.Int32(4)), invariant=True))
        weight.append(llvm.load(T.f32, _gep1(sweights_base, sorted_pos * fx.Int32(4)), invariant=True))
    rocdl.sched_barrier(0)

    for p in range_constexpr(_n_passes):
        if const_expr(p > 0):
            gpu.barrier()
        for ii in range_constexpr(_pass_chunks):
            i = p * _pass_chunks + ii
            row_base = fx.Int32(ii * 16) + lane_div_16 * fx.Int32(4)
            for J in range_constexpr(4):
                col = wave * fx.Int32(64) + fx.Int32(J * 16) + lane_mod_16
                vec = accm[i][J].load()
                for v in range_constexpr(4):
                    idx = (row_base + fx.Int32(v)) * fx.Int32(_lds_stride) + col
                    fx.ptr_store(vec[v], lds_typed_ptr(lds_acc_base_i32, T.f32, byte_offset=idx * fx.Int32(4)))

        gpu.barrier()
        if const_expr(p == 0):
            rocdl.s_waitcnt(vmcnt=0)

        for lm in range_constexpr(_pass_m_reps):
            mr = p * _pass_m_reps + lm
            row_in_pass = fx.Int32(lm * 8) + m_lane
            token_id = packed[mr] & fx.Int32(0x00FFFFFF)
            if token_id < i32_M:
                row_base_addr = token_id * fx.Int32(N_OUT) + n_block_idx * fx.Int32(BN) + col_start
                v2s = [
                    lds_vec_load(
                        lds_acc_base_i32,
                        (row_in_pass * fx.Int32(_lds_stride) + col_start + fx.Int32(s * 64)) * fx.Int32(4),
                        T.vec(2, T.f32),
                        T.f32,
                        align=8,
                    )
                    for s in range_constexpr(4)
                ]
                for s in range_constexpr(4):
                    v2 = v2s[s]
                    pk = Vec.from_elements([v2[0] * weight[mr], v2[1] * weight[mr]], fx.Float32).to(fx.BFloat16)
                    off = (row_base_addr + fx.Int32(s * 64)) * fx.Int32(2)
                    out_ptr = global_typed_ptr(arg_out, T.bf16, align=4, byte_offset=off)
                    fx.atomic_add(out_ptr, pk, syncscope="agent")


@flyc.jit
def _gemm2_agpr_body(
    lds_raw_ptr,
    arg_aq,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_stids,
    arg_sweights,
    i32_M,
    i32_max_m_blocks,
    arg_out,
    m_block_idx,
    n_block_idx,
    e,
    lane,
    wave,
    *,
    BM_EFF,
    BM_ROUTING,
    use_nt,
    NE,
    N_OUT,
    D_INTER,
    D_INTER_REAL=None,
    aStages=3,
    BN=256,
    BK=256,
    KH_TILE=128,
):
    _kMChunks = kmchunks_for(BM_EFF)
    _slot_bytes = saq_slot_bytes(BM_EFF, KH_TILE)
    _K = D_INTER
    _K_HALF = k_half_for(_K)
    _K_TILES_TOTAL = k_tiles_total_for(_K, BK)
    _K_REAL = D_INTER if D_INTER_REAL is None else D_INTER_REAL
    _n_real_half = (_K_REAL + 127) // 128
    _kAS_per_chunk_dw = kas_per_chunk_dw_for(_K)
    _kBS_stride_n0_dw = kbs_stride_n0_dw_for(_K)
    _asc_per_routing_mb = (BM_ROUTING // 32) * _kAS_per_chunk_dw * 4
    _bq_bytes = bq_bytes_for(NE, N_OUT, _K)
    _bscale_bytes = bscale_bytes_for(NE, N_OUT, _K)
    _kbs_per_expert_dw = kbs_per_expert_dw_for(N_OUT, _K)
    _n_load_waves, _rows_per_wave, _kSubBlocks = tiling(BM_EFF)
    b_aux = 2 if use_nt else 0

    m_row = m_block_idx * fx.Int32(BM_ROUTING)

    _aq_num_bytes = fx.Int64(i32_max_m_blocks) * fx.Int64(BM_ROUTING * _K_HALF)
    _asc_num_bytes = fx.Int64(i32_max_m_blocks) * fx.Int64(_asc_per_routing_mb)
    aq_dma_tiles4 = _global_i32_buffer_tiles(arg_aq, _aq_num_bytes, 4)
    ascale_tiles = _global_i32_buffer_tiles(arg_ascale, _asc_num_bytes, 1)
    bq_tiles = _global_i32_buffer_tiles(arg_bq, _bq_bytes, 4)
    bscale_tiles = _global_i32_buffer_tiles(arg_bscale, _bscale_bytes, 1)
    ascale_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    bscale_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    bq_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_aux), fx.Int32)
    bq_reg_lay = fx.make_layout(4, 1)
    scalar_reg_lay = fx.make_layout(1, 1)

    saq_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    s_aq_i32_flat = fx.make_view(
        fx.recast_iter(fx.Int32, lds_raw_ptr),
        fx.make_layout(aStages * _slot_bytes // 4, 1),
    )
    s_aq_i32x4_tiles = fx.logical_divide(s_aq_i32_flat, fx.make_layout(4, 1))
    lds_a_read_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    lds_a_read_lay = fx.make_layout(4, 1)

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)

    b_load_s_base = []
    for j in range_constexpr(4):
        v = (e * fx.Int32(N_OUT) + n_block_idx * fx.Int32(BN) + wave * fx.Int32(BN // 4) + fx.Int32(j * 16)) * fx.Int32(
            _K_HALF
        )
        b_load_s_base.append(rocdl.readfirstlane(T.i32, v))

    mni_base = n_block_idx * fx.Int32(BN // 16 // 2) + wave * fx.Int32(BN // 64 // 2)
    b_scale_s_base = []
    for mw in range_constexpr(2):
        v = (e * fx.Int32(_kbs_per_expert_dw) + (mni_base + fx.Int32(mw)) * fx.Int32(_kBS_stride_n0_dw)) * fx.Int32(4)
        b_scale_s_base.append(rocdl.readfirstlane(T.i32, v))

    chunk_base = m_row // fx.Int32(32)
    a_scale_s_base = [
        rocdl.readfirstlane(
            T.i32,
            (chunk_base + fx.Int32(sub)) * fx.Int32(_kAS_per_chunk_dw) * fx.Int32(4),
        )
        for sub in range_constexpr(_kSubBlocks)
    ]
    v_voff_scale = ((lane_div_16 * fx.Int32(16)) + lane_mod_16) * fx.Int32(4)

    def load_a_scale_tile(kt):
        out = [None] * _kSubBlocks
        for sub in range_constexpr(_kSubBlocks):
            idx = (v_voff_scale + fx.Int32(kt * 256)) // fx.Int32(4)
            r = fx.make_rmem_tensor(scalar_reg_lay, fx.Int32)
            fx.copy(
                ascale_copy_atom, fx.slice(ascale_tiles, (None, idx)), r, soffset=a_scale_s_base[sub] // fx.Int32(4)
            )
            out[sub] = r.load()[0]
        return out

    def load_b_scale_tile(kt):
        imm = kt * (kBS_stride_k0_dw * 4)
        out = [None, None]
        for mw in range_constexpr(2):
            idx = (v_voff_scale + fx.Int32(imm)) // fx.Int32(4)
            r = fx.make_rmem_tensor(scalar_reg_lay, fx.Int32)
            fx.copy(bscale_copy_atom, fx.slice(bscale_tiles, (None, idx)), r, soffset=b_scale_s_base[mw] // fx.Int32(4))
            out[mw] = r.load()[0]
        return out

    def load_b_j_half(b_slot, kt, j, half):
        if const_expr(kt * 2 + half >= _n_real_half):
            return
        v_voff_b = (lane_div_16 * fx.Int32(256)) + (lane_mod_16 * fx.Int32(16)) + fx.Int32(kt * 2048 + half * 1024)
        idx = v_voff_b // fx.Int32(16)
        r = fx.make_rmem_tensor(bq_reg_lay, fx.Int32)
        fx.copy(bq_copy_atom, fx.slice(bq_tiles, (None, idx)), r, soffset=b_load_s_base[j] // fx.Int32(4))
        b_slot[j][half] = r

    def load_b_half(b_slot, kt, half):
        for j in range_constexpr(4):
            load_b_j_half(b_slot, kt, j, half)

    def load_b_tile(kt):
        out = [[None, None] for _ in range(4)]
        for half in range_constexpr(2):
            load_b_half(out, kt, half)
        return out

    def issue_a_load_lds_one(slot, kt, sub):
        lds_row = wave * fx.Int32(_rows_per_wave) + fx.Int32(sub * 8)
        car = m_row + lds_row + (lane // fx.Int32(8))
        _issue_a_load_lds(
            aq_dma_tiles4,
            s_aq_i32x4_tiles,
            slot,
            kt,
            car,
            lane,
            _slot_bytes,
            lds_row,
            KH_TILE=KH_TILE,
            k_half=_K_HALF,
        )

    def issue_a_load_lds(slot, kt):
        for sub in range_constexpr(_kSubBlocks):
            issue_a_load_lds_one(slot, kt, sub)

    def issue_a_ds_read_sub_k(slot, sub_begin, sub_count, k):
        lane_row = lane_mod_16
        lane_col = lane_div_16 * fx.Int32(16)
        mask = _lds_swizzle_mask(lane_row)
        lds_col = (lane_col + fx.Int32(k * 64)) ^ mask
        a_out = [None] * (sub_count * 2)
        for idx_s in range_constexpr(sub_count * 2):
            i = sub_begin * 2 + idx_s
            lds_row = lane_row + fx.Int32(i * 16)
            byte_off = fx.Int32(slot * _slot_bytes) + lds_row * fx.Int32(KH_TILE) + lds_col
            r = fx.make_rmem_tensor(lds_a_read_lay, fx.Int32)
            fx.copy(lds_a_read_atom, fx.slice(s_aq_i32x4_tiles, (None, byte_off // fx.Int32(16))), r)
            a_out[idx_s] = r
        return a_out

    zero4 = fx.full(4, 0.0, fx.Float32)
    zero_acc = fx.make_rmem_tensor(4, fx.Float32)
    zero_acc.store(zero4)
    scale_atoms = _scale_mma_atoms("fp4")
    accm = [[fx.make_rmem_tensor(4, fx.Float32) for _ in range(4)] for _ in range(_kMChunks)]
    for i in range_constexpr(_kMChunks):
        for J in range_constexpr(4):
            reg.register_place(accm[i][J], reg.rocdl.AGPR32, start_idx=(i * 4 + J) * 4)

    def mfma_sub_k(b_tile, a_frags, a_scale_cur, b_scale_cur, sub_begin, sub_count, k, init=False, kt=0):
        if const_expr(k == 1 and (kt * 2 + 1) >= _n_real_half):
            return
        osa0 = 0 if k == 0 else 2
        osa1 = 1 if k == 0 else 3
        osb_base = 0 if k == 0 else 2
        for ds in range_constexpr(sub_count):
            sub = sub_begin + ds
            sa = a_scale_cur[sub]
            i0 = sub * 2
            i1 = sub * 2 + 1
            a0 = a_frags[ds * 2]
            a1 = a_frags[ds * 2 + 1]
            for J in range_constexpr(4):
                mni, in_b = J // 2, J % 2
                sb = b_scale_cur[mni]
                b_Jk = b_tile[J][k]
                c0 = zero_acc if const_expr(init and k == 0) else accm[i0][J]
                c1 = zero_acc if const_expr(init and k == 0) else accm[i1][J]
                fx.gemm(scale_atoms[(osa0, osb_base + in_b)], accm[i0][J], a0, b_Jk, c0, scale_a=sa, scale_b=sb)
                fx.gemm(scale_atoms[(osa1, osb_base + in_b)], accm[i1][J], a1, b_Jk, c1, scale_a=sa, scale_b=sb)

    for slot in range_constexpr(min(kStages, _K_TILES_TOTAL)):
        issue_a_load_lds(slot, slot)
    _bPF = min(2, _K_TILES_TOTAL)
    b_pf = [load_b_tile(kt) for kt in range_constexpr(_bPF)]
    as_pf = [load_a_scale_tile(kt) for kt in range_constexpr(_bPF)]
    bs_pf = [load_b_scale_tile(kt) for kt in range_constexpr(_bPF)]

    _n_m_groups = _kSubBlocks // 2

    for kt in range_constexpr(_K_TILES_TOTAL):
        slot = kt % aStages
        ring = kt % _bPF
        if const_expr(kt % 2 == 0):
            gpu.barrier()
        b_cur = b_pf[ring]
        as_cur = as_pf[ring]
        bs_cur = bs_pf[ring]
        b_next_kt = kt + _bPF

        for mg in range_constexpr(_n_m_groups):
            a_mg = issue_a_ds_read_sub_k(slot, mg * 2, 2, 0)
            mfma_sub_k(b_cur, a_mg, as_cur, bs_cur, mg * 2, 2, 0, init=(kt == 0), kt=kt)

        if const_expr(b_next_kt < _K_TILES_TOTAL):
            load_b_half(b_pf[ring], b_next_kt, 0)

        for mg in range_constexpr(_n_m_groups):
            a_mg = issue_a_ds_read_sub_k(slot, mg * 2, 2, 1)
            if const_expr(mg == _n_m_groups - 1 and (kt % 2 == 1) and (kt + 1 < _K_TILES_TOTAL)):
                rocdl.sched_barrier(0)
                issue_a_load_lds((kt + 1) % aStages, kt + 1)
                if const_expr(kt + 2 < _K_TILES_TOTAL):
                    issue_a_load_lds((kt + 2) % aStages, kt + 2)
                rocdl.sched_barrier(0)
            mfma_sub_k(b_cur, a_mg, as_cur, bs_cur, mg * 2, 2, 1, init=False, kt=kt)

        if const_expr(b_next_kt < _K_TILES_TOTAL):
            load_b_half(b_pf[ring], b_next_kt, 1)
            as_pf[ring] = load_a_scale_tile(b_next_kt)
            bs_pf[ring] = load_b_scale_tile(b_next_kt)

    gpu.barrier()
    _atomic_bf16_epilog_agpr(
        saq_base_i32,
        accm,
        arg_out,
        arg_stids,
        arg_sweights,
        m_row,
        n_block_idx,
        wave,
        lane,
        i32_M,
        BM_EFF,
        N_OUT,
        BN,
    )


def compile_gemm2_a4w4_paired_port(
    BM=64,
    use_nt=False,
    *,
    NE,
    N_OUT,
    D_INTER,
    D_INTER_REAL=None,
    BN=256,
    BK=256,
    xcd_swizzle=0,
):
    """2xM-block paired atomic down-proj: fuses consecutive same-expert BM=64 blocks
    into a 128x256 tile with AGPR32 accumulators (halving L2 W2 weight bandwidth),
    falling back seamlessly to 64x256 at expert boundaries."""
    assert BM == 64 and BN == 256 and BK == 256
    KH_TILE = BK // 2
    _K = D_INTER
    _K_REAL = D_INTER if D_INTER_REAL is None else D_INTER_REAL
    _aStages = 4
    _lds_bytes = max(64 * (BN + 4) * 4, _aStages * saq_slot_bytes(128, KH_TILE))
    _num_n_blocks = num_n_blocks_for(N_OUT, BN)
    _rtag = "" if _K_REAL == _K else f"r{_K_REAL}"
    _sw_tag = f"_xcd{xcd_swizzle}" if xcd_swizzle > 0 else ""
    _name = f"gemm2_a4w4_paired_ne{NE}_h{N_OUT}_i{_K}{_rtag}_bm{BM}{'_nt' if use_nt else ''}_atomic{_sw_tag}"

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, _lds_bytes, 16]

    @flyc.kernel(name=_name, known_block_size=[256, 1, 1])
    def gemm2_paired_kernel(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
    ):
        tx = gpu.thread_id("x")
        bx = gpu.block_id("x")
        tx_i32 = fx.Int32(tx)
        bx_i32 = fx.Int32(bx)
        lane = tx_i32 % 64
        wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)

        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
        total_m_blocks = _udiv(cumsum0, BM)
        total_pairs = (total_m_blocks + fx.Int32(1)) >> fx.Int32(1)
        bound = total_pairs * fx.Int32(_num_n_blocks)

        _NXCD = 8
        _xq = _udiv(bound, _NXCD)
        _xr = _umod(bound, _NXCD)
        _SW = xcd_swizzle

        def _xcd_pair(pid):
            xc = _umod(pid, _NXCD)
            wgid = xc * _xq + fx.min(xc, _xr) + _udiv(pid, _NXCD)
            if const_expr(_SW <= 0):
                p_idx = _udiv(wgid, _num_n_blocks)
                n_blk = wgid - p_idx * fx.Int32(_num_n_blocks)
                return p_idx, n_blk
            _ng = fx.Int32(_SW * _num_n_blocks)
            group_id = wgid // _ng
            first_p = group_id * fx.Int32(_SW)
            rem_p = total_pairs - first_p
            grp_p = fx.min(rem_p, fx.Int32(_SW))
            wig = wgid % _ng
            p_idx = first_p + (wig % grp_p)
            n_blk = wig // grp_p
            return p_idx, n_blk

        if bx_i32 < bound:
            pair_idx, n_block_idx = _xcd_pair(bx_i32)
            m0 = pair_idx << fx.Int32(1)
            m1 = m0 + fx.Int32(1)
            has_m1 = m1 < total_m_blocks
            m1_safe = has_m1.select(m1, m0)
            e0 = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, m0)))
            e1 = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, m1_safe)))
            if has_m1 & (e0 == e1):
                _gemm2_agpr_body(
                    lds_raw_ptr,
                    arg_aq,
                    arg_ascale,
                    arg_bq,
                    arg_bscale,
                    arg_stids,
                    arg_sweights,
                    i32_M,
                    i32_max_m_blocks,
                    arg_out,
                    m0,
                    n_block_idx,
                    e0,
                    lane,
                    wave,
                    BM_EFF=128,
                    BM_ROUTING=64,
                    use_nt=use_nt,
                    NE=NE,
                    N_OUT=N_OUT,
                    D_INTER=_K,
                    D_INTER_REAL=_K_REAL,
                    aStages=_aStages,
                    BN=BN,
                    BK=BK,
                    KH_TILE=KH_TILE,
                )
            else:
                _gemm2_agpr_body(
                    lds_raw_ptr,
                    arg_aq,
                    arg_ascale,
                    arg_bq,
                    arg_bscale,
                    arg_stids,
                    arg_sweights,
                    i32_M,
                    i32_max_m_blocks,
                    arg_out,
                    m0,
                    n_block_idx,
                    e0,
                    lane,
                    wave,
                    BM_EFF=64,
                    BM_ROUTING=64,
                    use_nt=use_nt,
                    NE=NE,
                    N_OUT=N_OUT,
                    D_INTER=_K,
                    D_INTER_REAL=_K_REAL,
                    aStages=_aStages,
                    BN=BN,
                    BK=BK,
                    KH_TILE=KH_TILE,
                )
                if has_m1:
                    gpu.barrier()
                    _gemm2_agpr_body(
                        lds_raw_ptr,
                        arg_aq,
                        arg_ascale,
                        arg_bq,
                        arg_bscale,
                        arg_stids,
                        arg_sweights,
                        i32_M,
                        i32_max_m_blocks,
                        arg_out,
                        m1,
                        n_block_idx,
                        e1,
                        lane,
                        wave,
                        BM_EFF=64,
                        BM_ROUTING=64,
                        use_nt=use_nt,
                        NE=NE,
                        N_OUT=N_OUT,
                        D_INTER=_K,
                        D_INTER_REAL=_K_REAL,
                        aStages=_aStages,
                        BN=BN,
                        BK=BK,
                        KH_TILE=KH_TILE,
                    )

    @flyc.jit
    def launch_gemm2_paired(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
        stream: fx.Stream,
    ):
        max_pairs = (fx.Index(i32_max_m_blocks) + fx.Index(1)) // fx.Index(2)
        grid_x = max_pairs * fx.Index(_num_n_blocks)
        gemm2_paired_kernel(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            i32_M,
            i32_max_m_blocks,
            arg_out,
            arg_out_scale,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    launch_gemm2_paired.compile_hints["waves_per_eu"] = (2, 2)
    return launch_gemm2_paired
