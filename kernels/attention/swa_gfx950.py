# SPDX-License-Identifier: MIT
# FlyDSL GQA sliding window attention kernel
#
# Each of the 8 waves independently computes attention for its own 32-row Q tile.

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.expr.utils.arith import current_fastmath
from kernels.attention.flash_attn_utils import _reduction_pair

MFMA_MASK = 0x08
VALU_MASK = 0x02
EXP_MASK = 0x400
RESCALE_THRESHOLD = 8.0

SWA_COMPILE_HINTS = {
    "fast_fp_math": True,
}


def _as_stream(stream):
    return stream if hasattr(stream, "_is_stream_param") else fx.Stream(stream)


def build_gqa_attn(
    *,
    ATTN_B=16,
    ATTN_H=64,
    ATTN_H_KV=8,
    ATTN_D=128,
    waves_per_eu=2,
    sliding_window=None,
):
    GROUP_SIZE = ATTN_H // ATTN_H_KV
    Q_BLOCK_SIZE = 32
    KV_BLOCK_SIZE = 64

    NUM_WARPS = 8
    WARP_SIZE = 64

    # Sliding window (aiter semantics): sliding_window=(LEFT, RIGHT). With
    # seq_len_q == seq_len_kv, query row i attends keys j in [i-LEFT, i+RIGHT]
    if sliding_window is not None:
        swa_left, swa_right = sliding_window
        assert swa_left >= 0 and swa_right >= 0, "sliding_window (LEFT, RIGHT) must be >= 0"
        _q_rows_per_cta = Q_BLOCK_SIZE * NUM_WARPS
        _align_slack = (-swa_left) % KV_BLOCK_SIZE
        _span = swa_left + (_q_rows_per_cta - 1) + swa_right + _align_slack + 1
        _nt = -(-_span // KV_BLOCK_SIZE)
        NT_BAND = max(4, ((_nt + 1) // 2) * 2)
    else:
        swa_left = swa_right = None
        NT_BAND = None

    NUM_THREADS = WARP_SIZE * NUM_WARPS

    D = ATTN_D

    if D == 128:
        TEMPERATURE_SCALE = 0.08838834764 * 1.44269504089
    else:
        TEMPERATURE_SCALE = 0.125 * 1.44269504089

    BYTES_PER_THREAD = 16
    BYTES_PER_WARP = BYTES_PER_THREAD * WARP_SIZE  # 1024
    BYTES_PER_MEMCPY = BYTES_PER_THREAD * NUM_THREADS  # 8192

    _LDS_TILE_ELEMS = KV_BLOCK_SIZE * ATTN_D

    @fx.struct
    class SharedStorage:
        k0: fx.Array[fx.BFloat16, _LDS_TILE_ELEMS, 16]
        k1: fx.Array[fx.BFloat16, _LDS_TILE_ELEMS, 16]
        v0: fx.Array[fx.BFloat16, _LDS_TILE_ELEMS, 16]
        v1: fx.Array[fx.BFloat16, _LDS_TILE_ELEMS, 16]

    @flyc.kernel(known_block_size=[NUM_THREADS, 1, 1])
    def attend_ker(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,  # noqa: E741
        Q_stride1: fx.Int32,
        K_stride1: fx.Int32,
        V_stride1: fx.Int32,
        O_stride1: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_kv: fx.Int32,
    ):
        f32 = fx.Float32
        bf16 = fx.BFloat16
        i32 = fx.Int32

        NEG_INF = f32(float("-inf"))
        NEG_FLOOR = f32(-30.0)

        def sgpr(x):
            # Hoist a wave-uniform value into an SGPR (readfirstlane).
            return i32(rocdl.readfirstlane(T.i32, _raw(i32(x))))

        def fmax(a, b):
            # fx.maxnumf takes fastmath explicitly instead of reading the ambient
            return fx.maxnumf(a, b, fastmath=current_fastmath())

        def bcast16(scalar):
            return fx.full(16, f32(scalar), f32)

        def hw_exp2_scalar(x):
            return f32(rocdl.exp2(f32.ir_type, _raw(x)))

        def hw_exp2_v16(v16):
            src = Vec(v16)
            outs = [hw_exp2_scalar(src[k]) for k in range_constexpr(16)]
            return Vec.from_elements(outs, f32)

        # One MFMA 32x32x16 bf16 step, expressed as fx.gemm over register
        # fragments (the same shape as kernels/gemm/fp8_gemm_utils.py). The
        # operands live in SSA vectors here, so they are wrapped in rmem
        # fragments and unwrapped again; `fly-promote-regmem-to-vectorssa` folds
        # the alloca/store/load away, leaving a bare v_mfma_f32_32x32x16_bf16
        # that the backend scheduler can reason about.
        _mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(32, 32, 16, bf16))

        def _frag(value, n, dtype):
            frag = fx.make_rmem_tensor(n, dtype)
            frag.store(Vec(value))
            return frag

        def mfma(a_v8, b_v8, c_v16):
            a_frag = _frag(a_v8, 8, bf16)
            b_frag = _frag(b_v8, 8, bf16)
            d_frag = _frag(c_v16, 16, f32)
            fx.gemm(_mma_atom, d_frag, a_frag, b_frag, d_frag)
            return d_frag.load()

        # ---------------- LDS tile layouts (layout algebra) ----------------
        # A staged K/V tile is KV_BLOCK_SIZE x ATTN_D bf16, tiled into ST_ROWS x 32
        # subtiles (32 rows for K, 8 for V) laid out row-major across the tile. In
        # element units the linear LDS index of a tile therefore decomposes as
        #   e = col + row*32 + subtile_col*(32*ST_ROWS) + subtile_row*(128*ST_ROWS)
        # i.e. the coordinate of a compact layout with shape
        # (32, ST_ROWS, 4, KV_BLOCK_SIZE // ST_ROWS).
        #
        # K subtiles are XOR-swizzled to keep ds_read_b128 bank-conflict free.
        # `Swizzle(mask=B, base=M, shift=S)` computes
        #     i ^ ((i & (((1 << B) - 1) << (M + S))) >> S)
        # so bits [M+S, M+S+B) fold into bits [M, M+B). The kernel's swizzle maps
        # element bit 8 (row bit 3) onto col bit 4 and element bit 9 (row bit 4)
        # onto col bit 3 -- a bit-reversed pair, hence two single-bit swizzles
        # rather than one two-bit swizzle. Chained through a composed layout they
        # reproduce the byte-domain
        #     off ^ (((off % 1024) >> 9) << 5) ^ (((off % 2048) >> 10) << 4)
        # exactly (both halved, since these indices are elements not bytes).
        _sw_hi = fx.static(fx.SwizzleType.get(1, 4, 4))  # elem bit 8 -> bit 4
        _sw_lo = fx.static(fx.SwizzleType.get(1, 3, 6))  # elem bit 9 -> bit 3

        def _k_swizzled(layout):
            """Pre-compose `layout` with the K subtile swizzle."""
            return fx.make_composed_layout(_sw_hi, fx.make_composed_layout(_sw_lo, layout))

        # Linear-index form of the swizzle, used to permute a tile-linear element
        # index before it is decomposed by the global source layout below.
        _k_swizzle_idx = _k_swizzled(fx.make_layout(_LDS_TILE_ELEMS, 1))

        def _tile_src_layout(is_k, row_stride):
            """LDS-linear element index -> global element offset of its source."""
            st_rows = 32 if is_k else 8
            layout = fx.make_layout(
                (32, st_rows, 4, KV_BLOCK_SIZE // st_rows),
                (1, row_stride, 32, st_rows * row_stride),
            )

            return fx.make_composed_layout(layout, _k_swizzle_idx) if const_expr(is_k) else layout

        def prefill_offsets(is_k, row_stride):
            layout = _tile_src_layout(is_k, row_stride)
            offs = []
            for i in range_constexpr(2):
                lane_byte_off = lid * BYTES_PER_THREAD + wid * BYTES_PER_WARP + i * NUM_WARPS * BYTES_PER_WARP
                lane_elem_off = i32(lane_byte_off) // 2
                offs.append(i32(fx.get_scalar(fx.crd2idx(fx.make_int_tuple(lane_elem_off), layout))))
            return offs

        # ---------------- group_load: global -> LDS ----------------
        # High-level DMA: a BufferCopyLDS128b copy atom + fx.copy
        _dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        _lds_dma_ptr_ty = fx.PointerType.get(bf16.ir_type, 2, BYTES_PER_THREAD)

        def group_load(lds_base, tile, offsets, src_div, base_elems, row_stride):
            soff_elems = base_elems + tile * (KV_BLOCK_SIZE * row_stride)
            soff_elems = sgpr(soff_elems)
            for i in range_constexpr(2):
                lds_ptr = fx.inttoptr(_lds_dma_ptr_ty, i32(lds_base + i32(i * BYTES_PER_MEMCPY)))
                dst = fx.make_view(lds_ptr, fx.make_layout(1, 1))
                src = fx.slice(src_div, (None, i32(offsets[i])))
                fx.copy(_dma_atom, src, dst, soffset=i32(soff_elems))

        def load_k(tile, buf):
            group_load(k_lds_base[buf], tile, off_K, k_src_div[buf], k_base_elems, K_stride1)

        def load_v(tile, buf):
            group_load(v_lds_base[buf], tile, off_V, v_src_div[buf], v_base_elems, V_stride1)

        # ---------------- LDS -> registers ----------------
        def _read_v8bf16(smem_ptr, elem_off):
            off = fx.add_offset(smem_ptr, fx.make_int_tuple(i32(elem_off)))
            return fx.make_view(off, fx.make_layout(8, 1)).load()

        _k_smem_layout = _k_swizzled(fx.make_layout((32, 32), (32, 1)))

        def load_k_regs(buf):
            smem_ptr = k_smem[buf]
            row_offset = lid % 32
            col_offset = 8 * (lid // 32)
            ST_ELEMS = 32 * 32
            kreg = [[None] * 8 for _ in range_constexpr(2)]
            for ii in range_constexpr(2):
                for jj in range_constexpr(4):
                    off_imm = (ii * 4 + jj) * ST_ELEMS
                    for j in range_constexpr(2):
                        col = j * 16 + col_offset
                        crd = fx.make_int_tuple((row_offset, i32(col)))
                        elem_off = i32(fx.get_scalar(fx.crd2idx(crd, _k_smem_layout))) + i32(off_imm)
                        kreg[ii][jj * 2 + j] = _read_v8bf16(smem_ptr, elem_off)
            return kreg  # [n=2][k=8] v8bf16

        # Transposing LDS read via the CDNA4 ds_read_tr16 copy atom
        _v_tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), bf16)
        _v_tr_layout = fx.make_layout(4, 1)
        # V subtiles are staged unswizzled, so a subtile is the plain compact
        # (row, col) -> element map.
        _v_smem_layout = fx.make_layout((8, 32), (32, 1))

        def load_v_regs(buf):
            smem_ptr = v_smem[buf]
            row_offset = ((lid % 16) // 4) + ((lid // 32) * 4)
            col_offset = ((lid % 4) * 4) + (16 * ((lid % 32) // 16))
            col_in_sub = col_offset % 32
            ST_ELEMS = 8 * 32
            ST_PER_ROW = 4
            crd = fx.make_int_tuple((row_offset, col_in_sub))
            lane_elems = i32(fx.get_scalar(fx.crd2idx(crd, _v_smem_layout)))
            base_ptr = fx.add_offset(smem_ptr, fx.make_int_tuple(lane_elems))
            vreg = [[None] * 4 for _ in range_constexpr(4)]
            for i in range_constexpr(4):
                for j in range_constexpr(4):
                    halves = []
                    for k in range_constexpr(2):
                        off = ((i * 2 + k) * ST_PER_ROW + j) * ST_ELEMS
                        src = fx.make_view(
                            fx.add_offset(base_ptr, fx.make_int_tuple(off)),
                            _v_tr_layout,
                        )
                        dst = fx.make_rmem_tensor(_v_tr_layout, bf16)
                        fx.copy(_v_tr_atom, src, dst)
                        halves.append(Vec(dst.load()))
                    vreg[i][j] = halves[0].shuffle(halves[1], list(range(8)))
            return vreg

        def mma_AtB_QK(A, B, C):
            D = [None, None]
            for n in range_constexpr(2):
                acc = mfma(A[0][n], B[0][0], C[n])
                for k in range_constexpr(1, 8):
                    acc = mfma(A[k][n], B[k][0], acc)
                D[n] = acc
            return D

        def ov_slice(o_reg, vreg_k, att_bf_k):
            for n in range_constexpr(4):
                o_reg[n] = mfma(vreg_k[n], att_bf_k, o_reg[n])
            return o_reg

        def mma_AtB_OV_slice(D, A, B):
            for n in range_constexpr(4):
                D[n] = mfma(A[n], B, D[n])
            return D

        def mma_AtB_OV(C, A, B):
            D = [None] * 4
            for n in range_constexpr(4):
                acc = mfma(A[0][n], B[0], C[n])
                for k in range_constexpr(1, 4):
                    acc = mfma(A[k][n], B[k], acc)
                D[n] = acc
            return D

        def col_max(att):
            lo = Vec(att[0])
            hi = Vec(att[1])
            # 2-way tree reduction breaks the 16-deep serial v_max3 RAW chain
            m0 = lo[0]
            m1 = hi[0]
            for r in range_constexpr(1, 16):
                m0 = fmax(m0, lo[r])
                m1 = fmax(m1, hi[r])
            mx = fmax(m0, m1)
            lhs, rhs = _reduction_pair(mx)
            return fmax(lhs, rhs)

        def mul_o(o_reg, scal):
            b = bcast16(scal)
            return [Vec(o_reg[n]) * b for n in range_constexpr(4)]

        def sub_col(att, mx):
            b = bcast16(mx)
            return [Vec(att[n]) - b for n in range_constexpr(2)]

        def exp2_one(v16):
            return hw_exp2_v16(v16)

        def finish_scalar(h0_exp_v16, h1_sub_v16, norm):
            h0_v = Vec(h0_exp_v16)
            h1_v = hw_exp2_v16(h1_sub_v16)
            # Vectorized pairwise sum lowers to v_pk_add_f32 (halves VALU count vs 31 serial v_add_f32)
            s16 = h0_v + h1_v
            s8 = Vec.from_elements([s16[r] for r in range_constexpr(8)], f32) + Vec.from_elements(
                [s16[r + 8] for r in range_constexpr(8)], f32
            )
            s4 = Vec.from_elements([s8[r] for r in range_constexpr(4)], f32) + Vec.from_elements(
                [s8[r + 4] for r in range_constexpr(4)], f32
            )
            s2 = Vec.from_elements([s4[0], s4[1]], f32) + Vec.from_elements([s4[2], s4[3]], f32)
            sm = s2[0] + s2[1]
            lhs, rhs = _reduction_pair(sm)
            norm = norm + (lhs + rhs)
            packs = [
                Vec.from_elements([h0_v[e] for e in range_constexpr(0, 8)], f32).to(bf16),
                Vec.from_elements([h0_v[e] for e in range_constexpr(8, 16)], f32).to(bf16),
                Vec.from_elements([h1_v[e] for e in range_constexpr(0, 8)], f32).to(bf16),
                Vec.from_elements([h1_v[e] for e in range_constexpr(8, 16)], f32).to(bf16),
            ]
            return packs, norm

        # Zero-cycle scheduling anchor: an empty side-effecting inline asm the
        # scheduler cannot move past, keeping buffer_load_lds DMAs pinned inside
        # their memory block without burning 8 cycles per block on s_nop 7.
        def nop_anchor():
            _llvm.inline_asm(None, [], "", "", has_side_effects=True)

        def _anchor_vals(vals):
            n = len(vals)
            raws = [_raw(v) for v in vals]
            elems = ", ".join(str(r.type) for r in raws)
            ret_ty = ir.Type.parse(f"!llvm.struct<({elems})>")
            outs = ",".join("=v" for _ in range_constexpr(n))
            ties = ",".join(str(k) for k in range_constexpr(n))
            ret = _llvm.inline_asm(ret_ty, raws, "", f"{outs},{ties}", has_side_effects=True)
            return [_llvm.extractvalue(raws[k].type, ret, [k]) for k in range_constexpr(n)]

        _USE_VALUE_ANCHORS = False

        def anchor_o(o_reg):
            if const_expr(not _USE_VALUE_ANCHORS):
                return o_reg
            return _anchor_vals(o_reg)  # 4 x v16f32

        def anchor_p(packs):
            if const_expr(not _USE_VALUE_ANCHORS):
                return packs
            return _anchor_vals(packs)  # 4 x v8bf16

        def sched_pairs(pairs, valu_cnt, group):
            for _p in range_constexpr(pairs):
                rocdl.sched_group_barrier(MFMA_MASK, 1, group)
                rocdl.sched_group_barrier(VALU_MASK, valu_cnt, group)

        def sched_exp_pairs(pairs, exp_cnt, group):
            for _p in range_constexpr(pairs):
                rocdl.sched_group_barrier(MFMA_MASK, 1, group)
                rocdl.sched_group_barrier(EXP_MASK, exp_cnt, group)

        _VMCNT_LO_MASK = 0xF
        _LGKMCNT_EXPCNT_BASE = 0x3F70  # vmcnt=0, expcnt=7(max), lgkmcnt=63(max)
        _VMCNT_HI_SHIFT = 14
        _VMCNT_HI_MASK = 0x3
        _LGKMCNT_0_ONLY = 0xC07F  # vmcnt=63(max), expcnt=7(max), lgkmcnt=0

        def wait_vmcnt(n):
            # vmcnt(n) only; leave lgkmcnt/expcnt maxed (no wait on those).
            val = (n & _VMCNT_LO_MASK) | _LGKMCNT_EXPCNT_BASE | (((n >> 4) & _VMCNT_HI_MASK) << _VMCNT_HI_SHIFT)
            rocdl.s_waitcnt(val)

        def wait_lgkmcnt0():
            rocdl.s_waitcnt(_LGKMCNT_0_ONLY)

        # ---------------- LDS ----------------
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_smem_0 = lds.k0.ptr
        k_smem_1 = lds.k1.ptr
        v_smem_0 = lds.v0.ptr
        v_smem_1 = lds.v1.ptr
        k_smem = [k_smem_0, k_smem_1]
        v_smem = [v_smem_0, v_smem_1]

        tid = fx.thread_idx.x
        # (wave, lane) decomposition: layout (NUM_WARPS, WARP_SIZE):(WARP_SIZE, 1)
        # maps tid -> (tid // WARP_SIZE, tid % WARP_SIZE).
        coord_wave_lane = fx.idx2crd(i32(tid), fx.make_layout((NUM_WARPS, WARP_SIZE), (WARP_SIZE, 1)))
        wid = i32(fx.get(coord_wave_lane, 0))
        lid = i32(fx.get(coord_wave_lane, 1))

        bx = fx.block_idx.x
        head_idx = (bx % ATTN_H_KV) * GROUP_SIZE + (bx // ATTN_H_KV)
        batch_idx = fx.block_idx.z
        head_idx_kv = head_idx // GROUP_SIZE
        # Reverse Q-tile launch order so full-band CTAs launch first and short
        # causal boundary CTAs absorb tail-wave imbalance.
        block_tile_idx = (fx.grid_dim.y - i32(1)) - fx.block_idx.y
        tile_idx = sgpr(block_tile_idx * NUM_WARPS + wid)
        # Hoist the wave id into an SGPR before deriving stagger.
        wid_uni = sgpr(wid)
        stagger = wid_uni // 4

        # Per-warp LDS destination bases, hoisted into SGPRs (wave-uniform), matching
        lds_warp_off = i32(wid * BYTES_PER_WARP)

        def _lds_base(smem_ptr):
            return sgpr(i32(fx.ptrtoint(smem_ptr)) + lds_warp_off)

        k_lds_base = [_lds_base(k_smem_0), _lds_base(k_smem_1)]
        v_lds_base = [_lds_base(v_smem_0), _lds_base(v_smem_1)]

        if const_expr(NT_BAND is not None):
            qs = block_tile_idx * i32(Q_BLOCK_SIZE * NUM_WARPS)  # first q row of CTA
            left_edge = qs - i32(swa_left)
            left_edge = (left_edge > i32(0)).select(left_edge, i32(0))
            right_edge = qs + i32((Q_BLOCK_SIZE * NUM_WARPS - 1) + swa_right)
            seq_m1 = seq_len_kv - 1
            right_edge = (right_edge < seq_m1).select(right_edge, seq_m1)
            # First in-band tile, 64-aligned (>= 0 since qs >= 0).
            base0 = (left_edge // i32(KV_BLOCK_SIZE)) * i32(KV_BLOCK_SIZE)
            # In-band tile count for THIS CTA: ceil((right - base0 + 1)/64), rounded
            # up to a multiple of 2 (matching UNROLL=1 step=2).
            span_tiles = (right_edge - base0 + i32(KV_BLOCK_SIZE)) // i32(KV_BLOCK_SIZE)
            nt_ct = (span_tiles + i32(1)) // i32(2) * i32(2)
            nt_ct = (nt_ct > i32(4)).select(nt_ct, i32(4))
            nt_ct = (nt_ct < i32(NT_BAND)).select(nt_ct, i32(NT_BAND))
            nt_ct = sgpr(nt_ct)
            nt_rt = nt_ct

            max_base = seq_len_kv - nt_ct * i32(KV_BLOCK_SIZE)
            base_unclamped = (base0 < max_base).select(base0, max_base)
            base_unclamped = (base_unclamped > i32(0)).select(base_unclamped, i32(0))
            base_kv_row = sgpr(base_unclamped)
            swa_row_off = base_kv_row * i32(ATTN_H_KV * ATTN_D)
        else:
            nt_rt = seq_len_kv // i32(KV_BLOCK_SIZE)
            base_kv_row = i32(0)
            swa_row_off = i32(0)

        k_base_elems = batch_idx * (seq_len_kv * (ATTN_H_KV * ATTN_D)) + head_idx_kv * ATTN_D + swa_row_off
        v_base_elems = batch_idx * (seq_len_kv * (ATTN_H_KV * ATTN_D)) + head_idx_kv * ATTN_D + swa_row_off

        # ---------------- per-query band mask (aiter window_size) ----------------
        def _mask_band_half(att_h, band_tile, h):
            q_row = i32(tile_idx * i32(Q_BLOCK_SIZE)) + (lid % 32)

            kcol_base = base_kv_row + i32(band_tile) * i32(KV_BLOCK_SIZE) + ((lid // 32) * 4)

            width = fx.Uint32(swa_left + swa_right)
            src = Vec(att_h)
            elems = []
            rel_base = kcol_base + i32(32 * h) - q_row + i32(swa_left)

            # Compute compares in 4-element batches before selects so LLVM allocates
            # distinct SGPR masks instead of serializing on VCC with s_nop 0/1 hazards.
            for g in range_constexpr(4):
                c0 = 8 * g
                k0 = (rel_base + i32(c0 + 0)).bitcast(fx.Uint32) <= width
                k1 = (rel_base + i32(c0 + 1)).bitcast(fx.Uint32) <= width
                k2 = (rel_base + i32(c0 + 2)).bitcast(fx.Uint32) <= width
                k3 = (rel_base + i32(c0 + 3)).bitcast(fx.Uint32) <= width
                elems.append(k0.select(f32(src[4 * g + 0]), NEG_INF))
                elems.append(k1.select(f32(src[4 * g + 1]), NEG_INF))
                elems.append(k2.select(f32(src[4 * g + 2]), NEG_INF))
                elems.append(k3.select(f32(src[4 * g + 3]), NEG_INF))

            return Vec.from_elements(elems, f32)

        def _need_mask_pred(band_tile):
            # A band tile covers key columns [K0, K0+63] and the wave's query rows span [Q0, Q0+31].
            q0 = i32(tile_idx * i32(Q_BLOCK_SIZE))
            k0 = base_kv_row + i32(band_tile) * i32(KV_BLOCK_SIZE)
            return (k0 < q0 + i32(31 - swa_left)) | (k0 > q0 + i32(swa_right - 63))

        def _tile_in_band(band_tile):
            # Wave-uniform SGPR predicate: True iff [q0, q0+31] overlaps [k0, k0+63] under window.
            q0 = i32(tile_idx * i32(Q_BLOCK_SIZE))
            k0 = base_kv_row + i32(band_tile) * i32(KV_BLOCK_SIZE)
            return (k0 <= q0 + i32(31 + swa_right)) & (k0 + i32(63) >= q0 - i32(swa_left))

        def mask_band(att, band_tile, half=None):
            if const_expr(NT_BAND is None):
                # No band -> nothing to mask, but still honour `half`: callers doing
                # att[h] = mask_band(att, t, half=h) expect a single v16f32 back.
                return att if const_expr(half is None) else att[half]

            need_mask = _need_mask_pred(band_tile)

            if const_expr(half is not None):
                out_h = att[half]
                if need_mask:
                    out_h = _mask_band_half(att[half], band_tile, half)
                return out_h

            out0, out1 = att[0], att[1]
            if need_mask:
                out0 = _mask_band_half(att[0], band_tile, 0)
                out1 = _mask_band_half(att[1], band_tile, 1)
            return [out0, out1]

        # Divided buffer-tensor views for the G->LDS DMA copy atom.
        k_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(K), fx.make_layout(1, 1))
        v_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(V), fx.make_layout(1, 1))
        k_src_div = [k_div, k_div]
        v_src_div = [v_div, v_div]

        q_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(Q), fx.make_layout(1, 1))
        _q_load_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), bf16)
        _q_load_layout = fx.make_layout(8, 1)  # v8bf16 per lane

        o_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(O), fx.make_layout(1, 1))
        _o_store_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), bf16)
        _o_store_layout = fx.make_layout(8, 1)  # v8bf16 per lane (100% coalesced 128b NT)

        ZERO16 = fx.full(16, 0.0, f32)
        ZERO_PACK8 = fx.full(8, 0.0, f32).to(bf16)

        q_reg = [[None] * 8 for _ in range_constexpr(1)]
        q_reg_t = [[None] * 1 for _ in range_constexpr(8)]
        k_reg = [[None] * 8 for _ in range_constexpr(2)]
        k_reg_t = [[None] * 2 for _ in range_constexpr(8)]
        v_reg = [[None] * 4 for _ in range_constexpr(4)]
        o_reg = [ZERO16, ZERO16, ZERO16, ZERO16]
        att_block = [[None] * 2 for _ in range_constexpr(2)]
        att_block_bf16 = [None] * 2

        # scalar softmax accumulators (max_vec, norm_vec, scale_vec)
        max_vec = f32(float("-inf"))
        max_vec_prev = max_vec
        norm_vec = f32(0.0)
        scale_vec = f32(1.0)

        swizzled_offsets_K = prefill_offsets(True, K_stride1)
        swizzled_offsets_V = prefill_offsets(False, V_stride1)
        off_K = swizzled_offsets_K
        off_V = swizzled_offsets_V

        # ---------------- Coalesced NT Q load -> LDS -> q_reg ----------------
        # All 512 threads load the CTA's 256x128 bf16 Q tile (64 KB == SharedStorage)
        # with 16 adjacent lanes reading one contiguous 256B row (4x less HBM traffic
        # than strided per-wave loads), scale by TEMPERATURE_SCALE, stage in LDS with
        # XOR bank swizzle, then each wave reads its MFMA-layout q_reg from LDS.
        cta_q_base = (
            batch_idx * (seq_len_q * (ATTN_H * ATTN_D))
            + block_tile_idx * (Q_BLOCK_SIZE * NUM_WARPS * ATTN_H * ATTN_D)
            + head_idx * ATTN_D
        )
        t_row_in_32 = i32(tid) // 16  # 0..31
        t_col8 = (i32(tid) % 16) * 8  # 0, 8, ..., 120
        q_sc8 = fx.full(8, f32(TEMPERATURE_SCALE), f32)

        q_raw = [None] * 8
        for p in range_constexpr(8):
            r_cta = i32(p * 32) + t_row_in_32
            elem_off = cta_q_base + r_cta * Q_stride1 + t_col8
            q_frag = fx.make_rmem_tensor(_q_load_layout, bf16)
            fx.copy(_q_load_atom, fx.slice(q_div, (None, i32(elem_off))), q_frag)
            q_raw[p] = q_frag.load()

        rocdl.sched_barrier(0)
        wait_vmcnt(0)
        rocdl.sched_barrier(0)

        for p in range_constexpr(8):
            r_cta = i32(p * 32) + t_row_in_32
            col_swz = t_col8 ^ ((r_cta & i32(7)) * i32(8))
            q_scaled8 = (Vec(q_raw[p]).to(f32) * q_sc8).to(bf16)
            dst_ptr = fx.add_offset(k_smem_0, fx.make_int_tuple(r_cta * i32(ATTN_D) + col_swz))
            fx.make_view(dst_ptr, _q_load_layout).store(q_scaled8)

        rocdl.sched_barrier(0)
        wait_lgkmcnt0()
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        q_row_offset = lid % 32
        q_col_offset = 8 * (lid // 32)
        q_wave_row_base = wid * i32(Q_BLOCK_SIZE) + q_row_offset
        for j in range_constexpr(8):
            col = i32(16 * j) + q_col_offset
            col_swz = col ^ ((q_wave_row_base & i32(7)) * i32(8))
            qbf = _read_v8bf16(k_smem_0, q_wave_row_base * i32(ATTN_D) + col_swz)
            q_reg[0][j] = qbf
            q_reg_t[j][0] = qbf

        rocdl.sched_barrier(0)
        wait_lgkmcnt0()
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---------------- Load K[0], K[1], V[0] into shared ----------------
        load_k(0, 0)
        load_k(1, 1)
        load_v(0, 0)
        rocdl.sched_barrier(0)
        wait_vmcnt(4)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()

        # ---------------- Load K[0] from shared to registers ----------------
        if const_expr(NT_BAND is not None):
            in_t0 = _tile_in_band(i32(0))
        else:
            in_t0 = fx.Boolean(True)
        k_reg = load_k_regs(0)
        rocdl.sched_barrier(0)
        wait_lgkmcnt0()
        wait_vmcnt(2)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()

        # ---------------- QK[0] ----------------
        att_block[0] = [ZERO16, ZERO16]

        for i in range_constexpr(2):
            for j in range_constexpr(8):
                k_reg_t[j][i] = k_reg[i][j]

        if const_expr(NT_BAND is not None):
            att0_0, att0_1 = ZERO16, ZERO16
            max_vec_prev = NEG_FLOOR
            if in_t0:
                ab0 = mma_AtB_QK(k_reg_t, q_reg_t, [ZERO16, ZERO16])
                ab0 = mask_band(ab0, 0)
                mx0 = fmax(col_max(ab0), NEG_FLOOR)
                max_vec_prev = mx0
                ab0 = sub_col(ab0, mx0)
                att0_0 = exp2_one(ab0[0])
                att0_1 = ab0[1]
            att_block[0] = [att0_0, att0_1]
            max_vec = max_vec_prev
        else:
            att_block[0] = mma_AtB_QK(k_reg_t, q_reg_t, att_block[0])
            max_vec = col_max(att_block[0])
            max_vec_prev = max_vec
            att_block[0] = sub_col(att_block[0], max_vec)
            att_block[0][0] = exp2_one(att_block[0][0])

        rocdl.sched_barrier(0)

        if stagger > 0:
            rocdl.sched_barrier(0)
            rocdl.s_barrier()

        rocdl.sched_barrier(0)

        # ---- Load K[1] from shared, load K[2] into shared, load V[1] into shared ----
        nop_anchor()
        rocdl.sched_barrier(0)
        k_reg = load_k_regs(1)
        load_k(2, 0)
        load_v(1, 1)
        wait_lgkmcnt0()
        wait_vmcnt(4)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()

        pending_scale = fx.Boolean(False)

        # Scale the 4 bf16 P packs (att_block_bf16) by a scalar corr
        def scale_packs(packs, corr_scalar):
            corr8 = fx.full(8, f32(corr_scalar), f32)
            out = []
            for p in range_constexpr(4):
                ps = Vec(packs[p]).to(f32) * corr8
                out.append(Vec(ps).to(bf16))
            return out

        # Lazy-threshold rescale with deferred norm (mirrors reference block 2/6):
        def rescale_defer(att_buf, o_reg, max_prev, scale_old, packs):
            m_cur = col_max(att_buf)
            if const_expr(NT_BAND is not None):
                m_cur = fmax(m_cur, NEG_FLOOR)  # tile fully out of band -> -inf
            m_new = fmax(m_cur, max_prev)
            delta = m_new - max_prev
            not_ok = delta > RESCALE_THRESHOLD
            mask = rocdl.ballot(T.i64, not_ok)
            needs_rescale = fx.Int64(mask) != 0
            kept_max = needs_rescale.select(m_new, max_prev)

            o0, o1, o2, o3 = o_reg
            p0, p1, p2, p3 = packs
            scale_new = scale_old
            if needs_rescale:
                scale_s = hw_exp2_scalar(max_prev - m_new)
                corr_v = bcast16(scale_s)
                o0 = Vec(o_reg[0]) * corr_v
                o1 = Vec(o_reg[1]) * corr_v
                o2 = Vec(o_reg[2]) * corr_v
                o3 = Vec(o_reg[3]) * corr_v

                p0, p1, p2, p3 = scale_packs(packs, scale_s)
                scale_new = scale_s
            o_new = [o0, o1, o2, o3]
            p_new = [p0, p1, p2, p3]
            return o_new, scale_new, needs_rescale, kept_max, p_new

        def _flatten(k_reg, att0, o_reg, max_vec_prev, norm_vec, scale_vec, pending_scale):
            flat = []
            for i in range_constexpr(2):
                for jj in range_constexpr(8):
                    flat.append(k_reg[i][jj])
            flat.append(att0[0])
            flat.append(att0[1])
            for n in range_constexpr(4):
                flat.append(o_reg[n])
            flat.append(max_vec_prev)
            flat.append(norm_vec)
            flat.append(scale_vec)
            flat.append(pending_scale)
            return flat

        def _unflatten(flat):
            p = 0
            k_reg = [[None] * 8 for _ in range_constexpr(2)]
            for i in range_constexpr(2):
                for jj in range_constexpr(8):
                    k_reg[i][jj] = flat[p]
                    p += 1
            att0 = [flat[p], flat[p + 1]]
            p += 2
            o_reg = [flat[p + n] for n in range_constexpr(4)]
            p += 4
            max_vec_prev = f32(flat[p])
            p += 1
            norm_vec = f32(flat[p])
            p += 1
            scale_vec = f32(flat[p])
            p += 1
            pending_scale = flat[p]
            p += 1
            return k_reg, att0, o_reg, max_vec_prev, norm_vec, scale_vec, pending_scale

        def _rescale_o_only(att_buf, o_reg, max_prev, scale_old):
            m_cur = col_max(att_buf)
            if const_expr(NT_BAND is not None):
                m_cur = fmax(m_cur, NEG_FLOOR)
            m_new = fmax(m_cur, max_prev)
            delta = m_new - max_prev
            not_ok = delta > RESCALE_THRESHOLD
            mask = rocdl.ballot(T.i64, not_ok)
            needs_rescale = fx.Int64(mask) != 0
            kept_max = needs_rescale.select(m_new, max_prev)
            o0, o1, o2, o3 = o_reg
            scale_new = scale_old
            if needs_rescale:
                scale_s = hw_exp2_scalar(max_prev - m_new)
                corr_v = bcast16(scale_s)
                o0 = Vec(o_reg[0]) * corr_v
                o1 = Vec(o_reg[1]) * corr_v
                o2 = Vec(o_reg[2]) * corr_v
                o3 = Vec(o_reg[3]) * corr_v
                scale_new = scale_s
            return [o0, o1, o2, o3], scale_new, needs_rescale, kept_max

        def _qk_finish_both(k_reg_t_l, att_prev, norm_in, grp):
            ao = mma_AtB_QK(k_reg_t_l, q_reg_t, [ZERO16, ZERO16])
            pks, norm_out = finish_scalar(att_prev[0], att_prev[1], norm_in)
            pks = anchor_p(pks)
            sched_exp_pairs(6, 3, grp)
            sched_pairs(10, 5, grp)
            return ao[0], ao[1], pks[0], pks[1], pks[2], pks[3], norm_out

        def _qk_only(k_reg_t_l):
            ao = mma_AtB_QK(k_reg_t_l, q_reg_t, [ZERO16, ZERO16])
            return ao[0], ao[1]

        def _finish_only(att_prev, norm_in):
            pks, norm_out = finish_scalar(att_prev[0], att_prev[1], norm_in)
            return pks[0], pks[1], pks[2], pks[3], norm_out

        def _run_qk_finish(k_reg_in, att_prev, norm_in, scale_in, pend_in, in_qk, in_prev, grp):
            k_reg_t_l = [[None] * 2 for _ in range_constexpr(8)]
            for i in range_constexpr(2):
                for jj in range_constexpr(8):
                    k_reg_t_l[jj][i] = k_reg_in[i][jj]

            if pend_in:
                norm_in = norm_in * scale_in

            if const_expr(NT_BAND is None):
                a0, a1, p0, p1, p2, p3, norm_out = _qk_finish_both(k_reg_t_l, att_prev, norm_in, grp)
                return [a0, a1], [p0, p1, p2, p3], norm_out

            a0, a1 = ZERO16, ZERO16
            p0, p1, p2, p3 = ZERO_PACK8, ZERO_PACK8, ZERO_PACK8, ZERO_PACK8
            norm_out = norm_in
            both = in_qk & in_prev
            if both:
                a0, a1, p0, p1, p2, p3, norm_out = _qk_finish_both(k_reg_t_l, att_prev, norm_in, grp)
            else:
                if in_qk:
                    a0, a1 = _qk_only(k_reg_t_l)
                if in_prev:
                    p0, p1, p2, p3, norm_out = _finish_only(att_prev, norm_in)
            return [a0, a1], [p0, p1, p2, p3], norm_out

        def _ov_psoft_both(a0, a1, v_reg_in, packs_in, o0, o1, o2, o3, max_prev, scale_in, grp, valu2):
            o_t = mma_AtB_OV_slice([o0, o1, o2, o3], v_reg_in[0], packs_in[0])
            o_t, scale_out, pend_out, max_out, packs_s = rescale_defer([a0, a1], o_t, max_prev, scale_in, packs_in)
            o_t = anchor_o(o_t)
            sched_pairs(4, 6, grp)
            o_t = mma_AtB_OV_slice(o_t, v_reg_in[1], packs_s[1])
            o_t = mma_AtB_OV_slice(o_t, v_reg_in[2], packs_s[2])
            o_t = mma_AtB_OV_slice(o_t, v_reg_in[3], packs_s[3])
            att_s = sub_col([a0, a1], max_out)
            a0_out = exp2_one(att_s[0])
            sched_pairs(6, valu2, grp)
            sched_exp_pairs(6, 3, grp)
            return o_t[0], o_t[1], o_t[2], o_t[3], a0_out, att_s[1], max_out, scale_out, pend_out

        def _ov_only(v_reg_in, packs_in, o0, o1, o2, o3):
            o_t = mma_AtB_OV([o0, o1, o2, o3], v_reg_in, packs_in)
            return o_t[0], o_t[1], o_t[2], o_t[3]

        def _psoft_only(a0, a1, o0, o1, o2, o3, max_prev, scale_in):
            o_t, scale_out, pend_out, max_out = _rescale_o_only([a0, a1], [o0, o1, o2, o3], max_prev, scale_in)
            att_s = sub_col([a0, a1], max_out)
            a0_out = exp2_one(att_s[0])
            return o_t[0], o_t[1], o_t[2], o_t[3], a0_out, att_s[1], max_out, scale_out, pend_out

        def _run_ov_psoft(att_cur, v_reg_in, packs_in, o_in, max_prev, scale_in, in_ov, in_qk, grp, valu2):
            o0, o1, o2, o3 = o_in[0], o_in[1], o_in[2], o_in[3]
            a0, a1 = att_cur[0], att_cur[1]
            if const_expr(NT_BAND is None):
                o0, o1, o2, o3, a0, a1, max_out, scale_out, pend_out = _ov_psoft_both(
                    a0, a1, v_reg_in, packs_in, o0, o1, o2, o3, max_prev, scale_in, grp, valu2
                )
                return [o0, o1, o2, o3], [a0, a1], max_out, scale_out, pend_out

            max_out = max_prev
            scale_out = scale_in
            pend_out = fx.Boolean(False)
            both = in_ov & in_qk
            if both:
                o0, o1, o2, o3, a0, a1, max_out, scale_out, pend_out = _ov_psoft_both(
                    a0, a1, v_reg_in, packs_in, o0, o1, o2, o3, max_prev, scale_in, grp, valu2
                )
            else:
                if in_ov:
                    o0, o1, o2, o3 = _ov_only(v_reg_in, packs_in, o0, o1, o2, o3)
                if in_qk:
                    o0, o1, o2, o3, a0, a1, max_out, scale_out, pend_out = _psoft_only(
                        a0, a1, o0, o1, o2, o3, max_prev, scale_in
                    )
            return [o0, o1, o2, o3], [a0, a1], max_out, scale_out, pend_out

        def _run_body(j, k_reg, att0, o_reg, max_vec_prev, norm_vec, scale_vec, pending_scale):
            jm1 = j - 1
            jp1 = j + 1
            t_even_prev = j - i32(3)
            t_odd = j - i32(2)
            t_even = jm1
            in_ep = _tile_in_band(t_even_prev) if const_expr(NT_BAND is not None) else fx.Boolean(True)
            in_od = _tile_in_band(t_odd) if const_expr(NT_BAND is not None) else fx.Boolean(True)
            in_ev = _tile_in_band(t_even) if const_expr(NT_BAND is not None) else fx.Boolean(True)

            # ---- Block 0: QK[odd] + finish softmax for QK[even_prev] ----
            att1, att_block_bf16, norm_vec = _run_qk_finish(
                k_reg, att0, norm_vec, scale_vec, pending_scale, in_od, in_ep, 1
            )
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            # ---- Block 1: Load K[j] into shared (buf1), load V from shared (buf0) ----
            nop_anchor()
            rocdl.sched_barrier(0)
            load_k(j, 1)
            v_reg = load_v_regs(0)
            rocdl.sched_barrier(0)
            if const_expr(NT_BAND is not None):
                a1_0, a1_1 = att1[0], att1[1]
                if in_od:
                    am = mask_band([a1_0, a1_1], t_odd)
                    a1_0, a1_1 = am[0], am[1]
                att1 = [a1_0, a1_1]
            wait_lgkmcnt0()
            wait_vmcnt(4)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            # ---- Block 2: A[even_prev]*V, partial softmax for QK[odd] ----
            rocdl.s_setprio(1)
            o_reg, att1, max_vec_prev, scale_vec, pending_scale = _run_ov_psoft(
                att1, v_reg, att_block_bf16, o_reg, max_vec_prev, scale_vec, in_ep, in_od, 2, 6
            )
            rocdl.s_setprio(0)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            # ---- Block 3: Load V[j-1] into shared (buf0), load K from shared (buf0) ----
            nop_anchor()
            rocdl.sched_barrier(0)
            load_v(jm1, 0)
            k_reg = load_k_regs(0)
            wait_lgkmcnt0()
            wait_vmcnt(4)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            # ---- Block 4: QK[even] + finish softmax for QK[odd] ----
            att0, att_block_bf16, norm_vec = _run_qk_finish(
                k_reg, att1, norm_vec, scale_vec, pending_scale, in_ev, in_od, 3
            )
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            # ---- Block 5: Load K[j+1] into shared (buf0), load V from shared (buf1) ----
            nop_anchor()
            rocdl.sched_barrier(0)
            load_k(jp1, 0)
            v_reg = load_v_regs(1)
            rocdl.sched_barrier(0)
            if const_expr(NT_BAND is not None):
                a0_0, a0_1 = att0[0], att0[1]
                if in_ev:
                    am = mask_band([a0_0, a0_1], t_even)
                    a0_0, a0_1 = am[0], am[1]
                att0 = [a0_0, a0_1]
            wait_lgkmcnt0()
            wait_vmcnt(4)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            # ---- Block 6: A[odd]*V, partial softmax for QK[even] ----
            rocdl.s_setprio(1)
            o_reg, att0, max_vec_prev, scale_vec, pending_scale = _run_ov_psoft(
                att0, v_reg, att_block_bf16, o_reg, max_vec_prev, scale_vec, in_od, in_ev, 4, 5
            )
            rocdl.s_setprio(0)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            # ---- Block 7: Load V[j] into shared (buf1), load K from shared (buf1) ----
            nop_anchor()
            rocdl.sched_barrier(0)
            load_v(j, 1)
            k_reg = load_k_regs(1)
            wait_lgkmcnt0()
            wait_vmcnt(4)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

            return (k_reg, att0, o_reg, max_vec_prev, norm_vec, scale_vec, pending_scale)

        init_flat = _flatten(k_reg, att_block[0], o_reg, max_vec_prev, norm_vec, scale_vec, pending_scale)

        UNROLL = 1
        for jv, iter_args in range(3, nt_rt - 1, 2 * UNROLL, init=init_flat):
            j0 = i32(jv)
            state = _unflatten(list(iter_args))
            for u in range_constexpr(UNROLL):
                j = j0 + i32(2 * u)
                state = _run_body(j, *state)
            loop_results = yield _flatten(*state)
        k_reg, att_block[0], o_reg, max_vec_prev, norm_vec, scale_vec, pending_scale = _unflatten(loop_results)

        def full_ov(o_reg, vreg, packs):
            for kk in range_constexpr(4):
                o_reg = ov_slice(o_reg, [vreg[kk][n] for n in range_constexpr(4)], packs[kk])
            return o_reg

        def rescale_uncond(att_buf, max_prev):
            m_cur = col_max(att_buf)
            if const_expr(NT_BAND is not None):
                m_cur = fmax(m_cur, NEG_FLOOR)
            m_new = fmax(m_cur, max_prev)
            return hw_exp2_scalar(max_prev - m_new), m_new

        nt = nt_rt
        in_e4 = _tile_in_band(nt - i32(4)) if const_expr(NT_BAND is not None) else fx.Boolean(True)
        in_e3 = _tile_in_band(nt - i32(3)) if const_expr(NT_BAND is not None) else fx.Boolean(True)
        in_e2 = _tile_in_band(nt - i32(2)) if const_expr(NT_BAND is not None) else fx.Boolean(True)
        in_e1 = _tile_in_band(nt - i32(1)) if const_expr(NT_BAND is not None) else fx.Boolean(True)

        def _epi_ov_both(a0, a1, v_reg_in, packs_in, o0, o1, o2, o3, max_prev, grp):
            o_t = full_ov([o0, o1, o2, o3], v_reg_in, packs_in)
            sc_out, mx_out = rescale_uncond([a0, a1], max_prev)
            att_s = sub_col([a0, a1], mx_out)
            a0_out = exp2_one(att_s[0])
            sched_pairs(10, 5, grp)
            sched_exp_pairs(6, 3, grp)
            rocdl.sched_barrier(0)
            o_t = mul_o(o_t, sc_out)
            return o_t[0], o_t[1], o_t[2], o_t[3], a0_out, att_s[1], mx_out, sc_out

        def _epi_psoft_only(a0, a1, o0, o1, o2, o3, max_prev):
            sc_out, mx_out = rescale_uncond([a0, a1], max_prev)
            att_s = sub_col([a0, a1], mx_out)
            a0_out = exp2_one(att_s[0])
            o_t = mul_o([o0, o1, o2, o3], sc_out)
            return o_t[0], o_t[1], o_t[2], o_t[3], a0_out, att_s[1], mx_out, sc_out

        def _run_epi_ov_psoft(att_cur, v_reg_in, packs_in, o_in, max_prev, in_ov, in_qk, grp):
            o0, o1, o2, o3 = o_in[0], o_in[1], o_in[2], o_in[3]
            a0, a1 = att_cur[0], att_cur[1]
            if const_expr(NT_BAND is None):
                o0, o1, o2, o3, a0, a1, mx_out, sc_out = _epi_ov_both(
                    a0, a1, v_reg_in, packs_in, o0, o1, o2, o3, max_prev, grp
                )
                return [o0, o1, o2, o3], [a0, a1], mx_out, sc_out

            mx_out = max_prev
            sc_out = f32(1.0)
            both = in_ov & in_qk
            if both:
                o0, o1, o2, o3, a0, a1, mx_out, sc_out = _epi_ov_both(
                    a0, a1, v_reg_in, packs_in, o0, o1, o2, o3, max_prev, grp
                )
            else:
                if in_ov:
                    o0, o1, o2, o3 = _ov_only(v_reg_in, packs_in, o0, o1, o2, o3)
                if in_qk:
                    o0, o1, o2, o3, a0, a1, mx_out, sc_out = _epi_psoft_only(a0, a1, o0, o1, o2, o3, max_prev)
            return [o0, o1, o2, o3], [a0, a1], mx_out, sc_out

        # ---- Block 0: QK[nt-3] + finish softmax for nt-4 ----
        att_block[1], att_block_bf16, norm_vec = _run_qk_finish(
            k_reg, att_block[0], norm_vec, scale_vec, pending_scale, in_e3, in_e4, 5
        )
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 1: Load K[nt-1] into shared (buf1), load V from shared (buf0) ----
        nop_anchor()
        rocdl.sched_barrier(0)
        load_k(nt - 1, 1)
        v_reg = load_v_regs(0)
        rocdl.sched_barrier(0)
        if const_expr(NT_BAND is not None):
            a1_0, a1_1 = att_block[1][0], att_block[1][1]
            if in_e3:
                am = mask_band([a1_0, a1_1], nt - i32(3))
                a1_0, a1_1 = am[0], am[1]
            att_block[1] = [a1_0, a1_1]
        wait_lgkmcnt0()
        wait_vmcnt(4)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 2: A[nt-4]*V, partial softmax for nt-3 ----
        rocdl.s_setprio(1)
        o_reg, att_block[1], max_vec_prev, scale_vec = _run_epi_ov_psoft(
            att_block[1], v_reg, att_block_bf16, o_reg, max_vec_prev, in_e4, in_e3, 6
        )
        rocdl.s_setprio(0)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 3: Load V[nt-2] into shared (buf0), load K from shared (buf0) ----
        nop_anchor()
        rocdl.sched_barrier(0)
        load_v(nt - 2, 0)
        k_reg = load_k_regs(0)
        wait_lgkmcnt0()
        wait_vmcnt(4)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 4: QK[nt-2] + finish softmax for nt-3 ----
        att_block[0], att_block_bf16, norm_vec = _run_qk_finish(
            k_reg, att_block[1], norm_vec, scale_vec, fx.Boolean(True), in_e2, in_e3, 7
        )
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 5: Load V from shared (buf1) ----
        nop_anchor()
        rocdl.sched_barrier(0)
        v_reg = load_v_regs(1)
        rocdl.sched_barrier(0)
        if const_expr(NT_BAND is not None):
            a0_0, a0_1 = att_block[0][0], att_block[0][1]
            if in_e2:
                am = mask_band([a0_0, a0_1], nt - i32(2))
                a0_0, a0_1 = am[0], am[1]
            att_block[0] = [a0_0, a0_1]
        wait_lgkmcnt0()
        wait_vmcnt(2)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 6: A[nt-3]*V, partial softmax for nt-2 ----
        rocdl.s_setprio(1)
        o_reg, att_block[0], max_vec_prev, scale_vec = _run_epi_ov_psoft(
            att_block[0], v_reg, att_block_bf16, o_reg, max_vec_prev, in_e3, in_e2, 8
        )
        rocdl.s_setprio(0)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 7: Load V[nt-1] into shared (buf1), load K from shared (buf1) ----
        nop_anchor()
        rocdl.sched_barrier(0)
        load_v(nt - 1, 1)
        k_reg = load_k_regs(1)
        wait_lgkmcnt0()
        wait_vmcnt(2)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 8: QK[nt-1] + finish softmax for nt-2 ----
        att_block[1], att_block_bf16, norm_vec = _run_qk_finish(
            k_reg, att_block[0], norm_vec, scale_vec, fx.Boolean(True), in_e1, in_e2, 9
        )
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 9: Load V from shared (buf0) ----
        nop_anchor()
        rocdl.sched_barrier(0)
        v_reg = load_v_regs(0)
        rocdl.sched_barrier(0)
        if const_expr(NT_BAND is not None):
            a1_0, a1_1 = att_block[1][0], att_block[1][1]
            if in_e1:
                am = mask_band([a1_0, a1_1], nt - i32(1))
                a1_0, a1_1 = am[0], am[1]
            att_block[1] = [a1_0, a1_1]
        wait_lgkmcnt0()
        wait_vmcnt(0)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        def _blk10_both(o0, o1, o2, o3, v_reg_in, packs_in, att1_in, max_prev, norm_in):
            o_t = mma_AtB_OV([o0, o1, o2, o3], v_reg_in, packs_in)
            sc10, mx10 = rescale_uncond(att1_in, max_prev)
            ab10 = sub_col(att1_in, mx10)
            ab10_0 = exp2_one(ab10[0])
            sched_pairs(10, 5, 10)
            sched_exp_pairs(6, 3, 10)
            rocdl.sched_barrier(0)
            norm_n = norm_in * sc10
            pks10, norm_n = finish_scalar(ab10_0, ab10[1], norm_n)
            rocdl.sched_barrier(0)
            o_t = mul_o(o_t, sc10)
            return o_t[0], o_t[1], o_t[2], o_t[3], pks10[0], pks10[1], pks10[2], pks10[3], norm_n

        def _blk10_qk_only(o0, o1, o2, o3, att1_in, max_prev, norm_in):
            sc10, mx10 = rescale_uncond(att1_in, max_prev)
            ab10 = sub_col(att1_in, mx10)
            ab10_0 = exp2_one(ab10[0])
            norm_n = norm_in * sc10
            pks10, norm_n = finish_scalar(ab10_0, ab10[1], norm_n)
            o_t = mul_o([o0, o1, o2, o3], sc10)
            return o_t[0], o_t[1], o_t[2], o_t[3], pks10[0], pks10[1], pks10[2], pks10[3], norm_n

        # ---- Block 10: A[nt-2]*V, full softmax for the last QK (nt-1) ----
        if const_expr(NT_BAND is None):
            o0, o1, o2, o3, p0, p1, p2, p3, norm_vec = _blk10_both(
                o_reg[0], o_reg[1], o_reg[2], o_reg[3], v_reg, att_block_bf16, att_block[1], max_vec_prev, norm_vec
            )
            o_reg = [o0, o1, o2, o3]
            att_block_bf16 = [p0, p1, p2, p3]
        else:
            o0, o1, o2, o3 = o_reg[0], o_reg[1], o_reg[2], o_reg[3]
            p0, p1, p2, p3 = ZERO_PACK8, ZERO_PACK8, ZERO_PACK8, ZERO_PACK8
            both10 = in_e2 & in_e1
            if both10:
                o0, o1, o2, o3, p0, p1, p2, p3, norm_vec = _blk10_both(
                    o0, o1, o2, o3, v_reg, att_block_bf16, att_block[1], max_vec_prev, norm_vec
                )
            else:
                if in_e2:
                    o0, o1, o2, o3 = _ov_only(v_reg, att_block_bf16, o0, o1, o2, o3)
                if in_e1:
                    o0, o1, o2, o3, p0, p1, p2, p3, norm_vec = _blk10_qk_only(
                        o0, o1, o2, o3, att_block[1], max_vec_prev, norm_vec
                    )
            o_reg = [o0, o1, o2, o3]
            att_block_bf16 = [p0, p1, p2, p3]
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 11: Load V from shared (buf1) ----
        nop_anchor()
        rocdl.sched_barrier(0)
        v_reg = load_v_regs(1)
        wait_lgkmcnt0()
        rocdl.sched_barrier(0)
        # Re-sync staggered wave groups before reusing SharedStorage for O staging.
        if stagger == 0:
            rocdl.s_barrier()
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        # ---- Block 12: Final A*V, normalize, stage in LDS, coalesced NT store ----
        inv = rocdl.rcp(T.f32, norm_vec)
        # Guard against a fully-masked row (norm == 0 -> rcp == inf).
        if const_expr(NT_BAND is not None):
            inv = (f32(norm_vec) > 0.0).select(inv, 0.0)
        inv_b = bcast16(f32(inv))

        o_row_in_cta = wid * i32(Q_BLOCK_SIZE) + (lid % 32)
        o_col_off = i32(4) * (lid // 32)
        _o_lds_v4_layout = fx.make_layout(4, 1)
        for n in range_constexpr(4):
            acc = o_reg[n]
            if const_expr(NT_BAND is None):
                acc = mfma(v_reg[0][n], att_block_bf16[0], acc)
                for k in range_constexpr(1, 4):
                    acc = mfma(v_reg[k][n], att_block_bf16[k], acc)
            else:
                if in_e1:
                    acc = mfma(v_reg[0][n], att_block_bf16[0], acc)
                    for k in range_constexpr(1, 4):
                        acc = mfma(v_reg[k][n], att_block_bf16[k], acc)
            ov = Vec(acc) * inv_b
            for k in range_constexpr(4):
                col = i32(32 * n + k * 8) + o_col_off
                col_swz = col ^ ((o_row_in_cta & i32(7)) * i32(8))
                elem0 = k * 4
                vbf = Vec.from_elements([ov[elem0 + e] for e in range_constexpr(4)], f32).to(bf16)
                dst_ptr = fx.add_offset(k_smem_0, fx.make_int_tuple(o_row_in_cta * i32(ATTN_D) + col_swz))
                fx.make_view(dst_ptr, _o_lds_v4_layout).store(vbf)

        rocdl.sched_barrier(0)
        wait_lgkmcnt0()
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        cta_o_base = (
            batch_idx * (seq_len_q * (ATTN_H * ATTN_D))
            + block_tile_idx * (Q_BLOCK_SIZE * NUM_WARPS * ATTN_H * ATTN_D)
            + head_idx * ATTN_D
        )
        o_store_reg = fx.make_rmem_tensor(_o_store_layout, bf16)
        for p in range_constexpr(8):
            r_cta = i32(p * 32) + t_row_in_32
            col_swz = t_col8 ^ ((r_cta & i32(7)) * i32(8))
            vbf8 = _read_v8bf16(k_smem_0, r_cta * i32(ATTN_D) + col_swz)
            fx.memref_store_vec(vbf8, o_store_reg)
            off = cta_o_base + r_cta * O_stride1 + t_col8
            fx.copy(_o_store_atom, o_store_reg, fx.slice(o_div, (None, i32(off))))

    @flyc.jit
    def launch(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,  # noqa: E741
        Q_stride1: fx.Int32,
        K_stride1: fx.Int32,
        V_stride1: fx.Int32,
        O_stride1: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = ATTN_H
        grid_y = (seq_len_q // fx.Int32(Q_BLOCK_SIZE) + fx.Int32(NUM_WARPS - 1)) // fx.Int32(NUM_WARPS)
        grid_z = ATTN_B
        attend_ker(
            Q,
            K,
            V,
            O,
            Q_stride1,
            K_stride1,
            V_stride1,
            O_stride1,
            seq_len_q,
            seq_len_kv,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": f"{NUM_THREADS},{NUM_THREADS}",
            },
        ).launch(grid=(grid_x, grid_y, grid_z), block=(NUM_THREADS, 1, 1), stream=stream)

    def _launch(
        Q,
        K,
        V,
        O,  # noqa: E741
        Q_stride1,
        K_stride1,
        V_stride1,
        O_stride1,
        seq_len_q,
        seq_len_kv,
        stream=None,
    ):
        with CompilationContext.compile_hints(SWA_COMPILE_HINTS):
            return launch(
                Q,
                K,
                V,
                O,
                Q_stride1,
                K_stride1,
                V_stride1,
                O_stride1,
                seq_len_q,
                seq_len_kv,
                stream=_as_stream(stream),
            )

    def _compile(
        Q,
        K,
        V,
        O,  # noqa: E741
        Q_stride1,
        K_stride1,
        V_stride1,
        O_stride1,
        seq_len_q,
        seq_len_kv,
        stream=None,
    ):
        with CompilationContext.compile_hints(SWA_COMPILE_HINTS):
            return flyc.compile(
                launch,
                Q,
                K,
                V,
                O,
                Q_stride1,
                K_stride1,
                V_stride1,
                O_stride1,
                seq_len_q,
                seq_len_kv,
                _as_stream(stream),
            )

    _launch.compile = _compile

    return _launch
