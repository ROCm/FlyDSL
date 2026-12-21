# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Dense BF16/FP16 GEMM (C = A x B^T) for gfx1250: TDM staging + 16x16x32 WMMA."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec
from flydsl.runtime.device import check_smem_capacity
from flydsl.runtime.device import get_rocm_arch as get_hip_arch
from kernels.common.gfx1250_cluster import compute_mcast_masks

from .gemm_common_gfx1250 import (
    make_lds_copy_ops,
    pipeline_fence,
    workgroup_barrier,
)

#: hwreg(HW_REG_HW_ID2, offset 0, size 6): QUEUE_ID [3:0], PIPE_ID [5:4].
_HW_ID2_QUEUE_PIPE = 24 | (0 << 6) | ((6 - 1) << 11)


def _launch_rotation():
    """Rotation c of the running launch: cluster i is on IOD domain ((i + c) & 7) >= 4.

    The dispatch of a launch starts on the XCC its hardware queue slot selects:
    c = 4 - PIPE_ID - 4 QUEUE_ID mod 8, the same for every workgroup of a launch.
    """
    from flydsl._mlir.dialects import llvm as _llvm

    imm = fx.Int32(_HW_ID2_QUEUE_PIPE).ir_value()
    v = fx.Int32(_llvm.call_intrinsic(T.i32, "llvm.amdgcn.s.getreg", [imm], [], []))
    return (fx.Int32(4) - (v >> 4) - (v << 2)) & 7


@flyc.jit
def launch_gemm_bf16(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    i32_m: fx.Int32,
    stream: fx.Stream,
    N: fx.Int32,
    K: fx.Int32,
    i32_lda: fx.Int32,
    i32_ldb: fx.Int32,
    i32_ldc: fx.Int32,
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    num_buffers: Constexpr[int],
    is_f16: Constexpr[int] = 0,
    cluster_m: Constexpr[int] = 1,
    cluster_n: Constexpr[int] = 1,
    tdm_balance: Constexpr[int] = 0,
    wmma_b2b: Constexpr[int] = 0,
    iod_b: Constexpr[int] = 0,
):
    """Requires N % tile_n == 0, K % 8 == 0 and ceil(K / tile_k) >= num_buffers - 1; M is clamped per tile, and when
    tile_k does not divide K the last K-tile is clamped by the TDM K extent (the hardware zero-fills A and B past K).

    ``iod_b``: B uses the layout in ``kernels.common.iod_place`` and each cluster
    takes the n-tiles of the domain it runs on (2: the other domain's, for
    measuring remote reads). Needs full K tiles, one M cluster and a multiple
    of eight N clusters."""
    WMMA_M = WMMA_N = 16
    WMMA_K = 32
    WAVE = 32
    EB = 2  # bytes per element
    KB = tile_k * EB  # K-tile row bytes
    KSB = WMMA_K * EB  # bytes consumed by one WMMA K-step
    K_WS = tile_k // WMMA_K
    warp_tile_m = tile_m // m_warp
    warp_tile_n = tile_n // n_warp
    wmma_m_rep = warp_tile_m // WMMA_M
    wmma_n_rep = warp_tile_n // WMMA_N
    n_acc = wmma_m_rep * wmma_n_rep
    num_waves = m_warp * n_warp
    block = num_waves * WAVE
    tdm_parts = 2 if tdm_balance else 1  # TDM descriptors per operand
    A_ROWS, B_ROWS = tile_m // tdm_parts, tile_n // tdm_parts
    TDM_PW = max(1, (2 * tdm_parts) // num_waves)
    use_cluster = cluster_m > 1 or cluster_n > 1
    # iod_b: one 16 KiB B granule (64 rows) and one A row slice per wave per stage.
    IOD_ROWS = 64
    iod_ok = tile_n == IOD_ROWS * num_waves and KB * IOD_ROWS == 16384 and tile_m % num_waves == 0
    assert not iod_b or iod_ok, "iod_b needs tile_n = 64 * waves, 16 KiB granules and tile_m % waves == 0"
    A_ROWS = tile_m // num_waves if iod_b else A_ROWS
    TDM_PW = 2 if iod_b else TDM_PW

    if tile_k % WMMA_K or warp_tile_m % WMMA_M or warp_tile_n % WMMA_N:
        raise ValueError(f"tile ({tile_m},{tile_n},{tile_k}) / warps ({m_warp},{n_warp}) not WMMA-aligned")
    if K_WS < 2:
        raise ValueError(f"tile_k={tile_k} needs at least 2 WMMA K-steps to hide the LDS reads")

    LDS_PAD = 16  # keeps consecutive rows 4 dwords apart -> conflict-free b128 reads
    LDS_ROW = KB + LDS_PAD
    STAGE_A = ((tile_m * LDS_ROW + 15) // 16) * 16
    STAGE_B = ((tile_n * LDS_ROW + 15) // 16) * 16
    PITCH = ((STAGE_A + STAGE_B + 1023) // 1024) * 1024
    elem_cls = fx.Float16 if is_f16 else fx.BFloat16
    C_STORE_B = ((tile_m * tile_n * EB + 127) // 128) * 128
    ARENA_B = max(num_buffers * PITCH, C_STORE_B)
    check_smem_capacity(ARENA_B, str(get_hip_arch()))

    @flyc.kernel(known_block_size=[block, 1, 1])
    def kernel_gemm_bf16(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        i32_k: fx.Int32,
        i32_lda: fx.Int32,
        i32_ldb: fx.Int32,
        i32_ldc: fx.Int32,
    ):
        if const_expr(wmma_b2b):
            rocdl.disable_xdl_arb_stall()
        K_TILES = (i32_k + (tile_k - 1)) // tile_k
        k_bytes = i32_k * EB  # valid bytes per A / B row: the TDM K extent of K-tile kt is k_bytes - kt * KB
        lda_b = fx.Int64(i32_lda) * EB  # global row strides in bytes
        ldb_b = fx.Int64(i32_ldb) * EB
        ldc64 = fx.Int64(i32_ldc)

        tid = fx.Int32(fx.thread_idx.x)
        bid_x, bid_y, _ = fx.block_idx
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wave_m = wave // n_warp
        wave_n = wave % n_warp
        if const_expr(use_cluster):
            local_x, local_y = cluster.compute_cluster_position()
            a_mask, b_mask = compute_mcast_masks(local_x, local_y, cluster_m, cluster_n)
        else:
            a_mask, b_mask = 0, 0
        blk_m = bid_x * tile_m
        n_tile = bid_y
        if const_expr(iod_b):
            # Clusters of one launch rotate over IOD domains in eights.
            cid = fx.Int32(bid_y) // cluster_n
            xr = (cid + _launch_rotation()) & 7
            dom = xr >> 2
            if const_expr(iod_b == 2):
                dom = dom ^ 1
            crank = (cid >> 3) * 4 + (xr & 3)
            iod_lt = crank * cluster_n + fx.Int32(bid_y) % cluster_n
            n_tile = dom * (i32_n // (2 * tile_n)) + iod_lt
        blk_n = n_tile * tile_n
        mn_oob = i32_m - blk_m  # valid M rows (A; C clamps via the tensor extent)

        arena = fx.SharedAllocator(static=False)
        arena.allocate(ARENA_B)
        base_ptr = arena.base_ptr

        def _bidx(p):
            return fx.Int64(fx.ptrtoint(p))

        def _buf_ptr(s):
            return fx.add_offset(base_ptr, s * PITCH)

        def _gv(base, off, shape, stride):
            return fx.Tensor(fx.make_view(fx.add_offset(base, off), fx.make_layout(shape, stride)))

        def _lv(ptr, shape, stride):
            return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

        def _tdm(gt, tile, mask):  # single-warp row-tile atom; row slack in the box is the pad
            atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
                fx.rocdl.TensorLoad(), gt, fx.make_layout(tile, (LDS_ROW, 1)), tile, num_warps=1
            )
            atom = fx.atom_set_value(atom, "workgroup_mask", mask)
            return atom, fx.zipped_divide(coord, tile)[None, (0, None)]

        gA_base = fx.recast_iter(fx.Int8, arg_a)
        gB_base = fx.recast_iter(fx.Int8, arg_b)
        gC_base = fx.recast_iter(fx.PointerType.get(elem_cls.ir_type, arg_c.address_space), arg_c)

        # The view spans the whole K row, so the K tail needs no per-iteration extent
        # write: zipped_divide yields the tail tile and boundary_check clamps it.
        # The M extent is now a layout shape (zipped_divide, boundary_check), not just a
        # clamp register, so floor it at 0: with tdm_balance=1 the p=1 job's
        # `mn_oob - A_ROWS` goes negative on an M tail shorter than half a tile.
        def _rows_left(oob, taken):
            left = oob - taken
            return (left > 0).select(left, fx.Int32(0))

        a_jobs = [
            (
                p if iod_b else 2 * p,
                p,
                _gv(
                    gA_base, fx.Int64(blk_m + p * A_ROWS) * lda_b, (_rows_left(mn_oob, p * A_ROWS), k_bytes), (lda_b, 1)
                ),
            )
            for p in range_constexpr(num_waves if iod_b else tdm_parts)
        ]
        b_jobs = [
            (2 * p + 1, p, _gv(gB_base, fx.Int64(blk_n + p * B_ROWS) * ldb_b, (B_ROWS, k_bytes), (ldb_b, 1)))
            for p in range_constexpr(0 if iod_b else tdm_parts)
        ]
        tdm_jobs = [(w, _tdm(gt, (A_ROWS, KB), a_mask), p * A_ROWS * LDS_ROW, A_ROWS) for w, p, gt in a_jobs] + [
            (w, _tdm(gt, (B_ROWS, KB), b_mask), STAGE_A + p * B_ROWS * LDS_ROW, B_ROWS) for w, p, gt in b_jobs
        ]

        if const_expr(iod_b):
            iod_q0 = fx.Int64(iod_lt) * fx.Int64(K_TILES * num_waves) + fx.Int64(wave)

        def _issue_iod_b(pa, kt):
            """This wave's granule of k-tile kt: domain-local q, physical 2 q + half."""
            q = iod_q0 + fx.Int64(kt) * num_waves
            qi = fx.Int32(q)  # only q's low bits pick the half
            half = (dom ^ 1 ^ (qi >> 2) ^ (qi >> 5) ^ (qi >> 8) ^ (qi >> 11)) & 1
            off = ((q << 1) + fx.Int64(half)) << 14
            gt = _gv(gB_base, off, (IOD_ROWS, KB), (KB, 1))
            atom, blk = _tdm(gt, (IOD_ROWS, KB), b_mask)
            dst = fx.add_offset(pa, STAGE_A + wave * (IOD_ROWS * LDS_ROW))
            box = _lv(dst, ((IOD_ROWS, KB), 1), ((LDS_ROW, 1), IOD_ROWS * LDS_ROW))
            ts, tg = fx.rocdl.cdna5.tdm_partition(atom, 0, fx.make_layout(1, 1), box, blk)
            fx.copy(atom, tg[None, 0], ts[None, 0])

        def issue(s, kt):
            pa = _buf_ptr(s)
            if const_expr(iod_b):
                _issue_iod_b(pa, kt)
            kti = fx.Int32(kt)
            for j in range_constexpr(len(tdm_jobs)):
                w, (atom, blk), lds_off, rows = tdm_jobs[j]
                dst = pa if const_expr(lds_off == 0) else fx.add_offset(pa, lds_off)
                box = _lv(dst, ((rows, KB), 1), ((LDS_ROW, 1), rows * LDS_ROW))
                ts, tg = fx.rocdl.cdna5.tdm_partition(atom, 0, fx.make_layout(1, 1), box, blk)
                if wave == w % num_waves:
                    fx.copy(atom, tg[None, kti], ts[None, 0])

        wmb = wave_m * warp_tile_m
        wnb = wave_n * warp_tile_n
        lds_load_b128, _ = make_lds_copy_ops(128)

        def _frag(buf, b0):
            """One 16-element operand fragment: two 16-byte chunks 32 bytes apart."""
            v0 = Vec(lds_load_b128(buf, b0))
            v1 = Vec(lds_load_b128(buf, b0 + 32))
            return v0.shuffle(v1, list(range(8)))

        def load_a(buf, wm, ks):
            row = wmb + wm * WMMA_M + lane16
            return _frag(buf, fx.Int64(row * LDS_ROW + ks * KSB + kgrp * 16))

        def load_b(buf, wn, ks):
            col = wnb + wn * WMMA_N + lane16
            return _frag(buf, fx.Int64(STAGE_A + col * LDS_ROW + ks * KSB + kgrp * 16))

        wmma_atom = fx.make_mma_atom(fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_cls, fx.Float32))
        c_frags = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(n_acc)]
        for cf in c_frags:
            cf.store(fx.full(8, 0.0, fx.Float32))

        # Cross-tile carry: each tile defers its LAST K-step's WMMAs to the next tile so the
        # next tile's step-0 read latency hides behind them. carry_* hold that deferred K-step's
        # A/B fragments; zeroed so the first tile's carry-WMMA adds 0 (no prologue peel needed).
        carry_act = [fx.make_rmem_tensor(8, fx.Int32) for _ in range_constexpr(wmma_m_rep)]
        carry_wt = [fx.make_rmem_tensor(8, fx.Int32) for _ in range_constexpr(wmma_n_rep)]
        for t in carry_act:
            t.store(Vec.filled(8, 0, fx.Int32))
        for t in carry_wt:
            t.store(Vec.filled(8, 0, fx.Int32))

        def _rmem(n, v):
            t = fx.make_rmem_tensor(n, fx.Int32)
            t.store(v)
            return t

        DS_A = DS_B = 2  # ds_read_b128 per fragment
        KS_DS = wmma_m_rep * DS_A + wmma_n_rep * DS_B  # ds_reads for one WMMA K-step

        def _load_ks(buf, ks):
            """All A/B fragments for one WMMA K-step."""
            act = [_rmem(8, load_a(buf, wm, ks)) for wm in range_constexpr(wmma_m_rep)]
            wt = [_rmem(8, load_b(buf, wn, ks)) for wn in range_constexpr(wmma_n_rep)]
            return act, wt

        def _mma_ks(state):
            act, wt = state
            for wm in range_constexpr(wmma_m_rep):
                for wn_raw in range_constexpr(wmma_n_rep):
                    wn = (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw
                    idx = wm * wmma_n_rep + wn
                    # B is the instruction's A operand: the accumulator's fast dim is N.
                    fx.gemm(wmma_atom, c_frags[idx], wt[wn], act[wm], c_frags[idx])

        def _mma_carry():
            for wm in range_constexpr(wmma_m_rep):
                for wn_raw in range_constexpr(wmma_n_rep):
                    wn = (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw
                    idx = wm * wmma_n_rep + wn
                    fx.gemm(wmma_atom, c_frags[idx], carry_wt[wn], carry_act[wm], c_frags[idx])

        def _load_ks_carry(buf):
            # Issue this tile's LAST K-step reads directly into the persistent carry tensors
            # (no copy); consumed by the next tile's _mma_carry after its s_wait_dscnt.
            for wm in range_constexpr(wmma_m_rep):
                carry_act[wm].store(load_a(buf, wm, K_WS - 1))
            for wn in range_constexpr(wmma_n_rep):
                carry_wt[wn].store(load_b(buf, wn, K_WS - 1))

        def compute_head(buf, prefetch_kt):
            cur = _load_ks(buf, 0)                       # this tile's step-0 reads
            rocdl.s_wait_dscnt(KS_DS)                    # prev tile's carry reads done; step-0 in flight
            _mma_carry()                                 # prev tile's deferred K-step -> hides step-0 latency
            for ks in range_constexpr(K_WS - 1):         # compute steps 0 .. K_WS-2
                if const_expr(ks < K_WS - 2):
                    nxt = _load_ks(buf, ks + 1)          # next head step (fresh)
                else:
                    _load_ks_carry(buf)                  # step K_WS-1 -> carry (deferred to next tile)
                    nxt = None
                rocdl.s_wait_dscnt(KS_DS)
                if const_expr(ks == 0 and prefetch_kt is not None):
                    rocdl.sched_barrier(0)
                    issue(prefetch_kt % num_buffers, prefetch_kt)
                    rocdl.sched_barrier(0)
                _mma_ks(cur)
                if const_expr(nxt is not None):
                    cur = nxt
            rocdl.sched_dsrd(KS_DS)  # prologue group
            for _ks in range_constexpr(K_WS):
                if const_expr(_ks < K_WS - 1):
                    rocdl.sched_dsrd(KS_DS)
                rocdl.sched_mfma(n_acc)
            rocdl.sched_barrier(0)

        if const_expr(use_cluster):
            cluster.cluster_barrier()
        for i in range_constexpr(num_buffers - 1):
            issue(i, i)
        n_steady = K_TILES - (num_buffers - 1)
        for kt in range(n_steady):
            buf = _bidx(_buf_ptr(kt % num_buffers))
            pipeline_fence(outstanding=TDM_PW * (num_buffers - 2), use_cluster=False)
            compute_head(buf, kt + (num_buffers - 1))
            if const_expr(use_cluster) and kt % num_buffers == num_buffers - 1:
                cluster.cluster_barrier()
        for j in range_constexpr(num_buffers - 1):
            kt = n_steady + j
            buf = _bidx(_buf_ptr(kt % num_buffers))
            pipeline_fence(outstanding=TDM_PW * (num_buffers - 2 - j), use_cluster=False)
            compute_head(buf, None)

        rocdl.s_wait_dscnt(0)   # drain the final tile's deferred K-step
        _mma_carry()
        accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
        pipeline_fence(outstanding=0, use_cluster=use_cluster)
        for wm in range_constexpr(wmma_m_rep):
            row_rel = wmb + wm * WMMA_M + lane16
            for wn in range_constexpr(wmma_n_rep):
                col_rel = wnb + wn * WMMA_N + kgrp * 8
                h = accs[wm * wmma_n_rep + wn].to(elem_cls)
                fx.ptr_store(h.bitcast(fx.Int8), base_ptr + (row_rel * tile_n + col_rel) * EB)
        workgroup_barrier(use_cluster=False)
        gC_full = fx.Tensor(fx.make_view(gC_base, fx.make_layout((i32_m, i32_n), (ldc64, 1))))
        sC_box = fx.make_layout((tile_m, tile_n), (tile_n, 1))
        atomC, coordC = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(), gC_full, sC_box, (tile_m, tile_n), num_warps=num_waves
        )
        # Keep the N-tile axis as a rest so mode-0 stays the nested box; it is selected
        # at the copy below. Consuming both rest modes here collapses mode-0 and
        # tdm_partition then rejects the operand.
        blkC = fx.zipped_divide(coordC, (tile_m, tile_n))[None, (bid_x, None)]
        sC_lds = fx.Tensor(
            fx.make_view(
                fx.recast_iter(elem_cls, base_ptr),
                fx.make_layout(((tile_m, tile_n), 1), ((tile_n, 1), tile_m * tile_n)),
            )
        )
        tCs, tCg = fx.rocdl.cdna5.tdm_partition(atomC, wave, fx.make_layout(num_waves, 1), sC_lds, blkC)
        fx.copy(atomC, tCs[None, 0], tCg[None, n_tile])
        rocdl.s_wait_tensorcnt(0)

    gx = (i32_m + (tile_m - 1)) // tile_m
    gy = N // tile_n
    if use_cluster:
        gx = ((gx + (cluster_m - 1)) // cluster_m) * cluster_m
    cluster_arg = (cluster_m, cluster_n, 1) if use_cluster else None
    kernel_gemm_bf16(
        arg_c,
        arg_a,
        arg_b,
        i32_m,
        N,
        K,
        i32_lda,
        i32_ldb,
        i32_ldc,
        value_attrs={"rocdl.cluster_dims": f"{cluster_m},{cluster_n},1" if use_cluster else None},
    ).launch(grid=(gx, gy, 1), block=(block, 1, 1), stream=stream, cluster=cluster_arg)


launch_gemm_bf16.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
}
launch_gemm_bf16.compile_hints["waves_per_eu"] = (1, 1)
