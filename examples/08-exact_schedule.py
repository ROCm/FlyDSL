# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Exact schedule: author-controlled instruction emission (gfx1250).

``exact_schedule()`` marks a region of kernel code that the LLVM backend
must emit **exactly as written**: no instruction reordering, no
auto-inserted ``s_waitcnt`` / ``s_wait_alu``, no hazard nops, no
``s_delay_alu``, no VOPD fusion, no ``s_clause`` grouping, and no code
motion across the boundary.  The kernel author owns synchronisation
inside the region; outside it the compiler manages scheduling as usual.

This example performs a 2-stage pipelined tensor copy on gfx1250 using
the **TDM** (Tensor Data Mover) for global-to-LDS loads.  The steady-
state K loop is wrapped in an ``exact_schedule`` region so that every
wait, barrier and nop is placed by the author::

    with exact_schedule(flush=FLUSH_DEFAULT):
        while more:
            # -- issue TDM load for next tile --
            fx.copy(tdm_load_atom, next_tile_g, next_tile_s)
            # -- author-managed waits --
            rocdl.s_wait_dscnt(0)         # wait for LDS reads
            rocdl.s_nop(0)                # hazard padding
            # -- consume current tile --
            fx.copy(copy_atom, cur_tile_s, cur_tile_g)
            rocdl.s_wait_tensorcnt(0)     # wait for TDM of next tile
            fx.barrier()                  # sync warps

Key APIs:

- ``rocdl.s_wait_tensorcnt(n)``: wait until outstanding TDM ops ≤ *n*
- ``rocdl.s_wait_dscnt(n)``:     wait until outstanding LDS reads ≤ *n*
- ``rocdl.s_wait_loadcnt(n)``:   wait until outstanding global loads ≤ *n*
- ``rocdl.s_wait_storecnt(n)``:  wait until outstanding global stores ≤ *n*
- ``rocdl.s_nop(n)``:            insert *n* + 1 cycles of nop (hazard padding)

Compiler flags (passed via ``LLC_OPTS`` env var):

- ``-amdgpu-exact-schedule-auto-msb``:     auto-insert ``s_set_vgpr_msb``
- ``-amdgpu-exact-schedule-auto-hazards``:  auto-insert hazard nops

Target: gfx1250 only (requires the exact-schedule LLVM extension).
"""

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.rocdl.exact_schedule import (
    exact_schedule,
    FLUSH_ALL,
    FLUSH_DEFAULT,
)

TM, TN = 128, 64
K_TILES = 4


@flyc.kernel
def exact_tdm_copy_kernel(
    A: fx.Tensor,
    B: fx.Tensor,
    k_tiles: fx.Int32,
    tm: fx.Constexpr[int] = TM,
    tn: fx.Constexpr[int] = TN,
):
    """2-stage pipelined TDM copy (A -> B) with exact scheduling."""
    # ── LDS box (one tile, reused across K iterations) ──
    lds = fx.SharedAllocator().allocate(fx.Array[fx.Float16, tm * tn]).peek()
    box_layout = fx.make_layout((tm, tn), (tn, 1))
    smem_tensor = fx.make_view(lds.ptr, fx.make_layout(((tm, tn), 1), ((tn, 1), tm * tn)))

    # ── TDM descriptors for load (A→LDS) and store (LDS→B) ──
    tdm_load_atom, tdmA = fx.rocdl.cdna5.make_tiled_tdm_atom(fx.rocdl.TensorLoad(), A, box_layout, (tm, tn))
    tdm_store_atom, tdmB = fx.rocdl.cdna5.make_tiled_tdm_atom(fx.rocdl.TensorStore(), B, box_layout, (tm, tn))

    # Partition: each block owns one N-slab, all K tiles down M.
    blk_tdmA = fx.zipped_divide(tdmA, (tm, tn))[None, (None, fx.block_idx.x)]
    blk_tdmB = fx.zipped_divide(tdmB, (tm, tn))[None, (None, fx.block_idx.x)]

    warp_crd, warp_layout = 0, fx.make_layout(1, 1)
    tAsA, tAgA = fx.rocdl.cdna5.tdm_partition(tdm_load_atom, warp_crd, warp_layout, smem_tensor, blk_tdmA)
    tBsB, tBgB = fx.rocdl.cdna5.tdm_partition(tdm_store_atom, warp_crd, warp_layout, smem_tensor, blk_tdmB)

    # ── Prologue: issue TDM load for tile 0 (compiler-managed) ──
    fx.copy(tdm_load_atom, tAgA[None, 0], tAsA[None, 0])

    # ── Steady loop inside exact_schedule ──
    # flush=FLUSH_DEFAULT skips DSCNT and TENSORCNT: the prologue's TDM load
    # is still in flight by design — the loop's first s_wait_tensorcnt will
    # pick it up.
    with exact_schedule(flush=FLUSH_DEFAULT):
        for k in range(k_tiles):
            # 1. Wait for TDM load of tile k to land in LDS.
            rocdl.s_wait_tensorcnt(0)

            # 2. Barrier: all warps see the LDS data before consuming it.
            fx.barrier()

            # 3. Issue TDM store: LDS → global B[k].
            fx.copy(tdm_store_atom, tBsB[None, 0], tBgB[None, k])

            # 4. Wait for the store to drain before reusing the LDS box.
            rocdl.s_wait_tensorcnt(0)

            # 5. Barrier before the next TDM load overwrites LDS.
            fx.barrier()

            # 6. Issue TDM load for tile k+1 (prefetch the next iteration).
            #    On the last iteration this loads past the end; the OOB is
            #    harmless because the data is never consumed.
            if k + 1 < k_tiles:
                fx.copy(tdm_load_atom, tAgA[None, k + 1], tAsA[None, 0])

    # ── Epilogue: compiler-managed again ──


@flyc.jit
def exact_tdm_copy(
    A: fx.Tensor,
    B: fx.Tensor,
    m: fx.Int32,
    n: fx.Int32,
    stream: fx.Stream = fx.Stream(None),
):
    grid = ((n + TN - 1) // TN, 1, 1)
    exact_tdm_copy_kernel(A, B, (m + TM - 1) // TM).launch(grid=grid, block=(32, 1, 1), stream=stream)


# ── Run ──
NBLOCKS = 3
M, N = K_TILES * TM, NBLOCKS * TN  # 512 x 192

A = torch.arange(M * N, dtype=torch.int32).reshape(M, N).to(torch.float16).cuda()
B = torch.zeros(M, N, dtype=torch.float16).cuda()

exact_tdm_copy(A, B, M, N)
torch.cuda.synchronize()

ok = torch.equal(A.cpu(), B.cpu())
print(f"exact_schedule TDM copy: {'PASS' if ok else 'FAIL'}")
