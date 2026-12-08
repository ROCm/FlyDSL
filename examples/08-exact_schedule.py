# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Exact schedule: author-controlled instruction emission (gfx1250).

``exact_schedule()`` marks a region of kernel code that the LLVM backend must
emit **exactly as written**: no instruction reordering, no auto-inserted
``s_waitcnt`` / ``s_wait_alu``, no hazard nops, no ``s_delay_alu``, no VOPD
fusion, no ``s_clause`` grouping, and no code motion across the boundary.
The kernel author owns synchronisation inside the region; outside it the
compiler manages scheduling as usual.

This example wraps a tile-based copy (B = A) in an ``exact_schedule`` region
and inserts the ``s_wait_loadcnt`` / ``s_wait_storecnt`` that the compiler
would normally generate on its own.

Key APIs demonstrated::

    from flydsl.expr.rocdl.exact_schedule import exact_schedule, set_bank

    with exact_schedule(flush=FLUSH_ALL):
        # ... author-managed code ...
        fx.rocdl.s_wait_loadcnt(0)   # explicit wait
        set_bank(1)                  # switch VGPR bank (s_set_vgpr_msb)

VGPR bank switching (``set_bank``): gfx1250 has 1024 VGPRs in 4 banks of
256.  Instructions encode register numbers in 8 bits, and ``s_set_vgpr_msb``
selects which bank those 8 bits address.  ``set_bank(curbank, prebank)``
emits the intrinsic; in production kernels this is paired with explicit
register pins (``sched.bank`` / ``sched.vgpr``) so accumulators and sources
live in different banks.

Compiler flags for the region:

- ``-amdgpu-exact-schedule-auto-msb``   : auto-insert ``s_set_vgpr_msb``
- ``-amdgpu-exact-schedule-auto-hazards``: auto-insert hazard nops

Pass them via the ``LLC_OPTS`` environment variable::

    LLC_OPTS="-amdgpu-exact-schedule-auto-msb -amdgpu-exact-schedule-auto-hazards"

Target: gfx1250 only (requires the exact-schedule LLVM extension).
"""

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.rocdl.exact_schedule import (
    exact_schedule,
    set_bank,
    compute_bank,
    FLUSH_ALL,
    FLUSH_DEFAULT,
    FLUSH_NONE,
)

TILE_M, TILE_N = 8, 64  # 8 rows x 64 cols per block tile


@flyc.kernel
def exact_copy_kernel(
    A: fx.Tensor,
    B: fx.Tensor,
    tiled_copy: fx.TiledCopy,
):
    """Copy A -> B inside an exact_schedule region with manual waits."""
    tid = fx.thread_idx.x
    bid_m, bid_n = fx.block_idx.x, fx.block_idx.y

    TileMN = tiled_copy.tile_mn

    gA = fx.flat_divide(A, TileMN)[None, None, bid_m, bid_n]
    gB = fx.flat_divide(B, TileMN)[None, None, bid_m, bid_n]

    thr_copy = tiled_copy.get_slice(tid)
    thr_gA = thr_copy.partition_S(gA)
    thr_gB = thr_copy.partition_D(gB)
    thr_rA = fx.make_fragment_like(thr_gA)

    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

    # ── Exact-schedule region ──
    # flush=FLUSH_ALL: the compiler waits for every outstanding counter before
    # entering, so the region starts with a clean slate. Use FLUSH_DEFAULT
    # (skips DSCNT and TENSORCNT) in a software-pipelined loop where the
    # prologue's LDS fills / TDM loads are still in flight by design.
    with exact_schedule(flush=FLUSH_ALL):
        # 1. Issue global loads (A -> registers).
        fx.copy(copy_atom, thr_gA, thr_rA)

        # 2. The compiler will NOT auto-insert a wait here.
        #    We must explicitly wait for the loads to land.
        fx.rocdl.s_wait_loadcnt(0)

        # 3. Issue global stores (registers -> B).
        fx.copy(copy_atom, thr_rA, thr_gB)

        # 4. Wait for stores before leaving the region.
        fx.rocdl.s_wait_storecnt(0)

    # Outside the region the compiler manages scheduling normally.


@flyc.jit
def exact_copy(
    A: fx.Tensor,
    B: fx.Tensor,
    stream: fx.Stream = fx.Stream(None),
):
    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    tiled_copy = fx.make_tiled_copy_tv(
        copy_atom,
        fx.make_ordered_layout((8, 16), order=(1, 0)),
        fx.make_ordered_layout((1, 4), order=(0, 1)),
    )
    tile_m, tile_n = tiled_copy.tile_mn.unpack()

    M, N = A.shape.unpack()
    grid_m = (M + tile_m - 1) // tile_m
    grid_n = (N + tile_n - 1) // tile_n
    exact_copy_kernel(A, B, tiled_copy).launch(
        grid=(grid_m, grid_n, 1),
        block=(8 * 16, 1, 1),
        stream=stream,
    )


# ── Utility demo: compute_bank ──
# In a real kernel set_bank(curbank, prebank) emits s_set_vgpr_msb.
# compute_bank returns the raw immediate for inspection:
assert compute_bank(1) == 0x0055  # all slots to bank 1, previous bank 0
assert compute_bank(2, prebank=1) == 0x55AA  # bank 1 -> bank 2
assert compute_bank((0, 3, 2, 0), prebank=(3, 0, 1, 3)) == 0xF40B

# ── Run ──
M, N = 128, 256
A = torch.randn(M, N, dtype=torch.float32, device="cuda")
B = torch.zeros_like(A)

exact_copy(A, B)
torch.cuda.synchronize()

ok = torch.equal(A.cpu(), B.cpu())
print(f"exact_schedule copy: {'PASS' if ok else 'FAIL'}")
