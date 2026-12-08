# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Exact schedule: emit a block of kernel code exactly as written (gfx1250).

Needs an LLVM with ``llvm.amdgcn.exact.schedule.begin/end`` (branch
``exact-schedule``). Between the markers the backend inserts no s_wait_* counters,
s_wait_alu, hazard nops, s_delay_alu, s_clause or s_set_vgpr_msb, fuses nothing
(VOPD), keeps the source order and does not move code in or out. It still
checks the author: an operand the current VGPR MSB mode cannot reach, a strict
register pin it cannot honour, or an RA copy / spill / remat inside the region
is a compile error. Outside the region the kernel is compiled normally.

Wrap the whole loop op, not its body::

    from flydsl.expr.rocdl.experimental.exact_schedule import exact_schedule

    with exact_schedule():               # default: dscnt / tensorcnt inherited
        while more:                      # scf loop -> begin in the preheader,
            ...                          #   end at the top of the exit block
    # epilogue: compiler-managed again

Inside, the author owns synchronisation: ``rocdl.s_wait_dscnt`` /
``s_wait_tensorcnt`` / ``s_wait_loadcnt``, ``rocdl.s_barrier_signal/wait``
(not ``gpu.barrier()``, whose fence turns into extra waits), ``s_set_vgpr_msb``
via :func:`set_bank` (the mode is 0 at entry) and hazard padding
(``rocdl.s_nop``, ``s_wait_alu``).
"""

from __future__ import annotations

from ...extern import ffi

__all__ = [
    "exact_schedule",
    "set_bank",
    "compute_bank",
    "LOADCNT",
    "DSCNT",
    "EXPCNT",
    "STORECNT",
    "SAMPLECNT",
    "BVHCNT",
    "KMCNT",
    "XCNT",
    "ASYNCCNT",
    "TENSORCNT",
    "FLUSH_ALL",
    "FLUSH_DEFAULT",
    "FLUSH_NONE",
]

# Entry policy: counters (one bit per AMDGPU::InstCounterType) the compiler
# waits to 0 before the region. A counter left out is inherited: what the code
# before the region still has in flight is the author's to wait for.
LOADCNT = 1 << 0  # vmcnt
DSCNT = 1 << 1
EXPCNT = 1 << 2
STORECNT = 1 << 3  # vscnt
SAMPLECNT = 1 << 4
BVHCNT = 1 << 5
KMCNT = 1 << 6
XCNT = 1 << 7
ASYNCCNT = 1 << 8
TENSORCNT = 1 << 9

FLUSH_ALL = 0x3FF
FLUSH_NONE = 0
# A software-pipelined main loop consumes the LDS fills and TDM loads its
# prologue left in flight with its own s_wait_dscnt / s_wait_tensorcnt.
FLUSH_DEFAULT = FLUSH_ALL & ~(DSCNT | TENSORCNT)  # 0x1fd
_NO_ENTRY_HAZARDS = 1 << 16

_begin = ffi("llvm.amdgcn.exact.schedule.begin", ["int32"], "void")
_set_vgpr_msb = ffi("llvm.amdgcn.s.set.vgpr.msb", ["int32"], "void")
_end = ffi("llvm.amdgcn.exact.schedule.end", [], "void")

_depth = 0


class exact_schedule:
    """Context manager for exact scheduling: emit code exactly as written.

    flush:         counters to wait for before the region (see FLUSH_*).
    entry_hazards: resolve hazards against the code before the region
                   (an s_wait_alu + nop padding before begin); False trusts
                   the author's first instructions.
    exit_tag:      text of an empty asm comment emitted after end; distinct
                   tags keep MLIR from merging identical exit blocks of several
                   regions (e.g. one per wave), which would share one end.
    """

    def __init__(self, flush: int = FLUSH_DEFAULT, *, entry_hazards: bool = True, exit_tag: str | None = None):
        flush = int(flush)
        if flush & ~FLUSH_ALL:
            raise ValueError(f"exact_schedule: flush 0x{flush:x} has bits outside the counter mask 0x{FLUSH_ALL:x}")
        self.flags = flush | (0 if entry_hazards else _NO_ENTRY_HAZARDS)
        self.exit_tag = exit_tag

    def __enter__(self):
        global _depth
        if _depth:
            raise RuntimeError("exact_schedule: regions cannot be nested")
        _begin(self.flags)
        _depth += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        global _depth
        _depth -= 1
        if exc_type is not None:  # tracing failed: don't add a dangling end
            return False
        _end()
        if self.exit_tag is not None:
            from ...._mlir.dialects import llvm as _llvm

            _llvm.inline_asm(None, [], f"; {self.exit_tag}", "", has_side_effects=True)
        return False


# ---------------------------------------------------------------------------
# VGPR banks (s_set_vgpr_msb)
# ---------------------------------------------------------------------------
# Bank b reaches v[256*b : 256*b+256] through the 8-bit register field of an
# operand. The mode holds one 2-bit bank per operand slot; s_set_vgpr_msb's
# immediate is [7:0] the new mode and [15:8] the previous one, each packed as
# src0[1:0] | src1[3:2] | src2[5:4] | dst[7:6].


def _bank4(b, what):
    if isinstance(b, int):
        b = (b, b, b, b)
    b = tuple(int(x) for x in b)
    if len(b) != 4 or any(not 0 <= x <= 3 for x in b):
        raise ValueError(f"{what}: expected a bank 0..3 or (dst, src0, src1, src2) of banks, got {b!r}")
    return b


def _nibble(dst, src0, src1, src2):
    return src0 | src1 << 2 | src2 << 4 | dst << 6


def compute_bank(curbank, prebank=0) -> int:
    """The s_set_vgpr_msb immediate for ``curbank`` (new) after ``prebank``
    (previous). Same packing as PyGcn ``compute_bank``::

        compute_bank(1)                              # 0x55
        compute_bank(2, prebank=1)                   # 0x55aa
        compute_bank((0, 3, 2, 0), prebank=(3, 0, 1, 3))   # 0xf40b
    """
    return _nibble(*_bank4(prebank, "prebank")) << 8 | _nibble(*_bank4(curbank, "curbank"))


def set_bank(curbank, prebank=0) -> None:
    """Switch the VGPR banks (``s_set_vgpr_msb``) inside an exact_schedule block.

    ``curbank`` / ``prebank``: one bank 0..3 for every operand slot, or
    ``(dst, src0, src1, src2)``. Emits ``llvm.amdgcn.s.set.vgpr.msb`` (no inline
    asm); the backend tracks the mode and rejects an operand the current banks
    cannot reach. Outside an exact_schedule block the compiler owns the mode and
    the intrinsic is a compile error.
    """
    if not _depth:
        raise RuntimeError("set_bank: only inside 'with exact_schedule()' (the compiler owns the VGPR banks elsewhere)")
    _set_vgpr_msb(compute_bank(curbank, prebank))
