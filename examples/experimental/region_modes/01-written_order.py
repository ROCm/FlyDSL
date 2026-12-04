# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The written order is the emitted order: a table of steps drives a ``mode="manual"`` region, and the listing of
the region report holds the same steps, row by row.

Run: ``python3 examples/experimental/region_modes/01-written_order.py``

Look at:

- ``the table and the listing``: each step of the table beside the instruction the report lists at that place.
  The row of the report above it says ``manual``, order ``ok``, and counts the waits as written+added: the
  compiler still adds the waits (``compiler="assist"``, the level when none is written);
- ``two rows swapped in the table``: the same two rows are swapped in the listing (the registers nobody
  placed, such as the ``s`` registers of the two buffers, are the allocator's in each compile);
- ``the order the compiler chooses``: the same steps in a ``mode="auto"`` region, alone and with scheduler
  hints. There the compiler orders, and the line under each says whether its order is the table's.
"""

import re
import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr
from flydsl.experimental import register_allocation as reg

BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 4

#   LA(m)    buffer_load: row atom m of A -> the A fragment
#   LB(n)    buffer_load: row atom n of B -> the B fragment
#   M(m,n)   MFMA:        C[m,n] += A[m] * B[n]
# The order is the choice: here each MFMA is written right behind the loads of its two operands.
TABLE = "LA(0) LB(0) M(0,0) LA(1) M(1,0) LB(1) M(0,1) M(1,1)"
# M(0,0) and LA(1) swapped: every MFMA still follows the loads of its two operands (checked() asserts it).
SWAPPED = "LA(0) LB(0) LA(1) M(0,0) M(1,0) LB(1) M(0,1) M(1,1)"
# The A and B fragments are placed, so that a listed instruction names its step by its registers:
# A[m] is v(A_AT + m), B[n] is v(B_AT + n).
A_AT, B_AT = 32, 34


def checked(table):
    """The steps of a table. An MFMA has to follow the loads of its two operands."""
    steps = table.split()
    for at, step in enumerate(steps):
        if step.startswith("M"):
            m, n = step[2:-1].split(",")
            assert f"LA({m})" in steps[:at] and f"LB({n})" in steps[:at], f"{step} runs before its operands are loaded"
    return steps


def one_atom_views(src_A, dst_A, src_B, dst_B, frag_A, frag_B, frag_C):
    """The operands of every step, sliced once: a copy of one atom is one load, a gemm of three is one MFMA."""
    view = {}
    for i in range(2):
        view[f"LA({i})"] = (src_A[None, i, 0], dst_A[None, i, 0])
        view[f"LB({i})"] = (src_B[None, i, 0], dst_B[None, i, 0])
        for j in range(2):
            view[f"M({i},{j})"] = (frag_C[(None, 0), i, j], frag_A[None, i, 0], frag_B[None, j, 0])
    return view


def emit(steps, view, mma_atom, copy_atom, hints=False):
    """One call per step, in the order of the table."""
    for step in steps:
        if step.startswith("M"):
            c, a, b = view[step]
            fx.gemm(mma_atom, c, a, b, c)
        else:
            fx.copy(copy_atom, *view[step])
    if hints:  # the table once more, as a request to the scheduler: one group of one instruction per step
        for step in steps:
            (fx.rocdl.sched_mfma if step.startswith("M") else fx.rocdl.sched_vmem)(1)
        fx.rocdl.sched_barrier(0)


def build(table, how):
    """The launcher of one variant: ``"manual"``, ``"auto"``, ``"hints"``, or ``"plain"`` (no region)."""
    steps = checked(table)

    @flyc.kernel
    def tile_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        A = fx.rocdl.make_buffer_tensor(A)
        B = fx.rocdl.make_buffer_tensor(B)
        C = fx.rocdl.make_buffer_tensor(C)
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((2, 2, 1), (1, 2, 0)))
        thr_mma = tiled_mma.thr_slice(tid)
        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        thr_copy_A = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_B = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_C = fx.make_tiled_copy_C(copy_atom, tiled_mma).get_slice(tid)
        frag_A = thr_mma.make_fragment_A(A)
        frag_B = thr_mma.make_fragment_B(B)
        frag_C = thr_mma.make_fragment_C(C)
        reg.register_place(frag_A, reg.rocdl.VGPR32, start_idx=A_AT)
        reg.register_place(frag_B, reg.rocdl.VGPR32, start_idx=B_AT)
        src_A, dst_A = thr_copy_A.partition_S(A), thr_copy_A.retile(frag_A)
        src_B, dst_B = thr_copy_B.partition_S(B), thr_copy_B.retile(frag_B)
        view = one_atom_views(src_A, dst_A, src_B, dst_B, frag_A, frag_B, frag_C)  # sliced before the region
        frag_C.fill(0)

        if how == "manual":
            with fx.region("tile", mode="manual"):  # the order of the table is the order of the code
                emit(steps, view, mma_atom, copy_atom)
        elif how == "plain":
            emit(steps, view, mma_atom, copy_atom)  # no region: the plain variant of run_demo()
        else:
            with fx.region("tile", mode="auto"):  # only a name in the report: the compiler orders
                emit(steps, view, mma_atom, copy_atom, hints=how == "hints")

        fx.copy(copy_atom, thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C), pred=None)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        # Static layouts: the address of a load is a constant offset, and the region holds little but the steps.
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((BLOCK_M, BLOCK_K), (BLOCK_K, 1))))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((BLOCK_N, BLOCK_K), (BLOCK_K, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((BLOCK_M, BLOCK_N), (BLOCK_N, 1))))
        tile_kernel(A, B, C).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def _report(table, how):
    """The region report of one variant, compiled on host tensors: they only stand for the arguments."""
    host = [torch.zeros(shape) for shape in ((BLOCK_M, BLOCK_K), (BLOCK_N, BLOCK_K), (BLOCK_M, BLOCK_N))]
    (report,) = flyc.compile(build(table, how), *host, compile_only=True).region_reports().values()
    return report


def _listed(report):
    """``(step, pos, asm)`` of every load and MFMA of region "tile", in the order of its listing."""
    rows = []
    for region in report["regions"]:
        for entry in region["listing"] if region.get("name") == "tile" else ():
            asm = entry["asm"]
            v = [int(n) for n in re.findall(r"\bv\[?(\d+)", asm)]  # the VGPRs of the instruction, as written
            if asm.startswith("buffer_load"):
                rows.append((f"LA({v[0] - A_AT})" if v[0] < B_AT else f"LB({v[0] - B_AT})", entry["pos"], asm))
            elif asm.startswith("v_mfma"):  # v_mfma C, A, B, C
                rows.append((f"M({v[1] - A_AT},{v[2] - B_AT})", entry["pos"], asm))
    return rows  # the rest of the listing is address arithmetic: emitted where it is written, not a step


def _show(table, rows, other=()):
    """Prints each step of the table beside the instruction listed at its place; the two have to be the same step."""
    steps = checked(table)
    for at, (wanted, (_, pos, asm)) in enumerate(zip(steps, rows)):
        print(f"{wanted:7} pos {pos:<2} {asm}" + ("   <- swapped" if other and other[at] != wanted else ""))
    assert [step for step, _, _ in rows] == steps, f"the listing is not the table {table}: {rows}"


def compile_demo() -> None:
    report = _report(TABLE, "manual")
    print('== the table and the listing: region "tile", mode="manual"')
    print("\n".join(rr.format_report(report, listing=True).splitlines()[3:5]))
    rows = _listed(report)
    _show(TABLE, rows)
    (region,) = [r for r in report["regions"] if r.get("name") == "tile"]
    state = (region["mode"], region["compiler"], region["order"]["result"], region["added"]["waits"] > 0)
    assert state == ("manual", "assist", "ok", True), f"not manual, assist, order ok, waits added: {region}"

    print("\n== two rows swapped in the table: M(0,0) and LA(1)")
    swapped = _listed(_report(SWAPPED, "manual"))
    _show(SWAPPED, swapped, other=checked(TABLE))  # each listing is its table: the two rows swap in the listing

    print("\n== the order the compiler chooses for the steps of the table")
    for how, title in (("auto", 'mode="auto"'), ("hints", 'mode="auto" and scheduler hints')):
        steps = [step for step, _, _ in _listed(_report(TABLE, how))]
        assert sorted(steps) == sorted(checked(TABLE)), f"{how}: other steps than the table's: {steps}"
        print(f"{title}: {' '.join(steps)}")
        print(f"  equals the table: {steps == checked(TABLE)}")


def run_demo() -> bool:
    a = torch.randn(BLOCK_M, BLOCK_K, dtype=torch.float32).cuda()
    b = torch.randn(BLOCK_N, BLOCK_K, dtype=torch.float32).cuda()
    out = {}
    for how in ("manual", "plain"):
        out[how] = torch.zeros(BLOCK_M, BLOCK_N, dtype=torch.float32).cuda()
        build(TABLE, how)(a, b, out[how], stream=torch.cuda.Stream())
        torch.cuda.synchronize()
    reference = a @ b.T
    return torch.allclose(out["manual"], reference, atol=1e-5, rtol=1e-5) and torch.equal(out["manual"], out["plain"])


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
