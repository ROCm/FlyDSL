# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A loop written with scheduler hints, migrated to a ``mode="manual"`` region, then ``hoist=True`` and
``reg.anchor``, and the forms compared at compile level.

The kernel accumulates ``C += (scale * A_k) @ B_k^T`` over the K tiles of A and B, with
``scale = alpha * LOG2E`` and ``alpha`` an argument. The loop body has four loads, the two multiplies by the
scale and four MFMAs, in the order of ``TABLE``. It is compiled in five forms (``FORMS``):

- ``hints``: the body written with scheduler hints for the order; the compiler orders, and it moves what
  does not change across the loop (the scale, the per-lane part of the four load addresses) in front of the
  loop;
- ``manual``: the same body in a ``mode="manual"`` region. The order is the table, and the compiler does
  not move anything out of the loop: that arithmetic runs in every iteration;
- ``hoist``: the region written ``hoist=True``. The loop-invariant arithmetic leaves the loop again, and the
  report lists each instruction that left under ``hoisted``; the loads, the MFMAs and their order stay;
- ``anchor in loop``: the scale held in a VGPR with ``reg.anchor``, written in the loop body. An anchor stays
  where it is written, so the loop pays for it in every iteration;
- ``anchor in front``: the same anchor written in front of the loop. The loop is as short as in ``hoist``.

Run: ``python3 examples/experimental/region_modes/09-hints_to_manual.py``

Look at ``the forms side by side``: one line per form with the instructions of the loop body (the empty
inline asm of an anchor emits nothing and is not counted), the waits and nops the compiler added, its
copies, the length of the report's ``hoisted`` list (instructions that left the loop), and the VGPRs of the
kernel. The lines under it are the ``hoisted`` list of the report for the ``hoist`` form. What ``hoist``
still has more than ``hints`` is in the ``copies`` column. On a device every form then runs, and its output
is compared with torch.
"""

import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr
from flydsl.experimental import register_allocation as reg

BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 4
K = 64
ALPHA = 0.5
LOG2E = 1.4426950408889634

#   LA(m)    buffer_load: row atom m of the K tile of A -> the A fragment, then the multiply by the scale
#   LB(n)    buffer_load: row atom n of the K tile of B -> the B fragment
#   M(m,n)   MFMA:        C[m,n] += A[m] * B[n]
TABLE = "LA(0) LB(0) M(0,0) LA(1) M(1,0) LB(1) M(0,1) M(1,1)".split()

#: form -> (how the body is written, where the scale is made and whether it is anchored)
FORMS = {
    "hints": ("hints", "loop"),
    "manual": ("manual", "loop"),
    "hoist": ("hoist", "loop"),
    "anchor in loop": ("hoist", "anchor in loop"),
    "anchor in front": ("hoist", "anchor in front"),
}


def loop_body(k, how, scale, alpha, stride, operands, atoms):
    """One iteration, one call per step of the table. ``scale`` is None where the body makes it."""
    src_A, dst_A, src_B, dst_B, frag_A, frag_B, frag_C = operands
    mma_atom, copy_atom = atoms
    if scale is None:
        scale = alpha * fx.Float32(LOG2E)
    elif scale == "anchor in loop":
        scale = reg.anchor(alpha * fx.Float32(LOG2E), reg.rocdl.VGPR32)
    # The per-lane address is the tile at k = 0; the move to tile k is the scalar offset of the load.
    offset = fx.Int32(k) * stride
    for step in TABLE:
        i = int(step[-2]) if not step.startswith("M") else None
        if step.startswith("LA"):
            fx.copy(copy_atom, src_A[None, i, 0, 0], dst_A[None, i, 0], soffset=offset)
            a = frag_A[None, i, 0]
            a.store(a.load() * scale)
        elif step.startswith("LB"):
            fx.copy(copy_atom, src_B[None, i, 0, 0], dst_B[None, i, 0], soffset=offset)
        else:
            m, n = int(step[2]), int(step[4])
            c = frag_C[(None, 0), m, n]
            fx.gemm(mma_atom, c, frag_A[None, m, 0], frag_B[None, n, 0], c)
    if how == "hints":  # the table once more, as a request to the scheduler: one group per step
        for step in TABLE:
            (fx.rocdl.sched_mfma if step.startswith("M") else fx.rocdl.sched_vmem)(1)
        fx.rocdl.sched_barrier(0)


def build(form):
    """The launcher of one form of ``FORMS``."""
    how, scale_at = FORMS[form]

    @flyc.kernel
    def k_loop_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, alpha: fx.Float32):
        tid = fx.thread_idx.x
        A = fx.rocdl.make_buffer_tensor(A)
        B = fx.rocdl.make_buffer_tensor(B)
        C = fx.rocdl.make_buffer_tensor(C)
        gA = fx.flat_divide(A, (BLOCK_M, BLOCK_K))[None, None, 0, None]  # (BM, BK, k)
        gB = fx.flat_divide(B, (BLOCK_N, BLOCK_K))[None, None, 0, None]  # (BN, BK, k)
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((2, 2, 1), (1, 2, 0)))
        thr_mma = tiled_mma.thr_slice(tid)
        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        thr_copy_A = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_B = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_C = fx.make_tiled_copy_C(copy_atom, tiled_mma).get_slice(tid)
        frag_A = thr_mma.make_fragment_A(gA[None, None, 0])
        frag_B = thr_mma.make_fragment_B(gB[None, None, 0])
        frag_C = thr_mma.make_fragment_C(C)
        operands = (
            thr_copy_A.partition_S(gA),
            thr_copy_A.retile(frag_A),
            thr_copy_B.partition_S(gB),
            thr_copy_B.retile(frag_B),
            frag_A,
            frag_B,
            frag_C,
        )
        stride = fx.get_scalar(gA.stride[2])  # elements from one K tile to the next
        frag_C.fill(0)

        scale = None  # made in the loop body
        if scale_at == "anchor in loop":
            scale = scale_at
        elif scale_at == "anchor in front":
            scale = reg.anchor(alpha * fx.Float32(LOG2E), reg.rocdl.VGPR32)

        for k in range(K // BLOCK_K):
            if how == "hints":
                with fx.region("body", mode="auto"):  # only a name in the report, to count the body
                    loop_body(k, how, scale, alpha, stride, operands, (mma_atom, copy_atom))
            else:
                with fx.region("body", mode="manual", hoist=how == "hoist"):
                    loop_body(k, how, scale, alpha, stride, operands, (mma_atom, copy_atom))

        fx.copy(copy_atom, thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C), pred=None)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, alpha: fx.Float32, stream: fx.Stream = fx.Stream(None)):
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((BLOCK_M, K), (K, 1))))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((BLOCK_N, K), (K, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((BLOCK_M, BLOCK_N), (BLOCK_N, 1))))
        k_loop_kernel(A, B, C, alpha).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def _report(form):
    """The region report of one form, compiled on host tensors: they only stand for the arguments."""
    host = [torch.zeros(BLOCK_M, K), torch.zeros(BLOCK_N, K), torch.zeros(BLOCK_M, BLOCK_N)]
    (report,) = flyc.compile(build(form), *host, ALPHA, compile_only=True).region_reports().values()
    return report


def _counts(report):
    """What the side-by-side line shows of one form, from the region ``body`` and the kernel's registers."""
    (body,) = [r for r in report["regions"] if r.get("name") == "body"]
    added = body["added"]
    return body, {
        "insts": sum(1 for entry in body["listing"] if entry["asm"] != "inlineasm"),
        "added": added["waits"] + added["nops"],
        "copies": added["copies"],
        "hoisted": len(body["order"].get("hoisted") or []),
        "vgprs": report["occupancy"]["vgprs"],
    }


def compile_demo() -> None:
    reports = {form: _report(form) for form in FORMS}
    counts = {}
    print('== the forms side by side: the loop body, region "body"')
    print(f"{'form':16} {'insts':>5} {'added waits+nops':>16} {'copies':>6} {'hoisted':>7} {'vgprs':>5}")
    for form, report in reports.items():
        body, counts[form] = _counts(report)
        c = counts[form]
        print(f"{form:16} {c['insts']:>5} {c['added']:>16} {c['copies']:>6} {c['hoisted']:>7} {c['vgprs']:>5}")
        if form != "hints":
            state = (body["mode"], body["status"], body["order"]["result"])
            assert state == ("manual", "ok", "ok"), f"{form}: not manual, status ok, order ok: {state}"

    print('\n== what left the loop in the form "hoist"')
    for line in rr.format_report(reports["hoist"]).splitlines():
        if line.startswith("hoisted"):
            print(line)

    manual, hoist = counts["manual"], counts["hoist"]
    assert manual["hoisted"] == 0 and hoist["hoisted"] > 0, (manual, hoist)
    assert hoist["insts"] < manual["insts"], f"hoist=True made the loop no shorter: {manual} {hoist}"
    hints = counts["hints"]
    assert hoist["insts"] - hints["insts"] == hoist["copies"] - hints["copies"], (hints, hoist)
    assert counts["anchor in front"]["insts"] == hoist["insts"], counts
    assert counts["anchor in loop"]["insts"] > counts["anchor in front"]["insts"], counts


def run_demo() -> bool:
    a = torch.randn(BLOCK_M, K, dtype=torch.float32)
    b = torch.randn(BLOCK_N, K, dtype=torch.float32)
    reference = ((a.double() * (ALPHA * LOG2E)) @ b.double().T).float()
    ok = True
    for form in FORMS:
        out = torch.zeros(BLOCK_M, BLOCK_N, dtype=torch.float32).cuda()
        build(form)(a.cuda(), b.cuda(), out, ALPHA, stream=torch.cuda.Stream())
        torch.cuda.synchronize()
        close = torch.allclose(out.cpu(), reference, atol=1e-4, rtol=1e-4)
        print(f"{form}: output equals torch: {close}")
        ok = ok and close
    return ok


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
