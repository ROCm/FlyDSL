# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Start here: the smallest whole kernel with a region. It loads A and B, multiplies them in a
``mode="manual"`` region and stores C, and the MMA is written two ways: as ``fx.gemm`` and as the machine
instruction ``fx.rocdl.mir(...)``.

Run: ``python3 examples/experimental/region_modes/00-starter.py``

Look at:

- the printed "== the region report": the report of each build as ``rr.format_report`` prints it. The row of region
  "mma" says ``manual``, order ``ok``, and counts the waits as written+added: the author wrote none, the
  compiler added them (``compiler="assist"``, the level when none is written). The listing under it is the
  code of the region in the order it was written: two loads, then the MFMA, once per K step;
- ``fx.gemm`` and ``fx.rocdl.mir``: the two listings hold the same instructions in the same order;
- two lines of plain Python that run while the kernel is traced, not on the device.
  ``fx.range_constexpr`` repeats its body once per K step, so ``k`` is a Python int (``range`` and
  ``fx.range`` make a loop of the kernel, and the region becomes several). ``fx.const_expr(use_mir)`` traces
  one branch only. Write a loop or an ``if`` this way when it only chooses what is traced.
"""

import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr

TILE_M, TILE_N, K_STEPS = 16, 16, 2
TILE_K = 4 * K_STEPS  # one MFMA 16x16x4 per K step
# The instruction fx.gemm selects for the atom below, with C and D in VGPRs.
MFMA = "V_MFMA_F32_16X16X4F32_vgprcd_e64"


def build(use_mir: bool):
    """The launcher; ``use_mir`` picks how the MMA is written, while the kernel is traced."""

    @flyc.kernel
    def starter_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        A = fx.rocdl.make_buffer_tensor(A)
        B = fx.rocdl.make_buffer_tensor(B)
        C = fx.rocdl.make_buffer_tensor(C)
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))  # one wave, one atom
        thr_mma = tiled_mma.thr_slice(tid)
        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        thr_copy_A = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_B = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_C = fx.make_tiled_copy_C(copy_atom, tiled_mma).get_slice(tid)
        frag_A = thr_mma.make_fragment_A(A)
        frag_B = thr_mma.make_fragment_B(B)
        frag_C = thr_mma.make_fragment_C(C)
        src_A, dst_A = thr_copy_A.partition_S(A), thr_copy_A.retile(frag_A)
        src_B, dst_B = thr_copy_B.partition_S(B), thr_copy_B.retile(frag_B)
        frag_C.fill(0)
        acc_C = frag_C[(None, 0), 0, 0]  # the accumulator of the one atom: four values per lane

        with fx.region("mma", mode="manual"):  # the written order is the emitted order
            for k in fx.range_constexpr(K_STEPS):  # a loop that builds views is written so too
                fx.copy(copy_atom, src_A[None, 0, k], dst_A[None, 0, k])
                fx.copy(copy_atom, src_B[None, 0, k], dst_B[None, 0, k])
                if fx.const_expr(use_mir):
                    # Operands as the instruction has them: A, B, C, then cbsz, abid, blgp.
                    a = frag_A[None, 0, k].load()[0]
                    b = frag_B[None, 0, k].load()[0]
                    acc = fx.rocdl.mir(MFMA, a, b, acc_C.load(), 0, 0, 0, type=fx.Vector[fx.Float32, 4])
                    acc_C.store(acc)
                else:
                    fx.gemm(mma_atom, acc_C, frag_A[None, 0, k], frag_B[None, 0, k], acc_C)

        fx.copy(copy_atom, thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C), pred=None)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((TILE_M, TILE_K), (TILE_K, 1))))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((TILE_N, TILE_K), (TILE_K, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((TILE_M, TILE_N), (TILE_N, 1))))
        starter_kernel(A, B, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _report(use_mir: bool):
    """Compiles on host tensors, which only stand for the arguments: nothing is launched."""
    host = [torch.zeros(shape) for shape in ((TILE_M, TILE_K), (TILE_N, TILE_K), (TILE_M, TILE_N))]
    (report,) = flyc.compile(build(use_mir), *host, compile_only=True).region_reports().values()
    return report


def _steps(report):
    """The loads and the MFMAs of region "mma", in the order of its listing."""
    (region,) = [r for r in report["regions"] if r.get("name") == "mma"]
    ops = [entry["asm"].split()[0] for entry in region["listing"]]
    return region, [op for op in ops if op.startswith(("buffer_load", "v_mfma"))]


def compile_demo() -> None:
    listed = {}
    for use_mir, title in ((False, "fx.gemm"), (True, "fx.rocdl.mir")):
        report = _report(use_mir)
        print(f"== the region report, the MMA written as {title}")
        print(rr.format_report(report, listing=True).rstrip())
        region, listed[title] = _steps(report)
        state = (region["mode"], region["compiler"], region["order"]["result"], region["added"]["waits"] > 0)
        assert state == ("manual", "assist", "ok", True), f"not manual, assist, order ok, waits added: {region}"
        one_step = ["buffer_load_dword", "buffer_load_dword", "v_mfma_f32_16x16x4_f32"]
        assert listed[title] == one_step * K_STEPS, f"{title}: the listing is not the written order: {listed[title]}"
        print()
    assert listed["fx.gemm"] == listed["fx.rocdl.mir"], listed
    print("fx.gemm and fx.rocdl.mir: the same instructions in the same order")


def run_demo() -> bool:
    a = torch.randn(TILE_M, TILE_K, dtype=torch.float32).cuda()
    b = torch.randn(TILE_N, TILE_K, dtype=torch.float32).cuda()
    out = []
    for use_mir in (False, True):
        c = torch.zeros(TILE_M, TILE_N, dtype=torch.float32).cuda()
        build(use_mir)(a, b, c, stream=torch.cuda.Stream())
        torch.cuda.synchronize()
        out.append(c)
    return torch.allclose(out[0], a @ b.T, atol=1e-5, rtol=1e-5) and torch.equal(out[0], out[1])


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
