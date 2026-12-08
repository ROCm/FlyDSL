# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Write loads and MFMAs directly in a manual region, then verify their order in the report.

Run: python3 examples/experimental/region_modes/01-written_order.py

Moving the A1 load before the first MFMA changes the reported order. Both schedules
compute the same tile. The auto build shows the order chosen by the compiler.
"""

import sys

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 4


def build(*, swapped=False):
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
        src_A, dst_A = thr_copy_A.partition_S(A), thr_copy_A.retile(frag_A)
        src_B, dst_B = thr_copy_B.partition_S(B), thr_copy_B.retile(frag_B)

        a0, a1 = frag_A[None, 0, 0], frag_A[None, 1, 0]
        b0, b1 = frag_B[None, 0, 0], frag_B[None, 1, 0]
        c00, c10 = frag_C[(None, 0), 0, 0], frag_C[(None, 0), 1, 0]
        c01, c11 = frag_C[(None, 0), 0, 1], frag_C[(None, 0), 1, 1]
        frag_C.fill(0)

        with fx.region("tile", mode="manual"):
            fx.copy(copy_atom, src_A[None, 0, 0], dst_A[None, 0, 0])
            fx.copy(copy_atom, src_B[None, 0, 0], dst_B[None, 0, 0])
            if fx.const_expr(swapped):
                fx.copy(copy_atom, src_A[None, 1, 0], dst_A[None, 1, 0])
            fx.gemm(mma_atom, c00, a0, b0, c00)
            if fx.const_expr(not swapped):
                fx.copy(copy_atom, src_A[None, 1, 0], dst_A[None, 1, 0])
            fx.gemm(mma_atom, c10, a1, b0, c10)
            fx.copy(copy_atom, src_B[None, 1, 0], dst_B[None, 1, 0])
            fx.gemm(mma_atom, c01, a0, b1, c01)
            fx.gemm(mma_atom, c11, a1, b1, c11)

        fx.copy(copy_atom, thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C), pred=None)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        # Static layouts: the address of a load is a constant offset, and the region holds little but the steps.
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((BLOCK_M, BLOCK_K), (BLOCK_K, 1))))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((BLOCK_N, BLOCK_K), (BLOCK_K, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((BLOCK_M, BLOCK_N), (BLOCK_N, 1))))
        tile_kernel(A, B, C).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def compile_demo() -> None:
    host = [torch.zeros(shape) for shape in ((BLOCK_M, BLOCK_K), (BLOCK_N, BLOCK_K), (BLOCK_M, BLOCK_N))]
    load = "buffer_load_dword"
    mfma = "v_mfma_f32_16x16x4_f32"
    written = [load, load, mfma, load, mfma, load, mfma, mfma]
    swapped = [load, load, load, mfma, mfma, load, mfma, mfma]
    for label, compile_kernel, launch, expected in (
        ("manual", flyc.compile, build(), written),
        ("manual with A1 moved earlier", flyc.compile, build(swapped=True), swapped),
        ("auto", flyc.compile[{"region_mode": "*=auto"}], build(), None),
    ):
        (report,) = compile_kernel(launch, *host, compile_only=True).region_reports().values()
        (tile,) = [region for region in report["regions"] if region.get("name") == "tile"]
        listing = [entry["asm"] for entry in tile["listing"] if entry["asm"].startswith(("buffer_load", "v_mfma"))]
        order = [asm.split()[0] for asm in listing]
        print(f"== {label}: {tile['mode']}, order {tile['order']['result']}")
        print("\n".join(listing))
        if expected is None:
            assert tile["mode"] == "auto"
            assert sorted(order) == sorted(written)
        else:
            assert tile["mode"] == "manual" and tile["order"]["result"] == "ok"
            assert tile["added"]["waits"] > 0
            assert order == expected, (order, expected)


def run_demo() -> bool:
    a = torch.randn(BLOCK_M, BLOCK_K, dtype=torch.float32).cuda()
    b = torch.randn(BLOCK_N, BLOCK_K, dtype=torch.float32).cuda()
    reference = a @ b.T
    outputs = []
    for swapped in (False, True):
        c = torch.empty(BLOCK_M, BLOCK_N, dtype=torch.float32).cuda()
        build(swapped=swapped)(a, b, c, stream=torch.cuda.Stream())
        outputs.append(c)
    torch.cuda.synchronize()
    return all(torch.allclose(c, reference, atol=1e-5, rtol=1e-5) for c in outputs)


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
