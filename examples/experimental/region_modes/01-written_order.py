# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Write loads and matrix instructions directly in a manual region, then verify their order in the report.

Run: python3 examples/experimental/region_modes/01-written_order.py

Moving the A1 load before the first matrix instruction changes the reported order. Both schedules
compute the same tile. The auto build shows the order chosen by the compiler.

The instructions follow the target: MFMA on one wave64 block on CDNA (gfx942, gfx950), WMMA on one wave32
on gfx1250. The region and the report are the same; only the atoms, the tile and the instruction names differ.
"""

import sys
from types import SimpleNamespace

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import get_rocm_arch


def _config(arch):
    if arch.startswith("gfx1250"):
        # 16x16x32 bf16 WMMA on one wave32. A fragment is 16 values per lane, two 128-bit loads (atoms).
        return SimpleNamespace(
            m=32, n=32, k=32, block=32, dtype=torch.bfloat16, atoms=2,
            load="buffer_load_b128", mma="v_wmma_f32_16x16x32_bf16",
        )  # fmt: skip
    # 16x16x4 f32 MFMA on four wave64 waves; a fragment is one 32-bit load.
    return SimpleNamespace(
        m=64, n=64, k=4, block=256, dtype=torch.float32, atoms=1,
        load="buffer_load_dword", mma="v_mfma_f32_16x16x4_f32",
    )  # fmt: skip


def build(*, swapped=False):
    cfg = _config(get_rocm_arch())
    wmma = cfg.atoms == 2

    @flyc.kernel
    def tile_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        A = fx.rocdl.make_buffer_tensor(A)
        B = fx.rocdl.make_buffer_tensor(B)
        C = fx.rocdl.make_buffer_tensor(C)
        if fx.const_expr(wmma):
            mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
            tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
            copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        else:
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
            tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((2, 2, 1), (1, 2, 0)))
            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            copy_c = copy_atom
        thr_mma = tiled_mma.thr_slice(tid)
        thr_copy_A = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_B = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)
        frag_A = thr_mma.make_fragment_A(A)
        frag_B = thr_mma.make_fragment_B(B)
        frag_C = thr_mma.make_fragment_C(C)
        src_A, dst_A = thr_copy_A.partition_S(A), thr_copy_A.retile(frag_A)
        src_B, dst_B = thr_copy_B.partition_S(B), thr_copy_B.retile(frag_B)

        def operand(frag, i):
            # One atom takes a rank-1 view; on WMMA the two 128-bit halves of a fragment are one mode.
            view = frag[None, i, 0]
            return fx.make_view(fx.get_iter(view), fx.coalesce(view.layout)) if wmma else view

        a0, a1 = operand(frag_A, 0), operand(frag_A, 1)
        b0, b1 = operand(frag_B, 0), operand(frag_B, 1)
        cv = None if wmma else (None, 0)  # the values of one accumulator tile
        c00, c10 = frag_C[cv, 0, 0], frag_C[cv, 1, 0]
        c01, c11 = frag_C[cv, 0, 1], frag_C[cv, 1, 1]
        frag_C.fill(0)

        def load(src, dst, i):
            # One fx.copy per atom: a manual region places each atom call, not the several one fx.copy expands to.
            if fx.const_expr(wmma):
                for j in fx.range_constexpr(cfg.atoms):
                    fx.copy(copy_atom, src[(None, j), i, 0], dst[(None, j), i, 0])
            else:
                fx.copy(copy_atom, src[None, i, 0], dst[None, i, 0])

        with fx.region("tile", mode="manual"):
            load(src_A, dst_A, 0)
            load(src_B, dst_B, 0)
            if fx.const_expr(swapped):
                load(src_A, dst_A, 1)
            fx.gemm(mma_atom, c00, a0, b0, c00)
            if fx.const_expr(not swapped):
                load(src_A, dst_A, 1)
            fx.gemm(mma_atom, c10, a1, b0, c10)
            load(src_B, dst_B, 1)
            fx.gemm(mma_atom, c01, a0, b1, c01)
            fx.gemm(mma_atom, c11, a1, b1, c11)

        fx.copy(copy_c, thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C), pred=None)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        # Static layouts: the address of a load is a constant offset, and the region holds little but the steps.
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((cfg.m, cfg.k), (cfg.k, 1))))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((cfg.n, cfg.k), (cfg.k, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((cfg.m, cfg.n), (cfg.n, 1))))
        tile_kernel(A, B, C).launch(grid=(1, 1, 1), block=(cfg.block, 1, 1), stream=stream)

    return launch


def compile_demo() -> None:
    cfg = _config(get_rocm_arch())
    host = [
        torch.zeros(shape, dtype=cfg.dtype) for shape in ((cfg.m, cfg.k), (cfg.n, cfg.k))
    ] + [torch.zeros(cfg.m, cfg.n)]
    n, load, mma = cfg.atoms, cfg.load, cfg.mma
    written = [load] * (2 * n) + [mma] + [load] * n + [mma] + [load] * n + [mma, mma]
    swapped = [load] * (3 * n) + [mma, mma] + [load] * n + [mma, mma]
    for label, compile_kernel, launch, expected in (
        ("manual", flyc.compile, build(), written),
        ("manual with A1 moved earlier", flyc.compile, build(swapped=True), swapped),
        ("auto", flyc.compile[{"region_mode": "*=auto"}], build(), None),
    ):
        (report,) = compile_kernel(launch, *host, compile_only=True).region_reports().values()
        (tile,) = [region for region in report["regions"] if region.get("name") == "tile"]
        listing = [entry["asm"] for entry in tile["listing"] if entry["asm"].startswith(("buffer_load", "v_mfma", "v_wmma"))]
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
    cfg = _config(get_rocm_arch())
    # Small integers are exact in bf16, so the products and sums are exact in f32 on both targets.
    a = (torch.randn(cfg.m, cfg.k) * 4).round().to(cfg.dtype).cuda()
    b = (torch.randn(cfg.n, cfg.k) * 4).round().to(cfg.dtype).cuda()
    reference = a.float() @ b.float().T
    outputs = []
    for swapped in (False, True):
        c = torch.empty(cfg.m, cfg.n, dtype=torch.float32).cuda()
        build(swapped=swapped)(a, b, c, stream=torch.cuda.Stream())
        outputs.append(c)
    torch.cuda.synchronize()
    return all(torch.allclose(c, reference, atol=1e-3, rtol=1e-5) for c in outputs)


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
