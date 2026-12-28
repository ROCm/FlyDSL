# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Move one BF16 load across the first MFMA on CDNA4 (gfx950).

One wave computes a 32x32 tile with four 16x16x32 MFMAs. The first MFMA
uses only A0 and B0, so loading A1 earlier leaves the result unchanged.
"""

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, cdna4
from flydsl.runtime.device import get_rocm_arch


def a1_late(a, b, offset0, offset1, acc, mode):
    with ScheduleRegion(mode=mode):
        a0 = cdna4.BUFFER_LOAD_DWORDX4(a, offset0, dtype=fx.Vector[fx.BFloat16, 8])
        b0 = cdna4.BUFFER_LOAD_DWORDX4(b, offset0, dtype=fx.Vector[fx.BFloat16, 8])
        c00 = cdna4.V_MFMA_F32_16X16X32_BF16(a0, b0, acc)
        a1 = cdna4.BUFFER_LOAD_DWORDX4(a, offset1, dtype=fx.Vector[fx.BFloat16, 8])  # After the first MFMA
        c10 = cdna4.V_MFMA_F32_16X16X32_BF16(a1, b0, acc)
        b1 = cdna4.BUFFER_LOAD_DWORDX4(b, offset1, dtype=fx.Vector[fx.BFloat16, 8])
        c01 = cdna4.V_MFMA_F32_16X16X32_BF16(a0, b1, acc)
        c11 = cdna4.V_MFMA_F32_16X16X32_BF16(a1, b1, acc)
    return c00, c10, c01, c11


def a1_early(a, b, offset0, offset1, acc, mode):
    with ScheduleRegion(mode=mode):
        a0 = cdna4.BUFFER_LOAD_DWORDX4(a, offset0, dtype=fx.Vector[fx.BFloat16, 8])
        b0 = cdna4.BUFFER_LOAD_DWORDX4(b, offset0, dtype=fx.Vector[fx.BFloat16, 8])
        a1 = cdna4.BUFFER_LOAD_DWORDX4(a, offset1, dtype=fx.Vector[fx.BFloat16, 8])  # Before the first MFMA
        c00 = cdna4.V_MFMA_F32_16X16X32_BF16(a0, b0, acc)
        c10 = cdna4.V_MFMA_F32_16X16X32_BF16(a1, b0, acc)
        b1 = cdna4.BUFFER_LOAD_DWORDX4(b, offset1, dtype=fx.Vector[fx.BFloat16, 8])
        c01 = cdna4.V_MFMA_F32_16X16X32_BF16(a0, b1, acc)
        c11 = cdna4.V_MFMA_F32_16X16X32_BF16(a1, b1, acc)
    return c00, c10, c01, c11


def compile_demo():
    a = torch.zeros(32, 32, dtype=torch.bfloat16)
    b = torch.zeros_like(a)
    c = torch.zeros(32, 32, dtype=torch.float32)
    # Compare the same sequence across all three modes, then move A1 in manual mode.
    return (
        flyc.compile(build(a1_late, mode="auto"), a, b, c, compile_only=True),
        flyc.compile(build(a1_late, mode="group"), a, b, c, compile_only=True),
        flyc.compile(build(a1_late, mode="manual"), a, b, c, compile_only=True),
        flyc.compile(build(a1_early, mode="manual"), a, b, c, compile_only=True),
    )


def run_demo(kernels) -> None:
    # Small integers give an exact FP32 reference.
    rng = torch.Generator().manual_seed(950)
    a = torch.randint(-4, 5, (32, 32), generator=rng).bfloat16().cuda()
    b = torch.randint(-4, 5, (32, 32), generator=rng).bfloat16().cuda()
    reference = a.float() @ b.float().T
    stream = torch.cuda.current_stream()
    for kernel in kernels:
        out = torch.full_like(reference, float("nan"))
        kernel(a, b, out, stream)
        torch.testing.assert_close(out, reference, atol=0, rtol=0)
    print("All four schedules match the FP32 reference exactly.")


def build(schedule, *, mode):
    if not get_rocm_arch().startswith("gfx950"):
        raise RuntimeError("This MFMA example requires gfx950.")

    @flyc.kernel(name="auto_baseline" if mode == "auto" else f"{mode}_{schedule.__name__}")
    def tile_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        lane = fx.Int32(fx.thread_idx.x)
        a = fx.get_iter(fx.rocdl.make_buffer_tensor(A))
        b = fx.get_iter(fx.rocdl.make_buffer_tensor(B))

        # Each lane reads 8 BF16s from one row. The second tile starts 16 rows later.
        offset0 = ((lane % 16) * 32 + (lane // 16) * 8) * 2
        offset1 = offset0 + 16 * 32 * 2
        tiles = schedule(a, b, offset0, offset1, fx.full(4, 0.0, fx.Float32), mode)

        # Each lane owns four consecutive rows of one column per 16x16 output tile.
        c = fx.get_iter(fx.rocdl.make_buffer_tensor(C))
        base = ((lane // 16) * 4 * 32 + lane % 16) * 4
        for n in fx.range_constexpr(2):
            for m in fx.range_constexpr(2):
                values = tiles[2 * n + m]
                for i in fx.range_constexpr(4):
                    offset = base + ((16 * m + i) * 32 + 16 * n) * 4
                    cdna4.BUFFER_STORE_DWORD(values[i], c, offset)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        layout = fx.make_layout((32, 32), (32, 1))
        A = fx.Tensor(fx.make_view(fx.get_iter(A), layout))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), layout))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), layout))
        tile_kernel(A, B, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


if __name__ == "__main__":
    kernels = compile_demo()
    if torch.cuda.is_available():
        run_demo(kernels)
    else:
        print("No device: compiled only.")
