# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Disable automatic s_nop or s_waitcnt insertion on CDNA. Compile only."""

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, cdna3, cdna4
from flydsl.runtime.device import get_rocm_arch


@flyc.kernel
def manual_nop(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
    cdna = cdna4 if get_rocm_arch().startswith("gfx950") else cdna3
    lane = fx.Int32(fx.thread_idx.x)
    a = fx.get_iter(fx.rocdl.make_buffer_tensor(A))
    b = fx.get_iter(fx.rocdl.make_buffer_tensor(B))
    c = fx.get_iter(fx.rocdl.make_buffer_tensor(C))
    acc = fx.full(4, 0.0, fx.Float32)

    with ScheduleRegion(force=True, disable_insert="s_nop"):
        av = cdna.BUFFER_LOAD_DWORDX2(a, lane * 8, dtype=fx.Vector[fx.Float16, 4])
        fx.rocdl.s_nop(1)  # Keep this explicit NOP between the two loads.
        bv = cdna.BUFFER_LOAD_DWORDX2(b, lane * 8, dtype=fx.Vector[fx.Float16, 4])
        out = cdna.V_MFMA_F32_16X16X16_F16(av, bv, acc)

    # Keep the store outside so LLVM can insert the required MFMA delay.
    cdna.BUFFER_STORE_DWORDX4(out, c, lane * 16)


@flyc.kernel
def manual_wait(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
    cdna = cdna4 if get_rocm_arch().startswith("gfx950") else cdna3
    lane = fx.Int32(fx.thread_idx.x)
    a = fx.get_iter(fx.rocdl.make_buffer_tensor(A))
    b = fx.get_iter(fx.rocdl.make_buffer_tensor(B))
    c = fx.get_iter(fx.rocdl.make_buffer_tensor(C))
    acc = fx.full(4, 0.0, fx.Float32)

    with ScheduleRegion(force=True, disable_insert="s_waitcnt"):
        av = cdna.BUFFER_LOAD_DWORDX2(a, lane * 8, dtype=fx.Vector[fx.Float16, 4])
        bv = cdna.BUFFER_LOAD_DWORDX2(b, lane * 8, dtype=fx.Vector[fx.Float16, 4])
        fx.rocdl.s_waitcnt(vmcnt=0)  # Wait for both loads before MFMA.
        out = cdna.V_MFMA_F32_16X16X16_F16(av, bv, acc)

    cdna.BUFFER_STORE_DWORDX4(out, c, lane * 16)


@flyc.jit
def launch(a: fx.Tensor, b: fx.Tensor, c: fx.Tensor):
    manual_nop(a, b, c).launch(grid=(1, 1, 1), block=(64, 1, 1))
    manual_wait(a, b, c).launch(grid=(1, 1, 1), block=(64, 1, 1))


if __name__ == "__main__":
    arch = get_rocm_arch().split(":")[0]
    if arch not in ("gfx942", "gfx950"):
        raise ValueError(f"Expected gfx942 or gfx950, got {arch}")

    a = torch.zeros(256, dtype=torch.float16)
    b = torch.zeros_like(a)
    c = torch.zeros(256, dtype=torch.float32)
    # Request debug padding to make the s_nop case visible in the ISA.
    flyc.compile[{"llvm_options": {"amdgpu-snop-padding": 1}}](launch, a, b, c, compile_only=True)
    print(f"Compiled for {arch}. Inspect the instructions from the first buffer load through MFMA.")
