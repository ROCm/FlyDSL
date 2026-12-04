# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A kernel that places values in AGPRs keeps those AGPRs at two or more waves per EU.

At two or more waves per EU the ROCm backend sets ``amdgpu-agpr-alloc`` so that
LLVM does not reserve half of the vector registers for AGPRs. With 0, an AGPR
placement had no register left: "no registers from class available to allocate"
(#1569). These compile for gfx950 without a device, with 512-thread workgroups.
"""

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.experimental.register_allocation as reg
import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _final_isa(monkeypatch, tmp_path, launch, *args):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    flyc.compile(launch, *args, compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    return path.read_text()


def test_placed_value_keeps_its_agprs(monkeypatch, tmp_path):
    @flyc.kernel
    def placed_value(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.thread_idx.x
        a = fx.Vector((src + tid * 8).load(fx.Vector.make_type(8, fx.BFloat16)), (8,), fx.BFloat16)
        acc = reg.register_value(fx.full(4, 0.0, fx.Float32), reg.rocdl.AGPR32, start_idx=0)
        acc = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, a, acc]))
        acc = reg.register_value(acc, reg.rocdl.AGPR32, start_idx=0)
        (dst + tid * 4).store(acc)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        placed_value(src, dst).launch(grid=(1, 1, 1), block=(512, 1, 1))

    text = _final_isa(
        monkeypatch, tmp_path, launch, flyc.from_c_void_p(fx.BFloat16, 0), flyc.from_c_void_p(fx.Float32, 0)
    )
    assert ".agpr_count:     4" in text
    assert "v_mfma_f32_16x16x32_bf16 a[0:3]" in text


def test_placed_fragments_keep_their_agprs(monkeypatch, tmp_path):
    @flyc.kernel
    def placed_fragments(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        A = fx.slice(fx.zipped_divide(fx.rocdl.make_buffer_tensor(A), (32, 4)), (None, 0))
        B = fx.slice(fx.zipped_divide(fx.rocdl.make_buffer_tensor(B), (32, 4)), (None, 0))
        C = fx.slice(fx.zipped_divide(fx.rocdl.make_buffer_tensor(C), (32, 32)), (None, 0))
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((2, 2, 1), (1, 2, 0)))
        thr_mma = tiled_mma.thr_slice(tid)
        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        frag_A = thr_mma.make_fragment_A(A)
        frag_B = thr_mma.make_fragment_B(B)
        frag_C = thr_mma.make_fragment_C(C)
        reg.register_place(frag_A, reg.rocdl.AGPR32, start_idx=0)
        reg.register_place(frag_B, reg.rocdl.AGPR32, start_idx=4)
        fx.copy(copy_atom, fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid).partition_S(A), frag_A, pred=None)
        fx.copy(copy_atom, fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid).partition_S(B), frag_B, pred=None)
        frag_C.fill(0)
        fx.gemm(mma_atom, frag_C, frag_A, frag_B, frag_C)
        thr_copy_C = fx.make_tiled_copy_C(copy_atom, tiled_mma).get_slice(tid)
        fx.copy(copy_atom, thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C), pred=None)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        placed_fragments(A, B, C).launch(grid=(1, 1, 1), block=(512, 1, 1))

    A, B, C = torch.zeros(32, 4), torch.zeros(32, 4), torch.zeros(32, 32)
    text = _final_isa(monkeypatch, tmp_path, launch, A, B, C)
    assert "buffer_load_dword a0," in text and "buffer_load_dword a4," in text
    assert ", a0, a4, " in text
