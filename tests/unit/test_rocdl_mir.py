# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Explicit AMDGPU selection in ordinary kernels, compile-only."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl
from flydsl.compiler.backends import get_backend
from flydsl.compiler.backends.rocm import MACHINE_OP_LLVM_SWITCH
from flydsl.compiler.diagnostics import DSLCompileError

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not hasattr(rocdl, "fly_mir"), reason="requires the fly-machine-op LLVM extension"),
]


def test_module_options():
    backend = get_backend("rocm", arch="gfx1250")
    hints = {"llvm_options": {"enable-post-misched": False}}
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        module.operation.attributes["test.name"] = ir.StringAttr.get("rocdl.fly.mir")
        assert backend.llvm_options(module, str(module), compile_hints=hints) == hints["llvm_options"]
        with ir.InsertionPoint(module.body):
            fx.rocdl.mir("S_NOP", 1)
        assert backend.llvm_options(module, str(module), compile_hints=hints) == {
            "enable-post-misched": False,
            MACHINE_OP_LLVM_SWITCH: True,
        }
        assert MACHINE_OP_LLVM_SWITCH not in hints["llvm_options"]


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250", "gfx1250-strict"])
def test_wave_mask_and_encoding(monkeypatch, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.kernel
    def kernel(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.thread_idx.x
        x = src[tid]
        lt = fx.rocdl.mir("V_CMP_LT_I32_e32", x, tid, type=fx.Boolean)
        y = fx.rocdl.mir("V_CNDMASK_B32_e32", x, tid, vcc=lt, type=fx.Int32)
        dst[tid] = fx.rocdl.mir("V_ADD_U32_e64", y, tid, type=fx.Int32, keep=True)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        kernel(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    ptr = flyc.from_c_void_p(fx.Int32, 0)
    compiled = flyc.compile(launch, ptr, ptr, compile_only=True)
    (binary,) = compiled.binaries().values()
    assert binary.startswith(b"\x7fELF")


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1250-strict"])
def test_block_scale_feature(monkeypatch, arch):
    # The two processors share an encoding family but differ in block16-cvt-scale-insts.
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.delenv("FLYDSL_COMPILE_LLVM_DIR", raising=False)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.kernel
    def kernel(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.thread_idx.x
        packed = (src + tid * 2).load(fx.Vector.make_type(2, fx.Int32))
        values = fx.rocdl.mir("V_CVT_SCALE_PK8_F16_FP8_e64", packed, tid, 0, type=fx.Vector[fx.Float16, 8])
        (dst + tid * 8).store(values)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        kernel(src, dst).launch(grid=(1, 1, 1), block=(32, 1, 1))

    args = flyc.from_c_void_p(fx.Int32, 0), flyc.from_c_void_p(fx.Float16, 0)
    if arch == "gfx1250-strict":
        with pytest.raises(DSLCompileError, match="V_CVT_SCALE_PK8_F16_FP8_e64.*not available on gfx1250-strict"):
            flyc.compile(launch, *args, compile_only=True)
    else:
        flyc.compile(launch, *args, compile_only=True)
