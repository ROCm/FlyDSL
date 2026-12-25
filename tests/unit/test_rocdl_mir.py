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
from flydsl.expr.rocdl import mir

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
            assert mir.s_nop(1) is None
        assert backend.llvm_options(module, str(module), compile_hints=hints) == {
            "enable-post-misched": False,
            MACHINE_OP_LLVM_SWITCH: True,
        }
        assert MACHINE_OP_LLVM_SWITCH not in hints["llvm_options"]


def test_result_defaults():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            with pytest.raises(AttributeError, match="v_cmp_ltt_i32"):
                mir.v_cmp_ltt_i32(1, 2)
            with pytest.raises(TypeError, match="type="):
                mir.v_swap_b32(1, 2)
            value, carry = mir.v_add_co_u32_e64(1, 2)
            assert isinstance(value, fx.Int32) and isinstance(carry, fx.Boolean)
            assert isinstance(mir.s_cmp_eq_u32(1, 2), fx.Boolean)
            assert isinstance(mir.v_add_f32_e64(1.0, 2.0), fx.Float32)
            assert isinstance(mir.v_add_u32_e64(1, 2, type=fx.Uint32), fx.Uint32)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250", "gfx1250-strict"])
def test_wave_mask_and_encoding(monkeypatch, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.kernel
    def kernel(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.thread_idx.x
        x = src[tid]
        lt = mir.v_cmp_lt_i32(x, tid)
        y = mir.v_cndmask_b32(x, tid, vcc=lt)
        dst[tid] = mir.v_add_u32_e64(y, tid, keep=True)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        kernel(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    ptr = flyc.from_c_void_p(fx.Int32, 0)
    compiled = flyc.compile(launch, ptr, ptr, compile_only=True)
    (binary,) = compiled.binaries().values()
    assert binary.startswith(b"\x7fELF")


@pytest.mark.parametrize(
    "arch,available",
    [("gfx942", False), ("gfx950", True), ("gfx1250", True), ("gfx1250-strict", False)],
)
def test_target_features(monkeypatch, arch, available):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.delenv("FLYDSL_COMPILE_LLVM_DIR", raising=False)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    cdna = arch in ("gfx942", "gfx950")

    @flyc.kernel
    def kernel(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.thread_idx.x
        if fx.const_expr(cdna):
            dst[tid] = mir.v_prng_b32(src[tid])
        else:
            packed = (src + tid * 2).load(fx.Vector.make_type(2, fx.Int32))
            values = mir.v_cvt_scale_pk8_f16_fp8_e64(packed, tid, 0)
            (dst + tid * 8).store(values)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        kernel(src, dst).launch(grid=(1, 1, 1), block=(32, 1, 1))

    args = flyc.from_c_void_p(fx.Int32, 0), flyc.from_c_void_p(fx.Int32 if cdna else fx.Float16, 0)
    if not available:
        opcode = "V_PRNG_B32_e32" if cdna else "V_CVT_SCALE_PK8_F16_FP8_e64"
        with pytest.raises(DSLCompileError, match=f"{opcode}.*not available on {arch}"):
            flyc.compile(launch, *args, compile_only=True)
    else:
        flyc.compile(launch, *args, compile_only=True)
