# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.raw_ptr_buffer_load_lds`` preserves constant ``aux`` and rejects runtime values."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _emit_lds_load_op(aux):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
            lds_ptr = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
            fx.rocdl.raw_ptr_buffer_load_lds(rsrc, lds_ptr, 16, 0, 0, 0, aux)
        module.operation.verify()
        ops = [op for op in module.body.operations if op.operation.name == "rocdl.raw.ptr.buffer.load.lds"]
        assert len(ops) == 1
        return ops[0]


def test_raw_ptr_buffer_load_lds_aux_mlir(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")

    op_typed = _emit_lds_load_op(fx.Int32(17))
    assert ir.IntegerAttr(op_typed.attributes["aux"]).value == 17

    op_zero = _emit_lds_load_op(fx.Int32(0))
    assert ir.IntegerAttr(op_zero.attributes["aux"]).value == 0

    op_int = _emit_lds_load_op(17)
    assert ir.IntegerAttr(op_int.attributes["aux"]).value == 17

    op_none = _emit_lds_load_op(None)
    assert ir.IntegerAttr(op_none.attributes["aux"]).value == 0

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
            lds_ptr = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
            attr = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 1)
            fx.rocdl.raw_ptr_buffer_load_lds(rsrc, lds_ptr, 16, 0, 0, 0, attr)
        module.operation.verify()
        ops = [op for op in module.body.operations if op.operation.name == "rocdl.raw.ptr.buffer.load.lds"]
        assert len(ops) == 1
        assert ir.IntegerAttr(ops[0].attributes["aux"]).value == 1


def test_raw_ptr_buffer_load_lds_aux_gfx950_isa(monkeypatch, tmp_path):
    @fx.struct
    class SharedBuf:
        buf: fx.Array[fx.Int8, 1024, 16]

    @flyc.kernel
    def dma_sc01(src: fx.Pointer, dst: fx.Pointer):
        lds = fx.SharedAllocator().allocate(SharedBuf).peek()
        rsrc = fx.rocdl.cdna4.make_buffer_rsrc(src, max_size=False, num_records_bytes=1024)
        lds_ptr = lds.buf.ptr.llvm_ptr
        voff = fx.Int32(fx.thread_idx.x) * fx.Int32(16)
        fx.rocdl.raw_ptr_buffer_load_lds(rsrc, lds_ptr, fx.Int32(16), voff, fx.Int32(0), fx.Int32(0), fx.Int32(17))
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.rocdl.s_barrier()
        val = (lds.buf.ptr + fx.thread_idx.x).load()
        (dst + fx.thread_idx.x).store(val)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        dma_sc01(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    flyc.compile(launch, flyc.from_c_void_p(fx.Int8, 0), flyc.from_c_void_p(fx.Int8, 0), compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    text = path.read_text()
    dma_lines = [
        line.split(";")[0].strip() for line in text.splitlines() if "buffer_load_dwordx4" in line and "lds" in line
    ]
    assert dma_lines, f"expected buffer_load_dwordx4 ... lds in ISA:\n{text}"
    assert any("sc0" in line and "sc1" in line for line in dma_lines), dma_lines


def test_raw_ptr_buffer_load_lds_rejects_runtime_and_non_int_aux(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
            lds_ptr = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
            runtime_i32 = llvm.mlir_undef(ir.IntegerType.get_signless(32))

            for bad_aux in (
                fx.Int32(runtime_i32),
                runtime_i32,
                fx.Float32(1.0),
                fx.Boolean(True),
                True,
                "sc0",
            ):
                with pytest.raises(TypeError, match="aux"):
                    fx.rocdl.raw_ptr_buffer_load_lds(rsrc, lds_ptr, 16, 0, 0, 0, bad_aux)

    @fx.struct
    class SharedBuf:
        buf: fx.Array[fx.Int8, 1024, 16]

    @flyc.kernel
    def bad_runtime_aux(src: fx.Pointer):
        lds = fx.SharedAllocator().allocate(SharedBuf).peek()
        rsrc = fx.rocdl.cdna4.make_buffer_rsrc(src, max_size=False, num_records_bytes=1024)
        runtime_aux = fx.Int32(fx.thread_idx.x)
        fx.rocdl.raw_ptr_buffer_load_lds(
            rsrc, lds.buf.ptr.llvm_ptr, fx.Int32(16), fx.Int32(0), fx.Int32(0), fx.Int32(0), runtime_aux
        )

    @flyc.jit
    def launch(src: fx.Pointer):
        bad_runtime_aux(src).launch(grid=(1, 1, 1), block=(64, 1, 1))

    with pytest.raises(TypeError, match="aux"):
        flyc.compile(launch, flyc.from_c_void_p(fx.Int8, 0), compile_only=True)
