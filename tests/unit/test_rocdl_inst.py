# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

from concurrent.futures import ThreadPoolExecutor

import pytest

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, cdna3, cdna4

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


@pytest.fixture(autouse=True)
def instruction_module(monkeypatch):
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            yield module
        module.operation.verify()


@pytest.mark.parametrize(
    "load, unsigned, signed",
    [(cdna3.BUFFER_LOAD_UBYTE, fx.Uint8, fx.Int8), (cdna4.BUFFER_LOAD_USHORT, fx.Uint16, fx.Int16)],
)
def test_unsigned_buffer_load(load, unsigned, signed):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    value = load(rsrc, 0)
    assert isinstance(value, unsigned)
    assert fx.Int32(value).ir_value().owner.name == "arith.extui"
    assert isinstance(load(rsrc, 0, dtype=signed), signed)


def test_scalar_mfma_fragments():
    x = fx.make_rmem_tensor(1, fx.Float32)
    acc = fx.make_rmem_tensor(4, fx.Float32)
    mfma = cdna3.V_MFMA_F32_16X16X4_F32
    assert mfma(x, x, acc, out=acc) is None
    with pytest.raises(TypeError, match="expected f32"):
        mfma(fx.make_rmem_tensor(1, fx.Int32), x, acc)


def test_signed_mfma_vectors():
    mfma = cdna3.V_MFMA_I32_16X16X32_I8
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    packed = cdna3.BUFFER_LOAD_DWORDX2(rsrc, 0, dtype=fx.Vector[fx.Uint8, 8])
    signed = packed.to(fx.Int8)
    acc = fx.full(4, 0, fx.Int32)

    with pytest.raises(TypeError, match="operand 'b'.*Uint8"):
        mfma(signed, packed, acc)
    with pytest.raises(TypeError, match="operand 'c'.*Uint32"):
        mfma(signed, signed, acc.to(fx.Uint32))
    with pytest.raises(TypeError, match="operand 'a': expected vector<8xf8E4M3FNUZ>"):
        cdna3.V_MFMA_F32_16X16X32_FP8_FP8(packed, packed, acc.to(fx.Float32))
    assert mfma(signed, signed, acc).dtype is fx.Int32


def test_mfma_atom_formats():
    assert cdna3.V_MFMA_F32_16X16X32_FP8_BF8.mma_op == fx.rocdl.cdna3.MFMA(
        16, 16, 32, fx.Float8E4M3FNUZ, fx.Float8E5M2FNUZ, fx.Float32
    )
    assert cdna4.V_MFMA_F32_16X16X32_FP8_BF8.mma_op == fx.rocdl.cdna4.MFMA(
        16, 16, 32, fx.Float8E4M3FN, fx.Float8E5M2, fx.Float32
    )


@pytest.mark.parametrize("mn, k", [(16, 64), (32, 32)])
def test_cdna4_i8_mfma_layouts(mn, k):
    inst = getattr(cdna4, f"V_MFMA_I32_{mn}X{mn}X{k}_I8")
    atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA(mn, mn, k, fx.Int8, fx.Int32))
    assert inst.layout_A_tv.type == atom.layout_A_tv.type
    assert inst.layout_B_tv.type == atom.layout_B_tv.type
    assert inst.layout_C_tv.type == atom.layout_C_tv.type


@pytest.mark.parametrize("arch, dtype", [(cdna3, fx.Float8E4M3FNUZ), (cdna4, fx.Float8E4M3FN)])
def test_fp8_buffer_round_trip(arch, dtype):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    value = arch.BUFFER_LOAD_UBYTE(rsrc, 0, dtype=dtype)
    assert isinstance(value, dtype)
    assert value.ir_value().owner.name == "arith.bitcast"
    arch.BUFFER_STORE_BYTE(value, rsrc, 4)


def test_packed_fp8_scalar_buffer_load(instruction_module):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    dtype = fx.Vector[fx.Float8E4M3FNUZ, 4]
    packed = cdna3.S_BUFFER_LOAD_DWORD(rsrc, 0, dtype=dtype)
    assert isinstance(packed, dtype)
    # A direct round trip would fold the casts and hide FP8 types left in LLVM IR.
    cdna3.BUFFER_STORE_DWORD(packed.shuffle(packed, [3, 2, 1, 0]), rsrc, 4)

    PassManager.parse("builtin.module(convert-vector-to-llvm,convert-arith-to-llvm,reconcile-unrealized-casts)").run(
        instruction_module.operation
    )
    assert "f8E4M3FNUZ" not in str(instruction_module)


def test_scalar_buffer_load_width():
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    with pytest.raises(TypeError, match="dtype must be 32 bits"):
        cdna3.S_BUFFER_LOAD_DWORD(rsrc, 0, dtype=fx.Float16)


def _lower_buffer_offsets(module):
    PassManager.parse(
        "builtin.module(fly-canonicalize,fly-layout-lowering,canonicalize,convert-fly-to-rocdl,canonicalize)"
    ).run(module.operation)


def _offsets(module, inst, start):
    return [
        [ir.IntegerAttr(v.owner.attributes["value"]).value for v in list(op.operands)[start:]]
        for op in module.body.operations
        if op.operation.name == inst.op
    ]


def test_buffer_pointer_offsets(instruction_module, monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    base = fx.inttoptr(ir.Type.parse("!fly.ptr<f32, global>"), fx.Int64(4096))
    ptr = fx.rocdl.make_buffer_ptr(base) + 16
    lds = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
    value = cdna3.BUFFER_LOAD_DWORD(ptr, 4, 12)
    cdna3.BUFFER_STORE_DWORD(value, ptr, 8, 12)
    cdna3.BUFFER_ATOMIC_SMAX(1, ptr, 12, 16)
    scalar = cdna3.S_BUFFER_LOAD_DWORD(ptr, 16)
    cdna3.BUFFER_STORE_DWORD(scalar, ptr, 20)
    cdna3.BUFFER_LOAD_DWORD_LDS(ptr, lds, 24, 28, offset=32)

    _lower_buffer_offsets(instruction_module)

    # Sixteen f32 elements contribute 64 bytes to the checked offset alone.
    assert _offsets(instruction_module, cdna3.BUFFER_LOAD_DWORD, 1) == [[68, 12]]
    assert _offsets(instruction_module, cdna3.BUFFER_STORE_DWORD, 2) == [[72, 12], [84, 0]]
    assert _offsets(instruction_module, cdna3.BUFFER_ATOMIC_SMAX, 2) == [[76, 16]]
    assert _offsets(instruction_module, cdna3.S_BUFFER_LOAD_DWORD, 1) == [[80]]
    assert _offsets(instruction_module, cdna3.BUFFER_LOAD_DWORD_LDS, 3) == [[88, 28, 32]]


def test_large_buffer_displacement_survives_recast(instruction_module, monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    base = fx.inttoptr(ir.Type.parse("!fly.ptr<i4, global, align<4>>"), fx.Int64(4096))
    ptr = fx.rocdl.make_buffer_ptr(base) + (1 << 30)
    cdna3.BUFFER_STORE_DWORD(1, ptr, 0)
    cdna3.BUFFER_STORE_DWORD(2, fx.recast_iter(fx.Int32, ptr), 4)

    _lower_buffer_offsets(instruction_module)
    assert _offsets(instruction_module, cdna3.BUFFER_STORE_DWORD, 2) == [[1 << 29, 0], [(1 << 29) + 4, 0]]


def test_scalar_buffer_load_from_slice(instruction_module, monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    base = fx.inttoptr(ir.Type.parse("!fly.ptr<f16, global>"), fx.Int64(4096))
    tensor = fx.rocdl.make_buffer_tensor(fx.make_view(base, fx.make_layout((8, 4), (1, 8))))
    ptr = tensor[None, 1].iter + 2
    values = cdna3.S_BUFFER_LOAD_DWORDX2(ptr, 12, dtype=fx.Vector[fx.Float16, 4])
    assert values.dtype is fx.Float16
    cdna3.BUFFER_STORE_DWORDX2(values, fx.rocdl.get_buffer_rsrc(ptr), 8)

    _lower_buffer_offsets(instruction_module)
    # Ten f16 elements in the pointer and twelve bytes in the load.
    assert _offsets(instruction_module, cdna3.S_BUFFER_LOAD_DWORDX2, 1) == [[32]]
    assert _offsets(instruction_module, cdna3.BUFFER_STORE_DWORDX2, 2) == [[8, 0]]


@pytest.mark.parametrize("arch", [cdna3, cdna4])
def test_lds_dma_offsets(arch):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    ptr = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<1>"))
    lds = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
    for inst, args, low in [
        (arch.BUFFER_LOAD_DWORD_LDS, (rsrc, lds, 0), 0),
        (arch.GLOBAL_LOAD_LDS_DWORD, (ptr, lds), -4096),
    ]:
        inst(*args, offset=low)
        inst(*args, offset=fx.Int32(4095))
        for offset in (low - 1, 4096, ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 4096)):
            with pytest.raises(ValueError, match="offset"):
                inst(*args, offset=offset)


def test_schedule_region_concurrent_traces(instruction_module):
    region = ScheduleRegion(mode="group")

    def trace():
        with ir.Context(), ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body), region:
                rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
                cdna3.BUFFER_LOAD_DWORD(rsrc, 0)
            assert module.operation.verify()
            return str(module)

    with ThreadPoolExecutor(max_workers=1) as pool, region:
        assert "rocdl.sched.group.barrier" in pool.submit(trace).result()
        with pytest.raises(RuntimeError, match="do not nest"), ScheduleRegion():
            pass
    assert "rocdl.sched.group.barrier" not in str(instruction_module)


def test_schedule_region_auto(instruction_module):
    with ScheduleRegion():
        rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
        cdna3.BUFFER_LOAD_DWORD(rsrc, 0)
        with pytest.raises(RuntimeError, match="do not nest"), ScheduleRegion(mode="group"):
            pass
    text = str(instruction_module)
    assert "rocdl.sched" not in text and "rocdl.fly.region" not in text
    with pytest.raises(ValueError, match="mode"):
        ScheduleRegion(mode="invalid")


def test_schedule_region_overrides(monkeypatch, instruction_module):
    hot = ScheduleRegion(name="hot")
    with pytest.raises(ValueError, match="name"):
        ScheduleRegion(name="*")
    monkeypatch.setenv("FLYDSL_REGION_MODE", "hot=group,*=auto")
    with CompilationContext.create():
        with hot:
            pass
        assert str(instruction_module).count("rocdl.sched.barrier") == 2
        monkeypatch.delenv("FLYDSL_REGION_MODE")
        with ScheduleRegion(name="tail", mode="manual"):
            pass
    with CompilationContext.create(), hot:
        pass
    assert str(instruction_module).count("rocdl.sched.barrier") == 2
    monkeypatch.setenv("FLYDSL_REGION_MODE", "hot=typo")
    with pytest.raises(ValueError, match="FLYDSL_REGION_MODE"), hot:
        pass


def test_schedule_region_checks_only_enclosed_barriers():
    region = ScheduleRegion(mode="group")
    following = fx.rocdl.sched_barrier(0)
    with ir.InsertionPoint(following), region:
        fx.rocdl.cdna3.s_waitcnt(vmcnt=0)
    with pytest.raises(RuntimeError, match="rocdl.sched.barrier"), region:
        fx.rocdl.sched_barrier(0)


def test_schedule_region_exception_cleanup(instruction_module):
    with pytest.raises(ValueError, match="trace failed"), ScheduleRegion(mode="group", priority=2):
        raise ValueError("trace failed")
    assert str(instruction_module).count("rocdl.sched.barrier") == 2
    assert "rocdl.s.setprio 0" in str(instruction_module)
    with ScheduleRegion():
        pass
