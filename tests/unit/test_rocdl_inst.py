# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from inspect import signature
from itertools import pairwise
from threading import Event

import pytest

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir._mlir_libs._mlir import globals as _mlir_globals
from flydsl._mlir.dialects import _rocdl_ops_gen, cf, llvm, rocdl, scf
from flydsl._mlir.passmanager import PassManager
from flydsl.expr.rocdl.experimental.inst import Literal, ScheduleMode, ScheduleRegion, cdna3, cdna4
from flydsl.expr.rocdl.experimental.inst._core import REQUIRED, Arg, Imm, Instruction, Ptr
from flydsl.expr.rocdl.experimental.inst._machine import Machine
from flydsl.expr.rocdl.experimental.inst.cdna3 import Mod

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


@pytest.fixture(autouse=True)
def instruction_module():
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            yield module
        module.operation.verify()


def _binding(op):
    return op.opcode.value if isinstance(op, rocdl.FlyMachineInstSEOp) else op.intrin.value


def _mir_marked_ops(block):
    return [
        op.operation.name
        for op, next_op in pairwise(block.operations)
        if isinstance(next_op, llvm.CallIntrinsicOp) and next_op.intrin.value == "llvm.amdgcn.sched.mir"
    ]


@pytest.mark.parametrize("arch", [cdna3, cdna4])
def test_architecture_exports(arch):
    instructions = {name for name, op in vars(arch).items() if isinstance(op, Instruction)}
    assert set(arch.__all__) == set(dir(arch)) == instructions
    assert {"INSTRUCTIONS", "CATALOG", "PROVISIONAL", "ScheduleMode", "ScheduleRegion"}.isdisjoint(vars(arch))


@pytest.mark.parametrize("arch", [cdna3, cdna4])
def test_force_emits_instruction_bindings(arch, instruction_module):
    expected = []
    with ScheduleRegion(mode=ScheduleMode.Manual):
        for op in arch._instructions.values():
            args = {}
            for a in op.args:
                if a.default is not REQUIRED:
                    continue
                ty = a.type[0] if isinstance(a.type, tuple) else a.type
                args[a.name] = args[a.like] if a.like else llvm.mlir_undef(ty.ir_type)
            for imm in op.imms:
                if imm.default is REQUIRED and imm.fixed is None:
                    args[imm.name] = 0
            op(**args)
            expected.append(op.form.native_intrinsic or op.form.mir)
    actual = []
    for op in instruction_module.body.operations:
        if isinstance(op, rocdl.FlyMachineInstSEOp):
            assert op.keep
            actual.append(op.opcode.value)
        elif isinstance(op, llvm.CallIntrinsicOp) and op.intrin.value not in (
            "llvm.amdgcn.sched.mir",
            "llvm.amdgcn.inst.site",
        ):
            actual.append(op.intrin.value)
    assert actual == expected


@pytest.mark.parametrize("load", [cdna3.S_LOAD_DWORD, cdna4.S_LOAD_DWORDX2])
def test_scalar_load_selects_offset_encoding(load):
    base = llvm.mlir_undef(Ptr.CONSTANT.ir_type)
    offset = fx.Int32(llvm.mlir_undef(fx.Int32.ir_type))
    slot = fx.make_rmem_tensor(1, fx.Int32)
    with ScheduleRegion(mode=ScheduleMode.Manual) as region:
        load(base, soffset=fx.Int32(16))
        load(base, soffset=offset)
        load(base, soffset=slot)
    assert [r.operation for r in region.requests] == [load.__name__] * 3
    assert [r.binding.rsplit(".", 1)[1] for r in region.requests] == ["imm", "sgpr", "sgpr"]
    with pytest.raises(ValueError, match="soffset"):
        load(base, soffset=1 << 20)


def test_native_dma_and_marker_trace():
    base = llvm.mlir_undef(Ptr.GLOBAL.ir_type)
    lds = llvm.mlir_undef(Ptr.LDS.ir_type)
    with ScheduleRegion(mode=ScheduleMode.Manual) as region:
        cdna4.GLOBAL_LOAD_LDS_DWORDX4(base, lds, offset=16)
        cdna4.ASYNCMARK()
        cdna4.WAIT_ASYNCMARK()
    transfer, mark, wait = region.requests
    assert transfer.binding == "llvm.amdgcn.inst.global.load.async.lds" and transfer.site == 1
    assert mark.binding == "llvm.amdgcn.asyncmark" and mark.site is None
    assert wait.binding == "llvm.amdgcn.wait.asyncmark" and wait.site is None
    assert not cdna4._catalog["GLOBAL_LOAD_LDS_DWORDX4"].selects_encoding
    assert not cdna4._catalog["ASYNCMARK"].preserves_instances


def test_scalar_tensor_chain(instruction_module):
    data = fx.make_rmem_tensor((2, 2), fx.Float32)
    x = data.ref(1, 0)
    offset = fx.make_rmem_tensor(1, fx.Int32)
    src = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    assert cdna3.BUFFER_LOAD_DWORD(src, offset, out=x) is None
    with ScheduleRegion(mode=ScheduleMode.Manual):
        assert cdna3.V_FMA_F32(x, 2.0, x, out=x) is None
        assert cdna3.V_ADD_F32_e32(1.0, x, out=x) is None
    assert cdna3.BUFFER_STORE_DWORD(x, src, offset) is None
    assert "vector<1x" not in str(instruction_module)
    stores = [op for op in instruction_module.body.operations if op.operation.name == "fly.memref.store"]
    assert [op.operands[1] for op in stores] == [x, x, x]


def test_input_typed_result_with_scalar_view():
    x = fx.make_rmem_tensor(4, fx.Float32).ref(2)
    assert isinstance(cdna4.V_READFIRSTLANE_B32(x[0]), fx.Float32)
    assert isinstance(cdna4.V_READFIRSTLANE_B32(x)[0], fx.Float32)
    assert cdna4.V_READFIRSTLANE_B32(x, out=x) is None
    ptr = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
    assert cdna4.DS_CMPST_RTN_B32(x, x, ptr, out=x) is None


def test_input_typed_vector_result():
    pair = ir.Value(llvm.mlir_undef(fx.Float16x2.ir_type))
    assert isinstance(cdna3.DS_BPERMUTE_B32(0, pair), fx.Float16x2)
    shape = fx.VectorAlias(fx.Uint8, (2, 2))
    lanes = shape(llvm.mlir_undef(shape.ir_type))
    result = cdna4.V_READFIRSTLANE_B32(lanes)
    assert result.dtype is fx.Uint8 and result.shape == (2, 2)


def test_tensor_operand_contracts():
    x = fx.make_rmem_tensor(1, fx.Float32)
    src = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    with pytest.raises(TypeError, match="dtype or out"):
        cdna3.BUFFER_LOAD_DWORD(src, 0, dtype=fx.Float32, out=x)
    with pytest.raises(TypeError, match="out must hold f32"):
        cdna3.V_ADD_F32(x, 1.0, out=fx.make_rmem_tensor(1, fx.Int32))
    with pytest.raises(TypeError, match="expected !llvm.ptr"):
        cdna3.GLOBAL_LOAD_DWORD(x)
    with pytest.raises(TypeError, match="Python int/bool"):
        cdna3.S_NOP(x)


@pytest.mark.parametrize("force", [False, True])
def test_check_modified_tensor_before_reads(instruction_module, force):
    ptr = fx.inttoptr(fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Global, 4), fx.Int64(0))
    x = fx.make_view(ptr, fx.make_layout(4, 1)).ref(1)
    reg = fx.make_rmem_tensor(1, fx.Float32)
    before = str(instruction_module)
    with pytest.raises(TypeError, match="V_ADD_F32.*operand 'vsrc1'.*register.*global"):
        cdna3.V_ADD_F32(reg, Mod.ABS(x), force=force)
    with pytest.raises(TypeError, match="V_ADD_F32.*out.*register.*global"):
        cdna3.V_ADD_F32(reg, reg, out=x, force=force)
    assert str(instruction_module) == before


@pytest.mark.parametrize("force", [False, True])
def test_memory_instructions_distinguish_pointers_and_registers(instruction_module, force):
    ptr = fx.inttoptr(fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, 16), fx.Int32(0))
    lds = fx.make_view(ptr, fx.make_layout(4, 1))
    reg = fx.make_rmem_tensor(4, fx.Float32)
    with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group):
        before = str(instruction_module)
        with pytest.raises(TypeError, match="DS_READ_B128.*out.*register.*shared"):
            cdna4.DS_READ_B128(ptr, out=lds)
        with pytest.raises(TypeError, match="DS_WRITE_B128.*data0.*register.*shared"):
            cdna4.DS_WRITE_B128(lds, ptr)
        assert str(instruction_module) == before
        assert cdna4.DS_READ_B128(ptr, out=reg) is None
        assert cdna4.DS_WRITE_B128(reg, ptr) is None


def test_addresses_in_register_views(instruction_module):
    words = fx.make_rmem_tensor(8, fx.Int32).view(fx.make_layout((4, 2), (1, 4)))
    address, resource = words.ref(0, 0), words.ref(None, 1)
    with ScheduleRegion(mode=ScheduleMode.Manual):
        data = cdna4.DS_READ_B32(address, offset=16)
        cdna4.BUFFER_STORE_DWORD(vdata=data, srsrc=resource, vaddr=address, offset=64)
        with pytest.raises(TypeError, match="128-bit integer register tensor"):
            cdna4.BUFFER_LOAD_DWORD(address, 0)
    text = str(instruction_module)
    assert "i32 to !llvm.ptr<3>" in text
    assert "i128 to !llvm.ptr<8>" in text


@pytest.mark.parametrize("force", [False, True])
def test_tensor_addresses_use_view_iterators(instruction_module, monkeypatch, force):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    gptr = fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16), fx.Int64(0))
    sptr = fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16), fx.Int32(0))
    x = fx.make_view(gptr, fx.make_layout(128, 1))
    buf = fx.rocdl.make_buffer_tensor(x)
    lds = fx.make_view(sptr, fx.make_layout(64, 1))
    src, dst = lds.ref(3), x.ref(7)
    block = instruction_module.body
    start = len(list(block.operations))
    with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group):
        cdna3.BUFFER_LOAD_DWORD_LDS(buf, lds, vaddr=0)
        cdna3.ASYNCMARK()
        cdna3.WAIT_ASYNCMARK()
        cdna3.GLOBAL_STORE_DWORD(cdna3.DS_READ_B32(src), dst)
    ops = list(block.operations)[start:]
    assert [op.operands[0] for op in ops if op.operation.name == "fly.get_iter"] == [buf, lds, src, dst]
    assert not any(op.operation.name.startswith("fly.memref.load") for op in ops)


@pytest.mark.parametrize("force", [False, True])
def test_tensor_address_mismatch_before_reads(instruction_module, monkeypatch, force):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    ptr = fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4), fx.Int64(0))
    x = fx.make_view(ptr, fx.make_layout(64, 1))
    buf = fx.rocdl.make_buffer_tensor(x)
    reg = fx.make_rmem_tensor(1, fx.Float32)
    coords = fx.make_view((0, 0), fx.make_identity_layout((2, 2)))
    with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group):
        before = str(instruction_module)
        with pytest.raises(TypeError, match="BUFFER_LOAD_DWORD_LDS.*lds_ptr.*shared.*register"):
            cdna4.BUFFER_LOAD_DWORD_LDS(buf, reg, 0)
        with pytest.raises(TypeError, match="BUFFER_LOAD_DWORD.*srsrc.*buffer_desc.*global"):
            cdna4.BUFFER_LOAD_DWORD(x, 0)
        with pytest.raises(TypeError, match="GLOBAL_STORE_DWORD.*addr.*global.*buffer_desc"):
            cdna4.GLOBAL_STORE_DWORD(reg, buf)
        with pytest.raises(TypeError, match="DS_READ_B32.*addr.*shared.*coord_tensor"):
            cdna4.DS_READ_B32(coords)
        assert str(instruction_module) == before


@pytest.mark.parametrize("force", [False, True])
def test_schedule_granularity(instruction_module, force):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group):
        cdna3.BUFFER_STORE_DWORD(cdna3.V_READFIRSTLANE_B32(cdna3.S_BUFFER_LOAD_DWORD(rsrc, 0)), rsrc, 4)
        cdna3.S_WAITCNT(vmcnt=0)
    text = str(instruction_module)
    _, body, _ = text.split("rocdl.sched.barrier none")
    assert "setprio" not in text
    assert text.count("rocdl.sched.group.barrier") == (0 if force else 1)
    assert text.count("rocdl.sched.barrier salu") == (0 if force else 2)
    if force:
        calls = [
            op
            for op in instruction_module.body.operations
            if isinstance(op, (rocdl.FlyMachineInstSEOp, llvm.CallIntrinsicOp))
        ]
        assert [_binding(op) for op in calls[::3]] == [
            cdna3.S_BUFFER_LOAD_DWORD.form.mir,
            cdna3.V_READFIRSTLANE_B32.form.mir,
            cdna3.BUFFER_STORE_DWORD.form.mir,
            cdna3.S_WAITCNT.mir_intrinsic,
        ]
        assert [op.intrin.value for op in calls[1::3]] == ["llvm.amdgcn.sched.mir"] * 4
        assert [op.intrin.value for op in calls[2::3]] == ["llvm.amdgcn.inst.site"] * 4
        assert calls[-3].operands[0].owner.attributes["value"].value == 3952
        wait = cdna3.S_WAITCNT.mir_intrinsic
    else:
        assert not _mir_marked_ops(instruction_module.body)
        wait = "rocdl.s.waitcnt 3952"
    assert wait in body


def test_waitcnt_defaults_and_split_counter(instruction_module):
    for force in (False, True):
        with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group):
            cdna3.S_WAITCNT()
            cdna3.S_WAITCNT(vmcnt=37, lgkmcnt=4, expcnt=2)
            with pytest.raises(ValueError, match="vmcnt"):
                cdna3.S_WAITCNT(vmcnt=64)

    ops = list(instruction_module.body.operations)
    normal = [op.bitfield.value for op in ops if op.operation.name == "rocdl.s.waitcnt"]
    forced = [
        op.operands[0].owner.attributes["value"].value
        for op in ops
        if isinstance(op, llvm.CallIntrinsicOp) and op.intrin.value == cdna3.S_WAITCNT.mir_intrinsic
    ]
    assert normal == forced == [0xCF7F, 0x8425]


@pytest.mark.parametrize("force", [False, True])
def test_schedule_mixed_arithmetic(instruction_module, force):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    lane = fx.Int32(llvm.mlir_undef(fx.Int32.ir_type))
    with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group):
        stride = fx.Int32(2) + 2
        offset = lane * stride
        x = cdna3.BUFFER_LOAD_DWORD(rsrc, offset, dtype=fx.Float32)
        scaled = (x + fx.Float32(lane ^ 3)) * 0.5
        y = cdna3.V_FMA_F32(scaled, x, 1.0)
        z = y - 1.0
        cdna3.BUFFER_STORE_DWORD(z, rsrc, offset + 4)
    assert stride.is_static()
    assert isinstance(offset, fx.Int32)
    assert all(isinstance(value, fx.Float32) for value in (x, scaled, y, z))
    fma = y.ir_value().owner
    if force:
        assert fma.name == "rocdl.fly.mir.se"
        assert fma.attributes["opcode"].value == "V_FMA_F32_e64"
        assert fma.operands[1] == scaled.ir_value()
    else:
        assert fma.name == "llvm.intr.fma"
        assert fma.operands[0] == scaled.ir_value()
    assert z.ir_value().owner.operands[0] == y.ir_value()
    assert "arith.sitofp" in str(instruction_module)
    assert _mir_marked_ops(instruction_module.body) == (["rocdl.fly.mir.se"] * 3 if force else [])


@pytest.mark.parametrize("force", [False, True])
def test_only_explicit_buffer_load_requests_scheduling(instruction_module, force):
    src = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    off = llvm.mlir_undef(fx.Int32.ir_type)
    with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group) as region:
        rocdl.RawPtrBufferLoadOp(fx.Int32.ir_type, src, off, off)
        cdna3.BUFFER_LOAD_DWORD(src, fx.Int32(off))
    if force:
        assert [r.operation for r in region.requests] == ["BUFFER_LOAD_DWORD"]
        assert _mir_marked_ops(instruction_module.body) == ["rocdl.fly.mir.se"]
    else:
        assert str(instruction_module).count("rocdl.sched.group.barrier vmem_read") == 1


def test_bound_fmac_fragment_and_scope(instruction_module):
    fmac = cdna4.V_FMAC_F32
    acc = fx.make_rmem_tensor(1, fx.Float32)
    x = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    with ScheduleRegion(mode=ScheduleMode.Manual):
        assert fmac(x, 2.0, acc, out=acc) is None
    assert 'rocdl.fly.mir.se "V_FMAC_F32_e32"' in str(instruction_module)
    assert fmac(x, 2.0, x).ir_value().owner.name == "llvm.intr.fma"


def test_schedule_mode_contract():
    assert list(signature(ScheduleRegion).parameters) == ["mode"]
    with pytest.raises(TypeError, match="mode"):
        ScheduleRegion()
    with pytest.raises(ValueError, match="ScheduleMode"):
        ScheduleRegion(mode="unknown")


@pytest.mark.parametrize("mode", list(ScheduleMode))
def test_switch_mode_without_changing_call(instruction_module, mode):
    slot = fx.make_rmem_tensor(1, fx.Float32)
    resource = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    region = ScheduleRegion(mode=mode.name.lower())
    assert region.mode is mode
    with region:
        assert cdna3.BUFFER_LOAD_DWORD(srsrc=resource, vaddr=0, aux="nt", out=slot) is None
        value = cdna3.V_ADD_F32(slot, vsrc1=1.0)
        assert cdna3.V_FMA_F32(src0=value, src1=0.5, src2=slot, out=slot) is None
    assert isinstance(value, fx.Float32)
    owner = value.ir_value().owner
    if mode is ScheduleMode.Manual:
        assert owner.attributes["opcode"].value == "V_ADD_F32_e32"
        assert _mir_marked_ops(instruction_module.body) == ["rocdl.fly.mir.se"] * 3
        assert cdna3.BUFFER_LOAD_DWORD.form.mir in str(instruction_module)
    else:
        text = str(instruction_module)
        assert "rocdl.raw.ptr.buffer.load" in text
        assert "llvm.amdgcn.inst.site" not in text
        assert ("rocdl.sched.group.barrier" in text) == (mode is ScheduleMode.Group)
        if mode is ScheduleMode.Auto:
            assert "rocdl.sched" not in text
            assert not _mir_marked_ops(instruction_module.body)
        assert owner.name == "arith.addf"


def test_force_selects_one_instruction_without_changing_the_schedule(instruction_module):
    x = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    op = cdna3.V_FMA_F32
    with pytest.raises(TypeError, match="force must be a bool"):
        op(x, x, x, force=x)
    value = op(x, x, x, clamp=1, force=True)
    assert value.ir_value().owner.attributes["opcode"].value == op.form.mir
    assert value.ir_value().owner.operands[6].owner.attributes["value"].value == 1
    assert "sched" not in str(instruction_module)
    assert "fly.region" not in str(instruction_module)
    with ScheduleRegion(mode="group"):
        product = cdna3.V_MUL_F32(value, x, force=True)
        assert product.ir_value().owner.attributes["opcode"].value == cdna3.V_MUL_F32.form.mir
        assert cdna3.V_ADD_F32(product, x).ir_value().owner.name == "arith.addf"
    assert "rocdl.sched.barrier salu" in str(instruction_module)
    assert not _mir_marked_ops(instruction_module.body)
    with ScheduleRegion(mode=ScheduleMode.Manual) as region:
        op(x, x, x, force=False)
    assert [r.binding for r in region.requests] == [op.mir_intrinsic]
    assert op.mir_intrinsic == "llvm.amdgcn.inst.v.fma.f32.e64"
    assert op(x, x, x).ir_value().owner.name == "llvm.intr.fma"


def test_machine_selection_requires_llvm_extensions(monkeypatch):
    monkeypatch.delattr(_rocdl_ops_gen, "FlyMachineInstSEOp", raising=False)
    x = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    assert cdna3.V_FMA_F32(x, x, x).ir_value().owner.name == "llvm.intr.fma"
    with pytest.raises(RuntimeError, match=r"fly-machine-op\.patch"):
        cdna3.V_FMA_F32(x, x, x, clamp=0)


def test_legacy_buffer_offset_and_explicit_immediate(instruction_module):
    rsrc = llvm.mlir_undef(Ptr.BUFFER.ir_type)
    byte_offset = llvm.mlir_undef(fx.Int32.ir_type)
    x = cdna3.BUFFER_LOAD_DWORD(rsrc=rsrc, offset=byte_offset)
    assert x.ir_value().owner.name == cdna3.BUFFER_LOAD_DWORD.op
    assert x.ir_value().owner.operands[1] == byte_offset
    y = cdna3.BUFFER_LOAD_DWORD(rsrc, byte_offset, offset=12)
    call = y.ir_value().owner
    assert call.attributes["opcode"].value == cdna3.BUFFER_LOAD_DWORD.form.mir
    assert call.operands[0] == byte_offset
    assert call.operands[3].owner.attributes["value"].value == 12


def test_force_only_fields_select_the_machine_form_for_one_call(instruction_module):
    fma = cdna3.V_FMA_F32
    assert "clamp" not in fma.signature(force=False).parameters
    assert "clamp" in fma.signature(force=True).parameters
    x = fx.make_rmem_tensor(1, fx.Float32)
    before = str(instruction_module)
    with pytest.raises(ValueError, match="V_FMA_F32.*clamp"):
        fma(x, x, x, clamp=2)
    assert str(instruction_module) == before
    with ScheduleRegion(mode=ScheduleMode.Group) as region:
        value = fma(Mod.ABS(x), 1.0, x, clamp=1)
        assert fma(value, 1.0, x).ir_value().owner.name == "llvm.intr.fma"
    assert not region.requests
    call = value.ir_value().owner
    assert call.attributes["opcode"].value == fma.form.mir
    assert [call.operands[i].owner.attributes["value"].value for i in (0, 2, 4, 6, 7)] == [2, 0, 0, 1, 0]


def test_explicit_default_only_forces_instructions_that_require_it():
    fma = cdna3.V_FMA_F32(1.0, 2.0, 3.0, clamp=0, force=False)
    assert fma.ir_value().owner.attributes["opcode"].value == cdna3.V_FMA_F32.form.mir
    dot = cdna3.V_DOT4_I32_I8(1, 2, 3, clamp=False)
    assert dot.ir_value().owner.name == "rocdl.sdot4"


def test_literal_is_an_encoding_choice(instruction_module):
    x = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    literal = Literal(1.0)
    with ScheduleRegion(mode="group"):
        result = cdna4.V_ADD_F32(literal, x)
    assert result.ir_value().owner.name == "arith.addf"
    assert "amdgcn.inst.literal" not in str(instruction_module)
    with ScheduleRegion(mode=ScheduleMode.Manual) as region:
        result = cdna4.V_ADD_F32(literal, x)
        cdna4.V_MOV_B32_e32(Literal(fx.Float32(-0.0)))
        cdna4.S_ADD_U32(Literal(-1), Literal(0xFFFFFFFF))
    assert result.ir_value().owner.attributes["opcode"].value == cdna4.V_ADD_F32_e32.form.mir
    assert [r.site for r in region.requests] == [1, 2, 3]
    words = [
        op.operands[0].owner.attributes["value"].value
        for op in instruction_module.body.operations
        if isinstance(op, llvm.CallIntrinsicOp) and op.intrin.value == "llvm.amdgcn.inst.literal"
    ]
    assert words == [0x3F800000, -(1 << 31), -1, -1]


def test_literal_limits(instruction_module):
    x = fx.make_rmem_tensor(1, fx.Float32)
    dynamic = fx.Int32(llvm.mlir_undef(fx.Int32.ir_type))
    with pytest.raises(TypeError, match="Literal"):
        Mod.NEG(Literal(1.0))
    with ScheduleRegion(mode=ScheduleMode.Manual):
        before = str(instruction_module)
        with pytest.raises(TypeError, match="compile-time scalar"):
            cdna3.V_MOV_B32(Literal(dynamic))
        with pytest.raises(TypeError, match="vsrc1.*Literal"):
            cdna3.V_ADD_F32_e32(x, Literal(1.0))
        with pytest.raises(TypeError, match="V_CNDMASK_B32_e32.*Literal"):
            cdna3.V_CNDMASK_B32_e32(Literal(0), x, True)
        with pytest.raises(ValueError, match="one literal word"):
            cdna3.S_ADD_U32(Literal(1), Literal(2))
        with pytest.raises(ValueError, match="32-bit literal"):
            cdna3.V_MOV_B64(Literal(1 << 32))
        assert str(instruction_module) == before
        with pytest.warns(UserWarning, match=r"Mod\.NEG.*Literal"):
            call = cdna3.V_ADD_F32(Literal(1.0), Mod.NEG(x)).ir_value().owner
        assert call.attributes["opcode"].value == cdna3.V_ADD_F32_e32.form.mir
        assert call.operands[0].owner.attributes["intrin"].value == "llvm.amdgcn.inst.literal"
        assert call.operands[1].owner.name == "arith.negf"


@pytest.mark.parametrize("force", [False, True])
def test_source_modifiers_bind_to_values(instruction_module, force):
    x = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    before = str(instruction_module)
    a = Mod.NEG_ABS(x)
    b = Mod.ABS(x)
    c = Mod.NEG(x)
    assert str(instruction_module) == before
    with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group):
        result = cdna3.V_FMA_F32(a, src2=c, src1=b)
    call = result.ir_value().owner
    if force:
        assert call.attributes["opcode"].value == cdna3.V_FMA_F32.form.mir
        assert [call.operands[i].owner.attributes["value"].value for i in (0, 2, 4)] == [3, 2, 1]
        assert all(call.operands[i] == x.ir_value() for i in (1, 3, 5))
        assert _mir_marked_ops(instruction_module.body) == ["rocdl.fly.mir.se"]
    else:
        assert call.name == "llvm.intr.fma"
        assert call.operands[0].owner.name == "arith.negf"
        assert call.operands[0].owner.operands[0].owner.name == "math.absf"
        assert call.operands[1].owner.name == "math.absf"
        assert call.operands[1].owner.operands[0] == x.ir_value()
        assert call.operands[2].owner.name == "arith.negf"
        assert call.operands[2].owner.operands[0] == x.ir_value()


def test_non_native_modifier_is_applied_before_explicit_encoding():
    x = fx.make_rmem_tensor(1, fx.Float32)
    call = cdna3.V_ADD_F32_e32(x, Mod.NEG(x)).ir_value().owner
    assert call.attributes["opcode"].value == cdna3.V_ADD_F32_e32.form.mir
    assert call.operands[1].owner.name == "arith.negf"
    with ScheduleRegion(mode=ScheduleMode.Manual):
        with pytest.warns(UserWarning, match=r"V_ADD_F32_e32.*vsrc1.*Mod\.NEG.*native"):
            call = cdna3.V_ADD_F32_e32(x, Mod.NEG(x)).ir_value().owner
        assert call.attributes["opcode"].value == cdna3.V_ADD_F32_e32.form.mir
        assert call.operands[1].owner.name == "arith.negf"


def test_source_modifier_form_selection_and_errors(instruction_module):
    x = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    with ScheduleRegion(mode=ScheduleMode.Manual):
        add = cdna3.V_ADD_F32(Mod.ABS(x), x).ir_value().owner
        assert add.attributes["opcode"].value == cdna3.V_ADD_F32_e64.form.mir
        assert add.operands[0].owner.attributes["value"].value == 2
        assert [add.operands[i].owner.attributes["value"].value for i in (2, 4, 5)] == [0, 0, 0]
        with pytest.raises(TypeError, match="NEG_ABS"):
            Mod.NEG(Mod.ABS(x))
        with pytest.raises(TypeError, match=r"does not support Mod\.ABS"):
            cdna3.V_XOR_B32_e32(Mod.ABS(1), 0)
    assert _mir_marked_ops(instruction_module.body) == ["rocdl.fly.mir.se"]


def test_isa_keywords_follow_the_default_encoding_across_selection():
    x, y = (fx.Float32(llvm.mlir_undef(fx.Float32.ir_type)) for _ in range(2))
    normal = cdna3.V_SUB_F32(vsrc1=y, src0=x).ir_value().owner
    assert list(normal.operands) == [x.ir_value(), y.ir_value()]
    compact = cdna3.V_SUB_F32(vsrc1=y, src0=x, force=True).ir_value().owner
    assert list(compact.operands) == [x.ir_value(), y.ir_value()]
    wide = cdna3.V_SUB_F32(vsrc1=Mod.NEG(y), src0=x, force=True).ir_value().owner
    assert wide.attributes["opcode"].value == cdna3.V_SUB_F32_e64.form.mir
    assert wide.operands[1] == x.ir_value() and wide.operands[3] == y.ir_value()
    assert wide.operands[2].owner.attributes["value"].value == 1
    assert cdna3.S_ADD_U32.literal_sources == ("ssrc0", "ssrc1")


def test_callable_machine_projection(instruction_module):

    def sum_values(a, b):
        return a + b

    form = cdna4.V_ADD_F32_e64.form
    add = Instruction(
        "ADD",
        args=(Arg("a", fx.Float32, native_modifiers=(cdna4.Mod.NEG_ABS,)), Arg("b", fx.Float32)),
        imms=(Imm("saturate", fx.Boolean, False, force_only=True),),
        result=fx.Float32,
        normal=lambda call: sum_values(**call.args, **call.imms),
        forced=Machine(
            form,
            {
                "src0": "a",
                "src1": "b",
                "clamp": lambda call: int(call.imms["saturate"]),
                "omod": 0,
            },
        ),
    )
    assert add(1.0, -0.5).ir_value().owner.name == "arith.addf"
    with pytest.warns(UserWarning, match=r"ADD.*operand 'a'.*Mod\.ABS"):
        fallback = add(cdna4.Mod.ABS(1.0), -0.5, force=True).ir_value().owner
    assert fallback.operands[0].owner.attributes["value"].value == 0
    assert fallback.operands[1].owner.name == "math.absf"
    with ScheduleRegion(mode=ScheduleMode.Manual):
        value = add(cdna4.Mod.NEG_ABS(1.0), -0.5, saturate=True)
    call = value.ir_value().owner
    assert call.attributes["opcode"].value == add.form.mir
    assert [call.operands[i].owner.attributes["value"].value for i in (0, 4)] == [3, 1]
    assert _mir_marked_ops(instruction_module.body) == ["rocdl.fly.mir.se"]


def test_shared_dsl_implementation_marked_once(instruction_module):
    mix = Instruction(
        "MIX",
        args=(Arg("a", fx.Float32), Arg("b", fx.Float32)),
        result=fx.Float32,
        normal=lambda call: call.args["a"] * call.args["b"] + call.args["a"],
    )
    x = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    with ScheduleRegion(mode=ScheduleMode.Manual):
        y = x * x
        z = mix(mix(y, x), y)
        z - x
    assert _mir_marked_ops(instruction_module.body) == ["arith.addf", "arith.addf"]


def test_explicit_subtract_modifiers_and_clamp():
    x = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    y = fx.Float32(llvm.mlir_undef(fx.Float32.ir_type))
    op = cdna3.V_SUB_F32_e64
    assert op(x, y).ir_value().owner.attributes["opcode"].value == op.form.mir
    with ScheduleRegion(mode=ScheduleMode.Manual):
        result = op(Mod.NEG_ABS(x), Mod.ABS(y), clamp=True)
        with pytest.raises(TypeError, match="compile-time"):
            op(x, y, clamp=fx.Int32(llvm.mlir_undef(fx.Int32.ir_type)))
    call = result.ir_value().owner
    assert call.attributes["opcode"].value == "V_SUB_F32_e64"
    assert call.operands[1] == x.ir_value() and call.operands[3] == y.ir_value()
    assert [call.operands[i].owner.attributes["value"].value for i in (0, 2, 4, 5)] == [3, 2, 1, 0]


@pytest.mark.parametrize("arch", [cdna3, cdna4])
def test_packed_op_sel(arch):
    packed = arch.V_FMA_F16_e64
    assert [arg.name for arg in packed.args] == ["src0", "src1", "src2"]
    word = fx.Int32(llvm.mlir_undef(fx.Int32.ir_type))
    normal = packed(word, arch.Mod.ABS(word), word).ir_value().owner
    assert normal.operands[3].owner.name == "arith.andi"
    assert normal.operands[3].owner.operands[1].owner.attributes["value"].value == ~(1 << 15)
    with ScheduleRegion(mode=ScheduleMode.Manual):
        raw = packed(arch.Mod.NEG_ABS(word), arch.Mod.ABS(word), word, op_sel=0b1101)
        with pytest.raises(TypeError, match="op_sel"):
            arch.V_FMA_F16(0.5, 1.0, 0.0, op_sel=0b1101)
        assert isinstance(arch.V_FMA_F16(arch.Mod.NEG(0.5), 1.0, 0.0), fx.Float16)
    assert isinstance(raw, fx.Int32)
    call = raw.ir_value().owner
    assert call.attributes["opcode"].value == "V_FMA_F16_gfx9_e64"
    assert [call.operands[i].owner.attributes["value"].value for i in (0, 2, 4, 8)] == [15, 2, 4, 13]


def test_arithmetic_only_branches_do_not_request_scheduling(instruction_module):
    x = fx.Int32(llvm.mlir_undef(fx.Int32.ir_type))
    cond = (x >= 0).ir_value()
    outside = (x + 1).ir_value().owner
    with ir.InsertionPoint(outside), ScheduleRegion(mode=ScheduleMode.Manual):
        branch = scf.IfOp(cond, [fx.Int32.ir_type], has_else=True)
        with ir.InsertionPoint(branch.then_block):
            scf.YieldOp([((x + 2) * 3).ir_value()])
        with ir.InsertionPoint(branch.else_block):
            scf.YieldOp([(x - 4).ir_value()])
    assert "sched" not in str(instruction_module)


@pytest.mark.parametrize("force", [False, True])
def test_sparse_accumulator_and_writeback_can_use_separate_tensors(instruction_module, force):
    a, b = (llvm.mlir_undef(fx.Vector[fx.Float16, n].ir_type) for n in (4, 8))
    acc = fx.make_rmem_tensor(4, fx.Float32)
    dst = fx.make_rmem_tensor(4, fx.Float32)
    assert cdna3.V_SMFMAC_F32_16X16X32_F16(a, b, src2=0, vdst=acc, out=dst, force=force) is None
    ops = list(instruction_module.body.operations)
    assert [op.operands[0] for op in ops if op.operation.name == "fly.memref.load_vec"] == [acc]
    assert [op.operands[1] for op in ops if op.operation.name == "fly.memref.store_vec"] == [dst]


@pytest.mark.parametrize("force", [False, True])
def test_sparse_bf16_operand_packing(instruction_module, force):
    a, b, c = (fx.make_rmem_tensor(n, fx.BFloat16) for n in (4, 8, 16))
    acc = fx.make_rmem_tensor(4, fx.Float32)
    with ScheduleRegion(mode=ScheduleMode.Manual if force else ScheduleMode.Group):
        value = cdna4.V_SMFMAC_F32_16X16X32_BF16(a, b, src2=0, vdst=acc)
        cdna4.V_SMFMAC_F32_16X16X64_BF16(b, c, 0, value, out=acc)
    if force:
        ops = [
            op
            for op in instruction_module.body.operations
            if isinstance(op, rocdl.FlyMachineInstSEOp) and op.opcode.value.startswith("V_SMFMAC_")
        ]
        assert [str(op.operands[0].type) for op in ops] == ["vector<2xi32>", "vector<4xi32>"]
        assert ops[1].operands[-1] == ops[0].result
        return
    ops = [op for op in instruction_module.body.operations if op.operation.name.startswith("rocdl.smfmac.")]
    assert [str(op.operands[0].type) for op in ops] == ["vector<4xi16>", "vector<8xbf16>"]


def test_scaled_mfma_infers_formats_before_ods_packing(instruction_module):
    mma = cdna4.V_MFMA_SCALE_F32_16X16X128_F8F6F4
    a, b = llvm.mlir_undef(fx.Vector[fx.Float6E2M3FN, 32].ir_type), llvm.mlir_undef(fx.Float4E2M1FNx32.ir_type)
    acc, scale = llvm.mlir_undef(fx.Float32x4.ir_type), llvm.mlir_undef(fx.Float8E8M0FNUx4.ir_type)
    with ScheduleRegion(mode=ScheduleMode.Manual):
        result = mma(a, b, acc, scale, scale, opsel_a=2, opsel_b=1)
    assert isinstance(result, fx.Float32x4)
    call = next(op for op in instruction_module.body.operations if isinstance(op, rocdl.FlyMachineInstSEOp))
    assert "_f6_f4_vgprcd_" in call.opcode.value
    assert [call.operands[i].owner.attributes["value"].value for i in (3, 4, 7, 8)] == [2, 4, 8, 4]
    mma(a, b, acc, scale, scale, opsel_a=2, opsel_b=1)
    assert "fp6_e2m3, fp4_e2m1, 2" in str(instruction_module)
    with pytest.raises(TypeError, match="operand 'src0'"):
        mma(llvm.mlir_undef(fx.Vector[fx.Int32, 6].ir_type), b, acc, scale, scale)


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


def test_dot_result_signedness():
    word = fx.Uint32(llvm.mlir_undef(fx.Uint32.ir_type))
    with ScheduleRegion(mode=ScheduleMode.Manual):
        unsigned = cdna3.V_DOT4_U32_U8(word, word, 0x7FFFFFFE)
        signed = cdna3.V_DOT4_I32_I8(word, word, word)
    assert isinstance(unsigned, fx.Uint32)
    assert fx.Int64(unsigned).ir_value().owner.name == "arith.extui"
    assert fx.Int64(signed).ir_value().owner.name == "arith.extsi"


@pytest.mark.parametrize("force", [False, True])
def test_conversion_uses_destination_signedness(force):
    word = cdna3.V_CVT_U32_F32_e32(2147483648.0, force=force)
    assert isinstance(word, fx.Uint32)
    assert fx.Int64(word).ir_value().owner.name == "arith.extui"
    assert isinstance(cdna3.V_CVT_F32_U32_e32(word, force=force), fx.Float32)


def test_unsigned_lane_count():
    lo = cdna4.V_MBCNT_LO_U32_B32(-1, 0)
    assert isinstance(lo, fx.Uint32)
    assert isinstance(cdna4.V_MBCNT_HI_U32_B32(-1, lo), fx.Uint32)


def test_lds_read_extension():
    ptr = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
    unsigned = cdna4.DS_READ_U8(ptr)
    signed = cdna4.DS_READ_I8(ptr)
    assert isinstance(unsigned, fx.Uint32) and unsigned.ir_value().owner.name == "llvm.zext"
    assert isinstance(signed, fx.Int32) and signed.ir_value().owner.name == "llvm.sext"


def test_unsigned_atomic_result_follows_typed_operand():
    ptr = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    assert isinstance(cdna3.DS_MIN_RTN_U32(0, ptr), fx.Uint32)
    raw = llvm.mlir_undef(fx.Uint64.ir_type)
    assert isinstance(cdna3.BUFFER_ATOMIC_UMIN_X2(raw, rsrc, 0), fx.Uint64)
    assert isinstance(cdna3.DS_MIN_RTN_U32(fx.Int32(0), ptr), fx.Int32)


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

    with pytest.raises(TypeError, match="operand 'src1'.*Uint8"):
        mfma(signed, packed, acc)
    with pytest.raises(TypeError, match="operand 'src2'.*Uint32"):
        mfma(signed, signed, acc.to(fx.Uint32))
    with pytest.raises(TypeError, match="operand 'src0': expected vector<8xf8E4M3FNUZ>"):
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


@pytest.mark.parametrize("mode", list(ScheduleMode))
def test_scalar_carry_chain(mode):
    region = ScheduleRegion(mode=mode)
    x = fx.Uint32(llvm.mlir_undef(fx.Int32.ir_type))
    with region:
        low, carry = cdna3.S_ADD_U32(ssrc0=x, ssrc1=1, return_scc=True)
        high = cdna3.S_ADDC_U32(x, 0, scc=carry)
    assert isinstance(low, fx.Uint32) and isinstance(carry, fx.Boolean)
    assert isinstance(high, fx.Uint32)
    if mode is ScheduleMode.Manual:
        assert [r.operation for r in region.requests] == ["S_ADD_U32", "S_ADDC_U32"]
        addc = high.ir_value().owner
        assert [attr.value for attr in addc.attributes["props"]] == ["scc"]
        assert addc.operands[2].owner.operands[0] == carry.ir_value()
    else:
        assert not region.requests
        assert low.ir_value().owner.operands[0].owner.name == "llvm.intr.uadd.with.overflow"


def test_optional_scc_writeback_and_binding(instruction_module):
    word = fx.make_rmem_tensor(1, fx.Int32)
    flag = fx.make_rmem_tensor(1, fx.Boolean)
    op = cdna4.S_ADDK_I32
    assert "return_scc" not in cdna4.S_CMP_LT_I32.signature().parameters
    assert "return_scc" not in cdna4.S_MOV_B32.signature().parameters
    before = str(instruction_module)
    with pytest.raises(TypeError, match="return_scc"):
        op(word, -1, return_scc=flag)
    with pytest.raises(TypeError, match="tuple of 2"):
        op(word, -1, return_scc=True, out=word)
    assert str(instruction_module) == before
    assert op(word, -1, out=word) is None
    assert op(word, -1, return_scc=True, out=(word, flag), force=True) is None
    assert str(instruction_module).count(op.form.mir) == 1


def test_return_if_preserves_machine_output_positions(monkeypatch):
    form = cdna3.S_MOV_B32.form
    (word,) = form.outputs
    tag = replace(word, name="tag", return_if="with_tag")
    mask = replace(word, name="mask", return_if="include_mask")
    probe = Instruction(
        "PROBE",
        args=cdna3.S_MOV_B32.args,
        forced=Machine(replace(form, outputs=(tag, word, mask))),
        result=fx.Uint32,
    )

    def emit(types, opcode, operands, **kwargs):
        return ir.Operation.create("builtin.unrealized_conversion_cast", results=types, operands=operands)

    monkeypatch.setattr(_rocdl_ops_gen, "FlyMachineInstSEOp", emit)

    def position(value):
        return ir.OpResult(value.ir_value()).result_number

    assert position(probe(1)) == 1
    value, mask = probe(1, include_mask=True)
    assert isinstance(value, fx.Uint32) and isinstance(mask, fx.Int32)
    assert (position(value), position(mask)) == (1, 2)
    assert tuple(map(position, probe(1, with_tag=True, include_mask=True))) == (0, 1, 2)


def test_multi_result_carry():
    a = fx.Uint32(llvm.mlir_undef(fx.Int32.ir_type))
    with ScheduleRegion(mode=ScheduleMode.Manual):
        total, carry = cdna3.V_ADD_CO_U32_e64(a, a)
        assert isinstance(total, fx.Uint32) and isinstance(carry, fx.Boolean)
        high, _ = cdna3.V_ADDC_CO_U32_e64(total, a, carry)
        assert high.ir_value().owner.operands[2] == carry.ir_value()


def test_machine_result_is_written_to_the_selected_register_view(instruction_module):
    frag = fx.make_rmem_tensor((2, 2), fx.Uint32)
    cell = frag.ref(1, 0)
    with ScheduleRegion(mode=ScheduleMode.Manual):
        assert cdna3.V_OR_B32(0x40000000, 7, out=cell) is None
    (store,) = (op for op in instruction_module.body.operations if op.operation.name == "fly.memref.store")
    assert store.operands[1] == cell
    assert store.operands[0].owner.attributes["opcode"].value == cdna3.V_OR_B32.form.mir


def test_trace_only_counts_explicit_calls(instruction_module):
    x = fx.Int32(llvm.mlir_undef(fx.Int32.ir_type))
    with ScheduleRegion(mode=ScheduleMode.Manual) as region:
        y = x | 2
        cdna4.V_OR_B32(x, 2)
        cdna4.V_XOR_B32(y, x | 2)
    assert [(r.operation, r.index, r.site) for r in region.requests] == [("V_OR_B32", 0, 1), ("V_XOR_B32", 1, 2)]
    assert str(instruction_module).count(cdna4.V_OR_B32.form.mir) == 1
    assert (y + 1).ir_value().owner.operands[0].owner.name == "arith.ori"
    with region:
        cdna4.V_OR_B32(y, 1)
    assert [(r.index, r.site) for r in region.requests] == [(0, 3)]


def test_block_order_does_not_create_a_request(instruction_module):
    with ScheduleRegion(mode=ScheduleMode.Manual) as region:
        region.set_block_order(0)
        cdna4.S_NOP(1)
    assert [r.operation for r in region.requests] == ["S_NOP"]
    assert "llvm.amdgcn.inst.block.order" in str(instruction_module)
    with pytest.raises(RuntimeError, match="active ScheduleRegion"):
        region.set_block_order(1)


@pytest.mark.parametrize("mode", [ScheduleMode.Manual, ScheduleMode.Group])
def test_explicit_cfg_uses_mlir_block_order(mode):
    with ScheduleRegion(mode=mode) as region:
        blocks = scf.ExecuteRegionOp([]).regions[0].blocks
        entry, exit_block = blocks.append(), blocks.append()
        with ir.InsertionPoint(exit_block):
            cdna4.S_NOP(1)
            scf.YieldOp([])
        with ir.InsertionPoint(entry):
            cdna4.S_NOP(0)
            cf.BranchOp([], exit_block)

    ranks = [
        op.attributes["rocdl.inst_imm"].value
        for block in blocks
        for op in block.operations
        if isinstance(op, llvm.CallIntrinsicOp) and op.intrin.value == "llvm.amdgcn.inst.block.order"
    ]
    assert ranks == ([0, 1] if mode is ScheduleMode.Manual else [])
    assert [req.operation for req in region.requests] == (["S_NOP", "S_NOP"] if mode is ScheduleMode.Manual else [])


def test_single_block_execute_region_keeps_default_layout(instruction_module):
    with ScheduleRegion(mode="manual"):
        block = scf.ExecuteRegionOp([]).regions[0].blocks.append()
        with ir.InsertionPoint(block):
            cdna4.S_NOP(0)
            scf.YieldOp([])
    assert "llvm.amdgcn.inst.block.order" not in str(instruction_module)


@pytest.mark.parametrize("force", [False, True])
def test_immediate_limits_apply_before_tensor_reads(instruction_module, force):
    x = fx.make_rmem_tensor(1, fx.Int32)
    rsrc = llvm.mlir_undef(Ptr.BUFFER.ir_type)
    ptr = llvm.mlir_undef(Ptr.GLOBAL.ir_type)
    lds = llvm.mlir_undef(Ptr.LDS.ir_type)
    before = str(instruction_module)
    with pytest.raises(ValueError, match="aux"):
        cdna3.S_BUFFER_LOAD_DWORD(rsrc, x, aux="swz", force=force)
    with pytest.raises(ValueError, match="aux"):
        cdna3.GLOBAL_LOAD_LDS_DWORD(ptr, lds, aux=8, force=force)
    with pytest.raises(ValueError, match="aux"):
        cdna3.BUFFER_ATOMIC_SMAX(x, rsrc, 0, aux="swz", force=force)
    with pytest.raises(ValueError, match="word_sel"):
        cdna3.V_CVT_PK_F32_FP8(x, 2, force=force)
    with pytest.raises(ValueError, match="simm16"):
        cdna3.S_SLEEP(simm16=128, force=force)
    with pytest.raises(ValueError, match="count"):
        cdna3.WAIT_ASYNCMARK(count=-1, force=force)
    assert str(instruction_module) == before
    cdna3.S_BUFFER_LOAD_DWORD(rsrc, 0, aux="sc0", force=force)
    cdna3.S_SLEEP(127, force=force)
    cdna3.V_CVT_PK_F32_FP8(x, ir.IntegerAttr.get(fx.Boolean.ir_type, 1), force=force)


def test_matrix_immediates_depend_on_block_count_and_index_sets():
    source = fx.make_rmem_tensor(1, fx.Float32)
    acc = fx.make_rmem_tensor(16, fx.Float32)
    mfma = cdna3.V_MFMA_F32_16X16X1_4B_F32
    mfma(source[0], source[0], acc, cbsz=2, abid=3)
    with pytest.raises(ValueError, match="abid"):
        mfma(source, source, acc, cbsz=1, abid=2, force=True)
    with pytest.raises(ValueError, match="cbsz"):
        mfma(source, source, acc, cbsz=3)
    sparse = cdna4.V_SMFMAC_F32_16X16X64_BF16
    a, b = (fx.make_rmem_tensor(n, fx.BFloat16) for n in (8, 16))
    c = fx.make_rmem_tensor(4, fx.Float32)
    sparse(a, b, 0, c, abid=1, force=True)
    with pytest.raises(ValueError, match="abid"):
        sparse(a, b, 0, c, abid=2)
    with pytest.raises(ValueError, match="abid"):
        sparse(a, b, 0, c, cbsz=1, abid=1)


def test_cache_policy_attribute_and_scalar_hints():
    rsrc = llvm.mlir_undef(Ptr.BUFFER.ir_type)
    policy = ir.Attribute.parse("#rocdl.gfx942_cache_policy<sc0|nt>")
    load = cdna3.S_BUFFER_LOAD_DWORD
    assert load(rsrc, 0, aux=policy).ir_value().owner.attributes["aux"] == policy
    with pytest.warns(UserWarning, match="only encode sc0"):
        selected = load(rsrc, 0, aux=policy, force=True)
    assert selected.ir_value().owner.operands[-1].owner.attributes["value"].value == 1


def test_buffer_policy_and_returning_atomic(instruction_module):
    rsrc = llvm.mlir_undef(Ptr.BUFFER.ir_type)
    with ScheduleRegion(mode=ScheduleMode.Manual):
        cdna3.BUFFER_LOAD_DWORD(rsrc, 0, aux="nt|swz")
        cdna3.BUFFER_ATOMIC_CMPSWAP(11, 7, rsrc, 0, aux="sc1")
    load, atomic = [
        op
        for op in instruction_module.body.operations
        if isinstance(op, rocdl.FlyMachineInstSEOp) and op.opcode.value.startswith("BUFFER_")
    ]
    assert [load.operands[i].owner.attributes["value"].value for i in (4, 5)] == [2, 1]
    assert atomic.access_bytes.value == 4
    assert atomic.operands[-1].owner.attributes["value"].value == 17
    assert [v.owner.attributes["value"].value for v in atomic.operands[0].owner.operands] == [11, 7]


def test_partial_writes_and_multiple_results():
    with ScheduleRegion(mode=ScheduleMode.Manual):
        old = fx.Int32(llvm.mlir_undef(fx.Int32.ir_type))
        word = cdna4.V_CVT_SR_FP8_F32(1.0, 42, old, 3)
        pair = cdna4.V_PERMLANE16_SWAP_B32(old, word, fi=True)
    call = word.ir_value().owner
    assert call.operands[5] == old.ir_value()
    assert [call.operands[i].owner.attributes["value"].value for i in (0, 4)] == [8, 4]
    assert isinstance(pair, fx.Int32x2)
    assert [ir.OpResult(v).result_number for v in pair.ir_value().owner.operands] == [0, 1]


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
        if op.operation.name == inst.normal.name
    ]


def test_buffer_pointer_offsets(instruction_module, monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    base = fx.inttoptr(ir.Type.parse("!fly.ptr<f32, global>"), fx.Int64(4096))
    ptr = fx.rocdl.make_buffer_ptr(base) + 16
    lds = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
    value = cdna3.BUFFER_LOAD_DWORD(ptr, 4, 12)
    cdna3.BUFFER_STORE_DWORD(value, ptr, 8, 12)
    cdna3.BUFFER_ATOMIC_SMAX(vdata=1, srsrc=ptr, vaddr=12, soffset=16)
    scalar = cdna3.S_BUFFER_LOAD_DWORD(sbase=ptr, soffset=16)
    cdna3.BUFFER_STORE_DWORD(scalar, ptr, 20)
    cdna3.BUFFER_LOAD_DWORD_LDS(srsrc=ptr, lds_ptr=lds, vaddr=24, soffset=28, offset=32)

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
        with pytest.raises(RuntimeError, match="do not nest"), ScheduleRegion(mode="group"):
            pass
    assert "rocdl.sched.group.barrier" not in str(instruction_module)


def test_overlapping_forced_regions():
    entered = Event()
    resume = Event()
    region = ScheduleRegion(mode=ScheduleMode.Manual)

    def trace():
        with ir.Context(), ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body), region:
                entered.set()
                assert resume.wait(timeout=10)
                fx.rocdl.cdna3.s_waitcnt(vmcnt=0)
                fx.rocdl.cdna3.s_waitcnt(lgkmcnt=0)
            assert module.operation.verify()
            return [op.operation.name for op in module.body.operations]

    old_limit = _mlir_globals.loc_tracebacks_frame_limit()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with region:
                worker = pool.submit(trace)
                assert entered.wait(timeout=10)
        finally:
            resume.set()
        assert worker.result() == ["rocdl.s.waitcnt", "rocdl.s.waitcnt"]
    assert _mlir_globals.loc_tracebacks_frame_limit() == old_limit


def test_schedule_region_checks_only_enclosed_barriers(instruction_module):
    region = ScheduleRegion(mode=ScheduleMode.Manual)
    following = fx.rocdl.sched_barrier(0)
    with ir.InsertionPoint(following), region:
        fx.rocdl.cdna3.s_waitcnt(vmcnt=0)
    with pytest.raises(RuntimeError, match="rocdl.sched.barrier"), region:
        fx.rocdl.sched_barrier(0)
    cdna4.S_NOP(0)
    assert "llvm.amdgcn.sched.mir" not in str(instruction_module)


def test_schedule_region_exception_cleanup(instruction_module):
    old_enabled = _mlir_globals.loc_tracebacks_enabled()
    with pytest.raises(ValueError, match="trace failed"), ScheduleRegion(mode=ScheduleMode.Manual):
        raise ValueError("trace failed")
    assert _mlir_globals.loc_tracebacks_enabled() == old_enabled
    assert str(instruction_module).count("rocdl.sched.barrier") == 2
    with ScheduleRegion(mode="group"):
        pass
