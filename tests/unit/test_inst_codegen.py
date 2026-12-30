# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Check source order and physical destinations after the complete ROCm lowering."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.experimental import register_allocation as reg
from flydsl.expr.rocdl.experimental.inst import Literal, ScheduleMode, ScheduleRegion, cdna4

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def test_standalone_forced_dma_has_its_own_intrinsic(monkeypatch, tmp_path):
    @flyc.kernel
    def transfer(src: fx.Pointer, force: fx.Constexpr):
        tile = fx.SharedAllocator().allocate(fx.Array[fx.Int32, 64], alignment=16).peek()
        cdna4.BUFFER_LOAD_UBYTE_LDS(
            srsrc=fx.rocdl.make_buffer_ptr(src), lds_ptr=tile.ptr, vaddr=fx.Int32(fx.thread_idx.x), force=force
        )

    @flyc.jit
    def launch(src: fx.Pointer):
        transfer(src, False).launch(grid=(1, 1, 1), block=(64, 1, 1))
        transfer(src, True).launch(grid=(1, 1, 1), block=(64, 1, 1))

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    flyc.compile(launch, flyc.from_c_void_p(fx.Int32, 0), compile_only=True)
    (path,) = tmp_path.rglob("*_llvm_ir.ll")
    ir = path.read_text()
    assert ir.count("call void @llvm.amdgcn.raw.ptr.buffer.load.async.lds") == 1
    assert ir.count("call void @llvm.amdgcn.inst.raw.ptr.buffer.load.async.lds") == 1
    assert "amdgpu-fly-inst-dma" not in ir
    assert "llvm.amdgcn.sched.mir" not in ir


def test_one_forced_instruction_keeps_its_literal_without_a_region(monkeypatch, tmp_path):
    @flyc.kernel
    def subtract(src: fx.Pointer, dst: fx.Pointer):
        i = fx.thread_idx.x
        value = cdna4.V_ADD_F32(Literal(1.0), cdna4.Mod.NEG(src[i]), force=True)
        dst[i] = cdna4.V_MUL_F32(value, 0.5)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        subtract(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    ptr = flyc.from_c_void_p(fx.Float32, 0)
    with pytest.warns(UserWarning, match=r"Mod\.NEG.*Literal"):
        flyc.compile(launch, ptr, ptr, compile_only=True)
    (origin,) = tmp_path.rglob("00_origin.mlir")
    ir = origin.read_text()
    assert "arith.negf" in ir and "arith.mulf" in ir
    assert "rocdl.fly.region" not in ir and "sched.mir" not in ir
    (path,) = tmp_path.rglob("*_final_isa.s")
    (add,) = [line for line in path.read_text().splitlines() if "v_add_f32_e32" in line]
    assert "lit(0x3f800000)" in add


@pytest.mark.parametrize("ranked", [False, True])
def test_overwritten_word_and_unused_arithmetic(monkeypatch, tmp_path, ranked):
    @flyc.kernel
    def overwrite(dst: fx.Pointer):
        x = fx.Int32(fx.thread_idx.x)
        registers = fx.make_rmem_tensor(4, fx.Int32)
        reg.register_place(registers, reg.rocdl.VGPR32, start_idx=44)
        word = registers.view(fx.make_layout((2, 2), (1, 2))).ref(1, 0)
        with ScheduleRegion(mode=ScheduleMode.Manual) as region:
            if ranked:
                region.set_block_order(0)
            cdna4.V_MOV_B32(21, out=word)
            _ = x | 31
            cdna4.V_MOV_B32(Literal(22), out=word)
            _ = x | 31
        cdna4.GLOBAL_STORE_DWORD(word, dst + x)

    @flyc.jit
    def launch(dst: fx.Pointer):
        overwrite(dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    flyc.compile(launch, flyc.from_c_void_p(fx.Int32, 0), compile_only=True)
    (origin,) = tmp_path.rglob("00_origin.mlir")
    ir = origin.read_text()
    assert ("rocdl.fly.region.begin" in ir) == (not ranked)
    assert ("rocdl.fly.region.end" in ir) == (not ranked)
    assert ("llvm.amdgcn.sched.mir" in ir) == ranked
    (path,) = tmp_path.rglob("*_final_isa.s")
    asm = path.read_text()
    assert [line for line in asm.splitlines() if line.startswith("__flydsl_request_")] == [
        f"__flydsl_request_{i}:" for i in (1, 2)
    ]
    instructions = [" ".join(line.partition(";")[0].split()) for line in asm.splitlines()]
    selected = [line for line in instructions if line.startswith(("v_mov_b32_e32 v45,", "v_or_b32", "__flydsl_inst_"))]
    assert selected == [
        "v_mov_b32_e32 v45, 21",
        "__flydsl_inst_1:",
        "v_mov_b32_e32 v45, lit(0x16)",
        "__flydsl_inst_2:",
    ]


def test_overwritten_results_keep_placement_across_register_packing(monkeypatch, tmp_path):
    @flyc.kernel
    def overwrite(src: fx.Pointer, dst: fx.Pointer):
        i = fx.Int32(fx.thread_idx.x)
        scalar = fx.make_rmem_tensor(1, fx.Int64)
        pair = fx.make_rmem_tensor(2, fx.Int16)
        swapped = fx.make_rmem_tensor(2, fx.Int32)
        reg.register_place(scalar, reg.rocdl.VGPR32, start_idx=44)
        reg.register_place(pair, reg.rocdl.VGPR32, start_idx=46)
        reg.register_place(swapped, reg.rocdl.VGPR32, start_idx=48)
        with ScheduleRegion(mode=ScheduleMode.Manual):
            cdna4.GLOBAL_LOAD_DWORDX2(src + i, out=scalar)
            cdna4.GLOBAL_LOAD_DWORDX2(src + i + 64, out=scalar)
            cdna4.GLOBAL_LOAD_DWORD(src + i + 128, out=pair)
            cdna4.GLOBAL_LOAD_DWORD(src + i + 192, out=pair)
            cdna4.V_PERMLANE16_SWAP_B32(i, i + 1, fi=True, out=swapped)
            cdna4.V_PERMLANE16_SWAP_B32(i + 2, i + 3, fi=True, out=swapped)
        cdna4.GLOBAL_STORE_DWORDX2(scalar, dst + i)
        cdna4.GLOBAL_STORE_DWORD(pair, dst + i + 64)
        cdna4.GLOBAL_STORE_DWORDX2(swapped, dst + i + 128)

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        overwrite(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    ptr = flyc.from_c_void_p(fx.Int64, 0)
    flyc.compile(launch, ptr, ptr, compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    asm = path.read_text().splitlines()
    loads = [line.split()[1] for line in asm if line.lstrip().startswith("global_load_dword")]
    swaps = [line.split()[1:3] for line in asm if line.lstrip().startswith("v_permlane16_swap_b32")]
    assert loads == ["v[44:45],", "v[44:45],", "v46,", "v46,"]
    assert swaps == [["v48,", "v49"]] * 2
