# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, cdna4

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


@pytest.fixture
def ir_module(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            yield module
        module.operation.verify()


def _external_load_pair(rsrc, off0, off1):
    a = cdna4.BUFFER_LOAD_DWORD(rsrc, off0)
    b = cdna4.BUFFER_LOAD_DWORD(rsrc, off1)
    return a, b


# ── Untracked competing ops ───────────────────────────────────────────────


def test_rejects_untracked_fly_copy(ir_module):
    gptr = fx.inttoptr(ir.Type.parse("!fly.ptr<f32, global>"), fx.Int64(4096))
    bv = fx.make_view(fx.rocdl.make_buffer_ptr(gptr), fx.make_layout(1, 1))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    rm = fx.make_rmem_tensor(1, fx.Float32)
    with pytest.raises(RuntimeError, match="untracked op 'fly.copy'"):
        with ScheduleRegion():
            fx.copy(atom, bv, rm)


def test_rejects_untracked_fly_gemm(ir_module):
    mma = fx.make_mma_atom(fx.rocdl.cdna4.MFMA(16, 16, 4, fx.Float32))
    a = fx.make_rmem_tensor(1, fx.Float32)
    c = fx.make_rmem_tensor(4, fx.Float32)
    with pytest.raises(RuntimeError, match="untracked op 'fly.gemm'"):
        with ScheduleRegion():
            fx.gemm(mma, c, a, a, c)


def test_rejects_untracked_shared_memref_and_raw_rocdl(ir_module):
    sptr = fx.make_ptr(fx.PointerType.get(fx.Float32.ir_type, fx.AddressSpace.Shared, alignment=4), [])
    sv = fx.make_view(sptr, fx.make_layout(4, 1))
    with pytest.raises(RuntimeError, match="untracked op 'fly.memref.load'"):
        with ScheduleRegion():
            _ = sv[0]

    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    with pytest.raises(RuntimeError, match="untracked op 'rocdl.raw.ptr.buffer.load'"):
        with ScheduleRegion():
            cdna4.BUFFER_LOAD_DWORD(rsrc, 0)
            fx.rocdl.raw_ptr_buffer_load(ir.IntegerType.get_signless(32), rsrc, 4, 0)

    lds = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<3>"))
    with pytest.raises(RuntimeError, match="untracked op 'llvm.load'"):
        with ScheduleRegion():
            cdna4.DS_READ_B32(lds)
            llvm.load(ir.IntegerType.get_signless(32), lds)


def test_allows_rmem_fragments_smem_and_force_mode(ir_module):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    a = fx.make_rmem_tensor(1, fx.Float32)
    c = fx.make_rmem_tensor(4, fx.Float32)
    with ScheduleRegion():
        cdna4.BUFFER_LOAD_DWORD(rsrc, 0, out=a)
        _ = cdna4.S_BUFFER_LOAD_DWORD(rsrc, 4)
        cdna4.V_MFMA_F32_16X16X4_F32(a, a, c, out=c)

    # force=True orders statements with sched_barrier(0), so fx.copy / fx.gemm are allowed.
    mma = fx.make_mma_atom(fx.rocdl.cdna4.MFMA(16, 16, 4, fx.Float32))
    with ScheduleRegion(force=True):
        fx.gemm(mma, c, a, a, c)
        cdna4.BUFFER_STORE_DWORDX4(c, rsrc, 0)


# ── Priority validation ───────────────────────────────────────────────────


@pytest.mark.parametrize("bad_prio", [-1, 4, 9, True])
def test_rejects_out_of_range_priority(ir_module, bad_prio):
    with pytest.raises(ValueError, match="priority"):
        with ScheduleRegion(priority=bad_prio):
            pass


@pytest.mark.parametrize("bad_max", [-1, 4, True])
def test_rejects_out_of_range_max_priority(ir_module, bad_max):
    with pytest.raises(ValueError, match="max_priority"):
        with ScheduleRegion(priority=1, max_priority=bad_max):
            pass


def test_rejects_inner_s_setprio_in_prioritized_region(ir_module):
    with pytest.raises(RuntimeError, match="rocdl.s.setprio"):
        with ScheduleRegion(priority=1):
            rocdl.s_setprio(2)


# ── VALU span walls across sync ops ───────────────────────────────────────


def test_valu_closing_wall_preserved_across_sync_ops(ir_module):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    f32 = llvm.mlir_undef(ir.F32Type.get())
    with ScheduleRegion():
        cdna4.BUFFER_LOAD_DWORDX4(rsrc, 0)
        cdna4.V_CVT_PKRTZ_F16_F32(f32, f32)
        fx.rocdl.s_barrier()
        cdna4.V_CVT_PKRTZ_F16_F32(f32, f32)
        fx.rocdl.s_waitcnt(vmcnt=0)
        cdna4.V_CVT_PKRTZ_F16_F32(f32, f32)
        cdna4.BUFFER_LOAD_DWORDX4(rsrc, 16)

    kinds = [
        (
            "wall"
            if line.strip() == "rocdl.sched.barrier salu"
            else (
                "barrier"
                if line.strip() == "rocdl.s.barrier"
                else ("waitcnt" if line.strip().startswith("rocdl.s.waitcnt") else "cvt")
            )
        )
        for line in str(ir_module).splitlines()
        if any(k in line for k in ("sched.barrier salu", "s.barrier", "s.waitcnt", "cvt.pkrtz"))
    ]
    assert kinds == [
        "wall",
        "cvt",
        "wall",
        "barrier",
        "wall",
        "cvt",
        "wall",
        "waitcnt",
        "wall",
        "cvt",
        "wall",
    ]


def test_consecutive_valus_without_sync_still_merge_span(ir_module):
    f32 = llvm.mlir_undef(ir.F32Type.get())
    with ScheduleRegion():
        cdna4.V_CVT_PKRTZ_F16_F32(f32, f32)
        cdna4.V_CVT_PKRTZ_F16_F32(f32, f32)

    walls = [line.strip() for line in str(ir_module).splitlines() if "sched.barrier salu" in line]
    assert len(walls) == 2


# ── force=True statement splitting ────────────────────────────────────────


def test_force_single_statement_range_constexpr_loop_splits_every_iteration(ir_module):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    offs = [0, 16, 32, 48]
    with ScheduleRegion(force=True):
        for i in fx.range_constexpr(4):
            cdna4.BUFFER_LOAD_DWORDX4(rsrc, offs[i])

    seq = [
        line.strip() for line in str(ir_module).splitlines() if "sched.barrier none" in line or "buffer.load" in line
    ]
    # entry barrier + 4 loads separated by 3 internal barriers + exit barrier = 5 barriers, 4 loads.
    assert [s.startswith("rocdl.sched.barrier none") for s in seq] == [
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
    ]


def test_force_single_statement_loop_settrace_fallback(ir_module, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "monitoring", None, raising=False)
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    offs = [0, 16, 32]
    with ScheduleRegion(force=True):
        for i in fx.range_constexpr(3):
            cdna4.BUFFER_LOAD_DWORDX4(rsrc, offs[i])

    seq = [
        line.strip() for line in str(ir_module).splitlines() if "sched.barrier none" in line or "buffer.load" in line
    ]
    assert [s.startswith("rocdl.sched.barrier none") for s in seq] == [True, False, True, False, True, False, True]


def test_force_nested_single_statement_loops_and_multiline_call(ir_module):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    with ScheduleRegion(force=True):
        for i in fx.range_constexpr(2):
            for j in fx.range_constexpr(2):
                cdna4.BUFFER_LOAD_DWORD(
                    rsrc,
                    (i * 2 + j) * 4,
                )

    seq = [
        line.strip() for line in str(ir_module).splitlines() if "sched.barrier none" in line or "buffer.load" in line
    ]
    assert [s.startswith("rocdl.sched.barrier none") for s in seq] == [
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
    ]


def test_force_helper_stays_one_statement_across_loop_iterations(ir_module):
    rsrc = llvm.mlir_undef(ir.Type.parse("!llvm.ptr<8>"))
    with ScheduleRegion(force=True):
        for i in fx.range_constexpr(2):
            _external_load_pair(rsrc, i * 8, i * 8 + 4)

    seq = [
        line.strip() for line in str(ir_module).splitlines() if "sched.barrier none" in line or "buffer.load" in line
    ]
    # Inside each helper call: 2 loads with NO barrier between them; 1 barrier between iteration 0 and iteration 1.
    assert [s.startswith("rocdl.sched.barrier none") for s in seq] == [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]


def test_force_dynamic_for_no_barrier_before_yield(tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_dyn(a: fx.Tensor, n: fx.Int32):
        r = fx.get_iter(fx.rocdl.make_buffer_tensor(a))
        with ScheduleRegion(force=True):
            for i in fx.range(n):
                v = cdna4.BUFFER_LOAD_DWORD(r, i * 4)
                cdna4.BUFFER_STORE_DWORD(v, r, i * 4)

    @flyc.jit
    def launch_dyn(a: fx.Tensor, n: fx.Int32):
        k_dyn(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1))

    flyc.compile(
        launch_dyn,
        flyc.from_torch_tensor(torch.empty(64, dtype=torch.int32)),
        fx.Int32(4),
        compile_only=True,
    )
    origin = next(tmp_path.rglob("00_origin.mlir")).read_text()
    # Extract scf.for body
    body_m = re.search(r"scf\.for .*?\{(.*?)\n\s*\}", origin, re.S)
    assert body_m is not None
    body_lines = [line.strip() for line in body_m.group(1).splitlines() if line.strip()]
    # Exactly one barrier between load and store, and NO trailing barrier before scf.yield.
    barriers = [line for line in body_lines if "rocdl.sched.barrier" in line]
    assert len(barriers) == 1
    assert "rocdl.raw.ptr.buffer.store" in body_lines[-1]


# ── End-to-end ISA order & GPU execution ──────────────────────────────────


def _load_and_mfma(rsrc, off, acc):
    v = cdna4.BUFFER_LOAD_DWORDX2(rsrc, off, dtype=fx.Vector[fx.BFloat16, 4])
    return cdna4.V_MFMA_F32_16X16X16_BF16(v, v, acc)


def test_schedule_region_force_loop_isa_order_and_gpu(tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def k_ordered(src: fx.Tensor, dst: fx.Tensor):
        tid = fx.Int32(fx.thread_idx.x)
        rs = fx.get_iter(fx.rocdl.make_buffer_tensor(src))
        rd = fx.get_iter(fx.rocdl.make_buffer_tensor(dst))
        acc = fx.Vector[fx.Float32, 4].from_elements([fx.Float32(0.0)] * 4)
        with ScheduleRegion(force=True):
            for i in fx.range_constexpr(4):
                acc = _load_and_mfma(rs, (tid + i * 64) * 8, acc)
        cdna4.BUFFER_STORE_DWORDX4(acc, rd, tid * 16)

    @flyc.jit
    def launch(src: fx.Tensor, dst: fx.Tensor):
        k_ordered(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

    from flydsl.runtime.device import get_rocm_arch

    monkeypatch.delenv("FLYDSL_GPU_ARCH", raising=False)
    run_on_gpu = torch.cuda.is_available() and get_rocm_arch().startswith(("gfx942", "gfx950"))
    if run_on_gpu:
        src = torch.ones(256 * 4, dtype=torch.bfloat16, device="cuda")
        dst = torch.zeros(64 * 4, dtype=torch.float32, device="cuda")
        exe = flyc.compile(launch, src, dst)
        exe(src, dst)
        torch.cuda.synchronize()
        # 4 MFMAs of K=16 all-ones BF16 -> 64.0 per element.
        assert torch.allclose(dst, torch.full_like(dst, 64.0))
    else:
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
        flyc.compile(
            launch,
            flyc.from_torch_tensor(torch.empty(256 * 4, dtype=torch.bfloat16)),
            flyc.from_torch_tensor(torch.empty(64 * 4, dtype=torch.float32)),
            compile_only=True,
        )

    isa = next(tmp_path.rglob("*final_isa.s")).read_text()
    seq = [
        "load" if ln.strip().startswith("buffer_load_dwordx2") else "mfma"
        for ln in isa.splitlines()
        if ln.strip().startswith(("buffer_load_dwordx2", "v_mfma_"))
    ]
    # Without per-iteration barriers LLVM clusters all loads ahead of the MFMAs;
    # with the fix each iteration's load stays paired with its MFMA.
    assert seq == ["load", "mfma"] * 4
