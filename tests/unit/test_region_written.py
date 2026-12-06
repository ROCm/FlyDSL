# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Manual-mode code is emitted as written where instruction selection and target lowering act on their own.

Compile-only (host tensors are compile placeholders), so no device is needed. An ``auto`` region of the
same kernel shows what the compiler does where it is free to.
"""

import re

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
from flydsl.experimental import register_allocation as reg
from flydsl.expr.typing import T

torch = pytest.importorskip("torch")


def _has_region_modes_switch() -> bool:
    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
        return True
    except RuntimeError:
        return False


pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not _has_region_modes_switch(), reason="LLVM built without the fly-region-modes extension"),
]


@pytest.fixture
def arch(request, monkeypatch, tmp_path):
    """The architecture a test compiles for, with a JIT cache of its own and no region switch from outside."""
    name = getattr(request, "param", "gfx942")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", name)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)
    return name


def _only_region(compiled) -> dict:
    (report,) = compiled.region_reports().values()
    (region,) = report["regions"]
    return region


def _host_pointer():
    buf = torch.zeros(512, dtype=torch.int32)
    return buf, flyc.from_c_void_p(fx.Int32, buf.data_ptr())


def _compile_three_loads(mode):
    """Loads of A, of B and of A 16 bytes further on, written in that order in a region."""

    @flyc.kernel
    def kernel(A: fx.Pointer, B: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        rsrc_a = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A))
        rsrc_b = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(B))
        near = tid * 4  # arithmetic: written before the region
        far = near + 16
        with fx.region("loads", mode=mode):
            a0 = fx.Int32(fx.rocdl.raw_ptr_buffer_load(T.i32, rsrc_a, near, 0, 0))
            b0 = fx.Int32(fx.rocdl.raw_ptr_buffer_load(T.i32, rsrc_b, near, 0, 0))
            a1 = fx.Int32(fx.rocdl.raw_ptr_buffer_load(T.i32, rsrc_a, far, 0, 0))
        C[tid] = a0 + b0 + a1

    @flyc.jit
    def launch(A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, B, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    _buf, ptr = _host_pointer()
    return flyc.compile(launch, ptr, ptr, ptr, compile_only=True)


def _loads(region: dict) -> list:
    """(resource registers, offset or None) of each buffer load of a region, in the order of the listing."""
    found = []
    for rec in region["listing"]:
        if rec["asm"].startswith("buffer_load_dword "):
            offset = re.search(r"offset:(\d+)", rec["asm"])
            found.append((re.search(r"s\[\d+:\d+\]", rec["asm"]).group(0), offset and int(offset.group(1))))
    return found


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"], indirect=True)
def test_loads_on_one_base_stay_where_they_are_written(arch):
    """Instruction selection puts loads on one base with close offsets together. In manual-mode code the
    load of B that is written between the two loads of A stays between them."""
    region = _only_region(_compile_three_loads("manual"))
    (base_a, near), (base_b, _), (again, far) = _loads(region)
    assert base_a == again != base_b and (near, far) == (None, 16)
    assert region["status"] == "ok" and region["order"]["result"] == "ok"

    # An auto region is the compiler's: there the two loads of A are neighbours.
    (first, _), (second, near), (third, far) = _loads(_only_region(_compile_three_loads("auto")))
    assert second == third != first and (near, far) == (None, 16)


def _compile_fence(ordering, **level):
    """A memory fence between two instructions of a region; the fence needs a wait nobody wrote."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        y = tid
        with fx.region("fenced", mode="manual", **level):
            y = fx.rocdl.mir("V_ADD_U32_e64", y, tid, type=fx.Int32, out=reg.rocdl.VGPR32[20])
            fx.memory_fence(ordering=getattr(fx.AtomicOrdering, ordering), syncscope="workgroup")
            y = fx.rocdl.mir("V_ADD_U32_e64", y, tid, type=fx.Int32, out=reg.rocdl.VGPR32[21])
        C[tid] = y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    _buf, ptr = _host_pointer()
    return flyc.compile(launch, ptr, ptr, compile_only=True)


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
@pytest.mark.parametrize("ordering", ["Acquire", "Release", "AcqRel", "SeqCst"])
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"], indirect=True)
def test_a_memory_fence_in_a_check_region_is_a_region_error(arch, ordering):
    """The wait of a fence is the compiler's, so a region that is emitted as written is refused with the
    wait named; where the compiler may add (``hazards="fix"``, or ``compiler="assist"``) it is listed.
    So for every ordering: a release fence gets a second wait request from the compiler."""
    wait = "s_waitcnt lgkmcnt(0)"
    message = f"added: '{wait}' was added by the compiler in a region that is emitted as written"
    with pytest.raises(flydsl.RegionError, match=re.escape(message)) as failed:
        _compile_fence(ordering, compiler="check")
    assert 'region "fenced"' in str(failed.value)

    for level in ({"compiler": "check", "hazards": "fix"}, {"compiler": "assist"}):
        region = _only_region(_compile_fence(ordering, **level))
        assert region["status"] == "ok" and len(region["listing"]) == 2
        assert [(p["asm"], p["origin"]) for p in region["added_lines"]] == [(wait, "compiler")]


def _compile_barrier(mode, threads):
    """A barrier between a load and a store of a region, in a work-group of ``threads`` threads."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("sync", mode=mode):
            x = A[tid]
            fx.rocdl.s_barrier()
            C[tid + 64] = x

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    _buf, ptr = _host_pointer()
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def _mnemonics(region: dict) -> list:
    return [rec["asm"].split()[0] for rec in region["listing"]]


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"], indirect=True)
def test_a_barrier_written_in_manual_code_is_emitted_in_a_work_group_of_one_wave(arch):
    """A work-group of one wave has nothing to wait for, so the compiler drops its barriers. One that is
    written in manual-mode code is emitted all the same, between the instructions it is written between."""
    region = _only_region(_compile_barrier("manual", 64))
    assert region["status"] == "ok"
    assert _mnemonics(region)[-3:] == ["global_load_dword", "s_barrier", "global_store_dword"]

    # An auto region is the compiler's: the barrier of one wave is dropped, the one of four waves is not.
    assert "s_barrier" not in _mnemonics(_only_region(_compile_barrier("auto", 64)))
    for mode in ("auto", "manual"):
        assert _mnemonics(_only_region(_compile_barrier(mode, 256))).count("s_barrier") == 1


def _compile_atomic(**level):
    """An atomic add on one word of LDS, the same word and the same value for every lane, in a region."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        word = fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 4), fx.Int64(0))
        with fx.region("count", **level):
            old = fx.atomic_add(word, fx.Int32(1), syncscope="workgroup")
            C[tid + 64] = old

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    _buf, ptr = _host_pointer()
    return flyc.compile(launch, ptr, ptr, compile_only=True)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"], indirect=True)
def test_an_atomic_in_a_region_is_emitted_as_written(arch):
    """The compiler turns an atomic that is the same for every lane into one operation of one lane under a
    branch. In a region it stays one instruction in the block of the region, in an auto region as well."""
    for mode in ("auto", "manual"):
        region = _only_region(_compile_atomic(mode=mode))
        assert region["status"] == "ok" and _mnemonics(region).count("ds_add_rtn_u32") == 1

    # A check region holds placed registers: an atomic written this way is refused for that, not for its blocks.
    with pytest.raises(flydsl.RegionError, match="unassigned: ") as failed:
        _compile_atomic(mode="manual", compiler="check")
    assert "one-block" not in str(failed.value) and "DS_ADD_RTN_U32" in str(failed.value)
