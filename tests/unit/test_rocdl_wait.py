# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.wait``: the portable ``load=`` / ``lds=`` and each target's own counter names.

Compile-only, so no device is needed. On gfx9 a call is compared with the
``fx.rocdl.s_waitcnt`` call of the same counts byte for byte; on gfx120x and
gfx1250, which wait on each counter by its own instruction, the LLVM IR is read,
as the compiler merges and relaxes the waits after it.
"""

import importlib

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx

torch = pytest.importorskip("torch")
wait_mod = importlib.import_module("flydsl.expr.rocdl.wait")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _environment(monkeypatch, tmp_path, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)


def _compile(waits):
    """A load, ``waits()``, a store that does not need the load, then a store of what was loaded.

    The compiler needs no wait in front of the first store, so a written wait
    that waits on something is what is emitted there.
    """

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]
        waits()
        C[tid] = tid
        C[tid + 64] = x

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(128, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


# (the wait call, the s_waitcnt call of the same counts)
GFX9_PAIRS = [
    (dict(load=0), dict(vmcnt=0)),
    (dict(lds=0), dict(lgkmcnt=0)),
    (dict(load=1, lds=0), dict(vmcnt=1, lgkmcnt=0)),
    (dict(vmcnt=2, expcnt=0), dict(vmcnt=2, expcnt=0)),
]


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("written, counts", GFX9_PAIRS)
def test_a_wait_is_the_s_waitcnt_of_the_same_counts(monkeypatch, tmp_path, arch, written, counts):
    _environment(monkeypatch, tmp_path, arch)
    new = _compile(lambda: fx.rocdl.wait(**written)).binaries()
    old = _compile(lambda: fx.rocdl.s_waitcnt(**counts)).binaries()
    assert new == old
    # The comparison can fail: without the wait it is another code object.
    assert _compile(lambda: None).binaries() != old


SPLIT_COUNTERS = [("gfx1201", c) for c in ["loadcnt", "storecnt", "dscnt", "kmcnt"]] + [
    ("gfx1250", c) for c in ["loadcnt", "storecnt", "dscnt", "kmcnt", "asynccnt", "tensorcnt"]
]


def _llvm_ir(monkeypatch, tmp_path, waits) -> str:
    """The LLVM IR of a compile of ``waits()``: the waits as written, before the compiler merges them."""
    dump = tmp_path / "dump"
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(dump))
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    _compile(waits)
    (ir,) = dump.rglob("*_llvm_ir.ll")
    return ir.read_text()


@pytest.mark.parametrize("arch, counter", SPLIT_COUNTERS)
def test_each_split_counter_is_its_own_wait(monkeypatch, tmp_path, arch, counter):
    _environment(monkeypatch, tmp_path, arch)
    text = _llvm_ir(monkeypatch, tmp_path, lambda: fx.rocdl.wait(**{counter: 5}))
    assert f"call void @llvm.amdgcn.s.wait.{counter}(i16 5)" in text


def test_xcnt_is_the_instruction_itself(monkeypatch, tmp_path):
    from flydsl._mlir.dialects import rocdl as mlir_rocdl

    if not hasattr(mlir_rocdl, "fly_mir"):
        pytest.skip("needs the fly-machine-op LLVM patch")
    _environment(monkeypatch, tmp_path, "gfx1250")
    text = _llvm_ir(monkeypatch, tmp_path, lambda: fx.rocdl.wait(xcnt=5))
    assert '!{!"S_WAIT_XCNT"}' in text and "@llvm.amdgcn.fly.mir.void(metadata !" in text


@pytest.mark.parametrize("arch", ["gfx1201", "gfx1250"])
def test_load_and_lds_on_a_split_target(monkeypatch, tmp_path, arch):
    _environment(monkeypatch, tmp_path, arch)
    text = _llvm_ir(monkeypatch, tmp_path, lambda: fx.rocdl.wait(load=0, lds=1))
    assert "@llvm.amdgcn.s.wait.loadcnt(i16 0)" in text and "@llvm.amdgcn.s.wait.dscnt(i16 1)" in text
    assert "s.wait.storecnt" not in text


def test_a_name_the_target_lacks_lists_its_names():
    with pytest.raises(TypeError) as no:
        wait_mod._counts("gfx942", {"loadcnt": 0})
    assert str(no.value) == (
        "fx.rocdl.wait: gfx942 has no counter loadcnt=; its counters are load= (vmcnt), lds= (lgkmcnt), vmcnt=, "
        "lgkmcnt=, expcnt=. fix: write one of these names, or load= / lds=, which every target has."
    )
    with pytest.raises(TypeError, match="gfx1250 has no counter vmcnt=; its counters are load= .loadcnt.") as no:
        wait_mod._counts("gfx1250", {"vmcnt": 0})
    assert "xcnt=" in str(no.value)
    with pytest.raises(TypeError, match=r"load= and vmcnt= are the same counter on gfx950 \(vmcnt\)\. fix: "):
        wait_mod._counts("gfx950", {"load": 0, "vmcnt": 1})
    with pytest.raises(TypeError, match=r"no counter is named; gfx942 has .*\. fix: name the counter"):
        wait_mod._counts("gfx942", {})
    with pytest.raises(TypeError, match="gfx1201 has no counter vmcnt=; its counters are load= .loadcnt."):
        wait_mod._counts("gfx1201", {"vmcnt": 0})
    with pytest.raises(TypeError, match="gfx1201 has no counter xcnt="):
        wait_mod._counts("gfx1201", {"xcnt": 0})
    with pytest.raises(ValueError, match="no wait counters are known for target arch 'gfx90a'"):
        wait_mod._counts("gfx90a", {"load": 0})
    assert wait_mod._counts("gfx1250", {"load": 0, "lds": 1, "xcnt": 2}) == {"loadcnt": 0, "dscnt": 1, "xcnt": 2}


def test_a_count_out_of_range_names_the_keyword_written():
    with pytest.raises(ValueError) as no:
        wait_mod._counts("gfx942", {"load": 64})
    assert str(no.value) == (
        "fx.rocdl.wait: load=64 is out of range on gfx942, where vmcnt counts 0 to 63. fix: write a count from 0 to 63."
    )
    with pytest.raises(ValueError, match="lds=16 is out of range on gfx950, where lgkmcnt counts 0 to 15"):
        wait_mod._counts("gfx950", {"lds": 16})
    with pytest.raises(ValueError, match="kmcnt=32 is out of range on gfx1250, where kmcnt counts 0 to 31"):
        wait_mod._counts("gfx1250", {"kmcnt": 32})
    assert wait_mod._counts("gfx1100", {"lds": 63}) == {"lgkmcnt": 63}


def test_a_refusal_in_a_kernel_names_the_call(monkeypatch, tmp_path):
    _environment(monkeypatch, tmp_path, "gfx942")
    with pytest.raises(Exception, match="gfx942 has no counter dscnt="):
        _compile(lambda: fx.rocdl.wait(dscnt=0))


def _compile_check_region(waits):
    """A check region: two loads, ``waits()``, then an instruction that reads the second load."""
    from flydsl.experimental import register_allocation as reg

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        # The bound is the size of the buffer the launcher passes (128 int32).
        rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A, num_records_bytes=128 * 4))
        address = tid * 4
        with fx.region("loads", mode="manual", compiler="check", hazards="error"):
            load = ("BUFFER_LOAD_DWORD_OFFEN", address, rsrc, 0)
            x = fx.rocdl.mir(*load, 0, 0, False, type=fx.Int32, side_effects=True, out=reg.rocdl.VGPR32[20])
            y = fx.rocdl.mir(*load, 64, 0, False, type=fx.Int32, side_effects=True, out=reg.rocdl.VGPR32[21])
            waits()
            z = fx.rocdl.mir("V_ADD_U32_e64", y, tid, type=fx.Int32, out=reg.rocdl.VGPR32[22])
        C[tid] = x + z

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(128, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_a_wait_in_a_check_region_is_the_authors_as_s_waitcnt_is(monkeypatch, tmp_path, arch):
    from flydsl._mlir.dialects import rocdl as mlir_rocdl

    if not hasattr(mlir_rocdl, "fly_mir"):
        pytest.skip("needs the fly-machine-op LLVM patch")
    _environment(monkeypatch, tmp_path, arch)

    def waits(compiled):
        (report,) = compiled.region_reports().values()
        (region,) = report["regions"]
        assert region["status"] == "ok" and not region["findings"]
        return [(p["asm"], p["origin"]) for p in region["added_lines"]]

    new = _compile_check_region(lambda: fx.rocdl.wait(load=0))
    old = _compile_check_region(lambda: fx.rocdl.s_waitcnt(vmcnt=0))
    assert waits(new) == waits(old) == [("s_waitcnt vmcnt(0)", "author")]
    assert new.binaries() == old.binaries()
