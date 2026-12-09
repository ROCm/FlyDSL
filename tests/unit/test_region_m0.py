# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.write_m0`` and ``fx.copy(..., m0=)``: M0 of a load into LDS written where manual code says.

Compile-only (host tensors stand for the arguments), so no device is needed.
"""

import warnings

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.region_report import RegionWarning
from tests.unit.region_support import compile_alone, needs_region_modes

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    needs_region_modes,
    pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir_se"), reason="LLVM built without the fly-machine-op extension"),
]

ARCHES = ["gfx942", "gfx950"]
MANUAL = {"region_mode": "manual"}
# The IR of the M0 write, as the listing names it.
WRITE = "llvm.amdgcn.fly.mir.se.i32"

T1 = (
    'fx.rocdl.write_m0(): only in manual code, a mode="manual" region or a kernel compiled with '
    'region_mode="manual", where the written order is kept. fix: move the call into the manual region, or drop it '
    "and call fx.copy() without m0="
)
T9 = (
    'fx.copy(m0=): only in manual code, a mode="manual" region or a kernel compiled with region_mode="manual", '
    "where the written order is kept. fix: move the copy into the manual region of its fx.rocdl.write_m0(), or drop "
    "m0="
)
T2 = (
    "fx.copy(m0=): !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<32>, 32> does not load into LDS and reads no M0. "
    "fix: drop m0=, or use fx.rocdl.BufferCopyLDS32b() / BufferCopyLDS128b()"
)


@pytest.fixture
def arch(request, monkeypatch, tmp_path):
    """The architecture a test compiles for, with a JIT cache of its own and no region switch from outside."""
    name = getattr(request, "param", "gfx942")
    compile_alone(monkeypatch, tmp_path, name)
    return name


def _compile(body, width=1, hints=None):
    """Compile a kernel of one wave whose body is ``body(lds_atom, other_atom, src, dst, make_dst)``; ``src`` holds
    ``width`` values of a lane."""

    @flyc.kernel
    def kernel(A: fx.Tensor):
        tid = fx.thread_idx.x
        src_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(A), fx.make_layout(width, 1))
        lds_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS32b(), 32)
        other_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
        lds_ptr = fx.PointerType.get(fx.Int32.ir_type, 2, 4)

        def make_dst():
            return fx.make_view(fx.inttoptr(lds_ptr, fx.Int32(256)), fx.make_layout(1, 1))

        src = fx.slice(src_div, (None, fx.Int32(tid)))
        body(lds_atom, other_atom, src, make_dst(), make_dst)

    @flyc.jit
    def launch(A: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        kernel(A).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    with CompilationContext.compile_hints(hints or {}):
        return flyc.compile(launch, torch.zeros(1024, dtype=torch.int32), compile_only=True)


def _listing(compiled) -> list:
    (report,) = compiled.region_reports().values()
    return [rec for region in report["regions"] for rec in region["listing"]]


def _code_object(compiled) -> bytes:
    (binary,) = compiled.binaries().values()
    return binary


def _m0_rows(compiled) -> list:
    """``(asm, ir)`` of each M0 write and each load into LDS, in emitted order."""
    return [
        (rec["asm"].split()[0], rec.get("ir", ""))
        for rec in _listing(compiled)
        if " m0," in rec["asm"] or rec["asm"].endswith(" lds")
    ]


def _written(lds_atom, other_atom, src, dst, make_dst):
    with fx.region("loads", mode="manual"):
        m0 = fx.rocdl.write_m0(dst)
        fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))


def _not_written(lds_atom, other_atom, src, dst, make_dst):
    with fx.region("loads", mode="manual"):
        fx.copy(lds_atom, src, dst, soffset=fx.Int32(0))


def _kernel_written(lds_atom, other_atom, src, dst, make_dst):
    m0 = fx.rocdl.write_m0(dst)
    fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))


def _kernel_not_written(lds_atom, other_atom, src, dst, make_dst):
    fx.copy(lds_atom, src, dst, soffset=fx.Int32(0))


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
def test_m0_written_where_the_call_stands(arch):
    rows = _m0_rows(_compile(_written))
    assert rows[0] == ("s_mov_b32", WRITE)
    assert [asm for asm, _ir in rows[1:]] == ["buffer_load_dword"]


# Each way code is written manual: the region's mode=, the kernel's hint.
@pytest.mark.parametrize(
    "switch, body, without, hints",
    [("loads=auto", _written, _not_written, None), ("*=auto", _kernel_written, _kernel_not_written, MANUAL)],
    ids=["region", "kernel"],
)
def test_switched_to_auto_is_the_code_without_m0(arch, monkeypatch, switch, body, without, hints):
    monkeypatch.setenv("FLYDSL_REGION_MODE", switch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RegionWarning)
        assert _code_object(_compile(body, hints=hints)) == _code_object(_compile(without, hints=hints))


def test_write_outside_manual_code_is_refused(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="auto"):
            fx.rocdl.write_m0(dst)

    with pytest.raises(ValueError) as error:
        _compile(body)
    assert str(error.value).count(T1) == 1


def test_copy_with_m0_outside_manual_code_is_refused(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
        fx.copy(lds_atom, src, dst, m0=m0)

    with pytest.raises(ValueError) as error:
        _compile(body)
    assert str(error.value).count(T9) == 1


def test_m0_on_a_copy_that_reads_no_m0_is_refused(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(other_atom, src, dst, m0=m0)

    with pytest.raises(Exception) as error:
        _compile(body)
    assert str(error.value).count(T2) == 1


def test_m0_with_another_dst_is_refused(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, make_dst(), m0=m0)  # an equal view, made again: another value

    with pytest.raises(Exception, match=r"dst is not the value given to fx\.rocdl\.write_m0"):
        _compile(body)


def test_unused_write_is_dropped_with_a_warning(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, soffset=m0)

    with pytest.warns(RegionWarning, match="the M0 write is dropped"):
        compiled = _compile(body)
    assert WRITE not in [ir for _asm, ir in _m0_rows(compiled)]


def test_m0_not_returned_by_write_m0_is_refused(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, m0=m0)
            fx.copy(lds_atom, src, dst, m0=m0 + 4096)  # would be taken as the LDS address of the load

    with pytest.raises(Exception, match=r"is not one that fx\.rocdl\.write_m0\(\) returned"):
        _compile(body)


def _lds_tile():
    return fx.make_view(
        fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, 2, 4), fx.Int32(256)), fx.make_layout((1, 4), (4, 1))
    )


def test_write_m0_of_no_lds_view_is_refused(arch):
    def body(lds_atom, other_atom, src, view, make_dst):
        with fx.region("loads", mode="manual"):
            fx.rocdl.write_m0(src)

    with pytest.raises(Exception, match="dst is not a view of LDS memory"):
        _compile(body)


def test_slice_of_an_lds_tile_is_a_view(arch):
    def body(lds_atom, other_atom, src, view, make_dst):
        dst = fx.slice(_lds_tile(), (None, 1))
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))

    assert _m0_rows(_compile(body))[0] == ("s_mov_b32", WRITE)


def test_write_m0_of_a_view_of_several_atoms_is_refused(arch):
    def body(lds_atom, other_atom, src, view, make_dst):
        dst = fx.slice(_lds_tile(), (0, None))  # four values: four loads into LDS, one M0
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))

    with pytest.raises(Exception, match="the fx.copy that reads it is 4 atom calls over dst"):
        _compile(body, width=4)


def test_a_failed_trace_leaves_no_write_for_the_next_kernel(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            fx.rocdl.write_m0(dst)
            raise RuntimeError("the trace stops here")

    with pytest.raises(Exception, match="the trace stops here"):
        _compile(body)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _compile(_not_written)
    assert not [w for w in seen if issubclass(w.category, RegionWarning)]
