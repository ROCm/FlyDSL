# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.write_m0`` and ``fx.copy(..., m0=)``: M0 of a load into LDS written where the kernel says.

Compile-only (host tensors stand for the arguments), so no device is needed.
"""

import warnings

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
from flydsl.compiler.region_report import RegionWarning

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

ARCHES = ["gfx942", "gfx950"]

T1 = (
    'fx.rocdl.write_m0(): only inside a mode="manual" region, where the written order is kept. fix: move the call '
    "into the region, or drop it and call fx.copy() without m0="
)
T2 = (
    "fx.copy(m0=): !fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<32>, 32> does not load into LDS and reads no M0. "
    "fix: drop m0=, or use fx.rocdl.BufferCopyLDS32b() / BufferCopyLDS128b()"
)
T3 = "fx.copy(m0=): dst is not the value given to fx.rocdl.write_m0(). fix: pass the same dst to both calls"
T6 = (
    "fx.copy(m0=): the value is not one that fx.rocdl.write_m0() returned. fix: pass the value of write_m0(dst) "
    "as m0=, or drop m0="
)
T7 = (
    "fx.rocdl.write_m0(dst): dst is not a view of LDS memory. fix: pass the view the copy writes to, for example "
    "fx.slice(lds_tile, (None, k))"
)
T8 = (
    "fx.rocdl.write_m0(dst): the fx.copy that reads it is 4 atom calls over dst, each a load into LDS at an address "
    "of its own, and M0 holds one. fix: write one fx.copy per atom, each with fx.rocdl.write_m0() of its own slice of "
    "one atom (dst[None, i]), or drop m0="
)
T4 = (
    "fx.rocdl.write_m0(): the value is used by no fx.copy(m0=), so the M0 write is dropped. fix: pass it as m0=, "
    "or remove the call"
)


@pytest.fixture
def arch(request, monkeypatch, tmp_path):
    """The architecture a test compiles for, with a JIT cache of its own and no region switch from outside."""
    name = getattr(request, "param", "gfx942")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", name)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)
    return name


def _compile(body, width=1):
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

    return flyc.compile(launch, torch.zeros(1024, dtype=torch.int32), compile_only=True)


def _region(compiled) -> dict:
    (report,) = compiled.region_reports().values()
    (region,) = report["regions"]
    return region


def _code_object(compiled) -> bytes:
    (binary,) = compiled.binaries().values()
    return binary


def _written(lds_atom, other_atom, src, dst, make_dst):
    with fx.region("loads", mode="manual"):
        m0 = fx.rocdl.write_m0(dst)
        fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))


def _not_written(lds_atom, other_atom, src, dst, make_dst):
    with fx.region("loads", mode="manual"):
        fx.copy(lds_atom, src, dst, soffset=fx.Int32(0))


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
def test_m0_written_where_the_call_stands(arch):
    region = _region(_compile(_written))
    assert region["m0"] == {"written": 1, "recopied": 0}
    first = [rec["asm"].split()[0] for rec in region["listing"]]
    assert first.index("s_mov_b32") < first.index("buffer_load_dword")


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
def test_one_write_read_by_two_loads(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))
            fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(64))

    assert _region(_compile(body))["m0"] == {"written": 1, "recopied": 0}


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
def test_load_between_makes_the_compiler_copy_again(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, soffset=fx.Int32(64))  # the compiler writes M0 for this one
            fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))

    assert _region(_compile(body))["m0"] == {"written": 0, "recopied": 1}


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
def test_switched_to_auto_is_the_code_without_m0(arch, monkeypatch):
    without = _code_object(_compile(_not_written))
    monkeypatch.setenv("FLYDSL_REGION_MODE", "loads=auto")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RegionWarning)
        assert _code_object(_compile(_written)) == without


@pytest.mark.parametrize("mode", ["auto", None])
def test_write_outside_manual_code_is_refused(arch, mode):
    def body(lds_atom, other_atom, src, dst, make_dst):
        if mode is None:
            fx.rocdl.write_m0(dst)
        else:
            with fx.region("loads", mode=mode):
                fx.rocdl.write_m0(dst)

    with pytest.raises(ValueError) as error:
        _compile(body)
    assert str(error.value).count(T1) == 1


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

    with pytest.raises(Exception) as error:
        _compile(body)
    assert str(error.value).count(T3) == 1


def test_unused_write_is_dropped_with_a_warning(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, soffset=fx.Int32(0))

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        compiled = _compile(body)
    texts = [str(w.message) for w in seen if issubclass(w.category, RegionWarning)]
    assert texts.count(T4) == 1
    assert "m0" not in _region(compiled)
    assert _code_object(compiled) == _code_object(_compile(_not_written))


@pytest.mark.parametrize("switched", [False, True])
@pytest.mark.parametrize("value", ["constant", "computed"])
def test_m0_not_returned_by_write_m0_is_refused(arch, monkeypatch, value, switched):
    if switched:
        monkeypatch.setenv("FLYDSL_REGION_MODE", "loads=auto")

    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, m0=m0)
            # Either value would be taken as the LDS address of the load.
            fx.copy(lds_atom, src, dst, m0=fx.Int32(512) if value == "constant" else m0 + 4096)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RegionWarning)
        with pytest.raises(Exception) as error:
            _compile(body)
    assert str(error.value).count(T6) == 1


def test_m0_outside_every_region_is_refused(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        fx.copy(lds_atom, src, dst, m0=fx.Int32(512))

    with pytest.raises(Exception) as error:
        _compile(body)
    assert str(error.value).count(T6) == 1


def test_write_read_only_as_another_operand_is_dropped(arch):
    def body(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, soffset=m0)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        compiled = _compile(body)
    texts = [str(w.message) for w in seen if issubclass(w.category, RegionWarning)]
    assert texts.count(T4) == 1
    assert "m0" not in _region(compiled)


def _lds_tile():
    return fx.make_view(
        fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, 2, 4), fx.Int32(256)), fx.make_layout((1, 4), (4, 1))
    )


@pytest.mark.parametrize("dst", ["element", "buffer view"])
def test_write_m0_of_no_lds_view_is_refused(arch, dst):
    def body(lds_atom, other_atom, src, view, make_dst):
        with fx.region("loads", mode="manual"):
            fx.rocdl.write_m0(_lds_tile()[1] if dst == "element" else src)

    with pytest.raises(Exception) as error:
        _compile(body)
    assert str(error.value).count(T7) == 1


def test_slice_of_an_lds_tile_is_a_view(arch):
    def body(lds_atom, other_atom, src, view, make_dst):
        dst = fx.slice(_lds_tile(), (None, 1))
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))

    assert _region(_compile(body))["m0"] == {"written": 1, "recopied": 0}


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
def test_write_m0_of_a_view_of_several_atoms_is_refused(arch):
    def body(lds_atom, other_atom, src, view, make_dst):
        dst = fx.slice(_lds_tile(), (0, None))  # four values: four loads into LDS, one M0
        with fx.region("loads", mode="manual"):
            m0 = fx.rocdl.write_m0(dst)
            fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))

    with pytest.raises(Exception) as error:
        _compile(body, width=4)
    assert str(error.value).count(T8) == 1, str(error.value)


def test_a_view_of_several_atoms_without_m0_compiles(arch):
    def body(lds_atom, other_atom, src, view, make_dst):
        with fx.region("loads", mode="manual"):
            fx.copy(lds_atom, src, fx.slice(_lds_tile(), (0, None)), soffset=fx.Int32(0))

    assert _code_object(_compile(body, width=4))  # each load writes M0 itself
