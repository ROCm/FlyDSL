# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.write_m0`` in a kernel that is manual as a whole (compile hint ``region_mode="manual"``).

Compile-only (host tensors stand for the arguments), so no device is needed.
"""

import warnings

import pytest
from test_region_m0 import ARCHES, T1, _code_object, _compile, _has_region_modes_switch

import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.region_report import RegionWarning

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not _has_region_modes_switch(), reason="LLVM built without the fly-region-modes extension"),
]

MANUAL = {"region_mode": "manual"}


@pytest.fixture
def arch(request, monkeypatch, tmp_path):
    """The architecture a test compiles for, with a JIT cache of its own and no region switch from outside."""
    name = getattr(request, "param", "gfx942")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", name)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)
    return name


def _kernel_written(lds_atom, other_atom, src, dst, make_dst):
    m0 = fx.rocdl.write_m0(dst)
    fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))


def _kernel_not_written(lds_atom, other_atom, src, dst, make_dst):
    fx.copy(lds_atom, src, dst, soffset=fx.Int32(0))


def _region_without_mode(lds_atom, other_atom, src, dst, make_dst):
    with fx.region("loads"):
        m0 = fx.rocdl.write_m0(dst)
        fx.copy(lds_atom, src, dst, m0=m0, soffset=fx.Int32(0))


def _region_not_written(lds_atom, other_atom, src, dst, make_dst):
    with fx.region("loads"):
        fx.copy(lds_atom, src, dst, soffset=fx.Int32(0))


def _compile_with(hints, body):
    with CompilationContext.compile_hints(hints):
        return _compile(body)


def _kernel_region(compiled) -> dict:
    (report,) = compiled.region_reports().values()
    assert report["kernel_mode"] == "manual"
    (region,) = report["regions"]
    return region


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
def test_write_in_a_manual_kernel_is_kept_where_written(arch):
    region = _kernel_region(_compile_with(MANUAL, _kernel_written))
    assert region["m0"] == {"written": 1, "recopied": 0}
    first = [rec["asm"].split()[0] for rec in region["listing"]]
    assert first.index("s_mov_b32", first.index("v_lshlrev_b32_e32")) < first.index("buffer_load_dword")


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
def test_region_without_mode_in_a_manual_kernel_writes(arch):
    report = next(iter(_compile_with(MANUAL, _region_without_mode).region_reports().values()))
    (region,) = [entry for entry in report["regions"] if entry.get("name") == "loads"]
    assert region["m0"] == {"written": 1, "recopied": 0}


@pytest.mark.parametrize(
    "body, without", [(_kernel_written, _kernel_not_written), (_region_without_mode, _region_not_written)]
)
def test_manual_kernel_switched_to_auto_is_the_code_without_m0(arch, monkeypatch, body, without):
    monkeypatch.setenv("FLYDSL_REGION_MODE", "*=auto")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RegionWarning)
        assert _code_object(_compile_with(MANUAL, body)) == _code_object(_compile_with(MANUAL, without))


@pytest.mark.parametrize("hints", [{}, {"region_mode": "auto"}])
def test_write_in_an_auto_kernel_is_still_refused(arch, hints):
    with pytest.raises(ValueError) as error:
        _compile_with(hints, _kernel_written)
    assert str(error.value).count(T1) == 1


def test_written_manual_region_in_a_manual_kernel_matches_the_kernel_form(arch):
    """The same code, manual by the region or by the kernel: one code object."""

    def in_region(lds_atom, other_atom, src, dst, make_dst):
        with fx.region("loads", mode="manual"):
            _kernel_written(lds_atom, other_atom, src, dst, make_dst)

    assert _code_object(_compile_with(MANUAL, _kernel_written)) == _code_object(_compile_with(MANUAL, in_region))
