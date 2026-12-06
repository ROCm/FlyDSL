# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A strict register pin the target cannot hold is refused where it is written."""

import pytest

from flydsl._mlir import ir
from flydsl._mlir.dialects import func
from flydsl.expr.rocdl import experimental
from flydsl.expr.rocdl.experimental import check_register_pin

pytestmark = [pytest.mark.l0_backend_agnostic]


def test_a_vgpr_past_the_256_file_is_refused_with_a_cure():
    with pytest.raises(ValueError) as err:
        check_register_pin("v", 256, 1, "sched_vgpr", arch="gfx942")
    assert "v256" in str(err.value) and "v255" in str(err.value) and "gfx942" in str(err.value)
    assert "fix:" in str(err.value)


def test_a_wide_value_counts_every_register():
    check_register_pin("v", 252, 4, "sched_vgpr", arch="gfx950")
    with pytest.raises(ValueError, match="v252 to v255|v253 to v256"):
        check_register_pin("v", 253, 4, "sched_vgpr", arch="gfx950")


def test_a_target_with_more_vgprs_takes_the_register():
    check_register_pin("v", 512, 1, "sched_vgpr", arch="gfx1250")
    check_register_pin("v", 1020, 4, "sched_vgpr", arch="gfx1250")
    with pytest.raises(ValueError, match="v1023"):
        check_register_pin("v", 1021, 4, "sched_vgpr", arch="gfx1250")


def test_an_agpr_on_a_target_without_accumulation_registers_is_refused():
    for arch in ("gfx1250", "gfx1100", "gfx1201", "gfx1030"):
        with pytest.raises(ValueError, match="no accumulation registers") as err:
            check_register_pin("a", None, 1, "sched_agpr", arch=arch)
        assert "fix:" in str(err.value)


def test_an_agpr_on_a_target_with_them_passes_inside_the_file():
    for arch in ("gfx908", "gfx90a", "gfx942", "gfx950"):
        check_register_pin("a", 252, 4, "sched_agpr", arch=arch)
        with pytest.raises(ValueError, match="past a255"):
            check_register_pin("a", 253, 4, "sched_agpr", arch=arch)


def test_the_last_sgpr_a_pin_can_take_is_per_target():
    for arch, last in (("gfx942", 99), ("gfx950", 99), ("gfx1100", 104), ("gfx1201", 104), ("gfx1250", 104)):
        check_register_pin("s", last, 1, "sched_sgpr", arch=arch)
        with pytest.raises(ValueError, match=f"past s{last}") as err:
            check_register_pin("s", last + 1, 1, "sched_sgpr", arch=arch)
        assert arch in str(err.value) and f"pin at s{last} or below" in str(err.value)


def test_a_wide_sgpr_value_counts_every_register():
    check_register_pin("s", 98, 2, "sched_sgpr", arch="gfx942")
    with pytest.raises(ValueError, match="s99 to s100"):
        check_register_pin("s", 99, 2, "sched_sgpr", arch="gfx942")


def test_a_target_or_a_file_that_was_not_measured_is_not_checked():
    check_register_pin("v", 5000, 1, "sched_vgpr", arch="gfx1101")
    check_register_pin("s", 5000, 1, "sched_sgpr", arch="gfx1101")
    check_register_pin("a", 5000, 1, "sched_agpr", arch="gfx1101")
    check_register_pin("v", 5000, 1, "sched_vgpr", arch="gfx908")
    check_register_pin("s", 5000, 1, "sched_sgpr", arch="gfx90a")
    check_register_pin("s", 5000, 1, "sched_sgpr", arch="gfx1030")


def test_a_pin_without_a_number_only_needs_the_file():
    check_register_pin("v", None, 4, "sched_vgpr", arch="gfx942")


def test_a_target_that_cannot_be_told_is_not_checked(monkeypatch):
    monkeypatch.setattr(experimental, "_target_arch", lambda: "")
    check_register_pin("a", 9999, 1, "sched_agpr")


def _wrapped(fn, monkeypatch, arch=None, **kw):
    """Call ``fn`` on a float argument; with ``arch`` inside a compile context for that target."""
    from flydsl.compiler.kernel_function import CompilationContext

    if arch is not None:
        monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        with ir.Location.unknown(ctx):
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                f = func.FuncOp("t", ir.FunctionType.get([ir.F32Type.get()], [ir.F32Type.get()]))
                with ir.InsertionPoint(f.add_entry_block()):
                    if arch is None:
                        out = fn(f.entry_block.arguments[0], **kw)
                    else:
                        with CompilationContext.create():
                            out = fn(f.entry_block.arguments[0], **kw)
                    func.ReturnOp([out])


def _has_ops():
    from flydsl._mlir.dialects import rocdl

    return all(hasattr(rocdl, n) for n in ("sched_vgpr", "sched_agpr", "sched_sgpr"))


needs_ops = pytest.mark.skipif(not _has_ops(), reason="the sched ops are not in this build")


@needs_ops
def test_a_strict_pin_past_the_file_is_refused_when_compiled_for_gfx942(monkeypatch):
    with pytest.raises(ValueError, match="past v255") as err:
        _wrapped(experimental.sched_vgpr, monkeypatch, "gfx942", regnum=300)
    assert "gfx942" in str(err.value) and "fix:" in str(err.value)
    with pytest.raises(ValueError, match="past s99"):
        _wrapped(experimental.sched_sgpr, monkeypatch, "gfx942", regnum=200)


@needs_ops
def test_the_same_pin_passes_for_a_target_that_has_the_register(monkeypatch):
    _wrapped(experimental.sched_vgpr, monkeypatch, "gfx1250", regnum=300)
    _wrapped(experimental.sched_vgpr, monkeypatch, "gfx942", regnum=255)


@needs_ops
def test_a_strict_agpr_is_refused_when_compiled_for_a_target_without_them(monkeypatch):
    with pytest.raises(ValueError, match="no accumulation registers"):
        _wrapped(experimental.sched_agpr, monkeypatch, "gfx1250")
    _wrapped(experimental.sched_agpr, monkeypatch, "gfx942")


@needs_ops
def test_a_soft_pin_is_not_checked(monkeypatch):
    _wrapped(experimental.sched_vgpr, monkeypatch, "gfx942", regnum=300, soft=True)


@needs_ops
def test_outside_a_compile_nothing_is_refused(monkeypatch):
    # The machine's arch must not decide for IR built by hand or for a build for another target.
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    _wrapped(experimental.sched_vgpr, monkeypatch, None, regnum=512)
    _wrapped(experimental.sched_agpr, monkeypatch, None)
