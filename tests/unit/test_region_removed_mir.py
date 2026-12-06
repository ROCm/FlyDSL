# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""A machine instruction written in a manual region that is in no emitted instruction is a finding.

Compile-only (host tensors are compile placeholders), so no device is needed.
"""

import warnings

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl.compiler import region_report as rr
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH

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


@pytest.fixture(autouse=True)
def _compile_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)


def _compile(case, mode="manual"):
    """Two values of the region are stored; ``case`` adds what is not."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        a = fx.Int32(A[tid])
        with fx.region("body", mode=mode):
            if case == "unused":
                fx.rocdl.mir("V_ADD_U32_e64", a, a, type=fx.Int32)
            if case == "unused_side_effects":
                fx.rocdl.mir("V_MUL_LO_U32_e64", a, a, type=fx.Int32, side_effects=True)
            one = fx.rocdl.mir("V_SUB_U32_e64", a, tid, type=fx.Int32)
            opcode = "V_SUB_U32_e64" if case == "twice" else "V_ADD_U32_e64"
            two = fx.rocdl.mir(opcode, a, tid, type=fx.Int32)
        C[tid] = one + two

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(512, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def _removed_lines(case, mode="manual"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = _compile(case, mode)
    (report,) = compiled.region_reports().values()
    found = [str(w.message) for w in caught if issubclass(w.category, rr.RegionWarning)]
    return [line for line in rr.format_report(report).splitlines() if ": removed: the fx.rocdl.mir" in line], found


def _line_of(code: str) -> int:
    """The line of this file that holds ``code``: the line a message names."""
    with open(__file__) as source:
        return next(n for n, text in enumerate(source, 1) if code in text)


@pytest.mark.parametrize(
    "case, opcode, code",
    [
        ("unused", "V_ADD_U32_e64", '"V_ADD_U32_e64", a, a,'),
        ("twice", "V_SUB_U32_e64", "two = fx.rocdl.mir("),
    ],
)
def test_a_pure_machine_instruction_the_compiler_dropped_is_named_with_its_line(case, opcode, code):
    """Deleted for an unused result, or merged into an identical one, before LLVM got it."""
    named = f'the fx.rocdl.mir("{opcode}") at test_region_removed_mir.py:{_line_of(code)} is in no emitted'
    lines, found = _removed_lines(case)
    assert len(lines) == 1 and named in lines[0], lines
    assert len(found) == 1 and lines[0] in found[0] and "fix: use its result" in found[0]


def test_an_unused_machine_instruction_with_side_effects_is_one_line():
    """LLVM's record of it, and no second one from the front end's count."""
    lines, found = _removed_lines("unused_side_effects")
    assert len(lines) == 1 and "(llvm.amdgcn.fly.mir.se.i32)" in lines[0], lines
    assert len(found) == 1 and found[0].count(": removed: ") == 1


def test_a_region_that_keeps_every_machine_instruction_has_no_line():
    assert _removed_lines("kept") == ([], [])


def test_an_auto_region_is_the_compilers_to_change():
    lines, found = _removed_lines("twice", mode="auto")
    assert not found, found
