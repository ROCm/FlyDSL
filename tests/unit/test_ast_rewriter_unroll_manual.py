# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.range(unroll=)`` in manual code: the loop is kept as written, and a ``RegionWarning`` says so.

Compile-only (host buffers stand for the arguments), so no device is needed.
"""

import hashlib
import warnings
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.region_report import RegionWarning

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

ARCHES = ["gfx942", "gfx950"]


def _text(given):
    return (
        f'fx.range({given}) is written in "manual" code (the kernel\'s region_mode, or the enclosing fx.region), '
        f"where loops are emitted as written: the loop is not unrolled and {given} has no effect. fix: drop {given}, "
        "or write the copies of the body yourself, for example with range_constexpr"
    )


@pytest.fixture
def arch(request, monkeypatch, tmp_path):
    """The architecture a test compiles for, with a JIT cache of each compile its own and no region switch."""
    name = getattr(request, "param", "gfx942")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", name)
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)
    return name, monkeypatch, tmp_path, iter(range(1000))


def _compile(arch, where, unroll=-1, full=False, trip=None):
    """Compile a kernel with one loop over ``trip`` (``None``: a runtime count) placed by ``where``.

    Returns ``(sha1 of the code object, the RegionWarning texts with their lines)``.
    """
    _name, monkeypatch, tmp_path, counter = arch
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / f"cache{next(counter)}"))

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer, n: fx.Int32):
        tid = fx.thread_idx.x
        acc = A[tid]
        if fx.const_expr(where == "region"):
            with fx.region("r", mode="manual"):
                for i in fx.range(0, n if fx.const_expr(trip is None) else trip, 1, unroll=unroll, unroll_full=full):
                    acc = acc + A[tid + i] * acc
        elif fx.const_expr(where == "auto"):
            with fx.region("r", mode="auto"):
                for i in fx.range(0, n, 1, unroll=unroll, unroll_full=full):
                    acc = acc + A[tid + i] * acc
        elif fx.const_expr(where == "body"):
            for i in fx.range(0, n, 1, unroll=unroll, unroll_full=full):
                with fx.region("r", mode="manual"):
                    acc = acc + A[tid + i] * acc
        else:  # "outside" and "kernel": no region
            for i in fx.range(0, n if fx.const_expr(trip is None) else trip, 1, unroll=unroll, unroll_full=full):
                acc = acc + A[tid + i] * acc
        C[tid] = acc

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    hints = {"region_mode": "manual"} if where == "kernel" else {}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with CompilationContext.compile_hints(hints):
            compiled = flyc.compile(launch, ptr, ptr, 8, compile_only=True)
    (binary,) = compiled.binaries().values()
    found = [(str(w.message), Path(w.filename).name, w.lineno) for w in seen if issubclass(w.category, RegionWarning)]
    return hashlib.sha1(binary).hexdigest(), found


def _loop_lines():
    lines = Path(__file__).read_text().splitlines()
    return [n for n, text in enumerate(lines, 1) if text.strip().startswith("for i in fx.range(0, n")]


@pytest.mark.parametrize("arch", ARCHES, indirect=True)
@pytest.mark.parametrize("where", ["region", "kernel"])
def test_unroll_in_manual_code_has_no_effect_and_warns_once_at_the_loop(arch, where):
    plain, none_seen = _compile(arch, where)
    unrolled, seen = _compile(arch, where, unroll=4)
    assert unrolled == plain  # what the warning says: the request changes nothing
    assert none_seen == []
    # The loop of the region branch is the first one written, the one outside every region the last.
    line = _loop_lines()[0 if where == "region" else -1]
    assert seen == [(_text("unroll=4"), Path(__file__).name, line)]


@pytest.mark.parametrize("where", ["region", "kernel"])
def test_unroll_full_in_manual_code_warns(arch, where):
    plain, _ = _compile(arch, where, trip=8)
    unrolled, seen = _compile(arch, where, full=True, trip=8)
    assert unrolled == plain
    assert [text for text, _file, _line in seen] == [_text("unroll_full=True")]


@pytest.mark.parametrize("where", ["outside", "auto", "body"])
def test_no_warning_outside_manual_code(arch, where):
    _sha, seen = _compile(arch, where, unroll=4)
    assert seen == []


def test_unroll_outside_manual_code_changes_the_code(arch):
    """The positive control of the equality above: the same request outside a region does unroll."""
    assert _compile(arch, "outside", unroll=4)[0] != _compile(arch, "outside")[0]


def test_unroll_1_asks_for_what_manual_code_gets_and_is_not_warned(arch):
    assert _compile(arch, "region", unroll=1)[1] == []
