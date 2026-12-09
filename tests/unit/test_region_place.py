# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A message about a region names the line of its ``with`` statement beside its name.

Part numbers come from the compiled blocks and cannot be found in the source; the line of the ``with``
can. An edit above a region moves the line its report names.
Compile-only, so no device is needed.
"""

import importlib
import importlib.util
from pathlib import Path

import pytest

from flydsl.compiler import region_report as rr


def _line_of(path: Path, text: str) -> int:
    """The line of the one statement of ``path`` that holds ``text``."""
    (line,) = [n for n, written in enumerate(path.read_text().splitlines(), 1) if text in written]
    return line


def _compiler():
    """``(flydsl, flyc, fx, reg, torch)``, or a skip where the build cannot compile a region."""
    torch = pytest.importorskip("torch")
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir._mlir_libs import _mlirDialectsFly
    from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
    from flydsl.experimental import register_allocation as reg

    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
    except RuntimeError:
        pytest.skip("LLVM built without the fly-region-modes extension")
    return flydsl, flyc, fx, reg, torch


@pytest.fixture
def clean(request, monkeypatch, tmp_path):
    """gfx942 (or the architecture a test parametrizes), a JIT cache of the test's own, no region switch from
    outside."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", getattr(request, "param", "gfx942"))
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)
    return tmp_path


def _compile(kernel):
    """Compiles ``kernel(A, C)`` on one block of 64 threads, without a device."""
    _, flyc, fx, _, torch = _compiler()

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


# ---------------------------------------------------------------------------------------------------------------
# The label and the report, from a region table.


def test_the_label_names_the_line_of_the_with_between_name_and_part():
    region = {"id": 3, "name": "body", "part": "1.loop.1", "parts": 4, "src": "gemm.py:120"}
    assert rr._label(region) == 'region "body" (gemm.py:120) part 1.loop.1'
    assert rr._label(dict(region, name=None)) == "region #3 (gemm.py:120) part 1.loop.1"
    # A region whose line is not known keeps the name alone.
    assert rr._label({"id": 3, "name": "body"}) == 'region "body"'


def _report_of_one_region():
    return {
        "kernel": "k_0",
        "arch": "gfx942",
        "regions": [{"id": 3, "mode": "manual", "block": "bb.1", "status": "ok"}],
    }


def test_the_report_gets_the_file_name_and_line_from_the_region_info():
    info = rr.RegionInfo("body", kernel_file="/somewhere/kernels/gemm.py", line=120)
    (region,) = rr.name_report(_report_of_one_region(), {3: info})["regions"]
    # The file name alone, as the other lines of a message name a source line.
    assert region["src"] == "gemm.py:120"


def test_a_kept_report_loses_a_place_the_compile_does_not_know():
    report = _report_of_one_region()
    report["regions"][0]["src"] = "old.py:7"
    (region,) = rr.name_report(report, {3: rr.RegionInfo("body")})["regions"]
    assert "src" not in region


# ---------------------------------------------------------------------------------------------------------------
# From the source to the message: the line is the one of the ``with`` that was written.


_MODULE = """\
import flydsl.expr as fx
import flydsl.compiler as flyc

{above}
@flyc.kernel
def kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    with fx.region("copy", mode="manual"):
        C[tid] = A[tid]
"""


def _compile_module(monkeypatch, path: Path, above: str, cache: Path):
    """Writes the kernel module with ``above`` over the kernel, compiles it with a cache of its own: the report and
    the line of the ``with``."""
    path.write_text(_MODULE.format(above=above))
    line = _line_of(path, "with fx.region")
    spec = importlib.util.spec_from_file_location(f"moved_{len(above)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(cache))
    (report,) = _compile(module.kernel).region_reports().values()
    return report, line


@pytest.mark.parametrize("clean", ["gfx942", "gfx1250"], indirect=True)
def test_an_edit_above_a_region_moves_the_line_its_report_names(clean, monkeypatch):
    _compiler()
    path = clean / "moved.py"
    first, before = _compile_module(monkeypatch, path, "", clean / "c1")
    # Lines above the kernel: the region is on another line.
    second, after = _compile_module(monkeypatch, path, "# one\n# two\n# three", clean / "c2")
    assert after == before + 2
    assert first["regions"][0]["src"] == f"moved.py:{before}"
    assert second["regions"][0]["src"] == f"moved.py:{after}"
