# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A message about a region names the line of its ``with`` statement beside its name.

Part numbers come from the compiled blocks and cannot be found in the source; the line of the ``with``
can. The line is no part of a lock: an edit above a locked region moves it and the lock still holds.
Compile-only, so no device is needed.
"""

import importlib
import importlib.util
import inspect
from pathlib import Path

import pytest

from flydsl.compiler import region_report as rr

REPO_ROOT = Path(__file__).resolve().parents[2]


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
def clean(monkeypatch, tmp_path):
    """gfx942, a JIT cache of the test's own, no region switch from outside."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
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


def test_the_place_is_no_part_of_the_lock_key():
    region = {"id": 3, "name": "body"}
    report = {"kernel": "k_0", "arch": "gfx942"}
    assert rr.lock_key(report, dict(region, src="gemm.py:120")) == rr.lock_key(report, region)


# ---------------------------------------------------------------------------------------------------------------
# From the source to the message: the line is the one of the ``with`` that was written.


def _test_module(name: str):
    """A test module of this directory, for its kernels: the lines of their ``with`` statements are in that file."""
    return importlib.import_module(name)


def test_a_check_region_warning_names_the_line_of_the_with(clean):
    flydsl, *_ = _compiler()
    base = _test_module("test_region")
    if not hasattr(base.mlir_rocdl, "fly_mir"):
        pytest.skip("needs the fly-machine-op LLVM patch")
    with pytest.warns(flydsl.RegionWarning) as caught:
        base._compile_two_loads("warn", vmcnt=1)
    (text,) = [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    line = _line_of(Path(base.__file__), 'with fx.region("loads"')
    assert f'region "loads" (test_region.py:{line}) (check, bb.0):' in text.splitlines(), text


def test_a_none_region_inside_code_names_the_line_of_its_with_in_the_report(monkeypatch):
    mixed = _test_module("test_region_none_mixed_report")
    if not mixed._has_region_ops():
        pytest.skip("LLVM without the raw-region ops")
    result, _ = mixed._compile(monkeypatch, mixed._both_kinds)
    (report,) = result.region_reports().values()
    path = Path(mixed.__file__)
    (wait,) = report["regions"]
    step, last = report["raw_regions"]
    # The file has other regions of these names: the lines are the ones of the kernel body that was compiled.
    body, first = inspect.getsourcelines(mixed._both_kinds)
    for region, name in ((wait, "wait"), (step, "step"), (last, "last")):
        (line,) = [first + n for n, written in enumerate(body) if f'with fx.region("{name}"' in written]
        assert region["src"] == f"{path.name}:{line}"
    assert (
        f'region "last" ({last["src"]}): none, 1 instructions, 4 bytes, emitted as written'
        in rr.format_report(report).splitlines()
    )


def test_a_lifted_region_names_the_line_of_the_with_in_the_generated_file(monkeypatch, tmp_path):
    lifted = _test_module("test_asm2region")
    if not hasattr(lifted.mlir_rocdl, "fly_mir"):
        pytest.skip("needs the fly-machine-op LLVM patch")
    _, case = lifted._lift(monkeypatch, tmp_path, "gfx942", lifted.FRAGMENT, "frag", "--hazards", "error")
    region = lifted._compile(case, "frag")
    generated = tmp_path / "lifted" / "frag_region.py"
    assert region["src"] == f"frag_region.py:{_line_of(generated, 'with fx.region(name')}"


_LOCKED = """\
import flydsl.expr as fx
import flydsl.compiler as flyc

{above}
@flyc.kernel
def kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    with fx.region("copy", mode="manual", lock=True):
        C[tid] = A[tid]
"""


def _locked_compile(monkeypatch, path: Path, above: str, cache: Path):
    """Writes the kernel module with ``above`` over the kernel, compiles it with a cache of its own: the report and
    the line of the ``with``."""
    path.write_text(_LOCKED.format(above=above))
    line = _line_of(path, "with fx.region")
    spec = importlib.util.spec_from_file_location(f"locked_{len(above)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(cache))
    (report,) = _compile(module.kernel).region_reports().values()
    return report, line


def test_an_edit_above_a_locked_region_moves_its_line_and_keeps_the_lock(clean, monkeypatch):
    _compiler()
    path = clean / "locked.py"
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    first, before = _locked_compile(monkeypatch, path, "", clean / "c1")
    lock = path.with_name("locked.py.regions.lock")
    written = lock.read_bytes()
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    # Lines above the kernel: the region is what it was in the code object, and the lock compares equal.
    second, after = _locked_compile(monkeypatch, path, "# one\n# two\n# three", clean / "c2")
    assert lock.read_bytes() == written and after == before + 2
    assert first["regions"][0]["src"] == f"locked.py:{before}"
    assert second["regions"][0]["src"] == f"locked.py:{after}"


def test_the_hint_for_a_lifted_kernel_reads_a_heading_with_the_line_of_the_with():
    pytest.importorskip("flydsl.experimental.register_allocation")
    spec = importlib.util.spec_from_file_location("asm2kernel_glue_place", REPO_ROOT / "tools" / "asm2kernel_glue.py")
    glue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glue)
    message = """\
region check failed: kernel k_lifted_2
region "B03b" (B03b_region.py:12) (check, bb.2):
  exact: 'v_mov_b32_e32 v6, s3' (added by the compiler) is not an instruction-level op
"""
    assert "--piece-mode B03b=assist" in glue.piece_mode_hint(message, {})
