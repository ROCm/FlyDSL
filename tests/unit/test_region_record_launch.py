# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The skill's ``record_launch.py`` and ``run_arm.py``: a case compiles under the hints of the host wrapper.

A host function enters compile hints (``llvm_options``, fast math, the region
mode) around the launch. A case that records the launch and drops the hints
compiles another build; these tests show the hints are kept up to the compile.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import jit_function
from flydsl.compiler.kernel_function import CompilationContext

SCRIPTS = Path(__file__).resolve().parents[2] / ".claude" / "skills" / "region-modes" / "scripts"

pytestmark = [pytest.mark.skipif(not (SCRIPTS / "record_launch.py").exists(), reason="no region-modes skill scripts")]


def _script(name):
    spec = importlib.util.spec_from_file_location(f"region_skill_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


record_launch = _script("record_launch").record_launch
HINTS = {"fast_fp_math": True, "llvm_options": {"enable-post-misched": True}}


def _closure_host(launcher):
    """A host function whose launcher is a free variable, called under the hints it sets."""

    def host(x, y, scale=1):
        with CompilationContext.compile_hints(HINTS):
            launcher(x + 1, y, scale=scale)
        return "launched"

    return host


def test_a_closure_launch_is_recorded_with_its_hints_and_replayed_under_them():
    seen = []

    def launcher(*args, **kwargs):
        seen.append((args, kwargs, dict(CompilationContext.get_compile_hints())))

    host = _closure_host(launcher)
    with CompilationContext.compile_hints({"waves_per_eu": 2}):  # what the caller entered is kept too
        launch = record_launch(host, "launcher", 1, "y", scale=3)
    assert seen == []  # the recorder ends the host function at the launch
    assert (launch.callee, launch.args, launch.kwargs) == (launcher, (2, "y"), {"scale": 3})
    assert launch.hints == dict(HINTS, waves_per_eu=2)
    # The binding is the launcher again: the host function launches as before.
    assert host(1, "y") == "launched" and seen.pop()[2] == HINTS
    assert CompilationContext.get_compile_hints() == {}
    launch()
    assert seen == [((2, "y"), {"scale": 3}, dict(HINTS, waves_per_eu=2))]
    assert CompilationContext.get_compile_hints() == {}


def test_a_launch_through_a_module_global_dispatcher_gives_the_launcher_its_first_argument():
    module = types.ModuleType("shipped_kernel")
    exec(
        "def host(x):\n"
        "    with CompilationContext.compile_hints(HINTS):\n"
        "        _run_compiled(launcher, x, x + 1)\n",
        module.__dict__,
    )

    def run_compiled(exe, *args):
        raise AssertionError("not called while recording")

    module.__dict__.update(CompilationContext=CompilationContext, HINTS=HINTS, _run_compiled=run_compiled, launcher="L")
    launch = record_launch(module.host, "_run_compiled", 4)
    assert (launch.callee, launch.args) == (run_compiled, ("L", 4, 5))
    assert module._run_compiled is run_compiled
    launch = launch.through()
    assert (launch.callee, launch.args, launch.hints) == ("L", (4, 5), HINTS)


def test_every_keyword_reaches_the_host_function():
    seen = []

    def launcher(*args, **kwargs):
        seen.append(kwargs)

    def host(host_fn, name, through):
        launcher(host_fn=host_fn, name=name, through=through)

    launch = record_launch(host, "launcher", host_fn=1, name=2, through=3)
    assert launch.kwargs == {"host_fn": 1, "name": 2, "through": 3} and seen == []


def test_a_host_function_that_does_not_launch_or_fails_leaves_the_binding_as_it_was():
    def launcher(*args):
        pass

    def quiet(x):
        return x and launcher

    with pytest.raises(RuntimeError, match="returned without calling 'launcher'"):
        record_launch(quiet, "launcher", 0)
    assert quiet(1) is launcher

    def failing(x):
        raise KeyError(x)
        launcher(x)

    with pytest.raises(KeyError):
        record_launch(failing, "launcher", 0)
    assert failing.__closure__[0].cell_contents is launcher
    with pytest.raises(LookupError, match="has no free variable or module global 'nothing'"):
        record_launch(quiet, "nothing", 0)


# ──────────────────────────────────────────────────────────────
# Up to the compile: the hints change what is compiled
# ──────────────────────────────────────────────────────────────


@flyc.kernel
def _kernel(a: fx.Int64, n: fx.Int32):
    with fx.region("body"):  # mode not written: the kernel's, which the region_mode hint sets
        fx.rocdl.s_waitcnt(vmcnt=0)


@flyc.jit
def _launch(a: fx.Int64, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    _kernel(a, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def _host(a, n):
    with CompilationContext.compile_hints({"region_mode": "manual"}):
        _launch(a, n)


def _environment(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_DUMP_IR", "COMPILE_ONLY"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_region_begin"), reason="LLVM without the region markers")
def test_the_recorded_hints_reach_the_compile(monkeypatch, tmp_path):
    _environment(monkeypatch, tmp_path)
    modes = []
    real = jit_function.MlirCompiler.prepare.__func__

    def prepare(cls, module, **kwargs):
        asm, config = real(cls, module, **kwargs)
        (kernel,) = config.region_kernels.values()
        modes.append([entry["mode"] for entry in kernel["regions"]])
        return asm, config

    monkeypatch.setattr(jit_function.MlirCompiler, "prepare", classmethod(prepare))
    launch = record_launch(sys.modules[__name__]._host, "_launch", 0, 5)
    assert launch.callee is _launch and launch.hints == {"region_mode": "manual"}
    with CompilationContext.compile_hints(launch.hints):
        flyc.compile(launch.callee, *launch.args, compile_only=True)
    _launch._mem_cache.clear()
    flyc.compile(launch.callee, *launch.args, compile_only=True)  # without them: another build
    assert modes == [["manual"], ["auto"]]


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_region_begin"), reason="LLVM without the region markers")
def test_run_arm_compiles_a_case_under_the_hints_it_returns(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    _environment(monkeypatch, tmp_path)
    # run_arm.py sets these and replaces the compile with a counting one: restored at the end of the test.
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("COMPILE_ONLY", "0")
    monkeypatch.setattr(jit_function.MlirCompiler, "compile", jit_function.MlirCompiler.compile)
    monkeypatch.setattr(sys, "path", list(sys.path))
    case = tmp_path / "hinted_case.py"
    case.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        f"sys.path.insert(0, {str(SCRIPTS)!r})\n"
        "from record_launch import record_launch\n"
        "import test_region_record_launch as t\n"
        "JIT = t._launch\n"
        "def make_inputs(seed=0):\n"
        "    launch = record_launch(t._host, '_launch', 0, 5)\n"
        "    return {'args': launch.args, 'hints': launch.hints}\n"
        "def output(inputs):\n"
        "    raise AssertionError('compile only')\n"
    )
    out = tmp_path / "arm"
    run_arm = _script("run_arm")
    monkeypatch.setitem(sys.modules, "hinted_case", None)
    assert run_arm.main(["--case", f"file:{case}", "--out", str(out), "--compile-only", "--no-listing"]) == 0
    result = json.loads((out / "result.json").read_text())
    assert result["compile_hints"] == {"region_mode": "manual"}
    (report,) = (out / "regions").glob("*.regions.json")
    report = json.loads(report.read_text())
    assert report["kernel_mode"] == "manual"
    assert [entry["mode"] for entry in report["regions"] if entry.get("name") == "body"] == ["manual"]
