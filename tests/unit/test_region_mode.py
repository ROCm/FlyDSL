# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The ``region_mode`` compile hint: a kernel's default region mode.

``"auto"`` adds nothing to the compile; a manual region with placed values runs
as its auto build on the device.
"""

import warnings

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir._mlir_libs._mlirDialectsLLVM import translate_module_to_llvmir
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler.backends.rocm import REGION_MODE_ATTR, RocmBackend
from flydsl.compiler.jit_function import _create_mlir_context, _pipeline_fragments_for_mode
from flydsl.experimental import register_allocation as reg
from tests.unit.region_support import needs_region_modes

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

_MODULE = """module attributes {gpu.container_module} {
  gpu.module @m {
    gpu.func @k() kernel { gpu.return }
    gpu.func @helper() { gpu.return }
  }
}"""


def _llvm_ir_with_hints(compile_hints: dict) -> str:
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    with _create_mlir_context() as ctx:
        module = ir.Module.parse(_MODULE, context=ctx)
        backend.lower_compile_hints(module, compile_hints=compile_hints)
        pre_binary, _ = backend.external_binary_pipeline_fragments(compile_hints={})
        PassManager.parse(f"builtin.module({','.join(pre_binary)})", ctx).run(module.operation)
        return translate_module_to_llvmir(module.body.operations[0].operation)


@pytest.mark.parametrize("hints", [{}, {"region_mode": "auto"}])
def test_auto_adds_nothing(hints):
    """The default mode must compile exactly as before the hint existed."""
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    assert REGION_MODE_ATTR not in _llvm_ir_with_hints(hints)
    assert backend.required_llvm_options(compile_hints=hints) == {}
    cfg = _pipeline_fragments_for_mode(backend, compile_hints=hints)
    assert cfg.llvm_opts is None
    assert cfg.required_llvm_opts == ()
    # No region report is asked for either: nothing of the region path runs.
    with _create_mlir_context() as ctx:
        module = ir.Module.parse(_MODULE, context=ctx)
        assert backend.region_kernels(module, compile_hints=hints) == {}
        assert backend.required_llvm_options(module, compile_hints=hints) == {}


try:
    import torch
except ImportError:
    torch = None

_needs_device = pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="CUDA/ROCm not available")


# ──────────────────────────────────────────────────────────────
# Device: a fx.region, against the auto build
# ──────────────────────────────────────────────────────────────

_N = 64  # lanes; A holds 2 * _N values


def _region_launch(body):
    """A launch of one work-group of ``_N`` lanes whose kernel is ``body(A, C, tid)``."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        body(A, C, fx.thread_idx.x)

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(_N, 1, 1), stream=stream)

    return launch


def _placed_body(mode):
    """Two placed loads and a sum that is not symmetric in them, in a region of ``mode``."""

    def body(A, C, tid):
        with fx.region("body", mode=mode):
            x = reg.rocdl.VGPR32[40](A[tid])
            y = reg.rocdl.VGPR32[41](A[tid + _N])
            C[tid] = x * 3 - y

    return body


def _run_region(body):
    """Runs the kernel on distinct, nonzero integers; a region warning fails the run."""
    a = torch.arange(2 * _N, dtype=torch.int32, device="cuda") * 7 + 3
    c = torch.zeros(_N, dtype=torch.int32, device="cuda")
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        compiled = flyc.compile(
            _region_launch(body),
            flyc.from_c_void_p(fx.Int32, a.data_ptr()),
            flyc.from_c_void_p(fx.Int32, c.data_ptr()),
            torch.cuda.current_stream(),
        )
    torch.cuda.synchronize()
    return a.cpu(), c.cpu(), compiled.region_reports()


@_needs_device
@pytest.mark.l2_device
@needs_region_modes
def test_manual_region_with_placed_values_runs_as_its_auto_build(monkeypatch, rocm_arch):
    if rocm_arch.split(":", 1)[0] not in ("gfx942", "gfx950"):
        pytest.skip(f"the placed-load assembly check requires gfx942 or gfx950, got {rocm_arch}")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    a, auto_out, _ = _run_region(_placed_body("auto"))
    _, manual_out, reports = _run_region(_placed_body("manual"))
    assert torch.equal(auto_out, a[:_N] * 3 - a[_N:])
    assert torch.equal(manual_out, auto_out)
    (report,) = reports.values()
    assert report["status"] == "ok"
    (region,) = report["regions"]
    assert (region["mode"], region["status"]) == ("manual", "ok")
    # The loads go into the placed registers.
    loads = [rec["asm"] for rec in region["listing"] if rec["asm"].startswith("global_load_dword ")]
    assert [asm.split()[1] for asm in loads] == ["v40,", "v41,"]
