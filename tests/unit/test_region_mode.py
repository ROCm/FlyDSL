# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The ``region_mode`` compile hint: a kernel's default region mode.

``"manual"`` must reach LLVM as the function attribute ``amdgpu-fly-region-mode``
together with the LLVM switch that makes LLVM honour it, and must fail instead
of silently compiling in ``"auto"`` order when that switch does not exist.
"""

import warnings

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl._mlir._mlir_libs._mlirDialectsLLVM import translate_module_to_llvmir
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler.backends.rocm import (
    REGION_MODE_ATTR,
    REGION_MODES_LLVM_SWITCH,
    RocmBackend,
    kernel_region_mode,
)
from flydsl.compiler.jit_function import _artifact_cache_key, _create_mlir_context, _pipeline_fragments_for_mode
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.llvm_options import internal_llvm_options, llvm_options
from flydsl.experimental import register_allocation as reg
from flydsl.runtime.device import get_rocm_arch

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

_MODULE = """module attributes {gpu.container_module} {
  gpu.module @m {
    gpu.func @k() kernel { gpu.return }
    gpu.func @helper() { gpu.return }
  }
}"""


def _has_region_modes_switch() -> bool:
    """True when the linked LLVM carries the region-modes extension."""
    try:
        # The setter returns the previous value, so this restores what it read.
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
        return True
    except RuntimeError:
        return False


def _llvm_ir_with_hints(compile_hints: dict) -> str:
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    with _create_mlir_context() as ctx:
        module = ir.Module.parse(_MODULE, context=ctx)
        backend.lower_compile_hints(module, compile_hints=compile_hints)
        pre_binary, _ = backend.external_binary_pipeline_fragments(compile_hints={})
        PassManager.parse(f"builtin.module({','.join(pre_binary)})", ctx).run(module.operation)
        return translate_module_to_llvmir(module.body.operations[0].operation)


def test_region_mode_values():
    assert kernel_region_mode({}) == "auto"
    assert kernel_region_mode({"region_mode": "auto"}) == "auto"
    assert kernel_region_mode({"region_mode": "manual"}) == "manual"
    # "exact" is no mode any more, and what replaces it is not a kernel's to set.
    with pytest.raises(ValueError, match='the region_mode hint: the switch value "exact" is gone') as gone:
        kernel_region_mode({"region_mode": "exact"})
    assert '    mode="manual", compiler="check"' in str(gone.value).splitlines()
    with pytest.raises(ValueError, match="'check' is a compiler level"):
        kernel_region_mode({"region_mode": "check"})
    with pytest.raises(ValueError, match='must be "auto" or "manual"'):
        kernel_region_mode({"region_mode": "Manual"})
    # The hint is the one switch of a compile, in the grammar of FLYDSL_REGION_MODE: the kernel's mode is its "*".
    assert kernel_region_mode({"region_mode": "*=manual,mma=auto"}) == "manual"
    assert kernel_region_mode({"region_mode": "mma=manual"}) == "auto"
    with pytest.raises(TypeError, match=r"region_modes is gone") as gone:
        kernel_region_mode({"region_mode": "manual", "region_modes": {"mma": "auto"}})
    assert '    region_mode="mma=auto"' in str(gone.value).splitlines()


def test_manual_reaches_llvm_as_function_attribute():
    llvm_ir = _llvm_ir_with_hints({"region_mode": "manual"})
    assert f'"{REGION_MODE_ATTR}"="manual"' in llvm_ir
    # Kernel entries only: one function carries it, the device helper does not.
    assert llvm_ir.count(REGION_MODE_ATTR) == 1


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


def test_manual_turns_the_llvm_switch_on():
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    hints = {"region_mode": "manual", "llvm_options": {"enable-post-misched": False}}
    # A kernel that is checked is compiled with the register plan on as well, read by the checker,
    # with regions that may hold branches, loops and other regions, and with the access rule.
    switches = {
        REGION_MODES_LLVM_SWITCH: True,
        "amdgpu-fly-regplan": True,
        "amdgpu-fly-region-plan": True,
        "amdgpu-fly-region-spans": True,
        "amdgpu-fly-region-accesses": True,
    }
    assert backend.required_llvm_options(compile_hints=hints) == switches
    cfg = _pipeline_fragments_for_mode(backend, compile_hints=hints)
    assert cfg.llvm_opts == {"enable-post-misched": False, **switches}
    assert cfg.required_llvm_opts == tuple(switches)
    # The switch the hint needs wins over the same key set for FlyDSL's own tests.
    with internal_llvm_options({REGION_MODES_LLVM_SWITCH: False}):
        manual = {"region_mode": "manual"}
        assert _pipeline_fragments_for_mode(backend, compile_hints=manual).llvm_opts == switches


def test_manual_kernel_must_be_confirmed_by_a_region_report():
    """The report is the proof that LLVM ran its region path: a manual kernel entry needs one."""
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    with _create_mlir_context() as ctx:
        module = ir.Module.parse(_MODULE, context=ctx)
        kernels = backend.region_kernels(module, compile_hints={"region_mode": "manual"})
        cfg = _pipeline_fragments_for_mode(backend, compile_hints={"region_mode": "manual"}, module=module)
    assert list(kernels) == ["k"]
    assert kernels["k"]["mode"] == "manual" and kernels["k"]["regions"] == []
    assert cfg.region_kernels == kernels and cfg.region_report_opt == "amdgpu-fly-region-report"


def test_mode_is_part_of_the_cache_key():
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    keys = set()
    for hints in ({}, {"region_mode": "manual"}):
        with _create_mlir_context() as ctx:
            module = ir.Module.parse(_MODULE, context=ctx)
            backend.lower_compile_hints(module, compile_hints=hints)
            asm = module.operation.get_asm()
        keys.add(_artifact_cache_key(asm, _pipeline_fragments_for_mode(backend, compile_hints=hints), backend))
    assert len(keys) == 2


def test_missing_required_llvm_option_is_an_error():
    """Without this, a manual kernel on an LLVM without the extension would compile in auto order."""
    name = "this-option-does-not-exist-xyz"
    with pytest.raises(RuntimeError, match="depends on it"):
        with llvm_options({name: True}, required=(name,)):
            pass
    # Not required: the old behaviour, a warning.
    with pytest.warns(RuntimeWarning, match="Unknown LLVM option"):
        with llvm_options({name: True}):
            pass


def test_required_llvm_option_is_set_and_restored():
    before = _mlirDialectsFly.set_llvm_option_bool("enable-post-misched", True)
    try:
        with llvm_options({"enable-post-misched": False}, required=("enable-post-misched",)):
            assert _mlirDialectsFly.set_llvm_option_bool("enable-post-misched", False) is False
        assert _mlirDialectsFly.set_llvm_option_bool("enable-post-misched", True) is True
    finally:
        _mlirDialectsFly.set_llvm_option_bool("enable-post-misched", before)


def test_scheduling_hints_are_rejected_in_a_manual_kernel():
    with _create_mlir_context(), CompilationContext.compile_hints({"region_mode": "manual"}):
        for hint in (fx.rocdl.sched_mfma, fx.rocdl.sched_vmem, fx.rocdl.sched_dsrd, fx.rocdl.sched_dswr):
            with pytest.raises(ValueError, match="scheduling hint"):
                hint(1)
        with pytest.raises(ValueError, match="scheduling hint"):
            fx.rocdl.sched_group_barrier(fx.rocdl.mask_mfma, 1, 0)
        with pytest.raises(ValueError, match="sched_barrier with a mask"):
            fx.rocdl.sched_barrier(fx.rocdl.mask_mfma)


# ──────────────────────────────────────────────────────────────
# Device: a kernel with a loop, in both modes
# ──────────────────────────────────────────────────────────────

try:
    import torch
except ImportError:
    torch = None

_needs_device = pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="CUDA/ROCm not available")

_ROWS, _COLS, _ITERS = 16, 64, 5


@flyc.kernel
def _accumulate_kernel(A: fx.Tensor, C: fx.Tensor, tiled_copy: fx.TiledCopy, n: fx.Int32):
    tid = fx.thread_idx.x
    bid_x, bid_y = fx.block_idx.x, fx.block_idx.y
    tile_mn = tiled_copy.tile_mn

    gA = fx.flat_divide(A, tile_mn)[None, None, bid_x, bid_y]
    gC = fx.flat_divide(C, tile_mn)[None, None, bid_x, bid_y]
    thr_copy = tiled_copy.get_slice(tid)
    thr_gA = thr_copy.partition_S(gA)
    thr_gC = thr_copy.partition_D(gC)
    rA = fx.make_fragment_like(thr_gA)
    rC = fx.make_fragment_like(thr_gC)
    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

    rC.fill(0)
    # The load does not depend on the iteration, so it is written before the
    # loop. Written inside, the compiler would still do it here, and in a manual
    # kernel that is a RegionError naming the load (tests/unit/test_region.py).
    fx.copy(copy_atom, thr_gA, rA)
    for _ in range(n):
        rC.store(rC.load() + rA.load())
        fx.rocdl.sched_barrier(0)  # mask 0 is a plain boundary: allowed in a manual kernel
    fx.copy(copy_atom, rC, thr_gC)


@flyc.jit
def _accumulate(A: fx.Tensor, C: fx.Tensor, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    tiled_copy = fx.make_tiled_copy_tv(
        copy_atom,
        fx.make_ordered_layout((4, 16), order=(1, 0)),
        fx.make_ordered_layout((1, 4), order=(0, 1)),
    )
    tile_m, tile_n = tiled_copy.tile_mn.unpack()
    _accumulate_kernel(A, C, tiled_copy, n).launch(
        grid=(_ROWS // tile_m, _COLS // tile_n, 1), block=(4 * 16, 1, 1), stream=stream
    )


def _run_accumulate(hints: dict):
    torch.manual_seed(0)
    a = torch.randn(_ROWS, _COLS, dtype=torch.float32, device="cuda")
    c = torch.zeros(_ROWS, _COLS, dtype=torch.float32, device="cuda")
    _accumulate._mem_cache.clear()
    with CompilationContext.compile_hints(hints):
        compiled = flyc.compile(_accumulate, a, c, _ITERS, torch.cuda.current_stream())
    torch.cuda.synchronize()
    expected = torch.zeros_like(a)
    for _ in range(_ITERS):
        expected = expected + a
    (binary,) = compiled.binaries().values()
    return c.cpu(), expected.cpu(), binary, compiled.region_reports()


@_needs_device
@pytest.mark.l2_device
@pytest.mark.skipif(not _has_region_modes_switch(), reason="LLVM built without the fly-region-modes extension")
def test_manual_kernel_runs_with_the_same_result_and_a_clean_report(monkeypatch):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    auto_out, expected, _, auto_reports = _run_accumulate({})
    manual_out, _, _, manual_reports = _run_accumulate({"region_mode": "manual"})
    assert torch.equal(auto_out, expected)
    assert torch.equal(manual_out, auto_out)
    # Only the manual kernel is checked, block by block.
    assert auto_reports == {}
    (report,) = manual_reports.values()
    assert report["kernel_mode"] == "manual" and report["status"] == "ok"
    assert report["regions"] and all(block["order"]["result"] == "ok" for block in report["regions"])


@_needs_device
@pytest.mark.l2_device
@pytest.mark.skipif(_has_region_modes_switch(), reason="LLVM carries the fly-region-modes extension")
def test_manual_kernel_fails_without_the_extension(monkeypatch):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    with pytest.raises(RuntimeError, match=REGION_MODES_LLVM_SWITCH):
        _run_accumulate({"region_mode": "manual"})


# ──────────────────────────────────────────────────────────────
# Device: one fx.region per level, against the auto build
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


def _assist_body(mode):
    """Two placed loads and a sum that is not symmetric in them, in a region of ``mode``."""

    def body(A, C, tid):
        with fx.region("body", mode=mode):
            x = reg.rocdl.VGPR32[40](A[tid])
            y = reg.rocdl.VGPR32[41](A[tid + _N])
            C[tid] = x * 3 - y

    return body


def _check_body(A, C, tid):
    """``A[tid] - 2 * tid`` in a check region: the load before it, its wait written by the author."""
    x = A[tid]
    with fx.region("sum", mode="manual", compiler="check"):
        t = fx.rocdl.mir("V_ADD_U32_e64", tid, tid, type=fx.Int32, out=reg.rocdl.VGPR32[20])  # needs no load
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        y = fx.rocdl.mir("V_SUB_U32_e64", x, t, type=fx.Int32, out=reg.rocdl.VGPR32[21])
    C[tid] = y


def _check_auto_body(A, C, tid):
    C[tid] = A[tid] - (tid + tid)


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


def _device_is_not_gfx9() -> bool:
    """False without a device: ``_needs_device`` skips then."""
    return torch is not None and torch.cuda.is_available() and not get_rocm_arch().startswith("gfx9")


@_needs_device
@pytest.mark.l2_device
@pytest.mark.skipif(not _has_region_modes_switch(), reason="LLVM built without the fly-region-modes extension")
def test_assist_region_with_a_register_plan_runs_as_its_auto_build(monkeypatch):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    a, auto_out, _ = _run_region(_assist_body("auto"))
    _, manual_out, reports = _run_region(_assist_body("manual"))
    assert torch.equal(auto_out, a[:_N] * 3 - a[_N:])
    assert torch.equal(manual_out, auto_out)
    (report,) = reports.values()
    assert report["status"] == "ok"
    (region,) = report["regions"]
    assert (region["mode"], region["compiler"], region["status"]) == ("manual", "assist", "ok")
    pins = [item for item in report["plan"] if item["kind"] == "pin"]
    assert sorted(item["got"] for item in pins) == ["v40", "v41"]
    assert {item["result"] for item in pins} == {"honoured"}


@_needs_device
@pytest.mark.l2_device
@pytest.mark.skipif(not _has_region_modes_switch(), reason="LLVM built without the fly-region-modes extension")
@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
@pytest.mark.skipif(_device_is_not_gfx9(), reason="the mir opcode names are gfx9 ones")
def test_check_region_of_mir_lines_runs_as_its_auto_build(monkeypatch):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    a, auto_out, _ = _run_region(_check_auto_body)
    _, check_out, reports = _run_region(_check_body)
    assert torch.equal(auto_out, a[:_N] - 2 * torch.arange(_N, dtype=torch.int32))
    assert torch.equal(check_out, auto_out)
    (report,) = reports.values()
    assert report["status"] == "ok"
    (region,) = report["regions"]
    assert (region["mode"], region["compiler"], region["status"]) == ("manual", "check", "ok")
    assert [(p["asm"], p["origin"]) for p in region["added_lines"]] == [("s_waitcnt vmcnt(0) lgkmcnt(0)", "author")]
    assert {item["result"] for item in report["plan"]} == {"honoured"}
