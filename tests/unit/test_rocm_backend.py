# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Unit tests for the ROCm backend (RocmBackend) that do not require GPU
execution or the external LLVM toolchain."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.backends.rocm import RocmBackend, _normalize_waves_per_eu, amdgpu_triple
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.rocdl.experimental import sched_agpr

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


# ──────────────────────────────────────────────────────────────
# target triple
# ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("arch", "triple"),
    [
        ("gfx906", "amdgpu9.06-amd-amdhsa"),
        ("gfx90a", "amdgpu9.0a-amd-amdhsa"),
        ("gfx942", "amdgpu9.42-amd-amdhsa"),
        ("gfx950", "amdgpu9.50-amd-amdhsa"),
        ("gfx1100", "amdgpu11.00-amd-amdhsa"),
        ("gfx1101", "amdgpu11.01-amd-amdhsa"),
        ("gfx1102", "amdgpu11.02-amd-amdhsa"),
        ("gfx1103", "amdgpu11.03-amd-amdhsa"),
        ("gfx1150", "amdgpu11.50-amd-amdhsa"),
        ("gfx1151", "amdgpu11.51-amd-amdhsa"),
        ("gfx1152", "amdgpu11.52-amd-amdhsa"),
        ("gfx1153", "amdgpu11.53-amd-amdhsa"),
        ("gfx1201", "amdgpu12.01-amd-amdhsa"),
        ("gfx1250", "amdgpu12.50-amd-amdhsa"),
        ("gfx1250-strict", "amdgpu12.50s-amd-amdhsa"),
    ],
)
def test_rocm_target_triple_carries_subarch(arch, triple):
    assert amdgpu_triple(arch) == triple
    backend = RocmBackend(RocmBackend.make_target(arch))
    assert f'triple = "{triple}"' in backend.gpu_module_targets(compile_hints={})[0]


def test_rocm_target_triple_rejects_unknown_arch():
    with pytest.raises(ValueError, match="target triple"):
        amdgpu_triple("sm_90")


# ──────────────────────────────────────────────────────────────
# waves_per_eu validation
# ──────────────────────────────────────────────────────────────


def test_rocm_lower_wpe_preserves_source_default_and_overrides_kernel_entries():
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    src = r"""module {
      gpu.module @m {
        gpu.func @a() kernel attributes {
          rocdl.waves_per_eu = 1 : i32,
          passthrough = [["keep", "yes"]]
        } { gpu.return }
        gpu.func @b() kernel attributes {
          passthrough = [["amdgpu-waves-per-eu", "1,1"]]
        } { gpu.return }
        gpu.func @helper() { gpu.return }
      }
    }"""

    with ir.Context() as ctx, ir.Location.unknown(ctx):
        ctx.load_all_available_dialects()
        baseline = ir.Module.parse(src)
        baseline_asm = str(baseline)
        backend.lower_compile_hints(baseline, compile_hints={"waves_per_eu": 0})
        assert str(baseline) == baseline_asm

        module = ir.Module.parse(src)
        backend.lower_compile_hints(module, compile_hints={"waves_per_eu": 2})
        funcs = {
            ir.StringAttr(op.attributes["sym_name"]).value: str(op)
            for op in module.body.operations[0].regions[0].blocks[0].operations
            if op.operation.name == "gpu.func"
        }

    for name in ("a", "b"):
        assert 'rocdl.waves_per_eu = "2"' in funcs[name]
    assert '"keep", "yes"' in funcs["a"]
    assert "rocdl.waves_per_eu" not in funcs["helper"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, None),
        (2, "2"),
        ((1, 1), "1,1"),
        ((0, 3), "0,3"),
        ("1,1", "1,1"),
        ("3", "3"),
        (" 1 , 2 ", "1,2"),
    ],
)
def test_normalize_waves_per_eu_valid(value, expected):
    assert _normalize_waves_per_eu(value) == expected


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (True, TypeError),
        (-1, ValueError),
        ((1, 2, 3), TypeError),
        ((2, 1), ValueError),
        ((-1, 1), ValueError),
        ("2,1", ValueError),
        ("abc", ValueError),
        ("-1", ValueError),
        ("1,2,3", ValueError),
    ],
)
def test_rocm_lower_wpe_rejects_invalid_values(value, error):
    backend = RocmBackend(RocmBackend.make_target("gfx942"))

    with ir.Context() as ctx, ir.Location.unknown(ctx):
        module = ir.Module.create()
        with pytest.raises(error, match="waves_per_eu"):
            backend.lower_compile_hints(module, compile_hints={"waves_per_eu": value})


@pytest.mark.parametrize(
    ("arch", "expect_chipset", "expect_chip"),
    [
        ("gfx1250", "gfx1250", "gfx1250"),
        ("gfx1250-strict", "gfx1250", "gfx1250-strict"),
    ],
)
def test_pipeline_strips_chipset_suffix_but_keeps_llvm_chip(arch, expect_chipset, expect_chip):
    """convert-gpu-to-rocdl needs bare gfxNNNN; the gpu.module target keeps full arch."""
    backend = RocmBackend(RocmBackend.make_target(arch))
    fragments = backend.pipeline_fragments(compile_hints={})
    joined = ",".join(fragments)
    assert f"convert-gpu-to-rocdl{{chipset={expect_chipset} " in joined
    assert f'chip = "{expect_chip}"' in backend.gpu_module_targets(compile_hints={})[0]
    # Suffix must not leak into the MLIR chipset option.
    assert "chipset=gfx1250-strict" not in joined


@flyc.kernel
def _swap_vector_rows_kernel(src: fx.Pointer, dst: fx.Pointer):
    off = fx.thread_idx.x * 4
    rows = fx.Vector((src + off).load(fx.Vector.make_type(4, fx.Float32)), (4,), fx.Float32).reshape((2, 2))
    (dst + off).store(rows[1, None].shuffle(rows[0, None], [0, 1, 2, 3]))


@flyc.jit
def _swap_vector_rows(src: fx.Pointer, dst: fx.Pointer):
    _swap_vector_rows_kernel(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))


def test_pipeline_lowers_vector_row_indexing(monkeypatch, tmp_path):
    """Row indexing goes through an n-D vector.shape_cast, which convert-vector-to-llvm expands into
    an insert chain seeded with ub.poison; the pipeline must still lower that ub.poison."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    null = flyc.from_c_void_p(fx.Float32, 0)
    flyc.compile(_swap_vector_rows, null, null, compile_only=True)


def _agpr_place(regnum):
    @flyc.kernel
    def kernel(src: fx.Pointer, dst: fx.Pointer):
        tid = fx.thread_idx.x
        a = fx.Vector((src + tid * 8).load(fx.Vector.make_type(8, fx.BFloat16)), (8,), fx.BFloat16)
        acc = _rocdl.mfma_f32_16x16x32_bf16(fx.T.vec(4, fx.T.f32), [a, a, fx.full(4, 0.0, fx.Float32), 0, 0, 0])
        (dst + tid * 4).store(sched_agpr(acc, regnum))

    @flyc.jit
    def launch(src: fx.Pointer, dst: fx.Pointer):
        # 512 threads force two waves per EU, where a zero AGPR budget leaves nothing to place.
        kernel(src, dst).launch(grid=(1, 1, 1), block=(512, 1, 1))

    return launch


@pytest.mark.parametrize("regnum", [0, None])
def test_agpr_placement_compiles_at_two_waves_per_eu(regnum, monkeypatch, tmp_path):
    """The attributor must count sched.agpr placements, or it infers amdgpu-agpr-alloc=0 and LLVM
    fails with 'no registers from class available to allocate' (issue #1569)."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    null_bf16 = flyc.from_c_void_p(fx.BFloat16, 0)
    null_f32 = flyc.from_c_void_p(fx.Float32, 0)
    flyc.compile(_agpr_place(regnum), null_bf16, null_f32, compile_only=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_resource_limit_check_runs_only_with_its_hint(enabled):
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    hints = {"check_resource_limits": True} if enabled else {}
    fragments = backend.pipeline_fragments(compile_hints=hints)
    assert ("gpu.module(fly-check-resource-limits)" in fragments) == enabled


def test_annotate_gpu_bounds_runs_before_layout_lowering():
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    fragments = backend.pipeline_fragments(compile_hints={})
    annotate_idx = fragments.index("gpu.module(fly-annotate-gpu-bounds)")
    lowering_idx = fragments.index("fly-layout-lowering")
    assert annotate_idx < lowering_idx
