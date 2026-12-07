# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Unit tests for the ROCm backend (RocmBackend) that do not require GPU
execution or the external LLVM toolchain."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.backends.rocm import RocmBackend, _normalize_waves_per_eu
from flydsl.expr.typing import T

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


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
    ("arch", "hint", "expected"),
    [
        (
            "gfx942",
            0,
            {"wpe2": True, "wpe_range": True, "wpe1": False, "unset": False, "explicit": False}
            | {"block512": True, "fwg512": True, "block256_wpe1": False}
            | {"asm_vgpr": True, "asm_agpr": False, "asm_agpr_phys": False},
        ),
        (
            "gfx950",
            0,
            {"wpe2": True, "wpe_range": True, "wpe1": False, "unset": False, "explicit": False}
            | {"block512": True, "fwg512": True, "block256_wpe1": False}
            | {"asm_vgpr": True, "asm_agpr": False, "asm_agpr_phys": False},
        ),
        (
            "gfx950",
            2,
            {"wpe2": True, "wpe_range": True, "wpe1": True, "unset": True, "explicit": False}
            | {"block512": True, "fwg512": True, "block256_wpe1": True}
            | {"asm_vgpr": True, "asm_agpr": False, "asm_agpr_phys": False},
        ),
        (
            "gfx1250",
            2,
            {"wpe2": False, "wpe_range": False, "wpe1": False, "unset": False, "explicit": False}
            | {"block512": False, "fwg512": False, "block256_wpe1": False}
            | {"asm_vgpr": False, "asm_agpr": False, "asm_agpr_phys": False},
        ),
    ],
)
def test_rocm_lower_disables_agprs_at_two_or_more_waves_per_eu(arch, hint, expected):
    backend = RocmBackend(RocmBackend.make_target(arch))
    src = r"""module {
      gpu.module @m {
        gpu.func @wpe2() kernel attributes {rocdl.waves_per_eu = 2 : i32} { gpu.return }
        gpu.func @wpe_range() kernel attributes {rocdl.waves_per_eu = "2,4"} { gpu.return }
        gpu.func @wpe1() kernel attributes {rocdl.waves_per_eu = 1 : i32} { gpu.return }
        gpu.func @unset() kernel { gpu.return }
        gpu.func @block512() kernel attributes {known_block_size = array<i32: 512, 1, 1>} { gpu.return }
        gpu.func @fwg512() kernel attributes {rocdl.flat_work_group_size = "512,512"} { gpu.return }
        gpu.func @block256_wpe1() kernel attributes {
          known_block_size = array<i32: 256, 1, 1>,
          rocdl.waves_per_eu = 1 : i32
        } { gpu.return }
        gpu.func @explicit() kernel attributes {
          rocdl.waves_per_eu = 2 : i32,
          llvm.passthrough = [["amdgpu-agpr-alloc", "64"]]
        } { gpu.return }
        gpu.func @asm_vgpr() kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
          %0 = llvm.inline_asm has_side_effects "v_mov_b32 $0, 0", "=v" : () -> f32
          gpu.return
        }
        gpu.func @asm_agpr() kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
          %0 = llvm.inline_asm has_side_effects "v_accvgpr_write_b32 $0, 0", "=a" : () -> f32
          gpu.return
        }
        gpu.func @asm_agpr_phys() kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
          llvm.inline_asm has_side_effects "v_accvgpr_write_b32 a0, 0", "~{a0}" : () -> ()
          gpu.return
        }
        gpu.func @helper() attributes {rocdl.waves_per_eu = 2 : i32} { gpu.return }
      }
    }"""

    with ir.Context() as ctx, ir.Location.unknown(ctx):
        ctx.load_all_available_dialects()
        module = ir.Module.parse(src)
        backend.lower_compile_hints(module, compile_hints={"waves_per_eu": hint})
        funcs = {
            ir.StringAttr(op.attributes["sym_name"]).value: str(op)
            for op in module.body.operations[0].regions[0].blocks[0].operations
        }

    for name, added in expected.items():
        assert ('["amdgpu-agpr-alloc", "0"]' in funcs[name]) == added, name
    assert '["amdgpu-agpr-alloc", "64"]' in funcs["explicit"]
    assert "amdgpu-agpr-alloc" not in funcs["helper"]


@pytest.mark.parametrize("threads", [256, 512])
def test_inline_asm_agpr_output_compiles(monkeypatch, tmp_path, threads):
    """An inline-asm AGPR output at 512 threads: with ``amdgpu-agpr-alloc=0`` LLVM
    cannot allocate it and the compile aborts."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.kernel
    def agpr_asm(dst: fx.Pointer):
        a = llvm.inline_asm(T.f32, [], "v_accvgpr_write_b32 $0, 0", "=a", has_side_effects=True)
        (dst + fx.thread_idx.x).store(fx.Float32(a))

    @flyc.jit
    def launch(dst: fx.Pointer):
        agpr_asm(dst).launch(grid=(1, 1, 1), block=(threads, 1, 1))

    flyc.compile(launch, flyc.from_c_void_p(fx.Float32, 0), compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    assert "v_accvgpr_write_b32 a" in path.read_text()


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


@pytest.mark.parametrize("enabled", [False, True])
def test_resource_limit_check_runs_only_with_its_hint(enabled):
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    hints = {"check_resource_limits": True} if enabled else {}
    fragments = backend.pipeline_fragments(compile_hints=hints)
    assert ("gpu.module(fly-check-resource-limits)" in fragments) == enabled
