# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

import json
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir._mlir_libs._mlirDialectsLLVM import translate_module_to_llvmir
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler.backends.rocm import FLY_GPU_BINARY_PASS, HAS_INPROCESS_LLD, RocmBackend
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.compiler.external_llvm import (
    ExternalLLVMError,
    _format_llvm_cli_options,
    external_llvm_fingerprint,
    link_external_assembly,
    run_external_binary_codegen,
)
from flydsl.compiler.jit_function import _create_mlir_context
from flydsl.compiler.region_report import RegionError

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o111)


def _make_fake_llvm(tmp_path: Path) -> Path:
    prefix = tmp_path / "llvm"
    bin_dir = prefix / "bin"
    bin_dir.mkdir(parents=True)

    _write_executable(
        bin_dir / "mlir-opt",
        r"""#!/usr/bin/env python3
import json
import pathlib
import sys

if "--version" in sys.argv:
    print("fake mlir-opt 1.2.3")
    raise SystemExit(0)

input_path = pathlib.Path(sys.argv[1])
output_path = pathlib.Path(sys.argv[sys.argv.index("-o") + 1])

# Dump argv to a JSON sidecar for test inspection.
sidecar = output_path.with_suffix(".argv.json")
sidecar.write_text(json.dumps(sys.argv), encoding="utf-8")

output_path.write_text(
    r'''module attributes {gpu.container_module} {
  gpu.binary @kernels [#gpu.object<#rocdl.target<chip = "gfx942">, bin = "\7FELF\00external">]
}
''',
    encoding="utf-8",
)
""",
    )
    return prefix


def test_rocm_external_pipeline_split_matches_full_pipeline():
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    hints = {"waves_per_eu": 2}

    full = backend.pipeline_fragments(compile_hints=hints)
    pre_binary, binary = backend.external_binary_pipeline_fragments(compile_hints=hints)

    assert full[:-1] == pre_binary
    assert pre_binary[-1] == "reconcile-unrealized-casts"
    gpu_pipeline = next(fragment for fragment in pre_binary if fragment.startswith("gpu.module("))
    assert "convert-rocdl-math-ops,convert-gpu-to-rocdl{" in gpu_pipeline
    # Embedded codegen links through the in-process LLD library; the external
    # toolchain drives an upstream mlir-opt that only knows the upstream pass.
    assert full[-1].startswith(FLY_GPU_BINARY_PASS)
    assert binary.startswith("gpu-module-to-binary")
    # With in-process LLD, external stops at isa so ld.lld is never spawned;
    # run_external_binary_codegen then finishes assemble+link in process.
    if HAS_INPROCESS_LLD:
        assert "format=isa" in binary
    else:
        assert "format=fatbin" in binary
    # ROCDL never reads opts=; waves_per_eu goes through the attribute instead.
    assert 'opts=""' in binary


def test_rocm_maxnreg_hint_is_rejected():
    """maxnreg only ever reached the dead opts= lane, so it must not be accepted."""
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    with ir.Context() as ctx, ir.Location.unknown(ctx):
        module = ir.Module.create()
        with pytest.raises(ValueError, match="maxnreg"):
            backend.lower_compile_hints(module, compile_hints={"maxnreg": 128})


def test_rocm_wpe_reaches_native_llvm_as_exact_constraint():
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    with _create_mlir_context() as ctx:
        module = ir.Module.parse(
            """module attributes {gpu.container_module} {
              gpu.module @m {
                gpu.func @k() kernel attributes {rocdl.waves_per_eu = 1 : i32} { gpu.return }
              }
            }""",
            context=ctx,
        )
        backend.lower_compile_hints(module, compile_hints={"waves_per_eu": 2})
        pre_binary, _ = backend.external_binary_pipeline_fragments(compile_hints={})
        PassManager.parse(f"builtin.module({','.join(pre_binary)})", ctx).run(module.operation)
        llvm_ir = translate_module_to_llvmir(module.body.operations[0].operation)

    assert '"amdgpu-waves-per-eu"="2"' in llvm_ir
    assert '"amdgpu-waves-per-eu"="1"' not in llvm_ir


def test_rocm_wpe_tuple_reaches_native_llvm_as_min_max():
    backend = RocmBackend(RocmBackend.make_target("gfx942"))
    with _create_mlir_context() as ctx:
        module = ir.Module.parse(
            """module attributes {gpu.container_module} {
              gpu.module @m {
                gpu.func @k() kernel { gpu.return }
              }
            }""",
            context=ctx,
        )
        backend.lower_compile_hints(module, compile_hints={"waves_per_eu": (1, 1)})
        pre_binary, _ = backend.external_binary_pipeline_fragments(compile_hints={})
        PassManager.parse(f"builtin.module({','.join(pre_binary)})", ctx).run(module.operation)
        llvm_ir = translate_module_to_llvmir(module.body.operations[0].operation)

    assert '"amdgpu-waves-per-eu"="1,1"' in llvm_ir


def test_external_llvm_fingerprint_uses_configured_tools(tmp_path, monkeypatch):
    llvm_dir = _make_fake_llvm(tmp_path)
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(llvm_dir))
    external_llvm_fingerprint.cache_clear()

    try:
        fingerprint = external_llvm_fingerprint()
    finally:
        external_llvm_fingerprint.cache_clear()

    assert f"external-binary:{llvm_dir.resolve()}:" in fingerprint
    # Fingerprint should contain a hex SHA-256 hash of the mlir-opt binary.
    hash_part = fingerprint.split(":")[-1]
    assert len(hash_part) == 64 and all(c in "0123456789abcdef" for c in hash_part)


def test_external_llvm_fingerprint_covers_shared_llvm_libraries(tmp_path, monkeypatch):
    llvm_dir = _make_fake_llvm(tmp_path)
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(llvm_dir))
    lib = llvm_dir / "lib" / "libLLVM.so.23"
    lib.parent.mkdir()
    (llvm_dir / "lib" / "libLLVM.so").symlink_to(lib.name)
    (llvm_dir / "lib" / "libunrelated.so").write_bytes(b"x")

    def fingerprint():
        external_llvm_fingerprint.cache_clear()
        return external_llvm_fingerprint()

    try:
        lib.write_bytes(b"v1")
        first = fingerprint()
        (llvm_dir / "lib" / "libunrelated.so").write_bytes(b"y")
        assert fingerprint() == first
        lib.write_bytes(b"v2")
        assert fingerprint() != first
    finally:
        external_llvm_fingerprint.cache_clear()


def test_run_external_binary_codegen_embeds_external_bin(tmp_path, monkeypatch):
    llvm_dir = _make_fake_llvm(tmp_path)
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(llvm_dir))

    with ir.Context() as ctx, ir.Location.unknown(ctx):
        ctx.load_all_available_dialects()
        module = ir.Module.parse(
            """module attributes {gpu.container_module} {
  gpu.module @kernels [#rocdl.target<chip = "gfx942">] {
    llvm.func @kernel() attributes {gpu.kernel, rocdl.kernel} {
      llvm.return
    }
  }
  llvm.func @host() {
    llvm.return
  }
}
""",
            context=ctx,
        )

        run_external_binary_codegen(
            module,
            'gpu-module-to-binary{format=fatbin opts=""}',
            work_dir=tmp_path / "external-work",
            stage_prefix="test_stage",
        )

        result = module.operation.get_asm(enable_debug_info=True)

        assert "gpu.binary @kernels" in result
        assert 'bin = "\\7FELF\\00external"' in result
        assert "gpu.module @kernels" not in result
        assert "llvm.func @host" in result
        module.operation.verify()

    assert (tmp_path / "external-work" / "test_stage_input.mlir").is_file()
    assert (tmp_path / "external-work" / "test_stage_external_output.mlir").is_file()
    assert (tmp_path / "external-work" / "test_stage_output.mlir").is_file()


_MODULE_WITH_HOST = """\
module attributes {gpu.container_module} {
  gpu.module @kernels [#rocdl.target<chip = "gfx942">] {
    llvm.func @kernel() attributes {gpu.kernel, rocdl.kernel} {
      llvm.return
    }
  }
  llvm.func @host() {
    llvm.return
  }
}
"""


def test_llvm_options_forwarded_to_external_mlir_opt(tmp_path, monkeypatch):
    """llvm_options dict should appear as CLI flags in the subprocess argv."""
    llvm_dir = _make_fake_llvm(tmp_path)
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(llvm_dir))

    with ir.Context() as ctx, ir.Location.unknown(ctx):
        ctx.load_all_available_dialects()
        module = ir.Module.parse(_MODULE_WITH_HOST, context=ctx)

        run_external_binary_codegen(
            module,
            'gpu-module-to-binary{format=fatbin opts=""}',
            llvm_options={"enable-post-misched": False, "amdgpu-schedule-metric-bias": 25},
            work_dir=tmp_path / "work",
            stage_prefix="opts_test",
        )

    sidecar = tmp_path / "work" / "opts_test_external_output.argv.json"
    assert sidecar.is_file(), "fake mlir-opt should write argv sidecar"
    argv = json.loads(sidecar.read_text(encoding="utf-8"))
    assert "--enable-post-misched=false" in argv
    assert "--amdgpu-schedule-metric-bias=25" in argv


def test_an_op_llvm_rejected_fails_the_external_compile_with_llvms_text(tmp_path, monkeypatch):
    """LLVM reports an op it rejected as a warning and the external run succeeds: its stderr is read for it."""
    llvm_dir = _make_fake_llvm(tmp_path)
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(llvm_dir))
    fake = llvm_dir / "bin" / "mlir-opt"
    script = fake.read_text(encoding="utf-8")
    deprecated = "input.mlir:2:3: warning: codegen with no subarch in the target triple is deprecated\n"
    rejection = "in function kernel void (): fly.mir: 'V_CVT_PK_BF16_F32_e64' is not available on gfx942"

    def run(stderr):
        fake.write_text(script + f"sys.stderr.write({stderr!r})\n", encoding="utf-8")
        with ir.Context() as ctx, ir.Location.unknown(ctx):
            ctx.load_all_available_dialects()
            module = ir.Module.parse(_MODULE_WITH_HOST, context=ctx)
            run_external_binary_codegen(module, 'gpu-module-to-binary{format=fatbin opts=""}')
            return module.operation.get_asm()

    # Any other warning is not a refusal.
    assert "gpu.binary @kernels" in run(deprecated)
    # LLVM reports a rejected op once per instance: the error has its text, once.
    line = f"input.mlir:3:5: warning: {rejection}\n    llvm.func @kernel() {{\n    ^\n"
    with pytest.raises(DSLCompileError) as failed:
        run(deprecated + line + line)
    assert str(failed.value) == rejection


def test_input_mlir_contains_only_gpu_module(tmp_path, monkeypatch):
    """The _input.mlir sent to external mlir-opt should NOT contain host-side IR."""
    llvm_dir = _make_fake_llvm(tmp_path)
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(llvm_dir))

    with ir.Context() as ctx, ir.Location.unknown(ctx):
        ctx.load_all_available_dialects()
        module = ir.Module.parse(_MODULE_WITH_HOST, context=ctx)

        run_external_binary_codegen(
            module,
            'gpu-module-to-binary{format=fatbin opts=""}',
            work_dir=tmp_path / "work",
            stage_prefix="gpu_only",
        )

    input_mlir = (tmp_path / "work" / "gpu_only_input.mlir").read_text(encoding="utf-8")
    assert "gpu.module @kernels" in input_mlir
    assert "llvm.func @host" not in input_mlir


def test_format_llvm_cli_options():
    assert _format_llvm_cli_options({"enable-post-misched": False}) == ["--enable-post-misched=false"]
    assert _format_llvm_cli_options({"enable-post-misched": True}) == ["--enable-post-misched=true"]
    # Integer pass-through. Use a genuinely uint-valued option: lsr-drop-solution
    # is cl::opt<cl::boolOrDefault>, so `=4` is rejected by LLVM itself.
    assert _format_llvm_cli_options({"amdgpu-schedule-metric-bias": 25}) == ["--amdgpu-schedule-metric-bias=25"]
    assert _format_llvm_cli_options({}) == []


def _assembly_module(ctx):
    """``_MODULE_WITH_HOST`` after an in-process ``format=isa`` serialization."""
    module = ir.Module.parse(_MODULE_WITH_HOST, context=ctx)
    PassManager.parse('builtin.module(gpu-module-to-binary{format=isa opts=""})', context=ctx).run(module.operation)
    return module


@pytest.mark.skipif(not HAS_INPROCESS_LLD, reason="external codegen stops at format=isa only with in-process LLD")
def test_link_external_assembly_links_isa_and_is_idempotent():
    with ir.Context() as ctx, ir.Location.unknown(ctx):
        ctx.load_all_available_dialects()
        module = _assembly_module(ctx)
        assert "assembly = " in str(module)

        link_external_assembly(module, 'gpu-module-to-binary{format=isa opts=""}')
        linked = str(module)
        assert 'bin = "\\7FELF' in linked
        assert "assembly = " not in linked

        link_external_assembly(module, 'gpu-module-to-binary{format=isa opts=""}')
        assert str(module) == linked


@flyc.kernel
def _add_one_kernel(X: fx.Pointer):
    X[fx.thread_idx.x] = X[fx.thread_idx.x] + 1.0


@flyc.jit
def _add_one(X: fx.Pointer):
    _add_one_kernel(X).launch(grid=(1, 1, 1), block=(64, 1, 1))


@pytest.mark.skipif(not HAS_INPROCESS_LLD, reason="external codegen stops at format=isa only with in-process LLD")
def test_jit_links_isa_left_by_a_replaced_external_codegen(tmp_path, monkeypatch):
    """A replacement of ``run_external_binary_codegen`` that only runs ``binary_fragment``
    in process (the hook's pre-0.5.1 contract) still yields a linked binary."""
    from flydsl.compiler import external_llvm
    from flydsl.compiler.jit_function import _run_pipeline

    # Pin the target so the test also runs on GPU-less runners.
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(_make_fake_llvm(tmp_path)))
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))

    def in_process_codegen(module, binary_fragment, **_):
        _run_pipeline(module, [binary_fragment], verifier=False, print_after_all=False)

    monkeypatch.setattr(external_llvm, "run_external_binary_codegen", in_process_codegen)

    compiled = flyc.compile(_add_one, flyc.from_c_void_p(fx.Float32, 0), compile_only=True)
    assert 'bin = "\\7FELF' in compiled._keepalive.ir


# A none region (compiler="none"): the external tool reports what it refuses as an error line.

_RAW_REFUSAL = "fly.mir.raw: raw region 1: pos 1 ('S_ENDPGM'): reads s4 at launch: the hardware loads nothing there"


def test_an_error_line_about_a_region_written_on_registers_fails_the_external_run(tmp_path, monkeypatch):
    llvm_dir = _make_fake_llvm(tmp_path)
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(llvm_dir))
    fake = llvm_dir / "bin" / "mlir-opt"
    refusal = f"in function kernel void (): {_RAW_REFUSAL}"
    line = f"input.mlir:3:5: error: {refusal}\n    llvm.func @kernel() {{\n    ^\n"
    # The tool goes on after it: it exits with 0 and writes an object.
    fake.write_text(fake.read_text(encoding="utf-8") + f"sys.stderr.write({line + line!r})\n", encoding="utf-8")

    with ir.Context() as ctx, ir.Location.unknown(ctx):
        ctx.load_all_available_dialects()
        module = ir.Module.parse(_MODULE_WITH_HOST, context=ctx)
        with pytest.raises(DSLCompileError) as failed:
            run_external_binary_codegen(module, 'gpu-module-to-binary{format=fatbin opts=""}')
        assert str(failed.value) == refusal
        # The module is the one that went in: the object of the tool is not taken.
        assert "gpu.binary" not in module.operation.get_asm()


@flyc.kernel
def _written_on_registers(a: fx.Int64):
    with fx.region("k", mode="manual", compiler="none"):
        fx.rocdl.mir("S_MOV_B32", "s5", 0)
        fx.rocdl.mir("S_ENDPGM", 0)  # here: what the tool refuses


@flyc.jit
def _launch_written_on_registers(a: fx.Int64):
    _written_on_registers(a).launch(grid=(1, 1, 1), block=(64, 1, 1))


def _fake_that_refuses(tmp_path, monkeypatch, said, status):
    """The fake tool, which writes ``said`` about the function it is given as an error and exits with ``status``."""
    llvm_dir = _make_fake_llvm(tmp_path)
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_COMPILE_LLVM_DIR", str(llvm_dir))
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_DUMP_IR"):
        monkeypatch.delenv(name, raising=False)
    fake = llvm_dir / "bin" / "mlir-opt"
    fake.write_text(
        fake.read_text(encoding="utf-8")
        + "import re\n"
        + 'function = re.search(r"llvm\\.func @(\\w+)", input_path.read_text()).group(1)\n'
        + f'sys.stderr.write(f"{{input_path}}:3:5: error: in function {{function}} void (i64): " + {said!r} + "\\n")\n'
        + f"raise SystemExit({status})\n",
        encoding="utf-8",
    )


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir_raw"), reason="needs the fly-mir-raw LLVM patch")
@pytest.mark.parametrize("status", [0, 1], ids=["the tool went on", "the tool failed"])
def test_a_refusal_of_the_external_tool_is_a_region_error_at_the_python_line(tmp_path, monkeypatch, status):
    _fake_that_refuses(tmp_path, monkeypatch, _RAW_REFUSAL, status)
    with pytest.raises(RegionError) as failed:
        flyc.compile(_launch_written_on_registers, 0, compile_only=True)
    # pos 1 is the second instruction of the region: the error is at its line, with the text of the tool.
    lines = Path(__file__).read_text(encoding="utf-8").splitlines()
    (line,) = [n for n, text in enumerate(lines, 1) if text.endswith("  # here: " + "what the tool refuses")]
    (record,) = failed.value.diagnostics
    assert [(frame.filename, frame.line) for frame in record.chain] == [(__file__, line)]
    assert record.message == (
        "in function _written_on_registers_0 void (i64): fly.mir.raw: none region 1: pos 1 ('S_ENDPGM'): reads s4 "
        "at launch: the hardware loads nothing there"
    )
    # A read of a register the hardware does not load names the hint that turns the load on.
    assert "note: compile hint launch_ids: " in str(failed.value)
    assert 'fx.rocdl.mir("S_ENDPGM", 0)' in str(failed.value)
    # Nothing is kept of a refused compile.
    assert not _launch_written_on_registers._mem_cache and not list((tmp_path / "cache").rglob("*.pkl"))


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir_raw"), reason="needs the fly-mir-raw LLVM patch")
def test_another_failure_of_the_external_tool_is_the_error_it_was(tmp_path, monkeypatch):
    _fake_that_refuses(tmp_path, monkeypatch, "cannot select: the instruction selector gave up", 1)
    with pytest.raises(ExternalLLVMError, match="External LLVM codegen failed.") as failed:
        flyc.compile(_launch_written_on_registers, 0, compile_only=True)
    assert "cannot select: the instruction selector gave up" in str(failed.value)
