# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The kept assembly text of the in-tree kernels the unit tests compile, held to their code objects.

A text that is not the code of the object would mislead whoever reads a dump or
tunes from ``assembly()``, and a small test kernel does not show it: these cases
compile the region-mode examples and the scaled GEMM the way their own tests do,
record every artifact the compile makes, and assemble and link each text again.
The result has to be the object of ``binaries()``, byte for byte. Compile-only.
"""

import importlib.util
import re
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler import jit_function
from flydsl.compiler.backends.rocm import FLY_GPU_BINARY_PASS, HAS_INPROCESS_LLD
from flydsl.compiler.jit_executor import CompiledArtifact

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted((REPO_ROOT / "examples" / "experimental" / "region_modes").glob("[0-9][0-9]-*.py"))

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not HAS_INPROCESS_LLD, reason="this build does not assemble code objects in process"),
]

needs_region_modes = pytest.mark.skipif(
    not hasattr(mlir_rocdl, "fly_mir_raw"), reason="needs an LLVM build with the region-modes extensions"
)


@pytest.fixture
def artifacts(monkeypatch):
    """Every artifact a compile makes while the test runs."""
    made = []
    init = CompiledArtifact.__init__

    def recording(self, *args, **kwargs):
        init(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(CompiledArtifact, "__init__", recording)
    return made


def _assembled(artifact, texts):
    """The code objects the compiler's own assembler and linker make of ``texts``, for the targets of ``artifact``."""
    with jit_function._create_mlir_context() as ctx:
        module = ir.Module.parse(artifact._ir_text, context=ctx)
        binaries = {
            ir.StringAttr(op.operation.attributes["sym_name"]).value: op.operation
            for op in module.body.operations
            if op.operation.name == "gpu.binary"
        }
        assert list(binaries) == list(texts)
        for name, binary in binaries.items():
            target = gpu.ObjectAttr(ir.ArrayAttr(binary.attributes["objects"])[0]).target
            given = gpu.ObjectAttr.get(target, int(gpu.CompilationTarget.Assembly), texts[name].encode(), None, None)
            binary.attributes["objects"] = ir.ArrayAttr.get([given])
        PassManager.parse(f"builtin.module({FLY_GPU_BINARY_PASS})", context=ctx).run(module.operation)
        return {
            name: bytes(gpu.ObjectAttr(ir.ArrayAttr(binary.attributes["objects"])[0]).object)
            for name, binary in binaries.items()
        }


def _texts(artifact):
    """The kept text of ``artifact``; a compile that kept none has nothing to hold to its objects."""
    try:
        return artifact.assembly()
    except RuntimeError as refused:
        pytest.skip(str(refused))


def _hold(made):
    assert made, "the case compiled nothing"
    for artifact in made:
        assert _assembled(artifact, _texts(artifact)) == artifact.binaries(), artifact._entry


@needs_region_modes
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_region_example_text_assembles_to_its_code_objects(script, arch, artifacts, monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.delenv("FLYDSL_REGION_LOCK", raising=False)
    # The lock files are found beside the scripts, not in the working directory.
    monkeypatch.chdir(tmp_path)

    # A fresh module per case: a kernel compiled for one target is not handed to the other.
    name = "kept_text_example_" + re.sub(r"\W", "_", script.stem) + "_" + arch
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.compile_demo()

    skipped = getattr(module, "_STATE", {}).get("skipped")
    if skipped:
        pytest.skip(skipped)
    _hold(artifacts)


@pytest.mark.parametrize("preshuffled", [False, True])
def test_scaled_gemm_text_assembles_to_its_code_object(preshuffled, artifacts, monkeypatch):
    from kernels.gemm.mxfp8_gemm_8wave import compile_mxfp8_gemm_8w

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    launch = compile_mxfp8_gemm_8w(K=256, b_preshuffled=preshuffled)
    a = torch.empty(256 * 256, dtype=torch.int8, device="cpu")
    b = torch.empty_like(a)
    c = torch.empty(256 * 256, dtype=torch.bfloat16, device="cpu")
    sa = torch.empty(256 * 8, dtype=torch.uint8, device="cpu")
    sb = torch.empty_like(sa)
    flyc.compile(launch, a, b, c, sa, sb, 256, 256, fx.Stream(None))
    _hold(artifacts)


def test_another_text_is_another_object(artifacts, monkeypatch):
    """The comparison can fail: one more instruction in the text is another object."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        C[tid] = A[tid] + tid

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    flyc.compile(launch, ptr, ptr, compile_only=True)
    _hold(artifacts)
    (artifact,) = artifacts
    changed = {
        name: text.replace("\ts_endpgm", "\ts_nop 0\n\ts_endpgm", 1) for name, text in artifact.assembly().items()
    }
    assert changed != artifact.assembly()
    assert _assembled(artifact, changed) != artifact.binaries()
