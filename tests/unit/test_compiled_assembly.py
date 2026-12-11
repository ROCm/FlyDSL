# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``assembly()``: the text the loaded code object was assembled from, and the ISA dump written from it.

Compile-only, so no device is needed. A dump made by generating code again is
another compile, which can come out as other instructions than the ones that
run; these tests hold the text to the object: assembled and linked again it is
the object of ``binaries()``, byte for byte.
"""

import hashlib

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler import jit_executor, jit_function
from flydsl.compiler.backends.rocm import FLY_GPU_BINARY_PASS, HAS_INPROCESS_LLD
from flydsl.compiler.jit_executor import CompiledArtifact
from tests.unit.region_support import compile_alone, compile_pointers

pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

#: The compiler keeps the text only of an object it assembles and links itself.
keeps_text = pytest.mark.skipif(not HAS_INPROCESS_LLD, reason="this build does not assemble code objects in process")


@flyc.kernel
def _kernel(A: fx.Pointer, C: fx.Pointer):
    tid = fx.thread_idx.x
    C[tid] = A[tid] + tid


def _compile(monkeypatch, tmp_path, *, dump=None, cache=False):
    """Compile the kernel for gfx942 without launching it; ``dump`` names the switch that writes the ISA dump."""
    compile_alone(monkeypatch, tmp_path, also=("FLYDSL_DUMP_IR", "FLYDSL_DEBUG_DUMP_ASM"))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1" if cache else "0")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path / "dump"))
    if dump:
        monkeypatch.setenv(dump, "1")
    # A new launcher each call, so a second compile is not answered by the first one's in-memory entry.
    return compile_pointers(_kernel)


def _pipelines(monkeypatch):
    """The pass pipelines the compiler parses from here on, as a list that grows."""
    parsed = []
    parse = PassManager.parse

    class Recording:
        @staticmethod
        def parse(pipeline, *args, **kwargs):
            parsed.append(pipeline)
            return parse(pipeline, *args, **kwargs)

    monkeypatch.setattr(jit_function, "PassManager", Recording)
    return parsed


def _assemble(binary_mlir, text):
    """The code object the compiler's own assembler and linker make of ``text``, for the target in ``binary_mlir``."""
    with jit_function._create_mlir_context() as ctx:
        module = ir.Module.parse(binary_mlir.read_text(), context=ctx)
        (binary,) = [op.operation for op in module.body.operations if op.operation.name == "gpu.binary"]
        target = gpu.ObjectAttr(ir.ArrayAttr(binary.attributes["objects"])[0]).target
        given = gpu.ObjectAttr.get(target, int(gpu.CompilationTarget.Assembly), text.encode(), None, None)
        binary.attributes["objects"] = ir.ArrayAttr.get([given])
        PassManager.parse(f"builtin.module({FLY_GPU_BINARY_PASS})", context=ctx).run(module.operation)
        return bytes(gpu.ObjectAttr(ir.ArrayAttr(binary.attributes["objects"])[0]).object)


@keeps_text
def test_text_assembles_to_the_code_object(monkeypatch, tmp_path):
    compiled = _compile(monkeypatch, tmp_path, dump="FLYDSL_DUMP_IR")
    (text,) = compiled.assembly().values()
    (blob,) = compiled.binaries().values()
    (binary_mlir,) = (tmp_path / "dump").rglob("*_fly_emit_gpu_binary.mlir")
    assert _assemble(binary_mlir, text) == blob
    # The comparison can fail: one more instruction is another object.
    at = text.index("\ts_endpgm")
    assert _assemble(binary_mlir, text[:at] + "\ts_nop 0\n" + text[at:]) != blob


@keeps_text
@pytest.mark.parametrize("dump", ["FLYDSL_DUMP_IR", "FLYDSL_DEBUG_DUMP_ASM"])
def test_isa_dump_is_the_kept_text(monkeypatch, tmp_path, dump):
    parsed = _pipelines(monkeypatch)
    compiled = _compile(monkeypatch, tmp_path, dump=dump)
    (dumped,) = (tmp_path / "dump").rglob("*_final_isa.s")
    assert dumped.read_text() == "".join(compiled.assembly().values())
    # Code was generated once: by the pass that made the object, not again for the dump.
    assert sum(FLY_GPU_BINARY_PASS in pipeline for pipeline in parsed) == 1
    assert not [pipeline for pipeline in parsed if "format=isa" in pipeline]


def test_module_that_keeps_no_text_still_gets_a_dump(monkeypatch, tmp_path, recwarn):
    # A build that does not assemble code objects in process keeps no text. Its dump is still written,
    # by generating code a second time: the only text there is on such a build.
    monkeypatch.setattr(jit_executor, "_kept_assembly", lambda loaded: None)
    parsed = _pipelines(monkeypatch)
    _compile(monkeypatch, tmp_path, dump="FLYDSL_DUMP_IR")
    (dumped,) = (tmp_path / "dump").rglob("*_final_isa.s")
    text = dumped.read_text()
    assert "gfx942" in text and ".amdhsa_kernel" in text and "s_endpgm" in text
    assert len([pipeline for pipeline in parsed if "format=isa" in pipeline]) == 1
    assert not [str(warning.message) for warning in recwarn if "dump" in str(warning.message)]


@keeps_text
def test_assembly_survives_the_disk_cache(monkeypatch, tmp_path):
    first = _compile(monkeypatch, tmp_path, cache=True)
    assert list((tmp_path / "cache").rglob("*.pkl"))
    parsed = _pipelines(monkeypatch)
    second = _compile(monkeypatch, tmp_path, cache=True)
    assert not [
        pipeline for pipeline in parsed if FLY_GPU_BINARY_PASS in pipeline
    ], "the second compile was not a cache hit"
    assert second.assembly() == first.assembly()
    assert second.binaries() == first.binaries()


def _artifact(properties):
    """An artifact whose one code object is ``_OBJECT`` with ``properties``, as a compile would have left it."""
    artifact = CompiledArtifact.__new__(CompiledArtifact)
    artifact._ir_text = (
        "module attributes {gpu.container_module} {\n"
        f'  gpu.binary @plain [#gpu.object<#rocdl.target<chip = "gfx942">, {properties}bin = "\\7FELF">]\n'
        "}\n"
    )
    assert artifact.binaries() == {"plain": _OBJECT}
    return artifact


_OBJECT = b"\x7fELF"
_REFUSED = "no assembly text is kept for gpu.binary @plain: its object was not assembled and linked in process"


def _kept(digest_of):
    return f'properties = {{isa = "s_endpgm", isa_object_sha256 = "{hashlib.sha256(digest_of).hexdigest()}"}}, '


# An object the compiler did not assemble itself carries no text, or no digest to hold the text to it; a replaced
# object can carry the properties of the first one over.
@pytest.mark.parametrize(
    "properties, kept",
    [
        (_kept(_OBJECT), True),
        (_kept(b"another object"), False),
        ("", False),
        ('properties = {isa = "s_endpgm"}, ', False),
        ('properties = {note = "kept"}, ', False),
    ],
    ids=["kept", "replaced-object", "no-properties", "text-without-digest", "other-properties"],
)
def test_text_is_returned_only_for_the_object_it_was_kept_with(properties, kept):
    if kept:
        assert _artifact(properties).assembly() == {"plain": "s_endpgm"}
    else:
        with pytest.raises(RuntimeError, match=_REFUSED):
            _artifact(properties).assembly()
