# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The ISA dump is the text the loaded code object was assembled from.

Compile-only, so no device is needed. A dump made by generating code again is
another compile, which can come out as other instructions than the ones that
run.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.passmanager import PassManager
from flydsl.compiler import jit_function
from flydsl.compiler.backends.rocm import FLY_GPU_BINARY_PASS, HAS_INPROCESS_LLD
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
