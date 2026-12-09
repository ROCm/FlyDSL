# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A ``fx.copy`` or ``fx.gemm`` in a manual region that is several atom calls is a finding.

The region places what is written; one op that the compiler expands into several atom calls is several
instructions in the order of the expansion. Compile-only (host tensors are compile placeholders): no device.
"""

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl.compiler import jit_function
from flydsl.compiler import region_report as rr
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH

torch = pytest.importorskip("torch")


def _has_region_modes_switch() -> bool:
    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
        return True
    except RuntimeError:
        return False


pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not _has_region_modes_switch(), reason="LLVM built without the fly-region-modes extension"),
]

_HEAD = "a fx.copy or fx.gemm in a manual region is several atom calls"
#: What a test compiles for when its subject is not specific to one architecture: wave64 CDNA and wave32 gfx1250.
_ARCHS = ["gfx942", "gfx1250"]


@pytest.fixture
def arch():
    """The architecture a test compiles for; a test of each of ``_ARCHS`` parametrizes it."""
    return "gfx942"


@pytest.fixture(autouse=True)
def _compile_alone(monkeypatch, tmp_path, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)


def _launcher(case, mode):
    @flyc.kernel
    def kernel(A: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        # Four values of a thread, 64 apart, as one row: a slice ``[None, i]`` is one value, one atom.
        g_a = fx.slice(fx.rocdl.make_buffer_tensor(A), (None, None, tid))
        g_c = fx.slice(fx.rocdl.make_buffer_tensor(C), (None, None, tid))
        r_a = fx.make_fragment_like(g_a)
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        with fx.region("body", mode=mode):
            if case == "four":
                fx.copy(atom, g_a, r_a)  # four floats, a 32-bit atom: four atom calls
            else:
                for i in fx.range_constexpr(4):
                    fx.copy(atom, g_a[None, i], r_a[None, i])
        fx.copy(atom, r_a, g_c)

    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((1, 4, 64), (0, 64, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((1, 4, 64), (0, 64, 1))))
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _compile(launch):
    return flyc.compile(launch, torch.zeros(256), torch.zeros(256), compile_only=True)


def _line_of(code: str) -> str:
    with open(__file__, encoding="utf-8") as source:
        (number,) = [i for i, text in enumerate(source, 1) if code in text and "_line_of" not in text]
    return f"test_region_atom_calls.py:{number}"


@pytest.mark.parametrize("arch", _ARCHS)
def test_a_copy_of_four_atoms_in_a_manual_region_warns_with_its_count_and_the_cure():
    with pytest.warns(rr.RegionWarning) as caught:
        compiled = _compile(_launcher("four", "manual"))
    (text,) = [str(w.message) for w in caught if _HEAD in str(w.message)]
    where = _line_of("fx.copy(atom, g_a, r_a)")
    assert re.search(
        r'region "body" \(test_region_atom_calls\.py:\d+\): ' + re.escape(f"the fx.copy at {where} is 4 atom calls"),
        text,
    ), text
    assert "fix: write one fx.copy per atom" in text, text
    (report,) = compiled.region_reports().values()
    assert report["regions"][0]["atom_calls"] == [{"op": "fx.copy", "src": where, "ops": 1, "calls": 4}]


@pytest.mark.parametrize("arch", _ARCHS)
def test_copies_of_one_atom_each_give_no_finding(recwarn):
    compiled = _compile(_launcher("one", "manual"))
    assert not [w for w in recwarn if _HEAD in str(w.message)]
    (report,) = compiled.region_reports().values()
    assert "atom_calls" not in report["regions"][0]


@pytest.mark.parametrize("arch", _ARCHS)
def test_an_auto_region_is_the_compiler_to_expand(recwarn):
    _compile(_launcher("four", "auto"))
    assert not [w for w in recwarn if _HEAD in str(w.message)]


@pytest.mark.parametrize("arch", _ARCHS)
def test_a_disk_cache_hit_gives_the_same_warning(monkeypatch):
    compiles = []
    real = jit_function.MlirCompiler.compile.__func__

    def counting(cls, *args, **kwargs):
        compiles.append(1)
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(counting))
    launch = _launcher("four", "manual")
    texts = []
    for call in range(2):
        if call:
            launch._mem_cache.clear()
            launch.cache_manager.memory_cache.clear()  # only the disk cache may answer the second call
        with pytest.warns(rr.RegionWarning) as caught:
            _compile(launch)
        texts.append([str(w.message) for w in caught if _HEAD in str(w.message)])
    assert len(compiles) == 1, "the second call was compiled again, not answered from the disk cache"
    assert texts[0] and texts[0] == texts[1]


def _report(op):
    region = {"id": 1, "name": "body", "mode": "manual", "status": "ok", "order": {}}
    region["atom_calls"] = [{"op": op, "src": "k.py:7", "ops": 2, "calls": 8}]
    return {"kernel": "k_0", "arch": "gfx942", "regions": [region]}


def test_the_gemm_cure_names_the_slices():
    with pytest.warns(rr.RegionWarning, match=_HEAD) as caught:
        rr.check_atom_calls(_report("fx.gemm"))
    text = str(caught[0].message)
    assert 'region "body": 2 fx.gemm at k.py:7 are 8 atom calls' in text, text
    assert "fix: write one fx.gemm per atom, on rank-1 slices of the fragments" in text, text
