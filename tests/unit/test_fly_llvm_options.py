# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The switches of FlyDSL's LLVM extensions are refused in the compile hint ``llvm_options``.

A compile sets the ones a kernel needs from what it holds; FlyDSL's own tools
and tests reach them through ``internal_llvm_options``.
"""

import re
from pathlib import Path

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.backends import rocm
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH, RocmBackend
from flydsl.compiler.jit_function import _pipeline_fragments_for_mode
from flydsl.compiler.llvm_options import current_internal_llvm_options, internal_llvm_options

EXTENSIONS = Path(__file__).resolve().parents[2] / "thirdparty" / "llvm-extensions"


@pytest.fixture
def backend():
    return RocmBackend(RocmBackend.make_target("gfx942"))


def _refusal(backend, options) -> str:
    with pytest.raises(ValueError) as caught:
        _pipeline_fragments_for_mode(backend, compile_hints={"llvm_options": options})
    return str(caught.value)


@pytest.mark.parametrize(
    "name, cure",
    [
        ("amdgpu-fly-regplan", 'a register group or the compile hint region_mode="manual"'),
        ("amdgpu-fly-region-report", 'a register group or the compile hint region_mode="manual"'),
        ("amdgpu-fly-manual-hoist", "fx.region(..., hoist=True)"),
        ("amdgpu-fly-machine-op", "a kernel that uses fx.rocdl.mir"),
        ("amdgpu-fly-machine-op-list", "tools/asm2region.py without --oplist"),
        ("amdgpu-fly-regplan-print", "a placement not met is a RegionError"),
        ("amdgpu-fly-manual-fences", "it is a switch for testing the compiler"),
        ("amdgpu-fly-mir-raw-region-m0-order", "a switch of llc for an A/B measurement"),
    ],
)
@pytest.mark.parametrize("value", [True, False])
def test_a_switch_of_the_extensions_is_refused_with_its_cure(backend, name, cure, value):
    text = _refusal(backend, {"enable-post-misched": False, name: value})
    assert "\n" not in text
    assert text.startswith(f'compile hint llvm_options: "{name}" is a switch of FlyDSL\'s own LLVM extensions')
    assert "fix: drop it; " in text and cure in text


def test_every_refused_name_is_listed_with_its_own_cure(backend):
    text = _refusal(backend, {"amdgpu-fly-manual-fences": 31, "amdgpu-fly-regplan": True})
    assert "\n" not in text
    assert '"amdgpu-fly-manual-fences", "amdgpu-fly-regplan" are switches' in text
    assert 'fix: drop them; "amdgpu-fly-manual-fences": no compile hint sets it' in text
    assert '; "amdgpu-fly-regplan": FlyDSL sets it for a kernel with a region' in text


def test_other_llvm_options_pass(backend):
    config = _pipeline_fragments_for_mode(backend, compile_hints={"llvm_options": {"enable-post-misched": False}})
    assert config.llvm_opts == {"enable-post-misched": False}


def test_the_named_cures_are_options_of_the_extensions():
    declared = set()
    for patch in EXTENSIONS.glob("*.patch"):
        for block in re.findall(r"cl::opt<[^;]*?;", patch.read_text(errors="replace"), flags=re.S):
            declared.update(re.findall(r'"(amdgpu-fly-[a-z0-9-]+)"', block))
    assert declared, f"no cl::opt of an amdgpu-fly- name found under {EXTENSIONS}"
    assert set(rocm._FLY_SWITCH_CURES) <= declared


def test_internal_options_reach_the_compile_under_the_required_switches(backend):
    hints = {"region_mode": "manual", "llvm_options": {"enable-post-misched": False}}
    with internal_llvm_options({"amdgpu-fly-manual-fences": 31, REGION_MODES_LLVM_SWITCH: False}):
        config = _pipeline_fragments_for_mode(backend, compile_hints=hints)
    assert config.llvm_opts["enable-post-misched"] is False
    assert config.llvm_opts["amdgpu-fly-manual-fences"] == 31
    assert config.llvm_opts[REGION_MODES_LLVM_SWITCH] is True
    assert "amdgpu-fly-manual-fences" not in config.required_llvm_opts


def test_a_user_kernel_is_refused_inside_the_internal_block(backend):
    with internal_llvm_options({"amdgpu-fly-regplan": True}):
        assert "is not taken from llvm_options" in _refusal(backend, {"amdgpu-fly-regplan": True})


def test_the_block_ends_cleanly_after_an_exception():
    with pytest.raises(RuntimeError, match="inside"):
        with internal_llvm_options({"amdgpu-fly-regplan-print": True}):
            with internal_llvm_options({"amdgpu-fly-manual-fences": 31}):
                assert current_internal_llvm_options() == {
                    "amdgpu-fly-regplan-print": True,
                    "amdgpu-fly-manual-fences": 31,
                }
                raise RuntimeError("inside")
    assert current_internal_llvm_options() == {}


def test_the_options_are_in_the_cache_key(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))

    @flyc.kernel
    def kernel(A: fx.Pointer):
        tid = fx.thread_idx.x
        A[tid] = tid

    @flyc.jit
    def launch(A: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)

    def key():
        flyc.compile(launch, flyc.from_c_void_p(fx.Int32, buf.data_ptr()), compile_only=True)
        return launch._last_compiled[0]

    plain = key()
    with internal_llvm_options({"amdgpu-fly-regplan-print": True}):
        switched = key()
    assert switched != plain
    assert key() == plain
