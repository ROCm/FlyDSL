# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The waves per SIMD a kernel asked for (``waves_per_eu``) beside the ones its registers allow.

Every check of a compile can pass while the kernel's registers allow fewer waves than it asked for: the report
says both numbers, and a ``RegionWarning`` says when the second is lower. The asked number is the lower bound of
the kernel's ``rocdl.waves_per_eu``, which the ``waves_per_eu`` compile hint and the kernel's own ``value_attrs``
both set. Compile-only, so no device is needed.
"""

import warnings

import pytest

from flydsl.compiler import region_report as rr


def _report(asked=None, by_registers=1, by_lds=8, vgprs=243, agprs=32):
    report = {
        "kernel": "attn_0",
        "arch": "gfx942",
        "regions": [{"id": 0, "mode": "manual", "block": "bb.1", "status": "ok"}],
        "occupancy": {
            "vgprs": vgprs,
            "agprs": agprs,
            "sgprs": 37,
            "lds_bytes": 0,
            "waves_per_simd": min(by_registers, by_lds),
            "waves_by_registers": by_registers,
            "waves_by_lds": by_lds,
        },
    }
    rr.add_asked_waves(report, asked)
    return report


def _region_warnings(check, report):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check(report)
    return [str(w.message) for w in caught if issubclass(w.category, rr.RegionWarning)]


def test_fewer_waves_than_asked_is_a_warning_with_both_numbers_and_the_cure():
    (text,) = _region_warnings(rr.check_waves, _report(asked=2))
    assert text == (
        "kernel attn_0 (gfx942): waves_per_eu asks for at least 2 waves per SIMD, and the registers of the compiled "
        "kernel (243 VGPRs, 32 AGPRs) allow 1: the compile passed every check, and the kernel runs with fewer waves "
        "than it asked for. fix: ask for what the registers allow with waves_per_eu=1, or hold fewer registers in "
        "the kernel (the register plan, the values its manual regions keep) until 2 waves fit, if a SIMD of this "
        "target holds 2 waves at all"
    )


def test_the_cure_says_when_the_lds_allows_fewer_waves_than_asked_too():
    (text,) = _region_warnings(rr.check_waves, _report(asked=2, by_lds=1))
    assert text.endswith("if a SIMD of this target holds 2 waves at all (the static LDS of this compile allows 1)")


@pytest.mark.parametrize(
    "asked, by_registers",
    [(0, 1), (None, 1), (4, 4), (4, 8)],
    ids=["not-set", "not-read", "equal", "more"],
)
def test_no_warning_when_nothing_was_asked_or_the_registers_allow_it(asked, by_registers):
    assert _region_warnings(rr.check_waves, _report(asked=asked, by_registers=by_registers)) == []


def test_a_report_without_occupancy_has_nothing_to_compare():
    report = _report(asked=8)
    del report["occupancy"]
    assert _region_warnings(rr.check_waves, report) == []


def test_the_report_text_states_the_asked_waves_beside_the_ones_the_registers_allow():
    def line(report):
        return rr.format_report(report).splitlines()[1]

    tail = "1 waves per SIMD (registers allow 1, LDS allows 8"
    assert line(_report(asked=2)).endswith(f"{tail}; waves_per_eu asks for 2)")
    assert line(_report(asked=0)).endswith(f"{tail}; waves_per_eu not set)")
    # A report from a caller that did not read the number prints as it did.
    assert line(_report()).endswith(f"{tail})")


# ---------------------------------------------------------------------------------------------------------------
# Compiled, gfx942: the number comes from the function attribute, whichever way the kernel got it.


def _compiler():
    """``(flydsl, flyc, fx, torch, CompilationContext)``, or a skip where the build cannot compile a region."""
    torch = pytest.importorskip("torch")
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir._mlir_libs import _mlirDialectsFly
    from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
    from flydsl.compiler.kernel_function import CompilationContext

    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
    except RuntimeError:
        pytest.skip("LLVM built without the fly-region-modes extension")
    return flydsl, flyc, fx, torch, CompilationContext


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """gfx942, a JIT cache of the test's own, no region switch from outside."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)
    return tmp_path


def _compile(hint=None, attr=None):
    """A copy through a manual region, compiled with the ``waves_per_eu`` hint ``hint`` and the kernel's own
    ``rocdl.waves_per_eu`` ``attr``: ``(report, RegionWarning texts)``."""
    flydsl, flyc, fx, torch, CompilationContext = _compiler()

    @flyc.kernel
    def copy(A: fx.Tensor, C: fx.Tensor, tiled_copy: fx.TiledCopy):
        tid = fx.thread_idx.x
        gA = fx.flat_divide(A, tiled_copy.tile_mn)[None, None, fx.block_idx.x, fx.block_idx.y]
        gC = fx.flat_divide(C, tiled_copy.tile_mn)[None, None, fx.block_idx.x, fx.block_idx.y]
        thr = tiled_copy.get_slice(tid)
        thr_gA, thr_gC = thr.partition_S(gA), thr.partition_D(gC)
        rA = fx.make_fragment_like(thr_gA)
        atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        with fx.region("body", mode="manual"):
            fx.copy(atom, thr_gA, rA)
        fx.copy(atom, rA, thr_gC)

    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        tiled = fx.make_tiled_copy_tv(
            atom, fx.make_ordered_layout((4, 16), order=(1, 0)), fx.make_ordered_layout((1, 4), order=(0, 1))
        )
        attrs = None if attr is None else {"rocdl.waves_per_eu": attr}
        copy(A, C, tiled, value_attrs=attrs).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    A = torch.zeros(4, 64, dtype=torch.float32)
    hints = {} if hint is None else {"waves_per_eu": hint}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with CompilationContext.compile_hints(hints):
            compiled = flyc.compile(launch, A, A.clone(), compile_only=True)
    (report,) = compiled.region_reports().values()
    return report, [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]


def test_a_kernel_without_waves_per_eu_gets_the_numbers_and_no_warning(clean):
    report, texts = _compile()
    assert report["waves_asked"] == 0 and texts == []
    assert rr.format_report(report).splitlines()[1].endswith("; waves_per_eu not set)")


def test_the_hint_and_the_kernels_own_attribute_are_both_the_asked_number(clean):
    by_hint, texts = _compile(hint=4)
    assert by_hint["waves_asked"] == 4 and texts == []
    by_attr, texts = _compile(attr=4)
    assert by_attr["waves_asked"] == 4 and texts == []
    assert by_hint["vgpr_budget"] == by_attr["vgpr_budget"] < _compile()[0]["vgpr_budget"]


def test_more_waves_than_a_simd_holds_is_not_applied_and_warns(clean):
    """gfx942 holds 8 waves per SIMD: 9 is dropped (the budget of a kernel without the number), and said."""
    unasked, _ = _compile()
    for report, texts in (_compile(hint=9), _compile(attr=9)):
        assert report["waves_asked"] == 9 and report["vgpr_budget"] == unasked["vgpr_budget"]
        (text,) = texts
        allowed = report["occupancy"]["waves_by_registers"]
        assert "waves_per_eu asks for at least 9 waves per SIMD" in text and f"waves_per_eu={allowed}," in text


def test_a_cache_hit_gives_the_warning_as_a_compile_does(clean, monkeypatch):
    """The second compile of the same kernel is a hit on the disk cache: the stored report is checked again."""
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    from flydsl.compiler import jit_function

    real = jit_function.MlirCompiler.compile.__func__
    compiles = []
    monkeypatch.setattr(
        jit_function.MlirCompiler,
        "compile",
        classmethod(lambda cls, *args, **kwargs: compiles.append(1) or real(cls, *args, **kwargs)),
    )
    first, compiled_texts = _compile(hint=9)
    second, hit_texts = _compile(hint=9)
    assert len(compiles) == 1 and second["waves_asked"] == 9
    assert len(hit_texts) == 1 and hit_texts == compiled_texts
