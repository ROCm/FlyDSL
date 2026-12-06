# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.region``: a span of a kernel with its own mode, checked after code generation.

Compile-only (host tensors are compile placeholders), so no device is needed.
Every test that depends on the region checker first shows the check failing.
"""

import importlib
import json
import os
import re
import typing
import warnings
from pathlib import Path

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import jit_function, region_report
from flydsl.compiler.backends.rocm import (
    HOIST_LLVM_SWITCH,
    REGION_MODES_LLVM_SWITCH,
    REGION_SPANS_LLVM_SWITCH,
    RocmBackend,
)
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.llvm_options import internal_llvm_options
from flydsl.experimental import register_allocation as reg

torch = pytest.importorskip("torch")
# ``flydsl.expr.region`` the attribute is the context manager; this is its module.
region_mod = importlib.import_module("flydsl.expr.region")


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

_ROWS, _COLS = 16, 64
#: What the kernel below is traced with; a test sets it before compiling.
_CFG = {}
#: The text of the inline asm of a variant; the second is longer than a message quotes.
_ASM = {"asm": "s_nop 0", "long_asm": "\n".join(["s_nop 0"] * 9)}


# Plain helpers: Python decides at trace time which variant is traced.
def _sum(rC, rA):
    if _CFG.get("variant") == "other_value":
        rC.store(rA.load() + rA.load())  # the same instruction, fed by another value
    else:
        rC.store(rC.load() + rA.load())


def _busy_before(copy_atom, thr_gA):
    """An edit outside the region: one more fragment that lives through the loop."""
    if _CFG.get("variant") != "busy_outside":
        return None
    extra = fx.make_fragment_like(thr_gA)
    if "outside" in _CFG.get("plan", {}):
        # In registers of the author's choice: this sets how many registers the kernel uses.
        reg.register_place(extra, reg.rocdl.VGPR32, start_idx=_CFG["plan"]["outside"])
    fx.copy(copy_atom, thr_gA, extra)
    return extra


def _busy_after(rC, extra):
    if extra is not None:
        rC.store(rC.load() + extra.load())


@flyc.kernel
def _kernel(A: fx.Tensor, C: fx.Tensor, tiled_copy: fx.TiledCopy, n: fx.Int32):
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

    plan = _CFG.get("plan", {})
    if "place" in plan:
        reg.register_place(rA, reg.rocdl.VGPR32, start_idx=plan["place"])
    if "place_sum" in plan:
        reg.register_place(rC, reg.rocdl.VGPR32, start_idx=plan["place_sum"])
    if "cap" in plan:
        reg.cap(plan.get("cap_region", "body"), vgprs=plan["cap"])

    def accumulate():
        fx.copy(copy_atom, thr_gA, rA)  # loop-invariant
        if _CFG.get("variant") == "wait_after_load":
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        _sum(rC, rA)

    def in_region():
        with fx.region("body", **_CFG.get("region", {})):
            accumulate()
            if _CFG.get("variant") == "nested":
                with fx.region("inner"):
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            if _CFG.get("variant") == "loop":
                for _ in range(n):
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            if _CFG.get("variant") == "branch":
                # A branch on a device value, as the wave that issues a load is picked in a loop body.
                if (tid >> 4) == n:
                    fx.copy(copy_atom, rC, thr_gC)
            if _CFG.get("variant") == "hint":
                fx.rocdl.sched_mfma(1)
            if _CFG.get("variant") in _ASM:
                llvm.inline_asm(None, [], _ASM[_CFG["variant"]], "", has_side_effects=True)
            if _CFG.get("variant") == "wait_inside":
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        if _CFG.get("variant") == "wait_outside":
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)

    def around_loop():
        with fx.region("body", **_CFG.get("region", {})):
            for _ in range(n):
                accumulate()

    def loop():
        if _CFG.get("variant") == "around_loop":
            around_loop()
        else:
            for _ in range(n):
                if _CFG.get("variant") == "no_region":
                    accumulate()
                else:
                    in_region()

    rC.fill(0)
    extra = _busy_before(copy_atom, thr_gA)
    loop()
    _busy_after(rC, extra)
    fx.copy(copy_atom, rC, thr_gC)


@flyc.jit
def _launch(A: fx.Tensor, C: fx.Tensor, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
    tiled_copy = fx.make_tiled_copy_tv(
        copy_atom,
        fx.make_ordered_layout((4, 16), order=(1, 0)),
        fx.make_ordered_layout((1, 4), order=(0, 1)),
    )
    tile_m, tile_n = tiled_copy.tile_mn.unpack()
    _kernel(A, C, tiled_copy, n).launch(grid=(_ROWS // tile_m, _COLS // tile_n, 1), block=(4 * 16, 1, 1), stream=stream)


@pytest.fixture
def compile_region(monkeypatch, tmp_path):
    """compile(region=..., variant=..., hints=...) -> the compiled function.

    ``.counter["n"]`` counts real compiles, ``.counter["ir"]`` is the IR text the last one was given.
    """
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT", "FLYDSL_DUMP_IR", "COMPILE_ONLY"):
        monkeypatch.delenv(name, raising=False)
    # The lock file lives beside the file that declares the region: this test file. Redirect it.
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))

    real = jit_function.MlirCompiler.compile.__func__
    counter = {"n": 0, "ir": ""}

    def counting(cls, *args, **kwargs):
        counter["n"] += 1
        counter["ir"] = args[0]
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(jit_function.MlirCompiler, "compile", classmethod(counting))

    def compile(region=None, variant=None, hints=None, plan=None):
        _CFG.clear()
        _CFG.update(region=region or {}, variant=variant, plan=plan or {})
        _launch._mem_cache.clear()  # only the disk cache may answer
        a, c = torch.zeros(_ROWS, _COLS), torch.zeros(_ROWS, _COLS)
        try:
            return (flyc.compile[hints] if hints else flyc.compile)(_launch, a, c, 5)
        finally:
            _launch.compile_hints = {}

    compile.counter = counter
    compile.lock_file = tmp_path / "kernel.py.regions.lock"
    compile.cache = tmp_path / "cache"
    return compile


def _only_report(compiled) -> dict:
    (report,) = compiled.region_reports().values()
    return report


def _asm(region: dict) -> list:
    return [rec["asm"].split()[0] for rec in region["listing"]]


def _begin_flags(ir_text: str) -> list:
    """The flags of the region begin markers of a kernel's IR, in the order the regions are entered."""
    return [int(flags) for flags in re.findall(r"rocdl\.fly\.region\.begin \d+, (\d+)", ir_text)]


#: What LLVM is given for a region: bit 0 = manual, bit 1 = checked to be exactly what is written.
_AUTO, _ASSIST, _CHECK = 0, 1, 3
#: Bit 2, beside the two of a check region: the compiler adds no wait and no nop in it.
_NOTHING_ADDED = 4
#: Bit 3, beside bit 0 only: loop invariants of the region may leave its loop (``hoist=True``).
_HOIST = 8
_BUILT_WITHOUT = "The code was built without them: on the device it can read a value before it has arrived."
#: The region arguments of a check region.
CHECK = {"mode": "manual", "compiler": "check"}


# ──────────────────────────────────────────────────────────────
# Modes and their overrides
# ──────────────────────────────────────────────────────────────


def test_mode_overrides_resolve_in_order(monkeypatch):
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    assert region_mod.resolve_modes({}) == {}
    assert region_mod.resolve_modes({"region_mode": "manual"}) == {"*": "manual"}
    # The hint has the grammar of the variable: the kernel default, and single regions by name.
    hints = {"region_mode": "*=auto,mma=manual"}
    assert region_mod.resolve_modes(hints) == {"*": "auto", "mma": "manual"}
    assert region_mod.resolve_modes({"region_mode": "mma=manual"}) == {"mma": "manual"}
    # The environment wins over the hint, name by name; a bare mode is the kernel's.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "mma=auto,epi=manual")
    assert region_mod.resolve_modes(hints) == {"*": "auto", "mma": "auto", "epi": "manual"}
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")
    assert region_mod.kernel_mode({}) == "manual" and region_mod.kernel_mode(hints) == "manual"
    monkeypatch.setenv("FLYDSL_REGION_MODE", "mma=fast")
    with pytest.raises(ValueError, match="FLYDSL_REGION_MODE: the mode of region 'mma'"):
        region_mod.resolve_modes({})
    monkeypatch.setenv("FLYDSL_REGION_MODE", "mma")
    with pytest.raises(ValueError, match='a kernel\'s mode must be "auto" or "manual"'):
        region_mod.resolve_modes({})
    monkeypatch.delenv("FLYDSL_REGION_MODE")
    with pytest.raises(TypeError, match="the region_mode hint: expected a string"):
        region_mod.resolve_modes({"region_mode": {"mma": "manual"}})


@pytest.mark.parametrize(
    "argument, wrong_types, wrong_value, message",
    [
        ("name", (1, None, ["body"]), "two words", "region name must match"),
        ("mode", (1, True, ["manual"]), "fast", "region mode must be one of auto, manual, got"),
        ("compiler", (1, True, ["check"]), "strict", "region compiler must be one of assist, check, none, got"),
        ("hazards", (0, False, ["fix"]), "ignore", "region hazards must be one of warn, error, fix, got"),
        # The annotation is a bool, "literal" or "digest": 1 is none of them, although 1 == True.
        ("lock", (1, 0, None, []), "order", 'region lock must be False, True, "literal" or "digest", got'),
    ],
)
def test_a_wrong_type_is_a_type_error_and_a_wrong_value_a_value_error(argument, wrong_types, wrong_value, message):
    def region(value):
        if argument == "name":
            return fx.region(value)
        return fx.region("body", **{**CHECK, argument: value})

    for value in wrong_types:
        with pytest.raises(TypeError, match=re.escape(message)) as wrong:
            region(value)
        # The text up to its cure, where it has one.
        assert str(wrong.value).split(". fix: ")[0].endswith(f"got {value!r}")
    with pytest.raises(ValueError, match=re.escape(message)) as wrong:
        region(wrong_value)
    assert str(wrong.value).split(". fix: ")[0].endswith(f"got {wrong_value!r}")


def test_mode_and_compiler_are_given_by_keyword():
    with pytest.raises(TypeError, match="positional argument"):
        fx.region("body", "manual")
    # The signature shows the legal values, and they are the ones the region checks.
    hints = typing.get_type_hints(fx.region.__init__)
    assert typing.get_args(hints["mode"]) == region_mod.MODES
    # None is a value of none of the three: an argument that is not written has its default.
    assert typing.get_args(hints["compiler"]) == region_mod.COMPILERS
    assert typing.get_args(hints["hazards"]) == region_mod.HAZARDS
    with pytest.raises(TypeError, match="positional argument"):
        fx.region("body", "manual", "check", "fix")


def test_compiler_none_is_a_level():
    """The third level is written like the other two; ``tests/unit/test_region_none.py`` has what it does."""
    region = fx.region("body", mode="manual", compiler="none")
    assert (region.declared, region.declared_compiler, region.lock) == ("manual", "none", False)
    # The two arguments that are about what the compiler does in a region are not for it.
    with pytest.raises(ValueError, match="hazards='fix' on a compiler=\"none\" region"):
        fx.region("body", mode="manual", compiler="none", hazards="fix")
    with pytest.raises(ValueError, match='lock=True on a compiler="none" region'):
        fx.region("body", mode="manual", compiler="none", lock=True)


def test_python_none_is_not_a_value_of_compiler_or_hazards():
    """Not written is not ``None``: the error names what to do for the default, and the level called "none"."""
    for mode in ({"mode": "manual"}, {"mode": "auto"}, {}):
        with pytest.raises(TypeError, match="compiler=None is not a level") as no:
            fx.region("body", compiler=None, **mode)
        assert "leave it out for assist" in str(no.value) and 'the none level is the string "none"' in str(no.value)
    for level in ({"mode": "manual", "compiler": "check"}, {"mode": "manual"}, {}):
        with pytest.raises(TypeError, match="hazards=None is not a value") as no:
            fx.region("body", hazards=None, **level)
        assert str(no.value).endswith(
            'fix: leave hazards= out, which is "warn" on gfx942 and gfx950 and "fix" on other targets.'
        )
    # Not written, the error for another argument says so, and shows no object.
    with pytest.raises(ValueError, match="compiler=not written"):
        fx.region("body", mode="manual", hazards="warn")


def test_python_none_is_not_a_value_of_mode():
    """Not written, a region has the kernel's mode; a written ``None`` is refused, as for the other two."""
    for more in ({}, {"lock": True}, {"compiler": "check"}, {"hazards": "fix"}):
        with pytest.raises(TypeError) as no:
            fx.region("body", mode=None, **more)
        assert str(no.value) == 'region "body": mode=None is not a mode: leave it out for the kernel\'s mode'
    # Left out, the mode is the kernel's: nothing is declared.
    assert fx.region("body").declared is None and fx.region("body", lock=True).declared is None
    assert fx.region("body", mode="manual").declared == "manual"


def test_a_region_written_auto_has_no_lock():
    for lock in (True, "literal"):
        with pytest.raises(ValueError, match=f'lock={lock!r} on a region written mode="auto"') as no:
            fx.region("body", mode="auto", lock=lock)
        assert 'which an "auto" region leaves to the compiler' in str(no.value)
    # Only the written "auto": a region without a mode may be manual, by the kernel default or a switch.
    fx.region("body", mode="auto", lock=False)
    fx.region("body", lock=True)
    fx.region("body", mode="manual", lock="literal")


def _compile_locked_unwritten(hints):
    """A locked region with no mode written: the kernel's mode decides whether the lock applies."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("sum", lock=True):
            y = A[tid] + tid
        C[tid] = y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    with CompilationContext.compile_hints(hints):
        return flyc.compile(launch, ptr, ptr, compile_only=True)


def test_a_lock_on_a_region_auto_by_the_kernel_mode_names_its_line(monkeypatch, tmp_path):
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    monkeypatch.delenv("FLYDSL_REGION_LOCK", raising=False)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for hints in ({}, {"region_mode": "*=auto"}):
        with pytest.raises(flydsl.RegionError) as no:
            _compile_locked_unwritten(hints)
        assert str(no.value).startswith('region "sum": lock=True on a region that is "auto" in this kernel')
        assert no.value.diagnostics[0].message.endswith('fix: write mode="manual" on the region, or leave lock= out.')
        frame = no.value.diagnostics[0].chain[0]
        lines = Path(__file__).read_text().splitlines()
        line = next(n for n, text in enumerate(lines, 1) if 'region("sum", lock=True):' in text)
        assert (Path(frame.filename).name, frame.line) == (Path(__file__).name, line)
    # Manual by the kernel's mode, the same region is locked: the lock is written into tmp_path, where _user_file
    # points.
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    _compile_locked_unwritten({"region_mode": "manual"})
    assert (tmp_path / "kernel.py.regions.lock").exists()


def test_every_retired_spelling_fails_from_one_place_with_the_line_to_write(monkeypatch):
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    # Not spelled out: scripts/check_docs_api.py takes a name the tests use for one that exists.
    old_name = "fx.rocdl." + "mi"
    check = 'mode="manual", compiler="check"'
    cases = [
        (ValueError, lambda: fx.region("body", mode="exact"), 'fx.region(mode="exact")', check),
        (
            ValueError,
            lambda: region_mod.resolve_modes({"region_mode": "body=exact"}),
            'the switch value "exact"',
            check,
        ),
        (
            TypeError,
            lambda: region_mod.resolve_modes({"region_modes": {"*": "auto", "mma": "manual"}}),
            "the compile hint region_modes",
            'region_mode="*=auto,mma=manual"',
        ),
        (
            TypeError,
            lambda: region_mod.resolve_modes({"region_mode": "manual", "region_modes": "mma=auto"}),
            "the compile hint region_modes",
            'region_mode="mma=auto"',
        ),
        # The old hint took "exact" for a region; a switch sets only the mode, so the line to write says "manual".
        (
            TypeError,
            lambda: region_mod.resolve_modes({"region_modes": {"*": "auto", "body": "exact"}}),
            "the compile hint region_modes",
            'region_mode="*=auto,body=manual"',
        ),
        (AttributeError, lambda: getattr(fx.rocdl, "mi"), old_name, "fx.rocdl.mir"),
        (
            TypeError,
            lambda: fx.region("body", mode="manual", padding="error"),
            "fx.region(padding=...)",
            'hazards="error"',
        ),
    ]
    for error, call, spelling, line in cases:
        with pytest.raises(error) as failed:
            call()
        text = str(failed.value)
        assert f"{spelling} is gone" in text, text
        # What to write instead is a line of its own, to paste.
        assert line is None or f"    {line}" in text.splitlines(), text
    assert {spelling for _error, _call, spelling, _line in cases} == set(region_mod._RETIRED)
    # The line for the old "exact" is one that is accepted, and the text says where its level is written.
    with pytest.raises(TypeError) as failed:
        region_mod.resolve_modes({"region_modes": {"body": "exact"}})
    assert 'compiler="check", is written in the source' in str(failed.value)
    assert region_mod.resolve_modes({"region_mode": "body=manual"}) == {"body": "manual"}
    # Without "exact" the text does not speak of a level.
    with pytest.raises(TypeError) as failed:
        region_mod.resolve_modes({"region_modes": {"body": "manual"}})
    assert 'compiler="check"' not in str(failed.value)

    # One place: every one of them asks the same function for its error.
    class Asked(Exception):
        pass

    monkeypatch.setattr(region_mod, "retired", lambda spelling, source="", **fill: Asked(spelling))
    for _error, call, spelling, _line in cases:
        with pytest.raises(Asked, match=re.escape(spelling)):
            call()


def test_compiler_is_written_together_with_mode_manual():
    with pytest.raises(ValueError, match="region compiler must be one of"):
        fx.region("body", mode="manual", compiler="strict")
    # Not with "auto", and not without a mode: the kernel default or a switch may make that region either.
    for mode in ({"mode": "auto"}, {}):
        for level in ("assist", "check"):
            with pytest.raises(ValueError, match='compiler= goes with a written mode="manual"'):
                fx.region("body", compiler=level, **mode)
    for level in ("assist", "check"):
        fx.region("body", mode="manual", compiler=level)


def test_hazards_is_written_on_a_check_region_only_and_the_error_says_why():
    with pytest.raises(ValueError, match="region hazards must be one of warn, error, fix, got 'ignore'"):
        fx.region("body", mode="manual", compiler="check", hazards="ignore")
    others = ({"mode": "manual", "compiler": "assist"}, {"mode": "manual"}, {"mode": "auto"}, {})
    # Any value, the default one too.
    for value in region_mod.HAZARDS:
        fx.region("body", mode="manual", compiler="check", hazards=value)
        for other in others:
            with pytest.raises(ValueError, match='hazards= goes with a written mode="manual", compiler="check"') as no:
                fx.region("body", hazards=value, **other)
            # Why: there is nothing to choose in such a region.
            assert 'compiler="assist" always adds' in str(no.value) and "decides everything" in str(no.value)
            assert (
                f'fix: leave hazards= out, or write fx.region("body", mode="manual", compiler="check", '
                f"hazards={value!r})"
            ) in str(no.value)


def test_padding_is_removed_and_the_error_gives_the_hazards_to_write():
    for value, hazards in (("error", "error"), ("report", "fix")):
        with pytest.raises(TypeError, match="is gone") as failed:
            fx.region("body", mode="manual", padding=value)
        assert f'    hazards="{hazards}"' in str(failed.value).splitlines()
    # Any other keyword the region does not have is Python's own error.
    with pytest.raises(TypeError, match="unexpected keyword argument 'paddings'"):
        fx.region("body", paddings="error")


@pytest.mark.parametrize("value", ["exact", "check", "assist"])
def test_a_switch_sets_only_auto_or_manual(monkeypatch, value):
    """The compiler level is written in the source: no hint and no variable takes one, nor the old "exact"."""
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    texts = []
    for hints in ({"region_mode": value}, {"region_mode": f"*={value}"}, {"region_mode": f"body={value}"}):
        with pytest.raises(ValueError) as failed:
            region_mod.resolve_modes(hints)
        texts.append(str(failed.value))
    for spec in (value, f"*=auto,body={value}"):
        monkeypatch.setenv("FLYDSL_REGION_MODE", spec)
        with pytest.raises(ValueError, match="^FLYDSL_REGION_MODE: ") as failed:
            region_mod.resolve_modes({})
        texts.append(str(failed.value))
    assert all("in the source" in text and '"auto" / "manual"' in text for text in texts), texts
    if value == "exact":
        # One message for the hint and the variable, behind the name of the switch.
        assert len({text.partition(": ")[2] for text in texts}) == 1
        assert '    mode="manual", compiler="check"' in texts[0].splitlines()
    else:
        assert all("compiler=" in text and repr(value) in text for text in texts), texts


def test_manual_region_is_checked_and_an_auto_region_is_only_named(compile_region):
    auto = compile_region()
    manual = compile_region(region={"mode": "manual"})
    assert compile_region.counter["n"] == 2

    report = _only_report(manual)
    assert report["kernel_mode"] == "auto" and report["status"] == "ok" and report["tagged"]
    (body,) = report["regions"]
    assert (body["name"], body["mode"], body["status"], body["order"]["result"]) == ("body", "manual", "ok", "ok")
    # What is written in the region is emitted in it, the loop-invariant load included.
    assert _asm(body)[0].startswith("global_load") and "v_pk_add_f32" in _asm(body)
    assert report["fenced_loops"]

    auto_report = _only_report(auto)
    (auto_body,) = auto_report["regions"]
    assert (auto_body["name"], auto_body["mode"], auto_body["order"]["result"]) == ("body", "auto", "unchecked")
    assert not auto_report["fenced_loops"]
    # A kernel without a region, in the default mode, has no report at all.
    assert compile_region(variant="no_region").region_reports() == {}


def _loop_block(report: dict) -> dict:
    """The block of a manual kernel's report that holds the accumulation."""
    (block,) = [r for r in report["regions"] if "v_pk_add_f32" in _asm(r)]
    return block


def test_an_instruction_moved_out_of_its_loop_is_reported(compile_region, monkeypatch):
    """A pass that has no hook to ask is not fenced: what it moves is detected.

    Partial redundancy elimination does the loop-invariant load once, before
    the loop. In manual-mode code that is an error that names the load; the
    author writes it before the loop.
    """
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")
    moved = r"moved: 'global_load_dwordx4 .*' in bb\.\d+ \(load\.as1\) was written inside a loop and is outside it"
    with pytest.raises(flydsl.RegionError, match=moved):
        compile_region(variant="no_region")
    assert not list(compile_region.cache.rglob("*.pkl"))

    # With the load in a region of its own the markers keep it in place, and the report says so.
    report = _only_report(compile_region())
    assert report["status"] == "ok" and report["kernel_mode"] == "manual"
    assert any(m.startswith("global_load") for m in _asm(_loop_block(report)))

    # In the default mode the compiler may move it: nothing is reported.
    monkeypatch.delenv("FLYDSL_REGION_MODE")
    assert compile_region(variant="no_region").region_reports() == {}


def test_a_manual_loop_without_its_fence_is_reported(compile_region):
    # 31 drops bit 32, the loop metadata that keeps loop-invariant code motion off the loop.
    with pytest.raises(flydsl.RegionError, match="loop-fence: the loop at bb.* does not carry its fence"):
        with internal_llvm_options({"amdgpu-fly-manual-fences": 31}):
            compile_region(region={"mode": "manual"})


def test_the_level_decides_what_a_wait_the_compiler_needs_becomes(compile_region):
    # The region is the accumulation of this file's kernel, so as a check region it fails for other
    # reasons too (test_check_rejects_...). This test is about the waits; one error carries every finding.
    # The sum uses the load right after it, so the compiler has to wait for the load.
    # compiler="check": the wait would be a warning. A compile that fails gives the error and no warning:
    # the instruction the wait is for is itself refused.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(flydsl.RegionError) as failed:
            compile_region(region=CHECK)
    assert not [w for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    assert "unassigned: " in str(failed.value) and "fx.rocdl.s_waitcnt" not in str(failed.value)
    # In the report: the compiler added nothing in the region, and the wait is what the region needs.
    (body,) = failed.value.report["regions"]
    assert body["added_lines"] == [] and [need["would_add"] for need in body["findings"]] == ["s_waitcnt vmcnt(0)"]
    assert not list(compile_region.cache.rglob("*.pkl"))
    # So a filter that makes the warning an error cannot hide the violation behind the wait.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionError, match="unassigned: "):
            compile_region(region=CHECK)

    # hazards="error": the wait, behind the first instruction of straight-line code, is one of the findings
    # of the error. It names the instruction the wait is for, and the call that writes the wait.
    with pytest.raises(flydsl.RegionError) as strict:
        compile_region(region=dict(CHECK, hazards="error"))
    text = str(strict.value)
    assert "'s_waitcnt vmcnt(0)' for pos 1" in text and "v_pk_add_f32" in text
    assert "write fx.rocdl.wait(vmcnt=0) to own it" in text and "unassigned: " in text
    assert not list(compile_region.cache.rglob("*.pkl"))

    failing = compile_region.counter["n"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        # compiler="assist", written or not: the wait is added and reported, and nothing warns. No lock is
        # involved either way.
        for region in ({"mode": "manual"}, {"mode": "manual", "compiler": "assist"}):
            (body,) = _only_report(compile_region(region=region))["regions"]
            assert body["status"] == "ok" and [p["origin"] for p in body["added_lines"]] == ["compiler"]
            assert body["added"]["waits"] == 1
        # Written or not is the same region: one compile, then the cache.
        assert compile_region.counter["n"] == failing + 1

        # The author writes the wait: it is the author's, the compiler adds none, and nothing warns.
        with pytest.raises(flydsl.RegionError) as written:
            compile_region(region=CHECK, variant="wait_after_load")
    (body,) = written.value.report["regions"]
    assert [(p["asm"], p["origin"]) for p in body["added_lines"]] == [("s_waitcnt vmcnt(0) lgkmcnt(0)", "author")]


def test_override_switches_the_region_without_a_stale_cache_hit(compile_region, monkeypatch):
    auto = compile_region().binaries()
    manual = compile_region(region={"mode": "manual"}).binaries()
    assert compile_region.counter["n"] == 2

    # Same source as `auto`; the environment makes the region manual: the manual binary, from the cache.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "body=manual")
    assert compile_region().binaries() == manual
    assert compile_region.counter["n"] == 2
    # The hint does the same, and the environment wins over the source.
    monkeypatch.delenv("FLYDSL_REGION_MODE")
    assert compile_region(hints={"region_mode": "body=manual"}).binaries() == manual
    monkeypatch.setenv("FLYDSL_REGION_MODE", "body=auto")
    assert compile_region(region={"mode": "manual"}).binaries() == auto
    assert compile_region.counter["n"] == 2

    # Kernel level: another binary, compiled, with every block reported.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")
    kernel_level = compile_region()
    assert compile_region.counter["n"] == 3
    report = _only_report(kernel_level)
    assert report["kernel_mode"] == "manual"
    assert {r["mode"] for r in report["regions"]} == {"manual"}
    assert len(list(compile_region.cache.rglob("*.pkl"))) == 3


def test_the_level_reaches_llvm_as_the_flags_of_the_begin_marker(compile_region, monkeypatch):
    compile_region()
    assert _begin_flags(compile_region.counter["ir"]) == [_AUTO]
    compile_region(region={"mode": "manual"})
    assert _begin_flags(compile_region.counter["ir"]) == [_ASSIST]
    with pytest.raises(flydsl.RegionError):
        compile_region(region=dict(CHECK, hazards="fix"))  # the wait it needs is not this test's
    assert _begin_flags(compile_region.counter["ir"]) == [_CHECK]
    assert compile_region.counter["n"] == 3

    # A region without compiler= is "assist" wherever it is: in a manual kernel, and inside a manual region.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")
    compile_region(variant="nested")
    assert _begin_flags(compile_region.counter["ir"]) == [_ASSIST, _ASSIST]


def test_hoist_is_written_on_a_manual_assist_region_only_and_the_error_says_why():
    with pytest.raises(TypeError, match="region hoist must be True or False, got 1"):
        fx.region("body", mode="manual", hoist=1)
    for region, why in (
        ({}, 'write mode="manual" on the region itself'),
        ({"mode": "auto"}, 'in "auto" code the compiler moves loop invariants anyway'),
        (CHECK, 'a compiler="check" region is emitted as written, nothing leaves it'),
        ({"mode": "manual", "compiler": "none"}, 'a compiler="none" region is emitted as written, nothing leaves it'),
    ):
        with pytest.raises(
            ValueError, match='hoist=True is written only with mode="manual" and compiler="assist"'
        ) as no:
            fx.region("body", hoist=True, **region)
        assert why in str(no.value)
        fx.region("body", hoist=False, **region)  # False is what not writing it is
    fx.region("body", mode="manual", hoist=True)
    fx.region("body", mode="manual", compiler="assist", hoist=True)


def _has_hoist_switch() -> bool:
    try:
        _mlirDialectsFly.set_llvm_option_int(
            HOIST_LLVM_SWITCH, _mlirDialectsFly.set_llvm_option_int(HOIST_LLVM_SWITCH, 0)
        )
        return True
    except RuntimeError:
        return False


def test_hoist_reaches_llvm_as_a_flag_and_a_switch(compile_region, monkeypatch):
    """``hoist=True`` is bit 3 of the begin marker, ``"hoist"`` in the region table, and the switch at 1.

    No other region and no other kernel gets either: their LLVM options do not change.
    """
    asked = []
    real = RocmBackend.required_llvm_options

    def spy(self, module=None, *, compile_hints):
        options = real(self, module, compile_hints=compile_hints)
        asked.append(options)
        return options

    monkeypatch.setattr(RocmBackend, "required_llvm_options", spy)
    built = _has_hoist_switch()
    for region, variant, flags, hoisted in (
        ({"mode": "manual", "hoist": True}, None, _ASSIST | _HOIST, True),
        ({"mode": "manual", "hoist": True}, "around_loop", _ASSIST | _HOIST, True),
        ({"mode": "manual"}, None, _ASSIST, False),
        ({}, None, _AUTO, False),
        # Not inherited: the inner region says it itself.
        ({"mode": "manual", "hoist": True}, "nested", [_ASSIST | _HOIST, _ASSIST], True),
    ):
        asked.clear()
        if variant == "nested":
            monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")  # the inner region is manual-mode code too
        refused = None
        try:
            compile_region(region=region, variant=variant)
        except RuntimeError as err:
            refused = str(err)
        # An LLVM without the switch refuses the compile that needs it, by name; it never drops the switch.
        assert (refused is not None) == (hoisted and not built), refused
        assert refused is None or HOIST_LLVM_SWITCH in refused, refused
        monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
        expected = flags if isinstance(flags, list) else [flags]
        assert _begin_flags(compile_region.counter["ir"]) == expected, region
        assert (asked[-1].get(HOIST_LLVM_SWITCH) == 1) is hoisted, (region, asked[-1])
        assert isinstance(asked[-1].get(HOIST_LLVM_SWITCH, 0), int) and not isinstance(
            asked[-1].get(HOIST_LLVM_SWITCH), bool
        )
        # The region table, a JSON string attribute of the IR: only a hoist=True region has the key.
        assert compile_region.counter["ir"].count("\\22hoist\\22: true") == (1 if hoisted else 0), region

    # A switch that makes the region "auto" makes it auto code: no flag and no switch, so the same
    # compile as the auto region above, which the cache answers.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "body=auto")
    compiles = compile_region.counter["n"]
    compile_region(region={"mode": "manual", "hoist": True})
    assert compile_region.counter["n"] == compiles


@pytest.mark.parametrize("arch, asked", [("gfx942", True), ("gfx950", True), ("gfx1250", False)])
def test_hazards_reaches_llvm_as_a_flag_of_the_begin_marker(compile_region, monkeypatch, arch, asked):
    """``hazards="warn"`` and ``"error"`` of a check region ask the compiler to add no wait and no nop in it.

    On gfx942 and gfx950; for another target the compiler adds what it needs whatever the value.
    """
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    nothing_added = _NOTHING_ADDED if asked else 0
    for region, flags in (
        (CHECK, _CHECK | nothing_added),  # not written is "warn"
        (dict(CHECK, hazards="warn"), _CHECK | nothing_added),
        (dict(CHECK, hazards="error"), _CHECK | nothing_added),
        (dict(CHECK, hazards="fix"), _CHECK),
        # No other level has the choice.
        ({"mode": "manual", "compiler": "assist"}, _ASSIST),
        ({}, _AUTO),
    ):
        compile_region.counter["ir"] = ""
        try:
            compile_region(region=region)
        except flydsl.RegionError:
            pass  # the accumulation is not a check region: what this test reads is the IR the compiler was given
        assert _begin_flags(compile_region.counter["ir"]) == [flags], region


def test_a_switch_sets_the_mode_of_a_check_region_and_not_its_level(compile_region, monkeypatch, capsys):
    auto = compile_region().binaries()
    assert compile_region.counter["n"] == 1

    # Set to "auto", a check region is an auto region: none of its checks, no error, the binary of the cache.
    # What its hazards= says is for the check region it is not then: any value is the same auto region.
    # The source does not say so, so each such compile says it once, and names the switch that did it: the hint,
    # written in the code, by a warning; the variable, a setting of the build, on stderr.
    hint, variable = "the region_mode hint", "FLYDSL_REGION_MODE"
    for switch, source in (
        ({"env": "body=auto"}, variable),
        ({"hints": {"region_mode": "body=auto"}}, hint),
        ({"env": "body=auto", "hazards": "error"}, variable),
        # The variable wins over the hint.
        ({"env": "body=auto", "hints": {"region_mode": "body=manual"}}, variable),
    ):
        if "env" in switch:
            monkeypatch.setenv("FLYDSL_REGION_MODE", switch["env"])
        region = dict(CHECK, hazards=switch["hazards"]) if "hazards" in switch else CHECK
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            switched = compile_region(region=region, hints=switch.get("hints"))
        monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
        said = [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]
        err = [line for line in capsys.readouterr().err.splitlines() if "compiled as" in line]
        (warning,) = said if source == hint else err
        assert not (err if source == hint else said), (said, err)
        assert warning == (
            f'{source}: region "body" is compiled as "auto" for this compile: the checks of its level are off and '
            "its instructions are not kept as written (order and encodings are the compiler's); placements and the "
            f"register plan still apply. fix: run the checks of the region on a build without {source}."
        ), warning
        assert switched.binaries() == auto and compile_region.counter["n"] == 1
        (body,) = _only_report(switched)["regions"]
        assert (body["mode"], body["order"]["result"]) == ("auto", "unchecked")

    # An assist region set to "auto" loses no check: nothing warns.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "body=auto")
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        for region in ({"mode": "manual"}, {"mode": "manual", "compiler": "assist"}):
            assert compile_region(region=region).binaries() == auto

    # Set to "manual", by name or as the kernel default, it stays a check region: its own findings, no more.
    for env in ("body=manual", "manual"):
        monkeypatch.setenv("FLYDSL_REGION_MODE", env)
        with warnings.catch_warnings():
            warnings.simplefilter("error", flydsl.RegionWarning)
            with pytest.raises(flydsl.RegionError, match="unassigned: "):
                compile_region(region=CHECK)
        assert _begin_flags(compile_region.counter["ir"]) == [_CHECK | _NOTHING_ADDED]


def test_a_switch_that_names_no_region_is_an_error_for_the_hint_and_a_warning_for_the_variable(
    compile_region, monkeypatch
):
    """A mistyped name switches nothing: an A/B run with it would measure one build twice."""
    manual = {"mode": "manual"}
    # The hint is this compile's: an error, behind the trace and before anything is compiled.
    with pytest.raises(ValueError, match="^the region_mode hint: no region is named 'bdoy'") as no:
        compile_region(region=manual, hints={"region_mode": "*=auto,bdoy=auto"})
    assert "the regions of this compile are: body" in str(no.value)
    assert compile_region.counter["n"] == 0
    # The variable is every kernel's of the process: a warning with the same content, and the compile goes on.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "bdoy=auto")
    with pytest.warns(flydsl.RegionWarning) as caught:
        compiled = compile_region(region=manual)
    (warning,) = [str(w.message) for w in caught]
    assert warning == str(no.value).replace("the region_mode hint", "FLYDSL_REGION_MODE")
    assert [r["mode"] for r in _only_report(compiled)["regions"]] == ["manual"]
    # A kernel without a region.
    with pytest.warns(flydsl.RegionWarning, match="no region is named 'bdoy'; this compile has no region"):
        compile_region(variant="no_region")

    # A name some region of the compile has, and "*", which is no name: nothing.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        monkeypatch.setenv("FLYDSL_REGION_MODE", "*=auto,inner=auto")
        compile_region(variant="nested", hints={"region_mode": "body=auto"})
        # Every region of every kernel of the compile counts, and each by the name that is written:
        # a helper traced twice declares "mma" and "mma.2", and a switch names both as "mma".
        monkeypatch.delenv("FLYDSL_REGION_MODE")
        region_mod.check_switch_names({"region_mode": "mma=manual,epi=auto"}, ["mma", "mma", "epi"])
    with pytest.raises(
        ValueError,
        match="no region is named 'mma.2'; the regions of this compile are: epi, mma\\. fix: name one of them",
    ):
        region_mod.check_switch_names({"region_mode": "mma.2=manual"}, ["mma", "mma", "epi"])


def test_current_compiler_is_the_level_of_the_innermost_region(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    seen = {}

    def note(where):
        seen[where] = (region_mod.current_mode(), region_mod.current_compiler())

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]
        note("kernel")
        with fx.region("a"):
            note("auto region")
        with fx.region("m", mode="manual"):
            note("assist region")
            with fx.region("c", mode="manual", compiler="check"):
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                note("check region")
            note("behind the check region")
        C[tid] = x

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    flyc.compile(launch, ptr, ptr, compile_only=True)
    # Outside every region and in auto code no level was written: "assist".
    assert seen == {
        "kernel": ("auto", "assist"),
        "auto region": ("auto", "assist"),
        "assist region": ("manual", "assist"),
        "check region": ("manual", "check"),
        "behind the check region": ("manual", "assist"),
    }


def test_check_rejects_arithmetic_and_registers_without_a_placement(compile_region):
    """A check region holds instruction-level ops only, and every register it defines is placed.

    The accumulation is neither: the sum is arithmetic, and nothing places the
    registers of the load and of the sum. The same region is fine with the
    compiler assisting.
    """
    with pytest.raises(flydsl.RegionError) as failed:
        compile_region(region=dict(CHECK, hazards="fix"))  # the wait it needs is not this test's
    text = str(failed.value)
    assert "check: 'v_pk_add_f32" in text and "(fadd) is not an instruction-level op" in text
    assert "unassigned: " in text and "GLOBAL_LOAD_DWORDX4" in text and "which has no placement" in text
    # The heading names the level that was written; LLVM's names of its findings stay.
    assert re.search(r'^region "body" \(kernel\.py:\d+\) \(check, bb\.\d+\):$', text, re.M) and "(exact," not in text
    (body,) = failed.value.report["regions"]
    assert (body["mode"], body["compiler"], body["status"]) == ("manual", "check", "violation")
    assert not list(compile_region.cache.rglob("*.pkl"))

    (body,) = _only_report(compile_region(region={"mode": "manual"}))["regions"]
    assert body["status"] == "ok"


@pytest.mark.parametrize(
    "region, variant, env, message",
    [
        ({"mode": "manual"}, "nested", None, '"inner" is "auto" inside the "manual" region "body"'),
        (CHECK, "nested", None, '"inner" is inside the compiler="check" region "body"'),
        (CHECK, "loop", None, "straight-line code without a dynamic loop or branch: scf.for is inside it"),
        (CHECK, "branch", None, "straight-line code without a dynamic loop or branch: scf.if is inside it"),
        (CHECK, "asm", None, "holds no inline asm"),
        ({"mode": "manual"}, "hint", None, 'scheduling hint, and it is written in "manual" code'),
        # There are two modes: the code of a check region is "manual" code.
        (CHECK, "hint", None, 'scheduling hint, and it is written in "manual" code'),
        ({"mode": "auto"}, None, "manual", '"auto" inside a "manual" kernel'),
        ({}, None, "*=manual,body=auto", '"auto" inside a "manual" kernel'),
    ],
)
def test_restrictions_are_trace_time_errors(compile_region, monkeypatch, region, variant, env, message):
    if env:
        monkeypatch.setenv("FLYDSL_REGION_MODE", env)
    with pytest.raises(ValueError, match=message):
        compile_region(region=region, variant=variant)
    assert compile_region.counter["n"] == 0
    # The failed trace leaves no region open: the next kernel traces normally.
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    compile_region()


def test_a_scheduling_hint_is_allowed_in_an_auto_region(compile_region):
    compile_region(variant="hint")


def test_a_check_region_holds_no_inline_asm(compile_region):
    """The compiler does not look into the text of inline asm, so a check region with it would be checked in part."""
    for hazards in region_mod.HAZARDS:
        with pytest.raises(ValueError, match='^region "body" is compiler="check" and holds no inline asm') as no:
            compile_region(region=dict(CHECK, hazards=hazards), variant="asm")
        # The op has no source line of its own: the message quotes its text.
        assert '("s_nop 0")' in str(no.value) and "fx.rocdl.mir(..., out=...)" in str(no.value)
    with pytest.raises(ValueError, match="holds no inline asm") as no:
        compile_region(region=CHECK, variant="long_asm")
    assert '("' + "s_nop 0\\n" * 7 + 's_no...")' in str(no.value)
    assert compile_region.counter["n"] == 0

    # The compiler assisting, the same body compiles, and the inline asm is one entry of the listing.
    (body,) = _only_report(compile_region(region={"mode": "manual"}, variant="asm"))["regions"]
    assert body["status"] == "ok" and "inlineasm" in _asm(body)
    # A switch makes the region an auto region for this compile, which holds inline asm as it holds a loop.
    with pytest.warns(flydsl.RegionWarning, match='region "body" is compiled as "auto" for this compile'):
        compile_region(region=CHECK, variant="asm", hints={"region_mode": "body=auto"})


@pytest.mark.parametrize("helper, operands", [("cvt_off_f32_i4", 1), ("cvt_pk_bf16_f32", 2)])
def test_a_check_region_holds_no_inline_asm_of_a_helper(monkeypatch, tmp_path, helper, operands):
    """These ``fx.rocdl`` helpers write inline asm: a check region refuses them as it refuses ``llvm.inline_asm``."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]
        with fx.region("body", **CHECK):
            getattr(fx.rocdl, helper)(*[x] * operands)
        C[tid] = x

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    with pytest.raises(ValueError, match='^region "body" is compiler="check" and holds no inline asm'):
        flyc.compile(launch, ptr, ptr, compile_only=True)


def test_inline_asm_in_front_of_a_check_region_is_not_in_it(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]
        llvm.inline_asm(None, [], "s_nop 0", "", has_side_effects=True)
        with fx.region("body", **CHECK):
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        C[tid] = x

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    (body,) = _only_report(flyc.compile(launch, ptr, ptr, compile_only=True))["regions"]
    assert body["status"] == "ok" and "inlineasm" not in _asm(body)


# ──────────────────────────────────────────────────────────────
# Branches, loops and regions inside a region
# ──────────────────────────────────────────────────────────────


def _parts(report: dict, name: str) -> dict:
    """The parts of the region called ``name``, by part name."""
    return {r.get("part", "0"): r for r in report["regions"] if r.get("name") == name}


def test_a_manual_region_may_hold_a_branch(compile_region, monkeypatch):
    """The region is checked and reported per block; each block is named by its place in the source."""
    report = _only_report(compile_region(region={"mode": "manual"}, variant="branch"))
    assert report["status"] == "ok"
    parts = _parts(report, "body")
    # In the report the parts are in the order the compiler laid the blocks out; the names are the source's.
    assert sorted(parts) == ["0", "0.then.0", "1"]
    assert {part["status"] for part in parts.values()} == {"ok"}
    assert {part["mode"] for part in parts.values()} == {"manual"}
    # What is written before the branch is in the first part, what is written in it is in the arm.
    assert _asm(parts["0"])[0].startswith("global_load") and "v_pk_add_f32" in _asm(parts["0"])
    assert any(m.startswith("global_store") for m in _asm(parts["0.then.0"]))
    # The instructions that switch lanes off and on are between the parts, in no listing.
    assert not any("exec" in rec["asm"] for part in parts.values() for rec in part["listing"])

    # The control: without the switch of the extension a region is one block, and this one is a violation.
    real = RocmBackend.required_llvm_options

    def without_spans(self, module=None, *, compile_hints):
        options = real(self, module, compile_hints=compile_hints)
        options.pop(REGION_SPANS_LLVM_SWITCH, None)
        return options

    monkeypatch.setattr(RocmBackend, "required_llvm_options", without_spans)
    with pytest.raises(flydsl.RegionError, match="one-block: region 1 begins in bb.* and does not end there"):
        compile_region(region={"mode": "manual"}, variant="branch")


def test_a_manual_region_may_hold_a_loop(compile_region):
    """A whole loop with its control in one region: written once, emitted once, in the shape written."""
    report = _only_report(compile_region(region={"mode": "manual"}, variant="around_loop"))
    assert report["status"] == "ok"
    parts = _parts(report, "body")
    assert {part["status"] for part in parts.values()} == {"ok"}
    loop_parts = [name for name in parts if ".loop." in name]
    assert loop_parts, list(parts)
    loads = [name for name, part in parts.items() if any(m.startswith("global_load") for m in _asm(part))]
    assert len(loads) == 1 and ".loop." in loads[0], "the load written in the loop is emitted once, in the loop"


def test_regions_nest_and_the_inner_one_overrides(compile_region):
    # An auto region inside an auto region; the inner one is reported on its own, with its parent.
    report = _only_report(compile_region(variant="nested"))
    (inner,) = _parts(report, "inner").values()
    outer = _parts(report, "body")
    assert inner["parent"] == next(iter(outer.values()))["id"] and inner["mode"] == "auto"
    assert list(outer) == ["0", "0+1"], "the outer region is the stretches before and after the inner one"
    assert [(p["asm"], p["origin"]) for p in inner["added_lines"]] == [("s_waitcnt vmcnt(0) lgkmcnt(0)", "author")]
    # A manual region inside an auto one: the override of one region by name.
    report = _only_report(compile_region(variant="nested", hints={"region_mode": "inner=manual"}))
    assert {r["mode"] for r in _parts(report, "inner").values()} == {"manual"}
    assert {r["mode"] for r in _parts(report, "body").values()} == {"auto"}


# ──────────────────────────────────────────────────────────────
# The report is the proof that the checked path ran
# ──────────────────────────────────────────────────────────────


def test_a_violation_raises_and_the_binary_is_not_cached(compile_region):
    # Without tags the checker cannot tell instructions apart and says so: a violation.
    with pytest.raises(flydsl.RegionError, match="identity"):
        with internal_llvm_options({"amdgpu-fly-region-tags": False}):
            compile_region(region={"mode": "manual"})
    assert compile_region.counter["n"] == 1
    assert not list(compile_region.cache.rglob("*.pkl"))


@pytest.mark.parametrize("region, env", [({"mode": "manual"}, None), ({}, None), ({}, "manual")])
def test_a_compile_whose_switch_was_reset_fails(compile_region, monkeypatch, region, env):
    """An in-process link resets every LLVM option; a kernel compiled after one must not pass as checked."""
    if env:
        monkeypatch.setenv("FLYDSL_REGION_MODE", env)
    real = jit_function._run_pipeline

    def reset_then_run(*args, **kwargs):
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        return real(*args, **kwargs)

    monkeypatch.setattr(jit_function, "_run_pipeline", reset_then_run)
    with pytest.raises(flydsl.RegionError, match="no region report for kernel"):
        compile_region(region=region)
    assert not list(compile_region.cache.rglob("*.pkl"))


def test_a_report_without_the_declared_regions_fails(compile_region, monkeypatch):
    real = jit_function._enforce_region_reports

    def other_kernels_regions(report_dir, kernels, *rest):
        for kernel in kernels.values():
            for entry in kernel["regions"]:
                entry["id"] += 10  # what was declared is not what the report describes
        return real(report_dir, kernels, *rest)

    monkeypatch.setattr(jit_function, "_enforce_region_reports", other_kernels_regions)
    with pytest.raises(flydsl.RegionError, match="has no such region"):
        compile_region(region={"mode": "manual"})


def test_a_cached_artifact_without_reports_is_rebuilt(compile_region):
    compile_region(region={"mode": "manual"})
    assert compile_region.counter["n"] == 1
    kernels = {"k": {"mode": "auto", "spec": "", "regions": [{"id": 1}]}}
    assert jit_function._accept_cached_region_reports(None, kernels) is False
    assert jit_function._accept_cached_region_reports({"other": {}}, kernels) is False


def _check_sum(x, tid, written_wait, arithmetic):
    """What the check region of the test below holds; a plain helper, so Python decides at trace time."""
    if written_wait == "in two lines":
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
    elif written_wait:
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    if arithmetic == "placed-copy":
        # x is placed and used again: the register plan puts the placed value in v21 with a copy.
        placed = reg.rocdl.VGPR32[21](x)
        return fx.rocdl.mir("V_ADD_U32_e64", placed, x, type=fx.Int32, out=reg.rocdl.VGPR32[20])
    if arithmetic:
        return x + tid
    return fx.rocdl.mir("V_ADD_U32_e64", x, tid, type=fx.Int32, out=reg.rocdl.VGPR32[20])


def _check_in_manual(A, C, tid, lock, bias):
    """The check region of ``_check_sum`` inside a manual one that holds the load and the store around it."""
    with fx.region("outer", mode="manual", lock=lock):
        x = A[tid]
        with fx.region("sum", mode="manual", compiler="check", lock=lock):
            y = _check_sum(x, tid, True, False)
        C[tid + bias] = y


def _compile_check(written_wait=True, arithmetic=False, outer=False, lock=False, bias=0, hazards=None):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        if outer:
            _check_in_manual(A, C, tid, lock, bias)
        else:
            x = A[tid]  # the load and its address are written before the region
            level = {"hazards": hazards} if hazards else {}
            with fx.region("sum", mode="manual", compiler="check", lock=lock, **level):
                y = _check_sum(x, tid, written_wait, arithmetic)
            C[tid] = y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_check_region_is_what_is_written(monkeypatch, tmp_path):
    """One named machine instruction with a placed result, and the wait it needs written by the author."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    # What LLVM wrote, before the front end reads it.
    raw = []
    real = region_report.load_report
    monkeypatch.setattr(
        region_report, "load_report", lambda path: (raw.append(json.loads(Path(path).read_text())), real(path))[1]
    )
    report = _only_report(_compile_check())
    (pin,) = report["plan"]
    assert (pin["want"], pin["got"], pin["result"]) == ("v20", "v20", "honoured")
    (region,) = report["regions"]
    # LLVM has one word for the region, "exact"; the report the front end hands on has the two that were written.
    assert [(r["mode"], r.get("compiler")) for r in raw[0]["regions"]] == [("exact", None)]
    assert (region["mode"], region["compiler"], region["status"]) == ("manual", "check", "ok")
    # Kept as written: the long encoding that was named, where the compiler would have shrunk it.
    assert [rec["asm"].split(",")[0] for rec in region["listing"]] == ["v_add_u32_e64 v20"]
    assert [(p["asm"], p["origin"]) for p in region["added_lines"]] == [("s_waitcnt vmcnt(0) lgkmcnt(0)", "author")]

    # Without the wait the compiler adds one in front of the region, for the load that is written before
    # the region. A wait the compiler needs is a warning and in the report, and the compile goes on; this
    # one depends on the code before the region, and the warning says so.
    entry = r"'s_waitcnt vmcnt\(0\)' in front of the region, for the code before the region"
    with pytest.warns(flydsl.RegionWarning, match=entry):
        (region,) = _only_report(_compile_check(written_wait=False))["regions"]
    assert region["status"] == "ok" and region["entry_added_lines"] == ["s_waitcnt vmcnt(0)"]
    # The category is the switch: filtered to an error the same compile fails, with the binary in the cache too.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionWarning, match=entry):
            _compile_check(written_wait=False)
    # Ordinary arithmetic is not an instruction-level op, and nothing places its result.
    with pytest.raises(flydsl.RegionError) as failed:
        _compile_check(arithmetic=True)
    assert "check: 'v_add_u32_e32" in str(failed.value) and "(add) is not an instruction-level op" in str(failed.value)
    assert "unassigned: " in str(failed.value) and "which has no placement" in str(failed.value)
    # A value that is placed in the region and used again where it was made costs a copy at the placement.
    # The register plan accepts that and reports it; in a check region it is an instruction nobody wrote.
    with pytest.raises(flydsl.RegionError) as copied:
        _compile_check(arithmetic="placed-copy")
    assert "check: 'v_mov_b32_e32 v21, v" in str(copied.value)
    assert "is a copy the register plan added to put a value in its place (from v" in str(copied.value)


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_hazards_says_what_a_wait_the_compiler_needs_becomes(monkeypatch, tmp_path):
    """The check region of ``_compile_check`` without its wait: the compiler needs one for the load before it."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    # What a compile declared (the region table of its kernel), and how many compiles there were.
    tables = []
    real = jit_function._enforce_region_reports

    def recording(report_dir, kernels, *rest):
        tables.append([entry for kernel in kernels.values() for entry in kernel["regions"]])
        return real(report_dir, kernels, *rest)

    monkeypatch.setattr(jit_function, "_enforce_region_reports", recording)

    def padding(compiled):
        (region,) = _only_report(compiled)["regions"]
        return [(p["asm"], p["origin"]) for p in region["added_lines"]], region.get("entry_added_lines")

    # "warn", written or not: a warning, and the compile passes. The wait is for the first instruction of
    # the region, so it is pending from the code before the region: the compiler adds it, in front of the
    # region and not in it. Written or not is one region and one compile; the binary of the cache gives
    # the warning again.
    for hazards in (None, "warn"):
        with pytest.warns(flydsl.RegionWarning) as caught:
            warned = _compile_check(written_wait=False, hazards=hazards)
        (warning,) = [w for w in caught if issubclass(w.category, flydsl.RegionWarning)]
        finding = [line for line in str(warning.message).splitlines() if "s_waitcnt" in line]
        assert len(finding) == 1 and "in front of the region, for the code before the region" in finding[0]
        # Every wait the code needs is in it.
        assert _BUILT_WITHOUT not in str(warning.message)
        assert padding(warned) == ([], ["s_waitcnt vmcnt(0)"])
    assert len(tables) == 1

    # "error": the author of the region did not order the code before it: the same line stays a warning,
    # and the compile passes.
    with pytest.warns(flydsl.RegionWarning) as caught:
        entry = _compile_check(written_wait=False, hazards="error")
    (warning,) = [w for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    assert finding[0] in str(warning.message).splitlines()
    assert padding(entry) == ([], ["s_waitcnt vmcnt(0)"])

    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        # "fix": the compiler adds the wait and the report has it as the compiler's. Nothing else.
        fixed = _compile_check(written_wait=False, hazards="fix")
        assert padding(fixed)[0] == [("s_waitcnt vmcnt(0)", "compiler")]
        assert _only_report(fixed)["regions"][0]["status"] == "ok"
    # The same code as "warn", where the wait stands in the same place, and a compile of its own: the
    # value is part of what was declared.
    assert fixed.binaries() == warned.binaries()
    assert [[entry["hazards"] for entry in table] for table in tables] == [["warn"], ["error"], ["fix"]]


def _two_uses(address, tid, written_wait):
    """A load and two instructions that read it; a plain helper, so Python decides at trace time."""
    x = fx.rocdl.mir("DS_READ_B32_gfx9", address, 0, False, type=fx.Int32, side_effects=True, out=reg.rocdl.VGPR32[20])
    if written_wait:
        fx.rocdl.s_waitcnt(lgkmcnt=0)
    a = fx.rocdl.mir("V_ADD_U32_e64", x, tid, type=fx.Int32, out=reg.rocdl.VGPR32[21])
    b = fx.rocdl.mir("V_SUB_U32_e64", x, tid, type=fx.Int32, out=reg.rocdl.VGPR32[22])
    return a, b


def _compile_load_with_two_uses(hazards=None, written_wait=False):
    """A check region that loads a value and reads it twice: the first read has to wait for the load."""

    @flyc.kernel
    def kernel(C: fx.Pointer):
        tid = fx.thread_idx.x
        address = tid * 4  # arithmetic: written before the region
        level = {"hazards": hazards} if hazards else {}
        with fx.region("uses", mode="manual", compiler="check", **level):
            a, b = _two_uses(address, tid, written_wait)
        C[tid] = a + b

    @flyc.jit
    def launch(C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    return flyc.compile(launch, flyc.from_c_void_p(fx.Int32, buf.data_ptr()), compile_only=True)


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_a_wait_the_region_needs_is_added_only_under_hazards_fix(monkeypatch, tmp_path, arch):
    """Under ``"warn"`` and ``"error"`` the code of a check region is what is written: the wait an
    instruction of it needs, and the author did not write, is named and not added."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    # The IR of every real compile.
    compiles = []
    real = jit_function.MlirCompiler.compile.__func__
    monkeypatch.setattr(
        jit_function.MlirCompiler,
        "compile",
        classmethod(lambda cls, *a, **k: (compiles.append(a[0]), real(cls, *a, **k))[1]),
    )

    def waits(compiled):
        """The waits between the markers of the region, each with who wrote it, and the entry of the report."""
        (region,) = _only_report(compiled)["regions"]
        assert region["status"] == "ok" and _asm(region) == ["ds_read_b32", "v_add_u32_e64", "v_sub_u32_e64"]
        return [(p["asm"], p["origin"]) for p in region["added_lines"]], region

    # "fix": the compiler adds the wait in front of the first read and the report has it. Nothing is said.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        fixed = _compile_load_with_two_uses(hazards="fix")
    added, region = waits(fixed)
    assert added == [("s_waitcnt lgkmcnt(0)", "compiler")] and region["added"]["waits"] == 1
    assert "needed" not in region and _begin_flags(compiles[-1]) == [_CHECK]

    # "warn", written or not: no wait is between the markers. One finding, at the first of the two reads,
    # with the call that writes the wait, and the warning says what the binary of this compile is.
    for hazards in (None, "warn"):
        with pytest.warns(flydsl.RegionWarning) as caught:
            warned = _compile_load_with_two_uses(hazards=hazards)
        (warning,) = [w for w in caught if issubclass(w.category, flydsl.RegionWarning)]
        lines = str(warning.message).splitlines()
        (finding,) = [line for line in lines if "s_waitcnt" in line]
        assert "'s_waitcnt lgkmcnt(0)' for pos 1 " in finding and "v_add_u32_e64 v21" in finding
        assert finding.endswith(", not added; write fx.rocdl.wait(lgkmcnt=0) to own it")
        assert lines[-1] == _BUILT_WITHOUT
        added, region = waits(warned)
        assert added == [] and (region["added"]["waits"], region["needed"]) == (0, {"waits": 1, "nops": 0})
    # The value is in what the compiler is given: a compile of its own, and another binary than under "fix".
    # Written or not is one compile; the binary of the cache warns again.
    assert len(compiles) == 2 and _begin_flags(compiles[-1]) == [_CHECK | _NOTHING_ADDED]
    assert warned.binaries() != fixed.binaries()

    # "error": the same line is the error, which is about no binary.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionError) as failed:
            _compile_load_with_two_uses(hazards="error")
    assert finding in str(failed.value).splitlines() and _BUILT_WITHOUT not in str(failed.value)
    assert _begin_flags(compiles[-1]) == [_CHECK | _NOTHING_ADDED]

    # The author writes the wait: it is the author's under every value, nothing is needed and nothing is said.
    # It is the wait the compiler adds under "fix", in the same place: the same code.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        for hazards in ("warn", "error", "fix"):
            written = _compile_load_with_two_uses(hazards=hazards, written_wait=True)
            wait, region = waits(written)
            assert wait == [("s_waitcnt lgkmcnt(0)", "author")] and not region.get("findings")
            assert region["added"]["waits"] == 0 and written.binaries() == fixed.binaries()


def _compile_locked_uses(hazards):
    """The check region of ``_two_uses`` without its wait, locked. The kernel takes the region from a function:
    a function it captures is no constant of its lock section, so the section is the same one under every
    ``hazards``."""

    def uses(address, tid):
        with fx.region("uses", mode="manual", compiler="check", hazards=hazards, lock=True):
            values = _two_uses(address, tid, False)
        return values

    @flyc.kernel
    def kernel(C: fx.Pointer):
        tid = fx.thread_idx.x
        address = tid * 4  # arithmetic: written before the region
        a, b = uses(address, tid)
        C[tid] = a + b

    @flyc.jit
    def launch(C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    return flyc.compile(launch, flyc.from_c_void_p(fx.Int32, buf.data_ptr()), compile_only=True)


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_a_lock_written_under_hazards_fix_warns_under_warn(monkeypatch, tmp_path):
    """A lock is for the ``hazards=`` it was written under: the wait the compiler added under ``"fix"`` is a
    ``~`` line of the lock, and the same source under ``"warn"``, where the compiler adds none, is told: the
    instructions are the locked ones."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    _compile_locked_uses("fix")
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert "\n~ s_waitcnt lgkmcnt(0)\n" in (tmp_path / "kernel.py.regions.lock").read_text()
    _compile_locked_uses("fix")

    # Two warnings: the lock's, and the one of "warn" for the wait the region needs.
    with pytest.warns(flydsl.RegionWarning) as caught:
        compiled = _compile_locked_uses("warn")
    texts = [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    (text,) = [t for t in texts if t.startswith("region lock: what the compiler added changed")]
    assert re.search(r"\n\[.*/uses@gfx942#.*\] what the compiler added changed \(1 locked, 0 now\):\n", text)
    assert re.search(r"\n  - s_waitcnt lgkmcnt\(0\) after position 0 \('ds_read_b32 v20, ", text)
    assert len(texts) == 2 and compiled.binaries(), texts
    # Made an error, the lock's warning is the first one given.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionWarning, match="^region lock: what the compiler added changed"):
            _compile_locked_uses("warn")


def _two_loads(address, rsrc, tid, wait):
    """Two loads from memory, then an instruction that reads the SECOND one. ``wait`` holds the counts of
    the wait written in front of that instruction; a plain helper, so Python decides at trace time."""
    load = ("BUFFER_LOAD_DWORD_OFFEN", address, rsrc, 0)
    x = fx.rocdl.mir(*load, 0, 0, False, type=fx.Int32, side_effects=True, out=reg.rocdl.VGPR32[20])
    y = fx.rocdl.mir(*load, 64, 0, False, type=fx.Int32, side_effects=True, out=reg.rocdl.VGPR32[21])
    fx.rocdl.s_waitcnt(**wait)
    return x, fx.rocdl.mir("V_ADD_U32_e64", y, tid, type=fx.Int32, out=reg.rocdl.VGPR32[22])


def _compile_two_loads(hazards, **wait):
    """A check region with two loads and a read of the second, which has to wait for both of them."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        # The bound is the size of the buffer the launcher passes (128 int32).
        rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A, num_records_bytes=128 * 4))
        address = tid * 4  # arithmetic: written before the region
        with fx.region("loads", mode="manual", compiler="check", hazards=hazards):
            x, y = _two_loads(address, rsrc, tid, wait)
        C[tid] = x + y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(128, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def _written_waits(compiled):
    """The waits of the one region of a compile, each with who wrote it, and the entry of the report."""
    (region,) = _only_report(compiled)["regions"]
    assert region["status"] == "ok"
    return [(p["asm"], p["origin"]) for p in region["added_lines"]], region


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_a_written_wait_that_is_too_weak_is_tightened_only_under_hazards_fix(monkeypatch, tmp_path, arch):
    """A wait written in front of an instruction that needs a stronger one. Under ``"warn"`` and ``"error"``
    it is emitted as written, and the finding names it and the one wait to write in its place; under
    ``"fix"`` the compiler tightens it and the report says so."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    weak, needed = "s_waitcnt vmcnt(1)", "s_waitcnt vmcnt(0)"

    # "warn": vmcnt=1 lets the second load be in flight, and the next instruction reads it. The wait stays
    # as written; one finding, with the call that replaces the written line.
    with pytest.warns(flydsl.RegionWarning) as caught:
        warned = _compile_two_loads("warn", vmcnt=1)
    (warning,) = [w for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    lines = str(warning.message).splitlines()
    (finding,) = [line for line in lines if "s_waitcnt" in line]
    assert f"the compiler needs '{needed}' for pos 2 " in finding and "v_add_u32_e64 v22, v21" in finding
    assert finding.endswith(
        f" where '{weak}' is written, not changed; write fx.rocdl.wait(vmcnt=0) in its place to own it"
    )
    assert lines[-1] == _BUILT_WITHOUT
    waits, region = _written_waits(warned)
    assert _asm(region) == ["buffer_load_dword", "buffer_load_dword", "v_add_u32_e64"]
    assert waits == [(weak, "author")] and "rewritten" not in region
    (need,) = region["findings"]
    assert (need["pos"], need["written"], need["merged"], need["would_add"]) == (2, [weak], needed, needed)
    assert region["needed"] == {"waits": 1, "nops": 0}

    # "error": the same line is the error.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionError) as failed:
            _compile_two_loads("error", vmcnt=1)
    assert finding in str(failed.value).splitlines() and _BUILT_WITHOUT not in str(failed.value)

    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        # "fix": the compiler emits the wait the instruction needs in place of the written one. It is in
        # the report, and nothing is said.
        fixed = _compile_two_loads("fix", vmcnt=1)
        waits, region = _written_waits(fixed)
        assert waits == [(needed, "author")] and not region.get("findings")
        assert region["rewritten"] == [{"pos": 2, "written": [weak], "emitted": needed}]
        told = r'region "loads" \(test_region\.py:\d+\): ' + re.escape(
            f"waits you wrote, changed by the compiler: {weak} -> {needed}"
        )
        assert any(re.fullmatch(told, line) for line in region_report.format_report(_only_report(fixed)).splitlines())
        assert fixed.binaries() != warned.binaries()
        # The written line replaced by what the message names: nothing is needed, and the code is that
        # of "fix".
        replaced = _compile_two_loads("warn", vmcnt=0)
        waits, region = _written_waits(replaced)
        assert waits == [(needed, "author")] and not region["findings"] and "rewritten" not in region
        assert replaced.binaries() == fixed.binaries()


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_a_written_wait_with_every_count_at_its_maximum_waits_for_nothing(monkeypatch, tmp_path, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    idle = "s_waitcnt vmcnt(63) expcnt(7) lgkmcnt(15)"
    with pytest.warns(flydsl.RegionWarning, match=re.escape(f"where '{idle}' is written, not changed; write")):
        warned = _compile_two_loads("warn", vmcnt=63, expcnt=7, lgkmcnt=15)
    # It is emitted as written, and the read of the load needs the wait as if none stood there.
    waits, region = _written_waits(warned)
    (need,) = region["findings"]
    assert waits == [(idle, "author")] and (need["written"], need["merged"]) == ([idle], "s_waitcnt vmcnt(0)")


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_two_waits_written_next_to_each_other_are_one_only_under_hazards_fix(monkeypatch, tmp_path, arch):
    """Two waits in front of one instruction that together are what it needs: nothing is needed under any
    value. Under ``"fix"`` the compiler emits them as one wait and the report says so; under ``"warn"``
    they are the two lines that are written."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    two, one = ["s_waitcnt vmcnt(0)", "s_waitcnt lgkmcnt(0)"], "s_waitcnt vmcnt(0) lgkmcnt(0)"
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        fixed = _compile_check(written_wait="in two lines", hazards="fix")
        warned = _compile_check(written_wait="in two lines", hazards="warn")
        written_as_one = _compile_check(hazards="warn")
    waits, region = _written_waits(fixed)
    assert waits == [(one, "author")] and not region.get("findings")
    assert region["rewritten"] == [{"pos": 0, "written": two, "emitted": one}]
    waits, region = _written_waits(warned)
    assert waits == [(asm, "author") for asm in two] and not region["findings"] and "rewritten" not in region
    # The same waits and one instruction less: the code of "fix" is the code of the one line that names both.
    assert fixed.binaries() != warned.binaries() and fixed.binaries() == written_as_one.binaries()


def _compile_two_sums(second="V_ADD_U32_e64", lock=False):
    """A check region whose SECOND instruction reads the load written before it: its wait is behind pos 0."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]
        with fx.region("sum", mode="manual", compiler="check", lock=lock):
            t = fx.rocdl.mir("V_ADD_U32_e64", tid, tid, type=fx.Int32, out=reg.rocdl.VGPR32[20])  # needs no load
            y = fx.rocdl.mir(second, x, t, type=fx.Int32, out=reg.rocdl.VGPR32[21])
        C[tid] = y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_a_wait_behind_the_first_instruction_warns_and_only_when_the_lock_holds(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    lock_file = tmp_path / "kernel.py.regions.lock"
    compiles = []
    real = jit_function.MlirCompiler.compile.__func__
    monkeypatch.setattr(
        jit_function.MlirCompiler,
        "compile",
        classmethod(lambda cls, *a, **k: (compiles.append(1), real(cls, *a, **k))[1]),
    )

    # hazards="warn" in a compile that passes: the wait is for the second instruction, not in front of the region.
    behind = r"'s_waitcnt vmcnt\(0\)' for pos 1 .*; write fx.rocdl.wait\(vmcnt=0\) to own it"
    with pytest.warns(flydsl.RegionWarning, match=behind) as caught:
        (region,) = _only_report(_compile_two_sums())["regions"]
    assert region["status"] == "ok" and "entry_added_lines" not in region
    assert "in front of the first instruction" not in str(caught[0].message)

    # The same region locked. A compile that fails on its lock gives the lock's error and no warning, so a
    # filter that makes the warning an error cannot stand in front of the lock check.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    with pytest.warns(flydsl.RegionWarning, match=behind):
        _compile_two_sums(lock=True)
    written = lock_file.read_text()
    # Comparing only: another instruction is a constant of the factory, so another section, which a build that
    # writes would add.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")

    def lock_fails(compile, strict):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("error" if strict else "always", flydsl.RegionWarning)
            with pytest.raises(flydsl.RegionError, match="region lock check failed"):
                compile()
        assert not [w for w in seen if issubclass(w.category, flydsl.RegionWarning)]

    for strict in (False, True):
        # A compile: another instruction than the locked one.
        before = len(compiles)
        lock_fails(lambda: _compile_two_sums(second="V_SUB_U32_e64", lock=True), strict)
        assert len(compiles) == before + 1
    # A cache hit: the binary of the cache against a lock file that names another instruction.
    lock_file.write_text(written.replace("v_add_u32_e64 v21", "v_sub_u32_e64 v21"))
    assert lock_file.read_text() != written
    for strict in (False, True):
        before = len(compiles)
        lock_fails(lambda: _compile_two_sums(lock=True), strict)
        assert len(compiles) == before


def _two_kernels_in_one_launch():
    """``compile()`` of a launch of two kernels: ``first`` has a check region that needs a wait nobody wrote
    (``hazards="warn"``), ``second`` has a locked region."""

    @flyc.kernel
    def first(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]
        with fx.region("sum", mode="manual", compiler="check"):
            y = _check_sum(x, tid, False, False)
        C[tid] = y

    @flyc.kernel
    def second(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("copy", mode="manual", lock=True):
            C[tid] = A[tid]

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        first(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
        second(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return lambda: (buf, flyc.compile(launch, ptr, ptr, compile_only=True))[1]


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_the_errors_of_every_kernel_of_a_launch_come_before_any_warning(monkeypatch, tmp_path):
    """The warning of one kernel is given when every kernel of the compile passed: with the warning made an
    error it does not stand in front of the lock failure of the kernel behind it."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    lock_file = tmp_path / "kernel.py.regions.lock"
    compiles = []
    real = jit_function.MlirCompiler.compile.__func__
    monkeypatch.setattr(
        jit_function.MlirCompiler,
        "compile",
        classmethod(lambda cls, *a, **k: (compiles.append(1), real(cls, *a, **k))[1]),
    )
    wait = r"region \"sum\" \(kernel\.py:\d+\) \(check, .*\):\n  the compiler added 's_waitcnt vmcnt\(0\)'"

    def fails(compile, strict, match):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("error" if strict else "always", flydsl.RegionWarning)
            with pytest.raises(flydsl.RegionError, match=match):
                compile()
        assert not [w for w in seen if issubclass(w.category, flydsl.RegionWarning)]

    # A compile. The kernel checked first has the warning, the one behind it has no section in the lock yet.
    lock_file.write_text("")
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    for strict in (False, True):
        fails(_two_kernels_in_one_launch(), strict, r"second_\d+/copy@gfx942.* has no section in ")
    assert len(compiles) == 2 and not list((tmp_path / "cache").rglob("*.pkl"))

    # Both kernels pass: the warning, on the compile and on the two kinds of cache hit. The memory of the
    # jitted function checks here: it is its first call behind the update, which is not remembered.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    same = _two_kernels_in_one_launch()
    with pytest.warns(flydsl.RegionWarning, match=wait):
        same()
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    for compile in (same, _two_kernels_in_one_launch()):  # the memory of the jitted function, the disk
        with pytest.warns(flydsl.RegionWarning, match=wait):
            compile()
    assert len(compiles) == 3

    # A cache hit against a lock file that names another instruction: the lock error, and no warning.
    lines = lock_file.read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("["))
    lock_file.write_text("\n".join(lines[: first + 1] + ["v_mov_b32 v0, v1"] + lines[first + 1 :]) + "\n")
    for strict in (False, True):
        for compile in (same, _two_kernels_in_one_launch()):
            fails(compile, strict, "region lock check failed")
    assert len(compiles) == 3

    # A stored report that does not cover what the kernel behind declares: the answer is "rebuild", and the
    # kernel in front gives no warning, which a filter would make an error in the place of that answer.
    lock_file.write_text("\n".join(lines) + "\n")
    hits = []
    accept = jit_function._accept_cached_region_reports
    monkeypatch.setattr(
        jit_function, "_accept_cached_region_reports", lambda r, k: (hits.append((r, k)), accept(r, k))[1]
    )
    with pytest.warns(flydsl.RegionWarning, match=wait):
        _two_kernels_in_one_launch()()
    reports, kernels = hits[-1]
    other = dict(kernels)
    last = list(other)[-1]
    other[last] = dict(other[last], regions=[dict(entry, id=entry["id"] + 10) for entry in other[last]["regions"]])
    for strict in (False, True):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("error" if strict else "always", flydsl.RegionWarning)
            assert accept(reports, other) is False
        assert not seen


def _store_and_load_next(A, C, tid, i, y, load_first):
    """The end of the loop body below; a plain helper, so Python decides at trace time."""
    if load_first:
        following = A[tid + i]
        C[tid] = y
        return following
    C[tid] = y
    return A[tid + i]


def _compile_check_in_a_loop(written_wait, hazards="warn", load_first=False):
    """The check region of ``_check_sum`` as the body of a loop.

    The value it reads is loaded at the end of the body for the next iteration,
    so the load is still in flight when the region begins again. Loaded last,
    the compiler moves the load to the start of the loop block, in front of
    the region; with ``load_first`` the store follows the load, the load stays
    where it is written, and the block begins with the region.
    """

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer, n: fx.Int32):
        tid = fx.thread_idx.x
        first = A[tid]
        for i, state in range(0, n, 1, init=[first]):
            with fx.region("sum", mode="manual", compiler="check", hazards=hazards):
                y = _check_sum(state[0], tid, written_wait, False)
            _ = yield [_store_and_load_next(A, C, tid, i, y, load_first)]

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, 5, compile_only=True)


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_padding_in_front_of_a_region_that_is_the_loop_is_paid_on_every_iteration(monkeypatch, tmp_path):
    """A region in a block that branches back to itself, behind a load of that block: what its first
    instruction waits for is paid on every iteration, in the region when the compiler adds there and in
    front of it when it does not. Either way it is the author's loop, and follows ``hazards``.

    The same region behind straight-line code: test_check_region_is_what_is_written. A region that begins
    its loop block: test_what_the_first_instruction_of_a_loop_block_needs_is_not_added.
    """
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    # Filtered to an error, the warning fails the compile and no binary is kept.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionWarning):
            _compile_check_in_a_loop(written_wait=False)
    assert not list((tmp_path / "cache").rglob("*.pkl"))

    # hazards="fix": the compiler adds the wait in front of the first instruction, and the report has it.
    (region,) = _only_report(_compile_check_in_a_loop(written_wait=False, hazards="fix"))["regions"]
    assert region["status"] == "ok" and region["loop_block"] is True and "entry_added_lines" not in region
    assert [(p["asm"], p["origin"]) for p in region["added_lines"]] == [("s_waitcnt vmcnt(0)", "compiler")]

    # hazards="warn": the load stands in the loop block in front of the region. The compiler adds the wait
    # there, in front of the region, and the region holds what is written; the code has every wait it needs.
    with pytest.warns(flydsl.RegionWarning) as caught:
        (region,) = _only_report(_compile_check_in_a_loop(written_wait=False))["regions"]
    (warning,) = [w for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    text = str(warning.message)
    assert "'s_waitcnt vmcnt(0)' in front of the region (in a block that branches back to itself: paid on" in text
    assert "paid on every iteration" in text and _BUILT_WITHOUT not in text
    assert region["status"] == "ok" and region["loop_block"] is True and region["added_lines"] == []
    assert "entry_added_lines" not in region and region["needed"] == {"waits": 0, "nops": 0}
    # hazards="error": here the code before the region is the region's own block, so it is the error.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionError, match="paid on every iteration"):
            _compile_check_in_a_loop(written_wait=False, hazards="error")

    # The author writes the wait at the start of the region: it is the region's, and nothing is added.
    (region,) = _only_report(_compile_check_in_a_loop(written_wait=True))["regions"]
    assert region["status"] == "ok" and region["loop_block"] is True
    assert [(p["asm"], p["origin"]) for p in region["added_lines"]] == [("s_waitcnt vmcnt(0) lgkmcnt(0)", "author")]


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_what_the_first_instruction_of_a_loop_block_needs_is_not_added(monkeypatch, tmp_path):
    """A region that begins its loop block: the code before it is the end of the same block, which is the
    author's loop. The compiler adds nothing in front of it, and the need is the region's own."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    with pytest.warns(flydsl.RegionWarning) as caught:
        warned = _compile_check_in_a_loop(written_wait=False, load_first=True)
    (warning,) = [w for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    (finding,) = [line for line in str(warning.message).splitlines() if "s_waitcnt" in line]
    assert "'s_waitcnt vmcnt(0)' for pos 0 " in finding and "v_add_u32_e64 v20" in finding
    assert "(pending from the end of the same block, on every iteration), not added; " in finding
    assert finding.endswith("write fx.rocdl.wait(vmcnt=0) to own it")
    assert str(warning.message).endswith(_BUILT_WITHOUT)
    (region,) = _only_report(warned)["regions"]
    assert region["status"] == "ok" and region["loop_block"] is True
    assert region["added_lines"] == [] and "entry_added_lines" not in region
    assert region["needed"] == {"waits": 1, "nops": 0}

    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        # hazards="error": the error, with the same line.
        with pytest.raises(flydsl.RegionError) as failed:
            _compile_check_in_a_loop(written_wait=False, hazards="error", load_first=True)
        assert finding in str(failed.value).splitlines()
        # hazards="fix": the compiler adds the wait, as the first thing of the region. Another binary.
        fixed = _compile_check_in_a_loop(written_wait=False, hazards="fix", load_first=True)
        (region,) = _only_report(fixed)["regions"]
        assert [(p["asm"], p["origin"]) for p in region["added_lines"]] == [("s_waitcnt vmcnt(0)", "compiler")]
        assert fixed.binaries() != warned.binaries()
        # The author writes the wait: nothing is needed, whatever the value.
        for hazards in ("warn", "error"):
            written = _compile_check_in_a_loop(written_wait=True, hazards=hazards, load_first=True)
            (region,) = _only_report(written)["regions"]
            assert not region["findings"] and [p["origin"] for p in region["added_lines"]] == ["author"]


def _loads_into_lds(destinations, voffset, rsrc, soffset, between):
    """Loads into LDS as they are written by hand: M0, then the load that takes its destination from it.

    gfx950 needs one wait state between a scalar write of M0 and a load into LDS. With ``between`` the
    author puts the soffset of the load there, or (a tuple with the argument of an ``s_nop`` for each
    load) writes the nop; without it the compiler has to add a nop.
    """
    for index, destination in enumerate(destinations):
        m0 = fx.rocdl.mir("S_MOV_B32", destination, type=fx.Int32, side_effects=True)  # s_mov_b32 m0, s4x
        if isinstance(between, tuple):
            fx.rocdl.s_nop(between[index])
        elif between:
            soffset = fx.rocdl.mir("S_ADD_I32", soffset, 64, type=fx.Int32, side_effects=True)
        fx.rocdl.mir("BUFFER_LOAD_DWORDX4_LDS_OFFEN", voffset, rsrc, soffset, 0, 0, False, False, m0=m0)


def _compile_loads_into_lds(between, level=None):
    level = dict(level or {})

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        # The bound is the size of the buffer the launcher passes (64 int32).
        rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A, num_records_bytes=64 * 4))
        # The LDS destination of every load and the first soffset, in registers of the author's choice,
        # before the region.
        destinations = [
            fx.rocdl.mir("V_READFIRSTLANE_B32", C[tid + 1], type=fx.Int32, out=reg.rocdl.SGPR32[40]),
            fx.rocdl.mir("V_READFIRSTLANE_B32", C[tid + 2], type=fx.Int32, out=reg.rocdl.SGPR32[41]),
            fx.rocdl.mir("V_READFIRSTLANE_B32", C[tid + 3], type=fx.Int32, out=reg.rocdl.SGPR32[42]),
            fx.rocdl.mir("V_READFIRSTLANE_B32", C[tid + 4], type=fx.Int32, out=reg.rocdl.SGPR32[43]),
        ]
        soffset = fx.rocdl.mir("V_READFIRSTLANE_B32", C[tid], type=fx.Int32, out=reg.rocdl.SGPR32[44])
        voffset = tid * 16
        with fx.region("g2s", mode="manual", **level):
            _loads_into_lds(destinations, voffset, rsrc, soffset, between)
        C[tid] = tid

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    (report,) = flyc.compile(launch, ptr, ptr, compile_only=True).region_reports().values()
    (region,) = [r for r in report["regions"] if r.get("name") == "g2s"]
    return region


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_m0_of_a_load_into_lds_is_written_by_the_author(monkeypatch, tmp_path):
    """In a manual region the write of M0 is an instruction of the author's, where the author puts it.

    Before M0 could be named, the compiler wrote ``s_mov_b32 m0`` right in front of each load into LDS,
    and in manual-mode code, where nothing else can stand between the two, a nop with it.
    """
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    region = _compile_loads_into_lds(between=True)
    assert (region["mode"], region["status"]) == ("manual", "ok")
    emitted = [rec["asm"] for rec in region["listing"]]
    # What was written, in the order written, and nothing else: four times M0, the soffset, the load.
    assert [asm.split()[0] for asm in emitted] == ["s_mov_b32", "s_add_i32", "buffer_load_dwordx4"] * 4
    assert [asm for asm in emitted if asm.startswith("s_mov_b32")] == [f"s_mov_b32 m0, s{40 + i}" for i in range(4)]
    assert all(asm.endswith(" lds") for asm in emitted if asm.startswith("buffer_load"))
    assert region["added"]["nops"] == 0 and not [pad for pad in region["added_lines"] if pad["asm"].startswith("s_nop")]

    # The control: with nothing between the write of M0 and the load, the compiler adds the nop, one per load.
    adjacent = _compile_loads_into_lds(between=False)
    assert [rec["asm"].split()[0] for rec in adjacent["listing"]] == ["s_mov_b32", "buffer_load_dwordx4"] * 4
    assert adjacent["added"]["nops"] == 4
    assert {pad["origin"] for pad in adjacent["added_lines"] if pad["asm"].startswith("s_nop")} == {"compiler"}


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_a_nop_the_region_needs_is_added_only_under_hazards_fix(monkeypatch, tmp_path):
    """The nop between a write of M0 and a load into LDS, in a check region: as for a wait, the compiler adds
    it under ``"fix"`` and names it under ``"warn"`` and ``"error"``."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    def nops(region):
        return [pad["origin"] for pad in region["added_lines"] if pad["asm"].startswith("s_nop")]

    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        fixed = _compile_loads_into_lds(between=False, level={"compiler": "check", "hazards": "fix"})
    assert nops(fixed) == ["compiler"] * 4 and fixed["added"]["nops"] == 4 and "needed" not in fixed

    with pytest.warns(flydsl.RegionWarning) as caught:
        warned = _compile_loads_into_lds(between=False, level={"compiler": "check"})
    (warning,) = [w for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    findings = [line for line in str(warning.message).splitlines() if "s_nop" in line]
    # One for each load, with the call that writes it.
    assert len(findings) == 4 and all("buffer_load_dwordx4" in line for line in findings)
    calls = [re.search(r", not added; write fx\.rocdl\.s_nop\((\d+)\) to own it$", line) for line in findings]
    assert all(calls)
    assert str(warning.message).endswith(_BUILT_WITHOUT)
    assert [rec["asm"].split()[0] for rec in warned["listing"]] == ["s_mov_b32", "buffer_load_dwordx4"] * 4
    assert nops(warned) == [] and (warned["added"]["nops"], warned["needed"]) == (0, {"waits": 0, "nops": 4})

    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionError) as failed:
            _compile_loads_into_lds(between=False, level={"compiler": "check", "hazards": "error"})
        assert [line for line in str(failed.value).splitlines() if "s_nop" in line] == findings
        # The author writes the nops the lines name: nothing is needed, whatever the value.
        between = tuple(int(call.group(1)) for call in calls)
        for hazards in ("warn", "error", "fix"):
            written = _compile_loads_into_lds(between=between, level={"compiler": "check", "hazards": hazards})
            assert nops(written) == ["author"] * 4 and not written.get("findings")
            assert written["added"]["nops"] == 0


def _compile_unused_carry():
    """A 64-bit multiply-add whose carry mask nothing reads, in a check region: both results have a place."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]
        wide = fx.Int64(x)  # arithmetic: written before the region
        with fx.region("mad", mode="manual", compiler="check"):
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            total, _ = fx.rocdl.mir(
                "V_MAD_U64_U32_e64",
                x,
                tid,
                wide,
                type=(fx.Int64, fx.Int64),
                out=(reg.rocdl.VGPR32[20:22], reg.rocdl.SGPR32[20:22]),
            )
        C[tid] = fx.Int32(total)

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_a_result_nothing_reads_has_its_place_in_a_check_region(monkeypatch, tmp_path):
    """``out=`` with a register range of the register plan also says where a result that is not read goes."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    carry = reg.rocdl.SGPR32[20:22]
    assert isinstance(carry, reg.RegisterRange) and (carry.start, carry.count) == (20, 2)
    report = _only_report(_compile_unused_carry())
    assert report["status"] == "ok"
    (region,) = report["regions"]
    assert (region["mode"], region["compiler"], region["status"]) == ("manual", "check", "ok")
    # The product in v20-v21 and the carry mask, which nothing reads, in s20-s21: as the line would name them.
    (line,) = [rec["asm"] for rec in region["listing"]]
    assert line.startswith("v_mad_u64_u32 v[20:21], s[20:21], ")


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_a_check_region_inside_an_assist_one(monkeypatch, tmp_path):
    """The intended nesting: an assist region holds the code around a check one, and both are locked."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    lock_file = tmp_path / "kernel.py.regions.lock"

    report = _only_report(_compile_check(outer=True))
    outer = _parts(report, "outer")
    (inner,) = _parts(report, "sum").values()
    assert list(outer) == ["0", "0+1"]
    assert {(part["mode"], part["compiler"]) for part in outer.values()} == {("manual", "assist")}
    assert (inner["mode"], inner["compiler"]) == ("manual", "check")
    assert (inner["status"], inner["parent"]) == ("ok", outer["0"]["id"])
    assert any(m.startswith("global_load") for m in _asm(outer["0"]))
    assert any(m.startswith("global_store") for m in _asm(outer["0+1"]))
    assert [rec["asm"].split(",")[0] for rec in inner["listing"]] == ["v_add_u32_e64 v20"]

    lock_file.write_text("")
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    with pytest.raises(flydsl.RegionError, match="has no section in .*FLYDSL_REGION_LOCK=update"):
        _compile_check(outer=True, lock=True)
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    _compile_check(outer=True, lock=True)
    text = lock_file.read_text()
    # The inner region is marked in the outer one; its registers are literal, the outer one's are values.
    assert text.startswith("# FlyDSL region lock, format 4.")
    assert "\n: 0\n" in text and "\n@ sum\n: 0+1\n" in text and "\n= check\n: 0\n" in text
    assert "v_add_u32_e64 v20, " in text and re.search(r"\nglobal_load_dword v%\d+, ", text)
    # The key carries the constants the kernel was built with, and the section says which.
    assert re.search(r"/outer@gfx942#[0-9a-f]{8}-[0-9a-f]{8}\]\n# .*bias=0", text)

    # The same kernel built with another constant has the same signature: a section of its own.
    _compile_check(outer=True, lock=True, bias=3)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    text = lock_file.read_text()
    assert text.count("/outer@gfx942#") == 2 and text.count("/sum@gfx942#") == 2 and "bias=3" in text
    _compile_check(outer=True, lock=True)
    _compile_check(outer=True, lock=True, bias=3)


# ──────────────────────────────────────────────────────────────
# Register plan and caps in the report
# ──────────────────────────────────────────────────────────────


def test_the_register_plan_is_in_the_report(compile_region):
    """A kernel that is checked is compiled with the register plan on, and the report says what became of it."""
    report = _only_report(compile_region(region={"mode": "manual"}, plan={"place": 40}))
    assert report["status"] == "ok" and report["vgpr_budget"] in (256, 512)
    pins = [item for item in report["plan"] if item["kind"] == "pin"]
    assert pins and all(item["result"] == "honoured" for item in pins)
    assert {item["want"] for item in pins} == {"v40-v43"} and {item["got"] for item in pins} == {"v40-v43"}
    # The load goes into the placed registers.
    (body,) = report["regions"]
    assert body["listing"][0]["asm"].startswith("global_load_dwordx4 v[40:43]")

    # A request that cannot be met is an error that names the request and the budget.
    with pytest.raises(flydsl.RegionError, match=r"plan: pin of .* wants v600-v603.*past-file") as failed:
        compile_region(region={"mode": "manual"}, plan={"place": 600})
    assert "VGPR budget" in str(failed.value)
    assert len(list(compile_region.cache.rglob("*.pkl"))) == 1


def test_a_placed_fragment_that_is_zero_filled_and_carried_through_a_loop(compile_region):
    """The accumulator: filled with zero before the loop, read and written in every iteration.

    The zero and the sum are two values of one placed variable, live at once
    at the loop entry: the register plan places the result and reports the
    copy, if one is needed.
    """
    report = _only_report(compile_region(region={"mode": "manual"}, plan={"place_sum": 48}))
    assert report["status"] == "ok"
    pins = [item for item in report["plan"] if item["kind"] == "pin"]
    assert pins and {item["result"] for item in pins} == {"honoured"}
    assert {item["got"] for item in pins} == {"v48-v51"}
    (body,) = report["regions"]
    # The sum is in its place in the loop, both halves.
    sums = [rec["asm"] for rec in body["listing"] if rec["asm"].startswith("v_pk_add_f32")]
    assert [asm.split(",")[0] for asm in sums] == ["v_pk_add_f32 v[50:51]", "v_pk_add_f32 v[48:49]"]


def test_a_region_cap_is_checked(compile_region):
    report = _only_report(compile_region(region={"mode": "manual"}, plan={"cap": 64}))
    (body,) = report["regions"]
    (cap,) = body["plan"]
    assert (cap["kind"], cap["vgprs"], cap["result"]) == ("cap", 64, "honoured")

    with pytest.raises(flydsl.RegionError, match=r"plan: cap vgprs=2.*instructions use a register at or above the cap"):
        compile_region(region={"mode": "manual"}, plan={"cap": 2})
    with pytest.raises(ValueError, match='register cap on region "tail", but the kernel has no region of that name'):
        compile_region(region={"mode": "manual"}, plan={"cap": 64, "cap_region": "tail"})


# ──────────────────────────────────────────────────────────────
# Lock
# ──────────────────────────────────────────────────────────────


def test_a_digest_lock_is_written_and_checked_through_fx_region(compile_region):
    digest = {"mode": "manual", "lock": "digest"}
    compile_region(region=digest)  # a first build writes the file
    written = compile_region.lock_file.read_text()
    line = r"= digest sha256:[0-9a-f]{64} lines=\d+ waits=\d+ nops=\d+ copies=\d+\n"
    assert re.search(r"/body@gfx942#[^\n]*\]\n(# [^\n]*\n)*: 0\n" + line, written)
    assert "global_load_dwordx4" not in written
    assert compile_region(region=digest)
    with pytest.raises(flydsl.RegionError, match="part 0: differs from the digest the lock holds") as inside:
        compile_region(region=digest, variant="wait_inside")
    assert "s_waitcnt vmcnt(0) lgkmcnt(0)" not in str(inside.value), "a digest lock keeps no line to show"
    # The same code locked with lock=True compares as the digest did.
    assert compile_region(region={"mode": "manual", "lock": True})
    assert compile_region.lock_file.read_text() == written


def _ordered_launch(order):
    """A kernel factory: ``order`` is a constant the kernel function reads from its factory."""

    @flyc.kernel
    def ordered_kernel(A: fx.Tensor):
        with fx.region("hot", mode="manual", lock=True):
            for count in order:
                fx.rocdl.s_waitcnt(lgkmcnt=count)

    @flyc.jit
    def launch(A: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        ordered_kernel(A).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def test_a_constant_of_a_factory_names_another_section_and_the_error_says_where_to_keep_it(
    compile_region, monkeypatch, capsys
):
    a = torch.zeros(64)
    flyc.compile(_ordered_launch((1, 2)), a)  # a first build writes the file
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    with pytest.raises(flydsl.RegionError, match="has no section") as other:
        flyc.compile(_ordered_launch((2, 1)), a)
    text = str(other.value)
    assert "the file locks this region for other signatures or configurations: ordered_kernel" in text
    assert "/hot@gfx942#" in text and "such as an argument of a factory" in text
    assert (
        "fix: read a value that changes from build to build, such as an instruction order, from a module-level "
        "table, which is not part of the key; or, if this is a new configuration to lock, write it with "
        "FLYDSL_REGION_LOCK=update"
    ) in text
    assert flyc.compile(_ordered_launch((1, 2)), a), "the order the file was written for still matches"
    # Without compare the section is added, and the line on stderr says the same.
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    capsys.readouterr()
    flyc.compile(_ordered_launch((2, 1)), a)
    told = capsys.readouterr().err
    assert "had no section for 1 region of this build" in told and "ordered_kernel" in told, told
    assert "fix: read a value that changes from build to build" in told
    assert "FLYDSL_REGION_LOCK=compare refuses a missing section" in told


def test_lock_is_checked_on_a_compile_and_on_a_cache_hit(compile_region, monkeypatch):
    locked = {"mode": "manual", "lock": True}
    compile_region.lock_file.write_text("")
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "compare")
    with pytest.raises(flydsl.RegionError, match="has no section in .*FLYDSL_REGION_LOCK=update"):
        compile_region(region=locked)
    assert compile_region.counter["n"] == 1
    assert compile_region.lock_file.read_text() == "" and not list(compile_region.cache.rglob("*.pkl"))

    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    compile_region(region=locked)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    written = compile_region.lock_file.read_text()
    assert "/body@gfx942#" in written and "\nglobal_load_dwordx4 " in written
    # The wait the compiler added is recorded, marked as its own.
    assert "\n~ s_waitcnt vmcnt(0)\n" in written
    assert compile_region.counter["n"] == 2

    # Warm cache: nothing is compiled, and the lock is still checked.
    compile_region(region=locked)
    assert compile_region.counter["n"] == 2

    # An edit outside the region keeps the lock.
    compile_region(region=locked, variant="wait_outside")
    assert compile_region.counter["n"] == 3
    # An edit inside breaks it. Here it is a wait the author wrote: part of the lock, unlike the compiler's.
    with pytest.raises(flydsl.RegionError, match="no longer matches") as inside:
        compile_region(region=locked, variant="wait_inside")
    assert "added: position 3 's_waitcnt vmcnt(0) lgkmcnt(0)' was emitted but is not locked" in str(inside.value)
    (body,) = inside.value.report["regions"]
    assert [p["origin"] for p in body["added_lines"]] == ["compiler", "author"]

    # A deliberately altered lock fails on the cache hit, with the instruction named.
    lines = written.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("["))
    altered = lines[: first + 1] + ["v_mov_b32 v0, v1"] + lines[first + 1 :]
    compile_region.lock_file.write_text("\n".join(altered) + "\n")
    before = compile_region.counter["n"]
    # The line added in front moves the wait of the compiler one position on: that is no entry of the error.
    with pytest.raises(flydsl.RegionError, match="v_mov_b32 v0, v1") as noted:
        compile_region(region=locked)
    assert "what the compiler added changed" not in str(noted.value) and "note:" not in str(noted.value)
    assert compile_region.counter["n"] == before

    # The update switch works with the warm cache: the lock is the one first written again.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    with pytest.warns(flydsl.RegionWarning, match="^region lock: .* rewritten in .*: 1 differences"):
        compile_region(region=locked)
    assert compile_region.counter["n"] == before
    assert compile_region.lock_file.read_text() == written


def test_the_report_has_the_counts_of_the_lock_behind_an_update_and_behind_a_cache_hit(
    compile_region, monkeypatch, tmp_path
):
    """``locked``, what the lock holds of what the compiler added, is in the report of a region that has a lock."""
    locked = {"mode": "manual", "lock": True}
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    (body,) = _only_report(compile_region(region=locked))["regions"]
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    counts = dict(body["added"])
    assert counts["waits"] == 1 and body["locked"] == counts

    # Answered from the cache, without the switch: the lock is compared, and the report that is returned and
    # the one that is kept have its counts. Also when the stored report has none.
    del body["locked"]
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    (hit,) = _only_report(compile_region(region=locked))["regions"]
    monkeypatch.delenv("FLYDSL_REGION_REPORT")
    (kept,) = (tmp_path / "reports").glob("*.regions.json")
    assert compile_region.counter["n"] == 1
    assert hit.get("locked") == counts
    assert json.loads(kept.read_text())["regions"][0].get("locked") == counts

    # A hit on a lock file that changed fails.
    lines = compile_region.lock_file.read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("["))
    altered = lines[: first + 1] + ["v_mov_b32 v0, v1"] + lines[first + 1 :]
    compile_region.lock_file.write_text("\n".join(altered) + "\n")
    with pytest.raises(flydsl.RegionError, match="^region lock check failed\n"):
        compile_region(region=locked)
    assert compile_region.counter["n"] == 1

    # A region without lock= is compared with no lock: its report has no such counts.
    (free,) = _only_report(compile_region(region={"mode": "manual"}))["regions"]
    assert "locked" not in free and free["added"] == counts


def test_a_second_call_in_one_process_is_checked_as_a_fresh_process_is(
    compile_region, monkeypatch, tmp_path, stored_checks
):
    """A jitted function keeps its artifact in memory. A call it answers behind a change of what the checks
    read (the lock file, a switch) runs the checks of a disk hit."""
    locked = {"mode": "manual", "lock": True}
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    compile_region(region=locked)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    written = compile_region.lock_file.read_text()
    a, c = torch.zeros(_ROWS, _COLS), torch.zeros(_ROWS, _COLS)

    def again():
        return flyc.compile(_launch, a, c, 5)  # as compile_region calls it, with the memory of _launch kept

    # Only that memory may answer from here on: not the cache manager, not a compile.
    assert len(_launch._mem_cache) == 1
    monkeypatch.setattr(_launch.cache_manager, "get", lambda key: pytest.fail("the cache manager was asked"))
    again()  # checked: the update that compiled it recorded the lock, and is not remembered
    assert len(stored_checks) == 1

    # A lock file that changed between two calls fails the second one, with the instruction named.
    lines = written.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("["))
    compile_region.lock_file.write_text(
        "\n".join(lines[: first + 1] + ["v_mov_b32 v0, v1"] + lines[first + 1 :]) + "\n"
    )
    for _ in range(2):
        with pytest.raises(flydsl.RegionError, match="region lock check failed") as failed:
            again()
        assert "removed: position 0 'v_mov_b32 v0, v1' is locked but was not emitted" in str(failed.value)
    assert len(stored_checks) == 3
    # The artifact stays where it was: the call passes again with the lock that was written for it,
    # and that it passed against.
    compile_region.lock_file.write_text(written)
    again()
    assert len(stored_checks) == 3
    # The report is kept on the call behind the switch too, and the update switch rewrites the lock.
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    again()
    assert len(list((tmp_path / "reports").glob("*.regions.json"))) == 1
    compile_region.lock_file.unlink()
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    again()
    assert compile_region.lock_file.read_text() == written
    assert compile_region.counter["n"] == 1 and len(_launch._mem_cache) == 1 and len(stored_checks) == 5


# The memory of a jitted function answers every call but the first. The check of the stored reports runs on
# such a call only when something it reads changed since the last check of that artifact that passed.


@pytest.fixture
def stored_checks(monkeypatch):
    """One entry per check of the reports stored with an artifact (``_accept_cached_region_reports``)."""
    calls = []
    real = jit_function._accept_cached_region_reports
    monkeypatch.setattr(jit_function, "_accept_cached_region_reports", lambda *args: (calls.append(1), real(*args))[1])
    return calls


def _again():
    """The call ``compile_region`` made, with the memory of ``_launch`` kept."""
    return flyc.compile(_launch, torch.zeros(_ROWS, _COLS), torch.zeros(_ROWS, _COLS), 5)


def _locked_in_memory(compile_region, monkeypatch) -> str:
    """Compile the locked region under the update switch, then let only the memory of ``_launch`` answer.

    Returns the text of the lock file. An update is not remembered: the first call from here on is checked.
    """
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    compile_region(region={"mode": "manual", "lock": True})
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert len(_launch._mem_cache) == 1
    monkeypatch.setattr(_launch.cache_manager, "get", lambda key: pytest.fail("the cache manager was asked"))
    return compile_region.lock_file.read_text()


def test_a_call_with_nothing_changed_does_not_check_the_stored_reports_again(
    compile_region, monkeypatch, stored_checks
):
    _locked_in_memory(compile_region, monkeypatch)
    _again()
    assert len(stored_checks) == 1
    for _ in range(3):
        _again()
    assert len(stored_checks) == 1 and compile_region.counter["n"] == 1


def test_a_lock_file_that_changed_between_two_calls_is_checked_and_fails_every_call(
    compile_region, monkeypatch, stored_checks
):
    """The content of the lock file, not its size or its times; and a check that failed is not remembered."""
    written = _locked_in_memory(compile_region, monkeypatch)
    lock_file = compile_region.lock_file
    _again()
    _again()
    assert len(stored_checks) == 1

    def write_keeping_the_times(text):
        was = lock_file.stat()
        lock_file.write_text(text)
        os.utime(lock_file, ns=(was.st_atime_ns, was.st_mtime_ns))
        now = lock_file.stat()
        assert (now.st_size, now.st_mtime_ns) == (was.st_size, was.st_mtime_ns)

    # Two instructions of the section swapped: the same size, and the times of the file put back.
    lines = written.splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith("["))
    body = [i for i in range(head + 1, len(lines)) if lines[i] and lines[i][0] not in "#=~:@["]
    first, second = next((i, j) for i, j in zip(body, body[1:]) if lines[i] != lines[j])
    lines[first], lines[second] = lines[second], lines[first]
    write_keeping_the_times("\n".join(lines) + "\n")
    for checks in (2, 3):
        with pytest.raises(flydsl.RegionError, match="region lock check failed"):
            _again()
        assert len(stored_checks) == checks
    # The lock as it was when the artifact passed: the call passes, and that state is the one remembered.
    write_keeping_the_times(written)
    _again()
    assert len(stored_checks) == 3
    # A lock file that is gone is a change too: the call writes it again, as a first build does.
    lock_file.unlink()
    _again()
    assert len(stored_checks) == 4 and lock_file.read_text() == written
    assert compile_region.counter["n"] == 1


def test_a_switch_that_changed_between_two_calls_is_checked_and_an_update_on_every_call(
    compile_region, monkeypatch, tmp_path, capsys, stored_checks
):
    written = _locked_in_memory(compile_region, monkeypatch)
    _again()
    _again()
    assert len(stored_checks) == 1

    # FLYDSL_REGION_REPORT: the call behind the change keeps the report, the one behind that checks nothing.
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    _again()
    assert len(list((tmp_path / "reports").glob("*.regions.json"))) == 1 and len(stored_checks) == 2
    _again()
    assert len(stored_checks) == 2
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "other"))
    _again()
    assert len(list((tmp_path / "other").glob("*.regions.json"))) == 1 and len(stored_checks) == 3

    # FLYDSL_REGION_LOCK=update is a compile request: every call records the locks and says so.
    compile_region.lock_file.unlink()
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    capsys.readouterr()
    for checks in (4, 5, 6):
        _again()
        assert capsys.readouterr().err.count("FLYDSL_REGION_LOCK=update is set: the region locks") == 1
        assert len(stored_checks) == checks
    assert compile_region.lock_file.read_text() == written
    # It is not remembered either. What is: the last check that passed, of this artifact against this lock.
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    _again()
    assert len(stored_checks) == 6 and capsys.readouterr().err == ""
    assert compile_region.counter["n"] == 1


def test_the_call_behind_a_compile_or_a_disk_hit_does_not_check_the_stored_reports(
    compile_region, monkeypatch, tmp_path, stored_checks
):
    """A compile and a disk hit run their checks; what they checked is remembered for the calls behind them."""
    locked = {"mode": "manual", "lock": True}
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    compile_region(region=locked)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")

    # A compile that checks the lock: the same kernel with an empty disk cache.
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache2"))
    compile_region(region=locked)
    assert compile_region.counter["n"] == 2 and stored_checks == []
    _again()
    assert stored_checks == []

    # A disk hit, as a fresh process has it: the artifact is read from the file and its reports are checked.
    _launch.cache_manager.memory_cache.clear()
    compile_region(region=locked)
    assert compile_region.counter["n"] == 2 and len(stored_checks) == 1
    _again()
    assert len(stored_checks) == 1

    # A kernel without regions has nothing to check, and no key is made for it.
    monkeypatch.setattr(jit_function, "_region_check_key", lambda kernels: pytest.fail("a key was made"))
    compile_region(variant="no_region")
    _again()
    assert compile_region.counter["n"] == 3 and len(stored_checks) == 1


def test_what_is_remembered_is_the_check_of_one_artifact(compile_region, monkeypatch, tmp_path, stored_checks):
    """Another artifact under the same cache key, here one the update switch built, was not checked."""
    locked = {"mode": "manual", "lock": True}
    written = _locked_in_memory(compile_region, monkeypatch)
    _again()
    _again()
    assert len(stored_checks) == 1
    (checked,) = _launch._mem_cache.values()

    # The same kernel and the same lock, compiled again under the switch: the disk cache is empty.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache2"))
    compile_region(region=locked)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    (rebuilt,) = _launch._mem_cache.values()
    assert compile_region.counter["n"] == 2 and rebuilt is not checked
    assert compile_region.lock_file.read_text() == written and len(stored_checks) == 1
    _again()
    assert len(stored_checks) == 2
    _again()
    assert len(stored_checks) == 2


def test_the_key_of_a_check_holds_what_the_trace_declared_and_not_the_tags(monkeypatch, tmp_path):
    for name in ("FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    entry = {
        "id": 1,
        "name": "body",
        "base": "body",
        "mode": "auto",
        "compiler": "assist",
        "hazards": "warn",
        "lock": True,
        "file": str(tmp_path / "kernel.py"),
        "switched": "",
    }

    def key(symbol="k", tags=None, **changed):
        kernel = {"mode": "auto", "spec": "0a", "config": "", "regions": [dict(entry)], "tags": tags or {}}
        for name, value in changed.items():
            (kernel if name in kernel else kernel["regions"][0])[name] = value
        return jit_function._region_check_key({symbol: kernel})

    same = key()
    assert key() == same and key(tags={3: "ring 'kbuf' member 1"}) == same
    changes = dict(symbol="other", mode="manual", spec="0b", config="n=2", switched="FLYDSL_REGION_MODE")
    changes.update(name="other", compiler="check", hazards="fix", lock="literal", file=str(tmp_path / "other.py"), id=2)
    for name, value in changes.items():
        assert key(**{name: value}) != same, name
    # The lock file: absent, then its content.
    (tmp_path / "kernel.py.regions.lock").write_text("a\nb\n")
    present = key()
    assert present != same
    (tmp_path / "kernel.py.regions.lock").write_text("b\na\n")
    swapped = key()
    assert swapped != present
    # The two switches.
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    kept = key()
    assert kept != swapped
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    updating = key()
    assert updating != kept
    # The warning filters: they decide whether a RegionWarning of the check is an error. One that no
    # run of the tests has yet, whatever its -W says.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="a text of this test", category=flydsl.RegionWarning)
        assert key() != updating
    assert key() == updating


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_the_warning_of_a_check_region_comes_with_a_check_and_not_on_every_call(monkeypatch, tmp_path, stored_checks):
    """``hazards="warn"``: the call that checks warns. Made an error, the warning fails every call."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    wait = r"region \"sum\" \(kernel\.py:\d+\) \(check, .*\):\n  the compiler added 's_waitcnt vmcnt\(0\)'"

    def warned(call) -> int:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            call()
        texts = [str(w.message) for w in seen if issubclass(w.category, flydsl.RegionWarning)]
        assert all(re.search(wait, text) for text in texts)
        return len(texts)

    # The compile, under the update switch for the lock of the second kernel: not remembered.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    call = _two_kernels_in_one_launch()
    assert warned(call) == 1 and stored_checks == []
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    # Call 1 is checked and warns, call 2 is not and does not; a call behind a change is and does.
    assert warned(call) == 1 and len(stored_checks) == 1
    assert warned(call) == 0 and len(stored_checks) == 1
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    assert warned(call) == 1 and len(stored_checks) == 2
    assert warned(call) == 0 and len(stored_checks) == 2

    # The warning made an error is a change of what the check reads, and a check that raised is not
    # remembered: call 1 fails, and call 2 fails.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        for checks in (3, 4):
            with pytest.raises(flydsl.RegionWarning, match=wait):
                call()
            assert len(stored_checks) == checks
        # The same with another change in front of the two calls.
        monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "other"))
        for checks in (5, 6):
            with pytest.raises(flydsl.RegionWarning, match=wait):
                call()
            assert len(stored_checks) == checks
    # Without the filter the call is checked for the new directory, and warns once.
    assert warned(call) == 1 and len(stored_checks) == 7
    assert warned(call) == 0 and len(stored_checks) == 7


def test_the_update_switch_says_on_stderr_that_the_locks_were_recorded(compile_region, monkeypatch, capsys):
    """One line per compile request, not a warning: under the switch a lock is recorded, not checked."""
    locked = {"mode": "manual", "lock": True}
    line = (
        "FLYDSL_REGION_LOCK=update is set: the region locks of this compile were recorded in "
        f"{compile_region.lock_file}, not checked\n"
    )

    def said(**cfg):
        capsys.readouterr()
        compile_region(**cfg)
        return [text + "\n" for text in capsys.readouterr().err.splitlines() if "FLYDSL_REGION_LOCK" in text]

    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        # A compile, then a cache hit: once each.
        assert said(region=locked) == [line]
        assert said(region=locked) == [line] and compile_region.counter["n"] == 1
        # Nothing is locked, so nothing was recorded.
        assert said(region={"mode": "manual"}) == []
        # Without the switch the locks are checked, and nothing is said.
        monkeypatch.delenv("FLYDSL_REGION_LOCK")
        assert said(region=locked) == []


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
def test_the_lock_of_a_check_region_that_a_switch_makes_auto_is_not_compared(monkeypatch, tmp_path, capsys):
    """A switch is a trial of the region in "auto": its lock holds the region as written, so one line says the
    lock was not compared (on stderr for the variable, a warning for the hint), and the update switch refuses to
    record the trial."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    lock = tmp_path / "kernel.py.regions.lock"
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    _compile_check(lock=True)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    written = lock.read_bytes()
    assert b"\n= check\n" in written
    _compile_check(lock=True)

    cases = (
        ("sum=auto", {}, "FLYDSL_REGION_MODE"),
        ("*=auto", {}, 'FLYDSL_REGION_MODE ("*=auto")'),
        (None, {"region_mode": "sum=auto"}, "the region_mode hint"),
    )
    for switch, hints, source in cases:
        line = (
            f'region "sum": lock not compared: {source} makes the region auto. fix: compare the lock on a build '
            f'without {source.partition(" (")[0]}.'
        )
        if switch:
            monkeypatch.setenv("FLYDSL_REGION_MODE", switch)
        else:
            monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
        with warnings.catch_warnings(record=True) as said, CompilationContext.compile_hints(hints):
            warnings.simplefilter("always")
            _compile_check(lock=True)
        texts = [str(w.message) for w in said if issubclass(w.category, flydsl.RegionWarning)]
        err = capsys.readouterr().err
        if switch:
            assert [t for t in texts if "lock not compared" in t] == [] and line in err.splitlines(), (texts, err)
            assert not texts and 'compiled as "auto"' in err, (texts, err)
        else:
            assert [t for t in texts if "lock not compared" in t] == [line] and line not in err, (texts, err)
            assert any('compiled as "auto"' in t for t in texts), texts

        # Recording the trial would replace the region as written: refused, and the file is left as it is.
        monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
        # The check region's switch warning comes at the trace, before the refusal: let it pass under -W error.
        with warnings.catch_warnings(), CompilationContext.compile_hints(hints):
            warnings.simplefilter("always", flydsl.RegionWarning)
            with pytest.raises(flydsl.RegionError, match='FLYDSL_REGION_LOCK=update with a switch.*region "sum"'):
                _compile_check(lock=True)
        monkeypatch.delenv("FLYDSL_REGION_LOCK")
        assert lock.read_bytes() == written

    # Without the switch the lock is compared again, and still matches.
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        _compile_check(lock=True)


def _body_listing(compiled) -> list:
    (body,) = _parts(_only_report(compiled), "body").values()
    return [rec["asm"] for rec in body["listing"]]


def test_lock_compares_values_and_planned_registers(compile_region, monkeypatch):
    """What the lock holds: the order, which value feeds which instruction, and the registers that were planned."""
    locked = {"mode": "manual", "lock": True}
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    base = _body_listing(compile_region(region=locked))
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert re.search(r"\nglobal_load_dwordx4 v%\[\d+:\d+\], ", compile_region.lock_file.read_text())

    # An edit outside the region that renumbers its registers: the same instructions, other numbers, and the lock holds.
    busy = _body_listing(compile_region(region=locked, variant="busy_outside"))
    assert [line.split()[0] for line in busy] == [line.split()[0] for line in base]
    assert busy != base, "the edit must change the registers of the region, or this test shows nothing"

    # The same instruction fed by another value: the lock fails and names it. The wait the compiler no longer
    # adds is an entry of the same error.
    added = r"\n\[.*/body@gfx942#.*\] what the compiler added changed \(1 locked, 0 now\):\n"
    with pytest.raises(flydsl.RegionError, match="no longer matches") as other:
        compile_region(region=locked, variant="other_value")
    assert "v_pk_add_f32" in str(other.value) and re.search(added, str(other.value))

    # lock="literal" is the comparison of every register: it fails on the renumbering.
    literal = {"mode": "manual", "lock": "literal"}
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    with pytest.warns(flydsl.RegionWarning, match="^region lock: .* rewritten"):
        compile_region(region=literal)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert "\n= literal\n" in compile_region.lock_file.read_text()
    compile_region(region=literal)
    with pytest.raises(flydsl.RegionError, match="operands changed"):
        compile_region(region=literal, variant="busy_outside")

    # A planned register is compared as it is: placed at v40 and locked, then placed at v44.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    with pytest.warns(flydsl.RegionWarning, match="^region lock: .* rewritten"):
        compile_region(region=locked, plan={"place": 40})
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert "\nglobal_load_dwordx4 v[40:43], " in compile_region.lock_file.read_text()
    compile_region(region=locked, plan={"place": 40}, variant="busy_outside")
    with pytest.raises(flydsl.RegionError, match=r"operands changed: locked 'global_load_dwordx4 v\[40:43\], "):
        compile_region(region=locked, plan={"place": 44})


def test_a_lock_of_the_first_format_asks_to_be_rewritten(compile_region, monkeypatch):
    locked = {"mode": "manual", "lock": True}
    compile_region.lock_file.write_text(
        "# FlyDSL region lock. Each section is one locked region: its instructions and\n"
        "# registers in emitted order.\n\n[launch_kernel_0/body@gfx942#00000000]\nglobal_load_dwordx4 v[0:3], v4, s[0:1]\n"
    )
    with pytest.raises(
        flydsl.RegionError, match="is a region lock of format 1; rewrite it with FLYDSL_REGION_LOCK=update"
    ):
        compile_region(region=locked)
    assert not list(compile_region.cache.rglob("*.pkl"))
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    with pytest.warns(flydsl.RegionWarning, match="was a region lock of format 1"):
        compile_region(region=locked)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert compile_region.lock_file.read_text().startswith("# FlyDSL region lock, format 4.")
    compile_region(region=locked)


def test_a_rejection_llvm_reports_many_times_reaches_the_author_once():
    from flydsl.compiler.diagnostics import DiagRecord, SourceFrame

    def record(message, line):
        return DiagRecord(message, chain=[SourceFrame("kernel.py", line)])

    same = [record("fly.mir: operand 2 of V_ADD_U32_e64 is not a register", 41) for _ in range(24)]
    other = record("fly.mir: operand 2 of V_ADD_U32_e64 is not a register", 57)
    once = jit_function._once_each([*same, other])
    assert [(r.chain[0].line, r.notes) for r in once] == [
        (41, ["reported 24 times, once per instance of the op in the code"]),
        (57, []),
    ]


def test_region_report_directory_keeps_the_report_on_a_cache_hit(compile_region, monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    compile_region(region={"mode": "manual"})
    (saved,) = (tmp_path / "reports").glob("*.regions.json")
    saved.unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compile_region(region={"mode": "manual"})
    assert compile_region.counter["n"] == 1
    assert saved.exists()


def _pointer_loads(written, A, C, tid):
    x = A[tid]
    if written == "twice":
        x = x + A[tid]  # the same load again
    if written == "unused":
        _ = A[tid + 64]  # a load nothing reads
    C[tid] = x


def _compile_pointer_loads(written, mode):
    """Pointer loads written with plain indexing in a region: ``written`` is ``once``, ``twice`` or ``unused``."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("body", mode=mode):
            _pointer_loads(written, A, C, tid)

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


@pytest.mark.parametrize("written", ["twice", "unused"])
def test_a_load_the_front_end_merges_or_deletes_is_reported(monkeypatch, tmp_path, written):
    """The front end merges identical loads and deletes unused ones before LLVM tags anything: counted instead."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    message = "removed: 'load.as1': 2 written in region \"body\", 1 reached code generation"
    with pytest.raises(flydsl.RegionError, match=re.escape(message)) as failed:
        _compile_pointer_loads(written, "manual")
    assert {(item["kind"], item["count"]) for item in failed.value.report["accesses"]} == {
        ("load.as1", 1),
        ("store.as1", 1),
    }

    # Written once it is emitted and nothing is reported; in an auto region the load is the compiler's.
    (region,) = _only_report(_compile_pointer_loads("once", "manual"))["regions"]
    assert region["status"] == "ok" and _asm(region).count("global_load_dword") == 1
    (region,) = _only_report(_compile_pointer_loads(written, "auto"))["regions"]
    assert region["status"] == "ok"


def _compile_stores_in_two_arms(same_value, constants=False):
    """A store in each arm of an ``if`` / ``else`` on a device value, in a manual region, at two addresses.

    With ``constants`` the arms store 5 and 6.
    """

    @flyc.kernel
    def kernel(C: fx.Pointer, n: fx.Int32):
        tid = fx.thread_idx.x
        with fx.region("body", mode="manual"):
            if tid < n:
                C[tid + 64] = 5 if constants else tid
            else:
                C[tid + 128] = 6 if constants else (tid if same_value else tid + 1)
        C[tid] = tid

    @flyc.jit
    def launch(C: fx.Pointer, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        kernel(C, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    return flyc.compile(launch, flyc.from_c_void_p(fx.Int32, buf.data_ptr()), 32, compile_only=True)


@pytest.mark.parametrize(
    "kind, build",
    [
        ("store", lambda: _compile_stores_in_two_arms(same_value=True)),
        # Constants at two addresses: address and value differ, and still one store.
        ("store", lambda: _compile_stores_in_two_arms(same_value=False, constants=True)),
        ("load", lambda: _compile_pointer_loads("twice", "manual")),
        ("load", lambda: _compile_pointer_loads("unused", "manual")),
    ],
    ids=["same-value-in-both-arms", "constants-in-both-arms", "two-identical-loads", "unused-load"],
)
def test_the_same_store_in_both_arms_of_a_branch_is_reported_with_its_cause(monkeypatch, tmp_path, kind, build):
    """The front end merges two accesses into one or deletes one: the message names the causes and their cures."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    message = f"removed: '{kind}.as1': 2 written in region \"body\", 1 reached code generation"
    with pytest.raises(flydsl.RegionError, match=re.escape(message)) as failed:
        build()
    text = str(failed.value)
    assert "merged two into one" in text and "fix: write a merged access once" in text
    assert "use the value of a deleted one" in text


def test_arms_that_store_different_computed_values_stay_two_stores(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    # Arms that store different values stay two stores, one in each arm, and nothing is reported.
    report = _only_report(_compile_stores_in_two_arms(same_value=False))
    parts = _parts(report, "body")
    assert report["status"] == "ok"
    assert [_asm(parts[arm]).count("global_store_dword") for arm in ("0.then.0", "0.else.0")] == [1, 1]


def test_the_waves_per_simd_of_the_kernel_are_in_the_report_and_the_lock(compile_region, monkeypatch):
    """The register count of the whole kernel decides how many waves a SIMD holds: recorded, and a change fails."""
    locked = {"mode": "manual", "lock": True}

    def compiled(first_register):
        return compile_region(region=locked, variant="busy_outside", plan={"outside": first_register})

    # A fragment outside the region in v56-v59: 60 registers, eight waves on a SIMD of gfx942.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    occupancy = _only_report(compiled(56))["occupancy"]
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert (occupancy["vgprs"], occupancy["agprs"], occupancy["waves_per_simd"]) == (60, 0, 8)
    assert "\n# occupancy: vgprs=60 agprs=0 " in compile_region.lock_file.read_text()
    assert " waves=8 lds_waves=" in compile_region.lock_file.read_text()

    # Four registers more, 64: still eight waves, the lock holds and nothing is said.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        occupancy = _only_report(compiled(60))["occupancy"]
    assert (occupancy["vgprs"], occupancy["waves_per_simd"]) == (64, 8)

    # 68 registers: seven waves. The instructions of the region are the locked ones, and the lock fails, with both.
    before = len(list(compile_region.cache.rglob("*.pkl")))
    with pytest.raises(flydsl.RegionError, match="^region lock check failed\n") as fewer:
        compiled(64)
    occupancy = fewer.value.report["occupancy"]
    assert (occupancy["vgprs"], occupancy["waves_per_simd"]) == (68, 7)
    text = str(fewer.value)
    assert "/body@gfx942#" in text and "now allow 7 waves per SIMD, the lock was written at 8 (locked: " in text
    assert "vgprs=60" in text and "vgprs=68" in text
    assert "no longer matches" not in text and "not part of the lock" not in text and "note:" not in text
    assert len(list(compile_region.cache.rglob("*.pkl"))) == before, "the binary of a failed check is not cached"

    # The update switch records the new number: that kernel then passes, and says nothing.
    monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
    compiled(64)
    monkeypatch.delenv("FLYDSL_REGION_LOCK")
    assert re.search(r" waves=7( lds_waves=\d+)?\n", compile_region.lock_file.read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        compiled(64)


def test_one_lock_holds_for_two_work_group_sizes_of_a_kernel(monkeypatch, tmp_path):
    """The LDS of a launch limits its waves per SIMD; the lock compares what the registers of the kernel allow."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    lock_file = tmp_path / "kernel.py.regions.lock"

    @flyc.kernel
    def lds_locked(A: fx.Pointer, C: fx.Pointer):
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, 4096]).peek()
        tid = fx.thread_idx.x
        lds[tid] = A[tid + 128]
        C[tid + 128] = lds[tid]
        with fx.region("pair", mode="manual", lock=True):
            p = A[tid]
            q = A[tid + 64]
            C[tid] = p
            C[tid + 64] = q

    def occupancy(block):
        @flyc.jit
        def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
            lds_locked(A, C).launch(grid=(1, 1, 1), block=(block, 1, 1), stream=stream)

        buf = torch.zeros(256, dtype=torch.int32)
        ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
        return _only_report(flyc.compile(launch, ptr, ptr, compile_only=True))["occupancy"]

    for first, second in ((64, 256), (256, 64)):
        lock_file.unlink(missing_ok=True)
        monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
        one = occupancy(first)
        monkeypatch.delenv("FLYDSL_REGION_LOCK")
        text = lock_file.read_text()
        assert (
            text.count("\n[") == 1 and f" waves={one['waves_by_registers']} lds_waves={one['waves_by_lds']}\n" in text
        )
        # The other launch of the same kernel: other waves per SIMD, the same section, and the lock holds.
        with warnings.catch_warnings():
            warnings.simplefilter("error", flydsl.RegionWarning)
            other = occupancy(second)
        assert one["waves_per_simd"] != other["waves_per_simd"], "the launches must differ, or this shows nothing"
        assert one["waves_by_registers"] == other["waves_by_registers"]
        # An update by it has nothing to record.
        monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
        occupancy(second)
        monkeypatch.delenv("FLYDSL_REGION_LOCK")
        assert lock_file.read_text() == text


def test_one_lock_holds_for_two_lds_sizes_of_one_jitted_function(monkeypatch, tmp_path):
    """Two specialisations of one jitted function, the LDS size a compile-time argument: one lock section."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(region_mod, "_user_file", lambda: str(tmp_path / "kernel.py"))
    lock_file = tmp_path / "kernel.py.regions.lock"

    @flyc.kernel
    def sized(A: fx.Pointer, C: fx.Pointer, words: fx.Constexpr[int]):
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, words]).peek()
        tid = fx.thread_idx.x
        lds[tid] = A[tid + 128]
        C[tid + 128] = lds[tid]
        with fx.region("pair", mode="manual", lock=True):
            p = A[tid]
            q = A[tid + 64]
            C[tid] = p
            C[tid + 64] = q

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, words: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
        sized(A, C, words).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())

    def occupancy(words):
        return _only_report(flyc.compile(launch, ptr, ptr, words, compile_only=True))["occupancy"]

    for first, second in ((1024, 8192), (8192, 1024)):
        lock_file.unlink(missing_ok=True)
        monkeypatch.setenv("FLYDSL_REGION_LOCK", "update")
        one = occupancy(first)
        monkeypatch.delenv("FLYDSL_REGION_LOCK")
        assert lock_file.read_text().count("\n[") == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", flydsl.RegionWarning)
            other = occupancy(second)
            occupancy(first)  # the hit in memory of the first one
        assert one["waves_per_simd"] != other["waves_per_simd"], "the two must differ, or this shows nothing"
        assert one["waves_by_registers"] == other["waves_by_registers"]


def _compile_hint_in_manual(hint):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("hot", mode="manual"):
            hint()
            y = A[tid] + tid
        C[tid] = y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


HINTS_WRITTEN = [
    (lambda: fx.rocdl.sched_dsrd(1), "fx.rocdl.sched_dsrd"),
    (lambda: fx.rocdl.sched_mfma(1), "fx.rocdl.sched_mfma"),
    (lambda: fx.rocdl.sched_vmem(1), "fx.rocdl.sched_vmem"),
    (lambda: fx.rocdl.sched_dswr(1), "fx.rocdl.sched_dswr"),
    (lambda: fx.rocdl.sched_group_barrier(fx.rocdl.mask_mfma, 1, 0), "fx.rocdl.sched_group_barrier"),
    (lambda: fx.rocdl.sched_barrier(fx.rocdl.mask_dsrd), "fx.rocdl.sched_barrier with a mask"),
]


@pytest.mark.parametrize("hint, written", HINTS_WRITTEN)
def test_a_hint_in_manual_code_is_refused_by_the_name_written(monkeypatch, tmp_path, hint, written):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    with pytest.raises(ValueError) as no:
        _compile_hint_in_manual(hint)
    text = str(no.value)
    assert text.startswith(f'{written} is a scheduling hint, and it is written in "manual" code'), text
    assert text.endswith(
        'fix: drop the hint and write the instructions in the order you want; for a helper shared with "auto" '
        'code, wrap its call in "with fx.region.drop_hints_in_manual():".'
    ), text


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="needs the fly-machine-op LLVM patch")
@pytest.mark.parametrize(
    "arch, written, recorded, warns",
    [
        ("gfx942", None, "warn", True),
        ("gfx950", None, "warn", True),
        ("gfx1250", None, "fix", False),
        # The value, not the target, is what is asked for: written, it is kept on gfx1250 too.
        ("gfx1250", "warn", "warn", True),
    ],
)
def test_hazards_not_written_follows_the_target(monkeypatch, tmp_path, arch, written, recorded, warns):
    """Not written, ``hazards=`` is ``"warn"`` where a call writes the wait and ``"fix"`` on any other target."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    tables = []
    real = jit_function._enforce_region_reports

    def recording(report_dir, kernels, *rest):
        tables.append([entry for kernel in kernels.values() for entry in kernel["regions"]])
        return real(report_dir, kernels, *rest)

    monkeypatch.setattr(jit_function, "_enforce_region_reports", recording)

    # The compiler needs a wait for the load in front of the region, and the region does not write it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = _compile_check(written_wait=False, hazards=written)
    texts = [str(w.message) for w in caught if issubclass(w.category, flydsl.RegionWarning)]
    assert bool(texts) == warns, texts
    if warns:
        assert any("the compiler" in text and "'s_" in text for text in texts), texts
    assert [[entry["hazards"] for entry in table] for table in tables] == [[recorded]]
    (region,) = _only_report(compiled)["regions"]
    assert region["status"] == "ok"


def test_the_queries_of_the_traced_code_are_reached_from_fx_region_and_fx_rocdl():
    kept = importlib.import_module("flydsl.expr.rocdl.mir")
    assert fx.region.current_mode is region_mod.current_mode
    assert fx.region.current_compiler is region_mod.current_compiler
    assert fx.region.drop_hints_in_manual is region_mod.drop_hints_in_manual
    assert fx.rocdl.kept_as_written is kept.kept_as_written
    from flydsl.expr.region import current_compiler, current_mode, drop_hints_in_manual
    from flydsl.expr.rocdl.mir import kept_as_written

    assert (current_mode, current_compiler, drop_hints_in_manual) == (
        fx.region.current_mode,
        fx.region.current_compiler,
        fx.region.drop_hints_in_manual,
    )
    assert kept_as_written is fx.rocdl.kept_as_written


def _compile_class_level_queries(seen, hint):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("r", mode="manual"):
            seen["mode"] = fx.region.current_mode()
            seen["compiler"] = fx.region.current_compiler()
            used = hint()
            y = A[tid] + tid
            if used is not None:
                y = y + used
        C[tid] = y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def test_the_class_level_queries_work_inside_a_kernel(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    def dropped():
        with fx.region.drop_hints_in_manual():
            fx.rocdl.sched_dsrd(1)

    def kept():
        with fx.rocdl.kept_as_written():
            return fx.rocdl.mir("V_ADD_U32_e64", fx.thread_idx.x, fx.thread_idx.x, type=fx.Int32)

    seen = {}
    _compile_class_level_queries(seen, dropped)
    assert seen == {"mode": "manual", "compiler": "assist"}
    with pytest.raises(ValueError, match="is a scheduling hint"):
        _compile_class_level_queries({}, lambda: fx.rocdl.sched_dsrd(1))
    if hasattr(mlir_rocdl, "fly_mir"):
        _compile_class_level_queries({}, kept)


def test_the_region_errors_are_exported_from_flydsl():
    assert {"RegionError", "RegionWarning"} <= set(flydsl.__all__)
    namespace = {}
    exec("from flydsl import *", namespace)
    assert namespace["RegionError"] is flydsl.RegionError and namespace["RegionWarning"] is flydsl.RegionWarning
