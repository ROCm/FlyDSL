# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.region``: a span of a kernel with its own mode, checked after code generation.

Compile-only (host tensors are compile placeholders), so no device is needed.
Every test that depends on the region checker first shows the check failing.
"""

import copy
import importlib
import re
import typing
import warnings

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl._mlir.dialects import llvm
from flydsl.compiler import jit_function
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.compiler.llvm_options import internal_llvm_options
from flydsl.experimental import register_allocation as reg
from flydsl.runtime.device import get_rocm_arch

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
#: The text of the inline asm of a variant.
_ASM = {"asm": "s_nop 0"}
#: What a test compiles for when its subject is not specific to one architecture: wave64 CDNA and wave32 gfx1250.
_ARCHS = ["gfx942", "gfx1250"]
#: The instructions the tests name, as each architecture spells them.
_ISA = {
    "gfx942": {
        "load128": "global_load_dwordx4",
        "load32": "global_load_dword",
        "store32": "global_store_dword",
        "wait": "s_waitcnt vmcnt(0) lgkmcnt(0)",
    },
    "gfx1250": {
        "load128": "global_load_b128",
        "load32": "global_load_b32",
        "store32": "global_store_b32",
        "wait": "s_wait_loadcnt 0x0",
    },
}
#: For a test whose subject is the numbers of one architecture: ``compile_region`` on gfx942 only.
_GFX942_ONLY = pytest.mark.parametrize("compile_region", ["gfx942"], indirect=True)


def _xfail_on_gfx1250(reason):
    """``compile_region`` on each of ``_ARCHS``, the gfx1250 build expected to fail for ``reason``."""
    xfail = pytest.mark.xfail(reason=f"gfx1250: {reason}", strict=True)
    return pytest.mark.parametrize("compile_region", ["gfx942", pytest.param("gfx1250", marks=xfail)], indirect=True)


def _wait_for_loads():
    """The wait an author writes for the loads before it: gfx1250 has no ``s_waitcnt``."""
    if str(get_rocm_arch()).startswith("gfx1250"):
        fx.rocdl.s_wait_loadcnt(0)
    else:
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)


# Plain helpers: Python decides at trace time which variant is traced.
def _sum(rC, rA):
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

    def accumulate():
        fx.copy(copy_atom, thr_gA, rA)  # loop-invariant
        if _CFG.get("variant") == "wait_after_load":
            _wait_for_loads()
        _sum(rC, rA)

    def in_region():
        with fx.region("body", **_CFG.get("region", {})):
            accumulate()
            if _CFG.get("variant") == "nested":
                with fx.region("inner"):
                    _wait_for_loads()
            if _CFG.get("variant") == "loop":
                for _ in range(n):
                    _wait_for_loads()
            if _CFG.get("variant") == "branch":
                # A branch on a device value, as the wave that issues a load is picked in a loop body.
                if (tid >> 4) == n:
                    fx.copy(copy_atom, rC, thr_gC)
            if _CFG.get("variant") == "hint":
                fx.rocdl.sched_mfma(1)
            if _CFG.get("variant") in _ASM:
                llvm.inline_asm(None, [], _ASM[_CFG["variant"]], "", has_side_effects=True)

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


@pytest.fixture(params=_ARCHS)
def compile_region(request, monkeypatch, tmp_path):
    """compile(region=..., variant=..., hints=...) -> the compiled function.

    ``.counter["n"]`` counts real compiles, ``.counter["ir"]`` is the IR text the last one was given, ``.arch``
    the architecture it compiles for.
    """
    monkeypatch.setenv("FLYDSL_GPU_ARCH", request.param)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT", "FLYDSL_DUMP_IR", "COMPILE_ONLY"):
        monkeypatch.delenv(name, raising=False)
    # The file that declares the region, as a message names it: not this test file.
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
    compile.cache = tmp_path / "cache"
    compile.arch = request.param
    return compile


def _only_report(compiled) -> dict:
    (report,) = compiled.region_reports().values()
    return report


def _asm(region: dict) -> list:
    return [rec["asm"].split()[0] for rec in region["listing"]]


def _begin_flags(ir_text: str) -> list:
    """The flags of the region begin markers of a kernel's IR, in the order the regions are entered."""
    return [int(flags) for flags in re.findall(r"rocdl\.fly\.region\.begin \d+, (\d+)", ir_text)]


#: What LLVM is given for a region: bit 0 = manual.
_AUTO, _MANUAL = 0, 1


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
    ],
)
def test_a_wrong_type_is_a_type_error_and_a_wrong_value_a_value_error(argument, wrong_types, wrong_value, message):
    def region(value):
        if argument == "name":
            return fx.region(value)
        return fx.region("body", mode=value)

    for value in wrong_types:
        with pytest.raises(TypeError, match=re.escape(message)) as wrong:
            region(value)
        # The text up to its cure, where it has one.
        assert str(wrong.value).split(". fix: ")[0].endswith(f"got {value!r}")
    with pytest.raises(ValueError, match=re.escape(message)) as wrong:
        region(wrong_value)
    assert str(wrong.value).split(". fix: ")[0].endswith(f"got {wrong_value!r}")


def test_mode_is_given_by_keyword():
    with pytest.raises(TypeError, match="positional argument"):
        fx.region("body", "manual")
    # The signature shows the legal values, and they are the ones the region checks.
    hints = typing.get_type_hints(fx.region.__init__)
    assert typing.get_args(hints["mode"]) == region_mod.MODES


def test_python_none_is_not_a_value_of_mode():
    """Not written, a region has the kernel's mode; a written ``None`` is refused."""
    with pytest.raises(TypeError) as no:
        fx.region("body", mode=None)
    assert str(no.value) == 'region "body": mode=None is not a mode: leave it out for the kernel\'s mode'
    # Left out, the mode is the kernel's: nothing is declared.
    assert fx.region("body").declared is None
    assert fx.region("body", mode="manual").declared == "manual"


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
    load = _ISA[compile_region.arch]["load128"]
    moved = rf"moved: '{load} .*' in bb\.\d+ \(load\.as1\) was written inside a loop and is outside it"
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


def test_a_wait_in_a_manual_region_is_in_the_report_with_who_wrote_it(compile_region):
    # The sum uses the load right after it, so the compiler has to wait for the load.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        # The wait is added and reported, and nothing warns.
        (body,) = _only_report(compile_region(region={"mode": "manual"}))["regions"]
        assert body["status"] == "ok" and [p["origin"] for p in body["added_lines"]] == ["compiler"]
        assert body["added"]["waits"] == 1

        # The author writes the wait: it is the author's, the compiler adds none, and nothing warns.
        (body,) = _only_report(compile_region(region={"mode": "manual"}, variant="wait_after_load"))["regions"]
    wait = _ISA[compile_region.arch]["wait"]
    assert [(p["asm"], p["origin"]) for p in body["added_lines"]] == [(wait, "author")]
    assert body["status"] == "ok" and body["added"]["waits"] == 0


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


def test_the_mode_reaches_llvm_as_the_flags_of_the_begin_marker(compile_region, monkeypatch):
    compile_region()
    assert _begin_flags(compile_region.counter["ir"]) == [_AUTO]
    compile_region(region={"mode": "manual"})
    assert _begin_flags(compile_region.counter["ir"]) == [_MANUAL]
    assert compile_region.counter["n"] == 2

    # A region without mode= has the mode of the code around it: in a manual kernel, and inside a manual region.
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")
    compile_region(variant="nested")
    assert _begin_flags(compile_region.counter["ir"]) == [_MANUAL, _MANUAL]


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


@pytest.mark.parametrize("arch", _ARCHS)
def test_current_mode_is_the_mode_of_the_innermost_region(monkeypatch, tmp_path, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    seen = {}

    def note(where):
        seen[where] = region_mod.current_mode()

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        x = A[tid]
        note("kernel")
        with fx.region("a"):
            note("auto region")
        with fx.region("m", mode="manual"):
            _wait_for_loads()
            note("manual region")
        C[tid] = x

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    flyc.compile(launch, ptr, ptr, compile_only=True)
    assert seen == {"kernel": "auto", "auto region": "auto", "manual region": "manual"}


@pytest.mark.parametrize(
    "region, variant, env, message",
    [
        ({"mode": "manual"}, "nested", None, '"inner" is "auto" inside the "manual" region "body"'),
        ({"mode": "manual"}, "hint", None, 'scheduling hint, and it is written in "manual" code'),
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


def test_inline_asm_in_a_manual_region_is_one_entry_of_the_listing(compile_region):
    (body,) = _only_report(compile_region(region={"mode": "manual"}, variant="asm"))["regions"]
    assert body["status"] == "ok" and "inlineasm" in _asm(body)


@pytest.mark.parametrize("arch", _ARCHS)
def test_an_error_code_generation_reports_without_failing_is_a_compile_error(monkeypatch, tmp_path, arch):
    """Code generation can report an error and still finish, here for an inline asm operand that asks for a
    register the target does not have. A compile with a region turns that report into a ``DSLCompileError``
    that carries it, instead of handing back an object that is not the code written."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("body", mode="manual"):
            x = A[tid]
            llvm.inline_asm(None, [x.ir_value()], "v_mov_b32 v0, $0", "{v999}", has_side_effects=True)
            C[tid] = x

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    with pytest.raises(DSLCompileError, match="could not allocate input reg"):
        flyc.compile(launch, ptr, ptr, compile_only=True)


# ──────────────────────────────────────────────────────────────
# Branches, loops and regions inside a region
# ──────────────────────────────────────────────────────────────


def _parts(report: dict, name: str) -> dict:
    """The parts of the region called ``name``, by part name."""
    return {r.get("part", "0"): r for r in report["regions"] if r.get("name") == name}


@_xfail_on_gfx1250(
    "per-lane branch lowering on gfx10.3+: SIOptimizeExecMasking forms a v_cmpx outside the region that carries "
    "the region's tag, and the checker reports it as moved out of the region (a documented limitation)"
)
def test_a_manual_region_may_hold_a_branch(compile_region):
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
    wait = _ISA[compile_region.arch]["wait"]
    assert [(p["asm"], p["origin"]) for p in inner["added_lines"]] == [(wait, "author")]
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


#: The head of the warning the first kernel of ``_two_kernels_in_one_launch`` gives.
_ATOM_CALLS = "a fx.copy or fx.gemm in a manual region is several atom calls"


def _two_kernels_in_one_launch(second_written):
    """A launch of two kernels with a manual region each; its compile, as a function of no arguments.

    The first kernel gives a ``RegionWarning``: its region holds a ``fx.copy``
    of four floats with a 32-bit atom, four atom calls. The second fails its
    check when ``second_written`` is ``"twice"``: the front end merges the
    load written twice (see ``_pointer_loads``); with ``"once"`` it passes.
    """

    @flyc.kernel
    def first(A: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        g_a = fx.slice(fx.rocdl.make_buffer_tensor(A), (None, None, tid))
        g_c = fx.slice(fx.rocdl.make_buffer_tensor(C), (None, None, tid))
        r_a = fx.make_fragment_like(g_a)
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        with fx.region("copy", mode="manual"):
            fx.copy(atom, g_a, r_a)
        fx.copy(atom, r_a, g_c)

    @flyc.kernel
    def second(P: fx.Pointer, Q: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("body", mode="manual"):
            _pointer_loads(second_written, P, Q, tid)

    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor, P: fx.Pointer, Q: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((1, 4, 64), (0, 64, 1))))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((1, 4, 64), (0, 64, 1))))
        first(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
        second(P, Q).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())

    def compile():
        return flyc.compile(launch, torch.zeros(256), torch.zeros(256), ptr, ptr, compile_only=True)

    compile.launch = launch
    compile.buf = buf  # the memory the pointers name lives as long as the compile function
    return compile


@pytest.fixture(params=_ARCHS)
def two_kernels(request, monkeypatch, tmp_path):
    """The environment of a compile of ``_two_kernels_in_one_launch``; the list counts its real compiles."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", request.param)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT", "COMPILE_ONLY"):
        monkeypatch.delenv(name, raising=False)
    compiles = []
    real = jit_function.MlirCompiler.compile.__func__
    monkeypatch.setattr(
        jit_function.MlirCompiler,
        "compile",
        classmethod(lambda cls, *a, **k: (compiles.append(1), real(cls, *a, **k))[1]),
    )
    return compiles


def _region_warnings(seen) -> list:
    return [str(w.message) for w in seen if issubclass(w.category, flydsl.RegionWarning)]


def test_the_errors_of_every_kernel_of_a_launch_come_before_any_warning(two_kernels, tmp_path):
    """Each kernel of a launch is checked on its own, the first kernel before the second, and a warning is given
    only when every kernel passed. When the second kernel fails, the compile raises its ``RegionError`` and gives
    no warning of the first, also when a filter makes ``RegionWarning`` an error: the warning of the kernel
    checked first does not stand in the place of the error of the kernel behind it."""
    removed = "removed: 'load.as1': 2 written in region \"body\", 1 reached code generation"
    for strict in (False, True):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("error" if strict else "always", flydsl.RegionWarning)
            with pytest.raises(flydsl.RegionError, match=re.escape(removed)):
                _two_kernels_in_one_launch("twice")()
        assert _region_warnings(seen) == []
    assert len(two_kernels) == 2 and not list((tmp_path / "cache").rglob("*.pkl"))

    # When the second kernel passes, the first one's warning is given; with the filter it is the error.
    with pytest.warns(flydsl.RegionWarning, match=_ATOM_CALLS):
        _two_kernels_in_one_launch("once")()
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        with pytest.raises(flydsl.RegionWarning, match=_ATOM_CALLS):
            _two_kernels_in_one_launch("once")()


def test_a_cache_hit_whose_stored_report_does_not_match_the_declared_regions_is_compiled_again(
    two_kernels, monkeypatch
):
    """A cache hit compiles nothing, so it checks the region reports stored with the artifact. When the stored
    report of a kernel does not describe the regions that kernel declares (here: it says the manual region of the
    second kernel is auto), the hit is refused, before any check of any kernel, and the launch is compiled again.
    The first kernel's warning is then given once, by that compile, and not also by the refused hit."""
    compile = _two_kernels_in_one_launch("once")
    with pytest.warns(flydsl.RegionWarning, match=_ATOM_CALLS):
        compile()
    assert len(two_kernels) == 1

    answers = []
    real = jit_function._accept_cached_region_reports

    def stored_for_other_code(reports, kernels):
        reports = copy.deepcopy(reports)
        for region in reports[list(kernels)[-1]]["regions"]:
            region["mode"] = "auto"
        answers.append(real(reports, kernels))
        return answers[-1]

    monkeypatch.setattr(jit_function, "_accept_cached_region_reports", stored_for_other_code)
    compile.launch._mem_cache.clear()
    compile.launch.cache_manager.memory_cache.clear()  # only the disk cache may answer
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", flydsl.RegionWarning)
        compile()
    assert answers and not any(answers)
    assert len(two_kernels) == 2
    (text,) = _region_warnings(seen)
    assert text.startswith(_ATOM_CALLS), text


def test_a_placed_fragment_is_loaded_into_its_registers_in_a_manual_region(compile_region):
    report = _only_report(compile_region(region={"mode": "manual"}, plan={"place": 40}))
    assert report["status"] == "ok"
    # The load goes into the placed registers.
    (body,) = report["regions"]
    assert body["listing"][0]["asm"].startswith(_ISA[compile_region.arch]["load128"] + " v[40:43]")


def test_a_placed_fragment_that_is_zero_filled_and_carried_through_a_loop(compile_region):
    """The accumulator: filled with zero before the loop, read and written in every iteration.

    The zero and the sum are two values of one placed variable, live at once
    at the loop entry: the sum is in the place of the variable.
    """
    report = _only_report(compile_region(region={"mode": "manual"}, plan={"place_sum": 48}))
    assert report["status"] == "ok"
    (body,) = report["regions"]
    # The sum is in its place in the loop, both halves.
    sums = [rec["asm"] for rec in body["listing"] if rec["asm"].startswith("v_pk_add_f32")]
    assert [asm.split(",")[0] for asm in sums] == ["v_pk_add_f32 v[50:51]", "v_pk_add_f32 v[48:49]"]


# ──────────────────────────────────────────────────────────────
# The check of the stored reports on a call the memory answers
# ──────────────────────────────────────────────────────────────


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


def _in_memory(compile_region, monkeypatch):
    """Compile the region, then let only the memory of ``_launch`` answer."""
    compile_region(region={"mode": "manual"})
    assert len(_launch._mem_cache) == 1
    monkeypatch.setattr(_launch.cache_manager, "get", lambda key: pytest.fail("the cache manager was asked"))


def test_a_call_with_nothing_changed_does_not_check_the_stored_reports_again(
    compile_region, monkeypatch, stored_checks
):
    _in_memory(compile_region, monkeypatch)
    for _ in range(4):
        _again()
    assert stored_checks == [] and compile_region.counter["n"] == 1


def test_a_report_directory_that_changed_between_two_calls_is_checked(
    compile_region, monkeypatch, tmp_path, stored_checks
):
    _in_memory(compile_region, monkeypatch)
    _again()
    assert stored_checks == []

    # FLYDSL_REGION_REPORT: the call behind the change keeps the report, the one behind that checks nothing.
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    _again()
    assert len(list((tmp_path / "reports").glob("*.regions.json"))) == 1 and len(stored_checks) == 1
    _again()
    assert len(stored_checks) == 1
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "other"))
    _again()
    assert len(list((tmp_path / "other").glob("*.regions.json"))) == 1 and len(stored_checks) == 2
    assert compile_region.counter["n"] == 1


def test_the_call_behind_a_compile_or_a_disk_hit_does_not_check_the_stored_reports(
    compile_region, monkeypatch, stored_checks
):
    """A compile and a disk hit run their checks; what they checked is remembered for the calls behind them."""
    manual = {"mode": "manual"}
    compile_region(region=manual)
    assert compile_region.counter["n"] == 1 and stored_checks == []
    _again()
    assert stored_checks == []

    # A disk hit, as a fresh process has it: the artifact is read from the file and its reports are checked.
    _launch.cache_manager.memory_cache.clear()
    compile_region(region=manual)
    assert compile_region.counter["n"] == 1 and len(stored_checks) == 1
    _again()
    assert len(stored_checks) == 1

    # A kernel without regions has nothing to check, and no key is made for it.
    monkeypatch.setattr(jit_function, "_region_check_key", lambda kernels: pytest.fail("a key was made"))
    compile_region(variant="no_region")
    _again()
    assert compile_region.counter["n"] == 2 and len(stored_checks) == 1


def test_the_key_of_a_check_holds_what_the_trace_declared(monkeypatch, tmp_path):
    monkeypatch.delenv("FLYDSL_REGION_REPORT", raising=False)
    entry = {
        "id": 1,
        "name": "body",
        "base": "body",
        "mode": "auto",
        "file": str(tmp_path / "kernel.py"),
    }

    def key(symbol="k", **changed):
        kernel = {"mode": "auto", "regions": [dict(entry)]}
        for name, value in changed.items():
            (kernel if name in kernel else kernel["regions"][0])[name] = value
        return jit_function._region_check_key({symbol: kernel})

    same = key()
    assert key() == same
    changes = dict(symbol="other", mode="manual", name="other", file=str(tmp_path / "other.py"), id=2)
    for name, value in changes.items():
        assert key(**{name: value}) != same, name
    # The directory that keeps the reports.
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    kept = key()
    assert kept != same
    # The warning filters: they decide whether a RegionWarning of the check is an error. One that no
    # run of the tests has yet, whatever its -W says.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="a text of this test", category=flydsl.RegionWarning)
        assert key() != kept
    assert key() == kept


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


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("written", ["twice", "unused"])
def test_a_load_the_front_end_merges_or_deletes_is_reported(monkeypatch, tmp_path, written, arch):
    """The front end merges identical loads and deletes unused ones before LLVM tags anything: counted instead."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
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
    assert region["status"] == "ok" and _asm(region).count(_ISA[arch]["load32"]) == 1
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
@pytest.mark.parametrize("arch", _ARCHS)
def test_the_same_store_in_both_arms_of_a_branch_is_reported_with_its_cause(monkeypatch, tmp_path, kind, build, arch):
    """The front end merges two accesses into one or deletes one: the message names the causes and their cures."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    message = f"removed: '{kind}.as1': 2 written in region \"body\", 1 reached code generation"
    with pytest.raises(flydsl.RegionError, match=re.escape(message)) as failed:
        build()
    text = str(failed.value)
    assert "merged two into one" in text and "fix: write a merged access once" in text
    assert "use the value of a deleted one" in text


@pytest.mark.parametrize("arch", _ARCHS)
def test_arms_that_store_different_computed_values_stay_two_stores(monkeypatch, tmp_path, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    # Arms that store different values stay two stores, one in each arm, and nothing is reported.
    report = _only_report(_compile_stores_in_two_arms(same_value=False))
    parts = _parts(report, "body")
    assert report["status"] == "ok"
    assert [_asm(parts[arm]).count(_ISA[arch]["store32"]) for arm in ("0.then.0", "0.else.0")] == [1, 1]


@_GFX942_ONLY
def test_the_waves_per_simd_of_the_kernel_are_in_the_report(compile_region):
    """The register count of the whole kernel decides how many waves a SIMD holds."""

    def occupancy(first_register):
        compiled = compile_region(region={"mode": "manual"}, variant="busy_outside", plan={"outside": first_register})
        occupancy = _only_report(compiled)["occupancy"]
        return occupancy["vgprs"], occupancy["agprs"], occupancy["waves_per_simd"]

    # A fragment outside the region in v56-v59: 60 registers, eight waves on a SIMD of gfx942.
    assert occupancy(56) == (60, 0, 8)
    # Four registers more, 64: still eight waves. 68 registers: seven.
    assert occupancy(60) == (64, 0, 8)
    assert occupancy(64) == (68, 0, 7)


@pytest.mark.parametrize("arch", _ARCHS)
def test_the_lds_of_a_launch_limits_its_waves_per_simd(monkeypatch, tmp_path, arch):
    """Two work-group sizes of one kernel: other waves per SIMD, the same waves by its registers."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    @flyc.kernel
    def lds_user(A: fx.Pointer, C: fx.Pointer):
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, 4096]).peek()
        tid = fx.thread_idx.x
        lds[tid] = A[tid + 128]
        C[tid + 128] = lds[tid]
        with fx.region("pair", mode="manual"):
            p = A[tid]
            q = A[tid + 64]
            C[tid] = p
            C[tid + 64] = q

    def occupancy(block):
        @flyc.jit
        def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
            lds_user(A, C).launch(grid=(1, 1, 1), block=(block, 1, 1), stream=stream)

        buf = torch.zeros(256, dtype=torch.int32)
        ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
        return _only_report(flyc.compile(launch, ptr, ptr, compile_only=True))["occupancy"]

    one, other = occupancy(64), occupancy(256)
    assert one["waves_per_simd"] != other["waves_per_simd"], "the launches must differ, or this shows nothing"
    assert one["waves_by_registers"] == other["waves_by_registers"]


def test_the_lds_size_of_a_specialisation_limits_its_waves_per_simd(monkeypatch, tmp_path):
    """Two specialisations of one jitted function, the LDS size a compile-time argument."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    @flyc.kernel
    def sized(A: fx.Pointer, C: fx.Pointer, words: fx.Constexpr[int]):
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, words]).peek()
        tid = fx.thread_idx.x
        lds[tid] = A[tid + 128]
        C[tid + 128] = lds[tid]
        with fx.region("pair", mode="manual"):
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

    one, other = occupancy(1024), occupancy(8192)
    assert one["waves_per_simd"] != other["waves_per_simd"], "the two must differ, or this shows nothing"
    assert one["waves_by_registers"] == other["waves_by_registers"]
    assert occupancy(1024) == one  # the hit in memory of the first one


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


def test_the_queries_of_the_traced_code_are_reached_from_fx_region():
    assert fx.region.current_mode is region_mod.current_mode
    assert fx.region.drop_hints_in_manual is region_mod.drop_hints_in_manual
    from flydsl.expr.region import current_mode, drop_hints_in_manual

    assert (current_mode, drop_hints_in_manual) == (fx.region.current_mode, fx.region.drop_hints_in_manual)


def _compile_class_level_queries(seen, hint):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("r", mode="manual"):
            seen["mode"] = fx.region.current_mode()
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


@pytest.mark.parametrize("arch", _ARCHS)
def test_the_class_level_queries_work_inside_a_kernel(monkeypatch, tmp_path, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    def dropped():
        with fx.region.drop_hints_in_manual():
            fx.rocdl.sched_dsrd(1)

    seen = {}
    _compile_class_level_queries(seen, dropped)
    assert seen == {"mode": "manual"}
    with pytest.raises(ValueError, match="is a scheduling hint"):
        _compile_class_level_queries({}, lambda: fx.rocdl.sched_dsrd(1))


def test_the_region_errors_are_exported_from_flydsl():
    assert {"RegionError", "RegionWarning"} <= set(flydsl.__all__)
    namespace = {}
    exec("from flydsl import *", namespace)
    assert namespace["RegionError"] is flydsl.RegionError and namespace["RegionWarning"] is flydsl.RegionWarning
