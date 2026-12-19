# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.region``: a span of a kernel with its own mode, checked after code generation.

Compile-only (host tensors are compile placeholders), so no device is needed.
Every test that depends on the region checker first shows the check failing.
"""

import importlib
import warnings

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import jit_function
from flydsl.experimental import register_allocation as reg
from tests.unit.region_support import compile_alone, compile_pointers, mnemonics, needs_region_modes, only_report

torch = pytest.importorskip("torch")
# ``flydsl.expr.region`` the attribute is the context manager; this is its module.
region_mod = importlib.import_module("flydsl.expr.region")


pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower, needs_region_modes]

_ROWS, _COLS = 16, 64
#: What the kernel below is traced with; a test sets it before compiling.
_CFG = {}


# Plain helpers: Python decides at trace time which variant is traced.
def _sum(rC, rA):
    rC.store(rC.load() + rA.load())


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
            if _CFG.get("variant") == "hint":
                fx.rocdl.sched_mfma(1)

    def loop():
        for _ in range(n):
            if _CFG.get("variant") == "no_region":
                accumulate()
            else:
                in_region()

    rC.fill(0)
    loop()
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

    ``.counter["n"]`` counts real compiles.
    """
    compile_alone(monkeypatch, tmp_path, also=("FLYDSL_DUMP_IR", "COMPILE_ONLY"))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    # The file that declares the region, as a message names it: not this test file.
    monkeypatch.setattr(region_mod, "_user_file", lambda f=region_mod._user_file: (str(tmp_path / "kernel.py"), f()[1]))

    real = jit_function.MlirCompiler.compile.__func__
    counter = {"n": 0}

    def counting(cls, *args, **kwargs):
        counter["n"] += 1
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
    return compile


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


def test_manual_region_is_checked_and_an_auto_region_is_only_named(compile_region):
    auto = compile_region()
    manual = compile_region(region={"mode": "manual"})
    assert compile_region.counter["n"] == 2

    report = only_report(manual)
    assert report["kernel_mode"] == "auto" and report["status"] == "ok" and report["tagged"]
    (body,) = report["regions"]
    assert (body["name"], body["mode"], body["status"], body["order"]["result"]) == ("body", "manual", "ok", "ok")
    # What is written in the region is emitted in it, the loop-invariant load included.
    assert mnemonics(body)[0].startswith("global_load") and "v_pk_add_f32" in mnemonics(body)
    assert report["fenced_loops"]

    auto_report = only_report(auto)
    (auto_body,) = auto_report["regions"]
    assert (auto_body["name"], auto_body["mode"], auto_body["order"]["result"]) == ("body", "auto", "unchecked")
    assert not auto_report["fenced_loops"]
    # A kernel without a region, in the default mode, has no report at all.
    assert compile_region(variant="no_region").region_reports() == {}


def _loop_block(report: dict) -> dict:
    """The block of a manual kernel's report that holds the accumulation."""
    (block,) = [r for r in report["regions"] if "v_pk_add_f32" in mnemonics(r)]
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
    report = only_report(compile_region())
    assert report["status"] == "ok" and report["kernel_mode"] == "manual"
    assert any(m.startswith("global_load") for m in mnemonics(_loop_block(report)))

    # In the default mode the compiler may move it: nothing is reported.
    monkeypatch.delenv("FLYDSL_REGION_MODE")
    assert compile_region(variant="no_region").region_reports() == {}


def test_a_wait_in_a_manual_region_is_in_the_report_with_who_wrote_it(compile_region):
    # The sum uses the load right after it, so the compiler has to wait for the load.
    with warnings.catch_warnings():
        warnings.simplefilter("error", flydsl.RegionWarning)
        # The wait is added and reported, and nothing warns.
        (body,) = only_report(compile_region(region={"mode": "manual"}))["regions"]
        assert body["status"] == "ok" and [p["origin"] for p in body["added_lines"]] == ["compiler"]
        assert body["added"]["waits"] == 1

        # The author writes the wait: it is the author's, the compiler adds none, and nothing warns.
        (body,) = only_report(compile_region(region={"mode": "manual"}, variant="wait_after_load"))["regions"]
    assert [(p["asm"], p["origin"]) for p in body["added_lines"]] == [("s_waitcnt vmcnt(0) lgkmcnt(0)", "author")]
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
    report = only_report(kernel_level)
    assert report["kernel_mode"] == "manual"
    assert {r["mode"] for r in report["regions"]} == {"manual"}
    assert len(list(compile_region.cache.rglob("*.pkl"))) == 3


@pytest.mark.parametrize(
    "region, variant, env, message",
    [
        ({"mode": "manual"}, "nested", None, '"inner" is "auto" inside the "manual" region "body"'),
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


# ──────────────────────────────────────────────────────────────
# Branches, loops and regions inside a region
# ──────────────────────────────────────────────────────────────


def _parts(report: dict, name: str) -> dict:
    """The parts of the region called ``name``, by part name."""
    return {r.get("part", "0"): r for r in report["regions"] if r.get("name") == name}


def test_regions_nest_and_the_inner_one_overrides(compile_region):
    # An auto region inside an auto region; the inner one is reported on its own, with its parent.
    report = only_report(compile_region(variant="nested"))
    (inner,) = _parts(report, "inner").values()
    outer = _parts(report, "body")
    assert inner["parent"] == next(iter(outer.values()))["id"] and inner["mode"] == "auto"
    assert list(outer) == ["0", "0+1"], "the outer region is the stretches before and after the inner one"
    assert [(p["asm"], p["origin"]) for p in inner["added_lines"]] == [("s_waitcnt vmcnt(0) lgkmcnt(0)", "author")]
    # A manual region inside an auto one: the override of one region by name.
    report = only_report(compile_region(variant="nested", hints={"region_mode": "inner=manual"}))
    assert {r["mode"] for r in _parts(report, "inner").values()} == {"manual"}
    assert {r["mode"] for r in _parts(report, "body").values()} == {"auto"}


# ──────────────────────────────────────────────────────────────
# The report is the proof that the checked path ran
# ──────────────────────────────────────────────────────────────


def test_a_cached_artifact_without_reports_is_rebuilt():
    kernels = {"k": {"mode": "auto", "spec": "", "regions": [{"id": 1}]}}
    assert jit_function._accept_cached_region_reports(None, kernels) is False
    assert jit_function._accept_cached_region_reports({"other": {}}, kernels) is False


def test_a_placed_fragment_is_loaded_into_its_registers_in_a_manual_region(compile_region):
    report = only_report(compile_region(region={"mode": "manual"}, plan={"place": 40}))
    assert report["status"] == "ok"
    # The load goes into the placed registers.
    (body,) = report["regions"]
    assert body["listing"][0]["asm"].startswith("global_load_dwordx4 v[40:43]")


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


def _compile_hint_in_manual(hint):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("hot", mode="manual"):
            hint()
            y = A[tid] + tid
        C[tid] = y

    return compile_pointers(kernel)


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

    return compile_pointers(kernel)


def test_the_class_level_queries_work_inside_a_kernel(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    compile_alone(monkeypatch, tmp_path)

    def dropped():
        with fx.region.drop_hints_in_manual():
            fx.rocdl.sched_dsrd(1)

    seen = {}
    _compile_class_level_queries(seen, dropped)
    assert seen == {"mode": "manual"}
    with pytest.raises(ValueError, match="is a scheduling hint"):
        _compile_class_level_queries({}, lambda: fx.rocdl.sched_dsrd(1))
