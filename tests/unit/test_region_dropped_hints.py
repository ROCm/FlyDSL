# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``regions[].dropped_hints``: the scheduling hints a manual region dropped, in the report and its text."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr

torch = pytest.importorskip("torch")

TEXT = "hints dropped in manual code: 112 (sched_group_barrier 104, sched_barrier 8)"
#: What a test compiles for when its subject is not specific to one architecture: wave64 CDNA and wave32 gfx1250.
_ARCHS = ["gfx942", "gfx1250"]


def _compile(tmp_path, monkeypatch, hints, arch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("hot", mode="manual"):
            # A helper shared with auto code: its hints are dropped here, and counted.
            with fx.region.drop_hints_in_manual():
                hints()
            y = A[tid] + tid
        with fx.region("cold", mode="manual"):
            z = y + 1
        C[tid] = z

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    (report,) = flyc.compile(launch, ptr, ptr, compile_only=True).region_reports().values()
    return report


@pytest.mark.parametrize("arch", _ARCHS)
def test_the_hints_a_manual_region_dropped_are_counted_by_the_op_they_stand_for(tmp_path, monkeypatch, arch):
    def hints():
        fx.rocdl.sched_mfma(1)
        fx.rocdl.sched_dsrd(1)
        fx.rocdl.sched_group_barrier(fx.rocdl.mask_mfma, 1, 0)
        fx.rocdl.sched_barrier(fx.rocdl.mask_dsrd)

    report = _compile(tmp_path, monkeypatch, hints, arch)
    by_name = {region["name"]: region for region in report["regions"]}
    assert by_name["hot"]["dropped_hints"] == {"sched_group_barrier": 3, "sched_barrier": 1}
    # A region that dropped nothing has no key and no line.
    assert "dropped_hints" not in by_name["cold"]
    text = rr.format_report(report)
    assert "hints dropped in manual code: 4 (sched_group_barrier 3, sched_barrier 1)" in text
    assert text.count("hints dropped in manual code") == 1


@pytest.mark.parametrize("arch", _ARCHS)
def test_a_region_that_drops_no_hint_has_no_key(tmp_path, monkeypatch, arch):
    report = _compile(tmp_path, monkeypatch, lambda: None, arch)
    assert all("dropped_hints" not in region for region in report["regions"])
    assert "hints dropped" not in rr.format_report(report)


def _two_hints():
    fx.rocdl.sched_group_barrier(fx.rocdl.mask_mfma, 1, 0)
    fx.rocdl.sched_barrier(fx.rocdl.mask_dsrd)


def _launch(state):
    """A jitted launch whose manual region calls ``state["hints"]`` when it is traced."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with fx.region("hot", mode="manual"):
            with fx.region.drop_hints_in_manual():
                state["hints"]()
            y = A[tid] + tid
        C[tid] = y

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _hot_hints(launch):
    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    (report,) = flyc.compile(launch, ptr, ptr, compile_only=True).region_reports().values()
    (hot,) = [region for region in report["regions"] if region["name"] == "hot"]
    return hot.get("dropped_hints")


@pytest.mark.parametrize("arch", _ARCHS)
@pytest.mark.parametrize("where", ["memory", "disk"])
@pytest.mark.parametrize("first, then", [(_two_hints, lambda: None), (lambda: None, _two_hints)])
def test_a_cache_hit_counts_the_hints_of_its_own_trace(tmp_path, monkeypatch, where, first, then, arch):
    # A dropped hint leaves nothing in the IR: with and without it the compile is the same, and the second is a hit.
    from flydsl.compiler import jit_function

    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for name in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(name, raising=False)
    compiles = []
    lower = jit_function.MlirCompiler.compile
    monkeypatch.setattr(
        jit_function.MlirCompiler, "compile", classmethod(lambda cls, *a, **k: compiles.append(1) or lower(*a, **k))
    )
    counts = {_two_hints: {"sched_group_barrier": 1, "sched_barrier": 1}}
    state = {"hints": first}
    launch = _launch(state)
    assert _hot_hints(launch) == counts.get(first)
    state["hints"] = then
    # The memory of the same jitted function, or a new one that finds the artifact on disk.
    assert _hot_hints(launch if where == "memory" else _launch(state)) == counts.get(then)
    assert len(compiles) == 1


def test_the_text_orders_the_ops_by_count_and_sums_them():
    assert rr._dropped_hints_text({"sched_barrier": 8, "sched_group_barrier": 104}) == TEXT


def test_the_count_of_a_region_of_several_parts_is_on_its_first_part():
    from test_region_report import _branch_report

    infos = {
        3: rr.RegionInfo("epi", dropped_hints={"sched_group_barrier": 104, "sched_barrier": 8}),
        4: rr.RegionInfo("sum"),
    }
    report = rr.name_report(_branch_report(), infos)
    marked = [(e["id"], e["part"]) for e in report["regions"] if "dropped_hints" in e]
    assert marked == [(3, "0")]
    text = rr.format_report(report)
    assert text.count(TEXT) == 1
