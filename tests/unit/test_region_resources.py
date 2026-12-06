# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A buffer resource without a bound that a machine instruction of a manual region reads warns.

Without a bound the hardware does not drop a load or store past the end of the buffer. Compile-only (the pointers
are compile placeholders): no device.
"""

import contextlib
import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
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

_HEAD = "a buffer resource that a machine instruction of a manual region reads has no bound"
N = 64
BYTES = N * 4


@pytest.fixture(autouse=True)
def _compile_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)


# Each maker, unbounded as by default and with the bound of its buffer.
_MAKERS = {
    "make_buffer_ptr": lambda A, bound: fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A, **bound)),
    "cdna3.make_buffer_rsrc": lambda A, bound: fx.rocdl.cdna3.make_buffer_rsrc(A, **bound),
    "make_buffer_tensor": lambda A, bound: fx.rocdl.get_buffer_rsrc(
        fx.get_iter(fx.rocdl.make_buffer_tensor(fx.make_view(A, fx.make_layout(N, 1)), **bound))
    ),
}


def _compile(maker="make_buffer_ptr", bounded=False, scope=None, stores=1):
    """One store per lane through a resource ``maker`` makes, written as a machine instruction in a region."""
    make = _MAKERS[maker]
    bound = {"num_records_bytes": BYTES} if bounded else {}
    scope = {"mode": "manual", "compiler": "assist"} if scope is None else scope
    # A tuple, not range(): range() in a kernel is a loop of the kernel.
    repeats = (0,) * stores

    def _region():
        return fx.region("store", **scope) if scope else contextlib.nullcontext()

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        rsrc = make(A, bound)
        offset = tid * 4
        with _region():
            for _ in repeats:
                fx.rocdl.mir("BUFFER_STORE_DWORD_OFFEN", tid, offset, rsrc, 0, 0, 0, False, side_effects=True)

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(N, 1, 1), stream=stream)

    buf = torch.zeros(N, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def _line_of(code: str) -> str:
    with open(__file__, encoding="utf-8") as source:
        (number,) = [i for i, text in enumerate(source, 1) if code in text and "_line_of" not in text]
    return f"test_region_resources.py:{number}"


def _found(caught):
    return [str(w.message) for w in caught if _HEAD in str(w.message)]


def _report_of(compiled):
    (report,) = compiled.region_reports().values()
    return report


@pytest.mark.parametrize("compiler", ["assist", "check"])
def test_an_unbounded_resource_read_by_a_machine_instruction_warns_with_the_cure(compiler):
    with pytest.warns(rr.RegionWarning) as caught:
        compiled = _compile(scope={"mode": "manual", "compiler": compiler})
    (text,) = _found(caught)
    store, made = _line_of('"BUFFER_STORE_DWORD_OFFEN", tid'), _line_of('"make_buffer_ptr": lambda')
    assert re.search(
        r'region "store" \(test_region_resources\.py:\d+\): '
        + re.escape(
            f"1 instruction at {store} reads the resource made at {made} with no bound (num_records "
            "0xFFFFFFFF): the hardware does not drop an access past the end of the buffer\nfix: make the resource "
            "with the size of its buffer: num_records_bytes=<bytes> on fx.rocdl.make_buffer_ptr, "
            "fx.rocdl.make_buffer_tensor or fx.rocdl.cdna3.make_buffer_rsrc (cdna4 the same); a bound covers the "
            "resource, not the address arithmetic"
        ),
        text,
    ), text
    report = _report_of(compiled)
    assert report["regions"][0]["unbounded_resources"] == [{"src": store, "made": made, "uses": 1}]
    told = r'region "store" \(test_region_resources\.py:\d+\): ' + re.escape(
        f"1 instruction at {store} reads the resource made at "
    )
    assert re.search(told, rr.format_report(report))


@pytest.mark.parametrize("maker", sorted(_MAKERS))
def test_each_maker_warns_without_a_bound_and_is_silent_with_num_records_bytes(maker, recwarn):
    with pytest.warns(rr.RegionWarning, match="has no bound"):
        _compile(maker)
    recwarn.clear()
    report = _report_of(_compile(maker, bounded=True))
    assert not _found(recwarn)
    assert "unbounded_resources" not in report["regions"][0]


def test_two_stores_of_one_line_are_one_entry(recwarn):
    report = _report_of(_compile(stores=2))
    (text,) = _found(recwarn)
    store = _line_of('"BUFFER_STORE_DWORD_OFFEN", tid')
    assert f"2 instructions at {store} read the resource" in text
    assert report["regions"][0]["unbounded_resources"][0]["uses"] == 2


@pytest.mark.parametrize("scope", [{}, {"mode": "auto"}], ids=["no region", "auto region"])
def test_outside_a_manual_region_it_is_silent(scope, recwarn):
    _compile(scope=scope)
    assert not _found(recwarn)


def test_a_disk_cache_hit_gives_the_same_warning(monkeypatch):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    with pytest.warns(rr.RegionWarning) as first:
        _compile()
    with pytest.warns(rr.RegionWarning) as again:
        _compile()
    assert _found(first) and _found(again) == _found(first)
