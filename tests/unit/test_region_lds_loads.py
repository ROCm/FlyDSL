# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A load into LDS of a manual region that has no alias scope, in a kernel with two or more LDS variables, warns.

LLVM gives each LDS variable of such a kernel a scope, and the compiler adds the wait for a load into LDS only in
front of a read that may depend on it: a read with a scope is not taken to depend on a load without one.
Compile-only (host tensors are compile placeholders): no device.
"""

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import region_report as rr
from tests.unit.region_support import compile_alone, needs_region_modes

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower, needs_region_modes]

_HEAD = "a load into LDS written in a manual region has no alias scope"
N = 64


@fx.struct
class _Two:
    a: fx.Array[fx.Int32, N, 16]
    b: fx.Array[fx.Int32, N, 16]


@pytest.fixture(autouse=True)
def _compile_alone(monkeypatch, tmp_path):
    compile_alone(monkeypatch, tmp_path)


def _rows(ptr):
    return fx.logical_divide(fx.make_view(ptr, fx.make_layout(N, 1)), fx.make_layout(1, 1))


def _launcher(address="integer"):
    """A wave that loads a dword per lane into LDS by ``fx.copy`` in a manual region, waits, and reads both LDS
    variables back. ``address``: the LDS address of the load is made from an integer (``"integer"``), is an
    offset of the variable (``"offset"``) or is the integer one written to M0 by ``fx.rocdl.write_m0``
    (``"m0"``).
    """

    # Chosen outside the kernel: a Python `if` inside it is traced as a branch of the kernel.
    as_offset = address == "offset"
    by_m0 = address == "m0"

    def _m0(dst):
        return {"m0": fx.rocdl.write_m0(dst)} if by_m0 else {}

    def _destination(first):
        if as_offset:
            # An offset known only at run time: M0 cannot take a constant written as it is.
            return fx.make_view(fx.add_offset(first, fx.block_idx.x), fx.make_layout(1, 1))
        lds_ptr = fx.PointerType.get(fx.Int32.ir_type, 2, 16)
        # Something added: LLVM folds a bare round trip back to the variable, which keeps its scope.
        address = fx.Int32(fx.ptrtoint(first)) + fx.block_idx.x * 4
        return fx.make_view(fx.inttoptr(lds_ptr, address), fx.make_layout(1, 1))

    @flyc.kernel
    def kernel(A: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        src = fx.slice(fx.logical_divide(fx.rocdl.make_buffer_tensor(A), fx.make_layout(1, 1)), (None, tid))
        out = fx.logical_divide(fx.rocdl.make_buffer_tensor(C), fx.make_layout(1, 1))
        lds = fx.SharedAllocator().allocate(_Two).peek()
        first, second = lds.a.ptr, lds.b.ptr
        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS32b(), 32)
        dst = _destination(first)
        with fx.region("load", mode="manual"):
            fx.copy(copy_atom, src, dst, soffset=fx.Int32(0), **_m0(dst))  # the load into LDS
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        total = fx.slice(_rows(first), (None, tid)).load() + fx.slice(_rows(second), (None, tid)).load()
        fx.slice(out, (None, tid)).store(total)

    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        A = fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout(N, 1)))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout(N, 1)))
        kernel(A, C).launch(grid=(1, 1, 1), block=(N, 1, 1), stream=stream)

    return launch


def _compile(launch):
    a = torch.zeros(N, dtype=torch.int32)
    return flyc.compile(launch, a, torch.zeros_like(a), compile_only=True)


def _line_of(code: str) -> str:
    with open(__file__, encoding="utf-8") as source:
        (number,) = [i for i, text in enumerate(source, 1) if code in text and "_line_of" not in text]
    return f"test_region_lds_loads.py:{number}"


def _found(caught):
    return [str(w.message) for w in caught if _HEAD in str(w.message)]


def test_a_load_by_an_integer_address_in_a_kernel_of_two_variables_warns_with_the_cure():
    with pytest.warns(rr.RegionWarning) as caught:
        compiled = _compile(_launcher())
    (text,) = _found(caught)
    where = _line_of("# the load into LDS")
    assert f"1 load into LDS at {where} has no alias scope (address made from an integer)" in text, text
    assert "\nfix: give the load a scope" in text, text
    (report,) = compiled.region_reports().values()
    item = {"src": where, "loads": 1, "lds_variables": 2, "cause": "integer"}
    assert report["regions"][0]["unscoped_lds_loads"] == [item]
    assert re.search(r'region "load" \(test_region_lds_loads\.py:\d+\): 1 load into LDS at ', rr.format_report(report))


def test_an_address_that_is_an_offset_of_its_variable_is_silent(recwarn):
    compiled = _compile(_launcher(address="offset"))
    assert not _found(recwarn)
    (report,) = compiled.region_reports().values()
    assert "unscoped_lds_loads" not in report["regions"][0]


@pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir_se"), reason="LLVM built without the fly-machine-op extension")
def test_a_load_by_the_address_of_write_m0_is_told_without_a_warning(recwarn):
    # Its author writes the wait (s_waitcnt vmcnt) that a scope would have made the compiler add.
    compiled = _compile(_launcher(address="m0"))
    assert not _found(recwarn)
    (report,) = compiled.region_reports().values()
    assert [item["cause"] for item in report["regions"][0]["unscoped_lds_loads"]] == ["m0"]
    assert (
        "1 load into LDS takes the address of fx.rocdl.write_m0 (fx.copy(m0=)), in a kernel with 2 LDS variables"
        in rr.format_report(report)
    )
