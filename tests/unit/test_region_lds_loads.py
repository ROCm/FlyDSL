# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A load into LDS of a manual region that has no alias scope, in a kernel with two or more LDS variables, warns.

LLVM gives each LDS variable of such a kernel a scope, and the compiler adds the wait for a load into LDS only in
front of a read that may depend on it: a read with a scope is not taken to depend on a load without one.
Compile-only (host tensors are compile placeholders): no device.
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

_HEAD = "a load into LDS written in a manual region has no alias scope"
N = 64


@fx.struct
class _Two:
    a: fx.Array[fx.Int32, N, 16]
    b: fx.Array[fx.Int32, N, 16]


@fx.struct
class _One:
    a: fx.Array[fx.Int32, 2 * N, 16]


@fx.struct
class _Three:
    a: fx.Array[fx.Int32, 2 * N, 16]
    b: fx.Array[fx.Int32, N, 16]
    c: fx.Array[fx.Int32, N, 16]


@pytest.fixture(autouse=True)
def _compile_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)


def _rows(ptr):
    return fx.logical_divide(fx.make_view(ptr, fx.make_layout(N, 1)), fx.make_layout(1, 1))


def _launcher(address="integer", mode="manual", variables=2, region=True, atom=None, storage=None):
    """A wave that loads a dword per lane into LDS by ``fx.copy`` in a region, waits, and reads both halves back.

    ``address``: the LDS address of the load is made from an integer (``"integer"``), is an offset of the
    variable (``"offset"``) or is ``inttoptr`` of the variable's own ``ptrtoint`` (``"round_trip"``).
    ``variables``: the halves are fields ``a`` and ``b`` of ``storage`` (2) or both in ``a`` (1).
    """

    storage = storage or (_Two if variables == 2 else _One)
    make_atom = atom or fx.rocdl.BufferCopyLDS32b
    # Chosen outside the kernel: a Python `if` inside it is traced as a branch of the kernel.
    as_offset = address == "offset"
    address_kind = address

    def _destination(first):
        if as_offset:
            # An offset known only at run time: M0 cannot take a constant written as it is.
            return fx.make_view(fx.add_offset(first, fx.block_idx.x), fx.make_layout(1, 1))
        lds_ptr = fx.PointerType.get(fx.Int32.ir_type, 2, 16)
        address = fx.Int32(fx.ptrtoint(first))
        if address_kind != "round_trip":
            # Something added: LLVM folds a bare round trip back to the variable, which keeps its scope.
            address = address + fx.block_idx.x * 4
        return fx.make_view(fx.inttoptr(lds_ptr, address), fx.make_layout(1, 1))

    def _scope():
        return fx.region("load", mode=mode) if region else contextlib.nullcontext()

    @flyc.kernel
    def kernel(A: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        src = fx.slice(fx.logical_divide(fx.rocdl.make_buffer_tensor(A), fx.make_layout(1, 1)), (None, tid))
        out = fx.logical_divide(fx.rocdl.make_buffer_tensor(C), fx.make_layout(1, 1))
        lds = fx.SharedAllocator().allocate(storage).peek()
        first = lds.a.ptr
        second = lds.b.ptr if variables == 2 else fx.add_offset(lds.a.ptr, N)
        copy_atom = fx.make_copy_atom(make_atom(), 32)
        dst = _destination(first)
        with _scope():
            fx.copy(copy_atom, src, dst, soffset=fx.Int32(0))  # the load into LDS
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
    assert re.search(
        r'region "load" \(test_region_lds_loads\.py:\d+\): '
        + re.escape(
            f"1 load into LDS at {where} has no alias scope (address made from an integer), "
            "in a kernel with 2 LDS variables: an LDS read that has a scope, as LLVM gives each LDS variable, "
            "does not wait for it\nfix: give the load a scope: make its LDS address an offset of its variable "
            "(fx.add_offset on the variable's pointer, not inttoptr)"
        ),
        text,
    ), text
    (report,) = compiled.region_reports().values()
    item = {"src": where, "loads": 1, "lds_variables": 2, "cause": "integer"}
    assert report["regions"][0]["unscoped_lds_loads"] == [item]
    assert re.search(r'region "load" \(test_region_lds_loads\.py:\d+\): 1 load into LDS at ', rr.format_report(report))


def test_an_address_that_is_an_offset_of_its_variable_is_silent(recwarn):
    compiled = _compile(_launcher(address="offset"))
    assert not _found(recwarn)
    (report,) = compiled.region_reports().values()
    assert "unscoped_lds_loads" not in report["regions"][0]


def test_a_kernel_of_one_lds_variable_is_silent(recwarn):
    _compile(_launcher(variables=1))
    assert not _found(recwarn)


def test_an_auto_region_is_silent(recwarn):
    _compile(_launcher(mode="auto"))
    assert not _found(recwarn)


def test_a_load_outside_every_region_is_silent(recwarn):
    _compile(_launcher(region=False))
    assert not _found(recwarn)


def test_an_asynchronous_load_is_silent(monkeypatch, recwarn):
    # The compiler never waits for an asynchronous load into LDS; the author's wait on its mark does.
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    with pytest.warns(rr.RegionWarning, match=_HEAD):
        _compile(_launcher())
    recwarn.clear()
    _compile(_launcher(atom=fx.rocdl.cdna4.BufferLoadAsyncLDS32b))
    assert not _found(recwarn)


def test_an_integer_address_that_is_the_variable_again_is_silent(recwarn):
    _compile(_launcher(address="round_trip"))
    assert not _found(recwarn)


def test_a_variable_the_kernel_never_uses_is_not_counted(recwarn):
    # Every field of a shared struct has its address taken; LLVM gets only the fields the kernel uses.
    _compile(_launcher(variables=1, storage=_Three))
    assert not _found(recwarn)
    with pytest.warns(rr.RegionWarning) as caught:
        compiled = _compile(_launcher(storage=_Three))
    (text,) = _found(caught)
    assert "in a kernel with 2 LDS variables" in text, text
    (report,) = compiled.region_reports().values()
    assert report["regions"][0]["unscoped_lds_loads"][0]["lds_variables"] == 2


def test_a_disk_cache_hit_gives_the_same_warning():
    launch = _launcher()
    texts = []
    for call in range(2):
        if call:
            launch._mem_cache.clear()
        with pytest.warns(rr.RegionWarning) as caught:
            _compile(launch)
        texts.append(_found(caught))
    assert texts[0] and texts[0] == texts[1]


def test_several_loads_on_one_line_are_counted_in_the_plural():
    region = {"id": 1, "name": "r", "mode": "manual"}
    report = {"kernel": "k", "regions": [region]}
    rr._add_lds_loads(report, {"lds_variables": 3, "loads": [(1, 'loc("k.py":7:3)', "integer")] * 4})
    rr._add_lds_loads(report, {"lds_variables": 3, "loads": [(1, 'loc("k.py":9:3)', None)]})
    (item,) = region["unscoped_lds_loads"]
    assert item == {"src": "k.py:7", "loads": 4, "lds_variables": 3, "cause": "integer"}
    line = rr._lds_load_line(region, item)
    assert "4 loads into LDS at k.py:7 have no alias scope" in line and line.endswith("does not wait for them")
