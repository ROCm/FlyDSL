# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The cure a region message names, applied once: the kernel written that way compiles. And the report text of a
compiled kernel. Compile-only, so no device is needed.
"""

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr
from flydsl.experimental import register_allocation as reg
from flydsl.expr.typing import T
from tests.unit.region_support import needs_region_modes

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower, needs_region_modes]


def _compile(kernel):
    """Compiles ``kernel(A, C)`` on one block of 64 threads, without a device."""

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def _carry(traced):
    """A loop whose carried dict gains a key: only a loop run while the kernel is traced can do that."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        view = {"a": C[tid]}
        if fx.const_expr(traced):
            for m in fx.range_constexpr(4):
                view = {"a": view["a"], "b": C[tid + m]}
        else:
            for m in range(4):
                view = {"a": view["a"], "b": C[tid + m]}
        C[tid] = view["a"]

    return kernel


def test_a_traced_loop_that_changes_a_carried_value_names_range_constexpr():
    cure = r"\. fix: to run the loop while the kernel is traced, write `for i in fx\.range_constexpr\(n\):`"
    with pytest.raises(TypeError, match=cure):
        _compile(_carry(False))
    _compile(_carry(True))


def test_placing_a_raw_buffer_resource_names_the_pointer_to_place():
    def kernel(place_pointer):
        @flyc.kernel
        def k(A: fx.Pointer, C: fx.Pointer):
            tid = fx.thread_idx.x
            address = tid * 4
            if fx.const_expr(place_pointer):
                rsrc = fx.rocdl.get_buffer_rsrc(reg.rocdl.SGPR32[8:12](fx.rocdl.make_buffer_ptr(A)))
            else:
                rsrc = reg.rocdl.SGPR32[8:12](fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A)))
            with fx.region("loads", mode="manual"):
                x = fx.Int32(fx.rocdl.raw_ptr_buffer_load(T.i32, rsrc, address, 0, 0))
            C[tid] = x

        return k

    with pytest.raises(ValueError, match=r"integer 8; .*\. fix: place the pointer before taking the resource: "):
        _compile(kernel(False))
    _compile(kernel(True))


def test_a_compiled_kernel_prints_its_region_report():
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        a = A[tid]
        with fx.region("hot", mode="manual"):
            b = a + a
        C[tid] = b

    compiled = _compile(kernel)
    (report,) = compiled.region_reports().values()
    assert compiled.region_report_text() == rr.format_report(report)
    text = compiled.region_report_text(listing=True)
    assert text == rr.format_report(report, listing=True) and re.search(
        r'region "hot" \(test_region_messages\.py:\d+\): listing', text
    )
