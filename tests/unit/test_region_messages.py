# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The report text of a compiled kernel. Compile-only, so no device is needed."""

import re

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import region_report as rr
from tests.unit.region_support import compile_pointers, needs_region_modes

pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower, needs_region_modes]


def test_a_compiled_kernel_prints_its_region_report():
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        a = A[tid]
        with fx.region("hot", mode="manual"):
            b = a + a
        C[tid] = b

    compiled = compile_pointers(kernel)
    (report,) = compiled.region_reports().values()
    assert compiled.region_report_text() == rr.format_report(report)
    text = compiled.region_report_text(listing=True)
    assert text == rr.format_report(report, listing=True) and re.search(
        r'region "hot" \(test_region_messages\.py:\d+\): listing', text
    )
