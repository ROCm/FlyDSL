# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A message about a region names the line of its ``with`` statement beside its name.

Part numbers come from the compiled blocks and cannot be found in the source; the line of the ``with``
can. No compile, so no device is needed.
"""

from flydsl.compiler import region_report as rr


def test_the_label_names_the_line_of_the_with_between_name_and_part():
    region = {"id": 3, "name": "body", "part": "1.loop.1", "parts": 4, "src": "gemm.py:120"}
    assert rr._label(region) == 'region "body" (gemm.py:120) part 1.loop.1'
    assert rr._label(dict(region, name=None)) == "region #3 (gemm.py:120) part 1.loop.1"
    # A region whose line is not known keeps the name alone.
    assert rr._label({"id": 3, "name": "body"}) == 'region "body"'


def _report_of_one_region():
    return {
        "kernel": "k_0",
        "arch": "gfx942",
        "regions": [{"id": 3, "mode": "manual", "block": "bb.1", "status": "ok"}],
    }


def test_the_report_gets_the_file_name_and_line_from_the_region_info():
    info = rr.RegionInfo("body", kernel_file="/somewhere/kernels/gemm.py", line=120)
    (region,) = rr.name_report(_report_of_one_region(), {3: info})["regions"]
    # The file name alone, as the other lines of a message name a source line.
    assert region["src"] == "gemm.py:120"
