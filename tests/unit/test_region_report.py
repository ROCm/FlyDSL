# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Region report reader.

The LLVM checker that writes the report is not part of these tests: the
report here is synthetic and follows the layout documented in
flydsl/compiler/region_report.py.
"""

import pytest

from flydsl.compiler import region_report as rr

pytestmark = pytest.mark.l0_backend_agnostic


# The accumulators v64-v79 are placed registers; nothing else is.
LISTING = [
    "ds_read_b128 v[30:33], v2",
    "v_mfma_f32_16x16x16_f16 v[64:67], v[30:31], v[40:41], v[64:67]",
    "v_mfma_f32_16x16x16_f16 v[68:71], v[32:33], v[40:41], v[68:71]",
    "ds_read_b128 v[34:37], v2 offset:2048",
    "v_add_u32_e32 v20, s4, v12",
]


def _listing(lines, first=0):
    """Listing records of the instructions ``lines``."""
    return [{"pos": first + i, "k": first + i, "asm": asm, "src": f"gemm.py:{91 + i}"} for i, asm in enumerate(lines)]


def _report(listing=LISTING, padding=((0, "s_waitcnt lgkmcnt(0)"), (2, "s_nop 1"))):
    """A clean report: one manual region, in a kernel whose default mode is auto."""
    return {
        "kernel": "gemm_kernel_0",
        "arch": "gfx942",
        "llvm": "e2ce52c885+fly",
        "kernel_mode": "auto",
        "fenced_loops": ["bb.5"],
        "regions": [
            {
                "id": 3,
                "mode": "manual",
                "block": "bb.5",
                "status": "ok",
                "order": {"result": "ok", "removed": [], "moved_out": [], "reordered": []},
                "instructions": len(listing) + len(padding),
                "waits": sum(1 for _pos, asm in padding if asm.startswith("s_waitcnt")),
                "nops": sum(1 for _pos, asm in padding if asm.startswith("s_nop")),
                "vgpr_footprint": 72,
                "agpr_footprint": 0,
                "listing": _listing(listing),
                "added_lines": [{"after_pos": pos, "asm": asm} for pos, asm in padding],
            }
        ],
    }


# --------------------------------------------------------------------------- #
# Report reader
# --------------------------------------------------------------------------- #


def test_the_report_says_what_moved_and_what_was_added():
    report = _report(listing=[*LISTING[:4], "s_mov_b32 s8, s20", LISTING[4]])
    report["relocated"] = [
        "'s_add_u32 s10, s4, s8' in bb.2 (getelementptr) was written in region 3 and is outside it",
        "'s_lshl_b32 s1, s0, 2' in bb.0 (shl) was written in part 1 of region 9 and is outside it",
    ]
    region = rr.name_report(report, {3: rr.RegionInfo("mma")})["regions"][0]
    assert region["relocated"] == report["relocated"][:1], "arithmetic is counted in the region it was written in"
    assert region["added"] == {"waits": 1, "nops": 1, "copies": 1}
    row = next(line for line in rr.format_report(report).splitlines() if line.startswith('region "mma"  manual'))
    # insts, waits and nops as written+added, copies, footprints, moved, order.
    assert row.split()[4:] == ["ok", "8", "0+1", "0+1", "1", "72", "0", "1", "ok"]
