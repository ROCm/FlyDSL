#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Print region reports as tables.

A compile keeps its region report when FLYDSL_REGION_REPORT names a directory:

    FLYDSL_REGION_REPORT=/tmp/regions python3 my_kernel_test.py
    python3 tools/region_report.py /tmp/regions                  # every report in the directory
    python3 tools/region_report.py /tmp/regions/gemm_kernel_0.gfx942.regions.json --listing

Per kernel it prints one row per region part or manual-mode block: mode,
status, instructions, waits and nops as written+added (by the kernel source, by
the compiler), the compiler's copies, the register footprint, and how much
arithmetic written there was emitted elsewhere. Then the failed checks and,
per part, the order findings, the count of folded instructions and the
arithmetic that moved.
``--listing`` adds the instructions with their source lines and every removed
instruction.

Exit status is 0 when every region is ok; 1 when a region has a violation, or a
report cannot be read; 2 for a usage error only.
"""

import argparse
import sys
from pathlib import Path

from flydsl.compiler import region_report as rr


def _reports(paths):
    for path in map(Path, paths):
        if not path.is_dir():
            yield path
            continue
        found = sorted(path.glob("*.regions.json"))
        if not found:
            # Printing nothing would read as "no region has a finding".
            below = path / "regions"
            cure = (
                f"pass {below}, which holds them"
                if any(below.glob("*.regions.json"))
                else "pass the folder FLYDSL_REGION_REPORT named for the compile, or one of its *.regions.json files; "
                "if this is that folder, the compile wrote no report: it writes one only for a kernel that has a "
                'region or whose mode is "manual", and none when the compile stops before code generation'
            )
            raise rr.RegionError(
                f"cannot read the region report {path}: the folder holds no *.regions.json. fix: {cure}"
            )
        yield from found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reports", nargs="+", help="report files, or directories holding *.regions.json")
    ap.add_argument("--listing", action="store_true", help="also print each part's instructions")
    args = ap.parse_args(argv)
    try:
        return _print(args)
    except rr.RegionError as exc:
        print(f"region_report: {exc}", file=sys.stderr)
        return 1


def _print(args) -> int:
    failed = False
    paths = list(_reports(args.reports))  # every path is read before the first table is printed
    for n, path in enumerate(paths):
        report = rr.load_report(path)
        if any("added" not in region for region in report["regions"]):
            rr.name_report(report)  # a report LLVM wrote, not one a compile kept
        print(("\n" if n else "") + f"== {path}")
        print(rr.format_report(report, listing=args.listing), end="")
        failed |= report.get("status", "ok") != "ok" or any(r["status"] != "ok" for r in report["regions"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
