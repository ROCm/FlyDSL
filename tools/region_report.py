#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Print region reports as tables, and compare them with a region lock.

A compile keeps its region report when FLYDSL_REGION_REPORT names a directory:

    FLYDSL_REGION_REPORT=/tmp/regions python3 my_kernel_test.py
    python3 tools/region_report.py /tmp/regions                  # every report in the directory
    python3 tools/region_report.py /tmp/regions/gemm_kernel_0.gfx942.regions.json --listing --plan
    python3 tools/region_report.py /tmp/regions --lock kernels/gemm/my_kernel.py.regions.lock

Per kernel it prints one row per region part or manual-mode block: mode,
status, instructions, waits and nops as written+added (by the kernel source, by
the compiler), the compiler's copies between unplanned registers, the register
footprint, and how much arithmetic written there was emitted elsewhere. Then,
per part, the order findings, the instructions folded away by kind, the
arithmetic that moved, the registers nobody planned, what the compiler added
against the lock, and the register plan. The placements of the kernel's plan
are summed up in one line; ``--plan`` prints each, ``--listing`` adds the
instructions with their source lines and every removed instruction. With
``--lock`` every region that has a section in the lock file is compared with it.

Exit status is 0 when every region is ok and matches the lock; 1 when a region
has a violation or differs from the lock, or a report or the lock file cannot
be read (a lock of another format); 2 for a usage error only.
"""

import argparse
import json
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
                "region or a placed register, and none when the compile stops before code generation"
            )
            raise rr.RegionError(
                f"cannot read the region report {path}: the folder holds no *.regions.json. fix: {cure}"
            )
        yield from found


#: Keys of a region that a report names otherwise; a report that holds one is written again, not read.
_RETIRED = {"padding": "added_lines", "entry_padding": "entry_added_lines", "padding_changes": "added_changes"}


def _retired_key(report) -> str:
    """The refusal of a report a compile kept that holds a key of a region under a retired name; empty if none."""
    regions = report.get("regions") if isinstance(report, dict) else None
    for region in regions if isinstance(regions, list) else []:
        for key, name in _RETIRED.items():
            # LLVM's own report has "padding", which the front end renames; a report a compile kept has "added".
            if isinstance(region, dict) and key in region and (key != "padding" or "added" in region):
                return (
                    f"region {region.get('name', region.get('id'))!r} has the key {key!r}; a report names it "
                    f"{name!r}. fix: write the report again: compile the kernel with FLYDSL_REGION_REPORT=<folder> "
                    "and give the new file"
                )
    return ""


def _lock_findings(report, sections):
    """Lines comparing the report's regions with the lock sections; second value is True on a difference.

    A report kept by a compile names the section of every locked region
    (``lock_key``). For another report the section is found by kernel, region
    and arch, whatever the specialisation, when there is exactly one.
    """
    lines, differs = [], False
    for rid, parts in rr.region_parts(report).items():
        first = parts[0]
        key = first.get("lock_key")
        if key is None:
            base = rr.lock_key(report, first)
            found = [k for k in sections if k == base or k.startswith(base + "#")]
            if len(found) != 1:
                lines.append(f"[{base}] " + ("not locked" if not found else "locked for: " + ", ".join(found)))
                continue
            key = found[0]
        if key not in sections:
            lines.append(
                f"[{key}] not in the lock file. fix: give --lock the lock of the kernel this report is of, or write "
                "the entry with a build under FLYDSL_REGION_LOCK=update."
            )
            continue
        changes = rr.diff_section(sections[key], rr.section_lines(report, rid))
        if changes:
            differs = True
            lines.append(f"[{key}] differs from the lock:")
            lines.extend(f"  {c}" for c in changes)
        else:
            lines.append(f"[{key}] matches the lock")
    return lines, differs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reports", nargs="+", help="report files, or directories holding *.regions.json")
    ap.add_argument("--listing", action="store_true", help="also print each part's instructions")
    ap.add_argument("--plan", action="store_true", help="also print every placement of the kernel's register plan")
    ap.add_argument(
        "--lock",
        help="the lock file to compare the regions with: <source file>.regions.lock, beside the file that holds the "
        "with fx.region(...)",
    )
    args = ap.parse_args(argv)

    # read_lock takes a missing file for an empty lock: given here, that would report every region "not in the lock".
    if args.lock and not Path(args.lock).is_file():
        print(
            f"region_report: --lock {args.lock}: no such file. fix: give the <source file>.regions.lock beside the "
            "kernel's source",
            file=sys.stderr,
        )
        return 1
    try:
        sections = rr.read_lock(args.lock) if args.lock else None
    except rr.RegionError as exc:
        print(f"region_report: {exc}", file=sys.stderr)
        return 1
    try:
        return _print(args, sections)
    except rr.RegionError as exc:
        print(f"region_report: {exc}", file=sys.stderr)
        return 1


def _print(args, sections) -> int:
    failed = False
    paths = list(_reports(args.reports))
    for path in paths:
        try:
            refused = _retired_key(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            refused = ""  # rr.load_report says why it cannot be read
        if refused:
            print(f"region_report: {path}: {refused}", file=sys.stderr)
            return 2
    for n, path in enumerate(paths):
        report = rr.load_report(path)
        if any("added" not in region for region in report["regions"]):
            rr.name_report(report)  # a report LLVM wrote, not one a compile kept
        print(("\n" if n else "") + f"== {path}")
        print(rr.format_report(report, listing=args.listing, plan=args.plan), end="")
        failed |= report.get("status", "ok") != "ok" or any(r["status"] != "ok" for r in report["regions"])
        if sections is not None:
            lines, differs = _lock_findings(report, sections)
            failed |= differs
            print("\n" + "\n".join([f"lock {args.lock}", *lines]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
