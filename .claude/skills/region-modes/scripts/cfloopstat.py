#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Cycle accounting of a rocprofv3 thread-trace dispatch directory for a hot loop with control flow.

    cfloopstat.py <ui_output_agent_*_dispatch_N> [--list] [--all]

Written for a loop of several basic blocks (two back edges, conditional arms), where loopstat.py
finds no single span: the loop is every row between the first and the last row whose
execution count is at least `--min-frac` of the most-executed MFMA (the conditional arms inside it have
smaller counts and are kept). Rows outside are "prologue" (before) and "epilogue" (after).

code.json rows: [asm, _, pc_index, source, _, pc_addr, exec_count, total_cycles, stall_cycles, issue_cycles].
"""

import json
import os
import re
import sys


def kind(asm):
    m = asm.split()[0]
    if m.startswith("v_mfma"):
        return "mfma"
    if m.startswith("s_waitcnt"):
        return (
            "wait vm"
            if "vmcnt" in asm and "lgkmcnt" not in asm
            else ("wait vm+lgkm" if "vmcnt" in asm else "wait lgkm")
        )
    if m == "s_barrier":
        return "barrier"
    if m.startswith(("buffer_load", "global_load")):
        return "global_load"
    if m.startswith(("buffer_store", "global_store")):
        return "global_store"
    if m.startswith(("s_buffer_load", "s_load")):
        return "s_load"
    if m.startswith(("ds_read", "ds_bpermute", "ds_swizzle")):
        return "ds_read"
    if m.startswith("ds_write"):
        return "ds_write"
    if m == "s_nop":
        return "nop"
    if m.startswith(("s_cbranch", "s_branch")):
        return "branch"
    if m.startswith("v_exp"):
        return "v_exp"
    if m.startswith("v_"):
        return "valu"
    return "salu"


def load(path):
    rows = json.load(open(os.path.join(path, "code.json")))["code"]
    out = []
    for r in rows:
        if not isinstance(r[2], int):
            continue
        out.append(
            {
                "asm": " ".join(str(r[0]).split()),
                "pc": r[5],
                "n": r[6] or 0,
                "total": r[7] or 0,
                "stall": r[8] or 0,
                "issue": r[9] or 0,
            }
        )
    return out


def loop_span(rows, frac=0.5):
    top = max((r["n"] for r in rows if r["asm"].startswith("v_mfma")), default=0)
    idx = [i for i, r in enumerate(rows) if r["asm"].startswith("v_mfma") and r["n"] >= frac * top]
    first, last = idx[0], idx[-1]
    # widen to the block structure: walk out while rows keep a loop-like execution count
    while first > 0 and rows[first - 1]["n"] >= frac * top:
        first -= 1
    while last + 1 < len(rows) and rows[last + 1]["n"] >= frac * top:
        last += 1
    # a conditional arm laid out behind the last unconditional row, and its branch back
    j = last + 1
    while j < len(rows) and not rows[j]["asm"].startswith("s_branch"):
        j += 1
    if j < len(rows) and j - last <= 6:
        last = j
    return first, last, top


def table(rows, per, title):
    tot = sum(r["total"] for r in rows) / per
    print(f"{title}: {tot:.0f} cycles ({len(rows)} rows)")
    by = {}
    for r in rows:
        d = by.setdefault(kind(r["asm"]), [0, 0.0, 0.0])
        d[0] += 1
        d[1] += r["total"] / per
        d[2] += r["stall"] / per
    print(f"  {'kind':<14}{'rows':>6}{'total':>9}{'stall':>9}{'% of span':>11}")
    for k, d in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"  {k:<14}{d[0]:>6}{d[1]:>9.1f}{d[2]:>9.1f}{100 * d[1] / max(tot, 1e-9):>11.1f}")
    return tot


def main():
    if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
        print("usage: cfloopstat.py <ui_output_agent_*_dispatch_N> [--list] [--all]")
        print("Cycle accounting of a hot loop with control flow from a rocprofv3 thread-trace dispatch directory.")
        sys.exit(0)
    path = sys.argv[1]
    rows = load(path)
    waves = len([f for f in os.listdir(path) if re.match(r"se\d+_sm\d+_sl\d+_wv\d+\.json", f)])
    first, last, top = loop_span(rows)
    body = rows[first : last + 1]
    pro, epi = rows[:first], rows[last + 1 :]
    total = sum(r["total"] for r in rows)
    print(f"{os.path.basename(path)}: waves traced {waves}; rows {len(rows)}; loop rows {first}..{last}")
    print(f"iterations of the loop body (most-executed MFMA count): {top}  = {top / max(waves, 1):.2f} per traced wave")
    print(
        f"kernel total {total / 1e6:.3f}M cycles = {total / max(waves, 1):.0f} per wave;"
        f" loop {100 * sum(r['total'] for r in body) / total:.1f} %, prologue"
        f" {100 * sum(r['total'] for r in pro) / total:.1f} %, epilogue {100 * sum(r['total'] for r in epi) / total:.1f} %"
    )
    it_total = table(body, top, "loop, cycles per iteration per wave")
    table(pro, max(waves, 1), "prologue, cycles per wave")
    table(epi, max(waves, 1), "epilogue, cycles per wave")
    if "--list" in sys.argv or "--all" in sys.argv:
        print("loop rows: index, executions/iteration, avg cycles, avg stall, cycles per iteration, asm")
        mf = 0
        for i, r in enumerate(body):
            k = kind(r["asm"])
            t, s = r["total"] / max(r["n"], 1), r["stall"] / max(r["n"], 1)
            per_it = r["total"] / top
            if k == "mfma":
                mf += 1
            if "--all" in sys.argv or per_it >= it_total / 500 or k not in ("mfma", "valu", "salu", "v_exp", "nop"):
                print(
                    f"{first + i:>5} m{mf:<3}{r['n'] / top:>5.2f}{t:>8.1f}{s:>8.1f}{per_it:>8.1f}  {k:<12} {r['asm'][:70]}"
                )


if __name__ == "__main__":
    main()
