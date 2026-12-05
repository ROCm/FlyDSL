#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Per-iteration cycle accounting of the hot loop from a rocprofv3 thread-trace dispatch directory.

    loopstat.py <ui_output_agent_*_dispatch_N> [--list] [--raw N]

code.json rows: [asm, _, pc_index, source, _, pc_addr, exec_count, total_cycles, stall_cycles, issue_cycles].
The hot loop is the span from the target of the last backward branch that encloses the most MFMAs to that
branch. Numbers are cycles per execution of the loop body per wave (sum over the span / executions).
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
    if m.startswith("buffer_load"):
        return "buffer_load"
    if m.startswith("ds_read"):
        return "ds_read"
    if m.startswith("ds_write"):
        return "ds_write"
    if m == "s_nop":
        return "nop"
    return "other"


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


def hot_loop(rows):
    """(first, last) row indices of the loop with the most MFMAs: last = the backward branch."""
    best = None
    for i, r in enumerate(rows):
        if not r["asm"].startswith("s_cbranch"):
            continue
        # the loop's rows are executed more often than what follows the branch; walk back while the execution
        # count stays the branch's
        j = i
        while j > 0 and rows[j - 1]["n"] == r["n"] and r["n"] > 0:
            j -= 1
        mfma = sum(1 for x in rows[j : i + 1] if x["asm"].startswith("v_mfma"))
        if best is None or mfma > best[2]:
            best = (j, i, mfma)
    return best[0], best[1]


def main():
    if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
        print("usage: loopstat.py <ui_output_agent_*_dispatch_N> [--list] [--raw N]")
        print("Per-iteration cycle accounting of the hot loop from a rocprofv3 thread-trace dispatch directory.")
        sys.exit(0)
    path = sys.argv[1]
    rows = load(path)
    if "--raw" in sys.argv:
        n = int(sys.argv[sys.argv.index("--raw") + 1])
        seen = set()
        for r in rows:
            k = kind(r["asm"])
            if k not in seen and r["n"] > 1000:
                seen.add(k)
                print(k, r)
            if len(seen) >= n:
                break
        return
    first, last = hot_loop(rows)
    body = rows[first : last + 1]
    execs = body[-1]["n"]
    waves = len([f for f in os.listdir(path) if re.match(r"se\d+_sm\d+_sl\d+_wv\d+\.json", f)])
    tot = sum(r["total"] for r in body) / execs
    print(
        f"{os.path.basename(path)}: waves {waves}, loop rows {len(body)}, executions of the body {execs}"
        f" ({execs / max(waves, 1):.1f} per wave)"
    )
    print(
        f"cycles per iteration per wave: {tot:.0f}   (kernel total {sum(r['total'] for r in rows) / 1e6:.2f}M,"
        f" loop share {100 * sum(r['total'] for r in body) / sum(r['total'] for r in rows):.1f} %)"
    )
    by = {}
    for r in body:
        d = by.setdefault(kind(r["asm"]), [0, 0, 0, 0])
        d[0] += 1
        d[1] += r["total"] / execs
        d[2] += r["stall"] / execs
        d[3] += r["issue"] / execs
    print(f"{'kind':<14}{'count':>6}{'total':>9}{'stall':>9}{'issue':>9}{'total/inst':>12}{'% of iter':>10}")
    for k, d in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"{k:<14}{d[0]:>6}{d[1]:>9.1f}{d[2]:>9.1f}{d[3]:>9.1f}{d[1] / d[0]:>12.2f}{100 * d[1] / tot:>10.1f}")
    if "--list" in sys.argv:
        # every instruction that is not an MFMA, and every MFMA clearly slower than the loop's median MFMA
        mfma_times = sorted(r["total"] / max(r["n"], 1) for r in body if kind(r["asm"]) == "mfma")
        slow = 1.25 * mfma_times[len(mfma_times) // 2] if mfma_times else 0.0
        print("position = MFMAs of the body in front of the instruction")
        mf = 0
        for r in body:
            k = kind(r["asm"])
            t, s = r["total"] / max(r["n"], 1), r["stall"] / max(r["n"], 1)
            if k == "mfma":
                mf += 1
                if t <= slow:
                    continue
            print(f"{mf:>4} {k:<13}{t:>7.1f}{s:>7.1f}  {r['asm'][:58]}")


if __name__ == "__main__":
    main()
