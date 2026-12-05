#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Cycle accounting of a kernel WITHOUT a hot loop (a K pipeline unrolled at trace time) from a rocprofv3
thread-trace dispatch directory. loopstat.py needs a back edge; this cuts the kernel at its barriers.

    barrierstat.py <ui_output_agent_*_dispatch_N> [--tiles] [--list A:B] [--fold P]

code.json rows: [asm, _, pc_index, source, _, pc_addr, exec_count, total_cycles, stall_cycles, issue_cycles].

The kernel is cut at its s_barrier instructions into segments. Output:
  * per wave: cycles of the whole kernel, split into "pipeline" (first MFMA .. last MFMA) and the rest,
    and by kind of instruction;
  * --tiles: cycles per segment (barrier to barrier), per wave;
  * --list A:B: every non-MFMA instruction of segments A..B with its average cycles and stall, and every MFMA
    that takes more than twice the median MFMA time ("position" = MFMAs of the segment in front of it);
  * --fold P: the steady-state segments folded with period P (2 for a ping-pong pipeline): for each
    position in the folded segment the average over the segments, non-MFMA instructions only.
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
    if m.startswith("buffer_store"):
        return "buffer_store"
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
        if not isinstance(r[2], int) or str(r[0]).startswith(";"):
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


def table(rows, waves, title):
    tot = sum(r["total"] for r in rows) / waves
    print(f"{title}: {len(rows)} instructions, {tot:.0f} cycles per wave")
    by = {}
    for r in rows:
        d = by.setdefault(kind(r["asm"]), [0, 0, 0])
        d[0] += 1
        d[1] += r["total"] / waves
        d[2] += r["stall"] / waves
    print(f"  {'kind':<14}{'count':>6}{'total':>10}{'stall':>10}{'total/inst':>12}{'% of span':>10}")
    for k, d in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"  {k:<14}{d[0]:>6}{d[1]:>10.1f}{d[2]:>10.1f}{d[1] / d[0]:>12.2f}{100 * d[1] / tot:>10.1f}")
    return tot


def main():
    if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
        print("usage: barrierstat.py <ui_output_agent_*_dispatch_N> [--tiles] [--list A:B] [--fold P]")
        print("Cycle accounting of a kernel without a hot loop, cut at its barriers (rocprofv3 thread trace).")
        sys.exit(0)
    path = sys.argv[1]
    rows = load(path)
    waves_files = len([f for f in os.listdir(path) if re.match(r"se\d+_sm\d+_sl\d+_wv\d+\.json", f)])
    mf = [i for i, r in enumerate(rows) if kind(r["asm"]) == "mfma"]
    # executions of the pipeline = the hit count of its MFMAs (waves that took the early exit never get there)
    waves = max(rows[i]["n"] for i in mf)
    print(
        f"{os.path.basename(path)}: wave files {waves_files}, waves that ran the pipeline {waves},"
        f" instructions {len(rows)}, MFMAs {len(mf)}"
    )
    hits = sorted({rows[i]["n"] for i in mf})
    if len(hits) > 1:
        print(f"  NOTE: MFMA hit counts differ ({hits[0]}..{hits[-1]}): waves cut off by the end of the capture")
    whole = table(rows, waves, "whole kernel")
    first, last = mf[0], mf[-1]
    pipe = table(rows[first : last + 1], waves, "pipeline (first MFMA .. last MFMA)")
    print(f"  pipeline share of the kernel: {100 * pipe / whole:.1f} %")
    times = sorted(rows[i]["total"] / max(rows[i]["n"], 1) for i in mf)
    slow = 2 * times[len(times) // 2]  # an MFMA is listed when it takes more than twice the median MFMA time
    table(rows[:first], waves, "prologue (before the first MFMA)")
    table(rows[last + 1 :], waves, "epilogue (behind the last MFMA)")

    # segments: cut in front of each s_barrier
    cuts = [i for i, r in enumerate(rows) if kind(r["asm"]) == "barrier"]
    segs = [(a, b) for a, b in zip(cuts, cuts[1:] + [len(rows)])]
    if "--tiles" in sys.argv:
        print(
            "segments (barrier .. next barrier): index, instructions, MFMAs, cycles per wave, of which MFMA,"
            " barrier, waits, ds_read, ds_write, buffer_load, other"
        )
        for n, (a, b) in enumerate(segs):
            s = rows[a:b]
            k = {}
            for r in s:
                k[kind(r["asm"]).split()[0]] = k.get(kind(r["asm"]).split()[0], 0) + r["total"] / waves
            nm = sum(1 for r in s if kind(r["asm"]) == "mfma")
            print(
                f"  {n:>3} {len(s):>5} {nm:>4} {sum(r['total'] for r in s) / waves:>8.0f}"
                f" {k.get('mfma', 0):>8.0f} {k.get('barrier', 0):>7.0f} {k.get('wait', 0):>7.0f}"
                f" {k.get('ds_read', 0):>7.0f} {k.get('ds_write', 0):>7.0f} {k.get('buffer_load', 0):>7.0f}"
                f" {k.get('other', 0) + k.get('nop', 0) + k.get('buffer_store', 0):>7.0f}"
            )
    if "--list" in sys.argv:
        a, b = (int(v) for v in sys.argv[sys.argv.index("--list") + 1].split(":"))
        for n in range(a, b + 1):
            sa, sb = segs[n]
            print(f"segment {n}: position (MFMAs of the segment in front), kind, cycles, stall, hits")
            m = 0
            for r in rows[sa:sb]:
                k = kind(r["asm"])
                t, s = r["total"] / max(r["n"], 1), r["stall"] / max(r["n"], 1)
                if k == "mfma":
                    m += 1
                    if t <= slow:
                        continue
                print(f"  {m:>4} {k:<13}{t:>8.1f}{s:>8.1f} {r['n']:>5}  {r['asm'][:60]}")
    if "--fold" in sys.argv:
        p = int(sys.argv[sys.argv.index("--fold") + 1])
        full = [s for s in segs if sum(1 for r in rows[s[0] : s[1]] if kind(r["asm"]) == "mfma") >= 60]
        full = full[2:-2]  # steady state: drop the first and last two full segments
        for ph in range(p):
            group = full[ph::p]
            shapes = {}
            for a, b in group:
                shapes.setdefault(tuple(kind(r["asm"]) for r in rows[a:b]), []).append((a, b))
            print(
                f"fold phase {ph}: {len(group)} segments, {len(shapes)} different instruction-kind sequences;"
                f" the most frequent one ({max(len(v) for v in shapes.values())} segments) is listed"
            )
            group = max(shapes.values(), key=len)
            a0, b0 = group[0]
            m = 0
            tot = [0.0] * (b0 - a0)
            st = [0.0] * (b0 - a0)
            for a, b in group:
                for j, r in enumerate(rows[a:b]):
                    tot[j] += r["total"] / max(r["n"], 1) / len(group)
                    st[j] += r["stall"] / max(r["n"], 1) / len(group)
            seg_total = sum(tot)
            mf_total = sum(t for t, r in zip(tot, rows[a0:b0]) if kind(r["asm"]) == "mfma")
            n_mf = sum(1 for r in rows[a0:b0] if kind(r["asm"]) == "mfma")
            print(
                f"  cycles per segment per wave {seg_total:.0f}; MFMAs {n_mf}: {mf_total:.0f}"
                f" ({mf_total / n_mf:.1f} each); everything else {seg_total - mf_total:.0f}"
            )
            for j, r in enumerate(rows[a0:b0]):
                k = kind(r["asm"])
                if k == "mfma":
                    m += 1
                    if tot[j] <= slow:
                        continue
                print(f"  {m:>4} {k:<13}{tot[j]:>8.1f}{st[j]:>8.1f}  {r['asm'][:60]}")


if __name__ == "__main__":
    main()
