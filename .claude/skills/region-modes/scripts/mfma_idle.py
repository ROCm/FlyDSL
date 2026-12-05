#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""MFMA-unit occupancy per SIMD from a rocprofv3 thread-trace dispatch directory.

    mfma_idle.py <ui_output_agent_*_dispatch_N> [--dump SE SM N] [--period P]

Wave files se<e>_sm<s>_sl<slot>_wv<n>.json: wave.instructions rows are [time, kind, stall, total, code index];
code.json rows: [asm, _, index, source, _, pc, executions, total, stall, issue] (meaning as the data show; there
is no documentation of the format here).

Per SIMD (shader engine, SIMD): every MFMA of every wave that ran there, by the time it ends (time + total).
Reports: waves per slot, how many waves are alive on average, the distribution of the distance between
consecutive MFMA ends on the SIMD, and the idle share = 1 - (MFMAs x period) / (last end - first end), where the
period is the most frequent distance (override with --period).
"""

import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict


def load(path):
    code = json.load(open(os.path.join(path, "code.json")))["code"]
    asm = {}
    for r in code:
        if isinstance(r[2], int):
            asm[r[2]] = " ".join(str(r[0]).split())
    simd = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(path, "se*_sm*_sl*_wv*.json"))):
        m = re.match(r"se(\d+)_sm(\d+)_sl(\d+)_wv(\d+)\.json", os.path.basename(f))
        se, sm, sl, wv = (int(x) for x in m.groups())
        w = json.load(open(f))["wave"]
        simd[(se, sm)].append({"slot": sl, "wv": wv, "begin": w["begin"], "end": w["end"], "ins": w["instructions"]})
    return asm, simd


def loop_span(asm):
    """Code indices [first, last] of the hot loop: from the target side of the last backward branch back over the
    MFMA-dense run. Simple rule: the s_cbranch_scc1 with the most MFMAs in the 400 rows before it; the loop
    starts behind the previous s_barrier-free prologue: found as the first index whose row repeats."""
    idx = sorted(asm)
    best = None
    for i in idx:
        if asm[i].startswith("s_cbranch"):
            n = sum(1 for j in range(max(idx[0], i - 400), i) if asm.get(j, "").startswith("v_mfma"))
            if best is None or n > best[1]:
                best = (i, n)
    return best[0]


def main():
    if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
        print("usage: mfma_idle.py <ui_output_agent_*_dispatch_N> [--dump SE SM N] [--period P]")
        print("MFMA-unit occupancy per SIMD from a rocprofv3 thread-trace dispatch directory.")
        sys.exit(0)
    path = sys.argv[1]
    asm, simd = load(path)
    period_arg = int(sys.argv[sys.argv.index("--period") + 1]) if "--period" in sys.argv else None
    if "--dump" in sys.argv:
        k = sys.argv.index("--dump")
        se, sm, n = int(sys.argv[k + 1]), int(sys.argv[k + 2]), int(sys.argv[k + 3])
        w = sorted(simd[(se, sm)], key=lambda x: x["begin"])[1]
        print(f"wave slot {w['slot']} wv {w['wv']} begin {w['begin']} end {w['end']}")
        for r in w["ins"][:n]:
            print(r[0], r[1], f"stall {r[2]:>4} total {r[3]:>4}", asm.get(r[4], "?")[:70])
        return
    branch = loop_span(asm)
    tot_m = tot_span = 0
    periods = []
    for key in sorted(simd):
        waves = simd[key]
        ends = []  # (end time, wave number in list, in loop?)
        t0 = min(w["begin"] for w in waves)
        t1 = max(w["end"] for w in waves)
        alive = sum(w["end"] - w["begin"] for w in waves) / max(t1 - t0, 1)
        slots = Counter(w["slot"] for w in waves)
        for wi, w in enumerate(waves):
            for r in w["ins"]:
                a = asm.get(r[4], "")
                if a.startswith("v_mfma"):
                    ends.append((r[0] + r[3], wi, r[4] <= branch))
        ends.sort()
        d = Counter()
        gaps = []
        for a, b in zip(ends, ends[1:]):
            g = b[0] - a[0]
            d[g] += 1
            gaps.append(g)
        period = period_arg or d.most_common(1)[0][0]
        span = ends[-1][0] - ends[0][0]
        busy = (len(ends) - 1) * period
        idle = 1 - busy / span
        tot_m += len(ends) - 1
        tot_span += span
        long_gap = 5 * period // 2
        big = sum(g - period for g in gaps if g > long_gap)
        mid = sum(g - period for g in gaps if period < g <= long_gap)
        periods.append(period)
        print(
            f"se{key[0]} sm{key[1]}: waves {len(waves)} in slots {dict(sorted(slots.items()))}, alive on average "
            f"{alive:.2f}; MFMAs {len(ends)}, period {period} ({100 * d[period] / len(gaps):.1f} % of the distances), "
            f"idle {100 * idle:.1f} % (distances over {long_gap}: {100 * big / span:.1f} points, shorter: {100 * mid / span:.1f})"
        )
        common = ", ".join(f"{g}:{100 * n / len(gaps):.1f}%" for g, n in d.most_common(8))
        print(f"    distances between MFMA ends: {common}")
    if tot_span:
        p = period_arg or max(set(periods), key=periods.count)
        print(f"all SIMDs: idle {100 * (1 - tot_m * p / tot_span):.1f} % at period {p}")


if __name__ == "__main__":
    main()
