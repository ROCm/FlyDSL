#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Per SIMD: how busy is the vector ALU, and what are the SIMD's waves doing while it is idle?

    valustat.py <ui_output_agent_*_dispatch_N> [--trim 0.1]

For every traced SIMD (shader engine, simd) the per-wave instruction records [time, kind, stall, duration, line]
are laid on a time axis (one cell per trace unit): an instruction executes in [time + stall, time + duration) and
is stalled in [time, time + stall). Printed, averaged over the SIMDs and over the middle of the dispatch
(--trim cuts that share at both ends):

  - the share of time at least one VALU instruction executes ("VALU busy"), and the mean number executing;
  - the mean number of waves in each state, overall and while no VALU instruction executes.
"""

import json
import os
import re
import sys

import numpy as np


def kind(asm):
    m = asm.split()[0]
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
    if m.startswith("ds_"):
        return "lds"
    if m.startswith("s_load"):
        return "s_load"
    if m == "s_nop":
        return "nop"
    if m == "s_endpgm":
        return "endpgm"
    if m.startswith("v_exp") or m.startswith("v_rcp") or m.startswith("v_rsq") or m.startswith("v_sqrt"):
        return "valu trans"
    if m.startswith("v_"):
        return "valu"
    return "salu"


STATES = (
    "valu exec",
    "trans exec",
    "valu stalled",
    "trans stalled",
    "barrier",
    "wait vm",
    "wait lgkm",
    "buffer_load",
    "buffer_store",
    "endpgm",
    "nop",
    "other",
    "between instructions",
    "slot empty",
)


def main():
    if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
        print("usage: valustat.py <ui_output_agent_*_dispatch_N> [--trim 0.1]")
        print("Per SIMD: how busy the vector ALU is, and what the SIMD's waves do while it is idle.")
        sys.exit(0)
    path = sys.argv[1]
    trim = float(sys.argv[sys.argv.index("--trim") + 1]) if "--trim" in sys.argv else 0.1
    code = json.load(open(os.path.join(path, "code.json")))["code"]
    asm = {r[2]: " ".join(str(r[0]).split()) for r in code if isinstance(r[2], int)}
    kind_of = {line: kind(a) for line, a in asm.items()}
    simds = {}
    for f in sorted(os.listdir(path)):
        m = re.match(r"se(\d+)_sm(\d+)_sl(\d+)_wv(\d+)\.json", f)
        if m:
            simds.setdefault((int(m.group(1)), int(m.group(2))), []).append(f)
    total = {s: [] for s in STATES}
    idle_tot = {s: [] for s in STATES}
    busy_share, conc, trans_busy, slots = [], [], [], []
    pipe_busy, two_share, cycles_per_wave = [], [], []
    gaps_all = []
    for key, files in sorted(simds.items()):
        waves = [json.load(open(os.path.join(path, f)))["wave"] for f in files]
        waves = [w for w in waves if w["instructions"]]
        t0 = min(w["begin"] for w in waves)
        t1 = max(w["end"] for w in waves)
        n = t1 - t0 + 1
        diff = {s: np.zeros(n + 1, dtype=np.int32) for s in STATES}
        alive = np.zeros(n + 1, dtype=np.int32)

        def add(state, a, b):
            b = min(b, t1 + 1)  # the last instruction's time can reach a few units past the wave's end
            if b > a:
                diff[state][a - t0] += 1
                diff[state][b - t0] -= 1

        for w in waves:
            alive[w["begin"] - t0] += 1
            alive[w["end"] - t0] -= 1
            prev_end = w["begin"]
            for t, _c, stall, dur, line in w["instructions"]:
                k = kind_of.get(line, "other")
                add("between instructions", prev_end, t)
                if k in ("valu", "valu trans"):
                    add("valu stalled" if k == "valu" else "trans stalled", t, t + stall)
                    add("valu exec" if k == "valu" else "trans exec", t + stall, t + dur)
                elif k in ("barrier", "wait vm", "wait lgkm", "buffer_load", "buffer_store", "endpgm", "nop"):
                    add(k, t, t + dur)
                elif k == "wait vm+lgkm":
                    add("wait vm", t, t + dur)
                else:
                    add("other", t, t + dur)
                prev_end = t + dur
            add("between instructions", prev_end, w["end"])
        cnt = {s: np.cumsum(diff[s])[:n] for s in STATES}
        alive = np.cumsum(alive)[:n]
        nslots = int(alive.max())
        cnt["slot empty"] = nslots - alive
        lo, hi = int(n * trim), int(n * (1 - trim))
        sl = slice(lo, hi)
        ve = cnt["valu exec"][sl]
        idle = ve == 0
        pipe_busy.append(((ve > 0) | (cnt["trans exec"][sl] > 0)).mean())
        two_share.append((ve > 1).mean())
        cycles_per_wave.append((t1 - t0) / len(waves))
        busy_share.append(1.0 - idle.mean())
        conc.append(ve.mean())
        trans_busy.append((cnt["trans exec"][sl] > 0).mean())
        slots.append(nslots)
        for s in STATES:
            total[s].append(cnt[s][sl].mean())
            idle_tot[s].append(cnt[s][sl][idle].mean() if idle.any() else 0.0)
        # lengths of the idle stretches of the VALU
        edges = np.diff(np.concatenate(([0], idle.astype(np.int8), [0])))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        gaps_all.append(ends - starts)
    gaps = np.concatenate(gaps_all)
    print(f"{os.path.basename(path)}: {len(simds)} SIMDs, wave slots per SIMD {sorted(set(slots))}, trim {trim}")
    print(
        f"VALU busy (at least one non-trans VALU executes): mean {100 * np.mean(busy_share):.1f} %"
        f"  min {100 * min(busy_share):.1f}  max {100 * max(busy_share):.1f};"
        f" mean number executing {np.mean(conc):.3f}; trans unit busy {100 * np.mean(trans_busy):.1f} %"
    )
    print(
        f"VALU pipeline busy (a VALU or a trans instruction executes): mean {100 * np.mean(pipe_busy):.2f} %"
        f"  min {100 * min(pipe_busy):.2f}  max {100 * max(pipe_busy):.2f};"
        f" two VALU instructions execute at once {100 * np.mean(two_share):.1f} % of the time"
    )
    print(f"SIMD time per wave (span of the SIMD / its waves): {np.mean(cycles_per_wave):.0f} units")
    tot_idle = gaps.sum()
    print("idle stretches of the VALU: count per SIMD %.0f, share of idle time by length:" % (len(gaps) / len(simds)))
    for a, b in ((1, 4), (5, 8), (9, 16), (17, 64), (65, 256), (257, 10**9)):
        sel = gaps[(gaps >= a) & (gaps <= b)]
        print(
            f"   {a:>4}..{b if b < 10**9 else 'inf':<5} {len(sel) / len(simds):>8.0f} stretches  {100 * sel.sum() / max(tot_idle, 1):>5.1f} % of idle time"
        )
    print(f"\n{'waves per SIMD in state':<26}{'overall':>9}{'while VALU idle':>17}")
    for s in STATES:
        print(f"{s:<26}{np.mean(total[s]):>9.3f}{np.mean(idle_tot[s]):>17.3f}")


if __name__ == "__main__":
    main()
