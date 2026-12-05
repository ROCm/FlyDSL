#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Write-after-read distance of every load in a listing: how many MFMAs lie between a buffer_load / ds_read
and the last MFMA that read one of the registers it overwrites.

    war_dist.py <hotloop.lst> [segment index ...]

Prints a histogram over the whole pipeline and, for the given segments (barrier to barrier, default 10 and
11), each load with its position (MFMAs of the segment in front) and its distance.
"""

import re
import sys
from collections import Counter

_REG = re.compile(r"v\[(\d+):(\d+)\]|v(\d+)")


def regs(text):
    out = []
    for m in _REG.finditer(text):
        if m.group(1) is not None:
            out.append(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            out.append(range(int(m.group(3)), int(m.group(3)) + 1))
    return out


if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
    print("usage: war_dist.py <hotloop.lst> [segment index ...]")
    print("Write-after-read distance (in MFMAs) of every load in a listing; segments 10 and 11 by default.")
    sys.exit(0)
lines = [ln.strip() for ln in open(sys.argv[1]) if ln.strip() and not ln.startswith(("#", "~"))]
want = [int(x) for x in sys.argv[2:]] or [10, 11]
last_read = {}  # vgpr -> index of the last MFMA that read it
n_mf = 0
seg, pos = 0, 0
hist = {"buffer_load": Counter(), "ds_read": Counter()}
shown = []
for ln in lines:
    mn = ln.split()[0]
    if mn == "s_barrier":
        seg += 1
        pos = 0
    elif mn.startswith("v_mfma"):
        ops = [o.strip() for o in ln.split(None, 1)[1].split(",")]
        for o in ops[1:]:
            for r in regs(o):
                for v in r:
                    last_read[v] = n_mf
        n_mf += 1
        pos += 1
    elif mn in ("buffer_load_dwordx4", "ds_read_b128"):
        dst = regs(ln.split(None, 1)[1].split(",")[0])[0]
        prev = [last_read[v] for v in dst if v in last_read]
        dist = n_mf - max(prev) - 1 if prev else None
        kind = "buffer_load" if mn.startswith("buffer") else "ds_read"
        b = (
            "never"
            if dist is None
            else ("0" if dist == 0 else "1-3" if dist < 4 else "4-15" if dist < 16 else "16-63" if dist < 64 else "64+")
        )
        hist[kind][b] += 1
        if seg in want:
            shown.append(
                f"  segment {seg} pos {pos:>2} {kind:<11} MFMAs since the last reader of its registers: {dist}   {ln[:60]}"
            )
for kind, h in hist.items():
    print(f"{kind}: " + ", ".join(f"{k}: {h[k]}" for k in ("0", "1-3", "4-15", "16-63", "64+", "never") if h[k]))
print("\n".join(shown))
