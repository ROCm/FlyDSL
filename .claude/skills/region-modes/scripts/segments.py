#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Did an instruction cross a barrier? Compare two listings segment by segment.

    segments.py EXPECTED.lst GOT.lst [--kinds 'v_mfma|ds_read|buffer_load']

A segment is the code between two s_barrier instructions. Both listings must have the same
number of segments, and each segment must hold the same number of instructions of every kind
(by default MFMAs, LDS reads and buffer loads). The order inside a segment is not looked at.
Exit status: 0 the same, 1 different (the first differing segments are printed).
"""

import re
import sys
from collections import Counter

if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
    print("usage: segments.py EXPECTED.lst GOT.lst [--kinds 'v_mfma|ds_read|buffer_load']")
    print("Compares two listings barrier to barrier by the count of each kind; exit 1 when a segment differs.")
    sys.exit(0)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
kinds = sys.argv[sys.argv.index("--kinds") + 1] if "--kinds" in sys.argv else "v_mfma|ds_read|buffer_load"
if "--kinds" in sys.argv:
    args.remove(kinds)


def segments(path):
    out = [Counter()]
    for line in open(path):
        line = line.strip()
        if not line or line.startswith(("#", "~")):
            continue
        mnemonic = line.split()[0]
        if mnemonic == "s_barrier":
            out.append(Counter())
            continue
        m = re.match(kinds, mnemonic)
        if m:
            out[-1][m.group(0)] += 1
    return out


exp, got = segments(args[0]), segments(args[1])
print(f"expected {args[0]}: {len(exp)} segments; got {args[1]}: {len(got)} segments")
bad = [i for i in range(min(len(exp), len(got))) if exp[i] != got[i]]
for i in bad[:8]:
    print(f"  segment {i} (after barrier {i}): expected {dict(exp[i])}, got {dict(got[i])}")
ok = len(exp) == len(got) and not bad
print(
    "PASS: every segment holds the same instructions"
    if ok
    else f"FAIL: {len(bad)} segment(s) differ"
    + ("" if len(exp) == len(got) else ", and the number of barriers differs")
)
sys.exit(0 if ok else 1)
