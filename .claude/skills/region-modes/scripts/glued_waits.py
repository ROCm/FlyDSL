#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""For every s_barrier of a listing, the wait glued in front of it (the line directly before).

    glued_waits.py LISTING.lst [--expect "vmcnt(28) vmcnt(24) ..."]

Prints one line per barrier. With --expect, the waits that sit directly before a barrier must be
exactly the given sequence, in order (barriers without a glued wait are skipped); exit 1 otherwise.
"""

import sys

if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
    print('usage: glued_waits.py LISTING.lst [--expect "vmcnt(28) vmcnt(24) ..."]')
    print("The wait glued in front of every s_barrier of a listing; with --expect, exit 1 unless it is that sequence.")
    sys.exit(0)
lines = [" ".join(ln.split()) for ln in open(sys.argv[1]) if ln.strip() and not ln.startswith("#")]
glued = []
n = -1
for i, line in enumerate(lines):
    if not line.startswith("~"):
        n += 1
    if line.split()[0] == "s_barrier":
        prev = lines[i - 1] if i else ""
        wait = prev[1:].strip() if prev.startswith("~ s_waitcnt") else None
        print(
            f"s_barrier at instruction {n}: "
            + (f"glued to '{wait}'" if wait else f"no wait directly before ('{prev}')")
        )
        if wait:
            glued.append(wait.replace("s_waitcnt ", ""))
print("glued waits: " + " ".join(glued))
if "--expect" in sys.argv:
    want = sys.argv[sys.argv.index("--expect") + 1].split()
    ok = glued == want
    print("PASS" if ok else f"FAIL: expected {' '.join(want)}")
    sys.exit(0 if ok else 1)
