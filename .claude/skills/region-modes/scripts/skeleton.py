#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Skeleton of a kernel listing: the memory instructions, barriers and waits in order, and how many other
instructions (VALU arithmetic, mostly) stand between them.   skeleton.py x.lst [y.lst ...]"""

import re
import sys

KEY = re.compile(r"^(buffer_load|buffer_store|ds_read|ds_write|s_barrier|s_endpgm)")
if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
    print("usage: skeleton.py x.lst [y.lst ...]")
    print("Memory instructions, barriers and waits of a listing in order, with the count of instructions between.")
    sys.exit(0)
for p in sys.argv[1:]:
    out, n = [], 0
    for line in open(p):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("~"):
            if "s_waitcnt" in line:
                if n:
                    out.append(str(n))
                    n = 0
                out.append("w(" + line.split("s_waitcnt")[1].strip().replace("cnt", "").replace(" ", ",") + ")")
            continue
        m = KEY.match(line)
        if m:
            if n:
                out.append(str(n))
                n = 0
            name = {
                "buffer_load": "LOAD",
                "buffer_store": "STORE",
                "ds_read": "lds_rd",
                "ds_write": "lds_wr",
                "s_barrier": "BAR",
                "s_endpgm": "end",
            }[m.group(1)]
            out.append(name)
            if name == "end":
                break
        else:
            n += 1
    print(p.split("/")[-2] + ":", " ".join(out))
