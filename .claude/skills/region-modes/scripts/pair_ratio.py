#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Ratio of two arms of a finished ab.py run, neither of which has to be its base, judged by ab.py's rule
(every round's ratio outside the range of the run's A/A ratios).

    pair_ratio.py <ab dir> <arm>/<base arm> [<arm>/<base arm> ...]
"""

import json
import statistics
import sys
from pathlib import Path

if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: --help would be read as a path
    print("usage: pair_ratio.py <ab dir> <arm>/<base arm> [<arm>/<base arm> ...]")
    print("Ratio of two arms of a finished ab.py run, judged by ab.py's rule.")
    sys.exit(0)
s = json.loads((Path(sys.argv[1]) / "summary.json").read_text())
band = s["noise_floor"]["band"]
print(f"A/A band [{band[0]:.4f}, {band[1]:.4f}] ({' '.join(s['noise_floor']['pair'])}), rounds {s['rounds']}")
for pair in sys.argv[2:]:
    a, b = pair.split("/")
    ra, rb = s["arms"][a]["per_round_ms"], s["arms"][b]["per_round_ms"]
    ratios = [x / y for x, y in zip(ra, rb)]
    verdict = (
        "slower beyond noise"
        if min(ratios) > band[1]
        else "faster beyond noise" if max(ratios) < band[0] else "within noise"
    )
    print(
        f"ratio {a}/{b}: median {statistics.median(ratios):.4f} range [{min(ratios):.4f}, {max(ratios):.4f}] per round "
        + " ".join(f"{v:.4f}" for v in ratios)
        + f"  -> {verdict} (computed here, not an ab.py verdict line)"
    )
