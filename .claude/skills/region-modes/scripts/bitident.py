#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Bit-identity of the kernel outputs of two arms (directories written by run_arm.py).

    bitident.py ARM_A ARM_B [ARM_C ...]      every arm against the first

Compares the sha256 of the result tensors' bytes. If the hashes differ and both
arms were run with --save-output, the tensors are compared element by element
on their bit patterns (NaN payloads and signed zeros count).

Exit status: 0 bit-identical, 1 outputs differ, 2 not comparable (the arms did
not get the same inputs, or an arm's output changed inside its own process).
"""

import json
import sys
from pathlib import Path


def load(d: Path) -> dict:
    return json.loads((d / "result.json").read_text())


def explain(a: Path, b: Path) -> str:
    if not ((a / "output.pt").is_file() and (b / "output.pt").is_file()):
        return "(run both arms with --save-output for an element-wise report)"
    import torch

    x, y = torch.load(a / "output.pt"), torch.load(b / "output.pt")
    if x.shape != y.shape or x.dtype != y.dtype:
        return f"shape/dtype differ: {tuple(x.shape)} {x.dtype} vs {tuple(y.shape)} {y.dtype}"
    bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    diff = x.contiguous().view(bits) != y.contiguous().view(bits)
    n = int(diff.sum())
    first = tuple(int(v) for v in diff.nonzero()[0]) if n else None
    err = (x.double() - y.double()).abs()
    worst = float(err[torch.isfinite(err)].max()) if torch.isfinite(err).any() else float("nan")
    return f"{n} of {diff.numel()} elements differ in their bits; first at {first}; max |a-b| = {worst:g}"


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if {"-h", "--help"} & set(args):  # no argument parser: --help would be read as an arm directory
        print("usage: bitident.py ARM_A ARM_B [ARM_C ...]")
        print("Bit-identity of the kernel outputs of arms written by run_arm.py, every arm against the first.")
        return 0
    dirs = [Path(p) for p in args]
    if len(dirs) < 2:
        print(__doc__)
        return 2
    base = load(dirs[0])
    rc = 0
    for d in dirs:
        r = load(d)
        if r.get("output_stable_in_process") is False:
            print(f"NOT COMPARABLE: {d}: the output changed between two launches of the same process")
            return 2
    for d in dirs[1:]:
        r = load(d)
        if r["input_sha256"] != base["input_sha256"]:
            print(f"NOT COMPARABLE: {d} and {dirs[0]} did not get the same inputs (seed {r['seed']} vs {base['seed']})")
            return 2
        shas = lambda res: {n: c["sha256"] for n, c in res["code_objects"].items()}
        same_binary = shas(r) == shas(base)
        note = "same code object" if same_binary else "different code objects"
        if r["output_sha256"] == base["output_sha256"]:
            print(f"IDENTICAL: {d.name} == {dirs[0].name}: output sha256 {r['output_sha256'][:16]} ({note})")
        else:
            rc = 1
            print(f"DIFFERENT: {d.name} != {dirs[0].name} ({note}): {explain(dirs[0], d)}")
            print(f"  reference check: {dirs[0].name}={base.get('reference_ok')} {d.name}={r.get('reference_ok')}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
