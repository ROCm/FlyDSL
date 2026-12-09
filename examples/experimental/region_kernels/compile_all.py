# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Compile every case of ``cases.py`` for one architecture, without a device, and count its assembly.

Per case, over the kernel function of the final assembly (from its label to ``s_endpgm``):
``instructions`` every instruction, ``waits`` the ``s_waitcnt`` and ``s_wait_*`` lines, ``nops`` the ``s_nop``
lines, ``vgprs`` the kernel's ``.vgpr_count``. The order check of every region runs in the compile itself: a
region whose instructions do not keep the written order fails the compile with a ``RegionError``.

``--check`` compares with ``numbers.json``: ``instructions``, ``waits`` and ``nops`` may not exceed the recorded
number, ``vgprs`` must equal it. ``--update`` records the numbers of this run instead. ``--out DIR`` keeps the
assembly of each case.

Run from the repository root: ``python3 examples/experimental/region_kernels/compile_all.py --arch gfx950 --check``.
Every compile is fresh: the JIT cache is off for this process.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUMBERS = HERE / "numbers.json"
CHECK_MAX = ("instructions", "waits", "nops")


def count(asm):
    """The numbers of the one kernel of an assembly text."""
    mnemonics, inside = [], False
    for raw in asm.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if not inside:
            inside = line.endswith(":") and not line.startswith(".")
            continue
        if line.endswith(":") or line.startswith("."):
            continue
        mnemonics.append(line.split()[0])
        if mnemonics[-1] == "s_endpgm":
            break
    (vgprs,) = re.findall(r"^\s*\.vgpr_count:\s*(\d+)", asm, re.M)
    return {
        "instructions": len(mnemonics),
        "waits": sum(1 for m in mnemonics if m.startswith(("s_waitcnt", "s_wait_"))),
        "nops": mnemonics.count("s_nop"),
        "vgprs": int(vgprs),
    }


def compile_case(name, out):
    import cases

    import flydsl.compiler as flyc

    _, build, config = cases.CASES[name]
    launch, args = build(config)
    (asm,) = flyc.compile(launch, *args, compile_only=True).assembly().values()
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / (re.sub(r"\W", "_", name) + ".s")).write_text(asm)
    return count(asm)


def check(name, got, want):
    """Lines that name each number outside its bound; empty when the case passes."""
    if want is None:
        return [f"{name}: no numbers recorded in {NUMBERS.name}"]
    bad = [f"{name}: {k} {got[k]} > {want[k]}" for k in CHECK_MAX if got[k] > want[k]]
    if got["vgprs"] != want["vgprs"]:
        bad.append(f"{name}: vgprs {got['vgprs']} != {want['vgprs']}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", required=True, help="the architecture to compile for, e.g. gfx950")
    ap.add_argument("--case", action="append", help="a case of cases.py (repeatable); default: all of the arch")
    ap.add_argument("--out", type=Path, help="keep the assembly of each case here")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with numbers.json; non-zero exit on a miss")
    mode.add_argument("--update", action="store_true", help="record the numbers of this run in numbers.json")
    a = ap.parse_args(argv)

    # Before flydsl is imported: the target, and no JIT cache, so that every case is compiled here.
    os.environ["FLYDSL_GPU_ARCH"] = a.arch
    os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    sys.path[:0] = [str(HERE), str(HERE.parents[2])]
    import cases

    names = a.case or [n for n, (arches, _, _) in cases.CASES.items() if a.arch in arches]
    bad = [n for n in names if n not in cases.CASES or a.arch not in cases.CASES[n][0]]
    if bad or not names:
        raise SystemExit(f"compile_all: no such case for {a.arch}: {bad}; cases: {list(cases.CASES)}")
    recorded = json.loads(NUMBERS.read_text()) if NUMBERS.is_file() else {}
    failed = []
    for name in names:
        got = compile_case(name, a.out)
        print(f"{name} {a.arch}: " + " ".join(f"{k}={v}" for k, v in got.items()), flush=True)
        if a.update:
            recorded.setdefault(a.arch, {})[name] = got
        elif a.check:
            failed += check(name, got, recorded.get(a.arch, {}).get(name))
    if a.update:
        NUMBERS.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n")
        print(f"compile_all: recorded {len(names)} case(s) in {NUMBERS.name}")
    for line in failed:
        print(line)
    if a.check:
        passed = len(names) - len({f.split(":")[0] for f in failed})
        print(f"compile_all: {passed} of {len(names)} case(s) within {NUMBERS.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
