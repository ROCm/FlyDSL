# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Compile every case of ``cases.py`` for one architecture, without a device, and count its code object.

Per case, over the whole kernel function of the code object (``llvm-objdump -d``; the ``s_nop`` padding after
``s_endpgm`` included):

- ``instructions``: every instruction; ``waits``: ``s_waitcnt`` and ``s_wait_*`` lines; ``nop_lines``: ``s_nop``
  lines; ``core``: the instructions that are neither; ``vgpr``: the kernel's ``.vgpr_count``.

``--check`` compares with ``numbers.json``: ``instructions``, ``waits`` and ``nop_lines`` may not exceed the
recorded number, ``core`` and ``vgpr`` must equal it. ``--update`` records the numbers of this run instead.
``--out DIR`` keeps per case the code object and its disassembly.

Run from the repository root: ``python3 examples/experimental/region_kernels/compile_all.py --arch gfx950 --check``.
``llvm-objdump`` is the one of ``$MLIR_PATH``, else ``$REF_LLVM``, else the one on ``PATH``. Every compile is
fresh: the JIT cache is off for this process.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
NUMBERS = HERE / "numbers.json"
CHECK_MAX = ("instructions", "waits", "nop_lines")
CHECK_EQUAL = ("core", "vgpr")


def _objdump():
    root = os.environ.get("MLIR_PATH") or os.environ.get("REF_LLVM") or ""
    tool = Path(root) / "bin" / "llvm-objdump"
    return str(tool) if root and tool.is_file() else "llvm-objdump"


def _is_wait(mnemonic):
    return mnemonic.startswith("s_waitcnt") or (
        mnemonic.startswith("s_wait_") and mnemonic not in ("s_wait_event", "s_wait_idle")
    )


def count(path):
    """(numbers, disassembly) of the one kernel of a code object."""
    import codeobject

    elf = codeobject.Elf(Path(path).read_bytes())
    (kernel,) = elf.metadata()["amdhsa.kernels"]
    name = kernel[".name"]
    text = codeobject.disassemble(str(path), objdump=_objdump())
    mnemonics, inside = [], False
    for line in text.splitlines():
        sym = codeobject.OBJDUMP_SYMBOL.match(line)
        if sym:
            inside = sym.group(2) == name
            continue
        insn = codeobject.OBJDUMP_LINE.match(line)
        if inside and insn:
            mnemonics.append(insn.group(1).split()[0])
    if not mnemonics:
        raise SystemExit(f"compile_all: no instruction of {name} in the disassembly of {path}")
    waits = sum(1 for m in mnemonics if _is_wait(m))
    nops = sum(1 for m in mnemonics if m == "s_nop")
    numbers = {
        "instructions": len(mnemonics),
        "waits": waits,
        "nop_lines": nops,
        "core": len(mnemonics) - waits - nops,
        "vgpr": kernel[".vgpr_count"],
    }
    return numbers, text


def compile_case(name, out):
    import cases

    import flydsl.compiler as flyc

    _, build, config = cases.CASES[name]
    launch, args = build(config)
    compiled = flyc.compile(launch, *args, compile_only=True)
    (blob,) = compiled.binaries().values()
    out.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"\W", "_", name)
    co = out / f"{stem}.hsaco"
    co.write_bytes(blob)
    numbers, text = count(co)
    (out / f"{stem}.s").write_text(text)
    return numbers


def check(name, got, want):
    """Lines that name each number outside its bound; empty when the case passes."""
    if want is None:
        return [f"{name}: no numbers recorded in {NUMBERS.name}"]
    bad = [f"{name}: {k} {got[k]} > {want[k]}" for k in CHECK_MAX if got[k] > want[k]]
    bad += [f"{name}: {k} {got[k]} != {want[k]}" for k in CHECK_EQUAL if got[k] != want[k]]
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", required=True, help="the architecture to compile for, e.g. gfx950")
    ap.add_argument("--case", action="append", help="a case of cases.py (repeatable); default: all")
    ap.add_argument("--out", type=Path, help="keep the code objects and their disassembly here")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with numbers.json; non-zero exit on a miss")
    mode.add_argument("--update", action="store_true", help="record the numbers of this run in numbers.json")
    a = ap.parse_args(argv)

    # Before flydsl is imported: the target, and no JIT cache, so that every case is compiled here.
    os.environ["FLYDSL_GPU_ARCH"] = a.arch
    os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    sys.path[:0] = [str(HERE), str(REPO_ROOT), str(REPO_ROOT / "tools")]
    import tempfile

    import cases

    names = a.case or [n for n, (arches, _, _) in cases.CASES.items() if a.arch in arches]
    unknown = [n for n in names if n not in cases.CASES]
    if unknown:
        raise SystemExit(f"compile_all: unknown case(s) {unknown}; cases: {list(cases.CASES)}")
    other = [n for n in names if a.arch not in cases.CASES[n][0]]
    if other or not names:
        raise SystemExit(f"compile_all: no case for {a.arch}: {other or 'none declared'}")
    recorded = json.loads(NUMBERS.read_text()) if NUMBERS.is_file() else {}
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        out = a.out or Path(tmp)
        for name in names:
            got = compile_case(name, out)
            want = recorded.get(a.arch, {}).get(name)
            print(f"{name} {a.arch}: " + " ".join(f"{k}={got[k]}" for k in CHECK_MAX + CHECK_EQUAL), flush=True)
            if a.update:
                recorded.setdefault(a.arch, {})[name] = got
            elif a.check:
                failed += check(name, got, want)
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
