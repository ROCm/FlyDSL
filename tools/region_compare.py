#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""What the manual build of each region has more or less of than the compiler's own build of the same region.

A kernel is compiled twice: as written, and with its manual regions switched to ``"auto"``
(``FLYDSL_REGION_MODE``). For each region one table counts the instructions of both builds by class: wide reads,
paired math (``v_pk_*``), single multiplies, constants set up (every move of an immediate), address arithmetic,
waits, nops. A positive number in the last column is what the manual build has more of, a negative one what it has
fewer of. The classes go by mnemonic, not by purpose: the address rows count integer add, shift, logic and multiply
wherever they are used.

``--outside`` asks another question: is everything outside one region unchanged between two builds of a kernel
(the kernel as it was, and the kernel holding the region)? It reads two whole-function listings
(``hotloop.py --whole``) and gives the verdict EQUAL, REORDERED, REGISTERS or DIFFERENT, with the waits and nops
outside; ``region_compare.py --outside --help`` explains each option:

    python3 tools/region_compare.py --outside ORIG.lst NEW.lst --orig-slice A:B --new-slice C:D [--waits]
    python3 tools/region_compare.py --outside ORIG.lst NEW.lst --orig-slice A:B --report R.json --region NAME [--waits]

Let the tool run the compile twice (the command is yours; it must compile the kernel and exit):

    python3 tools/region_compare.py -- python3 my_kernel_test.py

or compare two kept reports (``FLYDSL_REGION_REPORT=<directory>``), the manual build first:

    python3 tools/region_compare.py /tmp/manual /tmp/auto

Run in this way the first compile keeps the switches of the environment away (it is the kernel as written), the
second one sets ``FLYDSL_REGION_MODE`` to ``<region>=auto`` for every region the first one reported as manual
(a ``compiler="none"`` region has no auto build: it is not named and has no table). ``--switch SPEC`` gives the
second compile's switch instead. Both compiles get a JIT cache of their own, and ``FLYDSL_REGION_LOCK=update`` is
taken out of their environment: this tool never rewrites a lock.

The command runs twice with the same arguments, so it must be one that can be repeated: a command that makes an
output directory which has to be new (a fixed ``--out``) fails in its second run. A case of the skill's
``run_arm.py`` is compared in one command by leaving its ``--out`` out (each run then makes a new directory):

    python3 tools/region_compare.py -- python3 .claude/skills/region-modes/scripts/run_arm.py \\
        --case file:my_case.py --compile-only

The reports and the JIT cache of each run are the tool's own.

A region that a switch makes auto is not compared with its lock (the compile gives one ``RegionWarning`` for it),
so a ``lock=True`` region can be compared.

The counts are of what each report lists for the region: the instructions that are in it. Arithmetic that one build
emitted outside the region is not in its count. The last line of a table gives the manual build's own findings
against its source, one count per key of the report's ``order`` (``moved_out``, ``reordered``, ``created``,
``relocated`` and so on; only entries that name an instruction; ``hoisted`` counts what ``hoist=True`` took out of the
loop, also what was merged or deleted there). Code between the regions is not compared.

A region is compared only when it is ``manual`` in the first build and ``auto`` in the second. A switch that names no
region, or only some of them, leaves the others manual: they get a note, not a table. The ``RegionWarning`` lines of
the compiles are printed.

"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

_WAIT = re.compile(r"^s_wait(cnt|_)")
_NOP = re.compile(r"^s_nop$")
_REGISTER = re.compile(
    r"^(?:[vsa]\d+|[vsa]\[\d+(?::\d+)?\]|exec(?:_lo|_hi)?|vcc(?:_lo|_hi)?|m0|null|ttmp\d+|flat_scratch\S*)$"
)

# Reads that move 12 or 16 bytes in one instruction, or two accesses in one (ds_read2*).
_WIDE_READ = re.compile(
    r"^(?:ds_read2(?:st64)?_b(?:32|64)|ds_read_b(?:96|128)|ds_load_b(?:96|128)"
    r"|(?:buffer|global|flat|scratch)_load_(?:dwordx[34]|b96|b128))$"
)
_READ = re.compile(r"^(?:ds_read|ds_load|(?:buffer|global|flat|scratch)_load)")
_WRITE = re.compile(r"^(?:ds_write|ds_store|(?:buffer|global|flat|scratch)_store)")
_MATRIX = re.compile(r"^v_(?:mfma|wmma|smfmac|swmmac)")
_PAIRED = re.compile(r"^v_pk_")
_MULTIPLY = re.compile(r"^v_(?:mul|fma|fmac|mac)_(?:f32|f16|f64)$|^v_fma[mc]k_|^v_fmaak_|^v_fmamk_")
_MOVE = re.compile(r"^(?:v_mov_b(?:16|32|64)|s_mov_b(?:32|64)|s_movk_i32)$")
_COPY = re.compile(r"^v_accvgpr_(?:read|write)")
_ADDRESS_VALU = re.compile(
    r"^v_(?:add|sub|subrev)(?:_co)?(?:_nc)?_(?:u|i)(?:32|64)$|^v_(?:addc|subb|subbrev)_co_u32$"
    r"|^v_(?:lshl|lshr|ashr)rev_b(?:32|64)$|^v_lshl_(?:add|or)_(?:u32|u64|b32)$|^v_add_lshl_u32$"
    r"|^v_(?:and|or|xor)_b32$|^v_(?:and_or|or3|xad|add3)_(?:b32|u32)$|^v_not_b32$"
    r"|^v_(?:mul|mad)_(?:u32_u24|i32_i24|hi_u32_u24|hi_i32_i24|lo_u32|hi_u32|u64_u32|i64_i32)$"
    r"|^v_bfe_(?:u32|i32)$|^v_bfi_b32$"
)
_ADDRESS_SALU = re.compile(
    r"^s_(?:add|sub|addc|subb)_(?:u32|i32)$|^s_(?:lshl|lshr|ashr)_b(?:32|64)$|^s_lshl[1-4]_add_u32$"
    r"|^s_(?:and|or|xor)_b(?:32|64)$|^s_mul_(?:i32|hi_u32|u64)$|^s_bfe_(?:u32|i32|u64)$|^s_bitset[01]_b32$"
)


def _is_constant(operands):
    """A move whose source, its last operand, is not a register: a literal or an inline constant."""
    return bool(operands) and not _REGISTER.match(operands[-1])


# The classes of a table, in its order. The first test an instruction passes is its class, so the rows do not
# overlap; what none of them takes is "other instructions".
CLASSES = (
    ("matrix multiplies", lambda m, ops: bool(_MATRIX.match(m))),
    ("wide reads (12+ bytes, or a pair)", lambda m, ops: bool(_WIDE_READ.match(m))),
    ("other reads", lambda m, ops: bool(_READ.match(m))),
    ("writes", lambda m, ops: bool(_WRITE.match(m))),
    ("paired math (v_pk_*)", lambda m, ops: bool(_PAIRED.match(m))),
    ("single multiplies and fma", lambda m, ops: bool(_MULTIPLY.match(m))),
    ("constants set up (mov of an immediate)", lambda m, ops: bool(_MOVE.match(m)) and _is_constant(ops)),
    ("register copies (mov, accvgpr)", lambda m, ops: bool(_MOVE.match(m) or _COPY.match(m))),
    ("address arithmetic, vector", lambda m, ops: bool(_ADDRESS_VALU.match(m))),
    ("address arithmetic, scalar", lambda m, ops: bool(_ADDRESS_SALU.match(m))),
)
OTHER = "other instructions"


def split_asm(asm):
    """``(mnemonic without the encoding suffix, operands)`` of an instruction as the report writes it."""
    text = asm.split("//")[0].strip()
    head, _, rest = text.partition(" ")
    mnemonic = re.sub(r"_(?:e32|e64)$", "", head)
    operands = [o.strip() for o in re.split(r",(?![^\[]*\])", rest) if o.strip()]
    return mnemonic, operands


def classify(asm):
    """The row an instruction is counted in."""
    mnemonic, operands = split_asm(asm)
    for title, test in CLASSES:
        if test(mnemonic, operands):
            return title
    return OTHER


def region_counts(parts):
    """The counts of one region over all its parts, from the entries of its report.

    Waits and nops are the padding of the parts (the compiler's and the author's, counted apart), plus any the
    listing itself carries.
    """
    rows, mnemonics = Counter(), Counter()
    waits = {"compiler": 0, "written": 0}
    nops = {"lines": 0, "cycles": 0}
    order = Counter()
    footprint = {"vgpr": 0, "agpr": 0}
    instructions = 0

    def pad(asm, origin):
        origin = "compiler" if origin == "compiler" else "written"
        mnemonic, operands = split_asm(asm)
        if _WAIT.match(mnemonic):
            waits[origin] += 1
        elif _NOP.match(mnemonic):
            nops["lines"] += 1
            nops["cycles"] += (int(operands[0], 0) if operands else 0) + 1

    for part in parts:
        for entry in part.get("listing") or ():
            asm = entry.get("asm", "")
            mnemonic, _ = split_asm(asm)
            if _WAIT.match(mnemonic) or _NOP.match(mnemonic):
                pad(asm, entry.get("origin") or "written")
                continue
            instructions += 1
            rows[classify(asm)] += 1
            mnemonics[mnemonic] += 1
        for entry in part.get("added_lines") or ():
            pad(entry.get("asm", ""), entry.get("origin") or "compiler")
        found_order = part.get("order") or {}
        for key, found in found_order.items():
            if isinstance(found, list) and key not in ("removed", "hoisted"):
                # An entry with no instruction text was folded away by the code generator before emission.
                order[key] += sum(1 for f in found if f.get("asm"))
        # An instruction that hoist=True took out of the loop: listed under ``hoisted``, or ``removed`` by "hoisted"
        # when it was merged with an identical one there or deleted. Both left the loop, as the report's table counts.
        left = len(found_order.get("hoisted") or []) + sum(
            1 for f in found_order.get("removed") or [] if f.get("by") == "hoisted"
        )
        if left:
            order["hoisted"] += left
        footprint["vgpr"] = max(footprint["vgpr"], part.get("vgpr_footprint") or 0)
        footprint["agpr"] = max(footprint["agpr"], part.get("agpr_footprint") or 0)
        relocated = part.get("relocated")
        order["relocated"] += len(relocated) if isinstance(relocated, list) else 0
    first = parts[0] if parts else {}
    return {
        "instructions": instructions,
        "rows": rows,
        "mnemonics": mnemonics,
        "waits": waits,
        "nops": nops,
        "order": order,
        "footprint": footprint,
        "parts": len(parts),
        "compiler": first.get("compiler"),
        "result": (first.get("order") or {}).get("result"),
    }


def regions_of(report):
    """``{name: [part entries]}`` of the regions of a report; an entry of no name is left out."""
    by_id = {}
    for entry in report.get("regions") or ():
        if entry.get("id") is not None and entry.get("name"):
            by_id.setdefault(entry["id"], []).append(entry)
    return {parts[0]["name"]: parts for parts in by_id.values()}


def base_name(name, names):
    """The name a switch takes: a helper traced twice declares ``name``, ``name.2``, ``name.3``."""
    m = re.match(r"^(.*)\.(\d+)$", name)
    return m.group(1) if m and m.group(1) in names else name


#: Keys of a region that a report names otherwise; a report that holds one is written again, not read.
_RETIRED = {"padding": "added_lines", "entry_padding": "entry_added_lines", "padding_changes": "added_changes"}


def _retired_key(report) -> str:
    """The refusal of a report a compile kept that holds a key of a region under a retired name; empty if none."""
    regions = report.get("regions") if isinstance(report, dict) else None
    for region in regions if isinstance(regions, list) else []:
        for key, name in _RETIRED.items():
            # LLVM's own report has "padding", which the front end renames; a report a compile kept has "added".
            if isinstance(region, dict) and key in region and (key != "padding" or "added" in region):
                return (
                    f"region {region.get('name', region.get('id'))!r} has the key {key!r}; a report names it "
                    f"{name!r}. fix: write the report again: compile the kernel with FLYDSL_REGION_REPORT=<folder> "
                    "and give the new file"
                )
    return ""


def load_reports(path):
    """``{file name: report}`` of a report file, or of a directory of ``*.regions.json``."""
    path = Path(path)
    files = sorted(path.glob("*.regions.json")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"region_compare: no *.regions.json in {path}")
    out = {}
    for f in files:
        try:
            out[f.name] = json.loads(f.read_text())
        except (OSError, ValueError) as exc:
            raise SystemExit(f"region_compare: cannot read {f}: {exc}")
        refused = _retired_key(out[f.name])
        if refused:
            print(f"region_compare: {f}: {refused}", file=sys.stderr)
            raise SystemExit(2)
    return out


# --------------------------------------------------------------------------------------------------
# The table


def _delta(a, b):
    return f"{a - b:+d}" if a != b else "0"


def table(name, kernel, arch, manual, auto):
    """The lines of one region's table; ``manual`` and ``auto`` are the counts of :func:`region_counts`."""
    lines = [
        f"region {name}  (kernel {kernel}, {arch})",
        f"  manual: {manual['parts']} part(s), compiler={manual['compiler']}, order {manual['result']};"
        f"  auto: {auto['parts']} part(s)",
    ]
    header = f"  {'':42} {'manual':>7} {'auto':>7} {'manual-auto':>12}"
    lines += [header, "  " + "-" * (len(header) - 2)]

    def row(title, a, b, always=False):
        if a or b or always:
            lines.append(f"  {title:42} {a:>7} {b:>7} {_delta(a, b):>12}")

    row("instructions (without waits and nops)", manual["instructions"], auto["instructions"], always=True)
    for title in [t for t, _ in CLASSES] + [OTHER]:
        row("  " + title, manual["rows"][title], auto["rows"][title])
    row("waits added by the compiler", manual["waits"]["compiler"], auto["waits"]["compiler"], always=True)
    row("waits written", manual["waits"]["written"], auto["waits"]["written"])
    row("nops (lines)", manual["nops"]["lines"], auto["nops"]["lines"], always=True)
    row("nops (cycles)", manual["nops"]["cycles"], auto["nops"]["cycles"])
    row("vgpr footprint", manual["footprint"]["vgpr"], auto["footprint"]["vgpr"])
    row("agpr footprint", manual["footprint"]["agpr"], auto["footprint"]["agpr"])

    # The classes are coarse: the mnemonics that differ say what moved inside them.
    seen = set(manual["mnemonics"]) | set(auto["mnemonics"])
    diff = sorted(
        (
            (manual["mnemonics"][m] - auto["mnemonics"][m], m)
            for m in seen
            if manual["mnemonics"][m] != auto["mnemonics"][m]
        ),
        key=lambda t: (-abs(t[0]), t[1]),
    )
    lines.append("  mnemonics that differ: " + (", ".join(f"{m} {d:+d}" for d, m in diff) if diff else "none"))
    kept = {k: v for k, v in manual["order"].items() if v}
    if kept:
        lines.append("  manual build, against its source: " + ", ".join(f"{k} {v}" for k, v in sorted(kept.items())))
    return lines


def compare(manual_reports, auto_reports):
    """``(tables, notes)``: one table per manual region that the auto reports also have."""
    out, notes = [], []
    for fname, mrep in sorted(manual_reports.items()):
        arep = auto_reports.get(fname)
        if arep is None:
            notes.append(f"{fname}: the auto build has no report of this kernel")
            continue
        mreg, areg = regions_of(mrep), regions_of(arep)
        for name, parts in mreg.items():
            if name not in areg:
                notes.append(f"{fname}: region {name!r} is not in the auto build")
            elif parts[0].get("mode") != "manual":
                notes.append(f"{fname}: region {name!r} is not manual in the first build: no table")
            elif any(part.get("mode") != "auto" for part in areg[name]):
                modes = sorted({str(part.get("mode")) for part in areg[name]})
                notes.append(
                    f"{fname}: region {name!r} is not auto in the second build (mode {', '.join(modes)}): no table"
                )
            else:
                out.append(
                    table(
                        name,
                        mrep.get("kernel", fname),
                        mrep.get("arch", "?"),
                        region_counts(parts),
                        region_counts(areg[name]),
                    )
                )
        notes += [f"{fname}: region {n!r} is only in the auto build" for n in areg if n not in mreg]
    return out, notes


# --------------------------------------------------------------------------------------------------
# Running the compile twice


def _env(report_dir, cache_dir, switch):
    env = dict(os.environ)
    env["FLYDSL_REGION_REPORT"] = str(report_dir)
    env["FLYDSL_RUNTIME_CACHE_DIR"] = str(cache_dir)
    env.pop("FLYDSL_REGION_MODE", None)
    if switch:
        env["FLYDSL_REGION_MODE"] = switch
    if env.get("FLYDSL_REGION_LOCK") == "update":
        del env["FLYDSL_REGION_LOCK"]
    return env


# A run_arm.py arm whose --out its first run made (or that the shell expanded once, as ``$RANDOM`` is).
_RUN_ARM_OUT = re.compile(r"^run_arm: .* exists; every arm gets a new directory", re.M)
# run_arm.py's line on a report folder set from outside: here the folder is this tool's own (_env), so its cure
# (unset the variable) is not the reader's to follow.
_RUN_ARM_REPORT = re.compile(r"^run_arm: FLYDSL_REGION_REPORT is set, .*\n?", re.M)


def _cure(label, text):
    if _RUN_ARM_OUT.search(text):
        return (
            "fix: leave --out out of the run_arm.py command: each run then makes a new directory, so the command "
            "can be repeated"
        )
    return {
        "first": "fix: run the command by itself until it compiles the kernel and exits with 0",
        "second": "fix: the command ran a second time with the same arguments and the regions switched to "
        "auto: give a command that can be repeated (no output path that its first run made); if it repeats "
        "by itself, the kernel does not compile with these regions as auto and the lines of its output say why",
    }[label]


def _run(command, env, label):
    """Run one compile; a failure ends the tool with the tail of its output. Returns the ``RegionWarning`` lines."""
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    text = _RUN_ARM_REPORT.sub("", done.stdout + done.stderr)
    if done.returncode != 0:
        tail = "\n".join("  " + line for line in text.splitlines()[-25:])
        said = f"region_compare: the {label} compile failed (exit {done.returncode}). {_cure(label, text)}"
        # First for a reader of the head of the output, last for a reader of its tail.
        raise SystemExit(f"{said}\nthe last lines of its output:\n{tail}\n{said}")
    found = []
    for line in text.splitlines():
        _, mark, rest = line.partition("RegionWarning:")
        if mark and rest.strip() and rest.strip() not in found:
            found.append(rest.strip())
    return found


def run_twice(command, switch, keep):
    """Compile with ``command`` as written, then with the regions switched: (manual reports, auto reports, switch, warnings)."""
    work = Path(tempfile.mkdtemp(prefix="region_compare-", dir=keep))
    try:
        for sub in ("manual", "auto", "cache1", "cache2"):
            (work / sub).mkdir()
        if keep:
            print(f"reports kept in {work}")
        warned = [f"first compile: {w}" for w in _run(command, _env(work / "manual", work / "cache1", None), "first")]
        manual = load_reports(work / "manual")
        if switch is None:
            names = {
                n
                for rep in manual.values()
                for n, parts in regions_of(rep).items()
                if parts[0].get("mode") == "manual" and parts[0].get("compiler") != "none"
            }
            if not names:
                raise SystemExit("region_compare: the first compile reported no manual region")
            switch = ",".join(f"{b}=auto" for b in sorted({base_name(n, names) for n in names}))
        warned += [
            f"second compile: {w}" for w in _run(command, _env(work / "auto", work / "cache2", switch), "second")
        ]
        return manual, load_reports(work / "auto"), switch, warned
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--outside" in argv[: argv.index("--") if "--" in argv else len(argv)]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # region_outside.py is beside this file
        import region_outside

        argv.remove("--outside")
        return region_outside.main(argv)
    command = []
    if "--" in argv:
        at = argv.index("--")
        argv, command = argv[:at], argv[at + 1 :]
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("reports", nargs="*", help="the manual build's report (file or directory), then the auto build's")
    ap.add_argument(
        "--switch",
        help='FLYDSL_REGION_MODE of the second compile, e.g. "qk=auto,v=auto" (default: every manual region)',
    )
    ap.add_argument(
        "--keep", metavar="DIR", help="keep the two compiles' reports in a new directory under DIR (must exist)"
    )
    ap.add_argument(
        "--outside",
        action="store_true",
        help="compare the code outside one region in two listings (options: region_compare.py --outside --help)",
    )
    args = ap.parse_args(argv)
    if command and args.reports:
        ap.error("give two report paths or a command after --, not both")
    if not command and len(args.reports) != 2:
        ap.error("give two report paths (manual, auto) or a command after --")
    if args.switch and not command:
        ap.error("--switch is for a run with a command")
    if args.keep and not command:
        ap.error("--keep is for a run with a command")
    if args.keep and not Path(args.keep).is_dir():
        raise SystemExit(
            f"region_compare: --keep {args.keep}: no such directory. fix: create it, or give one that exists"
        )

    if command:
        manual, auto, switch, warned = run_twice(command, args.switch, args.keep)
        print(f"second compile: FLYDSL_REGION_MODE={switch}")
        for w in warned:
            print(f"RegionWarning, {w}")
        print()
    else:
        manual, auto = load_reports(args.reports[0]), load_reports(args.reports[1])
        if len(manual) == 1 and len(auto) == 1:  # one report each: the same kernel, whatever the files are called
            auto = {next(iter(manual)): next(iter(auto.values()))}
    tables, notes = compare(manual, auto)
    for t in tables:
        print("\n".join(t) + "\n")
    for n in notes:
        print(f"note: {n}")
    if not tables:
        print("region_compare: no region could be compared", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
