#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Hot-loop listing of a GPU code object, read from the object itself.

The input is the ELF a compile produced (CompiledFunction.binaries()), never a
`*_final_isa.s` dump: the dump can come from a second code generation, the code
object is what runs.

Listing file format (what compare_listing.py compares):

    # comment / metadata
    ds_read_b128 v[80:83], v66 offset:16384      one instruction per line, whitespace collapsed
    ~ s_waitcnt lgkmcnt(2)                       a wait or a nop: kept in place, compared separately
    s_cbranch_scc1 @0                            branch operand = index of the target instruction
                                                 (waits and nops not counted), or @exit

Usage:
    hotloop.py <code object> [--func NAME] [--loop N] [--out FILE] [--json FILE] [--whole]
    hotloop.py <code object> --slice A:B --out FRAG.lst     instructions A..B of the hot loop, both ends
                                                            included, counted from 0 without waits and nops,
                                                            with the '~' lines in front of A and between them
    hotloop.py <code object> --whole --json F.json --report R.json
                                                            F.json key waits_nops: nops by the instruction behind
                                                            them, waits by counter, per loop and per region part
                                                            (waitnop.py; the same from a listing file)

A count by neighbour is a count, not a cause: a nop counted under the instruction behind it stands there; the
hazard it covers can lie with an instruction before it.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

_SYM = re.compile(r"^([0-9a-fA-F]+) <([^>]+)>:\s*$")
_INSN = re.compile(r"^\s+(\S.*?)\s*//\s*([0-9A-Fa-f]+):\s*((?:[0-9A-Fa-f]{8}\s*)+)(?:<([^>]+)>)?\s*$")
_BRANCH = re.compile(r"^s_c?branch")
_ARCH = re.compile(r'\.amdgcn_target\s+"[^"]*-(gfx\w+)"')


def is_wait(asm: str) -> bool:
    m = asm.split()[0]
    return m.startswith("s_waitcnt") or (m.startswith("s_wait_") and m not in ("s_wait_event", "s_wait_idle"))


def is_nop(asm: str) -> bool:
    return asm.split()[0] == "s_nop"


def is_padding(asm: str) -> bool:
    return is_wait(asm) or is_nop(asm)


@dataclass
class Insn:
    addr: int
    asm: str
    target: Optional[int] = None  # branch target address

    @property
    def mnemonic(self) -> str:
        return self.asm.split()[0]


def objdump_path() -> str:
    """llvm-objdump of the LLVM the build was made with: $REF_LLVM/bin (run.sh sets it), else the one on PATH."""
    root = os.environ.get("REF_LLVM", "")
    tool = os.path.join(root, "bin", "llvm-objdump") if root else ""
    if tool and os.path.isfile(tool):
        return tool
    found = shutil.which("llvm-objdump")
    if not found:
        raise SystemExit("hotloop: no llvm-objdump: set REF_LLVM to an LLVM install prefix, or put it on PATH")
    return found


def disassemble(path: str) -> Tuple[str, Dict[str, List[Insn]]]:
    """Return (arch, {function: instructions}) of a code object."""
    res = subprocess.run([objdump_path(), "-d", path], capture_output=True, text=True, check=True)
    arch_m = _ARCH.search(res.stdout)
    arch = arch_m.group(1) if arch_m else "?"
    funcs: Dict[str, List[Insn]] = {}
    sym_addr: Dict[str, int] = {}
    cur: Optional[List[Insn]] = None
    for line in res.stdout.splitlines():
        m = _SYM.match(line)
        if m:
            sym_addr[m.group(2)] = int(m.group(1), 16)
            cur = funcs.setdefault(m.group(2), [])
            continue
        m = _INSN.match(line)
        if not m or cur is None:
            continue
        asm = " ".join(m.group(1).split())
        target = None
        if m.group(4) and _BRANCH.match(asm):
            sym, _, off = m.group(4).partition("+")
            target = sym_addr[sym] + (int(off, 16) if off else 0)
        cur.append(Insn(int(m.group(2), 16), asm, target))
    if not funcs or not any(funcs.values()):
        raise SystemExit(f"hotloop: no instructions disassembled from {path}")
    return arch, funcs


_META_KEYS = (
    "vgpr_count",
    "sgpr_count",
    "agpr_count",
    "vgpr_spill_count",
    "sgpr_spill_count",
    "max_flat_workgroup_size",
    "wavefront_size",
)


def kernel_meta(path: str, func: str) -> Dict[str, int]:
    """Register counts and work-group size of a kernel, from the code object's metadata note."""
    readelf = os.path.join(os.path.dirname(objdump_path()), "llvm-readelf")
    text = subprocess.run([readelf, "--notes", path], capture_output=True, text=True, check=True).stdout
    for block in re.split(r"\n  - ", text):
        if re.search(rf"^\s*\.name:\s+{re.escape(func)}\s*$", block, re.M):
            found = {k: re.search(rf"^\s*\.{k}:\s+(\d+)\s*$", block, re.M) for k in _META_KEYS}
            return {k: int(m.group(1)) for k, m in found.items() if m}
    return {}


def loops(insns: List[Insn]) -> List[Tuple[int, int]]:
    """(head index, last back-edge branch index) of every loop, innermost first.

    One loop can have several backward branches to its head (a conditional one and an unconditional one behind
    it); they are one loop, which ends at the last of them."""
    index = {i.addr: n for n, i in enumerate(insns)}
    last: Dict[int, int] = {}
    for n, i in enumerate(insns):
        if i.target is not None and i.target <= i.addr and i.target in index:
            last[index[i.target]] = n
    return sorted(last.items(), key=lambda hb: (hb[1] - hb[0], hb[1]))


def pick_hot_loop(insns: List[Insn], which: Optional[int] = None) -> Tuple[int, int]:
    """The loop with the most matrix-multiply instructions (ties: the innermost)."""
    found = loops(insns)
    if not found:
        # A kernel whose loops are all unrolled is one straight block: the listing is then the function.
        raise SystemExit(
            "hotloop: the function has no backward branch, so no loop. "
            "fix: write --whole to list the whole function (an unrolled loop is in it)"
        )
    if which is not None:
        return found[which]
    score = lambda hb: sum(1 for i in insns[hb[0] : hb[1] + 1] if i.mnemonic.startswith(("v_mfma", "v_wmma")))
    return max(found, key=score)  # max() keeps the first (innermost) of equal scores


def listing(insns: List[Insn], head: int, last: int) -> List[str]:
    """Listing lines of insns[head..last]: instructions, and "~ " lines for waits and nops."""
    span = insns[head : last + 1]
    canon_of_addr: Dict[int, int] = {}
    n = 0
    pending: List[int] = []
    for i in span:
        pending.append(i.addr)
        if not is_padding(i.asm):
            for a in pending:  # a branch to a wait lands on the next real instruction
                canon_of_addr[a] = n
            pending = []
            n += 1
    lines = []
    for i in span:
        if is_padding(i.asm):
            lines.append("~ " + i.asm)
        elif i.target is not None:
            where = f"@{canon_of_addr[i.target]}" if i.target in canon_of_addr else "@exit"
            lines.append(f"{i.mnemonic} {where}")
        else:
            lines.append(i.asm)
    return lines


def split(lines: List[str]) -> Tuple[List[str], List[Tuple[int, str]]]:
    """(instructions, [(index of the instruction it follows or -1, wait/nop)]) of listing lines."""
    insts: List[str] = []
    pad: List[Tuple[int, str]] = []
    for raw in lines:
        line = " ".join(raw.split())
        if not line or line.startswith("#"):
            continue
        if line.startswith("~"):
            pad.append((len(insts) - 1, line[1:].strip()))
        else:
            insts.append(line)
    return insts, pad


def counts(lines: List[str]) -> dict:
    insts, pad = split(lines)
    waits = [p for _, p in pad if is_wait(p)]
    nops = [p for _, p in pad if is_nop(p)]
    nop_cycles = sum(int(p.split()[1], 0) + 1 if len(p.split()) > 1 else 1 for p in nops)
    kinds = Counter(re.sub(r"_(e32|e64)$", "", i.split()[0]) for i in insts)
    # v_mfma dst, a, b, acc: "in place" when the result overwrites the accumulator it read.
    mfma_ops = [[o.strip() for o in i.split(None, 1)[1].split(",")] for i in insts if i.startswith("v_mfma")]
    in_place = sum(1 for ops in mfma_ops if len(ops) >= 4 and ops[0] == ops[3])
    lds_loads = [k for k, i in enumerate(insts) if re.match(r"buffer_load_dword\S* .*\blds\b", i)]
    # The last added line in front of instruction k + 1 (a pad item holds the index of the instruction in front of it).
    in_front = {k + 1: p for k, p in pad}
    return {
        "instructions_total": len(insts) + len(pad),
        "instructions_without_waits_nops": len(insts),
        "waits": len(waits),
        "nop_lines": len(nops),
        "nop_cycles": nop_cycles,
        "mfma": sum(v for k, v in kinds.items() if k.startswith(("v_mfma", "v_wmma"))),
        "mfma_in_place": in_place,
        "mfma_result_in_other_register": len(mfma_ops) - in_place,
        "ds_read": sum(v for k, v in kinds.items() if k.startswith("ds_read")),
        "ds_write": sum(v for k, v in kinds.items() if k.startswith("ds_write")),
        "buffer_load": sum(v for k, v in kinds.items() if k.startswith("buffer_load")),
        "v_mov": sum(v for k, v in kinds.items() if k.startswith("v_mov")),
        "lds_loads": len(lds_loads),
        "lds_loads_with_nop_in_front": sum(1 for k in lds_loads if k in in_front and is_nop(in_front[k])),
        "by_mnemonic": dict(sorted(kinds.items())),
    }


def extract(path: str, func: Optional[str] = None, which: Optional[int] = None, whole: bool = False) -> dict:
    arch, funcs = disassemble(path)
    if func is None:
        func = max(funcs, key=lambda f: len(funcs[f]))
    insns = funcs[func]
    if whole:
        # The s_nop behind the last instruction (s_endpgm) only pads up to the next function and never runs: a count
        # of the listing would hold them as nops of the kernel.
        head, last = 0, max((n for n, i in enumerate(insns) if not is_padding(i.asm)), default=len(insns) - 1)
    else:
        head, last = pick_hot_loop(insns, which)
    lines = listing(insns, head, last)
    inner = [i for i in insns[head:last] if i.target is not None]
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return {
        "code_object": os.path.abspath(path),
        "sha256": sha,
        "arch": arch,
        "function": func,
        "function_instructions": len(insns),
        "kernel_meta": kernel_meta(path, func),
        "span": [hex(insns[head].addr), hex(insns[last].addr)],
        "whole_function": whole,
        "loops_in_function": len(loops(insns)),
        "branches_inside": len(inner),
        "counts": counts(lines),
        "lines": lines,
    }


def slice_lines(lines: List[str], first: int, last: int) -> List[str]:
    """Instructions first..last (indices without waits and nops), the '~' lines between them, and those in front of
    the first: they guard it, and a fragment without them has the compiler add them in front of its region."""
    out, n, front = [], -1, []
    for line in lines:
        pad = line.startswith("~")
        if not pad:
            n += 1
        if pad and n == first - 1:
            front.append(line)
        elif first <= n <= last and not (pad and n == last):
            out += front + [line]
            front = []
    return out


def slice_note(first: int, last: int, lines: List[str]) -> str:
    """The line for stderr that says what a --slice holds, with the text of both ends, so that a wrong A or B shows
    before the fragment is lifted: a range past the end of the loop gives fewer than asked."""
    insts = [line for line in lines if not line.startswith("~")]
    count = f"{len(insts)} instruction" + ("" if len(insts) == 1 else "s")
    note = f"hotloop: slice {first}:{last}: {count} ({first}..{last} inclusive)"
    if insts:
        note += f", {first} '{insts[0]}' .. {first + len(insts) - 1} '{insts[-1]}'"
    front = [line[1:].strip() for line in lines[: lines.index(insts[0])]] if insts else []
    if front:
        note += f"; kept in front of {first}: " + ", ".join(front)
    return note


def render(info: dict) -> str:
    c = info["counts"]
    head = [
        "# hot-loop listing v1: instruction order and registers; '~' lines are waits and nops (compared separately)",
        f"# function={info['function']} arch={info['arch']} span={info['span'][0]}..{info['span'][1]}"
        f" whole_function={info['whole_function']} branches_inside={info['branches_inside']}",
        f"# code_object_sha256={info['sha256']}",
        "# kernel: " + " ".join(f"{k}={v}" for k, v in info.get("kernel_meta", {}).items()),
        f"# instructions={c['instructions_total']} without_waits_nops={c['instructions_without_waits_nops']}"
        f" waits={c['waits']} nop_lines={c['nop_lines']} nop_cycles={c['nop_cycles']} mfma={c['mfma']}"
        f" mfma_in_place={c['mfma_in_place']}"
        f" ds_read={c['ds_read']} ds_write={c['ds_write']} buffer_load={c['buffer_load']} v_mov={c['v_mov']}",
    ]
    return "\n".join(head + info["lines"]) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("code_object")
    ap.add_argument("--func")
    ap.add_argument("--loop", type=int, help="loop index, innermost first (default: the one with most MFMAs)")
    ap.add_argument(
        "--whole",
        action="store_true",
        help="list the whole function instead of the hot loop, up to its last instruction (the s_nop padding "
        "behind s_endpgm is left out)",
    )
    ap.add_argument("--out", help="write the listing here (default: stdout)")
    ap.add_argument(
        "--json",
        help="write counts and metadata here, with waits_nops: nops by the instruction behind them and waits by counter "
        "(a count by neighbour, not a cause)",
    )
    ap.add_argument(
        "--report", metavar="R.json", help="with --json: the build's *.regions.json, for waits_nops per region"
    )
    ap.add_argument(
        "--slice",
        metavar="A:B",
        help="only instructions A..B of the listing (a fragment): both ends included, counted from 0 without waits "
        "and nops (the pos column of tools/asm2region.py LISTING --steps); the waits and nops in front of A and between "
        "A and B stay, and the slice is reported on stderr with the text of both ends",
    )
    a = ap.parse_args(argv)
    if a.report and not a.json:
        ap.error("--report counts per region into the --json file. fix: add --json F.json")
    info = extract(a.code_object, a.func, a.loop, a.whole)
    if a.slice:
        first, last = (int(v) for v in a.slice.split(":"))
        info["lines"] = slice_lines(info["lines"], first, last)
        print(slice_note(first, last, info["lines"]), file=sys.stderr)
        info["counts"] = counts(info["lines"])
        info["span"] = [f"instruction {first}", f"instruction {last} of {info['span'][0]}..{info['span'][1]}"]
    text = render(info)
    if a.out:
        open(a.out, "w").write(text)
    else:
        sys.stdout.write(text)
    if a.json:
        import waitnop

        report = waitnop.load_report(a.report) if a.report else None
        info["waits_nops"] = waitnop.waits_nops(info["lines"], report)
        json.dump({k: v for k, v in info.items() if k != "lines"}, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
