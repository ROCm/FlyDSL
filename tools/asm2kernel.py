#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""asm2kernel.py: a whole kernel from its code object into FlyDSL regions, and the rebuilt kernel checked against it.

    asm2kernel.py lift ORIG --out DIR --oplist LIST [--arch ARCH] [--func NAME] [--manual B02:4:12]
                       [--piece-mode B00=assist,...] [--tail-out B01:2,...]
    asm2kernel.py compare ORIG GOT [--func NAME] [--got-func NAME]
    asm2kernel.py kernarg ORIG [GOT]

ORIG and GOT are code objects (or `llvm-objdump -d` text; then the metadata checks are skipped).

lift: cuts the function into blocks (at branches, branch targets and EXEC writes: a per-lane `if` without a
branch is a block of its own); finds the control instructions FlyDSL writes again (branches, EXEC writes, and
every compare or lane-mask operation whose results only those read); structures the blocks into FlyDSL forms
(asm2kernel_cfg.py: if, if/else, loops with one exit target, the per-lane save-exec if and loop, and a dispatch
loop for the rest); computes the registers live into and out of every block; lifts every block with
asm2region.py (--live-out), cut where a control line stands between lifted lines; and writes

    DIR/<kernel>_lifted.py   the kernel: signature and launcher from the metadata, the entry registers from the
                             kernel descriptor, one G.run(env, <region>) per lifted piece, one glue call per
                             control line where it stood, the FlyDSL forms with their conditions, the words
                             carried at each join; compile hints for the LDS size, hidden arguments, float mode
    DIR/asm2kernel_glue.py   the register file between the regions (and the workarounds, in one section)
    DIR/regions/             the lifted regions, their reports and listings; blocks.json (blocks, control lines,
                             liveness)

The driver does not compile. When the compile of the kernel fails because compiler="check" regions hold register
copies the compiler added (its own SGPRs over placed ones), the error ends with the --piece-mode to lift again with:
those regions become manual, every instruction kept as written, and the listing differs by the copies.

compare: per block of ORIG, how many instructions the rebuilt kernel has identical and in order (one alignment over
the whole function, so a block the compiler laid out elsewhere is still found), and its waits; the lines only one
side has; then what no region checks: LDS size, kernarg layout against the loads of the listing, hidden kernel
arguments, registers, and a rebuilt kernel with far fewer instructions (an empty kernel compiles `ok`). Exit 1 on
an error.

kernarg: the listing's loads from the kernarg segment against the metadata of ORIG (past the segment, into hidden
arguments, not covered by an argument) and, with GOT, against the layout of the rebuilt kernel.
"""

import argparse
import contextlib
import difflib
import io
import json
import os
import re
import shutil
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field, replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import asm2kernel_cfg as C  # noqa: E402
import asm2region as A  # noqa: E402
from asm2kernel_cfg import BRANCH, ENDS, ctl_code, is_branch, restores_exec, writes_exec  # noqa: E402

# --------------------------------------------------------------------------------------------------
# The code object: sections, symbols, the metadata note, the kernel descriptor
# --------------------------------------------------------------------------------------------------


def _msgpack(buf, at=0):
    """(value, next offset) of the MessagePack item at `at` (the subset the AMDGPU metadata uses)."""
    b = buf[at]
    if b <= 0x7F:
        return b, at + 1
    if b >= 0xE0:
        return b - 0x100, at + 1
    if 0x80 <= b <= 0x8F or b in (0xDE, 0xDF):
        n, at = (b & 0x0F, at + 1) if b <= 0x8F else _count(buf, at, 2 if b == 0xDE else 4)
        out = {}
        for _ in range(n):
            k, at = _msgpack(buf, at)
            out[k], at = _msgpack(buf, at)
        return out, at
    if 0x90 <= b <= 0x9F or b in (0xDC, 0xDD):
        n, at = (b & 0x0F, at + 1) if b <= 0x9F else _count(buf, at, 2 if b == 0xDC else 4)
        out = []
        for _ in range(n):
            x, at = _msgpack(buf, at)
            out.append(x)
        return out, at
    if 0xA0 <= b <= 0xBF or b in (0xD9, 0xDA, 0xDB):
        n, at = (b & 0x1F, at + 1) if b <= 0xBF else _count(buf, at, {0xD9: 1, 0xDA: 2, 0xDB: 4}[b])
        return buf[at : at + n].decode(), at + n
    if b in (0xC4, 0xC5, 0xC6):
        n, at = _count(buf, at, {0xC4: 1, 0xC5: 2, 0xC6: 4}[b])
        return bytes(buf[at : at + n]), at + n
    fixed = {0xC0: (None, 0), 0xC2: (False, 0), 0xC3: (True, 0)}
    if b in fixed:
        return fixed[b][0], at + 1
    fmt = {0xCA: ">f", 0xCB: ">d", 0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q",
           0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q"}.get(b)  # fmt: skip
    if fmt is None:
        raise ValueError(f"asm2kernel: MessagePack type 0x{b:02x} at {at} is not read")
    return struct.unpack_from(fmt, buf, at + 1)[0], at + 1 + struct.calcsize(fmt)


def _count(buf, at, size):
    return int.from_bytes(buf[at + 1 : at + 1 + size], "big"), at + 1 + size


def read_elf(path):
    """{"sections": [...], "symbols": {name: (value, size)}, "functions": {name: value} (the defined STT_FUNC
    symbols), "metadata": {...} or None, "data": bytes}."""
    data = open(path, "rb").read()
    if data[:4] != b"\x7fELF":
        return None
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    secs = []
    for i in range(shnum):
        name, typ, _flags, addr, off, size, link, _info, _align, _ent = struct.unpack_from(
            "<IIQQQQIIQQ", data, shoff + i * shentsize
        )
        secs.append({"name": name, "type": typ, "addr": addr, "off": off, "size": size, "link": link})
    strtab = secs[shstrndx]

    def cstr(sec, at):
        start = sec["off"] + at
        return data[start : data.index(b"\0", start)].decode()

    for s in secs:
        s["name"] = cstr(strtab, s["name"])
    symbols, functions, metadata = {}, {}, None
    for s in secs:
        if s["type"] in (2, 11):  # SYMTAB, DYNSYM
            for k in range(s["size"] // 24):
                st_name, info, _other, shndx, value, size = struct.unpack_from("<IBBHQQ", data, s["off"] + 24 * k)
                if st_name:
                    symbols[cstr(secs[s["link"]], st_name)] = (value, size)
                    if info & 0xF == 2 and shndx:  # STT_FUNC, defined
                        functions[cstr(secs[s["link"]], st_name)] = value
        if s["type"] == 7:  # NOTE
            at, end = s["off"], s["off"] + s["size"]
            while at + 12 <= end:
                namesz, descsz, typ = struct.unpack_from("<III", data, at)
                name = data[at + 12 : at + 12 + namesz].rstrip(b"\0")
                desc = at + 12 + (namesz + 3) // 4 * 4
                if name == b"AMDGPU" and typ == 32:  # NT_AMDGPU_METADATA
                    metadata = _msgpack(data[desc : desc + descsz])[0]
                at = desc + (descsz + 3) // 4 * 4
    return {"sections": secs, "symbols": symbols, "functions": functions, "metadata": metadata, "data": data}


def kernel_meta(elf, func=None):
    """The metadata map of the kernel (by .name or .symbol), or of the only one."""
    kernels = (elf or {}).get("metadata", {}) and elf["metadata"].get("amdhsa.kernels", [])
    for k in kernels or []:
        if func in (k.get(".name"), k.get(".symbol", "").removesuffix(".kd")) or (func is None and len(kernels) == 1):
            return k
    return None


def kernel_descriptor(elf, func):
    """The fields of the 64-byte kernel descriptor <func>.kd that say where the hardware puts what at entry."""
    sym = (elf or {}).get("symbols", {}).get(f"{func}.kd")
    if sym is None:
        return None
    sec = next(s for s in elf["sections"] if s["addr"] <= sym[0] < s["addr"] + s["size"] and s["type"] != 8)
    raw = elf["data"][sec["off"] + sym[0] - sec["addr"] :][:64]
    group, private, kernarg = struct.unpack_from("<III", raw, 0)
    _rsrc3, rsrc1, rsrc2, props, preload = struct.unpack_from("<IIIHH", raw, 44)
    return {"group_segment": group, "private_segment": private, "kernarg_size": kernarg, "rsrc1": rsrc1,
            "rsrc2": rsrc2, "properties": props, "kernarg_preload": preload}  # fmt: skip


def entry_registers(kd):
    """{what: registers} at the kernel entry, from the kernel descriptor (the user SGPRs in their fixed order,
    then the work-group ids; the work-item id in v0)."""
    out, n = {}, 0
    for bit, name, size in ((0, "private_segment_buffer", 4), (1, "dispatch_ptr", 2), (2, "queue_ptr", 2),
                            (3, "kernarg_segment_ptr", 2), (4, "dispatch_id", 2), (5, "flat_scratch_init", 2),
                            (6, "private_segment_size", 1)):  # fmt: skip
        if kd["properties"] >> bit & 1:
            out[name] = (n, size)
            n += size
    user = kd["rsrc2"] >> 1 & 0x1F
    if user > n:
        out["preloaded_kernargs"] = (n, user - n)
    n = user
    for bit, name in ((7, "workgroup_id_x"), (8, "workgroup_id_y"), (9, "workgroup_id_z"), (10, "workgroup_info")):
        if kd["rsrc2"] >> bit & 1:
            out[name] = (n, 1)
            n += 1
    regs = {k: f"s{lo}" if size == 1 else f"s[{lo}:{lo + size - 1}]" for k, (lo, size) in out.items()}
    regs["workitem_id"] = "v0"  # x, or x | y << 10 | z << 20 when more are enabled (gfx90a and later)
    regs["workitem_ids"] = kd["rsrc2"] >> 11 & 3
    return regs


def _entry_sgprs(entry):
    """The SGPRs of entry_registers(...)."""
    return {s for v in entry.values() if isinstance(v, str) for lo, hi in _sgpr_ranges(v) for s in range(lo, hi + 1)}


# --------------------------------------------------------------------------------------------------
# The listing: one function, its blocks, what each instruction reads and writes
# --------------------------------------------------------------------------------------------------


@dataclass
class Ins:
    k: int
    asm: str
    pad: bool
    addr: int = -1
    target: int = None  # index of the instruction a branch goes to
    inst: object = None  # asm2region.Inst
    defs: set = field(default_factory=set)  # (file, number); file also "scc", "vcc", "exec", "m0"
    uses: set = field(default_factory=set)
    control: str = ""  # why FlyDSL's control flow writes it again


_OBJ = re.compile(r"^\s+(\S.*?)\s*//\s*([0-9A-Fa-f]+):\s*([0-9A-Fa-f]{8})\s*(?:[0-9A-Fa-f]{8}\s*)*(?:<([^>]+)>)?\s*$")
_FUNC = re.compile(r"^([0-9a-fA-F]+) <([^>]+)>:\s*$")
_TAIL = re.compile(r"^(s_nop|s_code_end)\b")


# FlyDSL keeps s32 (the stack pointer) and s[100:101] (copies of EXEC; gfx942): a region cannot place a value there
RESERVED_SGPRS = (32, 100, 101)
_SREG = re.compile(r"\bs(\d+)\b|\bs\[(\d+):(\d+)\]")


def _sgpr_ranges(asm):
    for m in _SREG.finditer(asm):
        yield (int(m.group(1)),) * 2 if m.group(1) else (int(m.group(2)), int(m.group(3)))


def _group(ranges, seed):
    """The ranges that overlap seed, closed under overlap: (first, last, alignment); the alignment keeps 64-bit
    operands even and 128-bit and wider ones 4-aligned."""
    group = {seed}
    while True:
        grow = {(a, b) for a, b in ranges if any(a <= d and b >= c for c, d in group)} | group
        if grow == group:
            break
        group = grow
    size = max(b - a + 1 for a, b in group)
    align = 1 if size == 1 else 2 if size == 2 else 4
    lo = min(a for a, _ in group) // align * align
    return lo, max(b for _, b in group), align


def rename_reserved(ins, top=102, keep=()):
    """Move the SGPRs on a reserved one (RESERVED_SGPRS) to registers no line uses, the same in every line, so
    that the regions can place their values. A group moved: the ranges on the reserved register, closed under
    overlap; it keeps its alignment and goes below `top` (the SGPR budget). When no free range takes it, the groups
    in one range are moved out of it first, each to a free place of its own (the range that needs the fewest such
    moves), but never one holding an SGPR of `keep` (the registers the hardware sets at entry); when the free
    places do not take them all, also to the registers the group on the reserved one leaves. The moves made for
    one reserved register are one permutation of the names, made in every line at once. Returns [(old first, old
    last, new first)] in the order applied, or None when no line touches a reserved SGPR."""
    reserved = set(RESERVED_SGPRS)
    ranges = {r for x in ins for r in _sgpr_ranges(x.asm)}

    def used():
        return {s for lo, hi in ranges for s in range(lo, hi + 1)}

    def free(size, align, avoid, left=frozenset()):
        busy = (used() - left) | reserved | avoid
        return next((b for b in range(0, top - size + 1, align) if not busy & set(range(b, b + size))), None)

    def room(size, align, own, left):
        """(base, [(lo, hi, new)]): the range to take and the moves that empty it, the fewest moves first; left:
        the registers of own that the moves may fill."""
        best = None
        for base in range(0, top - size + 1, align):
            span = set(range(base, base + size))
            if span & (reserved | own):
                continue
            occupants, plan, taken = set(), [], (span | own) - left
            for r in ranges:
                if r[0] <= base + size - 1 and r[1] >= base:
                    occupants.add(_group(ranges, r))
            if any(not span >= set(range(lo, hi + 1)) or set(range(lo, hi + 1)) & set(keep) for lo, hi, _ in occupants):
                continue
            for lo, hi, al in sorted(occupants, key=lambda g: (-g[2], g[0])):
                new = free(hi - lo + 1, al, taken, left)
                if new is None:
                    break
                plan.append((lo, hi, new))
                taken |= set(range(new, new + hi - lo + 1))
            else:
                if best is None or len(plan) < len(best[1]):
                    best = (base, plan)
        return best

    def move(steps):
        """Rename the groups of steps at once: where one goes, another of them may have been."""
        nonlocal ranges

        def shift(a):
            return next((base - lo for lo, hi, base in steps if lo <= a <= hi), 0)

        def sub(m):
            a, b = (int(m.group(1)),) * 2 if m.group(1) else (int(m.group(2)), int(m.group(3)))
            d = shift(a)
            if not d:
                return m.group(0)
            return f"s{a + d}" if m.group(1) else f"s[{a + d}:{b + d}]"

        for x in ins:
            x.asm = _SREG.sub(sub, x.asm)
        ranges = {(a + shift(a), b + shift(a)) for a, b in ranges}
        moves.extend(steps)

    moves = []
    for r in sorted(reserved):
        seed = next((x for x in sorted(ranges) if x[0] <= r <= x[1]), None)
        if seed is None:
            continue
        lo, hi, align = _group(ranges, seed)
        if set(range(lo, hi + 1)) & set(keep):
            raise SystemExit(f"asm2kernel: s[{lo}:{hi}] holds the reserved s{r} and a register set at entry")
        own = set(range(lo, hi + 1))
        base, steps = free(hi - lo + 1, align, own), []
        if base is None:
            made = room(hi - lo + 1, align, own, set()) or room(hi - lo + 1, align, own, own - reserved)
            if made is None:
                # more names than places: no one-to-one rename exists, whatever the search
                named, places = len({s for s in used() if s < top or s in reserved}), len(set(range(top)) - reserved)
                why = f": the kernel names {named} SGPRs and the build places {places}" if named > places else ""
                raise SystemExit(f"asm2kernel: s[{lo}:{hi}] holds the reserved s{r} and no SGPR range can take it{why}")
            base, steps = made
        move(steps + [(lo, hi, base)])
    return moves or None


_STOP = re.compile(r"^(s_endpgm\w*|s_branch|s_setpc_b64|s_rfe_b64)\b")  # the control flow does not go on behind it


def _runs_out(rows):
    """The last instruction of rows that is no padding, when the control flow of rows, entered at the first one, can
    go on behind it: it is reached (from line to line and along the branches, not behind an instruction that ends
    the control flow) and does not end the control flow itself. None otherwise: rows end the control flow, what
    stands behind their last such instruction is data, or they hold padding alone, which is no code."""
    last = next((i for i in range(len(rows) - 1, -1, -1) if not _TAIL.match(rows[i][0])), None)
    if last is None or _STOP.match(rows[last][0]):
        return None
    at = {row[1]: i for i, row in enumerate(rows)}
    seen, todo = set(), [0]
    while todo:
        i = todo.pop()
        if i not in seen and i <= last:
            seen.add(i)
            if rows[i][2] in at:
                todo.append(at[rows[i][2]])
            if not _STOP.match(rows[i][0]):
                todo.append(i + 1)
    return rows[last] if last in seen else None


def _no_target(name, row, funcs, what=None):
    """The error of a branch of the function `name` that goes to no instruction of it: where it goes."""
    _asm, addr, t, _words, raw = row
    every = sorted((a, a + 4 * words, asm, f) for f, rows in funcs.items() for asm, a, _t, words, _raw in rows)
    at = next(((a, asm, f) for a, end, asm, f in every if a <= t < end), None)
    if what is None and at is None:
        what = f"where the listing has no instruction (0x{every[0][0]:x} to 0x{every[-1][0]:x}): data or padding"
    elif what is None and at[0] != t:
        what = f"the middle of the instruction at 0x{at[0]:x} (`{at[1]}`) of {at[2]}"
    elif what is None:  # only with the symbol types: in a listing alone what a branch goes to is in its function
        what = f"an instruction of {at[2]} ({at[2]} + 0x{t - funcs[at[2]][0][1]:x}), which is not in {name}"
        what += ": a branch from one function into another is not lifted"
    raise SystemExit(f"asm2kernel: the branch at 0x{addr:x} of {name} (`{raw}`) goes to 0x{t:x}, {what}")


def _no_function(func, funcs, label_of, typed):
    """The error of a function asked for by a name that starts none: what the name is, and the functions there are."""
    if func in label_of and typed:
        what = f"{func} is a label of {label_of[func]} (the code object has no function symbol of that name there)"
    elif func in label_of:
        what = f"{func} is a label of {label_of[func]} (a branch of {label_of[func]} goes to it or across it)"
    else:
        what = f"the listing has no symbol {func}"
    names = ", ".join(f"{f} ({len(rows)} instructions)" for f, rows in funcs.items())
    raise SystemExit(f"asm2kernel: {func} is no function of the listing: {what}. Its functions: {names}")


def read_function(text, func=None, functions=None):
    """(name, [Ins]) of an `llvm-objdump -d` text (the named or the largest function) or of a hotloop.py
    whole-function listing (`@N` behind a branch: the index of its target among the instructions).

    A hand-written code object keeps its local labels as symbols: objdump starts a "function" at each one and
    writes the label as the branch operand. Where a function starts is what the symbol table says: `functions`,
    {name: address} of the code object's function symbols (read_elf), and every other symbol is a label of the
    function in front of it. They count when the listing has a symbol at the address of one of them (it is that
    code object's), and a function has the name of its function symbol: of two symbols at one address objdump
    heads the block with one (a label, even where a function starts) and may write a branch with the other.
    A listing alone has no symbol types, and says this much. A branch stays in its function: a symbol a branch
    goes to from under a symbol in front of it, or across, is a label. Of the others, a symbol the code in front
    cannot run into (_runs_out) starts a function, and one it can run into is a label when a branch goes to it (a
    loop head entered from above). One it can run into that no branch goes to is either (a label entered from
    above alone, or a function behind code that does not return): asked for by name, the function in front has it
    as a label and the symbol is a function of its own; with no name given that is an error when the largest
    function is one of the two. A branch's target is taken from its SOPP encoding (address + 4 + 4 * simm16), and
    a label operand is written as the number, as objdump writes it when the target has no symbol. A branch that
    goes to no instruction of its function, and a name that starts no function, are errors that say what is
    there."""
    heads, rows, targets = [], [], set()  # in the order of the text: (row index, address, symbol), the instructions
    for raw in text.splitlines():
        m = _FUNC.match(raw)
        if m:
            heads.append((len(rows), int(m.group(1), 16), m.group(2)))
            continue
        m = _OBJ.match(raw)
        if m and heads:
            asm, addr, tgt = " ".join(m.group(1).split()), int(m.group(2), 16), None
            said = asm
            if BRANCH.match(asm.split()[0]):
                simm = int(m.group(3), 16) & 0xFFFF
                tgt = addr + 4 + 4 * (simm - 0x10000 if simm & 0x8000 else simm)
                asm = f"{asm.split()[0]} {simm}"
                targets.add(tgt)
            rows.append((asm, addr, tgt, len(raw[m.start(3) :].split("<")[0].split()), said))
    starts = {}  # address: the function symbols there
    for f, addr in (functions or {}).items():
        starts.setdefault(addr, []).append(f)
    typed = any(addr in starts for _k, addr, _sym in heads)
    ends = [k for k, _addr, _sym in heads[1:]] + [len(rows)]
    inside = set()  # a listing alone: the symbols (their index in heads) a branch goes to from in front, or across
    if not typed:
        under = {row[1]: n for n, (k, _addr, _sym) in enumerate(heads) for row in rows[k : ends[n]]}
        for row in rows:
            if row[2] in under:
                lo, hi = sorted((under[row[1]], under[row[2]]))
                inside.update(range(lo + 1, hi + 1))
    # funcs: the rows of each function; label_of: the function of each label; maybe: the symbols the code in front
    # can run into and nothing else refers to (the last instruction of that code); alias: the function symbols of
    # one address beside the one the function is filed under; run: the rows since the last sure start of a function
    funcs, label_of, maybe, alias, cur, run = {}, {}, {}, {}, None, []
    for n, (k, addr, sym) in enumerate(heads):
        if typed and addr in starts:
            if sym not in starts[addr]:
                sym = min(starts[addr])  # objdump heads the function with a label at its first instruction
            alias.update({f: sym for f in starts[addr]})
        out = None if typed or n in inside else _runs_out(run)
        if cur is None or (addr in starts if typed else n not in inside and not (out and addr in targets)):
            if out:
                maybe[sym] = out
            else:
                run = []
            cur, name = funcs.setdefault(sym, []), sym
        else:
            label_of[sym] = name
        cur.extend(rows[k : ends[n]])
        run += rows[k : ends[n]]
    if funcs:
        order = list(funcs)
        whole, behind = {}, None  # the rows of each function with the symbols its code can run into as its labels
        for f in reversed(order):
            whole[f] = funcs[f] + (whole[behind] if behind in maybe else [])
            behind = f
        if func is None:
            name = max(order, key=lambda f: len(whole[f]))
            behind = dict(zip(order, order[1:])).get(name)
            if behind in maybe:
                _asm, at, _t, _words, said = maybe[behind]
                raise SystemExit(
                    f"asm2kernel: the listing alone does not say whether {behind} is a label of {name} or the next "
                    f"function: the code of {name} can run into it (behind 0x{at:x} `{said}`), and no branch goes to "
                    f"it or across it. --func {name} reads {behind} as a label of {name}, --func {behind} as a "
                    "function of its own; lift --meta <the code object> has the symbol types"
                )
        elif alias.get(func, func) in funcs:
            name = func
        else:
            _no_function(func, funcs, label_of, typed)
        rows = whole[alias.get(name, name)]
        by_addr = {row[1]: i for i, row in enumerate(rows)}
        ins = [Ins(i, row[0], A.is_wait(row[0]) or A.is_nop(row[0]), row[1]) for i, row in enumerate(rows)]
        for x, row in zip(ins, rows):
            if row[2] is not None:
                if row[2] not in by_addr:
                    _no_target(name, row, funcs)
                x.target = by_addr[row[2]]
    else:  # a hotloop.py listing
        name = (re.search(r"function=(\S+)", text) or re.match("(.*)", "")).group(1) or "kernel"
        ins, real = [], []
        for raw in text.splitlines():
            t = raw.strip()
            if not t or t.startswith("#"):
                continue
            pad = t.startswith("~")
            t = " ".join(t.lstrip("~").split())
            ins.append(Ins(len(ins), t, pad))
            if not pad:
                real.append(len(ins) - 1)
        for x in ins:
            m = re.search(r"\s@(\d+)$", x.asm)
            if m:
                x.asm = x.asm[: m.start()]
                x.target = real[int(m.group(1))]
    while ins and _TAIL.match(ins[-1].asm):  # the padding behind the last instruction
        ins.pop()
    for x in ins:
        if x.target is not None and x.target >= len(ins):
            if funcs:
                _no_target(name, rows[x.k], funcs, "the padding behind the last instruction of the function")
            raise SystemExit(f"asm2kernel: the branch at line {x.k} (`{x.asm}`) goes to the padding behind the last "
                             "instruction of the listing")  # fmt: skip
    return name, ins


_SPECIAL_UNIT = {"vcc": "vcc", "vcc_lo": "vcc", "vcc_hi": "vcc", "exec": "exec", "exec_lo": "exec",
                 "exec_hi": "exec", "m0": "m0", "scc": "scc"}  # fmt: skip
_MEMORY = re.compile(r"^(buffer_|global_|flat_|scratch_|ds_|s_load|s_buffer_|s_store|s_barrier|s_sleep|s_set|s_send)")


def def_use(x):
    """What an instruction writes and reads, as 32-bit registers and the special registers by name."""

    def units(r):
        if isinstance(r, A.Reg):
            return {(r.file, 0)} if r.file in A.CARRIED else set(r.units())
        if isinstance(r, A.Special) and r.name in _SPECIAL_UNIT:
            return {(_SPECIAL_UNIT[r.name], 0)}
        return set()

    inst = x.inst
    if inst.kind == "mi":
        x.defs = {u for d, _ in inst.defs for u in units(d)} | {(w, 0) for w in inst.writes}
        x.uses = {u for a in inst.args for u in units(a) if u not in inst.unread} | {(r, 0) for r in inst.reads}
        return
    if inst.kind != "gap":
        return
    mnemonic, optext, _mods = A.split_asm(x.asm)
    ops = [A.parse_operand(t) for t in optext]
    found = [units(o) for o in ops]
    if BRANCH.match(mnemonic):
        flag = re.match(r"s_cbranch_(scc|vcc|exec)", mnemonic)
        x.uses = {(flag.group(1), 0)} if flag else set()
    elif "saveexec" in mnemonic:
        x.defs = (found[0] if found else set()) | {("exec", 0), ("scc", 0)}
        x.uses = set().union(*found[1:]) | {("exec", 0)}
    elif re.match(r"^(s_cmp|s_bitcmp)", mnemonic):
        x.defs, x.uses = {("scc", 0)}, set().union(*found)
    elif re.match(r"^v_cmpx?_", mnemonic):
        x.defs = (found[0] if found else set()) | ({("exec", 0)} if mnemonic.startswith("v_cmpx") else set())
        x.uses = set().union(*found[1:])
    elif A._NO_DEF.match(mnemonic) or not found:
        x.uses = set().union(*found) if found else set()
    else:
        x.defs, x.uses = found[0], set().union(*found[1:])
        if mnemonic.startswith("s_"):
            x.defs |= {("scc", 0)}
        if re.match(r"^(s_cselect|s_addc|s_subb|s_cbranch_scc)", mnemonic):
            x.uses |= {("scc", 0)}
        if re.match(r"^v_(cndmask_b32_e32|addc|subb)", mnemonic):
            x.uses |= {("vcc", 0)}
        if inst.gap and ctl_code(x) is None and C.carry_code(x.asm) is None:
            # a line the lifter refused and no FlyDSL form takes: the author writes it, and that the first operand
            # is its only result is a guess (v_swap_b32, v_permlane16_swap read it too): every operand counts as
            # read, so that no producer of one looks dead
            x.uses |= set().union(*found)
        if mnemonic.startswith("s_cmov"):
            # a conditional move (the lifter refuses it: asm2region `_cmov_gap`) reads SCC and writes none, and
            # where SCC is 0 its destination keeps its value: it reads it. Counted as a write alone, the line that
            # wrote the destination in front of it would be dead
            x.defs = x.defs - {("scc", 0)}
            x.uses = x.uses | x.defs | {("scc", 0)}


@dataclass
class Block:
    id: int
    lo: int
    hi: int  # one past the last instruction
    succ: list = field(default_factory=list)
    live_in: set = field(default_factory=set)
    live_out: set = field(default_factory=set)

    @property
    def name(self):
        return f"B{self.id:02d}"


def cut_blocks(ins):
    """Blocks: a new one at every branch target, behind every branch and s_endpgm, behind every EXEC write
    (the masked code of a per-lane `if` without a branch is a block) and at an EXEC restore (the join)."""
    leaders = {0}
    for x in ins:
        op = x.asm.split()[0]
        if is_branch(x) or op in ENDS:
            leaders.add(x.k + 1)
            if x.target is not None:
                leaders.add(x.target)
        elif restores_exec(x.asm):
            leaders.add(x.k)
        elif writes_exec(x.asm):
            leaders.add(x.k + 1)
    starts = sorted(k for k in leaders if k < len(ins))
    blocks = [Block(i, s, (starts + [len(ins)])[i + 1]) for i, s in enumerate(starts)]
    at = {b.lo: b.id for b in blocks}
    for b in blocks:
        last = next((x for x in reversed(ins[b.lo : b.hi]) if not x.pad), None)
        op = last.asm.split()[0] if last else ""
        nxt = [b.id + 1] if b.id + 1 < len(blocks) else []
        if op == "s_branch":
            b.succ = [at[last.target]]
        elif op.startswith("s_cbranch"):
            b.succ = nxt + [at[last.target]]
        elif op in ("s_setpc_b64", "s_swappc_b64"):
            b.succ = list(range(len(blocks)))  # an address computed at run time: any block
        elif op != "s_endpgm":
            b.succ = nxt
    return blocks


_LIVE_END = set()  # the registers live at the end of the kernel (see lift_pass: the entry's undef words a kill names)


def _liveness(ins, blocks, counted, partial=()):
    """live_in / live_out per block, counting the uses of the instructions `counted` says yes to. In the blocks
    `partial` (they run with only some lanes of the code around them: the arm of a per-lane if, the body of a
    per-lane loop, a block under a computed EXEC) a vector register write keeps the other lanes' value, so it
    does not end the value in front of it."""
    use, kill = {}, {}
    for b in blocks:
        u, d = set(), set()
        for x in ins[b.lo : b.hi]:
            if counted(x):
                u |= x.uses - d
            d |= x.defs
        use[b.id] = u
        kill[b.id] = {w for w in d if w[0] not in ("v", "a")} if b.id in partial else d
    for b in blocks:
        b.live_in, b.live_out = set(), set()
    changed = True
    while changed:
        changed = False
        for b in reversed(blocks):
            out = set().union(*[blocks[s].live_in for s in b.succ]) if b.succ else set(_LIVE_END)
            new = use[b.id] | (out - kill[b.id])
            if new != b.live_in or out != b.live_out:
                b.live_in, b.live_out, changed = new, out, True


_EXEC_PAIR_CMP = re.compile(r"^v_cmp\w*_e64 s\[\d+:\d+\],")


def find_control(ins, blocks, scc_ok=None):
    """Mark what FlyDSL writes again: branches, s_endpgm, EXEC writes and reads, and (the largest such set) every
    compare or lane-mask operation without side effects none of whose results anything else reads, which FlyDSL
    runs in its place (asm2kernel_cfg.ctl_code). scc_ok: the blocks whose branch on SCC a FlyDSL if or loop takes
    as its condition, with all lanes of the if on: there the compare in front of the branch, in the same block,
    stays in the region (its SCC a region result); elsewhere (across blocks, in a dispatch arm, under a computed
    EXEC) the compare is a control line, because a kept SCC cannot be a phi or an ordinary value."""
    scc_ok = set(range(len(blocks))) if scc_ok is None else set(scc_ok)
    block_of = {x.k: b.id for b in blocks for x in ins[b.lo : b.hi]}
    for x in ins:
        op = x.asm.split()[0]
        if is_branch(x) or op in ENDS:
            x.control = "branch"
        elif op == "s_getpc_b64":
            x.control = "pc"
        elif writes_exec(x.asm) or ("exec", 0) in x.uses and not x.pad and x.inst.kind == "gap":
            x.control = "exec"
    # Candidates: what computes a flag or a lane mask and has a FlyDSL form. Not a lane-mask compare into an SGPR
    # pair that `s_mov_b64 exec, <pair>` reads (a block run under the mask, maybe several): as a FlyDSL compare,
    # LLVM computes it again at each masked block, from operands the code between has written again ("overlap");
    # kept in its region, the mask is a value LLVM cannot recompute.
    exec_pairs = {m.group(1) for x in ins if (m := re.match(r"^s_mov_b64 exec, (s\[\d+:\d+\])$", x.asm))}
    cand = {
        x.k
        for x in ins
        if not x.control
        and not x.pad
        and x.defs
        and _FLAG_OPS.match(x.asm)
        and not (x.inst.kind == "mi" and x.inst.side_effects)
        and x.inst.kind in ("mi", "gap")
        and ctl_code(x) is not None
        and not (x.inst.kind == "mi" and _EXEC_PAIR_CMP.match(x.asm) and x.asm.split()[1][:-1] in exec_pairs)
        # a VALU compare into an SGPR pair stays in its region, placed; the control line that
        # reads it takes the pair as a mask (fx.rocdl.lane_in_mask: no instruction). As a control line its
        # result is a lane mask that the register plan cannot place, and LLVM puts it where a placed value is.
        and not _kept_compare(ins, blocks, block_of, x)
    }

    def same_block_scc(x):
        b = blocks[block_of[x.k]]
        return b.id in scc_ok and any(("scc", 0) in y.defs for y in ins[b.lo : x.k])

    def reads(x):  # whose uses count: the code of the regions and the SCC branches a FlyDSL form takes
        return not x.control or x.asm.startswith("s_cbranch_scc") and same_block_scc(x)

    while True:
        _liveness(ins, blocks, lambda x: reads(x) and x.k not in cand)
        keep = set()
        for b in blocks:
            live = set(b.live_out)
            for x in reversed(ins[b.lo : b.hi]):
                if x.k in cand and x.defs & live:
                    keep.add(x.k)
                live -= x.defs
                if reads(x) and (x.k not in cand or x.k in keep):
                    live |= x.uses
        if not keep:
            break
        cand -= keep
    for k in cand:
        ins[k].control = "read only by control"
    # A flag kept in a region is read by its branch only. One a control line reads (s_cselect_b64 of SCC, a mask
    # operation of VCC) has to be a control line too: FlyDSL code cannot read the SCC of a kept instruction.
    changed = True
    while changed:
        changed = False
        for b in blocks:
            for x in ins[b.lo : b.hi]:
                if not x.control or x.pad or is_branch(x):
                    continue
                for flag in {u for u in x.uses if u[0] in ("scc", "vcc")}:
                    w = next((y for y in reversed(ins[b.lo : x.k]) if flag in y.defs), None)
                    if w is not None and not w.control and ctl_code(w) is not None and not w.defs - {flag, ("scc", 0)}:
                        w.control, changed = "read only by control", True
    # VCC read in a later block than its writer (the reader is the lifter's "register-carry", a select in the
    # glue): the writer becomes a control line, so that the mask is a value in env; kept in a region, its VCC
    # result could not be read by FlyDSL code ("has a use that cannot read it from VCC").
    preds = {b.id: [p.id for p in blocks if b.id in p.succ] for b in blocks}
    for b in blocks:
        for x in ins[b.lo : b.hi]:
            if x.control or x.pad or ("vcc", 0) not in x.uses or any(("vcc", 0) in y.defs for y in ins[b.lo : x.k]):
                continue
            c, w, seen = b.id, None, set()
            while w is None and c not in seen and len(preds[c]) == 1:  # the writer on the one path in
                seen.add(c)
                c = preds[c][0]
                w = next((y for y in reversed(ins[blocks[c].lo : blocks[c].hi]) if ("vcc", 0) in y.defs), None)
            if w is not None and not w.control and ctl_code(w) is not None and not w.defs - {("vcc", 0), ("scc", 0)}:
                w.control = "read only by control"


def _kept_compare(ins, blocks, block_of, x):
    """A VALU compare into an SGPR pair whose result only a later block reads (the mask of
    a per-lane if far behind): it stays in its region, placed. As a control line its result is a lane mask that
    the register plan cannot place, LLVM puts it where it likes, on a placed value that is live across it (a
    `v_cmp_* <pair>, 0, <vgpr>` read many blocks later went to another pair and moved the scalar load that wrote a
    word of that pair). The control line that reads it takes the pair as a mask (fx.rocdl.lane_in_mask: no
    instruction).
    Also when a line of its block reads it, if a later block reads it too: an unplaced mask live across the regions
    behind it holds a pair LLVM picks (an eq compare in s[0:1] that a later block writes again)."""
    if not re.match(r"^v_cmp_\w+_e64 s\[\d+:\d+\], ", x.asm):
        return False
    b = blocks[block_of[x.k]]
    later = ins[x.k + 1 : b.hi]
    if any(y.defs & x.defs for y in later):
        return False
    return not any(y.uses & x.defs for y in later) or bool(x.defs & b.live_out)


_FLAG_OPS = re.compile(r"^(v_cmpx?_|s_cmp|s_bitcmp|s_\w+_b64 |s_cselect_b64)")


# --------------------------------------------------------------------------------------------------
# lift: blocks -> regions -> skeleton
# --------------------------------------------------------------------------------------------------


def reg_text(units):
    """'v0,v1,s[2:3]' style list of (file, number) units of v/s/a registers."""
    return ",".join(f"{f}{n}" for f, n in sorted(units) if f in ("v", "s", "a"))


def word_keys(units):
    return sorted((f"{f}{n}" for f, n in units if f in ("v", "s", "a")), key=lambda w: (w[0], int(w[1:])))


def _sink_control(lines):
    """The block with a compare or mask control line moved down when the cut it makes where it stands separates a
    flag from its reader: VCC or SCC written by a lifted line in front of it and read by one behind it (LLVM put
    the loop's `s_cmp_lg_u64` between `s_and_b64 vcc, ...` and the `v_addc_co_u32 ..., vcc` that reads it). A
    region cannot hand a flag to the next region (the writer is kept with no result used, the reader is a
    register carry), so the control line goes behind the last such reader, if none of the lines it passes reads
    its result or writes its operands or results. Elsewhere it stays where it stood (moved, its FlyDSL code runs
    at another place than in the listing)."""
    out = list(lines)
    for i in range(len(out) - 1, -1, -1):
        x = out[i]
        if x.control != "read only by control" or x.pad:
            continue
        need = _flag_reader_behind(out, i)
        if need is None:
            continue
        j = i
        while j < need:
            y = out[j + 1]
            if y.control or y.defs & (x.uses | x.defs) or y.uses & x.defs:
                break
            j += 1
        if j == need:
            out[i : j + 1] = out[i + 1 : j + 1] + [x]
    return out


def _reaching(ins, blocks, unit):
    """reach(k): the lines whose write of `unit` reaches line k with no other write of it between ("entry": the
    value the kernel starts with)."""
    preds = {b.id: [] for b in blocks}
    for b in blocks:
        for s in b.succ:
            preds[s].append(b.id)
    last = {b.id: next((x.k for x in reversed(ins[b.lo : b.hi]) if unit in x.defs), None) for b in blocks}
    inn = {b.id: ({"entry"} if b.id == 0 else set()) for b in blocks}
    changed = True
    while changed:
        changed = False
        for b in blocks:
            new = ({"entry"} if b.id == 0 else set()).union(
                *[{last[p]} if last[p] is not None else inn[p] for p in preds[b.id]]
            )
            if new != inn[b.id]:
                inn[b.id], changed = new, True
    block_of = {x.k: b for b in blocks for x in ins[b.lo : b.hi]}

    def reach(k):
        b = block_of[k]
        w = next((x.k for x in reversed(ins[b.lo : k]) if unit in x.defs), None)
        return {w} if w is not None else set(inn[b.id])

    return reach


def _read_on(ins, blocks, k, unit, behind=False):
    """Whether a line from line k on (behind it: k left out) reads `unit` before a line writes it, on some way."""
    b = next(b for b in blocks if b.lo <= k < b.hi)
    todo, seen = [(b, k + 1 if behind else k)], set()
    while todo:
        b, lo = todo.pop()
        for y in ins[lo : b.hi]:
            if unit in y.uses:
                return True
            if unit in y.defs:
                break
        else:
            for s in b.succ:
                if s not in seen:
                    seen.add(s)
                    todo.append((blocks[s], blocks[s].lo))
    return False


def m0_fixups(ins, blocks, partial=(), cuts=()):
    """M0 that a region reads before it writes it: M0, SCC and VCC are no live-ins of a region (each region gets
    its operands from placed registers), so the value M0 has there is written into it again by a line in front
    of the reader, in the reader's region. When every write of M0 that reaches the reader is the same line, of
    sources that are still the same there (constants, SGPRs no line writes on the way; `s_mov_b32 m0, X`,
    `s_add_u32 m0, 0, <sgpr>`), that write is moved in front of the reader: the line as written, at another place
    (an `mir` carries M0 only inside one block). One that writes SCC only where SCC is dead behind the write and
    in front of the reader.
    Otherwise (M0 counted up in a loop, other values on other ways in) the writes that reach it write a free
    SGPR S instead of M0 (`s_add_u32 m0, m0, 0x100` -> `s_add_u32 S, S, 0x100`), and every reader of their
    value gets `s_mov_b32 m0, S` in front (a region can read M0 only as the implicit operand of the instruction
    that needs it; written into M0 and read as a value it is an unplaced result).
    A write of M0 that nothing in its own region reads then has no effect there (the region check refuses it as
    a write for no reader): it is left out.
    A region is a part of a block as `_split` cuts it, with `cuts` (dead_cuts): the parts `_parts` lifts.
    Returns ({k: line in front of line k}, {k: what stands instead of line k, None: left out}, [what was done
    or left]); the uses and writes of the lines get X / S, a reader given M0 in its region does not read it from
    outside (no layout carries M0 for it), and the liveness is computed again."""
    m0, scc = ("m0", 0), ("scc", 0)
    pre, repl, notes = {}, {}, []
    reach_m0 = _reaching(ins, blocks, m0)
    reach_s, again, shadowed, shadowed_readers = {}, set(), set(), set()
    order, part = [], {}  # the lifted lines part by part (None: a cut); line -> the lines behind it in its part
    for b in blocks:
        for kind, what in _split(_sink_control(ins[b.lo : b.hi]), cuts):
            cur = []
            for x in what if kind == "lines" else []:
                if x.pad:
                    continue
                order.append(x)
                for y in cur:
                    part[y].append(x)
                part[x.k], cur = [], cur + [x.k]
            order.append(None)

    def mi(k):
        return ins[k].inst is not None and ins[k].inst.kind == "mi"

    wrote = False  # M0 written in the part (the region) so far
    for x in order:
        if x is None:
            wrote = False  # a control line, a cut or the end of the block: a new region behind it
            continue
        if m0 in x.uses and not wrote and mi(x.k):
            ws = reach_m0(x.k)
            if "entry" in ws or not ws:
                notes.append(f"'{x.asm}' reads M0 that is not written on every way in: left as it is")
            elif not all(mi(w) for w in ws):
                notes.append(f"'{x.asm}' reads M0 that a line no region holds wrote: left as it is")
            else:
                w0 = ins[min(ws)]
                scc_dead = scc not in w0.defs or not (
                    _read_on(ins, blocks, x.k, scc) or any(_read_on(ins, blocks, w, scc, behind=True) for w in ws)
                )
                if (
                    {ins[w].asm for w in ws} == {w0.asm}
                    and m0 not in w0.uses
                    and not w0.defs - {m0, scc}
                    and all(f == "s" for f, _n in w0.uses)
                    and all(
                        _reaching_cached(reach_s, ins, blocks, u)(x.k) == _reaching_cached(reach_s, ins, blocks, u)(w)
                        for u in w0.uses
                        for w in ws
                    )
                    and scc_dead
                ):
                    pre[x.k] = w0.asm
                    x.uses |= w0.uses
                else:
                    shadowed |= ws
                if x.k in pre:
                    again |= ws
                    wrote = True
        if m0 in x.defs:
            wrote = True
    if shadowed:
        # every write that reaches a reader of a shadowed write is shadowed too
        changed = True
        while changed:
            changed = False
            for x in (y for y in order if y is not None and m0 in y.uses):
                ws = reach_m0(x.k)
                if ws & shadowed and not ws <= shadowed:
                    if "entry" in ws or not all(mi(w) for w in ws - {"entry"}):
                        notes.append(f"'{x.asm}': M0 not written by a region on some way in, no copy kept")
                        shadowed -= ws
                    else:
                        shadowed |= ws
                        changed = True
        s = _free_sgpr(ins)
        if s is None:
            notes.append(f"no SGPR is free for a copy of M0: {len(shadowed)} write(s) left as they are")
            shadowed = set()
        sreg, state = f"s{s}", None  # state: M0 holds the copy (in the part, since the last line put it there)
        known = {x.k: reach_m0(x.k) for x in order if x is not None and m0 in x.uses}  # before the writes change
        for x in order:
            if x is None:
                state = None
                continue
            reads = x.k in known and known[x.k] <= shadowed and bool(shadowed)
            if x.k in shadowed:
                mnemonic, ops, mods = A.split_asm(x.asm)
                ops = [sreg if o == "m0" and (i == 0 or reads) else o for i, o in enumerate(ops)]
                repl[x.k] = " ".join([mnemonic, ", ".join(ops)] + mods)
                x.defs = (x.defs - {m0}) | {("s", s)}
                if reads:
                    x.uses = (x.uses - {m0}) | {("s", s)}
                state = None
                notes.append(f"'{x.asm}' writes the copy of M0 instead: '{repl[x.k]}'")
            elif reads:
                pre.pop(x.k, None)
                shadowed_readers.add(x.k)
                if state != "copy":
                    pre[x.k] = f"s_mov_b32 m0, {sreg}"
                    notes.append(f"'{pre[x.k]}' in front of '{x.asm}' (the copy of M0)")
                x.uses |= {("s", s)}
                state = "copy"
            elif m0 in x.defs:
                state = None
    for k in sorted(pre):
        if not pre[k].startswith("s_mov_b32 m0, s") or k not in shadowed_readers:
            notes.append(f"'{pre[k]}' in front of '{ins[k].asm}'")
    for w in sorted(again - shadowed):  # a write whose readers all write M0 again: read in its own region?
        read = False
        for y in part[w]:
            if m0 in y.uses or y.k in pre:
                read = m0 in y.uses and y.k not in pre
                break
            if m0 in y.defs:
                break
        if not read:
            repl[w] = None
            notes.append(f"'{ins[w].asm}' left out: no line of its region reads M0 behind it")
    for k in set(pre) | shadowed_readers:
        # M0 comes from the line written in front of it in its own region (or from the copy an earlier reader
        # of the region put there): it is not live into the region, and no layout carries it
        ins[k].uses = ins[k].uses - {m0}
    if pre or repl:
        _liveness(ins, blocks, lambda x: True, partial)
    return pre, repl, notes


def _reaching_cached(cache, ins, blocks, unit):
    if unit not in cache:
        cache[unit] = _reaching(ins, blocks, unit)
    return cache[unit]


def _free_sgpr(ins):
    """An SGPR no line of the function names (not s32: FlyDSL's stack pointer), or None."""
    used = {n for x in ins for f, n in x.defs | x.uses if f == "s"}
    return next((n for n in range(100) if n not in used and n not in RESERVED_SGPRS), None)


def _m0_line(x, asm):
    """A line the M0 fix-up writes (`s_mov_b32 m0, X`, a write of M0 moved in front of its reader, `s_mov_b32 S,
    m0`) next to line x of the listing."""

    def units(text):
        if text == "m0":
            return {("m0", 0)}
        r = A.parse_operand(text)
        return set(r.units()) if isinstance(r, A.Reg) else set()

    mnemonic, ops, _mods = A.split_asm(asm)
    scc = set() if mnemonic.startswith("s_mov") else {("scc", 0)}
    return Ins(x.k, asm, False, x.addr, defs=units(ops[0]) | scc, uses=set().union(*(units(o) for o in ops[1:])))


def _flag_reader_behind(out, i):
    """The index of the last lifted line behind out[i] that reads a flag a lifted line in front of it wrote
    (and out[i] does not write), or None."""
    seen, flags = set(), set()
    for y in reversed(out[:i]):  # the nearest writer of each flag in front
        for f in (("vcc", 0), ("scc", 0)):
            if f in y.defs and f not in seen:
                seen.add(f)
                if not y.control and not y.pad:
                    flags.add(f)
    live, last = flags - out[i].defs, None
    for j in range(i + 1, len(out)):
        y = out[j]
        if not live:
            break
        if not y.pad and not y.control and y.uses & live:
            last = j
        live -= y.defs
    return last


def _split(lines, cuts=()):
    """The lines of a block (in `_sink_control` order) as [("lines", [Ins]) | ("ctl", Ins)]: cut at every control
    line, and in front of each line of `cuts` (dead_cuts) that has a lifted line in front of it. This is the one
    place that says where a region ends: `_parts` makes the regions from it, and `m0_fixups` asks it which lines
    share a region (M0 is carried from its write to its reader only inside one). A line the M0 fix-up wrote in
    front of line k carries k: the cut at k is in front of that line, not between the two."""
    seq, cur, last = [], [], None
    for x in lines:
        if x.control and not x.pad:
            seq.append(("lines", cur))
            seq.append(("ctl", x))
            cur = []
        else:
            if x.k in cuts and x.k != last and any(not y.pad for y in cur):
                seq.append(("lines", cur))
                cur = []
            cur.append(x)
        last = x.k
    seq.append(("lines", cur))
    return seq


def _parts(ins, b, manual, m0=None, cuts=()):
    """The block as [("lines", [Ins]) | ("ctl", Ins)] in listing order: it is cut at every run of control lines
    that has lifted lines in front of it and behind it, so that the FlyDSL code of a control line runs where the
    line stood (its operands as they are there, its result before the lines that read it), and in front of each
    line of `cuts` (dead_cuts): `_split`."""
    pre, repl = m0 or ({}, {})
    lines = []
    for x in _sink_control(ins[b.lo : b.hi]):  # with the M0 lines of m0_fixups
        lines += [_m0_line(x, pre[x.k])] if x.k in pre else []
        if x.k not in repl:
            lines.append(x)
        elif repl[x.k] is not None:
            lines.append(replace(x, asm=repl[x.k]))
    out, pads = [], []
    for kind, what in _split(lines, cuts):  # waits and nops between control lines go with the lifted lines behind
        if kind == "ctl":
            out.append((kind, what))
        elif any(not x.pad for x in what):
            out.append(("lines", pads + what))
            pads = []
        else:
            pads += what
    if pads:
        last = next((i for i in range(len(out) - 1, -1, -1) if out[i][0] == "lines"), None)
        if last is not None:
            out[last] = ("lines", out[last][1] + pads)
    parts = [what for kind, what in out if kind == "lines"]
    names = [b.name] if len(parts) == 1 else [f"{b.name}{chr(ord('a') + i)}" for i in range(len(parts))]
    named, i = [], 0
    for kind, what in out:
        if kind == "lines":
            named.append(("lines", (names[i], what, "check")))
            i += 1
        else:
            named.append((kind, what))
    for first, last in manual.get(b.name, []):  # lifted lines first..last of the block as a manual region
        real = [x for kind, w in named if kind == "lines" for x in w[1] if not x.pad]
        lo, hi = real[first].k, real[last].k
        res = []
        for kind, w in named:
            if kind == "lines" and any(lo <= x.k <= hi for x in w[1]):
                name, lines, _m = w
                for suffix, sel, mode in (("a", lambda k: k < lo, "check"), ("m", lambda k: lo <= k <= hi, "assist"),
                                          ("z", lambda k: k > hi, "check")):  # fmt: skip
                    sub = [x for x in lines if sel(x.k)]
                    if any(not x.pad for x in sub):
                        res.append(("lines", (name + suffix, sub, mode)))
            else:
                res.append((kind, w))
        named = res
    return named


PIECE_MODES = ("assist",)


def piece_modes(spec):
    """{region: mode} from --piece-mode "B00=assist,B09a=assist"."""
    out = {}
    for item in filter(None, (spec or "").split(",")):
        name, _, mode = item.strip().partition("=")
        if mode == "manual-keep":  # the value before "assist"
            raise SystemExit(f"asm2kernel: --piece-mode {item.strip()} is gone. Write:\n    --piece-mode {name}=assist")
        if mode not in PIECE_MODES:
            raise SystemExit(f"asm2kernel: --piece-mode {item}: the mode is one of {', '.join(PIECE_MODES)}")
        out[name] = mode
    return out


def _piece_mode(part, modes):
    """The --piece-mode keys that name this block part or one of its pieces (part_p<k>)."""
    return {k for k in modes if k == part or re.fullmatch(re.escape(part) + r"_p\d+", k)}


def _listing_name(a):
    """The listing as the generated files name it: its file name, without the directory it stands in."""
    return "standard input" if a.listing == "-" else os.path.basename(a.listing)


def lift_block(a, ins, b, outdir, manual, part_live, m0=None):
    """Lift one block with asm2region.py: [(kind, what)] in listing order, kind "region" (a generated module),
    "ctl" (a control line, FlyDSL runs it where it stands), "hand" (a line no one could write), "skip_if" (a region
    the bracketed s_setvskip skips: (name, sreg, bit)). part_live gets the layout live behind each region."""
    named = _tail_out(_parts(ins, b, manual, m0, getattr(a, "dead_cuts", ())), a)
    items = []
    for i, (kind, w) in enumerate(named):
        if kind == "ctl":
            items.append(("ctl", w))
            continue
        live = set(b.live_out)
        for kind2, w2 in reversed(named[i + 1 :]):
            for x in reversed(w2[1] if kind2 == "lines" else w2 if kind2 == "tail" else [w2]):
                live = (live - x.defs) | x.uses
        if kind == "tail":
            items += _tail_rewrites(w, live, A._OPLISTS[a.oplist])
            continue
        name, lines, mode = w
        keep = _piece_mode(name, a.piece_modes)
        if keep:
            a.piece_modes_used |= keep
            mode = "assist"  # asm2region --compiler assist: every instruction kept as written
        part_live[name] = _layout_of(live)
        kept = getattr(a, "kept_dead", {})
        live |= {w for x in lines if x.k in kept for w in kept[x.k]}  # dead_lines: a use behind the region

        def lift_part(lines):
            listing = os.path.join(outdir, f"{name}.lst")
            with open(listing, "w") as fh:
                fh.write(f"# {b.name} of {_listing_name(a)}: control lines left out\n")
                fh.writelines(("~ " if x.pad else "") + x.asm + "\n" for x in lines)
            flags = "".join(f",{f}" for f in ("scc", "vcc") if (f, 0) in live)  # a branch or control line behind
            argv = [listing, "--out", outdir, "--name", name, "--arch", a.arch, "--oplist", a.oplist,
                    "--live-out", reg_text(live) + flags, "--compiler", mode]  # fmt: skip
            # a check region gets the waits and nops the compiler needs (listed in its report); a --manual piece
            # is a plain manual region, not kept as written
            argv += ["--hazards", "fix"] if mode == "check" else [] if keep else ["--plain-manual"]
            if a.test_kernels:
                argv.append("--test-kernel")
            with contextlib.redirect_stdout(io.StringIO()):
                A.main(argv)
            return json.load(open(os.path.join(outdir, f"{name}_report.json")))

        rep = lift_part(lines)
        drop = _nops_in_front_of_glue(lines, rep)
        if drop:
            lines = [x for k, x in enumerate(lines) if k not in drop]
            rep = lift_part(lines)

        def hand(g):  # an unwritten line: by hand where it stands; an s_setvskip bracket is the if around a piece
            if g.get("reason") == "vskip":
                return []
            if g.get("reason") == "vgpr-index" and g.get("rewrite") and "TODO" not in g["rewrite"]:
                after = set(live)  # (M0 live behind the line: `on`'s write of it is kept)
                for x in reversed(lines[g["k"] + 1 :]):
                    after = (after - x.defs) | x.uses
                return [("vgpr", (g, ("m0", 0) in after))]
            if g["asm"] == "s_trap 2" and lines[g["k"]].k == 0 and getattr(a, "preload_prologue", False):
                return [("glue", "# s_trap 2 and the s_nop behind it: the kernarg-preload compatibility prologue (the "
                         "firmware starts a preloading kernel 256 bytes in); LLVM writes its own")]  # fmt: skip
            code = C.carry_code(g["asm"]) if g.get("reason") == "register-carry" else None
            if code:
                return [("glue", code)]
            text = f"{g['asm']}   [{g['reason']}]"
            rw = C.usable_rewrite(g.get("rewrite"), b.id in a.masked)
            return [("rewrite", (g["asm"], rw))] if rw and not _HALF_MOV.match(text) else [("hand", text)]

        if "pieces" not in rep:
            # unwritten lines in front of or behind the region (not cuts): by hand, where they stand
            control = {c["k"] for c in rep["loop_control"]}
            edge = [g for g in rep["gaps"] if g["k"] not in control]
            written = [k for k, x in enumerate(lines) if not x.pad and k not in {g["k"] for g in edge}]
            if not written:  # no line of the part is written: no region, every line where it stands
                items += [h for g in edge for h in hand(g)]
                continue
            first = min(written)
            items += [h for g in edge if g["k"] < first for h in hand(g)]
            items.append(("region", name))
            items += [h for g in edge if g["k"] > first for h in hand(g)]
            continue
        pieces = {p["first_line"]: p for p in rep["pieces"]}
        gaps = {g["k"]: g for g in rep["gaps"]}
        for k in range(len(lines)):
            if k in pieces:
                p = pieces[k]
                # what is live behind a piece: behind the block part, or read by a line of the part
                part_live[p["name"]] = _layout_of(live | {u for x in lines for u in x.uses})
                if p.get("skip_if"):
                    items.append(("skip_if", (p["name"], p["skip_if"]["sreg"], p["skip_if"]["bit"])))
                else:
                    items.append(("region", p["name"]))
            if k in gaps:
                items += hand(gaps[k])
    return _rewrites(_vgpr_index(_vcc_halves(items), b.name, getattr(a, "vgpr_index_reach", None)), b.name)


def _tail_out(named, a):
    """--tail-out PART:N: the last N lines of block part PART out of its region, behind it ("tail", [lines])."""
    out = []
    for kind, w in named:
        n = a.tail_outs.get(w[0]) if kind == "lines" else None
        if not n:
            out.append((kind, w))
            continue
        a.tail_outs_used.add(w[0])
        name, lines, mode = w
        cut = [k for k, x in enumerate(lines) if not x.pad][-n]
        out += [("lines", (name, lines[:cut], mode)), ("tail", [x for x in lines[cut:] if not x.pad])]
    return out


def _tail_rewrites(lines, live, oplist):
    """The lines --tail-out took out of a region as the lifter's rewrite of them (out of a region, LLVM may move
    them to the vector unit). SCC that no line behind reads is not carried on: moved, the line has no register for
    it (S_SUBB_U32: a `COPY $noreg`, and the peephole optimizer asserts on it)."""
    rw = [(x.asm, A.rewrite_call(A.lift_one(A.Line(x.asm, False), oplist))) for x in lines]
    if ("scc", 0) not in live and any(("scc", 0) in x.defs for x in lines):
        rw[-1] = (rw[-1][0], rw[-1][1] + '\nR.pop("scc", None)  # SCC: no line behind reads it')
    return [("rewrite", r) for r in rw]


def _rewrites(items, name):
    """The lines the lifter left out with a usable rewrite (C.usable_rewrite): its rewrite where they stand, one
    function per run of them (C.rewrite_lines)."""
    out, i, n = [], 0, 0
    while i < len(items):
        if items[i][0] != "rewrite":
            out.append(items[i])
            i += 1
            continue
        j = i
        while j < len(items) and items[j][0] == "rewrite":
            j += 1
        out += [("glue", line) for line in C.rewrite_lines(f"rewrite_{name}_{n}", [w for _k, w in items[i:j]])]
        i, n = j, n + 1
    return out


def _nops_in_front_of_glue(lines, rep):
    """The written `s_nop`s of a part in front of a line the lifter left out at its head, which the driver runs in
    front of the region (`s_nop 1` for the `v_cndmask_b32_e32 ..., vcc` that reads the VCC of a compare
    in another block, G.cndmask). In the region the nop would stand behind that line, and LLVM's hazard recognizer
    puts its own nop in front of it: one nop more. Dropped, LLVM's nop stands where the written one stood.
    {k of lines}; none in a part cut into pieces."""
    if "pieces" in rep:
        return set()
    control = {c["k"] for c in rep["loop_control"]}
    edge = {g["k"] for g in rep["gaps"] if g["k"] not in control}
    written = [k for k, x in enumerate(lines) if not x.pad and k not in edge]
    front = [k for k in edge if written and k < min(written)]
    if not front:
        return set()
    return {k for k, x in enumerate(lines[: max(front)]) if x.pad and x.asm.startswith("s_nop")}


def _vgpr_index(items, name, reach=None):
    """The lines of an `s_set_gpr_idx_on` .. `s_set_gpr_idx_off` window (vgpr-index) as the lifter's rewrite of
    them, which reads and writes the register file through this glue (R: the env): one local function per window,
    so that its names stay in it. `on`'s write of M0 only where a line behind it reads M0 (M0 has no value
    otherwise, and the index is in the rewrite of each line)."""
    out, i, n = [], 0, 0
    while i < len(items):
        if items[i][0] != "vgpr":
            out.append(items[i])
            i += 1
            continue
        j = i
        while j < len(items) and items[j][0] == "vgpr":
            j += 1
        fn = f"vgpr_index_{name}_{n}"
        out.append(("glue", f"def {fn}(R):"))
        out.append(("glue", f'    """{"; ".join(g["asm"] for _k, (g, _m) in items[i:j])}: the lifter\'s rewrite."""'))
        for _k, (g, m0_live) in items[i:j]:
            for line in g["rewrite"].splitlines():
                if line.startswith('G.put(R, "m0"') and not m0_live:
                    line = "# (no line behind reads M0: not written)"
                line = _rel_line(line, reach)
                if line is not None:
                    out.append(("glue", "    " + line))
        out.append(("glue", "    return R"))
        out.append(("glue", f"env = {fn}(dict(env))"))
        i, n = j, n + 1
    return out


_REL_VECTOR = re.compile(r"^(rel_v\d+) = fx\.Vector\.from_elements\(")
_REL_INSERT = re.compile(
    r"^(rel_v\d+) = fx\.Vector\(vector\.insert\((\w+(?:\[\d\])?)\.ir_value\(\), \1, "
    r"\[fx\.Index\(([^()]*)\)\.ir_value\(\)\], \[ir\.ShapedType\.get_dynamic_size\(\)\]\)\)$"
)


def _rel_line(line, reach=None):
    """A line of the lifter's VGPR-index rewrite with its registers as a G.rel (a select per register) in place of
    an fx.Vector with a dynamic index (see G.rel: LLVM's register tuple and the pins around do not fit); None: the
    line goes (the imports the vector needed). reach: --vgpr-index-reach."""
    if line.startswith("# (vector, ir: "):
        return None
    m = _REL_INSERT.match(line)
    if m:
        return f"{m.group(1)} = {m.group(1)}.insert({m.group(2)}, {m.group(3)})"
    if not _REL_VECTOR.match(line):
        return line
    line = _REL_VECTOR.sub(r"\1 = G.rel(", line)
    return line.replace(", fx.Int32)  # ", f", fx.Int32, reach={reach})  # ", 1) if reach else line


_HALF_MOV = re.compile(r"^s_mov_b32 vcc_(lo|hi), (-?(?:0x[0-9a-fA-F]+|\d+))   \[register-half\]$")


def _vcc_halves(items):
    """Two unwritten lines next to each other that set both halves of VCC to constants (`s_mov_b32 vcc_lo, -1`,
    `s_mov_b32 vcc_hi, 0`; the lifter writes no register half): one 64-bit VCC write in the glue, as a pair of
    EXEC halves is. FlyDSL writes the constant, not these two lines."""
    out, i = [], 0
    while i < len(items):
        m = _HALF_MOV.match(items[i][1]) if items[i][0] == "hand" else None
        n = _HALF_MOV.match(items[i + 1][1]) if m and i + 1 < len(items) and items[i + 1][0] == "hand" else None
        if m and n and m.group(1) != n.group(1):
            half = {g.group(1): int(g.group(2), 0) & 0xFFFFFFFF for g in (m, n)}
            v = half["hi"] << 32 | half["lo"]
            c = "-1" if v == (1 << 64) - 1 else f"0x{v:016X}"
            asm = [items[j][1].split("   [")[0] for j in (i, i + 1)]
            out.append(("glue", f'env = G.mop(env, "mov", "vcc", {c})  # {asm[0]}; {asm[1]}'))
            i += 2
            continue
        out.append(items[i])
        i += 1
    return out


CARRIED_BY_NAME = ("scc", "vcc", "m0")  # carried between regions by name: the flags (fx.Boolean), M0 (fx.Int32)


def _layout_of(units):
    """A layout for a set of live registers: word by word, then the flags and M0; EXEC always."""
    return word_keys(units) + [f for f in CARRIED_BY_NAME if (f, 0) in units] + ["exec"]


def _signature(meta):
    """(parameter list, comments) from the metadata's argument layout. A global_buffer followed by an unnamed
    by_value argument at the next offset is FlyDSL's fx.Tensor (pointer + layout). Hand-written and HIP code
    objects name their arguments: there each one is its own parameter, a by_value one as the fx.Int32 / fx.Int64
    slots that cover its bytes at their offsets (the lifted code reads the kernarg segment itself)."""
    args = [x for x in (meta or {}).get(".args", []) if not x.get(".value_kind", "").startswith("hidden")]
    params, notes, i = [], [], 0
    while i < len(args):
        x = args[i]
        kind, off, size = x.get(".value_kind"), x.get(".offset"), x.get(".size")
        nxt = args[i + 1] if i + 1 < len(args) else {}
        if (
            kind == "global_buffer"
            and nxt.get(".value_kind") == "by_value"
            and ".name" not in nxt
            and nxt.get(".offset") == off + 8
            and nxt.get(".size", 0) > 4
        ):
            params.append((f"a{off}", "fx.Tensor"))
            notes.append(f"a{off}: offsets {off} (pointer) and {off + 8} ({nxt.get('.size')} bytes of layout)")
            i += 2
            continue
        if kind == "global_buffer":
            params.append((f"a{off}", "fx.Pointer"))
        elif kind == "by_value" and size % 4 == 0 and off % 4 == 0:
            at, end = off, off + size
            while at < end:  # an Int64 only where it is 8-aligned, as FlyDSL packs it
                wide = at % 8 == 0 and end - at >= 8
                params.append((f"a{at}", "fx.Int64" if wide else "fx.Int32"))
                at += 8 if wide else 4
        else:
            params.append((f"a{off}", "fx.Int32"))
            notes.append(f"a{off}: {kind} of {size} bytes at offset {off}: TODO the type")
        i += 1
    return params, notes


def _preloaded(entry, params):
    """The kernel arguments the descriptor preloads into user SGPRs (kernarg preload, entry["preloaded_kernargs"]):
    ({registers: code}, how many). LLVM preloads as many (amdgpu-kernarg-preload-count, G.entry_hints) into the
    same SGPRs; an argument that does not fit whole, and every one behind it, is left to the TODO of the entry."""
    regs = entry.get("preloaded_kernargs")
    if not regs:
        return {}, 0
    lo, hi = next(_sgpr_ranges(regs))
    words, n = {}, 0
    for p, t in params:
        size = {"fx.Int32": 1, "fx.Int64": 2, "fx.Pointer": 2}.get(t)
        w = lo + int(p[1:]) // 4
        if size is None or int(p[1:]) % 4 or w + size - 1 > hi:
            break
        words[f"s{w}" if size == 1 else f"s[{w}:{w + 1}]"] = f'G.kernarg_words({p}, "{t}")'
        n += 1
    return words, n


def _hidden_reads(ins, meta, kernarg):
    rows = kernarg_loads(ins, kernarg)
    hidden = [x for x in (meta or {}).get(".args", []) if x.get(".value_kind", "").startswith("hidden")]
    return [h for h in hidden if any(o < h[".offset"] + h[".size"] and h[".offset"] < o + n for _x, o, n in rows)]


def layouts(blocks, reads):
    """{block: [registers]}: what is live at the entry of each block, as the ranges the regions read (those of the
    block itself first, then of the blocks behind it), the rest word by word. `reads`: per block, the live-in
    ranges of its regions in order."""
    out = {}
    for b in blocks:
        live, covered, lay = set(word_keys(b.live_in)), set(), []
        for j in list(range(b.id, len(blocks))) + list(range(b.id)):
            for regs in reads[j]:
                ws = {f"{f}{n}" for f, n in A.parse_operand(regs).units()}
                if ws <= live and not ws & covered:
                    lay.append(regs)
                    covered |= ws
        flags = [f for f in CARRIED_BY_NAME if (f, 0) in b.live_in]
        out[b.id] = lay + [w for w in word_keys(b.live_in) if w not in covered] + flags + ["exec"]
    out[len(blocks)] = ["exec"]  # the end of the function
    return out


def fp_mode(kd):
    """The float-mode fields of COMPUTE_PGM_RSRC1 that FlyDSL sets with compile hints."""
    r = kd["rsrc1"]
    return {"float_denorm_mode_32": r >> 16 & 3, "float_denorm_mode_16_64": r >> 18 & 3,
            "dx10_clamp": bool(r >> 21 & 1), "ieee_mode": bool(r >> 23 & 1)}  # fmt: skip


_GPR_IDX_OPERAND = {"DST": 0, "SRC0": 1, "SRC1": 2, "SRC2": 3}  # the operand a mode makes relative, by position


def gpr_idx_windows(ins, blocks, reach=None):
    """What the lines of `s_set_gpr_idx_on S, gpr_idx(M)` .. `s_set_gpr_idx_off` write and read, as the lifter's
    rewrite of them does (asm2region `mark_ranges`): an operand vN that mode M makes relative is element S[7:0] of
    vN..v<top>, top the highest VGPR its block names (the lifter takes it from the block part it lifts, which is no
    more). A relative destination reads and writes all of them (one element changes), a relative source reads
    them; `on` writes M0 (the index and the mode in it) and reads S, `off` touches nothing. reach
    (--vgpr-index-reach): vN..vN+reach-1 at most. [(on, off, top)]"""
    out = []
    for b in blocks:
        body = ins[b.lo : b.hi]
        on = None
        named = [A.parse_operand(t) for x in body for t in A.split_asm(x.asm)[1]]
        top = max((o.lo + o.n - 1 for o in named if isinstance(o, A.Reg) and o.file == "v"), default=0)
        for x in body:
            op = x.asm.split()[0]
            if op == "s_set_gpr_idx_on":
                on, ops = x, A.split_asm(x.asm)[1]
                idx = A.parse_operand(ops[0]) if ops else None
                x.defs, x.uses = {("m0", 0)}, set(idx.units()) if isinstance(idx, A.Reg) else set()
                modes = re.findall(r"SRC0|SRC1|SRC2|DST", ops[1]) if len(ops) > 1 else []
            elif op == "s_set_gpr_idx_off":
                x.defs, x.uses = set(), set()
                if on is not None:
                    out.append((on.k, x.k, top))
                on = None
            elif on is not None and not x.pad:
                ops = A.split_asm(x.asm)[1]
                x.uses |= on.uses
                for mode in modes:
                    reg = A.parse_operand(ops[_GPR_IDX_OPERAND[mode]]) if _GPR_IDX_OPERAND[mode] < len(ops) else None
                    if not isinstance(reg, A.Reg) or reg.file != "v":
                        continue
                    last = max(top if reach is None else min(top, reg.lo + reach - 1), reg.lo + reg.n - 1)
                    span = {("v", n) for n in range(reg.lo, last + 1)}
                    if mode == "DST":
                        x.defs = (x.defs - set(reg.units())) | span
                    x.uses = (x.uses - set(reg.units())) | span
    return out


def _dispatched(ins, blocks):
    """How many blocks the structure leaves to a dispatch."""
    st = C.Structure(ins, blocks)
    st.build()
    return sum(hi - lo for lo, hi in st.spans)


def _else_inside(st, blocks):
    """(b, tgt, x, e): the else arm tgt..x-1 of block b's branch (entered from b only) ends in `s_branch e`, and
    the then arm is b+1..tgt-1 and x..e-1 (each entered from the then arm only), laid out on both sides of it."""
    for b in range(st.n):
        if not st.is_cbranch(b) or st.target(b) <= b + 1:
            continue
        tgt = st.target(b)
        if st.preds[tgt] != [b]:
            continue
        x = next((y + 1 for y in range(tgt, st.n) if st.term(y) is not None and st.term(y).asm.startswith("s_branch")),
                 None)  # fmt: skip
        e = st.succ[x - 1][0] if x is not None else None
        if e is None or not x < e < st.n:
            continue
        then = set(range(b + 1, tgt)) | set(range(x, e))
        if (
            all(p in range(tgt, x) for y in range(tgt + 1, x) for p in st.preds[y])
            and all(s in range(tgt, x) or s == e for y in range(tgt, x) for s in st.succ[y])
            and all(p in then for y in range(x, e) for p in st.preds[y])
            and all(s in then or s == e for y in then for s in st.succ[y])
        ):
            return b, tgt, x, e
    return None


def relayout(ins, blocks, make_line):
    """The listing with the blocks laid out again where that leaves fewer of them to a dispatch: an else arm LLVM
    laid out inside the then arm (`_else_inside`) moved behind it, an `s_branch` to the join (make_line) behind the
    then arm where it fell through into it. The branches keep their targets: the same code and the same control
    flow, in the order FlyDSL's `if` / `else` writes it. ([Ins], blocks, [what moved])"""
    moved = []
    while True:
        st = C.Structure(ins, blocks)
        found = _else_inside(st, blocks)
        if found is None:
            return ins, blocks, moved
        b, tgt, x, e = found
        order = [*range(0, tgt), *range(x, e), *range(tgt, x), *range(e, st.n)]
        chunks = [ins[blocks[i].lo : blocks[i].hi] for i in order]
        t, jump = st.term(e - 1), None
        if t is None or not (t.asm.startswith("s_branch") or t.asm.split()[0] in ENDS):  # fell through into e
            jump = make_line("s_branch 0")
            chunks[order.index(e - 1)] = chunks[order.index(e - 1)] + [jump]
        old = [y for c in chunks for y in c]
        where = {id(y): k for k, y in enumerate(old)}
        new = [replace(y, k=k, target=None if y.target is None else where[id(ins[y.target])]) for k, y in
               enumerate(old)]  # fmt: skip
        if jump is not None:
            new[where[id(jump)]].target = where[id(ins[blocks[e].lo])]
        nblocks = cut_blocks(new)
        if _dispatched(new, nblocks) >= _dispatched(ins, blocks):
            return ins, blocks, moved
        arm = blocks[tgt].name + (f"..{blocks[x - 1].name}" if x - 1 > tgt else "")
        moved.append(f"the else arm {arm} of {blocks[b].name} (names of the listing) moved behind {blocks[e - 1].name}, "
                     f"the end of the then arm, in front of {blocks[e].name}")  # fmt: skip
        ins, blocks = new, nblocks


def prepare(ins, blocks):
    """Structure, EXEC as data, control lines, liveness: what lifting a block and writing the kernel need."""
    st = C.Structure(ins, blocks)
    tree = st.build()
    masked = C.exec_state(ins, blocks, st)
    st.partial = C.lane_blocks(tree) | masked
    wrong = sorted(st.folded & st.partial)  # a folded EXEC test must run with the kernel's EXEC
    if wrong:
        raise ValueError(f"asm2kernel: `s_mov_b64 vcc, exec; s_cbranch_exec*` folded in a per-lane block: {wrong}")
    joins = C.lane_joins(tree, st.succ)
    reaching = _join_mask_writers(ins, blocks, joins, st.partial)
    for x in [x for rs in reaching.values() for xs in rs.values() for x in xs]:
        if not x.control and _mask_writer(x):
            x.control = "read only by control"
    find_control(ins, blocks, st.cond_blocks - masked)
    heads = C.join_heads(tree, st.succ)  # masks FlyDSL computes in front of an if, too (not forced)
    for j, bs in joins.items():
        heads.setdefault(j, set()).update(bs)
    reaching = _join_mask_writers(ins, blocks, heads, st.partial)
    st.join_masks = {
        j: {r for r, xs in rs.items() if all(x.control and _mask_writer(x, absorbed=st.absorbed) for x in xs)}
        for j, rs in reaching.items()
    }
    for x in ins:  # what FlyDSL reads for a line the structure took: the mask of a save-exec, nothing else
        if x.k in st.absorbed:
            m = re.match(r"^s_and_saveexec_b64 \S+, (\S+)$", x.asm)
            x.uses = ({("vcc", 0)} if m.group(1) == "vcc" else C.units_of(m.group(1))) if m else set()
            if re.match(r"^s_andn2_b64 exec, exec, (\S+)$", x.asm):  # the lanes that leave a per-lane loop
                x.uses = C.units_of(x.asm.split()[-1])
            m = re.match(r"^s_and_b64 exec, exec, (\S+)$", x.asm)  # the mask of a nested if ("nif")
            if m:
                x.uses = {("vcc", 0)} if m.group(1) == "vcc" else C.units_of(m.group(1))
    for x in ins:
        x.uses.discard(("exec", 0))
        x.defs.discard(("exec", 0))
    _liveness(ins, blocks, lambda x: True, st.partial)
    st.repeats = repeated_compares(ins, blocks)
    return st, tree, masked


def _dominators(blocks):
    """{block: the blocks on every way from the entry to it, itself included}."""
    preds = {b.id: [] for b in blocks}
    for b in blocks:
        for s in b.succ:
            preds[s].append(b.id)
    dom = {b.id: {b.id} if b.id == 0 else {c.id for c in blocks} for b in blocks}
    changed = True
    while changed:
        changed = False
        for b in blocks[1:]:
            new = {b.id} | (set.intersection(*[dom[p] for p in preds[b.id]]) if preds[b.id] else set())
            if new != dom[b.id]:
                dom[b.id], changed = new, True
    return dom


def repeated_compares(ins, blocks):
    """The 32-bit scalar compares FlyDSL runs (control lines) that repeat an earlier one: the same line, in front
    of them in their block or in a block on every way to it, of the same values (each operand written by the same
    lines there). GVN would put the earlier compare's result in their place, which then lives on to here as a
    lane mask (a loop latch's `s_cmp_eq_u32` repeating the entry block's; the mask lived through both loops and was
    spilled). They are written as the instruction itself (ctl_code again=)."""
    dom = _dominators(blocks)
    block_of = {x.k: b.id for b in blocks for x in ins[b.lo : b.hi]}
    cmps = [x for x in ins if x.control and not x.pad and re.match(r"^s_cmp_\w+_[iu]32 ", x.asm)]
    cache, out = {}, set()
    for x in cmps:
        for y in cmps:
            bx, by = block_of[x.k], block_of[y.k]
            if y.asm != x.asm or (y.k >= x.k if by == bx else by not in dom[bx]):
                continue
            if all(_reaching_cached(cache, ins, blocks, u)(y.k) == _reaching_cached(cache, ins, blocks, u)(x.k)
                   for u in x.uses):  # fmt: skip
                out.add(x.k)
                break
    return out


def _join_mask_writers(ins, blocks, joins, partial):
    """{join: {"s[2k:2k+1]": [lines]}}: the scalar register pairs live into the join of a
    per-lane arm that a line of the arm writes, with the lines whose write reaches the end of their block."""
    _liveness(ins, blocks, lambda x: True, partial)
    out = {}
    for j, arm in joins.items():
        if j >= len(blocks):
            continue
        live = blocks[j].live_in
        pairs = {n for f, n in live if f == "s" and n % 2 == 0 and ("s", n + 1) in live}
        got = {}
        for b in sorted(arm):
            seen = set()
            for x in reversed(ins[blocks[b].lo : blocks[b].hi]):
                if x.pad:
                    continue
                for n in pairs:
                    w = {("s", n), ("s", n + 1)}
                    if x.defs & w and not w <= seen and w & blocks[b].live_out:
                        got.setdefault(f"s[{n}:{n + 1}]", []).append(x)
                seen |= x.defs
        if got:
            out[j] = got
    return out


def _mask_writer(x, absorbed=()):
    """A line whose FlyDSL code leaves a lane mask (fx.Boolean) in a 64-bit scalar pair: a
    VALU compare into an SGPR pair, a 64-bit mask operation, a save-exec (its saved EXEC)."""
    if x.k in absorbed:
        return bool(re.match(r"^s_\w+_saveexec_b64 ", x.asm))
    if x.pad or not (_FLAG_OPS.match(x.asm) or re.match(r"^s_\w+_saveexec_b64 ", x.asm)):
        return False
    if x.asm.startswith(("s_cmp", "s_bitcmp")) or (x.inst.kind == "mi" and x.inst.side_effects):
        return False
    return ctl_code(x) is not None


_LOAD = re.compile(r"^(s_load_|s_buffer_load_|buffer_load_|global_load_|flat_load_|scratch_load_|ds_read)")


def _droppable(x):
    """A load (not into LDS), or a lifted line with no side effect whose results are registers and SCC only, or
    M0 (and SCC) only when it reads M0 (M0 stepped in place: `s_add_u32 m0, <step>, m0`)."""
    if x.control or x.pad:
        return False
    if _LOAD.match(x.asm):
        return " lds" not in x.asm
    inst = x.inst
    if inst.kind != "mi" or inst.side_effects:
        return False
    if ("m0", 0) in x.defs:  # (a dead write of M0 from registers only runs as the lifter's rewrite, which reads them)
        return ("m0", 0) in x.uses and x.defs <= {("m0", 0), ("scc", 0)}
    return all(w[0] in ("s", "v", "a", "scc") for w in x.defs)


def _m0_unknown(ins):
    """The lines that may read M0 without naming it, as far as the tool knows: {line index}. The tool knows what a
    line reads where it writes the line itself: an instruction of the list (the list names an implicit M0), a wait
    or a nop, a branch inside the function, a line FlyDSL's control flow writes, a carry, the lifter's rewrite (it
    reads M0 by name). It does not know it for a line left to the author (`G.hand`: a load into LDS in a form the
    lifter does not take, `s_movreld_b32`, `s_sendmsg`), for a line where control leaves the function
    (`s_setpc_b64`, `s_swappc_b64`: the code it goes to may read M0), and for a VGPR-index window, in listing
    order: `s_set_gpr_idx_on` / `_idx` / `_mode` keep the other bits of M0, and the VGPR operands of the vector
    lines up to `s_set_gpr_idx_off` are relative to it."""
    out, window = set(), False
    for x in ins:
        if x.pad or x.inst is None:
            continue
        op = x.asm.split()[0]
        if op.startswith("s_set_gpr_idx_"):
            window = op != "s_set_gpr_idx_off"
            if window:
                out.add(x.k)
        elif (window and not op.startswith("s_")) or op in ("s_setpc_b64", "s_swappc_b64"):
            out.add(x.k)
        elif x.inst.kind == "gap":
            written = x.control or x.inst.vskip or C.carry_code(x.asm) is not None or C.lifter_rewrite(x, True)
            if '"m0"' in x.inst.rewrite or not written:  # (a rewrite reads the implicit M0 as `m0=G.get(R, "m0")`)
                out.add(x.k)
    return out


def _m0_read_behind(ins, blocks, unknown):
    """{block: M0 may be read behind the block}: on some path from its end a line reads M0, or is one of
    `unknown` (_m0_unknown), or the listing ends where the function does not (no `s_endpgm`, no `s_branch`), before
    a line writes M0 anew."""
    m0 = ("m0", 0)
    first = {}  # block -> the first line of it that touches M0 reads it (True), writes it anew (False); None: no line
    for b in blocks:
        touch = (x for x in ins[b.lo : b.hi] if not x.pad and (x.k in unknown or m0 in x.uses or m0 in x.defs))
        first[b.id] = next((x.k in unknown or m0 in x.uses for x in touch), None)
    last = next((x for x in reversed(ins) if not x.pad), None)
    leaves = last is None or last.asm.split()[0] not in ("s_endpgm", "s_branch")
    out = {b.id: False for b in blocks}
    changed = True
    while changed:
        changed = False
        for b in reversed(blocks):
            new = any(out[s] if first[s] is None else first[s] for s in b.succ) or (leaves and b is blocks[-1])
            if new != out[b.id]:
                out[b.id], changed = new, True
    return out


def dead_lines(ins, blocks, partial=(), unproven=None):
    """The lines no path reads a result of (loads, and lines with no side effect that write registers and SCC
    only), also through lines that are dead themselves: ({kept line: registers handed out}, [left out]).
    Hand-written code has them (a load or a lane id never used, a counter stepped after its last use). Left to
    the lifter, a dead line is "read only by control flow, left to FlyDSL", which drops it; in a check region a
    load is refused (`fly.mir`: kept as written, but no result of it is used). So the registers of a kept line
    that reach the end of its block are a live-out of its region, which `G.run` gives a use that emits nothing
    (`G.keep`), and the line stays where it stands; a line read by a kept line behind it stays with it. A line
    whose registers its block writes again before anything reads them is kept too, all its registers handed out:
    its region is cut in front of that write (`dead_cuts`). A line with none of these (SCC only, and no kept
    reader) is left out and said so; liveness is computed again without it. A load into LDS writes memory: never
    dead.
    A step of M0 that nothing reads (hand-written code steps M0 behind every load into LDS of a group, behind the
    last one too, and the next group writes M0 anew) is such a line: M0 is no register a region hands out (no use
    behind the region can hold it, and `fly.mir` refuses a kept instruction no result of which is used), and run
    outside the region, as the lifter's rewrite, it reads an M0 that only the region in front holds. Left out, the
    line is gone with no register to show for it, so M0 has to be dead beyond what the liveness of the registers
    says: every path from the line reaches a line that writes M0 anew, or `s_endpgm`, through lines whose use of
    M0 the tool knows (`_m0_read_behind`; a line it does not know counts as a reader). A write of M0 that is dead
    by the liveness alone is no dead line: it stays as it was (`unproven`, a list, gets these lines)."""
    m0 = ("m0", 0)
    saved = {x.k: (x.defs, x.uses) for x in ins}
    unknown = _m0_unknown(ins)
    dead, doubt = [], {}
    while True:  # every dead line, a line read only by dead ones included
        found = []
        behind = _m0_read_behind(ins, blocks, unknown)
        for b in blocks:
            live, read = set(b.live_out), behind[b.id]  # read: M0 may be read behind this line
            for x in reversed(ins[b.lo : b.hi]):
                if x.pad:
                    continue
                if x.defs and not x.defs & live and _droppable(x):
                    if m0 not in x.defs or not read:
                        found.append(x)
                        read = read or x.k in unknown  # (a dead line of `unknown` has registers: kept, it runs)
                        continue
                    doubt[x.k] = x
                gone = {w for w in x.defs if w[0] not in ("v", "a")} if b.id in partial else x.defs
                live = (live - gone) | x.uses
                read = x.k in unknown or m0 in x.uses or read and m0 not in x.defs
        if not found:
            break
        for x in found:
            x.defs, x.uses = set(), set()
        dead += found
        _liveness(ins, blocks, lambda x: True, partial)
    out = {x.k for x in dead}
    if unproven is not None:
        unproven += [doubt[k] for k in sorted(set(doubt) - out)]
    kept = {}  # line -> its registers that reach the end of its block (handed out of the region)

    def feeds(k, j):  # what line k writes (SCC too) is still there where line j reads it
        return any(w in saved[j][1] and not any(w in saved[y.k][0] for y in ins[k + 1 : j]) for w in saved[k][0])

    for k in sorted(out, reverse=True):
        b = next(b for b in blocks if b.lo <= k < b.hi)
        regs = {w for w in saved[k][0] if w[0] in ("s", "v", "a")}
        reach = regs - {w for y in ins[k + 1 : b.hi] for w in saved[y.k][0]}
        if reach or any(feeds(k, j) for j in kept if k < j < b.hi):  # or read by a kept line behind it
            kept[k] = reach
        elif regs:  # all written again in the block: a cut in front of that write hands them out (dead_cuts)
            kept[k] = regs
    for x in ins:
        if x.k not in out or x.k in kept:
            x.defs, x.uses = saved[x.k]
    if dead:
        _liveness(ins, blocks, lambda x: True, partial)
    lines = sorted((x for x in dead if x.k in out), key=lambda x: x.k)
    return {x.k: kept[x.k] for x in lines if x.k in kept}, [x for x in lines if x.k not in kept]


def dead_cuts(ins, blocks, kept):
    """Where a block part is cut for the kept dead lines whose registers the block writes again (dead_lines): in
    front of the first line that writes one of them again, so that they are a live-out of the part in front (the
    region cannot keep a line none of whose results it hands out, and nothing in it reads them). One cut serves
    every such line in front of it whose registers are written again behind it. {line index of the cut}"""
    spans = []
    for k, regs in kept.items():
        b = next(b for b in blocks if b.lo <= k < b.hi)
        w = next((y.k for y in ins[k + 1 : b.hi] if y.defs & regs), None)
        if w is not None:
            spans.append((w, k))
    cuts, last = set(), -1
    for w, k in sorted(spans):
        if not k < last <= w:
            last = w
            cuts.add(w)
    return cuts


def _where(x):
    return f"0x{x.addr:x}" if x.addr >= 0 else f"line {x.k}"


def undef_again(unknown, kills):
    """The VGPR / AGPR words placed undef at the entry (unknown: read before any line writes them) that the body
    makes dead somewhere (kills: Emitter.kills)."""
    return {w for w in unknown if w[0] in "va"} & {w for _kind, _x, _key, words in kills for w in words}


def _paths(root):
    """Every file and directory at and under root."""
    found = {os.path.join(d, n) for d, ds, fs in os.walk(root) for n in ds + fs}
    return found | {root} if os.path.exists(root) else found


def lift(a):
    """lift_pass, and again with more registers live to the end of the kernel while a pass asks for it (see there).
    The log and the output directory are those of the last pass alone: what an earlier pass printed is dropped, and
    what it wrote that was not there before is removed (what was there before stays, as with one pass). The listing
    is read once, for every pass (standard input cannot be read again)."""
    live_end, a.text = set(), None
    while True:
        before, log = _paths(a.out), io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                more = lift_pass(a, frozenset(live_end))
        except BaseException:
            sys.stdout.write(log.getvalue())
            raise
        finally:
            _LIVE_END.clear()  # of this pass alone: no later analysis in this process sees this kernel's registers
        if not more:
            sys.stdout.write(log.getvalue())
            return 0
        for path in sorted(_paths(a.out) - before, reverse=True):  # what is in a directory, then the directory
            os.rmdir(path) if os.path.isdir(path) else os.remove(path)
        live_end |= more
        print(f"asm2kernel: {', '.join(word_keys(live_end))} live to the end of the kernel (undef at the entry, and "
              "dead behind a later write: the two would be one value)")  # fmt: skip


def lift_pass(a, live_end):
    """One lift with the registers live_end live at the end of the kernel. The registers to add to them and lift
    again with (none: the lift stands)."""
    _LIVE_END.clear()
    _LIVE_END.update(live_end)
    if a.text is None:
        a.text = A.load_text(a.listing, a.objdump)
    text = a.text
    elf = read_elf(a.meta or a.listing)
    name, ins = read_function(text, a.func, (elf or {}).get("functions"))
    if elf and kernel_meta(elf, name) is None and len((elf["metadata"] or {}).get("amdhsa.kernels", [])) == 1:
        name = elf["metadata"]["amdhsa.kernels"][0][".name"]  # a listing whose header names no function
    meta = kernel_meta(elf, name)
    kd = kernel_descriptor(elf, name) if elf else None
    entry = (
        entry_registers(kd) if kd else {"kernarg_segment_ptr": "s[0:1]", "workgroup_id_x": "s2", "workitem_id": "v0"}
    )
    for lo, hi, base in rename_reserved(ins, keep=_entry_sgprs(entry)) or []:
        print(f"asm2kernel: reserved SGPRs (s32, s[100:101]): s[{lo}:{hi}] renamed to s[{base}:{base + hi - lo}] "
              "in every line")  # fmt: skip
    if a.oplist not in A._OPLISTS:
        A._OPLISTS[a.oplist] = A.OpList(a.oplist)
    oplist = A._OPLISTS[a.oplist]
    for x in ins:
        x.inst = A.lift_one(A.Line(x.asm, x.pad), oplist)
        def_use(x)

    def line(asm):
        x = Ins(-1, asm, False, inst=A.lift_one(A.Line(asm, False), oplist))
        def_use(x)
        return x

    ins, blocks, moved = relayout(ins, cut_blocks(ins), line)
    for n in moved:
        print(f"asm2kernel: blocks laid out again: {n}; the block names from here on are of the new layout")
    windows = gpr_idx_windows(ins, blocks, a.vgpr_index_reach)
    if windows:
        tops = ", ".join(f"{_where(ins[on])} v{top}" for on, _off, top in windows)
        bound = f"the first {a.vgpr_index_reach} registers (--vgpr-index-reach)" if a.vgpr_index_reach else (
            f"up to the highest VGPR of its block: {tops}")  # fmt: skip
        print(f"asm2kernel: {len(windows)} VGPR-index window(s) (s_set_gpr_idx_on .. off), the lifter's rewrite "
              f"with a select per register; an index reaches {bound} (wrong past it)")  # fmt: skip
    st, tree, masked = prepare(ins, blocks)
    unproven = []
    a.kept_dead, dead = dead_lines(ins, blocks, st.partial, unproven)
    a.dead_cuts = dead_cuts(ins, blocks, a.kept_dead)
    kept = [ins[k] for k in sorted(a.kept_dead)]
    for x in kept:
        print(f"asm2kernel: dead line kept (nothing reads it; a live-out of its region): {_where(x)} {x.asm}")
    for k in sorted(a.dead_cuts):
        print(f"asm2kernel: region cut in front of {_where(ins[k])} {ins[k].asm} (it writes again what a kept dead "
              f"line in front of it wrote)")  # fmt: skip
    for x in dead:
        print(f"asm2kernel: dead line left out (no path reads what it writes): {_where(x)} {x.asm}")
    for x in unproven:
        print(f"asm2kernel: write of M0 not left out (no line reads it by name, but a line the tool cannot model "
              f"may: a line left to the author, a VGPR-index window, a jump out of the function): {_where(x)} "
              f"{x.asm}")  # fmt: skip
    regions = os.path.join(a.out, "regions")
    os.makedirs(regions, exist_ok=True)
    manual = {}
    for spec in a.manual:
        blk, first, last = spec.split(":")
        manual.setdefault(blk, []).append((int(first), int(last)))
    part_live = {}
    pre, repl, m0_notes = m0_fixups(ins, blocks, st.partial, a.dead_cuts)
    for n in m0_notes:
        print(f"asm2kernel: M0 {n}")
    a.piece_modes, a.piece_modes_used = piece_modes(a.piece_mode), set()
    a.tail_outs = {k: int(n) for k, _, n in (x.partition(":") for x in filter(None, (a.tail_out or "").split(",")))}
    a.tail_outs_used = set()
    a.preload_prologue = bool(kd and kd["kernarg_preload"] & 0x7F)  # KERNARG_PRELOAD_SPEC_LENGTH, in words
    a.masked = masked
    left_out = {**repl, **{x.k: None for x in dead}}
    items = [lift_block(a, ins, b, regions, manual, part_live, (pre, left_out)) for b in blocks]
    unknown = set(a.piece_modes) - a.piece_modes_used
    if unknown:
        raise SystemExit(f"asm2kernel: --piece-mode names no region: {', '.join(sorted(unknown))}")
    if a.piece_modes:
        print(f"asm2kernel: --piece-mode: {', '.join(a.piece_modes)} manual, every instruction kept as written")
    unknown = set(a.tail_outs) - a.tail_outs_used
    if unknown:
        raise SystemExit(f"asm2kernel: --tail-out names no block part: {', '.join(sorted(unknown))}")

    # what is live at the entry, as the hardware puts it there
    live0 = blocks[0].live_in if blocks else set()
    given = {"kernarg_segment_ptr": "G.kernarg_segment_ptr_words()", "workgroup_id_x": "fx.block_idx.x",
             "workgroup_id_y": "fx.block_idx.y", "workgroup_id_z": "fx.block_idx.z",
             "workitem_id": "fx.thread_idx.x", "dispatch_ptr": "G.dispatch_ptr_words()"}  # fmt: skip
    params, notes = _signature(meta)
    preloaded, preload = _preloaded(entry, params)
    entry_lines, unknown = [], []
    for what, regs in entry.items():
        if what in given and isinstance(regs, str) and set(A.parse_operand(regs).units()) & live0:
            entry_lines.append(f'"{regs}": {given[what]},  # {what}')
    for regs, code in preloaded.items():
        if set(A.parse_operand(regs).units()) & live0:
            entry_lines.append(f'"{regs}": {code},  # preloaded kernel argument')
    covered = {u for line in entry_lines for u in A.parse_operand(line.split('"')[1]).units()}
    unknown = word_keys(u for u in live0 if u not in covered)

    reads = []
    for its in items:
        reads.append([])
        for kind, what in its:
            if kind == "region":
                rep = json.load(open(os.path.join(regions, f"{what}_report.json")))
                reads[-1] += [x["registers"] for x in rep["live_in"]]
    em = C.Emitter(ins, blocks, st, items, layouts(blocks, reads), masked, part_live)
    em.write(tree)
    # a word placed undef at the entry (unknown: read before any line writes it) that the body makes dead later:
    # the dead word is the same pinned undef, one value to LLVM with the entry's (which dominates every block),
    # live from the entry to there, beside what a block placed in the register on the way ("overlap": the old
    # operands of DPP lines, dead behind the dispatch arm that overwrites them). Lifted again with these words live
    # to the end of the kernel: what a block writes there is then carried on in its register, and nothing makes
    # the word dead
    undef = undef_again(unknown, em.kills)
    more = {(w[0], int(w[1:])) for w in undef} - _LIVE_END
    if more:
        return more
    if undef:
        print(f"asm2kernel: {', '.join(sorted(undef))}: undef at the entry and dead again behind a later write, "
              "one value to LLVM: the kernel may fail to compile with \"overlap\"")  # fmt: skip
    base = re.sub(r"_\d+$", "", name)
    hidden = _hidden_reads(ins, meta, entry.get("kernarg_segment_ptr", "s[0:1]"))
    lds = (meta or {}).get(".group_segment_fixed_size", 0)
    block = (meta or {}).get(".reqd_workgroup_size") or [(meta or {}).get(".max_flat_workgroup_size", 256), 1, 1]
    region_names = [w if k == "region" else w[0] for its in items for k, w in its if k in ("region", "skip_if")]
    fp = fp_mode(kd) if kd else {}
    shapes = Counter(nd[0] for nd in _walk(tree))
    ctl = sum(1 for x in ins if x.control and not x.pad)

    L = []
    L.append(f'"""{name} rebuilt from {_listing_name(a)} by asm2kernel.py.')
    L.append("")
    L.append(f"{len(blocks)} blocks, {len(region_names)} lifted regions (regions/), {ctl} control lines run by FlyDSL "
             "where they stood; forms: " + ", ".join(f"{k} {v}" for k, v in sorted(shapes.items())) + ".")  # fmt: skip
    if masked:
        L.append(f"EXEC written outside the if / loop idioms: the regions of {len(masked)} blocks run under")
        L.append('`if env["exec"]:` (FLAGGED: scalar results are taken from a lane that ran).')
    if pre:
        changed = sum(1 for v in repl.values() if v is not None)
        dropped = sum(1 for v in repl.values() if v is None)
        L.append(f"M0 read in a region that does not write it: written again in front of {len(pre)} reader(s); "
                 f"{changed} write(s) of M0 write a copy instead, {dropped} left out (FLAGGED: the listing differs "
                 "there).")  # fmt: skip
    for n in moved:
        L.append(f"Blocks laid out again (the block names are of this layout): {n}.")
    if kept:
        L.append(f"{len(kept)} dead line(s) kept, no path reads what they write: their registers are a live-out of "
                 "the region with a use that emits nothing (G.keep): " + "; ".join(f"{_where(x)} {x.asm}" for x in kept)
                 + ".")  # fmt: skip
    if dead:
        L.append(f"{len(dead)} dead line(s) left out, no path reads what they write (FLAGGED: the listing differs "
                 "there): " + "; ".join(f"{_where(x)} {x.asm}" for x in dead) + ".")  # fmt: skip
    if a.piece_modes:
        L.append(f"--piece-mode: {', '.join(a.piece_modes)} are manual regions with every instruction kept as written "
                 "(FLAGGED: register copies the compiler adds stay in them).")  # fmt: skip
    if a.tail_outs:
        L.append(f"--tail-out: the last lines of {', '.join(f'{k} ({n})' for k, n in a.tail_outs.items())} run behind "
                 "their region as the lifter's rewrite (FLAGGED: LLVM may move them to the vector unit).")  # fmt: skip
    L.append("Left to fill in: every G.TODO(...) (the grid unless --grid gave it) and every G.hand(...).")
    for n in notes:
        L.append(f"Signature: {n}.")
    L.append('"""')
    L.append("")
    L.append("import os")
    L.append("import sys")
    L.append("")
    L.append("import flydsl.compiler as flyc")
    L.append("import flydsl.expr as fx")
    if any(kind == "glue" and "vector.insert(" in w for its in items for kind, w in its):  # (a VGPR-index rewrite)
        L.append("from flydsl._mlir import ir")
        L.append("from flydsl._mlir.dialects import vector")
    L.append("")
    L.append("HERE = os.path.dirname(os.path.abspath(__file__))")
    L.append('sys.path[:0] = [HERE, os.path.join(HERE, "regions")]')
    L.append("")
    L.append("import asm2kernel_glue as G  # noqa: E402")
    for r in dict.fromkeys(region_names):
        L.append(f"import {r}_region  # noqa: E402")
    L.append("")
    L.append(
        "# what is live at the entry of a block (LIVE), of a loop head and its exit (LOOP), of the blocks of a dispatch"
    )
    L.append("# loop (DISPATCH), behind a region that runs under a computed EXEC (PART), in front of a tail its")
    L.append("# ways in decide to run (TAIL): the layout FlyDSL carries")
    L.append("LIVE = {")
    for b, keys in sorted(em.live_sets.items()):
        L.append(f"    {b}: {keys!r},")
    L.append("}")
    for table in ("LOOP", "DISPATCH", "PART", "TAIL"):
        L.append(f"{table} = {{")
        for key, keys in em.extra.items():
            if key.startswith(table + "["):
                L.append(f"    {key[len(table) + 1 : -1]}: {keys!r},")
        L.append("}")
    L.append(f"LDS_BYTES = {lds}  # .group_segment_fixed_size of the original")
    L.append(f"FP_MODE = {fp!r}  # COMPUTE_PGM_RSRC1 of the original")
    L.append(f"PIECE_MODE = {a.piece_modes!r}  # --piece-mode of this lift")
    L.append("")
    L.append("")
    reqd = (meta or {}).get(".reqd_workgroup_size")
    L.append(f"@flyc.kernel(known_block_size={tuple(reqd)})" if reqd else "@flyc.kernel")
    L.append(f"def {base}_lifted({', '.join(f'{p}: {t}' for p, t in params)}):")
    if hidden:
        L.append(f"    # the listing reads hidden kernel arguments: {', '.join(h['.value_kind'] for h in hidden)}")
    L.append("    env = G.entry({")
    for e in entry_lines:
        L.append(f"        {e}")
    for w in [w for w in unknown if w[0] in "va"]:  # read before any line writes it (a DPP old operand): no code
        L.append(f'        "{w}": G.unwritten(),  # live at the entry, not set by the hardware: placed undef')
    L.append("    })")
    sgprs = [w for w in unknown if w[0] == "s"]  # user SGPRs the descriptor enables (kernarg preload, dispatch_ptr)
    if sgprs:
        L.append(f"    # TODO live at the entry, not set by the hardware as far as this lift knows: {', '.join(sgprs)}")
    L.extend(em.L)
    L.append("")
    L.append("")
    L.append("@flyc.jit")
    L.append(f"def launch({', '.join(f'{p}: {t}' for p, t in params + [('stream', 'fx.Stream')])} = fx.Stream(None)):")
    L.append(f"    {base}_lifted({', '.join(p for p, _ in params)}).launch(")
    grid = a.grid or 'G.TODO("the grid: not in the code object")'
    L.append(f"        grid={grid}, block={tuple(block)}, stream=stream,")
    L.append("    )")
    L.append("")
    L.append("")
    hints = f", preload={preload}" if preload else ""  # (the kernel arguments the descriptor preloads)
    L.append(f"G.entry_hints(launch, LDS_BYTES, hidden={bool(hidden)}, fp_mode=FP_MODE, piece_mode=PIECE_MODE{hints})")
    path = os.path.join(a.out, f"{base}_lifted.py")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
    shutil.copy(os.path.join(HERE, "asm2kernel_glue.py"), os.path.join(a.out, "asm2kernel_glue.py"))
    info = {
        "function": name,
        "entry": {k: v for k, v in entry.items()},
        "blocks": [
            {"name": b.name, "lines": [b.lo, b.hi - 1], "succ": [blocks[s].name for s in b.succ],
             "live_in": word_keys(b.live_in), "live_out": word_keys(b.live_out),
             "items": [(k, w.asm if k == "ctl" else w) for k, w in items[b.id]], "masked": b.id in masked,
             "control": [x.asm + f"   [{x.control}]" for x in ins[b.lo : b.hi] if x.control and not x.pad]}  # fmt: skip
            for b in blocks
        ],
    }
    with open(os.path.join(regions, "blocks.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    body = "\n".join(em.L) + (grid if not a.grid else "")
    todo = body.count("G.TODO(") + body.count("G.hand(")
    print(f"asm2kernel: {name}: {len(blocks)} blocks, {len(region_names)} regions, {ctl} control lines, forms "
          + ", ".join(f"{k} {v}" for k, v in sorted(shapes.items()))
          + f"; masked blocks {len(masked)}; TODO / hand lines left {todo}")  # fmt: skip
    for b in blocks:
        shown = [(k, w.asm if k == "ctl" else w) for k, w in items[b.id]]
        print(f"  {b.name} lines {b.lo}..{b.hi - 1} -> {[blocks[s].name for s in b.succ]}  items {shown}")
    print(f"written: {path}")
    return set()


def _walk(nodes):
    """Every node of the tree (the forms the kernel is written in)."""
    for nd in nodes:
        yield nd
        for part in nd[2:]:
            if isinstance(part, list):
                for sub in part:
                    yield from _walk([sub] if isinstance(sub, tuple) and isinstance(sub[0], str) else sub[0])


# --------------------------------------------------------------------------------------------------
# kernarg and compare
# --------------------------------------------------------------------------------------------------


def kernarg_loads(ins, kernarg="s[0:1]"):
    """[(Ins, offset, bytes)] of the scalar loads whose base is the kernarg segment pointer, while nothing has
    written it yet (in listing order). An offset in a register is None."""
    pair = set(A.parse_operand(kernarg).units())
    out = []
    for x in ins:
        mnemonic, optext, _mods = A.split_asm(x.asm)
        m = re.match(r"^s_load_dword(x(\d+))?$", mnemonic)
        if m and len(optext) == 3 and A.parse_operand(optext[1]) == A.parse_operand(kernarg):
            off = A.parse_operand(optext[2])
            out.append((x, off.value if isinstance(off, A.Imm) else None, 4 * int(m.group(2) or 1)))
        if x.defs & pair:
            break
    return out


def check_kernarg(ins, meta, kernarg="s[0:1]", got=None):
    """(errors, rows): each kernarg load of the listing against the arguments of meta and, with got, against the
    layout of the rebuilt kernel."""
    errors, rows = [], []
    args = (meta or {}).get(".args", [])
    size = (meta or {}).get(".kernarg_segment_size", 0)

    def covering(layout, off, n):
        return [(x.get(".offset"), x.get(".size"), x.get(".value_kind"))
                for x in layout if x.get(".offset") < off + n and off < x.get(".offset") + x.get(".size")]  # fmt: skip

    for x, off, n in kernarg_loads(ins, kernarg):
        if off is None:
            rows.append(f"{x.asm}: offset in a register, not checked")
            continue
        mine = covering(args, off, n)
        note = ", ".join(f"{k}@{o}+{s}" for o, s, k in mine) or "no argument"
        if off + n > size:
            errors.append(f"{x.asm}: bytes {off}..{off + n - 1} are past the kernarg segment ({size} bytes)")
        if not mine:
            errors.append(f"{x.asm}: bytes {off}..{off + n - 1} are covered by no argument")
        rows.append(f"{x.asm}: bytes {off}..{off + n - 1}: {note}")
        if got is not None:
            theirs = covering(got.get(".args", []), off, n)
            if off + n > got.get(".kernarg_segment_size", 0):
                errors.append(
                    f"{x.asm}: the rebuilt kernel's kernarg segment has {got.get('.kernarg_segment_size')} bytes; "
                    f"the load reads up to byte {off + n - 1} (missing hidden arguments?)"
                )
            elif _bytes(got.get(".args", []), off, n) != _bytes(args, off, n):
                # byte by byte: a by_value argument may be rebuilt as several (an fx.Tensor's layout as i32s)
                theirs = ", ".join(f"{k}@{o}+{s}" for o, s, k in theirs) or "no argument"
                errors.append(f"{x.asm}: original {note}; rebuilt {theirs}")
    return errors, rows


def _bytes(layout, off, n):
    """The kind of argument each byte of off..off+n-1 belongs to (None: padding)."""
    return [
        next((x.get(".value_kind") for x in layout if x[".offset"] <= at < x[".offset"] + x[".size"]), None)
        for at in range(off, off + n)
    ]


def _load(path, func, objdump, rename=False):
    """(name, [Ins], elf); rename: with the SGPR renames `lift` makes (rename_reserved), so that an original
    compares with the kernel lifted from it."""
    text = A.load_text(path, objdump)
    elf = read_elf(path) if os.path.isfile(path) else None
    name, ins = read_function(text, func, (elf or {}).get("functions"))
    if rename:
        kd = kernel_descriptor(elf, name) if elf else None
        keep = _entry_sgprs(entry_registers(kd)) if kd else {0, 1, 2}
        for lo, hi, base in rename_reserved(ins, keep=keep) or []:
            print(
                f"asm2kernel compare: the original's s[{lo}:{hi}] taken as s[{base}:{base + hi - lo}] (as lift renames)"
            )
    for x in ins:
        x.inst = A.Inst(x.asm, x.pad)  # not lifted: what it writes as far as the text says
        if not x.pad:
            def_use(x)
    return name, ins, elf


def _norm(asm):
    """An instruction as compared: a branch without its offset."""
    op = asm.split()[0]
    return op if BRANCH.match(op) else asm


def compare(a):
    oname, oins, oelf = _load(a.orig, a.func, a.objdump, rename=True)
    gname, gins, gelf = _load(a.got, a.got_func, a.objdump)
    blocks = cut_blocks(oins)
    oreal = [x for x in oins if not x.pad]
    greal = [x for x in gins if not x.pad]
    sm = difflib.SequenceMatcher(None, [_norm(x.asm) for x in oreal], [_norm(x.asm) for x in greal], autojunk=False)
    match = {}
    for blk in sm.get_matching_blocks():
        for i in range(blk.size):
            match[oreal[blk.a + i].k] = greal[blk.b + i].k
    errors, T = [], []
    T.append(f"asm2kernel compare: {a.orig} ({oname}) against {a.got} ({gname})")
    T.append("")
    T.append(
        f"{'block':6} {'lines':>11} {'orig':>5} {'same':>5} {'waits o/g':>9}  differing (orig -> not found in order)"
    )
    for b in blocks:
        real = [x for x in oins[b.lo : b.hi] if not x.pad]
        same = [x for x in real if x.k in match]
        waits_o = sum(1 for x in oins[b.lo : b.hi] if x.pad)
        span = [match[x.k] for x in same]
        waits_g = sum(1 for y in gins[min(span) : max(span) + 1] if y.pad) if span else 0
        missing = [x.asm for x in real if x.k not in match]
        T.append(f"{b.name:6} {b.lo:5}..{b.hi - 1:<5} {len(real):5} {len(same):5} {waits_o:4}/{waits_g:<4}  "
                 + ("identical" if not missing else f"{len(missing)}: " + " | ".join(missing[:4])
                    + (" ..." if len(missing) > 4 else "")))  # fmt: skip
    co, cg = Counter(_norm(x.asm) for x in oreal), Counter(_norm(x.asm) for x in greal)
    T.append("")
    T.append(f"instructions: original {len(oreal)}, rebuilt {len(greal)}; identical in order {len(match)}, "
             f"as a multiset {sum((co & cg).values())}; waits and nops {sum(1 for x in oins if x.pad)} / "
             f"{sum(1 for x in gins if x.pad)}")  # fmt: skip
    only = sorted((cg - co).items())
    if only:
        T.append("only in the rebuilt kernel:")
        T.extend(f"  {n:3d}  {k}" for k, n in only[:40])
    same_set = sum((co & cg).values())
    if not (len(match) == len(oreal) == len(greal) == same_set) and not a.allow_diff:
        errors.append(f"instructions differ: {len(match)} of {len(oreal)} identical in order, {same_set} as a multiset, "
                      f"rebuilt {len(greal)} (--allow-diff: report only)")  # fmt: skip
    if len(greal) < len(oreal) // 2:
        errors.append(
            f"the rebuilt kernel has {len(greal)} instructions against {len(oreal)}: regions missing (an empty kernel compiles `ok`)"
        )
    om, gm = kernel_meta(oelf, oname), kernel_meta(gelf, gname)
    if om and gm:
        T.append("")
        T.append("outside any region:")
        for key, how in ((".group_segment_fixed_size", "LDS"), (".kernarg_segment_size", "kernarg segment"),
                         (".private_segment_fixed_size", "scratch"), (".vgpr_count", "VGPRs"), (".agpr_count", "AGPRs"),
                         (".sgpr_count", "SGPRs"), (".wavefront_size", "wave size")):  # fmt: skip
            o, g = om.get(key), gm.get(key)
            T.append(f"  {how:16} {o!s:>8} {g!s:>8}" + ("" if o == g else "   differs"))
        need = om.get(".group_segment_fixed_size") or 0
        have = (gm.get(".group_segment_fixed_size") or 0) + (a.launch_lds or 0)
        if need > have:
            errors.append(
                f"LDS: the original declares {need} bytes, the rebuilt kernel {have} (static plus --launch-lds): the "
                "lifted LDS accesses use absolute addresses, so the launch must give the rest (launch(smem=))"
            )
        kd, gkd = kernel_descriptor(oelf, oname), kernel_descriptor(gelf, gname)
        if kd and gkd:  # the float mode is in the descriptor, not in any instruction
            for key, o in fp_mode(kd).items():
                g = fp_mode(gkd)[key]
                T.append(f"  {key:16} {o!s:>8} {g!s:>8}" + ("" if o == g else "   differs"))
                if o != g:
                    errors.append(f"{key}: the original has {o}, the rebuilt kernel {g} (compile hint {key})")
        kernarg = entry_registers(kd).get("kernarg_segment_ptr", "s[0:1]") if kd else "s[0:1]"
        kerrs, rows = check_kernarg(oins, om, kernarg, gm)
        T.append(
            f"  kernarg loads of the listing: {len(rows)}, "
            + ("layout matches" if not kerrs else f"{len(kerrs)} mismatches")
        )
        errors += kerrs
    T.append("")
    T.extend(f"ERROR: {e}" for e in errors)
    T.append("result: " + ("FAIL" if errors else "no error outside the blocks"))
    sys.stdout.write("\n".join(T) + "\n")
    return 1 if errors else 0


def kernarg(a):
    name, ins, elf = _load(a.orig, a.func, a.objdump)
    meta = kernel_meta(elf, name)
    if meta is None:
        raise SystemExit("asm2kernel: kernarg needs a code object (the metadata)")
    kd = kernel_descriptor(elf, name)
    reg = entry_registers(kd).get("kernarg_segment_ptr", "s[0:1]") if kd else "s[0:1]"
    got = None
    if a.got:
        gname, _gins, gelf = _load(a.got, a.got_func, a.objdump)
        got = kernel_meta(gelf, gname)
    errors, rows = check_kernarg(ins, meta, reg, got)
    print(f"asm2kernel kernarg: {name}, kernarg pointer {reg}, segment {meta.get('.kernarg_segment_size')} bytes")
    for r in rows:
        print(f"  {r}")
    for e in errors:
        print(f"ERROR: {e}")
    return 1 if errors else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lift", help="blocks, liveness, lifted regions and a FlyDSL skeleton")
    p.add_argument("listing", help="a code object, or llvm-objdump -d text, or a hotloop.py whole-function listing")
    p.add_argument("--out", required=True)
    p.add_argument("--oplist", required=True, help="the instruction list of the arch (see asm2region.py)")
    p.add_argument("--arch", help="the target (default: read from the code object's ELF flags; for a listing gfx942)")
    p.add_argument("--func")
    p.add_argument(
        "--manual",
        action="append",
        default=[],
        metavar="BLOCK:FIRST:LAST",
        help="instructions FIRST..LAST of the block (control lines not counted) as a manual region of their own: "
        'the fallback when a compiler="check" region refuses a wide value whose words are overwritten while others '
        "are read",
    )
    p.add_argument(
        "--piece-mode",
        metavar="REGION=assist[,...]",
        help="the named regions (a block part such as B00 or B09a, or a piece B03a_p1: its whole part) as manual "
        "regions (asm2region --compiler assist) with every fx.rocdl.mir kept as written: the fallback after a compile "
        'error in which a compiler="check" region refuses register copies the compiler added (the failed compile '
        "prints the option to pass)",
    )
    p.add_argument(
        "--tail-out",
        metavar="PART:N[,...]",
        help="the last N lines of the block part (such as B01) leave its region and run behind it as the lifter's "
        "rewrite of them: the fallback after a compile error in which LLVM moved scalar lines of the region to the "
        "vector unit ('needs a copy between register files'); there LLVM may move them, and the listing differs",
    )
    p.add_argument(
        "--vgpr-index-reach",
        type=int,
        metavar="N",
        help="an index of s_set_gpr_idx_on reaches the first N registers of a relative operand (vK..vK+N-1), not up "
        "to the highest VGPR of the block (the listing's bound): fewer selects; an index past them is then wrong",
    )
    p.add_argument("--objdump")
    p.add_argument("--meta", help="the code object whose metadata and kernel descriptor go with a text listing")
    p.add_argument("--grid", help="the launch grid, Python source such as '(4, 1, 1)': not in the code object")
    p.add_argument(
        "--test-kernels",
        action="store_true",
        help="also write asm2region's test kernel of every region (made-up live-ins, compile only): to check "
        "a region alone, before the whole kernel is filled in",
    )
    p = sub.add_parser("compare", help="the rebuilt kernel against the original, block by block and outside regions")
    p.add_argument("orig")
    p.add_argument("got")
    p.add_argument("--func")
    p.add_argument("--got-func")
    p.add_argument("--objdump")
    p.add_argument(
        "--launch-lds",
        type=int,
        default=0,
        metavar="BYTES",
        help="the dynamic LDS the launch of the rebuilt kernel gives (launch(smem=)): not in the code object",
    )
    p.add_argument(
        "--allow-diff",
        action="store_true",
        help="exit 0 when instructions differ (in order or as a multiset); without it a difference is an error",
    )
    p = sub.add_parser("kernarg", help="the listing's kernarg loads against the metadata (and the rebuilt kernel's)")
    p.add_argument("orig")
    p.add_argument("got", nargs="?")
    p.add_argument("--func")
    p.add_argument("--got-func")
    p.add_argument("--objdump")
    a = ap.parse_args(argv)
    if a.cmd == "lift":
        try:
            a.arch = A.codeobject.lifter_arch(a.listing, a.arch)
        except ValueError as err:
            ap.error(str(err))
    return {"lift": lift, "compare": compare, "kernarg": kernarg}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
