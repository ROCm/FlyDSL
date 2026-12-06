#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""asm2region.py: lift a fragment of AMDGPU disassembly to a FlyDSL `compiler="check"` region.

Input: `llvm-objdump -d` text, a code object, or a listing of the harness tool hotloop.py (one
instruction per line, '~' in front of waits and nops). Output, into --out:

    <name>_region.py     the region as a function: one fx.rocdl.mir / wait / nop / barrier call per line
                         of the listing; its parameters are the live-in registers, its result the live-outs;
                         beside it live_ins(), which places a kernel value in the registers of each live-in
    <name>_report.txt    live-ins, live-outs, wait-counter state assumed at entry, every instruction that
                         cannot be written, with the reason (<name>_report.json: the same as data)
    <name>.expected.lst  what the region has to emit, in the listing format (for compare_listing.py)
    <name>_test.py       with --test-kernel: a kernel around the region that puts a made-up value in every
                         live-in register and uses every live-out; a harness case (JIT, make_inputs, output)

A line that cannot be written and has written lines on both sides cuts the fragment into several regions
(<name>_p0, <name>_p1, ...). With --census nothing is lifted: the instructions are only counted.
With --steps nothing is lifted either: the listing is printed as a step table, one row per instruction
with its position, its kind, for every register it reads the position of the instruction that wrote
it (or live-in), the offset of an LDS read or write, and in a loop body the registers carried from the
iteration before. It is the table to write a manual region from when the source order is not the
listing's order. Behind it the same steps are printed as a schedule text, one word per step (R, M, LA, LB, W,
BAR as the skill's references/schedule-table.md writes a hot loop, RB, RO, S beside them), one string per stage
(--stages N), to paste into a kernel that emits its region from such a text.

The instruction names and their operand classes are not built in: they are read from the list that LLVM
writes with -amdgpu-fly-machine-op-list (--oplist). Without --oplist the tool has llc write the list for
the arch into --out (llc of $MLIR_PATH or $REF_LLVM).

See docs/experimental/region_modes.md, "Lifting assembly into a region".
"""

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # codeobject.py is beside this file
import codeobject  # noqa: E402

# --------------------------------------------------------------------------------------------------
# The listing
# --------------------------------------------------------------------------------------------------


def is_wait(asm):
    return asm.split()[0].startswith("s_waitcnt")


def is_nop(asm):
    return asm.split()[0] == "s_nop"


@dataclass
class Line:
    asm: str
    pad: bool  # a wait or a nop
    addr: int = -1


def load_text(path, objdump=None):
    """The listing text: a file, "-" for standard input, or a code object, which is disassembled here."""
    if path == "-":
        return sys.stdin.read()
    if not codeobject.is_code_object(path):
        return open(path).read()
    return codeobject.disassemble(path, objdump)


def read_listing(text, func=None, path="the listing", spans=None):
    """Lines of a hotloop.py listing, or of the largest (or named) function of an objdump text.

    spans: name -> (address, size) of the functions of a code object. A function is then every instruction in
    its span, the label symbols inside it included; without it every symbol line of the text starts a function.
    """
    funcs, every = OrderedDict(), []
    cur = funcs.setdefault("", [])
    for raw in text.splitlines():
        m = codeobject.OBJDUMP_SYMBOL.match(raw)
        if m:
            cur = funcs.setdefault(m.group(2), [])
            continue
        m = codeobject.OBJDUMP_LINE.match(raw)
        if m:
            asm = " ".join(m.group(1).split())
            cur.append(Line(asm, is_wait(asm) or is_nop(asm), int(m.group(2), 16)))
            every.append(cur[-1])
            continue
        text = " ".join(raw.split())
        if not text or text.startswith(("#", "Disassembly of", ".amdgcn_target")) or "file format" in text:
            continue
        if text.startswith("~"):
            text = text[1:].strip()
        if not re.match(r"^[a-z_][a-z0-9_]*(\s|$)", text):
            continue
        cur.append(Line(text, is_wait(text) or is_nop(text)))
    if spans:
        funcs = {name: [line for line in every if lo <= line.addr < lo + size] for name, (lo, size) in spans.items()}
    if func is not None:
        if func not in funcs:
            raise SystemExit(f"asm2region: no function {func!r} in {path}; it has {[f for f in funcs if f]}")
        return funcs[func]
    return max(funcs.values(), key=len)


def slice_lines(lines, first, last):
    """Instructions first..last (waits and nops not counted), the waits and nops between them, and those in front
    of the first: they guard it, and a region without them has the compiler add them in front of it."""
    out, n, front = [], -1, []
    for line in lines:
        if not line.pad:
            n += 1
        if line.pad and n == first - 1:
            front.append(line)
        elif first <= n <= last and not (line.pad and n == last):
            out += front + [line]
            front = []
    return out


# --------------------------------------------------------------------------------------------------
# Operands
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reg:
    file: str  # "v", "s" or "a"; or one of the registers of CARRIED
    lo: int
    n: int  # number of 32-bit registers
    neg: bool = False
    abs_: bool = False

    def units(self):
        return [(self.file, self.lo + i) for i in range(self.n)]

    def __str__(self):
        if self.file in CARRIED:
            return self.file
        return f"{self.file}{self.lo}" if self.n == 1 else f"{self.file}[{self.lo}:{self.lo + self.n - 1}]"


# Registers that a named instruction reads or writes without an operand, or that have no number: the value
# is passed by keyword (scc=, vcc=, m0=) and taken as one more result. file name -> type of the value.
# A value in one of them has no placement; the register carries it from its writer to its readers only
# inside one block and while nothing else writes the register.
CARRIED = {"m0": "fx.Int32", "scc": "fx.Boolean", "vcc": "fx.Boolean"}
# The registers of CARRIED whose value an instruction can also take as an ordinary operand (`s_add_u32 m0,
# 0x1000, m0`, `s_and_b64 s[6:7], s[6:7], vcc`, `v_cndmask_b32_e64 v, a, b, vcc`): the value of the instruction
# that last wrote the register, passed unplaced. A destination VCC of an instruction that names it (`s_or_b64
# vcc, vcc, s[4:5]`) is a 64-bit result with out="vcc". VCC as an operand needs the `fly-mir-fixes` LLVM patch
# (`-amdgpu-fly-mir-fixes`); without it the value is copied out of VCC.
OPERAND_FROM_CARRIED = {"m0", "vcc"}
# Scalar lane-mask operations: they take VCC as the lane mask a vector instruction wrote (mask-as-scalar: others)
MASK_SALU = {
    f"S_{op}_B64" for op in ("AND", "OR", "XOR", "ANDN2", "ORN2", "NAND", "NOR", "XNOR", "NOT", "MOV", "CSELECT")
} | {f"S_{op}_SAVEEXEC_B64" for op in ("AND", "OR", "XOR", "ANDN2", "ORN2", "NAND", "NOR", "XNOR")}


@dataclass(frozen=True)
class Imm:
    value: object  # int or float


@dataclass(frozen=True)
class Special:
    name: str


_SPECIAL = re.compile(
    r"^(vcc|vcc_lo|vcc_hi|exec|exec_lo|exec_hi|m0|scc|null|off|flat_scr\w*|xnack_mask\w*|tba\w*|tma\w*|ttmp\S+|sp_reg|fp_reg)$"
)
_R1 = re.compile(r"^([vsa])(\d+)$")
_RN = re.compile(r"^([vsa])\[(\d+):(\d+)\]$")
_INT = re.compile(r"^-?(0x[0-9a-fA-F]+|\d+)$")
_FLT = re.compile(r"^-?\d+\.\d+(e[-+]?\d+)?$")


def parse_operand(tok):
    """Reg, Imm, Special, or None for something this tool does not read."""
    t = tok.strip()
    neg = t.startswith("-") and not _INT.match(t) and not _FLT.match(t)
    if neg:
        t = t[1:]
    abs_ = t.startswith("|") and t.endswith("|")
    if abs_:
        t = t[1:-1]
    m = _R1.match(t)
    if m:
        return Reg(m.group(1), int(m.group(2)), 1, neg, abs_)
    m = _RN.match(t)
    if m:
        return Reg(m.group(1), int(m.group(2)), int(m.group(3)) - int(m.group(2)) + 1, neg, abs_)
    if neg or abs_:
        return None
    if _INT.match(t):
        v = int(t, 0)
        return Imm(v - (1 << 32) if v >= (1 << 31) else v)  # a 32-bit pattern, as the signed value
    if _FLT.match(t):
        return Imm(float(t))
    if _SPECIAL.match(t):
        return Special(t)
    return None


def split_asm(asm):
    """(mnemonic, [operand text], [modifier text]) of one instruction."""
    mnemonic, _, rest = asm.partition(" ")
    if not rest.strip():
        return mnemonic, [], []
    parts, depth, cur = [], 0, ""
    for ch in rest:  # commas between operands, not the ones inside op_sel_hi:[1,0] or swizzle(SWAP,16)
        depth += (ch in "[(") - (ch in "])")
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    last = parts[-1].split()
    return mnemonic, parts[:-1] + last[:1], last[1:]


# --------------------------------------------------------------------------------------------------
# The instruction names LLVM accepts in llvm.amdgcn.fly.mir (-amdgpu-fly-machine-op-list)
# --------------------------------------------------------------------------------------------------

_FORMS = ("_mac_vgprcd_e64", "_vgprcd_e64", "_mac_e64", "_e64", "_e32", "_sdwa", "_dpp", "_gfx9")


@dataclass
class Op:
    name: str
    ok: bool
    defs: list = field(default_factory=list)  # register class names
    uses: list = field(default_factory=list)  # (modifier name or None, class name or "imm")
    side_effects: bool = False
    why: str = ""
    reads: list = field(default_factory=list)  # fifth column, operands+=: "scc", "vcc", "m0" read implicitly
    writes: list = field(default_factory=list)  # fifth column, results+=: "scc", "vcc" written implicitly


def reg_class(cls):
    """(register files the class takes, bits) of a class name of the list."""
    m = re.search(r"_(\d+)", cls)
    bits = int(m.group(1)) if m else 0
    if cls.startswith(("VGPR", "VReg")):
        return {"v"}, bits
    if cls.startswith(("SReg", "SGPR")):
        return {"s"}, bits
    if cls.startswith(("AGPR", "AReg")):
        return {"a"}, bits
    if cls.startswith("AV"):
        return {"a", "v"}, bits
    if cls.startswith("VS"):
        return {"v", "s"}, bits
    return set(), bits


class OpList:
    def __init__(self, path):
        self.path = path
        self.ops = {}
        self.by_base = {}  # NORMALISED BASE -> {form suffix: Op}
        # A list with the fifth column is the list of the extended mir: implicit SCC / VCC / M0 by keyword
        # and as further results, M0 and VCC as destinations, a lane mask as two placed words, a result
        # that nothing reads placed through out=, alias scopes on LDS instructions.
        self.extended = False
        for raw in open(path).read().splitlines():
            cols = raw.split("\t")
            if len(cols) < 3 or raw.startswith("#"):
                continue
            name, ok, what = cols[0], cols[1] == "ok", cols[2]
            if not ok and ("is an encoding" in what or "is not an AMDGPU instruction" in what):
                continue
            op = Op(name, ok)
            if ok:
                m = re.match(r"^(?:(.*?) = )?\((.*)\)$", what)
                op.defs = [c.strip() for c in m.group(1).split(",")] if m.group(1) else []
                for u in (c.strip() for c in m.group(2).split(",") if c.strip()):
                    mod, eq, _ = u.partition("=")
                    op.uses.append((mod, "imm") if eq else (None, u))
                op.side_effects = len(cols) > 3 and "side-effects" in cols[3]
                for word in (cols[4].split() if len(cols) > 4 else []):
                    kind, _, regs = word.partition("+=")
                    names = [r.lower() for r in regs.split(",") if r]
                    if kind == "operands":
                        op.reads = names
                    elif kind == "results":
                        op.writes = names
                    self.extended = True
            else:
                op.why = what
            self.ops[name] = op
            base, form = name, ""
            for suffix in _FORMS:
                if name.endswith(suffix):
                    base, form = name[: -len(suffix)], suffix
                    break
            self.by_base.setdefault(base.replace("_", "").upper(), {})[form] = op

    def forms(self, mnemonic):
        """{form suffix: Op} of the instruction with this assembly mnemonic (form suffix removed)."""
        return self.by_base.get(mnemonic.replace("_", "").upper(), {})


# --------------------------------------------------------------------------------------------------
# One instruction of the listing -> one call
# --------------------------------------------------------------------------------------------------

# Why an instruction cannot be written in the region. The first six are limits of fx.rocdl.mir or of
# regions; "lifter" is a limit of this tool.
GAPS = OrderedDict(
    [
        ("control-flow", "a branch or the end of the program: a region is straight-line code"),
        ("implicit-read", "reads SCC / VCC / M0 / FLAT_SCR implicitly: mir has no operand for it"),
        ("implicit-write", "writes EXEC / MODE / M0 implicitly: refused by mir"),
        ("flag-only-result", "its only result is the implicit flag SCC or VCC, which no mir op can read"),
        (
            "special-register",
            "names VCC, EXEC, M0 or a trap register as an operand: mir places results in v/s/a registers only",
        ),
        (
            "mask-result",
            'defines a lane mask in an SGPR pair: the placement of an fx.Boolean result is refused, and a compiler="check" region needs every result placed',
        ),
        (
            "register-carry",
            "M0, SCC or VCC: the register carries a value from its writer to its readers only inside one block and one region",
        ),
        ("not-accepted", "the name is not one mir accepts on this target (unknown, pseudo, not available)"),
        (
            "vskip",
            "s_setvskip: the vector instructions behind it up to the next s_setvskip run only while a bit of an "
            "SGPR is clear; never an mir (the list takes it for an SCC compare without side effects): a uniform if "
            "around them, which the driver writes (vskip_ranges, skip_if)",
        ),
        (
            "vgpr-index",
            "s_set_gpr_idx_on / _off and the instructions between them: their VGPR operands are relative to an "
            "index in M0, and mir names registers absolutely (needs an LLVM change, or the rewrite)",
        ),
        (
            "tied-preserve",
            "keeps a part of what its destination held (SDWA dst_unused:UNUSED_PRESERVE with a partial dst_sel; a "
            "conditional move, where SCC is 0): the old value of the destination is an implicit tied use, which mir "
            "cannot pass (needs an LLVM change, or the rewrite)",
        ),
        (
            "register-half",
            "exec_lo / exec_hi / vcc_lo / vcc_hi as an operand: mir has no 32-bit half of a lane mask register "
            "(needs an LLVM change, or the rewrite)",
        ),
        (
            "exec-write",
            "writes EXEC: the EXEC structure is FlyDSL's control flow (asm2kernel.py), not an instruction of a region",
        ),
        ("operand-kind", "an operand of a kind mir does not take"),
        (
            "mask-as-scalar",
            "a scalar instruction reads VCC or an SGPR pair, the lane mask a vector instruction of the fragment wrote "
            "(a compare, a carry-out), as a 64-bit value: the mask is per lane for LLVM, and mir has no operand that takes it as its register (needs an "
            "LLVM change, or the rewrite)",
        ),
        (
            "m0-operand",
            "v_writelane_b32 with an SGPR value and M0 as the lane select: mir has no placement in M0, and in another "
            "SGPR the instruction reads two scalar registers (needs an LLVM change, or the rewrite)",
        ),
        (
            "dead-result",
            "a result of it is overwritten in the fragment without being read: a result nothing uses has no placement, and with no used result the kept instruction is an error",
        ),
        ("lifter", "this tool has no mapping for the instruction or its operand form"),
    ]
)


@dataclass
class Inst:
    asm: str
    pad: bool
    kind: str = "gap"  # mi, wait, nop, barrier, gap
    opcode: str = ""
    defs: list = field(default_factory=list)  # [(Reg, "int" or "mask")]
    args: list = field(default_factory=list)  # Reg | Imm | ("flag", bool), in the instruction's operand order
    side_effects: bool = False
    call: str = ""  # wait, nop, barrier: the call
    gap: str = ""
    why: str = ""
    notes: list = field(default_factory=list)
    counter: str = ""  # the wait counter the instruction increments: "vm" or "lgkm"
    loop_control: bool = False
    touched: list = field(default_factory=list)  # gap: (Reg, is_def) as far as the text says
    guessed: bool = False  # gap: touched is read off the text alone, the instruction list does not have the line
    reads: list = field(default_factory=list)  # registers of CARRIED it reads implicitly: scc=, vcc=, m0=
    writes: list = field(default_factory=list)  # "scc" / "vcc" it writes implicitly: one more result if read
    lds: str = ""  # "load": a load into LDS; "access": an LDS read or write (for alias scopes)
    unread: set = field(default_factory=set)  # registers an operand names but the instruction does not read
    control: str = ""  # left to FlyDSL's control flow: why (with loop_control set)
    emits: str = ""  # a rewritten line: the text the region emits instead of asm (same result)
    rewrite: str = ""  # gap: FlyDSL code with the same result, for the author's code between two regions
    vskip: dict = field(default_factory=dict)  # s_setvskip: {"sreg", "bit"} opens a range, {"off": True} closes


def _gap(inst, cat, why):
    inst.kind, inst.gap, inst.why = "gap", cat, why
    return inst


def _refused(inst, op):
    why = op.why
    if "implicitly" in why and "reads" in why:
        return _gap(inst, "implicit-read", why)
    if "writes EXEC implicitly" in why:
        return _gap(inst, "exec-write", why)
    if "implicitly" in why and "writes" in why:
        return _gap(inst, "implicit-write", why)
    if "branch, call, return or terminator" in why:
        return _gap(inst, "control-flow", why)
    return _gap(inst, "not-accepted", why)


# The tables of this tool. Names, operand counts and operand classes come from the list LLVM writes; what
# is here is how assembly text that is not a plain operand maps to an operand of the instruction.
#
# Modifier words that are the value of an immediate operand of the instruction, in operand order: each one
# present fills the next "imm" of the list's signature that the operands of the line do not cover.
IMM_MODIFIERS = ("dst_sel", "dst_unused", "src0_sel", "src1_sel", "bitop3")
# Their values, where the assembly prints a name (the SDWA selects).
IMM_NAMES = {"BYTE_0": 0, "BYTE_1": 1, "BYTE_2": 2, "BYTE_3": 3, "WORD_0": 4, "WORD_1": 5, "DWORD": 6,
             "UNUSED_PAD": 0, "UNUSED_SEXT": 1, "UNUSED_PRESERVE": 2}  # fmt: skip
# Instructions with srcN_modifiers operands and placeholder immediates behind the sources (four in a
# packed VOP3P instruction: op_sel, op_sel_hi, neg_lo, neg_hi; one, op_sel, in others; all 0): a modifier
# word such as op_sel_hi:[1,0] has one entry per source and sets this bit of the source's srcN_modifiers.
# The second number is the entry that is not printed (op_sel_hi: 1 in a packed instruction).
PACKED_MODIFIERS = {"op_sel": (4, 0), "op_sel_hi": (8, 1), "neg_lo": (1, 0), "neg_hi": (2, 0)}
# In an instruction with one op_sel placeholder, an op_sel entry behind the sources is the destination's: it
# is bit 3 of src0_modifiers (DST_OP_SEL), not the placeholder (v_cvt_pk_fp8_f32 ... op_sel:[0,0,1]).
DST_OP_SEL = 8
# DPP: the dpp_ctrl operand of a control word; quad_perm:[a,b,c,d] is a | b << 2 | c << 4 | d << 6.
# row_newbcast (gfx90a, gfx940) and row_share (gfx10+) are one encoding; row_xmask is gfx10+.
DPP_CTRL = {  # plus the count
    "row_shl": 0x100,
    "row_shr": 0x110,
    "row_ror": 0x120,
    "row_newbcast": 0x150,
    "row_share": 0x150,
    "row_xmask": 0x160,
}
DPP_FLAGS = {"wave_shl:1": 0x130, "wave_rol:1": 0x134, "wave_shr:1": 0x138, "wave_ror:1": 0x13C, "row_mirror": 0x140,
             "row_half_mirror": 0x141, "row_bcast:15": 0x142, "row_bcast:31": 0x143}  # fmt: skip
# MFMAs with one instruction name per pair of operand formats (the f8f6f4 ones): the number of registers
# of the A and of the B operand gives the two format parts of the name, <mnemonic>_<fa>_<fb>.
MFMA_FORMATS = {8: "f8", 6: "f6", 4: "f4"}
# Output modifiers of a VALU instruction: the omod operand.
_OMOD = {"mul:2": 1, "mul:4": 2, "div:2": 3}
# Assembly mnemonics that are not the instruction's name in lower case (the carry-in forms print "_co").
MNEMONIC_NAMES = {"v_addc_co_u32": "v_addc_u32", "v_subb_co_u32": "v_subb_u32", "v_subbrev_co_u32": "v_subbrev_u32"}
# Instructions whose last operand is the value their destination had, which the assembly does not print: lanes
# (v_writelane_b32: all but one) or bits (s_bitset0 / s_bitset1: all but one) keep it.
OLD_VALUE_LAST = {"V_WRITELANE_B32"} | {f"S_BITSET{b}_B{n}" for b in (0, 1) for n in (32, 64)}
# The bits of the destination an SDWA dst_sel writes (dst_unused:UNUSED_PRESERVE keeps the others).
SDWA_DST_BITS = {"BYTE_0": 0xFF, "BYTE_1": 0xFF00, "BYTE_2": 0xFF0000, "BYTE_3": 0xFF000000, "WORD_0": 0xFFFF,
                 "WORD_1": 0xFFFF0000}  # fmt: skip
# Halves of a lane mask register as a value: EXEC's from the mask of the active lanes, VCC's from the register file.
HALF_VALUE = {
    "exec": "fx.rocdl.exec_mask()",
    "exec_lo": "fx.rocdl.exec_mask().to(fx.Int32)",
    "exec_hi": "(fx.rocdl.exec_mask() >> 32).to(fx.Int32)",
    "vcc_lo": 'G.ballot(G.mask(R, "vcc")).to(fx.Int32)',
    "vcc_hi": '(G.ballot(G.mask(R, "vcc")) >> 32).to(fx.Int32)',
}


def _float_bits(value, opname):
    """A float constant in a 64-bit operand, as the integer mir takes for it: the f32 pattern in an operand of a
    packed f32 instruction (each half reads the 32-bit constant), the f64 pattern in any other."""
    if re.match(r"^V_PK_\w*F32", opname):
        return struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.unpack("<q", struct.pack("<d", value))[0]


def _mods(mods):
    """{"offset": "16384", "offen": True, ...} of the modifier words behind the operands."""
    out = {}
    for m in mods:
        k, colon, v = m.partition(":")
        out[k] = v if colon else True
    return out


def _fits(reg, cls):
    files, bits = reg_class(cls)
    if isinstance(reg, Reg) and reg.file in CARRIED:  # m0 where a 32-bit scalar goes, vcc where a mask goes
        return files == {"s"} and bits == {"m0": 32, "vcc": 64}.get(reg.file)
    return isinstance(reg, Reg) and reg.file in files and reg.n * 32 == bits


def _kind(op, cls, extended=False):
    """A 64-bit scalar result or operand of a VALU instruction is a lane mask.

    With the first mir a mask is an fx.Boolean, whose placement is refused ("explicit register slices must
    cover whole 32-bit registers"), so an instruction with a mask result is reported as mask-result. With
    the extended mir a mask in an SGPR pair is two 32-bit words like any other 64-bit value, and placed.
    """
    files, bits = reg_class(cls)
    return "mask" if not extended and op.name.startswith("V_") and files == {"s"} and bits == 64 else "int"


def _need(inst, ops, n):
    if len(ops) != n or any(o is None for o in ops):
        _gap(inst, "lifter", f"expected {n} operands the tool can read, got {inst.asm!r}")
        return False
    return True


def swizzle_offset(text):
    """The 16-bit offset of ds_swizzle_b32 that the assembly prints as swizzle(MODE,...), as LLVM encodes it."""
    m = re.match(r"^swizzle\((\w+)((?:,[^,()]+)*)\)$", text)
    if not m:
        return None
    mode, args = m.group(1), [a.strip() for a in m.group(2).split(",")[1:]]
    nums = [int(a, 0) for a in args if _INT.match(a)]
    if mode == "QUAD_PERM" and len(nums) == 4:
        return 0x8000 | nums[0] | nums[1] << 2 | nums[2] << 4 | nums[3] << 6
    # BITMASK_PERM: and_mask | or_mask << 5 | xor_mask << 10; the other basic modes are spellings of it
    if mode == "BITMASK_PERM" and len(args) == 1 and re.match(r'^"[01pi]{5}"$', args[0]):
        masks = [0, 0, 0]  # and, or, xor
        for bit, ch in zip(range(4, -1, -1), args[0].strip('"')):
            for i, on in enumerate({"0": (0, 0, 0), "1": (0, 1, 0), "p": (1, 0, 0), "i": (1, 0, 1)}[ch]):
                masks[i] |= on << bit
        return masks[0] | masks[1] << 5 | masks[2] << 10
    if mode == "SWAP" and len(nums) == 1:
        return 0x1F | nums[0] << 10
    if mode == "REVERSE" and len(nums) == 1:
        return 0x1F | (nums[0] - 1) << 10
    if mode == "BROADCAST" and len(nums) == 2:
        return (0x20 - nums[0]) | nums[1] << 5
    if mode == "FFT" and len(nums) == 1:
        return 0xE000 | nums[0]
    if mode == "ROTATE" and len(nums) == 2:
        return 0xC000 | nums[0] << 10 | nums[1] << 5
    return None


def lift_ds(inst, mnemonic, ops, mods, oplist):
    """LDS instructions: the registers in assembly order, then offset[s], then gds where the form has it."""
    op = oplist.ops.get(mnemonic.upper() + "_gfx9") or oplist.ops.get(
        mnemonic.upper()
    )  # the _gfx9 name does not read M0
    if op is None:
        return _gap(inst, "not-accepted", f"no instruction {mnemonic.upper()} or {mnemonic.upper()}_gfx9 in the list")
    if not op.ok:
        return _refused(inst, op)
    md = _mods(mods)
    if md.get("offset", "").startswith("swizzle("):
        value = swizzle_offset(md["offset"])
        if value is None:
            return _gap(inst, "lifter", f"swizzle mode {md['offset']} is not mapped")
        md["offset"] = str(value)
    unknown = set(md) - {"offset", "offset0", "offset1", "gds"}
    if unknown:
        return _gap(inst, "lifter", f"modifier {sorted(unknown)} of an LDS instruction")
    regs = [u for u in op.uses if u[1] != "imm"]
    imms = len(op.uses) - len(regs)
    old = _old_value_last(op)  # a d16 read: the other half of the destination is kept
    if old:
        regs = regs[:-1]
    if not _need(inst, ops, len(op.defs) + len(regs)):
        return inst
    if old and not _fits(ops[0], op.uses[-1][1]):
        return _gap(inst, "operand-kind", f"{ops[0]} is not a {op.uses[-1][1]} register")
    names = {1: ("offset",), 2: ("offset",), 3: ("offset0", "offset1")}.get(imms)
    if names is None or not all(_INT.match(md.get(n, "0")) for n in names):
        return _gap(inst, "lifter", f"{op.name}: {imms} immediates, or an offset that is not a number ({inst.asm!r})")
    for reg, (_, cls) in zip(ops[len(op.defs) :], regs):
        if not _fits(reg, cls):
            return _gap(inst, "operand-kind", f"{reg} is not a {cls} register")
    inst.kind, inst.opcode, inst.side_effects, inst.counter = "mi", op.name, op.side_effects, "lgkm"
    inst.defs = [(ops[i], "int") for i in range(len(op.defs))]
    inst.args = (
        list(ops[len(op.defs) :])
        + [Imm(int(md.get(n, "0"), 0)) for n in names]
        + ([("flag", "gds" in md)] if imms > 1 else [])
        + ([ops[0]] if old else [])
    )
    return inst


def _old_value_last(op):
    """A load that writes part of its destination (d16, d16_hi) takes the value the destination had as its last
    operand, behind the immediates: the register class of a load's last use."""
    return bool(op.defs) and len(op.uses) > 1 and op.uses[-1][1] != "imm" and op.uses[-2][1] == "imm"


def lift_global(inst, mnemonic, ops, mods, oplist):
    """global_load_* dst, vaddr, off | saddr; global_store_* vaddr, vdata, off | saddr; global_atomic_* [dst,]
    vaddr, vdata, off | saddr (a destination: the _RTN form, which the assembly marks with sc0 / glc);
    global_load_lds_* vaddr, off | saddr (no destination: M0 holds the LDS address)."""
    md = _mods(mods)
    atomic, lds = mnemonic.startswith("global_atomic_"), mnemonic.startswith("global_load_lds_")
    count = 2 if lds else 4 if atomic and len(ops) == 4 else 3
    if len(ops) != count or any(o is None for o in ops) or set(md) - {"offset"} - set(_CPOL):
        return _gap(inst, "lifter", f"operands or modifiers of {inst.asm!r}")
    saddr = isinstance(ops[-1], Reg)  # else the word "off": no scalar base
    name = mnemonic.upper() + ("_SADDR" if saddr else "") + ("_RTN" if atomic and count == 4 else "")
    op = oplist.ops.get(name)
    if op is None:
        return _gap(inst, "not-accepted", f"no instruction {name} in the list")
    if not op.ok:
        return _refused(inst, op)
    regs = ops[1:] if op.defs else list(ops)  # in assembly order
    if not saddr:
        regs = regs[:-1]
    old = _old_value_last(op)  # a d16 load: the other half of the destination is kept
    classes = [u[1] for u in op.uses if u[1] != "imm"][: -1 if old else None]
    if saddr and mnemonic.startswith("global_load_"):
        regs = regs[::-1]  # a load takes (saddr, vaddr)
    if (
        len(regs) != len(classes)
        or len(op.uses) - len(classes) - old != 2 + lds  # offset, cache policy; a load into LDS: and a flag
        or not all(_fits(r, c) for r, c in zip(regs, classes))
        or (op.defs and not _fits(ops[0], op.defs[0]))
    ):
        return _gap(inst, "lifter", f"{op.name} takes {classes}, the line has {[str(r) for r in regs]}")
    cpol = 0
    for k in md:
        cpol |= _CPOL.get(k, 0)
    inst.kind, inst.opcode, inst.side_effects, inst.counter = "mi", op.name, True, "vm"
    inst.defs = [(ops[0], "int")] if op.defs else []
    inst.args = (
        list(regs)
        + [Imm(int(md.get("offset", "0"), 0)), Imm(cpol)]
        + ([("flag", False)] if lds else [])
        + ([ops[0]] if old else [])
    )
    return inst


_CPOL = {"glc": 1, "sc0": 1, "slc": 2, "nt": 2, "dlc": 4, "scc": 16, "sc1": 16}


def lift_mubuf(inst, mnemonic, ops, mods, oplist):
    md = _mods(mods)
    if "lds" in md:
        form = "_LDS" + ("_OFFEN" if "offen" in md else "_IDXEN" if "idxen" in md else "_OFFSET")
    elif "offen" in md and "idxen" in md:
        form = "_BOTHEN"
    elif "offen" in md:
        form = "_OFFEN"
    elif "idxen" in md:
        form = "_IDXEN"
    else:
        form = "_OFFSET"
    # An atomic returns the old memory value (the _RTN form) when the assembly sets glc (sc0 on gfx940): into
    # its data register, which it reads as well.
    atomic = mnemonic.startswith("buffer_atomic_")
    name = mnemonic.upper() + form + ("_RTN" if atomic and ("glc" in md or "sc0" in md) else "")
    op = oplist.ops.get(name)
    if op is None:
        return _gap(inst, "not-accepted", f"no instruction {name} in the list")
    if not op.ok:
        return _refused(inst, op)
    unknown = set(md) - {"offen", "idxen", "offset", "lds"} - set(_CPOL)
    if unknown:
        return _gap(inst, "lifter", f"modifier {sorted(unknown)} of a buffer instruction")
    regs = [u for u in op.uses if u[1] != "imm"]
    imms = len(op.uses) - len(regs)  # offset, cache policy, swizzle; a load into LDS has one more
    old = _old_value_last(op)  # a d16 load: the other half of the destination is kept
    if old:
        regs = regs[:-1]
    first = 0 if atomic else len(op.defs)  # the operand of the line the uses start at
    if not _need(inst, ops, first + len(regs)) or imms < (2 if atomic else 3):
        return inst if inst.gap else _gap(inst, "lifter", f"{name} has {imms} immediates")
    checks = list(zip(ops[first:], (cls for _, cls in regs)))
    if op.defs:  # an atomic returns into the first words of its data register (cmpswap: the first half)
        dst = Reg(ops[0].file, ops[0].lo, reg_class(op.defs[0])[1] // 32) if isinstance(ops[0], Reg) else ops[0]
        checks.append((dst, op.defs[0]))
    if old:
        checks.append((ops[0], op.uses[-1][1]))
    for reg, cls in checks:
        if isinstance(reg, Imm) and reg_class(cls)[1] == 32:
            continue  # soffset may be an inline constant
        if not _fits(reg, cls):
            return _gap(inst, "operand-kind", f"{reg} is not a {cls} register")
    cpol = 0
    for k in md:
        cpol |= _CPOL.get(k, 0)
    inst.kind, inst.opcode, inst.side_effects, inst.counter = "mi", name, True, "vm"
    inst.defs = [(dst, "int")] if op.defs else []  # a store and a load into LDS define no register
    inst.args = (
        list(ops[first:])
        + [Imm(int(md.get("offset", "0"), 0)), Imm(cpol)]
        + [("flag", False)] * (imms - 2)
        + ([ops[0]] if old else [])
    )
    return inst


def mfma_forms(oplist, mnemonic):
    """{form: Op} of an MFMA mnemonic, also in the gfx940 spelling of an instruction the list names the gfx90a
    way: the block count is part of the mnemonic (v_mfma_f32_32x32x4_2b_bf16 is V_MFMA_F32_32X32X4BF16_1K) and
    the bf16 ones print without "_1k" (v_mfma_f32_16x16x16_bf16 is V_MFMA_F32_16X16X16BF16_1K)."""
    forms = oplist.forms(mnemonic)
    if forms:
        return forms
    plain = re.sub(r"_\d+b_", "_", mnemonic)
    # gfx908 has bf16 MFMAs without "_1k" (V_MFMA_F32_32X32X4BF16): the name the target accepts goes first
    found = [f for f in (oplist.forms(plain + "_1k"), oplist.forms(plain)) if f]
    return next((f for f in found if any(op.ok for op in f.values())), found[0] if found else {})


def lift_smfmac(inst, mnemonic, ops, mods, oplist):
    """v_smfmac_* vdst, a, b, idx [cbsz:N] [abid:N]: the accumulator is the destination; the instruction takes
    (a, b, idx, cbsz, abid, accumulator), in one form (_e64) for VGPRs and AGPRs."""
    op = oplist.forms(mnemonic).get("_e64")
    if op is None:
        return _gap(inst, "not-accepted", f"no instruction {mnemonic.upper()}_e64 in the list")
    if not op.ok:
        return _refused(inst, op)
    md = _mods(mods)
    classes = [u[1] for u in op.uses]
    if (
        len(ops) != 4
        or not all(isinstance(o, Reg) for o in ops)
        or set(md) - {"cbsz", "abid"}
        or [c == "imm" for c in classes] != [False, False, False, True, True, False]
    ):
        return _gap(inst, "lifter", f"SMFMAC form with operands {classes} and modifiers {sorted(md)}")
    dst, a, b, idx = ops
    for reg, cls in zip((dst, a, b, idx, dst), (op.defs[0], *classes[:3], classes[5])):
        if not _fits(reg, cls):
            return _gap(inst, "operand-kind", f"{reg} is not a {cls} register")
    inst.kind, inst.opcode = "mi", op.name
    inst.defs = [(dst, "int")]
    inst.args = [a, b, idx, Imm(int(md.get("cbsz", "0"), 0)), Imm(int(md.get("abid", "0"), 0)), dst]
    return inst


def lift_mfma(inst, mnemonic, ops, mods, oplist):
    if mnemonic.startswith("v_smfmac_"):
        return lift_smfmac(inst, mnemonic, ops, mods, oplist)
    forms = mfma_forms(oplist, mnemonic)
    if not forms and len(ops) in (4, 6) and isinstance(ops[1], Reg) and isinstance(ops[2], Reg):
        fa, fb = MFMA_FORMATS.get(ops[1].n), MFMA_FORMATS.get(ops[2].n)
        if fa and fb:  # one instruction name per pair of operand formats
            forms = oplist.forms(f"{mnemonic}_{fa}_{fb}")
    if not forms:
        norm = mnemonic.replace("_", "").upper()
        family = sorted(k for k in oplist.by_base if k.startswith(norm))
        if family:
            return _gap(inst, "lifter", f"{mnemonic} is {len(family)} instruction names; none for these operands")
        return _gap(inst, "not-accepted", f"no instruction named like {mnemonic} in the list")
    zero_acc = len(ops) >= 4 and ops[3] == Imm(0)  # the accumulator written as the constant 0
    if (
        len(ops) not in (4, 6)
        or not all(isinstance(o, Reg) for o in ops[:3] + ops[4:])
        or not (zero_acc or isinstance(ops[3], Reg))
    ):
        return _gap(inst, "lifter", "an MFMA operand that is not a register")
    dst, a, b, c = ops[:4]
    scales = ops[4:]  # the two scale registers of a v_mfma_scale_*
    in_place = dst == c
    want = ("_mac" if in_place and "_mac_e64" in forms else "") + ("_vgprcd_e64" if dst.file == "v" else "_e64")
    op = forms.get(want)
    if op is None:
        return _gap(inst, "not-accepted", f"{mnemonic} has no form {want} in the list (it has {sorted(forms)})")
    if not op.ok:
        return _refused(inst, op)
    md = _mods(mods)
    # What follows (a, b, c) in the list's signature decides the form.
    tail = tuple("imm" if u == (None, "imm") else "mod" if u[0] else "reg" for u in op.uses[3:])
    fields = {("imm",) * 3: ("cbsz", "abid", "blgp"), ("imm",) * 2: ("cbsz", "blgp"),
              ("imm", "imm", "reg", "reg", "mod", "mod"): ("cbsz", "blgp")}.get(tail)  # fmt: skip
    scale = len(tail) == 6
    if fields is None or scale != bool(scales) or set(md) - set(fields) - ({"op_sel", "op_sel_hi"} if scale else set()):
        return _gap(inst, "lifter", f"MFMA form with operands {[u[1] for u in op.uses]} and modifiers {sorted(md)}")
    for reg, cls in zip(
        [dst, a, b, c] + scales, [op.defs[0]] + [u[1] for u in op.uses[:3]] + [u[1] for u in op.uses[5:7]]
    ):
        if not (zero_acc and reg is c) and not _fits(reg, cls):
            return _gap(inst, "operand-kind", f"{reg} is not a {cls} register")
    inst.kind, inst.opcode = "mi", op.name
    inst.defs = [(dst, "int")]
    inst.args = [a, b, ("zero", dst.n) if zero_acc else c] + [Imm(int(md.get(k, "0"), 0)) for k in fields]
    if scale:  # then the two scale registers and their modifiers: op_sel / op_sel_hi, first two entries
        bits = [0, 0]
        for word in ("op_sel", "op_sel_hi"):
            bit, default = PACKED_MODIFIERS[word]
            entries = [int(x) for x in md[word].strip("[]").split(",")][:2] if word in md else [default] * 2
            bits = [b | (bit if e else 0) for b, e in zip(bits, entries)]
        inst.args += scales + [Imm(bits[0]), Imm(bits[1])]
    return inst


def lift_smem(inst, mnemonic, ops, mods, oplist):
    """s_load_dword* and s_buffer_load_dword*: sdst, sbase, then a constant offset (the _IMM form), an SGPR
    offset (_SGPR), or an SGPR and offset:N (_SGPR_IMM); glc is the cache policy, the last operand. The same for
    s_store_dword*, s_atomic_* and their s_buffer_ forms, whose first operand is the data they read."""
    if not _need(inst, ops, 3):
        return inst
    md = _mods(mods)
    soff = ops[2]
    if set(md) - {"offset"} - set(_CPOL) or not _INT.match(md.get("offset", "0")):
        return _gap(inst, "lifter", f"modifier {sorted(md)} of a scalar load")
    if isinstance(soff, Imm) and "offset" not in md:
        form, middle = "_IMM", [soff]
    elif isinstance(soff, Reg) and soff.file == "s" and soff.n == 1:
        form = "_SGPR_IMM" if "offset" in md else "_SGPR"
        middle = [soff] + ([Imm(int(md["offset"], 0))] if "offset" in md else [])
    else:
        return _gap(inst, "lifter", f"a scalar load with the offset {inst.asm!r}")
    # A store reads its data register; an atomic too, and returns the old memory value into it when the
    # assembly sets glc (the _RTN form).
    store = re.match(r"^s_(buffer_)?(store|atomic)_", mnemonic) is not None
    rtn = "_RTN" if mnemonic.startswith(("s_atomic_", "s_buffer_atomic_")) and "glc" in md else ""
    op = oplist.ops.get(mnemonic.upper() + form + rtn)
    if op is None:
        return _gap(inst, "not-accepted", f"no instruction {mnemonic.upper()}{form}{rtn} in the list")
    if not op.ok:
        return _refused(inst, op)
    lead = ops[0:2] if store else ops[1:2]  # (data,) base
    regs = lead + [r for r in middle if isinstance(r, Reg)]
    if (
        len(op.uses) != len(lead) + len(middle) + 1
        or len(op.defs) != (0 if store and not rtn else 1)
        or not all(_fits(ops[0], d) for d in op.defs)
        or not all(_fits(r, u[1]) for r, u in zip(regs, op.uses))
    ):
        return _gap(inst, "operand-kind", f"operands of {op.name}: {inst.asm!r}")
    cpol = 0
    for k in md:
        cpol |= _CPOL.get(k, 0)
    inst.kind, inst.opcode, inst.side_effects, inst.counter = "mi", op.name, True, "lgkm"
    inst.defs = [(ops[0], "int")] if op.defs else []
    inst.args = lead + middle + [Imm(cpol)]
    return inst


def lift_generic(inst, mnemonic, ops, mods, oplist):
    """VALU and scalar instructions whose operands are registers and constants in assembly order."""
    form = ""
    base = mnemonic
    for suffix in ("_e32", "_e64", "_sdwa", "_dpp"):
        if mnemonic.endswith(suffix):
            base, form = mnemonic[: -len(suffix)], suffix
    forms = oplist.forms(MNEMONIC_NAMES.get(base, base))
    if not forms:
        return _gap(inst, "not-accepted", f"no instruction named like {mnemonic} in the list")
    if form:
        op = forms.get(form)
    else:
        op = forms.get("") or forms.get("_e64") or forms.get("_gfx9")
    if op is None:
        return _gap(
            inst, "not-accepted", f"{mnemonic} has no form {form or '(plain)'} in the list (it has {sorted(forms)})"
        )
    if not op.ok:
        return _refused(inst, op)
    if _CMOV.match(op.name):
        return _cmov_gap(inst, op, mnemonic, oplist)
    ext = oplist.extended
    if ext:
        # The assembly prints the VCC an instruction writes implicitly behind its results and the VCC it
        # reads implicitly last: neither is an operand. An m0 or vcc that is left is an operand of its own,
        # a destination or a source in that register.
        ops = list(ops)
        if "vcc" in op.writes and len(ops) > len(op.defs) and ops[len(op.defs)] == Special("vcc"):
            del ops[len(op.defs)]
        if "vcc" in op.reads and ops and ops[-1] == Special("vcc"):
            del ops[-1]
        ops = [Reg(o.name, 0, 1) if isinstance(o, Special) and o.name in ("m0", "vcc") else o for o in ops]
    if any(isinstance(o, Special) for o in ops):
        special = [o.name for o in ops if isinstance(o, Special)]
        if ext:
            return _special_gap(inst, op, mnemonic, ops, mods, oplist)
        if not op.defs and not op.side_effects:
            return _gap(inst, "flag-only-result", f"{op.name} defines only {special[0]}")
        explicit = [c for c in op.defs + [u[1] for u in op.uses] if reg_class(c) == ({"s"}, 64)]
        if special == ["vcc"] and not explicit and ops and isinstance(ops[1] if len(ops) > 1 else None, Special):
            ops = [o for o in ops if not isinstance(o, Special)]  # the implicit carry-out of an _e32 form
            inst.notes.append("writes VCC implicitly: the flag is dead for mir ops")
        else:
            return _gap(inst, "special-register", f"{', '.join(special)} as an operand of {op.name}")
    if not op.defs and not op.side_effects and not op.writes:
        return _gap(inst, "flag-only-result", f"{op.name} has no register result")
    md = _mods(mods)
    swap = None
    if _SWAP.match(mnemonic) and len(op.defs) == 2 and len(ops) == 2:
        # Both registers are read and written, each result tied to a source by LLVM: v_swap_b32 vA, vB reads
        # (vB, vA) ($vdst = $src1, $vdst1 = $src0); a permlane swap reads (vA, vB) ($vdst = $vdst_in, $src0_out =
        # $src0), its _e64 form then fi and bound_ctrl.
        swap = [ops[1], ops[0]] if mnemonic.startswith("v_swap") else [ops[0], ops[1]]
        bits = [Imm(1 if md.get(k) is True else int(md.get(k, "0"), 0)) for k in ("fi", "bound_ctrl")]
        for k in ("fi", "bound_ctrl"):
            md.pop(k, None)
        if len(op.uses) == 4:
            swap += bits
        elif any(b.value for b in bits):
            return _gap(inst, "lifter", f"fi or bound_ctrl on {op.name}, which has no operand for them")
    plain = [u for u in op.uses if u[0] is None]
    named = [u[0] for u in op.uses if u[0] is not None]
    sdwa, dpp = form == "_sdwa", form == "_dpp"
    src_mods = any(n.startswith("src") for n in named) and not sdwa and not dpp
    extra = set(md) - {"clamp"} - {k for k in md if f"{k}:{md[k]}" in _OMOD} - set(IMM_MODIFIERS)
    if src_mods:
        extra -= set(PACKED_MODIFIERS)
    if dpp:
        extra -= (
            {"quad_perm", "row_mask", "bank_mask", "bound_ctrl"}
            | set(DPP_CTRL)
            | {k.partition(":")[0] for k in DPP_FLAGS}
        )
    if extra:
        return _gap(inst, "lifter", f"modifier {sorted(extra)} is not mapped")
    if any(o is None for o in ops):
        texts = split_asm(inst.asm)[1]
        aperture = [t for t in texts if re.match(r"^src_(shared|private)_(base|limit)$", t)]
        if aperture:
            inst.rewrite = _aperture_rewrite(inst.asm, texts, aperture[0], oplist)
            return _gap(inst, "special-register", f"{aperture[0]} (an aperture register) as an operand of {op.name}")
        return _gap(inst, "lifter", f"an operand of {inst.asm!r} is not a register or a constant")
    if md.get("dst_unused") == "UNUSED_PRESERVE":
        if md.get("dst_sel", "DWORD") != "DWORD":
            return _preserve_gap(inst, op, mnemonic, ops, mods, md, oplist)
        # dst_sel:DWORD writes every bit, so there is nothing to preserve: UNUSED_PAD gives the same result, and
        # needs no tied old value (which mir cannot pass)
        md["dst_unused"] = "UNUSED_PAD"
        inst.emits = inst.asm.replace("dst_unused:UNUSED_PRESERVE", "dst_unused:UNUSED_PAD")
        inst.notes.append("written with dst_unused:UNUSED_PAD: dst_sel:DWORD writes every bit, the result is the same")
    tied = None
    if len(ops) == len(op.defs) + len(plain) - 1 and len(op.defs) == 1:
        if re.match(r"^S_\w+K_I32$", op.name):
            tied = 0  # the result is also the first source
        elif "MAC" in op.name and form == "_e32":
            tied = len(plain) - 1  # the result is also the last source
    srcs = list(ops[len(op.defs) :]) if swap is None else swap
    if tied is not None:
        srcs.insert(tied, ops[0])
    if op.name in OLD_VALUE_LAST and op.defs and len(srcs) == len(plain) - 1:
        srcs.append(ops[0])  # the value the destination had
    sources = list(srcs)  # the sources of the line: what srcN_modifiers and op_sel entries count
    packed, packed_bits = False, []
    if dpp and op.defs:
        # The first operand of a DPP instruction is the value its result register had (lanes that are not
        # written keep it); then the sources, the control word, the two masks and bound_ctrl.
        ctrl = None
        if "quad_perm" in md:
            q = [int(x) for x in md["quad_perm"].strip("[]").split(",")]
            ctrl = q[0] | q[1] << 2 | q[2] << 4 | q[3] << 6
        for word, base in DPP_CTRL.items():
            if word in md:
                ctrl = base + int(md[word], 0)
        for word, value in DPP_FLAGS.items():
            k, _, v = word.partition(":")
            if k in md and (not v or md[k] == v):
                ctrl = value
        if ctrl is None:
            return _gap(inst, "lifter", f"no DPP control word in {inst.asm!r}")
        srcs = (
            [ops[0]]
            + srcs
            + [Imm(ctrl)]
            + [Imm(int(md.get(k, d), 0)) for k, d in (("row_mask", "0xf"), ("bank_mask", "0xf"), ("bound_ctrl", "0"))]
        )
    if src_mods:
        rest = plain[len(srcs) :]
        if (
            rest
            and rest[0][1] != "imm"
            and op.defs
            and _fits(ops[0], rest[0][1])
            and all(u[1] == "imm" for u in rest[1:])
        ):
            srcs.append(ops[0])  # the value the result register had: the instruction keeps part of it
            if f"src{len(sources)}_modifiers" in named:
                # a source slot of its own (v_cvt_scalef32_pk_fp4_f16 / _bf16: $vdst = $src2): its modifiers and
                # its op_sel entry are that source's, the destination's entry is the one behind it
                sources.append(ops[0])
            rest = rest[1:]
        if (
            rest
            and all(u[1] == "imm" for u in rest)
            and len(rest) in (1, 4)
            and not any(w in md for w in IMM_MODIFIERS)
        ):
            # placeholder immediates behind the sources: op_sel (one), or op_sel, op_sel_hi, neg_lo, neg_hi
            packed, count = True, len(sources)
            packed_bits = [0] * count
            selected = {}
            for word, (bit, default) in PACKED_MODIFIERS.items():
                if word in md and len(rest) == 1 and word != "op_sel":
                    return _gap(inst, "lifter", f"{word} on {op.name}")
                entries = (
                    [int(x) for x in md[word].strip("[]").split(",")]
                    if word in md
                    else [default if len(rest) == 4 else 0] * count
                )
                extra = entries[count:]
                if word == "op_sel" and len(rest) == 1 and op.defs and extra[:1] == [1] and not any(extra[1:]):
                    packed_bits[0] |= DST_OP_SEL  # the entry behind the sources is the destination's
                elif len(entries) < count or any(extra):
                    return _gap(inst, "lifter", f"{word}:{md[word]} of {op.name} with {count} sources")
                packed_bits = [b | (bit if e else 0) for b, e in zip(packed_bits, entries)]
                selected[word] = entries[:count]
            if len(rest) == 4:
                # A packed instruction reads the word op_sel picks for the low half of the result and the one
                # op_sel_hi picks for the high half: of a 64-bit source, maybe only one of the two.
                half = {i for i, s in enumerate(sources) if isinstance(s, Reg) and s.n == 2}
                for i in half:
                    read = {selected["op_sel"][i], selected["op_sel_hi"][i]}
                    inst.unread |= {u for w, u in enumerate(sources[i].units()) if w not in read}
                inst.unread -= {
                    u for j, s in enumerate(sources) if j not in half and isinstance(s, Reg) for u in s.units()
                }
            srcs += [Imm(0)] * len(rest)
    for word in IMM_MODIFIERS:  # the value of an immediate operand, written as a modifier word
        if word in md and len(srcs) < len(plain) and plain[len(srcs)][1] == "imm":
            srcs.append(Imm(IMM_NAMES[md[word]] if md[word] in IMM_NAMES else int(md[word], 0)))
        elif word in md:
            return _gap(inst, "lifter", f"{word}:{md[word]} has no immediate operand in {op.name}")
    if len(srcs) != len(plain):
        return _gap(inst, "lifter", f"{op.name} takes {len(plain)} operands, the line has {len(srcs)}")
    for at, (src, (_, cls)) in enumerate(zip(list(srcs), plain)):
        if cls == "imm":
            if not isinstance(src, Imm):
                return _gap(inst, "operand-kind", f"{src} in an immediate field of {op.name}")
        elif isinstance(src, Imm):
            if reg_class(cls)[1] == 64 and ext and isinstance(src.value, int):
                srcs[at] = ("int64", src.value)  # an integer constant in a 64-bit operand
            elif reg_class(cls)[1] == 64 and ext and isinstance(src.value, float):
                srcs[at] = ("int64", _float_bits(src.value, op.name))
            elif reg_class(cls)[1] != 32:
                return _gap(inst, "lifter", f"a constant in the {cls} operand of {op.name}")
        elif not _fits(src, cls):
            return _gap(inst, "operand-kind", f"{src} is not a {cls} register")
    for dst, cls in zip(ops, op.defs):
        if not _fits(dst, cls):
            return _gap(inst, "operand-kind", f"{dst} is not a {cls} register")
    own = set(IMM_MODIFIERS) | (
        {"quad_perm", "row_mask", "bank_mask", "bound_ctrl"} | set(DPP_CTRL) | {k.partition(":")[0] for k in DPP_FLAGS}
        if dpp
        else set()
    )
    use_mods = packed or bool(set(md) - own) or any(isinstance(s, Reg) and (s.neg or s.abs_) for s in sources)
    if use_mods and not named:
        return _gap(inst, "lifter", f"{op.name} has no modifier operands for {inst.asm!r}")
    args, i = [], 0
    for mod, cls in op.uses:
        if mod is None:
            args.append(srcs[i])
            i += 1
        elif use_mods:  # all of them or none
            m = re.match(r"^src(\d)_modifiers$", mod)
            if m:
                n = int(m.group(1))
                s = sources[n]
                bits = (1 if getattr(s, "neg", False) else 0) | (2 if getattr(s, "abs_", False) else 0)
                args.append(Imm(bits | (packed_bits[n] if packed else 0)))
            elif mod == "clamp":
                args.append(Imm(1 if "clamp" in md else 0))
            elif mod == "omod":
                args.append(
                    Imm(
                        next(
                            (
                                v
                                for k, v in _OMOD.items()
                                if k.partition(":")[0] in md and md[k.partition(":")[0]] == k.partition(":")[2]
                            ),
                            0,
                        )
                    )
                )
            else:
                return _gap(inst, "lifter", f"modifier operand {mod} of {op.name}")
    masks = [str(d) for d, c in zip(ops, op.defs) if _kind(op, c, ext) == "mask"]
    if masks:
        inst.touched = [(d, True) for d in ops[: len(op.defs)]] + [(s, False) for s in srcs if isinstance(s, Reg)]
        return _gap(inst, "mask-result", f"{op.name} defines the lane mask {', '.join(masks)}")
    inst.kind, inst.opcode, inst.side_effects = "mi", op.name, op.side_effects
    inst.defs = [(d, _kind(op, c, ext)) for d, c in zip(ops, op.defs)]
    inst.args = [Reg(a.file, a.lo, a.n) if isinstance(a, Reg) else a for a in args]
    return inst


# The rewrites (gap "rewrite") are FlyDSL code over the register file R of asm2kernel.py's run-time glue G
# (tools/asm2kernel_glue.py). They read and write it only by register text, as the listing writes the operand
# ("v22", "v[22:23]", "s[4:5]") or a flag / M0 ("scc", "vcc", "m0"): G.get(R, text) gives the value however R
# holds those words (a slice of a wider value, or words put together), G.put(R, text, value) writes it; VCC as a
# lane mask is G.mask(R, "vcc"), its words G.ballot of that.
def _get(key):
    return f'G.get(R, "{key}")'


def _put(key, value):
    return f'G.put(R, "{key}", {value})'


def rewrite_call(sub, subst=None, out=None):
    """The lifted instruction ``sub`` as FlyDSL code over the register file R (G.get / G.put, see above): it reads
    its operands and the flags it reads, and writes its results; ``subst`` gives the text of some registers
    (placeholders), ``out`` the name of some results where it differs (a local of the rewrite, not written to R).
    For the author's code between two regions (auto mode)."""
    subst = subst or {}
    out = subst if out is None else out

    def arg(a):
        if isinstance(a, Reg):
            return subst.get(a) or _get(a)
        if isinstance(a, Imm):
            return repr(a.value)
        if a[0] == "int64":
            return f"fx.Int64({a[1]})"
        if a[0] == "zero":
            return f"fx.Vector.filled(({a[1]},), 0, fx.Int32)"
        return repr(a[1])

    flag = {"vcc": 'G.mask(R, "vcc")'}
    words = [arg(a) for a in sub.args] + [f"{r}={flag.get(r) or _get(r)}" for r in sub.reads]
    call = f'fx.rocdl.mir("{sub.opcode}", ' + ", ".join(words)
    results = []  # (local name or None, register text, type)
    for d, _ in sub.defs:
        results.append((out.get(d), str(d), "fx.Int32" if d.n == 1 else f"fx.Vector[fx.Int32, {d.n}]"))
    results += [(None, w, "fx.Boolean") for w in sub.writes][: 2 - len(results)]
    if not results:
        return call + ")"
    types = results[0][2] if len(results) == 1 else "(" + ", ".join(t for *_, t in results) + ")"
    effects = ", side_effects=True" if sub.side_effects else ""
    call += f", type={types}{effects})"
    if len(results) == 1 and results[0][0] is None:
        return _put(results[0][1], call)
    names = [name or f"w{j}" for j, (name, _, _) in enumerate(results)]
    puts = [_put(key, n) for n, (name, key, _) in zip(names, results) if name is None]
    return "\n".join([f"{', '.join(names)} = {call}"] + puts)


def _relift(text, oplist, ops_map=None):
    """Lift the text of a line again; ops_map changes its operands first."""
    mnemonic, optext, mods = split_asm(text)
    ops = [parse_operand(t) for t in optext]
    sub = lift_generic(Inst(text, False), mnemonic, ops_map(ops) if ops_map else ops, mods, oplist)
    if sub.kind == "mi" and oplist.extended:  # the flags it reads and writes, as lift_one gives them
        op = oplist.ops[sub.opcode]
        sub.reads, sub.writes = list(op.reads), list(op.writes)
    return sub


def _special_gap(inst, op, mnemonic, ops, mods, oplist):
    """EXEC, or a half of EXEC or VCC, as an operand: why, and the rewrite where one exists (the value from the
    mask of the active lanes, or the word of VCC from the register file)."""
    names = [o.name for o in ops if isinstance(o, Special)]
    dst = [o.name for o in ops[: len(op.defs)] if isinstance(o, Special)]
    inst.touched = [(o, i < len(op.defs)) for i, o in enumerate(ops) if isinstance(o, Reg)]
    if any(n.startswith("exec") for n in dst):
        return _gap(inst, "exec-write", f"{dst[0]} as the destination of {op.name}")
    subst, half = {}, {}  # half: the placeholder of a destination word of VCC -> its word (0 or 1)

    def placeholders(raw):
        out = []
        for i, o in enumerate(raw):
            if isinstance(o, Special) and o.name in HALF_VALUE:
                r = Reg("s", 10000 + 2 * i, 2 if o.name == "exec" else 1)
                if i < len(op.defs) and o.name in dst:
                    half[r] = int(o.name.endswith("_hi"))
                else:
                    subst[r] = HALF_VALUE[o.name]
                o = r
            out.append(o)
        return out

    sub = _relift(inst.asm, oplist, placeholders)
    if sub.kind == "mi":
        inst.rewrite = rewrite_call(sub, subst, {**subst, **{r: "word" for r in half}})
        for j in half.values():  # the other word of VCC stays
            pair = ["word", HALF_VALUE["vcc_hi"]] if j == 0 else [HALF_VALUE["vcc_lo"], "word"]
            inst.rewrite += "\n" + _put("vcc", f"fx.Vector.from_elements([{', '.join(pair)}], fx.Int32)")
        if any(n.startswith("vcc_") for n in names):
            inst.rewrite += '\n# VCC: the lane mask G.mask(R, "vcc"), its words by G.ballot; G.put takes either'
    reason = "register-half" if any(n.endswith(("_lo", "_hi")) for n in names) else "special-register"
    return _gap(inst, reason, f"{', '.join(names)} as an operand of {op.name}")


# The 64-bit value of an aperture base register: the flat address of address 0 of the LDS (3) or private (5)
# address space, by the addrspacecast LLVM itself lowers with the aperture register.
APERTURE_BASE = (
    "fx.Int64(llvm.ptrtoint(ir.IntegerType.get_signless(64), llvm.addrspacecast(llvm.PointerType.get(), "
    "llvm.inttoptr(llvm.PointerType.get({space}), fx.Int32(0).ir_value()))))"
)


def _aperture_rewrite(asm, texts, name, oplist):
    """src_shared_base / src_private_base as an operand: the line with that value in its place."""
    if name.endswith("_limit"):
        return (
            f"# TODO {name}: no IR value gives the aperture limit; it needs an LLVM change (an intrinsic for it, or "
            "an operand class of the fly-machine-op list that takes the register)"
        )
    k = texts.index(name)
    sub = _relift(asm, oplist, lambda ops: ops[:k] + [Reg("s", 10000, 2)] + ops[k + 1 :])
    if sub.kind != "mi":
        return f"# TODO {name}: the line with a 64-bit SGPR operand in its place is not one mir writes ({sub.why})"
    space = 3 if "shared" in name else 5
    return (
        f"# {name}: the flat address of address 0 of the {'LDS' if space == 3 else 'private'} aperture (llvm, ir: "
        "from flydsl._mlir.dialects import llvm; from flydsl._mlir import ir)\n"
        f"aperture = {APERTURE_BASE.format(space=space)}\n" + rewrite_call(sub, {Reg("s", 10000, 2): "aperture"})
    )


def _preserve_gap(inst, op, mnemonic, ops, mods, md, oplist):
    """SDWA dst_unused:UNUSED_PRESERVE with a partial dst_sel: the rewrite computes the instruction with
    UNUSED_PAD and merges the bits dst_sel writes into the old value (v_bfi_b32)."""
    mask = SDWA_DST_BITS.get(md["dst_sel"])
    sub = _relift(inst.asm.replace("dst_unused:UNUSED_PRESERVE", "dst_unused:UNUSED_PAD"), oplist)
    if sub.kind == "mi" and mask is not None and len(sub.defs) == 1:
        d = sub.defs[0][0]
        new = rewrite_call(sub, {d: "new"})
        merged = f'fx.rocdl.mir("V_BFI_B32_e64", {mask:#x}, new, {_get(d)}, type=fx.Int32)'
        inst.rewrite = f"{new}\n{_put(d, merged)}"
    return _gap(
        inst,
        "tied-preserve",
        f"{op.name} dst_sel:{md['dst_sel']} dst_unused:UNUSED_PRESERVE keeps the other bits of the destination, "
        "an implicit tied use mir cannot pass",
    )


_CMOV = re.compile(r"^S_CMOVK?_[BI](32|64)$")  # s_cmov_b32, s_cmov_b64, s_cmovk_i32


def _cmov_gap(inst, op, mnemonic, oplist):
    """A conditional move `s_cmov D, S`: D = S where SCC is 1, and D keeps its value where SCC is 0. LLVM's
    instruction has no operand for the value D keeps: as an mir it would write D outright, so the line that wrote D
    in front of it would be dead and D no live-in of its region. Never an mir; the rewrite is the select it is,
    `s_cselect D, S, D` (the constant of `s_cmovk_i32` is 16 bits, sign-extended)."""
    texts = split_asm(inst.asm)[1]
    src = texts[1] if len(texts) == 2 else None
    if src is not None and op.name == "S_CMOVK_I32":
        k = parse_operand(src)
        src = str(((k.value & 0xFFFF) ^ 0x8000) - 0x8000) if isinstance(k, Imm) and isinstance(k.value, int) else None
    if src is not None:
        select = "s_cselect_b64" if mnemonic.endswith("_b64") else "s_cselect_b32"
        sub = lift_one(Line(f"{select} {texts[0]}, {src}, {texts[0]}", False), oplist)
        if sub.kind == "mi":
            inst.rewrite = rewrite_call(sub)
    return _gap(
        inst,
        "tied-preserve",
        f"{op.name} keeps the value of its destination where SCC is 0, an implicit tied use mir cannot pass",
    )


def _vskip(inst, ops):
    """s_setvskip SRC, BIT: VSKIP = bit BIT of SRC. Never an mir."""
    src, bit = (ops + [None, None])[:2]
    if isinstance(src, Imm) and isinstance(bit, Imm) and not (src.value >> (bit.value & 31)) & 1:
        inst.vskip = {"off": True}
    elif isinstance(src, Reg) and src.file == "s" and src.n == 1 and isinstance(bit, (Imm, Reg)):
        inst.vskip = {"sreg": str(src), "bit": bit.value & 31 if isinstance(bit, Imm) else str(bit)}
    else:
        return _gap(inst, "vskip", f"s_setvskip with operands the tool cannot read: {inst.asm!r}")
    if "sreg" in inst.vskip:
        why = "opens a skip range: the vector instructions up to the next s_setvskip run only if the bit is clear"
    else:
        why = "closes a skip range"
    return _gap(inst, "vskip", why)


_NO_DEF = re.compile(
    r"^(s_cmp|s_bitcmp|v_cmp|s_cbranch|s_branch|s_endpgm|ds_write|\w+_store_|s_set|s_waitcnt|s_nop|s_barrier)"
)
_SWAP = re.compile(r"^v_(swap|permlane(16|32)_swap)_b32")  # writes both of its register operands
_CARRIED_TEXT = {"vcc": "vcc", "vcc_lo": "vcc", "vcc_hi": "vcc", "m0": "m0", "scc": "scc"}


def lift_one(line, oplist):
    inst = Inst(line.asm, line.pad)
    mnemonic, optext, mods = split_asm(line.asm)
    ops = [parse_operand(t) for t in optext]
    if mnemonic == "s_waitcnt":
        fields = dict(re.findall(r"(vmcnt|lgkmcnt|expcnt)\((\d+)\)", line.asm))
        if fields:
            args = ", ".join(f"{k}={fields[k]}" for k in ("vmcnt", "lgkmcnt", "expcnt") if k in fields)
        elif len(optext) == 1 and isinstance(ops[0], Imm):
            args = str(ops[0].value & 0xFFFF)
        else:
            return _gap(inst, "lifter", "a wait whose counters the tool cannot read")
        inst.kind, inst.call = "wait", f"fx.rocdl.s_waitcnt({args})"
        inst.args = [(k, int(v)) for k, v in fields.items()]
        return inst
    if mnemonic == "s_nop":
        if len(ops) != 1 or not isinstance(ops[0], Imm):
            return _gap(inst, "lifter", "a nop without a count")
        inst.kind, inst.call = "nop", f"fx.rocdl.s_nop({ops[0].value})"
        return inst
    if mnemonic == "s_barrier":
        inst.kind, inst.call = "barrier", "fx.rocdl.s_barrier()"
        return inst
    if mnemonic == "v_nop" and not optext:
        # No result and no effect but one wait state: an mir without a result is removed, so it is written as the
        # wait state it is, s_nop 0 (counted with the nops)
        inst.kind, inst.call, inst.pad, inst.emits = "nop", "fx.rocdl.s_nop(0)", True, "s_nop 0"
        inst.notes.append("v_nop written as s_nop 0: one wait state, no result")
        return inst
    if re.match(r"^(s_cbranch|s_branch|s_endpgm|s_call|s_trap|s_rfe)", mnemonic):
        return _gap(inst, "control-flow", "a branch or the end of the program")
    try:  # a line the tool cannot read is a line not written, never the end of the lift
        if mnemonic == "s_setvskip":
            _vskip(inst, ops)
        elif mnemonic.startswith("s_set_gpr_idx_"):
            _gap(inst, "vgpr-index", f"{mnemonic}: the VGPR operands up to s_set_gpr_idx_off are relative to M0")
        elif re.match(r"^ds_", mnemonic):
            lift_ds(inst, mnemonic, ops, mods, oplist)
        elif re.match(r"^buffer_(load|store|atomic)_", mnemonic):
            lift_mubuf(inst, mnemonic, ops, mods, oplist)
        elif re.match(r"^global_(load|store|atomic)_", mnemonic):
            lift_global(inst, mnemonic, ops, mods, oplist)
        elif re.match(r"^v_s?mfmac?_", mnemonic):
            lift_mfma(inst, mnemonic, ops, mods, oplist)
        elif re.match(r"^s_(buffer_)?(load_dword|store_dword|atomic_)", mnemonic):
            lift_smem(inst, mnemonic, ops, mods, oplist)
        else:
            lift_generic(inst, mnemonic, ops, mods, oplist)
    except (IndexError, KeyError, ValueError, TypeError, AttributeError) as e:
        inst = _gap(Inst(line.asm, line.pad), "lifter", f"the tool cannot read the line ({type(e).__name__}: {e})")
    if inst.gap == "implicit-read" and re.match(r"^flat_(load|store)_", mnemonic):
        # FLAT reads FLAT_SCR for a scratch address; for a global one the global_ form does the same
        text = f"global_{mnemonic[5:]} {', '.join(optext + ['off'])} {' '.join(mods)}"
        sub = lift_one(Line(text.strip(), False), oplist)
        if sub.kind == "mi":
            inst.rewrite = "# where the address is a global one (not in the LDS or scratch aperture)\n"
            inst.rewrite += rewrite_call(sub)
    if inst.kind == "mi" and oplist.extended:
        op = oplist.ops[inst.opcode]
        inst.reads, inst.writes = list(op.reads), list(op.writes)
        if re.match(r"^(BUFFER_LOAD_\w+_LDS_|GLOBAL_LOAD_LDS_)", inst.opcode):
            inst.lds = "load"
        elif inst.opcode.startswith("DS_") and op.side_effects:
            inst.lds = "access"
    if inst.kind == "gap":
        if not inst.touched:
            # What the text says it touches, guessed so that no guess hides a value: every register operand is
            # read, the first one (both of a swap; none of a store or a scalar compare) is a result as well, so a
            # guessed result never ends the value that was in the register. VCC (or a half of it), M0 and SCC are
            # registers of the file R too; EXEC is the control flow's (asm2kernel.py).
            regs = [
                Reg(_CARRIED_TEXT[o.name], 0, 1) if isinstance(o, Special) and o.name in _CARRIED_TEXT else o
                for o in ops
            ]
            regs = [r for r in regs if isinstance(r, Reg)]
            n_def = (
                2 if _SWAP.match(mnemonic) else 1 if mnemonic.startswith("v_cmp") or not _NO_DEF.match(mnemonic) else 0
            )
            inst.touched = [(r, True) for r in regs[:n_def]] + [(r, False) for r in regs]
            inst.guessed = True
            if re.match(r"^s_(bit)?cmp", mnemonic):
                inst.touched.append((Reg("scc", 0, 1), True))
        if re.match(r"^(buffer_|global_|flat_|scratch_)", mnemonic):
            inst.counter = "vm"
        elif re.match(r"^(ds_|s_load_|s_buffer_load)", mnemonic):
            inst.counter = "lgkm"
    return inst


# --------------------------------------------------------------------------------------------------
# Values: which definition is in which register
# --------------------------------------------------------------------------------------------------


@dataclass
class Value:
    name: str
    file: str
    lo: int
    n: int
    kind: str  # int or mask
    origin: str  # "in", "def", "gap"
    k: int = -1  # the instruction that defines it
    read: bool = False
    first_read: int = -1
    gap_reader: int = -1  # the first unwritten line that reads it
    read_as_int: bool = False
    implicit: bool = False  # SCC or VCC written without an operand: a result of the call only if it is read
    read_implicitly: bool = False  # read by an instruction through scc= / vcc= / m0=

    @property
    def reg(self):
        return Reg(self.file, self.lo, self.n)

    @property
    def type(self):
        if self.file == "vcc" and not self.implicit:
            # an instruction that names VCC as its destination: a 64-bit scalar result, or the one bit per lane
            # an implicit reader takes (vcc= is i1)
            return "fx.Boolean" if self.read_implicitly else "fx.Int64"
        if self.file in CARRIED:
            return CARRIED[self.file]
        if self.kind == "mask":
            return "fx.Boolean"
        return "fx.Int32" if self.n == 1 else f"W{self.n}"

    @property
    def place(self):
        if self.file == "vcc" and not self.implicit and self.origin == "def":
            return '"vcc"'  # written to VCC where the instruction names it
        if self.file in CARRIED:
            return None  # the register is the place
        cls = {"v": "V", "s": "SG", "a": "AG"}[self.file]
        return f"{cls}[{self.lo}]" if self.n == 1 else f"{cls}[{self.lo}:{self.lo + self.n}]"


def _merge(ranges):
    """Union of the ranges that share a register: [(file, lo, end)] -> merged, sorted. Neighbours stay apart."""
    out = []
    for f, lo, hi in sorted(ranges):
        if out and out[-1][0] == f and lo < out[-1][2]:
            out[-1] = (f, out[-1][1], max(hi, out[-1][2]))
        else:
            out.append((f, lo, hi))
    return out


class Flow:
    """The fragment as definitions and uses of 32-bit registers."""

    def __init__(self, insts, groups=(), extended=False, live_out=None):
        self.insts = insts
        self.extended = extended
        self.live_out = live_out  # registers code behind the fragment reads: {(file, number)}; None: unknown
        self.values = []
        self.bind = {}  # (file, number) -> (Value, word)
        self.exprs = {}  # instruction index -> [argument text]
        self.keywords = {}  # instruction index -> {"scc" / "vcc" / "m0": value text}
        self.violations = []  # (instruction index, reason, text): M0 / SCC / VCC that no register can carry
        self.results = {}  # instruction index -> [Value]
        self.assembled = []  # (instruction index, register) operands put together from several values
        self.mismatch = []
        self.lineage = {}  # MFMA result -> the live-in its accumulation started from
        self.unread_words = False  # an operand has a word the instruction does not read (_unread_word())
        self._versions = Counter()
        live_in = self._live_in_ranges(groups)
        self.live_in = []
        for f, lo, hi in live_in:
            name = f"in_{f}{lo}" if hi == lo else f"in_{f}{lo}_{hi}"
            self.live_in.append(self._new(Value(name, f, lo, hi - lo + 1, "int", "in")))
        self._run()

    def _reads(self, inst):
        if inst.kind == "mi":
            return [a for a in inst.args if isinstance(a, Reg)]
        if inst.kind == "gap":
            return [r for r, is_def in inst.touched if not is_def]
        return []

    def _writes(self, inst):
        if inst.kind == "mi":
            return [d for d, _ in inst.defs]
        if inst.kind == "gap":
            return [r for r, is_def in inst.touched if is_def]
        return []

    def _live_in_ranges(self, groups):
        """What written instructions read before the fragment writes it. A line that is not written reads
        nothing of the region: the author's code for it reads its own values."""
        defined, ranges = set(), list(groups)
        for inst in self.insts:
            if inst.loop_control:
                continue
            for reg in self._reads(inst) if inst.kind == "mi" else []:
                run = []
                for u in ([] if reg.file in CARRIED else reg.units()) + [None]:  # M0, SCC, VCC are no live-ins
                    if u is not None and u not in defined and u not in inst.unread:
                        run.append(u)
                    elif run:
                        ranges.append((run[0][0], run[0][1], run[-1][1] + 1))
                        run = []
            defined.update(u for reg in self._writes(inst) for u in reg.units())
        return [(f, lo, hi - 1) for f, lo, hi in _merge(ranges)]

    def _new(self, value):
        self.values.append(value)
        for w, u in enumerate(value.reg.units()):
            self.bind[u] = (value, w)
        return value

    def _carried(self, k, file):
        """The value in M0, SCC or VCC for a reader; a violation if no instruction of the fragment wrote it."""
        if (file, 0) not in self.bind:
            self.violations.append(
                (
                    k,
                    "register-carry",
                    f"reads {file.upper()}, which no instruction of the fragment writes "
                    "in front of it: the register carries a value only from a named instruction of the same block",
                )
            )
            return "None"
        value = self.bind[(file, 0)][0]
        if not value.read:
            value.first_read = k
        value.read = True
        return value.name

    def _expr(self, k, reg, want="int"):
        inst = self.insts[k]
        # A lane mask a vector instruction with a vector result wrote (a carry-out) is per lane for LLVM, and a
        # scalar operand refuses a per-lane value unless it is a Boolean: VCC read by a lane-mask operation is one
        # (MASK_SALU), an SGPR pair never. A writer with scalar results only (v_cmp_*_e64) gives one value.
        writer = None
        if reg.file == "vcc" and inst.opcode not in MASK_SALU:
            writer = self.bind.get(("vcc", 0), (None,))[0]
        elif reg.file == "s" and reg.n == 2 and reg.units()[0] in self.bind:
            value, w = self.bind[reg.units()[0]]
            writer = value if (value.n, w) == (2, 0) else None
        if (
            writer is not None
            and inst.opcode.startswith("S_")
            and writer.origin == "def"
            and self.insts[writer.k].opcode.startswith("V_")
            and any(d.file in ("v", "a") for d, _ in self.insts[writer.k].defs)
        ):
            self.violations.append(
                (
                    k,
                    "mask-as-scalar",
                    f"{inst.opcode} reads {reg} as a 64-bit value; {self.insts[writer.k].opcode} wrote it",
                )
            )
            return "None"
        if reg.file == "m0" and inst.opcode == "V_WRITELANE_B32" and isinstance(inst.args[0], Reg):
            self.violations.append((k, "m0-operand", f"{inst.opcode}: an SGPR value and M0 as the lane select"))
            return "None"
        if reg.file in CARRIED:
            if reg.file not in OPERAND_FROM_CARRIED and (reg.file, 0) in self.bind:
                self.violations.append(
                    (
                        k,
                        "register-carry",
                        f"names {reg.file} as an operand: the instruction that computes the value "
                        f"writes {reg.file.upper()} only for a reader that reads it implicitly ({reg.file}=)",
                    )
                )
            return self._carried(k, reg.file)
        unread = self.insts[k].unread
        if unread & set(reg.units()):
            # a word the operand names but the instruction does not read: undefined, so it ties no register
            self.assembled.append((k, str(reg)))
            self.unread_words = True
            words = []
            for u in reg.units():
                if u in unread:
                    words.append("_unread_word()")
                    continue
                value, w = self.bind[u]
                if not value.read:
                    value.first_read = k
                value.read = True
                words.append(value.name if value.n == 1 else f"{value.name}[{w}]")
            return f"fx.Vector.from_elements([{', '.join(words)}], fx.Int32)"
        got = [self.bind[u] for u in reg.units()]
        for value, _ in got:
            if not value.read:
                value.first_read = k
            value.read = True
        first, w0 = got[0]
        if all(v is first and w == w0 + i for i, (v, w) in enumerate(got)):
            if first.kind != want:
                if want == "mask" and first.origin != "def" and not first.read_as_int:
                    first.kind = "mask"  # a live-in that a mask operand reads is a lane mask
                else:
                    self.mismatch.append((k, str(reg), first.kind, want))
            elif want == "int":
                first.read_as_int = True
            if reg.n == first.n:
                return first.name
            return f"{first.name}[{w0}]" if reg.n == 1 else f"{first.name}[{w0}:{w0 + reg.n}]"
        self.assembled.append((k, str(reg)))
        words = [v.name if v.n == 1 else f"{v.name}[{w}]" for v, w in got]
        return f"fx.Vector.from_elements([{', '.join(words)}], fx.Int32)"

    def _run(self):
        # Unwritten lines behind the last written one run after the region: what they read of the region's
        # results is a live-out, as the registers hold it in front of the first of them.
        last = max(
            (k for k, i in enumerate(self.insts) if i.kind in ("mi", "barrier") and not i.loop_control), default=-1
        )
        exit_bind, self.trailing_reads = None, set()
        for k, inst in enumerate(self.insts):
            if inst.loop_control:
                continue
            if k > last and exit_bind is None:
                exit_bind = dict(self.bind)
            if k > last and inst.kind == "gap":
                self.trailing_reads |= {u for reg in self._reads(inst) for u in reg.units()}
            if inst.kind == "mi":
                op_kinds = self._arg_kinds(inst)
                out = []
                for a, want in zip(inst.args, op_kinds):
                    if isinstance(a, Reg):
                        out.append(self._expr(k, a, want))
                    elif isinstance(a, Imm):
                        out.append(repr(a.value))
                    elif a[0] == "zero":  # the constant 0 in an operand of several registers
                        out.append(f"fx.Vector.filled(({a[1]},), 0, fx.Int32)")
                    elif a[0] == "int64":
                        out.append(f"fx.Int64({a[1]})")
                    else:
                        out.append(repr(a[1]))
                # An MFMA result continues the accumulation of its accumulator operand (the third; an SMFMAC's
                # is the last).
                started = None
                at = 5 if inst.opcode.startswith("V_SMFMAC_") else 2
                if re.match(r"^V_S?MFMAC?_", inst.opcode) and isinstance(inst.args[at], Reg):
                    acc = self.bind[inst.args[at].units()[0]][0]
                    started = self.lineage.get(acc.name, acc.name if acc.origin != "def" else None)
                    self.lineage.pop(acc.name, None)  # continued here: no longer the end of its chain
                self.exprs[k] = out
                self.keywords[k] = {r: self._carried(k, r) for r in inst.reads}  # scc=, vcc=, m0=
                for r in inst.reads:
                    if (r, 0) in self.bind:
                        self.bind[(r, 0)][0].read_implicitly = True
                self.results[k] = []
                for reg, kind in inst.defs:
                    self._versions[(reg.file, reg.lo)] += 1
                    n = self._versions[(reg.file, reg.lo)]
                    name = f"{reg.file}_{n}" if reg.file in CARRIED else f"{reg.file}{reg.lo}_{n}"
                    self.results[k].append(self._new(Value(name, reg.file, reg.lo, reg.n, kind, "def", k)))
                    if started:
                        self.lineage[name] = started
                for r in inst.writes:  # SCC / VCC written without an operand: whatever was there is gone
                    self._versions[(r, 0)] += 1
                    self.results[k].append(
                        self._new(Value(f"{r}_{self._versions[(r, 0)]}", r, 0, 1, "int", "def", k, implicit=True))
                    )
            elif inst.kind == "gap":
                for reg in self._reads(inst):  # not a use in the region: the author's code for this line reads it
                    for u in reg.units():
                        if u in self.bind and self.bind[u][0].gap_reader < 0:
                            self.bind[u][0].gap_reader = k
                for reg in self._writes(inst):
                    if reg.file in CARRIED:
                        self.bind.pop((reg.file, 0), None)  # no instruction of the region wrote what is there now
                    else:
                        self._new(Value(f"gap{k}_{reg.file}{reg.lo}", reg.file, reg.lo, reg.n, "int", "gap", k))
                for r in inst.writes:
                    self.bind.pop((r, 0), None)
        # A flag the code behind the fragment reads (--live-out scc / vcc: the branch that ends the block) is one
        # more result of the region, a Boolean: the FlyDSL control flow takes it as its condition.
        self.flag_outs = []
        for f in ("scc", "vcc"):
            v = self.bind.get((f, 0), (None,))[0]
            if self.live_out is not None and (f, 0) in self.live_out and v is not None and v.origin == "def":
                v.read = True
                self.flag_outs.append(v)
        # A value in M0 or VCC as a destination is only there if a reader takes it from the register; an
        # instruction whose only result is a flag needs a reader of the flag.
        for k, vals in self.results.items():
            inst = self.insts[k]
            for v in vals:
                if v.file in CARRIED and not v.implicit and not v.read:
                    self.violations.append(
                        (
                            k,
                            "register-carry",
                            f"writes {v.file.upper()}, but no instruction of the fragment reads "
                            "the value from there before it is written again or the fragment ends",
                        )
                    )
            if vals and all(v.implicit for v in vals) and not inst.side_effects and not any(v.read for v in vals):
                self.violations.append(
                    (k, "flag-only-result", f"{inst.opcode}: no instruction of the fragment reads its flag")
                )
        # What is in the registers at the end: each value with the words of it that are still there.
        self.at_exit = []
        bound = self.bind if exit_bind is None else exit_bind
        for value in self.values:
            words = [w for w, u in enumerate(value.reg.units()) if bound.get(u) == (value, w)]
            if words and value.file not in CARRIED:
                self.at_exit.append((value, words))
        # The live-outs: results of the region that are still there, one entry per run of consecutive words
        # (what is left of a wide value whose middle was overwritten is two entries). A lane mask cannot be
        # cut in two. With the registers known that code behind the fragment reads (--live-out), only those.
        self.outs = [
            (v, run)
            for v, w in self.at_exit
            if v.origin == "def" and not (v.kind == "mask" and len(w) != v.n)
            for run in _runs(
                [
                    i
                    for i in w
                    if self.live_out is None
                    or (v.file, v.lo + i) in self.live_out
                    or (v.file, v.lo + i) in self.trailing_reads
                ]
            )
        ]
        # Values of unwritten lines that written ones read: parameters, listed with the live-ins
        self.inputs = self.live_in + [v for v in self.values if v.origin == "gap" and v.read]

    def _arg_kinds(self, inst):
        """int / mask per argument: with the first mir, a 64-bit scalar register operand of a VALU instruction is a lane mask."""
        if self.extended:
            return ["int"] * len(inst.args)
        return [
            "mask" if isinstance(a, Reg) and a.file == "s" and a.n == 2 and inst.opcode.startswith("V_") else "int"
            for a in inst.args
        ]

    def taken(self, k):
        """The results the call for instruction k takes: its register results, then the flags up to the last one read."""
        vals = self.results[k]
        flags = [v for v in vals if v.implicit]
        last = max((i for i, v in enumerate(flags) if v.read), default=-1)
        return [v for v in vals if not v.implicit] + flags[: last + 1]

    def dead(self):
        """{instruction: [results that are gone at the end without having been read]}.

        With the first mir a result that nothing uses has no placement (the placement is an op on the
        value and goes with it), and a compiler="check" region reports the register as unassigned. With the
        extended mir out= places such a result; what is left is the kept instruction none of whose
        results is used, which is an error.
        """
        alive = {id(v) for v, _ in self.at_exit}
        flagged = {k for k, _, _ in self.violations}
        out = {}
        for k, vals in self.results.items():
            regs = [v for v in vals if v.file not in CARRIED]
            gone = [v for v in regs if not v.read and v.gap_reader < 0 and id(v) not in alive]
            used = len(gone) < len(regs) or any(v.read for v in vals if v.file in CARRIED)
            if k not in flagged and gone and not (self.extended and used):
                out[k] = gone
        return out

    def control_only(self):
        """With --live-out: instructions none of whose results is read in the fragment or behind it. In a
        listing a compiler made, their readers are branches and compares, which FlyDSL's control flow writes
        again (the start value of a loop counter in front of the loop, a lane id only a branch condition reads).
        A result an unwritten line of the fragment reads is not left: that line's code (a rewrite) needs it,
        and the line cuts the fragment there."""
        live = {id(v) for v, _ in self.outs}
        return [
            k
            for k, vals in self.results.items()
            if not self.insts[k].side_effects and not any(v.read or v.gap_reader >= 0 or id(v) in live for v in vals)
        ]


def _runs(words):
    """[0, 1, 2, 6, 7] -> [[0, 1, 2], [6, 7]]"""
    out = []
    for w in words:
        if out and w == out[-1][-1] + 1:
            out[-1].append(w)
        else:
            out.append([w])
    return out


def out_key(v, words):
    """The key of a live-out in LIVE_OUT and in the region's result: the value's name, and for a run of words
    that does not start at its first word, the word it starts at."""
    return v.name if words[0] == 0 else f"{v.name}_w{words[0]}"


def parse_regs(text):
    """{(file, number)} of "v[0:3],s4,s[8:9],scc"; None for None."""
    if text is None:
        return None
    units = set()
    for t in filter(None, (x.strip() for x in re.split(r",(?![^\[]*\])", text))):
        if t in ("scc", "vcc"):
            units.add((t, 0))
            continue
        reg = parse_operand(t)
        if not isinstance(reg, Reg):
            raise SystemExit(f"asm2region: {t!r} is not a register")
        units.update(reg.units())
    return units


def live_behind(insts, start, live_out):
    """The registers read behind line start-1 of the fragment: by the lines from start on (written or not:
    the author's code for an unwritten line reads its operands), then by the code behind the fragment."""
    if live_out is None:
        return None
    live = set(live_out)
    for inst in reversed(insts[start:]):
        if inst.loop_control:
            continue
        if inst.kind == "mi":
            writes = [d for d, _ in inst.defs]
            reads = [r for r in inst.args if isinstance(r, Reg)]
        else:
            writes = [r for r, d in inst.touched if d]
            reads = [r for r, d in inst.touched if not d]
        live -= {u for r in writes for u in r.units()}
        live |= {u for r in reads for u in r.units() if u not in inst.unread}
    return live


GPR_IDX_MODE = {"SRC0": 1, "SRC1": 2, "SRC2": 4, "DST": 8}  # the bits of the mode operand (M0[15:12])


def _gpr_idx(idx):
    """(text of the index, [modes]) of the operands of s_set_gpr_idx_on, or None."""
    src = parse_operand(idx[0]) if idx else None
    modes = re.findall(r"SRC0|SRC1|SRC2|DST", idx[1]) if len(idx) > 1 else []
    if isinstance(src, Reg) and src.file == "s" and src.n == 1:
        return f"({_get(src)} & 0xFF)", modes
    if isinstance(src, Imm) and isinstance(src.value, int):
        return str(src.value & 0xFF), modes
    return None


def _gpr_idx_on_rewrite(idx):
    """s_set_gpr_idx_on: M0[7:0] = the index, M0[15:12] = the mode; the other bits of M0 stay."""
    got = _gpr_idx(idx)
    if got is None or not got[1]:
        return f"# TODO s_set_gpr_idx_on with operands the tool cannot read: {', '.join(idx)}"
    bits = sum(GPR_IDX_MODE[m] for m in got[1]) << 12
    m0 = _put("m0", f'({_get("m0")} & ~0xF0FF) | {got[0]} | {bits:#x}')
    return f"# the lines up to s_set_gpr_idx_off read the index themselves; M0 as the instruction leaves it:\n{m0}"


def _gpr_idx_rewrite(inst, idx, top):
    """A line behind s_set_gpr_idx_on as FlyDSL code: an operand the mode makes relative, vN, is element i of the
    registers vN..v<top> held as one fx.Vector (a dynamic index, which LLVM selects as s_set_gpr_idx_on itself);
    a relative destination is a vector.insert at i, written back. The registers one by one: G.get / G.put of
    "v<N + k>" (a register no code wrote is G's undef)."""
    got = _gpr_idx(idx)
    ops = [parse_operand(t) for t in split_asm(inst.asm)[1]]
    nd = len(inst.defs) if inst.kind == "mi" else 0
    slots = {"DST": 0 if nd else None, "SRC0": nd, "SRC1": nd + 1, "SRC2": nd + 2}
    todo = f"# TODO VGPR indexing ({', '.join(idx)}): "
    if got is None or not got[1] or inst.kind != "mi":
        return todo + ("a line the tool does not lift" if inst.kind != "mi" else "operands the tool cannot read")
    index, modes = got
    rel = [ops[slots[m]] for m in modes if slots[m] is not None and slots[m] < len(ops)]
    rel = [Reg("v", o.lo, o.n) for o in rel if isinstance(o, Reg) and o.file == "v"]
    plain = [Reg(o.file, o.lo, o.n) if isinstance(o, Reg) else o for o in ops]
    if any(plain.count(r) != 1 for r in rel):
        return todo + "a register the line names both relative and absolute"
    if any(r.n > 2 or (r.n == 2 and r.lo % 2) for r in rel):
        return todo + "a relative operand wider than 64 bits (how the hardware forms its registers is not measured)"
    if not rel:
        return "# the line has no VGPR operand the index makes relative: as written\n" + rewrite_call(inst)
    lines = [f"i = {index}  # M0[7:0]: the index s_set_gpr_idx_on put there"]
    subst = {}
    # A 64-bit operand v[N:N+1] (N even) is the registers N + i and (N + i) | 1: with an odd index the hardware
    # reads the first register twice (measured on gfx942, v_pk_mul_f32 under gpr_idx(SRC0)).
    for r in rel:
        name, n = f"rel_v{r.lo}", top - r.lo + 1
        lines.append(
            f'{name} = fx.Vector.from_elements([G.get(R, f"v{{{r.lo} + k}}") for k in range({n})], '
            f"fx.Int32)  # v{r.lo}..v{top}"
        )
        subst[r] = f"{name}[i]" if r.n == 1 else f"fx.Vector.from_elements([{name}[i], {name}[i | 1]], fx.Int32)"
    dst = plain[0] if "DST" in modes and nd and plain[0] in rel else None
    lines.append(rewrite_call(inst, subst, {dst: "new"} if dst else None))
    if dst:
        name, n = f"rel_v{dst.lo}", top - dst.lo + 1
        lines.append("# (vector, ir: from flydsl._mlir.dialects import vector; from flydsl._mlir import ir)")
        for j in range(dst.n):  # a 64-bit destination: the same registers as a 64-bit operand (not measured)
            word, at = ("new" if dst.n == 1 else f"new[{j}]"), ("i | 1" if j else "i")
            lines.append(
                f"{name} = fx.Vector(vector.insert({word}.ir_value(), {name}, [fx.Index({at}).ir_value()], "
                "[ir.ShapedType.get_dynamic_size()]))"
            )
        lines.append(f'[G.put(R, f"v{{{dst.lo} + k}}", {name}[k]) for k in range({n})]')
    return "\n".join(lines)


def mark_ranges(insts):
    """The lines behind a line that sets a mode, up to the line that ends it.

    s_set_gpr_idx_on .. s_set_gpr_idx_off: the VGPR operands of the instructions between are relative to an index
    in M0, so none of them is written as it stands (vgpr-index); each gets a rewrite with a dynamic index of an
    fx.Vector (_gpr_idx_rewrite). s_setvskip: the lines between stay written; the ranges are returned, [{"on",
    "off", "sreg", "bit", "skipped", "always"}] (line numbers), for the driver, which puts the skipped (vector)
    lines in a uniform if; the scalar ones (always) run regardless.
    """
    ranges, cur, idx, top = [], None, None, None
    for k, inst in enumerate(insts):
        mnemonic = inst.asm.split()[0]
        if mnemonic == "s_set_gpr_idx_on":
            idx = split_asm(inst.asm)[1]
            inst.rewrite = inst.rewrite or _gpr_idx_on_rewrite(idx)
        elif mnemonic == "s_set_gpr_idx_off":
            idx = None
            inst.rewrite = "# s_set_gpr_idx_off: the indexing ends (MODE.gpr_idx_en = 0); M0 keeps the index"
        elif idx is not None and not inst.pad and inst.gap != "vgpr-index":
            if inst.kind == "mi":
                inst.touched = [(d, True) for d, _ in inst.defs] + [(r, False) for r in inst.args if isinstance(r, Reg)]
            if top is None:  # the registers an index can reach: up to the highest VGPR the listing names
                named = [parse_operand(t) for i in insts for t in split_asm(i.asm)[1]]
                top = max((o.lo + o.n - 1 for o in named if isinstance(o, Reg) and o.file == "v"), default=0)
            rewrite = _gpr_idx_rewrite(inst, idx, top)
            mode = idx[1] if len(idx) > 1 else "gpr_idx(?)"
            _gap(inst, "vgpr-index", f"behind s_set_gpr_idx_on {', '.join(idx)}: the {mode} operands are relative")
            inst.rewrite = rewrite
        if inst.vskip:
            if cur is not None:
                cur["off"] = k
                ranges.append(cur)
                cur = None
            if "sreg" in inst.vskip:
                cur = {"on": k, "off": None, **inst.vskip, "skipped": [], "always": []}
        elif cur is not None and not inst.pad:
            cur["always" if mnemonic.startswith("s_") else "skipped"].append(k)
    if cur is not None:
        ranges.append(cur)
    return ranges


def skip_if(insts, ranges, lo=0):
    """{"sreg", "bit"} when every written line of insts (lines lo.. of the fragment) is a skipped line of one
    s_setvskip range; "mixed" when some are; None when none is."""
    written = {lo + k for k, i in enumerate(insts) if i.kind in ("mi", "barrier") and not i.loop_control}
    hit = [r for r in ranges if written & set(r["skipped"])]
    if not hit:
        return None
    if len(hit) == 1 and written <= set(hit[0]["skipped"]):
        return {"sreg": hit[0]["sreg"], "bit": hit[0]["bit"]}
    return "mixed"


def settle(insts, groups=(), extended=False, loop=False, results=True, live_out=None):
    """The flow of the fragment once nothing more has to be taken out of it.

    Taken out, and looked at again each time: an instruction that reads M0 / SCC / VCC from a register no
    instruction of the fragment wrote, or writes one for no reader; an instruction whose only result is a
    flag nobody reads; with live_out, an instruction none of whose results anything reads (left to FlyDSL's
    control flow); and (results=True) an instruction whose result is overwritten unread. The instructions
    between s_set_gpr_idx_on and _off are taken out first (mark_ranges).
    """
    mark_ranges(insts)
    while True:
        if loop:
            mark_loop_control(insts)
        flow = Flow(insts, groups, extended, live_out)
        out = list(flow.violations)
        if not out and live_out is not None:
            dropped = flow.control_only()
            for k in dropped:
                insts[k].loop_control = True
                insts[k].control = "read only by control flow, left to FlyDSL"
            if dropped:
                continue
        if not out and results:
            for k, gone in flow.dead().items():
                regs = ", ".join(str(v.reg) for v in gone)
                some = "the result" if len(gone) == len(insts[k].defs) else f"one result ({regs})"
                out.append((k, "dead-result", f"{insts[k].opcode}: {some} is overwritten before anything reads it"))
        if not out:
            return flow
        for k, reason, why in out:
            inst = insts[k]
            if inst.kind == "mi":  # what it reads and writes stays known, the flags it reads or writes implicitly too
                touched = [(d, True) for d, _ in inst.defs] + [(r, False) for r in inst.args if isinstance(r, Reg)]
                touched += [(Reg(w, 0, 1), True) for w in inst.writes] + [(Reg(r, 0, 1), False) for r in inst.reads]
                if reason == "register-carry":  # M0 / VCC as a value of the register file between the regions
                    inst.rewrite = '# outside a compiler="check" region (the compiler copies the value into M0 / VCC)\n'
                    inst.rewrite += rewrite_call(inst)
                elif reason == "mask-as-scalar":  # the lane mask as its 64-bit value: the ballot of its lanes
                    named = re.search(r"reads (\S+) as a 64-bit value", why).group(1)
                    masks = {a: f'G.ballot(G.mask(R, "{a}"))' for a in inst.args if str(a) == named}
                    inst.rewrite = f'# outside a compiler="check" region: {named} as the ballot of its lanes\n'
                    inst.rewrite += rewrite_call(inst, masks, {})
                elif reason == "m0-operand":  # outside a region the compiler puts the lane select into M0 itself
                    inst.rewrite = '# outside a compiler="check" region (the compiler moves the lane select into M0)\n'
                    inst.rewrite += rewrite_call(inst)
                elif reason == "flag-only-result":  # the flag as a value of the register file for its reader
                    inst.rewrite = "# outside the region: its flag goes on in the register file\n"
                    inst.rewrite += rewrite_call(inst)
                _gap(inst, reason, why)
                inst.touched = touched


def mark_loop_control(insts):
    """In a loop body: the branch, the compare that feeds it, and what only they read."""
    marked = set()
    for k, inst in enumerate(insts):
        if inst.gap in ("control-flow", "flag-only-result"):
            marked.add(k)
        flag = re.match(r"^s_cbranch_(scc|vcc)", inst.asm)
        if flag:  # the nearest instruction in front that sets the flag the branch reads
            for j in range(k - 1, -1, -1):
                if flag.group(1) in insts[j].writes or any(d.file == flag.group(1) for d, _ in insts[j].defs):
                    marked.add(j)
                    break
    changed = True
    while changed:
        changed = False
        for k, inst in enumerate(insts):
            if k in marked or inst.kind != "mi" or not inst.defs or inst.side_effects:
                continue
            units = {u for d, _ in inst.defs for u in d.units()}
            readers, j, live = [], k, set(units)
            # walk forward round the loop until every register of the result is written again
            for step in range(1, len(insts) + 1):
                j = (k + step) % len(insts)
                other = insts[j]
                reads = other.args if other.kind == "mi" else [r for r, d in other.touched if not d]
                if any(isinstance(a, Reg) and live & set(a.units()) for a in reads):
                    readers.append(j)
                writes = [d for d, _ in other.defs] if other.kind == "mi" else [r for r, d in other.touched if d]
                for w in writes:
                    live -= set(w.units())
                if not live:
                    break
            if readers and all(r in marked or r == k for r in readers):
                marked.add(k)
                changed = True
    for k in marked:
        insts[k].loop_control = True
    return sorted(marked)


# --------------------------------------------------------------------------------------------------
# Wait counters
# --------------------------------------------------------------------------------------------------


def wait_state(insts):
    """What the fragment's waits say about operations issued before it."""
    issued = Counter()
    rows = []
    need = Counter()
    for k, inst in enumerate(insts):
        if inst.counter:
            issued[inst.counter] += 1
        if inst.kind != "wait":
            continue
        for field_, n in inst.args:
            c = {"vmcnt": "vm", "lgkmcnt": "lgkm"}.get(field_)
            if c is None:
                continue
            if n >= issued[c]:
                before = n - issued[c]  # operations issued before the fragment that may still be in flight here
                need[c] = max(need[c], before + 1)
                rows.append((k, inst.asm, c, issued[c], before))
    return {"entry_dependent_waits": rows, "min_in_flight_at_entry": dict(need), "issued_in_fragment": dict(issued)}


# --------------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------------


def _wrap(names, indent, width=110):
    lines, cur = [], indent
    for n in names:
        if len(cur) + len(n) + 2 > width and cur.strip():
            lines.append(cur.rstrip())
            cur = indent
        cur += n + ", "
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def kept(a):
    """--compiler assist: a manual region with every fx.rocdl.mir kept as written (not with --plain-manual)."""
    return a.compiler == "assist" and not a.plain_manual


def emit_region(a, insts, flow, name, src, skip=None):
    params = [v.name for v in flow.inputs]
    outs = flow.outs
    widths = sorted({v.n for v in flow.values if v.type.startswith("W")})
    L = []
    level = "manual" if a.compiler == "assist" else 'compiler="check"'
    # The file in --out is written anew by every lift with the same --out and --name; the header says so, because
    # the lifting pages tell the user to edit a copy of it, not this file.
    L.append(f'"""The `{level}` region "{name}", lifted from {src} by asm2region.py.')
    L.append("")
    L.append(
        "Generated: lifting again with the same --out and --name writes this file anew. "
        "To change the region, copy it next to your kernel and edit the copy."
    )
    L.append("")
    L.append(
        f"{sum(1 for i in insts if i.kind == 'mi')} instructions, {sum(1 for i in insts if i.kind == 'wait')} waits, "
        f"{sum(1 for i in insts if i.kind == 'nop')} nops, {sum(1 for i in insts if i.kind == 'barrier')} barriers; "
        f"{sum(1 for i in insts if i.kind == 'gap')} lines of the listing are not in it (see the report)."
    )
    L.append('"""')
    L.append("")
    L.append("import flydsl.expr as fx")
    if kept(a):
        L.append("from flydsl.expr.rocdl.mir import kept_as_written")
    L.append("from flydsl.experimental import register_allocation as reg")
    L.append("")
    L.append("V, SG, AG = reg.rocdl.VGPR32, reg.rocdl.SGPR32, reg.rocdl.AGPR32")
    for n in widths:
        L.append(f"W{n} = fx.Vector[fx.Int32, {n}]  # {n} registers")
    L.append("")
    if flow.unread_words:
        L.append("")
        L.append("")
        L.append("def _unread_word():")
        L.append(
            '    """A word an operand names and the instruction does not read (op_sel / op_sel_hi pick the other)."""'
        )
        L.append("    from flydsl._mlir.dialects import llvm")
        L.append("    from flydsl.expr.typing import T")
        L.append("")
        L.append("    return fx.Int32(llvm.mlir_undef(T.i32))")
        L.append("")
    L.append("")
    L.append(
        "# (parameter, registers, number of 32-bit registers): the value that has to be in these registers at entry"
    )
    L.append("# (a parameter gap<k>_<register> is the result of the unwritten line k: the author's code for it)")
    L.append("LIVE_IN = [")
    for v in flow.inputs:
        L.append(f'    ("{v.name}", "{v.reg}", {v.n}),')
    L.append("]")
    masks = [v.name for v in flow.inputs if v.kind == "mask"]
    if masks:
        L.append("# the live-ins a VALU instruction reads as a lane mask (fx.Boolean, one bit per lane)")
        L.append(f"MASKS = {set(masks)!r}")
    L.append("# (key of the result, registers, number of registers, read inside the region as well)")
    L.append("LIVE_OUT = [")
    for v, words in outs:
        r = Reg(v.file, v.lo + words[0], len(words))
        L.append(f'    ("{out_key(v, words)}", "{r}", {len(words)}, {v.read}),')
    for v in flow.flag_outs:  # a Boolean: the condition of the branch behind the region
        L.append(f'    ("{v.name}", "{v.file}", 1, False),')
    L.append("]")
    if skip:
        L.append(f"# VSKIP: run this region only if bit {skip['bit']} of {skip['sreg']} is clear (a uniform if; the")
        L.append("# s_setvskip lines around it are not written)")
        L.append(f"SKIP_IF = {skip!r}")
    chains = [(out_key(v, w), flow.lineage[v.name]) for v, w in outs if v.name in flow.lineage]
    if chains:
        L.append("# MFMA accumulators: (key of the result) -> the live-in parameter its accumulation started from")
        L.append("ACCUMULATES = {")
        for key, start in chains:
            L.append(f'    "{key}": "{start}",')
        L.append("}")
    L.append("")
    L.append("")
    # Alias scopes of the LDS instructions (see --lds-alias): on when asked for, or when the fragment loads into LDS.
    scopes = a.lds_alias == "apart" or (a.lds_alias == "auto" and any(i.lds == "load" for i in insts if i.kind == "mi"))
    scopes = scopes and any(i.lds for i in insts if i.kind == "mi")
    if scopes:
        L.append("def make_lds_scopes(name):")
        L.append(
            '    """Two alias scopes: one on every load into LDS of the region, one on every LDS read and write of it.'
        )
        L.append("")
        L.append(
            "    Each instruction is declared not to alias the other scope, so the compiler adds no wait of its own"
        )
        L.append(
            "    between a load into LDS and a later LDS access: the waits are the ones of the listing, as written."
        )
        L.append(
            "    That is a promise nothing checks: an LDS read of the region must not read what a load into LDS wrote"
        )
        L.append(
            "    (in the region, or still in flight when it starts) unless one of the region's own waits is in between."
        )
        L.append('    """')
        L.append("    from flydsl._mlir import ir")
        L.append("")
        L.append("    domain = f'#llvm.alias_scope_domain<id = \"{name}.lds\">'")
        L.append(
            "    scope = lambda what: [ir.Attribute.parse(f'#llvm.alias_scope<id = \"{name}.{what}\", domain = {domain}>')]  # noqa: E731"
        )
        L.append('    return scope("loads_into_lds"), scope("lds_accesses")')
        L.append("")
        L.append("")
    L.append(f"def {name}(")
    L.extend(_wrap(params, "    "))
    L.append(f'    *, name="{name}", lock=False' + (", lds_scopes=None" if scopes else ""))
    L.append("):")
    L.append(
        '    """One call per line of the listing. Arguments: the values in the LIVE_IN registers. Returns {key: value} of LIVE_OUT."""'
    )
    if scopes:
        L.append(
            "    # (scopes of the loads into LDS, scopes of the LDS reads and writes): the kernel's own, or two made here"
        )
        L.append("    lds_loads, lds_accesses = lds_scopes or make_lds_scopes(name)")
    if kept(a):  # a fallback: a manual region, every instruction kept as written
        L.append('    with fx.region(name, mode="manual", lock=lock), kept_as_written():')
    elif a.compiler == "assist":  # (asm2kernel.py --manual) the instructions in this order, not kept as written
        L.append('    with fx.region(name, mode="manual", lock=lock):')
    else:
        # a level that was asked is written: one left out is the region's default, not "warn" on every target
        hazards = f', hazards="{a.hazards}"' if a.hazards else ""
        L.append(f'    with fx.region(name, mode="manual", compiler="check"{hazards}, lock=lock):')
    body = 0
    for k, inst in enumerate(insts):
        if inst.loop_control:
            L.append(f"        # {inst.control or 'loop control, left to FlyDSL'}: {inst.asm}")
        elif inst.kind == "gap":
            L.append(f"        # NOT WRITTEN ({inst.gap}): {inst.asm}")
            L.extend(f"        #   rewrite: {line}" for line in inst.rewrite.splitlines())
        elif inst.kind in ("wait", "nop", "barrier"):
            L.append(f"        {inst.call}  # {inst.asm}" + (f"  ({inst.notes[0]})" if inst.notes else ""))
            body += 1
        else:
            vals = flow.taken(k)
            words = flow.exprs[k] + [f"{r}={value}" for r, value in flow.keywords[k].items()]
            if scopes and inst.lds:
                words.append(
                    "alias=(lds_loads, lds_accesses)" if inst.lds == "load" else "alias=(lds_accesses, lds_loads)"
                )
            call = f'fx.rocdl.mir("{inst.opcode}", ' + ", ".join(words)
            if vals:
                types = ", ".join(v.type for v in vals)
                places = ", ".join(v.place or "None" for v in vals)
                call += f", type={types}" if len(vals) == 1 else f", type=({types})"
                if any(v.place for v in vals):  # a value in M0, SCC or VCC has no placement
                    call += f", out={places}" if len(vals) == 1 else f", out=({places})"
                # in order with its neighbours: a memory access, and whatever writes or reads M0 / SCC / VCC
                if inst.side_effects or inst.reads or any(v.file in CARRIED for v in vals):
                    call += ", side_effects=True"
                call = ", ".join(v.name for v in vals) + " = " + call
            L.append(f"        {call})  # {inst.emits or inst.asm}")
            body += 1
    if not body:
        L.append("        pass")
    L.append("    return {")
    for v, words in outs:
        expr = (
            v.name
            if len(words) == v.n
            else (f"{v.name}[{words[0]}]" if len(words) == 1 else f"{v.name}[{words[0]}:{words[-1] + 1}]")
        )
        L.append(f'        "{out_key(v, words)}": {expr},')
    for v in flow.flag_outs:
        L.append(f'        "{v.name}": {v.name},')
    L.append("    }")
    L.extend(emit_live_ins(flow, name))
    if a.loop:
        carried, broken = loop_carried(flow)
        L.append("")
        L.append("")
        L.append("def carry(out):")
        L.append(
            '    """As a loop body: the loop-carried arguments of the next iteration, from the result of this one."""'
        )
        L.append("    return {")
        for v, src, w0 in carried:
            # the run of the live-out that holds the words of this live-in
            run = next((w for x, w in outs if x is src and w[0] <= w0 and w0 + v.n - 1 <= w[-1]), None)
            if run is None:
                broken.append((v, [src.name]))
                continue
            rel = w0 - run[0]
            whole = rel == 0 and len(run) == v.n
            expr = f'out["{out_key(src, run)}"]' + ("" if whole else f"[{rel}]" if v.n == 1 else f"[{rel}:{rel + v.n}]")
            L.append(f'        "{v.name}": {expr},  # {v.reg}')
        L.append("    }")
        for v, names in broken:
            L.append(f"# {v.name} ({v.reg}) is put together from {names} at the end of the body: not in carry()")
    return "\n".join(L) + "\n"


# The words of a kernel value, written into every generated region file that has live-ins: the live-ins are
# 32-bit registers and the region takes fx.Int32 words, while the kernel holds the value as whatever type it
# computed (an i64, a float vector, a fragment). The bits are kept: a bitcast, never a conversion.
WORDS_HELPER = """\
def _words(value, n, param, regs):
    \"\"\"The bits of a kernel value as n 32-bit words: fx.Int32 for one register, fx.Vector[fx.Int32, n] for more.

    A scalar, an fx.Vector or a register fragment (its .load()) of any element type; a tuple or list of such
    values is put together in order, the first one in the lowest register. The bits are reinterpreted, not
    converted.
    \"\"\"
    from flydsl._mlir import ir

    parts = []  # each part as fx.Int32 words: a scalar, or a vector of them
    for part in value if isinstance(value, (tuple, list)) else (value,):
        if not isinstance(part, fx.Vector) and callable(getattr(part, "load", None)):
            part = part.load()  # a register fragment
        raw = part.ir_value() if hasattr(part, "ir_value") else part
        if isinstance(raw.type, ir.VectorType):
            vec = fx.Vector(part)
            bits = vec.numel * vec.dtype.width
            words = vec if str(raw.type).endswith("xi32>") or bits % 32 else vec.bitcast(fx.Int32)
        else:
            bits = getattr(raw.type, "width", 0)
            words = part if str(raw.type) == "i32" or bits != 32 else part.bitcast(fx.Int32)
            if bits > 32 and bits % 32 == 0:
                words = fx.Vector.from_elements([part]).bitcast(fx.Int32)
        if bits == 0 or bits % 32:
            parts = None
            break
        parts.append((words, bits // 32))
    count = None if parts is None else sum(k for _, k in parts)
    if count != n:
        got = "a value whose bits are not whole 32-bit words" if parts is None else f"{count} x 32 bits"
        raise ValueError(
            f"live-in {param} is {regs}, {n} x 32 bits; the value given is {got}. fix: pass the kernel value "
            f"that the listing holds in {regs}, or a tuple of values that fill them in order"
        )
    # One value that fills the registers is passed on as it is, so that the kernel's code in front of the region is
    # what a hand-written placement of the same value gives; several are put together word by word.
    if len(parts) == 1 and (n > 1 or not isinstance(parts[0][0], fx.Vector)):
        return parts[0][0]
    words = [w for vec, k in parts for w in ([vec] if not isinstance(vec, fx.Vector) else [vec[i] for i in range(k)])]
    return words[0] if n == 1 else fx.Vector.from_elements(words, fx.Int32)


def _placed(place, value, n, param, regs, unplaced):
    \"\"\"_words(value) in its registers; for a live-in named in unplaced, the words alone.\"\"\"
    words = _words(value, n, param, regs)
    return words if param in unplaced else place(words)
"""


def emit_live_ins(flow, name):
    """live_ins(): every live-in placed in the registers the listing has it in, from a kernel value of any type
    whose bits fill them. The author names the value of each register; the tool writes the rest."""
    if not flow.inputs:
        return []
    L = ["", ""]
    L.extend(WORDS_HELPER.splitlines())
    L.append("")
    L.append("")
    L.append("def live_ins(")
    L.extend(_wrap([v.name for v in flow.inputs] + ["*", "unplaced=()"], "    "))
    L.append("):")
    L.append(
        f'    """The live-ins of {name}() in their registers: call it as {name}(**live_ins(...)), in front of the region.'
    )
    L.append("")
    L.append(
        "    Each argument is the kernel value that the listing holds in the registers of its LIVE_IN entry, of any"
    )
    L.append("    type whose bits fill them (see _words). A value fed back across a loop is not bound here.")
    L.append("    unplaced: names of live-ins passed without a placement, for a value whose placement the compile")
    L.append(
        "    cannot verify (the result of a loop, for one); the region's lock still checks the registers it reads."
    )
    L.append('    """')
    names = ", ".join(f'"{v.name}"' for v in flow.inputs)
    L.append(f"    for param in set(unplaced) - {{{names}}}:")
    L.append("        raise ValueError(")
    L.append(
        f'            f"unplaced names {{param!r}}, which is not a live-in of {name}(). fix: name a parameter of live_ins()"'
    )
    L.append("        )")
    L.append("    return {")
    for v in flow.inputs:
        if v.kind == "mask":  # a lane mask is a condition, one bit per lane: no words to place
            L.append(f'        "{v.name}": {v.name},  # {v.reg}: a lane mask (fx.Boolean), passed as it is')
        else:
            L.append(f'        "{v.name}": _placed({v.place}, {v.name}, {v.n}, "{v.name}", "{v.reg}", unplaced),')
    L.append("    }")
    return L


def loop_carried(flow):
    """As a loop body: [(live-in, the value in its registers at the end, first word)], and the live-ins
    whose registers hold parts of several values at the end."""
    carried, broken = [], []
    for v in flow.live_in:
        got = [flow.bind.get(u) for u in v.reg.units()]
        first = got[0]
        if all(g is not None and g[0] is first[0] and g[1] == first[1] + i for i, g in enumerate(got)):
            if first[0] is not v:  # written in the body; otherwise loop-invariant
                carried.append((v, first[0], first[1]))
        else:
            broken.append((v, sorted({g[0].name for g in got if g})))
    return carried, broken


def emit_test(a, insts, flow, name):
    """A kernel that binds every live-in to a made-up value in its register and uses every live-out."""
    bad = [v.name for v in flow.values if v.kind == "mask" and v.origin != "def"]
    if bad:
        raise SystemExit(f"asm2region: --test-kernel has no made-up value for the lane-mask live-ins {bad}")
    L = []
    L.append(f'"""Test kernel for the lifted region "{name}": a harness case. Generated by asm2region.py.')
    L.append("")
    L.append("Every live-in register gets a value that means nothing (a different one each), every live-out")
    L.append("is added into words that are stored. Compile only: the addresses are not real.")
    L.append('"""')
    L.append("")
    L.append("import os")
    L.append("import sys")
    L.append("")
    L.append("import torch")
    L.append("")
    L.append("sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))")
    L.append("")
    L.append("import flydsl.compiler as flyc  # noqa: E402")
    L.append("import flydsl.expr as fx  # noqa: E402")
    L.append("from flydsl.experimental import register_allocation as reg  # noqa: E402")
    L.append(f"import {name}_region as lifted  # noqa: E402")
    L.append("")
    L.append("V, SG, AG = reg.rocdl.VGPR32, reg.rocdl.SGPR32, reg.rocdl.AGPR32")
    L.append("")
    L.append("")
    L.append("@flyc.kernel")
    L.append("def lift_test_kernel(OUT: fx.Pointer, s: fx.Int32):")
    # The thread id arrives in v0. A live-in placed in v0 loses its placement while the thread id is alive
    # there ("pin-not-met"), so the id is moved at once into a register the fragment does not touch.
    top = max([u[1] for v in flow.values if v.file == "v" for u in v.reg.units()] + [2])
    L.append(f"    lane = V[{top + 2}](fx.thread_idx.x + s)  # per lane; in a register the fragment does not use")
    L.append("    ins = {}")
    # An AGPR value goes through a VGPR copy on its way in and out. The plan check compares register
    # numbers without the register file, so a copy in v<n> of a value placed in a<n> is reported as an
    # overlap: the copies are placed in VGPRs above every register number the fragment uses.
    # Where the VGPR file has no room for that (a fragment that uses most AGPRs), the copies are left to the
    # compiler: fine on a build whose plan check tells the register files apart.
    spare = max([u[1] for v in flow.values for u in v.reg.units()] + [2]) + 4
    agpr = [v.n for v in flow.live_in if v.file == "a"] + [len(w) for v, w in flow.outs if v.file == "a"]
    room = spare + sum(n + n % 2 for n in agpr) <= 250

    def vgpr(n):
        nonlocal spare
        if not room:
            return ""
        spare += spare % 2  # a value of several registers starts at an even one
        spare += n
        return f"V[{spare - n}]" if n == 1 else f"V[{spare - n}:{spare}]"

    c = 1000
    for v in flow.inputs:
        base = "s" if v.file == "s" else "lane"  # per lane for a VGPR or AGPR live-in
        made = (
            f"{base} + {c}"
            if v.n == 1
            else "fx.Vector.from_elements([{}], fx.Int32)".format(
                ", ".join(f"{base} + {c + 3 * i}" for i in range(v.n))
            )
        )
        if v.file == "a":
            made = f"{vgpr(v.n)}({made})"
        L.append(f'    ins["{v.name}"] = {v.place}({made})')
        c += 3 * v.n + 11
    L.append(
        "    # 16 wait states in front of the region, in a manual region of their own (so that they stay behind the"
    )
    L.append(
        "    # live-in code): a hazard of the made-up live-ins must not reach the first instruction of the region."
    )
    L.append('    with fx.region("settle", mode="manual"):')
    L.append("        fx.rocdl.s_nop(7)")
    L.append("        fx.rocdl.s_nop(7)")
    L.append(f"    out = lifted.{name}(**ins)")
    for v, words in flow.outs:
        if v.file == "a":
            key = out_key(v, words)
            L.append(
                f'    out["{key}"] = {vgpr(len(words))}(out["{key}"])  # the AGPR live-out, read into placed VGPRs'
            )
    outs = [(v, words) for v, words in flow.outs if v.kind != "mask"]
    sizes = sorted({len(words) for _, words in outs})
    for v in flow.flag_outs:  # a flag the branch behind would read: made a word, added to the lane
        select = (
            f'fx.rocdl.mir("S_CSELECT_B32", 1, 0, scc=out["{v.name}"], type=fx.Int32)'
            if v.file == "scc"
            else f'fx.rocdl.mir("V_CNDMASK_B32_e32", 0, lane, vcc=out["{v.name}"], type=fx.Int32)'
        )
        L.append(f"    lane = lane + {select}  # the flag {v.name}")
    L.append("    # every live-out is used, whole: sums per width, then stored")
    scalars = [v for v, _ in outs if v.file == "s"]
    if scalars:
        # A scalar live-out is made per lane by an addition, not stored as it is: a store would copy it into
        # a VGPR, and the plan check takes that copy in v<n> for an overlap with the placement in s<n>.
        L.append(
            "    # scalar live-outs: made per lane by an addition first (a plain copy into a VGPR trips the plan check)"
        )
        for v, words in outs:
            if v.file != "s":
                continue
            key = out_key(v, words)
            if len(words) == 1:
                L.append(f'    out["{key}"] = out["{key}"] + lane')
            else:
                parts = ", ".join(f'out["{key}"][{i}] + lane' for i in range(len(words)))
                L.append(f'    out["{key}"] = fx.Vector.from_elements([{parts}], fx.Int32)')
    slot = 0
    for n in sizes:
        group = [out_key(v, words) for v, words in outs if len(words) == n]
        L.append(f'    t{n} = out["{group[0]}"]')
        for g in group[1:]:
            L.append(f'    t{n} = t{n} + out["{g}"]')
        if n == 1:
            L.append(f"    OUT[lane * 64 + {slot}] = t{n}")
        else:
            for i in range(n):
                L.append(f"    OUT[lane * 64 + {slot + i}] = t{n}[{i}]")
        slot += n
    if slot > 64:
        raise SystemExit("asm2region: --test-kernel stores at most 64 words per lane")
    L.append("")
    L.append("")
    L.append("@flyc.jit")
    L.append("def lift_test(OUT: fx.Pointer, s: fx.Int32, stream: fx.Stream = fx.Stream(None)):")
    L.append("    lift_test_kernel(OUT, s).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)")
    L.append("")
    L.append("")
    L.append("JIT = lift_test")
    L.append("")
    L.append("")
    L.append("def make_inputs(seed=0):")
    L.append('    assert os.environ.get("COMPILE_ONLY") == "1", "compile only: the live-in values are made up"')
    L.append("    out = torch.zeros(256 * 64, dtype=torch.int32)")
    L.append('    return {"OUT": out, "args": (flyc.from_c_void_p(fx.Int32, out.data_ptr()), 0)}')
    L.append("")
    L.append("")
    L.append("def output(inputs):")
    L.append('    return inputs["OUT"]')
    return "\n".join(L) + "\n"


def emit_expected(insts, src):
    L = [f"# expected listing of the lifted region, from {src}: the lines the region writes ('~': waits and nops)"]
    for inst in insts:
        if inst.kind == "gap" or inst.loop_control:
            continue
        L.append(("~ " if inst.pad else "") + (inst.emits or inst.asm))
    return "\n".join(L) + "\n"


def gap_entry(k, inst):
    """A line that is not written, in the report's data: with the rewrite (FlyDSL code over R, a register file
    {register text: value}, for the author's code in auto mode) and, for s_setvskip, what it sets."""
    entry = {"k": k, "asm": inst.asm, "reason": inst.gap, "detail": inst.why}
    if inst.rewrite:
        entry["rewrite"] = inst.rewrite
    if inst.vskip:
        entry["vskip"] = inst.vskip
    return entry


def report(a, insts, flow, src, loop_marked):
    real = [i for i in insts if not i.pad]
    lifted = [i for i in real if i.kind in ("mi", "barrier") and not i.loop_control]
    gaps = [(k, i) for k, i in enumerate(insts) if i.kind == "gap"]  # the loop-control ones included
    loopc = [(k, i) for k, i in enumerate(insts) if i.loop_control]
    data = OrderedDict()
    data["source"] = src
    data["arch"] = a.arch
    data["oplist"] = os.path.basename(flow_oplist_path)
    data["lines"] = len(insts)
    data["instructions"] = len(real)
    data["waits"] = sum(1 for i in insts if i.kind == "wait")
    data["nops"] = sum(1 for i in insts if i.kind == "nop")
    data["lifted"] = len(lifted)
    data["lifted_by_opcode"] = dict(Counter(i.opcode or "s_barrier" for i in lifted).most_common())
    data["loop_control"] = [{"k": k, "asm": i.asm, "kind": i.gap or "mi", "detail": i.control} for k, i in loopc]
    data["gaps"] = [gap_entry(k, i) for k, i in gaps]
    data["gaps_by_reason"] = dict(Counter(i.gap for _, i in gaps).most_common())
    data["live_in"] = [
        {
            "param": v.name,
            "registers": str(v.reg),
            "words": v.n,
            "first_read": v.first_read,
            "first_read_asm": insts[v.first_read].asm if v.first_read >= 0 else None,
        }
        for v in flow.live_in
    ]
    data["gap_defined"] = [
        {"param": v.name, "registers": str(v.reg), "by": insts[v.k].asm} for v in flow.inputs if v.origin == "gap"
    ]
    data["live_out"] = [
        {
            "key": out_key(v, w),
            "registers": str(Reg(v.file, v.lo + w[0], len(w))),
            "words": len(w),
            "read_inside": v.read,
            "defined_by": insts[v.k].asm,
        }
        for v, w in flow.outs
    ]
    data["unchanged_live_in"] = [
        str(Reg(v.file, v.lo + r[0], len(r))) for v, w in flow.at_exit if v.origin == "in" for r in _runs(w)
    ]
    data["assembled_operands"] = [{"k": k, "operand": r, "asm": insts[k].asm} for k, r in flow.assembled]
    data["mask_int_mismatch"] = [
        {"k": k, "operand": r, "value_is": have, "operand_wants": want} for k, r, have, want in flow.mismatch
    ]
    data["notes"] = [{"k": k, "asm": i.asm, "note": n} for k, i in enumerate(insts) for n in i.notes]
    data["waits_at_entry"] = wait_state(insts)
    if a.loop:
        carried, broken = loop_carried(flow)
        data["loop_carried"] = [
            {
                "param": v.name,
                "registers": str(v.reg),
                "next": src.name + ("" if w0 == 0 and src.n == v.n else f"[{w0}:{w0 + v.n}]"),
            }
            for v, src, w0 in carried
        ]
        data["loop_carried_from_several_values"] = [
            {"param": v.name, "registers": str(v.reg), "from": names} for v, names in broken
        ]
        data["loop_invariant"] = [
            str(v.reg) for v in flow.live_in if all(flow.bind.get(u, (None,))[0] is v for u in v.reg.units())
        ]

    T = []
    T.append(f"asm2region report: {src}  (arch {a.arch})")
    T.append("")
    T.append(f"lines {len(insts)}: instructions {len(real)}, waits {data['waits']}, nops {data['nops']}")
    T.append(
        f"written in the region: {len(lifted)} of {len(real)} instructions, and all {data['waits']} waits and {data['nops']} nops"
    )
    added = sum(1 for i in insts if i.kind == "nop" and i.notes and i.notes[0].startswith("added by --m0-nop"))
    data["nops_added_for_m0"] = added
    if added:
        T.append(
            f"  of the nops, {added} are NOT in the listing: `s_nop 0` in front of a load into LDS that follows the write of its M0 (--m0-nop)"
        )
    for op, n in data["lifted_by_opcode"].items():
        T.append(f"    {n:4d}  {op}")
    if loopc:
        T.append(f"loop control, left to FlyDSL: {len(loopc)}")
        for k, i in loopc:
            T.append(
                f"    line {k}: {i.asm}"
                + (
                    f"   [{i.gap}]"
                    if i.gap
                    else f"   [{i.control}]" if i.control else "   [expressible, but only the branch reads its result]"
                )
            )
    T.append(f"cannot be written: {len(gaps)}" + (" (loop control included)" if loopc else ""))
    for reason, n in data["gaps_by_reason"].items():
        T.append(f"  {n} x {reason}: {GAPS[reason]}")
        shown = Counter()
        for k, i in gaps:
            if i.gap == reason:
                shown[i.asm.split()[0]] += 1
                if a.all_gaps or shown[i.asm.split()[0]] <= 3:
                    T.append(f"    line {k}: {i.asm}   [{i.why}]")
                    T.extend(f"        rewrite: {line}" for line in i.rewrite.splitlines())
        for m, c in shown.items():
            if c > 3 and not a.all_gaps:
                T.append(f"    ... {c - 3} more {m} (--all-gaps lists them)")
    by_mn = Counter((i.gap, i.asm.split()[0]) for _, i in gaps)
    data["gaps_by_reason_and_mnemonic"] = [
        {"reason": r, "mnemonic": m, "count": c} for (r, m), c in by_mn.most_common()
    ]
    T.append("")
    T.append(
        f"live-in registers ({len(flow.live_in)} values, {sum(v.n for v in flow.live_in)} registers): live_ins() of the "
        "region file places them; the author names the kernel value of each"
    )
    for v in flow.live_in:
        first = f"first read by line {v.first_read}: {insts[v.first_read].asm}" if v.first_read >= 0 else "never read"
        what = "lane mask (fx.Boolean): its register cannot be placed" if v.kind == "mask" else f"{v.n} x 32 bit"
        T.append(f"    {str(v.reg):12s} {v.name:14s} {what}   {first}")
    for v in flow.inputs:
        if v.origin == "gap":
            T.append(
                f"    {str(v.reg):12s} {v.name:14s} result of the unwritten line {v.k} ({insts[v.k].asm}): the author provides it"
            )
    T.append("")
    outs = flow.outs
    T.append(f"live-out registers ({len(outs)} values): what the region leaves in registers it wrote")
    if flow.live_out is None:
        T.append(
            "  (whether code behind the fragment reads them is not in the fragment; 'not read inside' ones must be used, or"
        )
        T.append("   the compile fails because a kept instruction has no used result)")
    else:
        T.append("  (only those the code behind the fragment reads: --live-out)")
    for v, w in outs:
        r = Reg(v.file, v.lo + w[0], len(w))
        part = "" if len(w) == v.n else f" (words {w[0]}..{w[-1]} of {v.reg}; the rest was overwritten)"
        T.append(
            f"    {str(r):12s} {out_key(v, w):10s} {'read inside' if v.read else 'NOT read inside'}{part}   from line {v.k}: {insts[v.k].asm}"
        )
    if data["unchanged_live_in"]:
        T.append(f"  live-in registers the region does not write: {', '.join(data['unchanged_live_in'])}")
    if a.loop:
        T.append("")
        T.append("as a loop body: registers carried round the loop (the value to pass to the next iteration)")
        for cinfo in data["loop_carried"]:
            T.append(f"    {cinfo['registers']:12s} {cinfo['param']:14s} <- {cinfo['next']}")
        for binfo in data["loop_carried_from_several_values"]:
            T.append(
                f"    {binfo['registers']:12s} {binfo['param']:14s} <- put together from {binfo['from']}: the author rebuilds it"
            )
        T.append(f"  loop-invariant live-ins: {', '.join(data['loop_invariant'])}")
    T.append("")
    ws = data["waits_at_entry"]
    T.append("wait counters at entry (vm: buffer / global / flat accesses; lgkm: LDS and scalar loads)")
    T.append(f"  issued inside the fragment: {ws['issued_in_fragment']}")
    if not ws["entry_dependent_waits"]:
        T.append("  no wait of the fragment refers to an operation issued before it")
    for k, asm, c, issued, before in ws["entry_dependent_waits"]:
        T.append(
            f"    line {k}: {asm}: {issued} {c} operations issued in the fragment so far, so it lets {before} of the ones issued"
        )
        T.append("        BEFORE the fragment stay in flight and waits for all older ones")
    for c, n in ws["min_in_flight_at_entry"].items():
        T.append(
            f"  => the fragment was scheduled for at least {n} {c} operations in flight at entry; with fewer, these waits are"
        )
        T.append(
            "     emitted as written and wait for nothing more than needed. A live-in that is the result of a load still in"
        )
        T.append(
            "     flight must be old enough at entry for the wait in front of its first read (see 'first read by' above)."
        )
    if flow.assembled:
        T.append("")
        T.append(
            "operands put together from several values (written with fx.Vector.from_elements inside the region; if LLVM"
        )
        T.append("keeps a copy for one of them the region check reports an instruction that was not written):")
        for k, r in flow.assembled:
            T.append(f"    line {k}: {r} in {insts[k].asm}")
    if flow.mismatch:
        T.append("")
        T.append("lane mask / integer mismatches (the value has one kind, the operand wants the other):")
        for k, r, have, want in flow.mismatch:
            T.append(f"    line {k}: {r} is {have}, wanted {want}: {insts[k].asm}")
    for k, i in enumerate(insts):
        for n in i.notes:
            if i.kind != "nop":  # the added nops are counted above
                T.append(f"note, line {k}: {i.asm}: {n}")
    return "\n".join(T) + "\n", data


def census(a, insts, src, extended=False):
    """Per instruction: can it be written by name and operand form? Any code will do, branches included.

    With the extended mir one more thing is looked at, block by block (a block ends behind a branch and in
    front of a branch target, which a hotloop.py listing gives as @<instruction>): M0, SCC and VCC are
    carried from a writer to a reader only inside one block, so an instruction that reads one of them
    from another block, writes one for no reader in its block, or only sets a flag nobody in its block
    reads, is counted as not writable (register-carry, flag-only-result). Results that die unread are
    not looked at: a value may be read in another block.
    """
    if extended:
        targets = {int(t) for i in insts for t in re.findall(r"@(\d+)$", i.asm)}
        block, n = [], 0
        for inst in insts + [None]:
            if inst is None or (not inst.pad and n in targets and block):
                settle(block, (), True, results=False)
                block = []
            if inst is not None:
                block.append(inst)
                n += not inst.pad
                if inst.gap == "control-flow":
                    settle(block, (), True, results=False)
                    block = []
    real = [i for i in insts if not i.pad]
    ok = [i for i in real if i.kind in ("mi", "barrier")]
    gaps = [i for i in real if i.kind == "gap"]
    by_reason = Counter(i.gap for i in gaps)
    by_mn = Counter((i.gap, i.asm.split()[0]) for i in gaps)
    example = {}
    for i in gaps:
        example.setdefault((i.gap, i.asm.split()[0]), (i.asm, i.why))
    T = [f"asm2region census: {src}  (arch {a.arch})", ""]
    T.append(
        f"instructions {len(real)} (and {sum(1 for i in insts if i.kind == 'wait')} waits, {sum(1 for i in insts if i.kind == 'nop')} nops, "
        f"written through their own calls)"
    )
    T.append(f"can be written: {len(ok)} of {len(real)}")
    for op, n in Counter(i.opcode or "s_barrier" for i in ok).most_common():
        T.append(f"    {n:4d}  {op}")
    T.append(f"cannot be written: {len(gaps)}")
    for reason, n in by_reason.most_common():
        T.append(f"  {n} x {reason}: {GAPS[reason]}")
        for (r, m), c in by_mn.most_common():
            if r == reason:
                asm, why = example[(r, m)]
                T.append(f"    {c:4d}  {m:28s} e.g. {asm}   [{why}]")
    data = {
        "source": src,
        "arch": a.arch,
        "instructions": len(real),
        "liftable": len(ok),
        "liftable_by_opcode": dict(Counter(i.opcode or "s_barrier" for i in ok).most_common()),
        "gaps_by_reason": dict(by_reason.most_common()),
        "gaps_by_reason_and_mnemonic": [
            {"reason": r, "mnemonic": m, "count": c, "example": example[(r, m)][0], "detail": example[(r, m)][1]}
            for (r, m), c in by_mn.most_common()
        ],
    }
    os.makedirs(a.out, exist_ok=True)
    text = "\n".join(T) + "\n"
    for fname, content in (
        (f"{a.name}_census.txt", text),
        (f"{a.name}_census.json", json.dumps(data, indent=1) + "\n"),
    ):
        with open(os.path.join(a.out, fname), "w") as fh:
            fh.write(content)
    sys.stdout.write(text)
    return 0


# --------------------------------------------------------------------------------------------------
# The step table: every instruction with its kind and with the instruction that made each value it reads
# --------------------------------------------------------------------------------------------------

_LOADS = re.compile(r"^((buffer|global|flat|scratch)_load_|s_(buffer_)?load_(dword|b\d))")
_STORES = re.compile(r"^((buffer|global|flat|scratch)_store_|s_store_(dword|b\d))")
_LDS = re.compile(r"^ds_(read|load|write|store)")


def step_kind(inst):
    mnemonic = inst.asm.split()[0]
    if inst.kind in ("wait", "nop", "barrier"):
        return inst.kind
    if inst.gap == "control-flow":
        return "branch"
    if re.match(r"^v_s?(mfma|wmma)c?_", mnemonic):
        return "mma"
    lds = _LDS.match(mnemonic)
    if lds:
        return "lds-read" if lds.group(1) in ("read", "load") else "lds-write"
    if _LOADS.match(mnemonic):
        return "load"
    if _STORES.match(mnemonic):
        return "store"
    return "other"


def _step_touches(inst):
    """(registers read, registers written), each in the order of the assembly text."""
    if inst.kind == "mi":
        reads = [a for a in inst.args if isinstance(a, Reg)] + [Reg(r, 0, 1) for r in inst.reads]
        writes = [d for d, _ in inst.defs] + [Reg(w, 0, 1) for w in inst.writes]
    elif inst.kind == "gap":
        reads = [r for r, is_def in inst.touched if not is_def]
        writes = [r for r, is_def in inst.touched if is_def]
        flag = re.match(r"^s_cbranch_(scc|vcc)", inst.asm)
        if flag:
            reads.append(Reg(flag.group(1), 0, 1))
    else:
        return [], []

    def order(regs, which):
        seen, at = set(), {}
        for r in regs:
            if str(r) not in seen:
                seen.add(str(r))
                # the register as a whole operand: v1 is not found inside v12 or v[1:2]
                found = re.finditer(r"(?<![\w\[:])" + re.escape(str(r)) + r"(?![\w:\]])", inst.asm)
                at[r] = ([m.start() for m in found] or [len(inst.asm)])[which]
        return sorted(at, key=lambda r: at[r])

    # a result stands in front of the operands: a register that is both is a result where it stands first
    # and an operand where it stands last; one the text does not name (a flag, M0) comes behind the others
    return order(reads, -1), order(writes, 0)


def step_lds(inst):
    """The offsets of an LDS read or write as the text gives them; None for any other instruction."""
    if not _LDS.match(inst.asm):
        return None
    md = _mods(split_asm(inst.asm)[2])
    names = ("offset0", "offset1") if "offset0" in md or "offset1" in md else ("offset",)
    try:
        return [int(str(md.get(n, "0")), 0) for n in names]
    except ValueError:  # an offset the assembly prints as a macro
        return None


def step_loop(insts, loop, base=0):
    """Is the listing a loop body, and the words that say why: its last instruction branches back to its
    first one (a hotloop.py listing names the target @N), or --loop says so."""
    real = [i for i in insts if not i.pad]
    if not real or step_kind(real[-1]) != "branch":
        return False, "not a loop body (the last line is no branch): nothing is carried"
    target = re.search(r"@(\d+)$", real[-1].asm)
    if target and int(target.group(1)) == base:
        return True, f"a loop body (the last line branches back to @{base})"
    if target and base < int(target.group(1)) < base + len(real):
        # the lines in front of the target run once: what they write is no value of the iteration before
        return False, (
            f"not a loop body (the last line branches back to @{target.group(1)}, behind the first line): "
            f"nothing is carried; --slice {target.group(1)}:{base + len(real) - 1} is the body"
        )
    if loop:
        return True, "a loop body (--loop)"
    return False, "not a loop body (the last line does not branch back to a line of the listing): nothing is carried"


def step_rows(insts, base=0, loop=False):
    """One row per line of the listing. A value an instruction reads is named by the position of the
    instruction that wrote it, or is a live-in. In a loop body a register that is read in front of its
    writer holds what the writer left in the iteration before: the row names that writer and marks the
    read as carried."""
    touches = [_step_touches(inst) for inst in insts]
    pos, n = [], base
    for inst in insts:
        pos.append(None if inst.pad else n)
        n += not inst.pad
    last = {}  # (file, number) -> (position of the writer, its result register) at the end of the listing
    for k, (_, writes) in enumerate(touches):
        for reg in writes:
            for u in reg.units():
                last[u] = (pos[k], reg)
    bound, rows = {}, []  # the same while the listing is walked
    for k, inst in enumerate(insts):
        reads, writes = touches[k]
        cells = []
        for reg in reads:
            run = None
            for u in reg.units():
                if u in inst.unread:
                    continue
                got, carried = bound.get(u), False
                if got is None and loop and u in last:
                    got, carried = last[u], True
                source = (got[0], u[1] - got[1].lo, carried) if got else None
                # one cell per stretch of the operand that one instruction wrote (or that is live-in)
                same = run is not None and (source or (None,))[::2] == (run["source"] or (None,))[::2]
                if same and run["lo"] + run["n"] == u[1]:
                    run["n"] += 1
                else:
                    run = {"lo": u[1], "n": 1, "source": source}
                    cells.append((reg.file, run))
        row_reads = []
        for file, run in cells:
            entry = {"reg": str(Reg(file, run["lo"], run["n"]))}
            if run["source"] is None:
                entry["producer"] = "live-in"
            else:
                entry["producer"], entry["word"], entry["carried"] = run["source"]
            row_reads.append(entry)
        row = {"pos": pos[k], "kind": step_kind(inst), "asm": inst.asm, "reads": row_reads}
        row["writes"], row["lds"] = [str(r) for r in writes], step_lds(inst)
        rows.append(row)
        for reg in writes:
            for u in reg.units():
                bound[u] = (pos[k], reg)
    return rows


def steps_text(rows, head):
    def producer(r):
        if r["producer"] == "live-in":
            return f"{r['reg']}=live-in"
        return f"{r['reg']}={r['producer']}" + (f"+{r['word']}" if r["word"] else "")

    table = [("pos", "kind", "producer", "lds", "carried", "instruction")]
    for row in rows:
        made = " ".join(producer(r) for r in row["reads"]) or "-"
        lds = "-" if row["lds"] is None else ",".join(str(o) for o in row["lds"])
        carried = " ".join(r["reg"] for r in row["reads"] if r.get("carried")) or "-"
        table.append(("~" if row["pos"] is None else str(row["pos"]), row["kind"], made, lds, carried, row["asm"]))
    widths = [max(len(line[c]) for line in table) for c in range(5)]
    lines = [
        "  ".join([f"{line[0]:>{widths[0]}}"] + [f"{line[c]:<{widths[c]}}" for c in range(1, 5)] + [line[5]])
        for line in table
    ]
    return "\n".join(head + [line.rstrip() for line in lines]) + "\n"


# The words of a schedule text, in the form the skill's references/schedule-table.md writes a hot loop in.
SCHEDULE_LEGEND = (
    "R(m,kb) an LDS read whose result only the MMAs M(m,..) of its stage take as A operand, kb its rank among those "
    "reads (by the first k it feeds); RB(n,kb) the same for B operands; RO(i) any other LDS read",
    "W(i) an LDS write, i the rank of its offset; W(i,g) when the stage writes through more than one address "
    "register, g that register in the order of first use",
    "LA(i) or LA(i,g) a load whose result W(i) or W(i,g) writes to LDS, LB(j) any other load, S(i) a store, each "
    "counted in the stage; BAR s_barrier",
    "M(m,n,k) an MMA: one m for the MMAs that share an A operand or an accumulator, one n for those that share a B "
    "operand or an accumulator (each numbered by the step that wrote the operand), k its place on its accumulator "
    "in the stage",
)


def _operand_atoms(row, operand):
    """The values one register operand of a row reads: (producer, word) per stretch, a live-in by its register."""
    m = re.match(r"^([vsa])(?:(\d+)|\[(\d+):(\d+)\])$", operand)
    if not m:
        return ()
    lo = int(m.group(2) or m.group(3))
    hi = int(m.group(2) or m.group(4))
    atoms = []
    for cell in row["reads"]:
        c = re.match(r"^([vsa])(?:(\d+)|\[(\d+):(\d+)\])$", cell["reg"])
        if c and c.group(1) == m.group(1) and lo <= int(c.group(2) or c.group(3)) <= hi:
            got = cell["producer"]
            atoms.append(("live-in", cell["reg"]) if got == "live-in" else (got, cell["word"]))
    return tuple(atoms)


def _word_key(word):
    name, _, rest = word.partition("(")
    return (name, tuple(int(x) for x in rest.rstrip(")").split(",") if x))


def schedule_words(rows, stages):
    """``(stage texts, notes)``: the steps of every stage as words; ``row["step"]`` is set on every step row."""
    steps = [row for row in rows if row["pos"] is not None]
    mmas = [row for row in steps if row["kind"] == "mma"]
    if stages > 1 and (not mmas or len(mmas) % stages):
        raise SystemExit(
            f"asm2region: --stages {stages}: the listing has {len(mmas)} MMAs, which do not split into {stages} "
            "stages of the same count. fix: give the number of pipeline stages of the loop body (a divisor of "
            f"{len(mmas)}), or leave --stages out"
        )
    per = len(mmas) // stages if stages > 1 else 0
    cut = []
    for s in range(1, stages):
        # A stage ends at its last MMA, or at the barrier between that MMA and the next stage's first MMA: the steps
        # in front of that barrier (a load for a later stage) are still issued by this stage.
        last, first = mmas[per * s - 1]["pos"], mmas[per * s]["pos"]
        bars = [row["pos"] for row in steps if row["kind"] == "barrier" and last < row["pos"] < first]
        cut.append(bars[0] - 1 if bars else last)
    stage_of = {row["pos"]: sum(row["pos"] > c for c in cut) for row in steps}
    by_pos = {row["pos"]: row for row in steps}
    groups = [[row for row in steps if stage_of[row["pos"]] == s] for s in range(stages)]

    def lds_words(rows_, letter):
        addr = {}
        for row in rows_:
            addr.setdefault(row["reads"][0]["reg"] if row["reads"] else "", []).append(row)
        for g, members in enumerate(addr.values()):
            ranked = sorted(members, key=lambda r: (r["lds"] or [0], r["pos"]))
            for i, row in enumerate(ranked):
                row["step"] = f"{letter}({i},{g})" if len(addr) > 1 else f"{letter}({i})"

    for rows_ in groups:
        lds_words([r for r in rows_ if r["kind"] == "lds-read"], "R")
        lds_words([r for r in rows_ if r["kind"] == "lds-write"], "W")
        stores = [r for r in rows_ if r["kind"] == "store"]
        for i, row in enumerate(stores):
            row["step"] = f"S({i})"
        for row in rows_:
            if row["kind"] == "barrier":
                row["step"] = "BAR"
    # a load is named by the LDS write that takes its result, wherever that write stands
    for row in steps:
        if row["kind"] == "lds-write":
            for cell in row["reads"][1:]:
                got = by_pos.get(cell.get("producer"))
                if got is not None and got["kind"] == "load" and "step" not in got:
                    got["step"] = "LA" + row["step"][1:]
    for rows_ in groups:
        others = [r for r in rows_ if r["kind"] == "load" and "step" not in r]
        for j, row in enumerate(others):
            row["step"] = f"LB({j})"

    notes = []
    feeds = {}  # producer pos -> {(stage of the MMA, 0 for A or 1 for B, its m or n, k of the MMA)}

    def atom_key(atom):
        got = by_pos.get(atom[0])
        if got is not None and "step" in got:
            return (0,) + _word_key(got["step"]) + (atom[1],)
        return (1, str(atom[0]), str(atom[1]))

    for s, rows_ in enumerate(groups):
        mma = [r for r in rows_ if r["kind"] == "mma"]
        chain, place, ops = {}, {}, {}
        for row in mma:
            operands = [o.strip() for o in re.split(r",(?![^\[]*\])", row["asm"].partition(" ")[2])]
            a, b, c = (_operand_atoms(row, o) for o in (operands + ["", "", "", ""])[1:4])
            before = [chain[p] for p, _ in c if p in chain]
            chain[row["pos"]] = before[0] if before else row["pos"]
            place[row["pos"]] = sum(1 for q in place if chain[q] == chain[row["pos"]])
            ops[row["pos"]] = (a, b)

        def classes(which):
            parent = {}

            def find(x):
                while parent.setdefault(x, x) != x:
                    x = parent[x]
                return x

            owner = {}
            for pos, both in ops.items():
                for atom in both[which]:
                    if atom in owner:
                        parent[find(chain[pos])] = find(owner[atom])
                    else:
                        owner[atom] = chain[pos]
            members = {}
            for pos, both in ops.items():
                members.setdefault(find(chain[pos]), []).extend(both[which])
            order = sorted(members, key=lambda r: min((atom_key(x) for x in members[r]), default=(2, str(r))))
            return {pos: order.index(find(chain[pos])) for pos in ops}

        m, n = classes(0), classes(1)
        words = {pos: f"M({m[pos]},{n[pos]},{place[pos]})" for pos in ops}
        if len(set(words.values())) != len(words):
            notes.append(
                f"stage {s}: the A and B operands do not tell the MMAs apart: they are named M(i), in their order"
            )
            words = {pos: f"M({i})" for i, pos in enumerate(sorted(ops))}
        for row in mma:
            row["step"] = words[row["pos"]]
        for pos, (a, b) in ops.items():
            for side, atoms, cls in ((0, a, m), (1, b, n)):
                for producer, _ in atoms:
                    feeds.setdefault(producer, set()).add((s, side, cls[pos], place[pos]))
    # The words of the reads above only ordered the classes; the reference names a read by the operand it feeds.
    # An m or n numbers the classes of one stage only, so a read that feeds another stage has no word of its own.
    for s, rows_ in enumerate(groups):
        named, others, across = {}, [], 0
        for row in rows_:
            if row["kind"] != "lds-read":
                continue
            got = feeds.get(row["pos"], set())
            fed = {(side, c) for _, side, c, _ in got}
            if any(st != s for st, _, _, _ in got):
                across += 1
                others.append(row)
            elif len(fed) == 1:
                named.setdefault(fed.pop(), []).append((min(k for _, _, _, k in got), row["pos"], row))
            else:
                others.append(row)
        if across:
            notes.append(
                f"stage {s}: {across} LDS read{'s feed' if across > 1 else ' feeds'} MMAs of another stage: "
                f"{'they are' if across > 1 else 'it is'} named RO(i) (check --stages)"
            )
        for (side, c), members in named.items():
            for kb, (_, _, row) in enumerate(sorted(members, key=lambda x: x[:2])):
                row["step"] = f"{('R', 'RB')[side]}({c},{kb})"
        for i, row in enumerate(others):
            row["step"] = f"RO({i})"
    texts = [" ".join(r["step"] for r in rows_ if "step" in r) for rows_ in groups]
    return texts, notes


def schedule_text(rows, stages):
    """The lines of the schedule block: legend, one string per stage to paste, notes."""
    texts, notes = schedule_words(rows, stages)
    left = Counter(r["kind"] for r in rows if r["pos"] is not None and "step" not in r)
    lines = [
        f"schedule: the steps as a schedule text in the words of the skill's references/schedule-table.md, "
        f"{stages} stage(s); rows without a word (waits and nops not counted): "
        + (", ".join(f"{k} {v}" for k, v in sorted(left.items())) or "none"),
        *SCHEDULE_LEGEND,
        *notes,
        "SCHEDULE_TEXT = (",
    ]
    for s, text in enumerate(texts):
        lines.append(f"    # stage {s}")
        wrapped = textwrap.wrap(text, 96) or [""]
        lines += [f'    "{w} "' for w in wrapped[:-1]] + [f'    "{wrapped[-1]}",']
    lines.append(")")
    return texts, lines


def step_notes(insts, rows, extended):
    """What the table cannot say of the listing, one line each."""

    def places(which):
        at = [str(row["pos"]) for inst, row in zip(insts, rows) if row["pos"] is not None and which(inst, row)]
        return len(at), ", ".join(at[:16]) + (", ..." if len(at) > 16 else "")

    notes = []
    n, at = places(lambda inst, row: inst.guessed and row["kind"] != "branch")
    if n:
        notes.append(
            f"not in the instruction list: {n} lines (positions {at}): every register such a line names is taken "
            "as read and the first one as written too, so its result also stands as a read"
        )
    last = max((k for k, row in enumerate(rows) if row["pos"] is not None), default=-1)
    n, at = places(lambda inst, row: row["kind"] == "branch" and row is not rows[last])
    if n:
        notes.append(
            f"branches in front of the last line: {n} (positions {at}): a producer is the last writer in the "
            "order of the lines, whichever path runs"
        )
    if not extended:
        notes.append(
            "the instruction list has no column of implicit operands: SCC, VCC and M0 are followed only where "
            "a line names them"
        )
    return notes


def steps(a, insts, src, base=0, extended=True):
    """--steps: nothing is lifted; the table and the schedule text go to standard output and, with --out, into
    two files."""
    real = [i for i in insts if not i.pad]
    loop, why = step_loop(insts, a.loop, base)
    rows = step_rows(insts, base, loop)
    schedule, schedule_lines = schedule_text(rows, a.stages or 1)
    kinds = Counter(row["kind"] for row in rows if row["pos"] is not None)
    head = [
        f"asm2region steps: {src}  (arch {a.arch})",
        f"instructions {len(real)}, waits and nops {len(insts) - len(real)}: "
        + ", ".join(f"{k} {n}" for k, n in kinds.most_common()),
        why,
        "producer: REG=POS the result of the instruction at POS, REG=POS+W from its word W on, "
        "REG=live-in no instruction in front writes it",
        "lds: the offset of an LDS read or write as the line gives it (offset0,offset1 of a line with two "
        "count elements, not bytes); carried: the registers read from the iteration before (their producer "
        "stands behind the reader)",
        "a row is one step: name it by its pos, an mma also by the steps its producer cells name, a load or an "
        "LDS read by its address register and offset",
        *step_notes(insts, rows, extended),
        "",
    ]
    text = steps_text(rows, head) + "\n" + "\n".join(schedule_lines) + "\n"
    sys.stdout.write(text)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        data = {"source": src, "arch": a.arch, "instructions": len(real), "kinds": dict(kinds), "loop": loop}
        data["schedule"] = schedule
        data["rows"] = rows
        files = {f"{a.name}_steps.txt": text, f"{a.name}_steps.json": json.dumps(data, indent=1) + "\n"}
        for fname, content in files.items():
            with open(os.path.join(a.out, fname), "w") as fh:
                fh.write(content)
        print("written: " + ", ".join(os.path.join(a.out, f) for f in files))
    return 0


flow_oplist_path = ""
_OPLISTS = {}


def write_oplist(arch, path):
    """Have llc write the instruction list of ``arch`` to ``path``."""
    root = os.environ.get("MLIR_PATH") or os.environ.get("REF_LLVM") or ""
    llc = os.path.join(root, "bin", "llc") if root else "llc"
    command = [llc, "-mtriple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-amdgpu-fly-machine-op"]
    command += [f"-amdgpu-fly-machine-op-list={path}", "-filetype=null"]
    try:
        done = subprocess.run(command, input="define void @f() {\n  ret void\n}\n", capture_output=True, text=True)
        why = "" if done.returncode == 0 else (done.stderr.strip().splitlines() or ["it failed"])[-1]
    except OSError as err:
        why = str(err)
    if why or not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise SystemExit(
            f"asm2region: no --oplist was given and {llc} wrote no instruction list for {arch}"
            + (f" ({why})" if why else "")
            + ". fix: give --oplist FILE, or set REF_LLVM to an LLVM install built with the fly-machine-op extension"
        )


def main(argv=None):
    global flow_oplist_path
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "listing", help="llvm-objdump -d text, a hotloop.py listing, a code object (.hsaco), or - for stdin"
    )
    ap.add_argument("--out", help="directory for the generated files (not needed with --steps)")
    ap.add_argument("--name", default="frag", help="name of the region and prefix of the files")
    ap.add_argument("--arch", help="the target (default: read from the code object's ELF flags; for a listing gfx942)")
    ap.add_argument(
        "--oplist",
        help="the list LLVM writes with -amdgpu-fly-machine-op-list for the arch "
        "(default: written to --out as machine-op-list-<arch>.tsv by llc of $MLIR_PATH or $REF_LLVM)",
    )
    ap.add_argument(
        "--steps",
        action="store_true",
        help="lift nothing: print the step table of the listing, one row per instruction with its position "
        "(as --slice counts), its kind (load, store, lds-read, lds-write, mma, barrier, wait, nop, branch, other) "
        "and, for every register it reads, the position of the instruction that wrote it or live-in; the offset "
        "of an LDS read or write; in a loop body (the last line branches back, or --loop) the registers carried "
        "from the iteration before; then the same steps as a schedule text, one word per step (--stages); with "
        "--out also written to <name>_steps.txt and <name>_steps.json. The "
        "listing may be the hot loop of a build of your own (a hotloop.py listing): its rows are the steps of "
        "that build in the order they run",
    )
    ap.add_argument(
        "--stages",
        type=int,
        metavar="N",
        help="with --steps: the loop body holds N pipeline stages of the same number of MMAs; the schedule text "
        "has one string per stage (default 1)",
    )
    ap.add_argument("--list", help=argparse.SUPPRESS)  # the name is --oplist in every tool: say so
    ap.add_argument("--keep", help=argparse.SUPPRESS)  # region_compare.py --keep keeps a directory: say the name
    ap.add_argument("--func", help="objdump text: the function (default: the largest)")
    ap.add_argument("--addr", metavar="A:B", help="objdump input: the instructions at hex addresses A..B")
    ap.add_argument("--objdump", help="llvm-objdump for a code object (default: $REF_LLVM/bin/llvm-objdump)")
    ap.add_argument(
        "--slice",
        metavar="A:B",
        help="instructions A..B of the listing, both ends included (5:7 is three instructions), counted from 0 with "
        "waits and nops not counted; the waits and nops in front of A and between A and B stay",
    )
    ap.add_argument(
        "--only",
        metavar="REGEX",
        help="lift only the instructions whose text matches (waits and nops stay): "
        "for a fragment into which the compiler mixed instructions of the code behind it",
    )
    ap.add_argument("--loop", action="store_true", help="the fragment is a loop body that ends with its branch")
    ap.add_argument(
        "--compiler",
        choices=("check", "assist"),
        help='the level written into the region: check (default) = mode="manual", compiler="check", the region holds '
        "the instructions as written and the compile checks it; assist = a manual region with every fx.rocdl.mir "
        "kept as written (kept_as_written()), the fallback for a fragment a check region refuses",
    )
    ap.add_argument(
        "--hazards",
        choices=("warn", "error", "fix"),
        help="with --compiler check: the hazards= written into the region, what a wait or nop the compiler needs and "
        "the region does not hold becomes: warn a flydsl.RegionWarning, error a flydsl.RegionError (on gfx942 / "
        "gfx950 the compiler adds it under neither: the binary of warn lacks it), fix the compiler adds it (listed "
        "in the report as the compiler's); not given: no hazards= is written and the region takes its default",
    )
    # asm2kernel.py --manual: a manual region, not kept as written
    ap.add_argument("--plain-manual", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument(
        "--live-out",
        metavar="REGS",
        help="the registers the code behind the fragment reads, e.g. 'v[0:3],s4' or '' for none (tools/asm2kernel.py "
        "computes them for each block of a whole kernel). LIVE_OUT then lists only these, and an instruction none of "
        "whose results is read in the fragment or behind it is left to FlyDSL's control flow: in a compiled listing its "
        "readers are branches and compares (the start value of a loop counter, a lane id only a branch condition reads)",
    )
    ap.add_argument(
        "--m0-nop",
        action="store_true",
        help="write `s_nop 0` in front of a load into LDS that stands directly behind the write of its M0 "
        '(LLVM\'s M0 hazard rule; code from inline assembly lacks it, and a compiler="check" region without it '
        "warns and on gfx942 / gfx950 is built without the nop, or with --hazards error is refused). The nops this "
        "writes are in <name>.expected.lst and counted in the report",
    )
    ap.add_argument(
        "--lds-alias",
        choices=("auto", "apart", "none"),
        help="alias scopes on the LDS instructions (extended mir): apart = the loads into LDS and the LDS reads "
        "and writes of the region are declared not to alias, so the compiler adds no wait between them and "
        "the listing's waits stand as written; none = no scopes; auto = apart if the fragment loads into LDS",
    )
    ap.add_argument(
        "--group",
        action="append",
        default=[],
        metavar="vN:COUNT",
        help="treat COUNT registers from vN (or sN, aN) as one live-in value",
    )
    ap.add_argument("--test-kernel", action="store_true", help="also write <name>_test.py")
    ap.add_argument("--all-gaps", action="store_true", help="report: list every unwritten line, not three per mnemonic")
    ap.add_argument(
        "--census",
        action="store_true",
        help="only count, instruction by instruction, what can be written and what not (any code, also "
        "with branches); writes <name>_census.txt/.json and no region",
    )
    a = ap.parse_args(argv)
    if a.list is not None:
        ap.error("--list is spelled --oplist. fix: write --oplist FILE")
    if a.keep is not None:
        ap.error("--keep is spelled --only. fix: write --only REGEX")
    if not a.out and not a.steps:
        ap.error("no --out: only --steps prints its result. fix: write --out DIR")
    if a.name == "live_ins":
        ap.error("--name live_ins is the function of the region file that binds the live-ins. fix: give another --name")
    if a.stages is not None and not a.steps:
        ap.error("--stages cuts the schedule text of --steps. fix: add --steps, or leave --stages out")
    if a.stages is not None and a.stages < 1:
        ap.error("--stages counts pipeline stages. fix: give 1 or more")
    if a.steps and a.census:
        ap.error("--steps and --census each print a table of their own. fix: give one of the two")
    if a.steps or a.census:
        # Both stop before a region is written: an option of the region would be taken and change nothing.
        idle = [
            name
            for name, given in (
                ("--test-kernel", a.test_kernel),
                ("--m0-nop", a.m0_nop),
                ("--live-out", a.live_out is not None),
                ("--compiler", a.compiler is not None),
                ("--hazards", a.hazards is not None),
                ("--lds-alias", a.lds_alias is not None),
                ("--all-gaps", a.all_gaps),
                ("--group", bool(a.group)),
            )
            if given
        ]
        if idle:
            table = "--steps" if a.steps else "--census"
            ap.error(
                f"{', '.join(idle)}: an option of the region written, and {table} writes no region. fix: leave "
                f"{'it' if len(idle) == 1 else 'them'} out, or drop {table}"
            )
    a.compiler = a.compiler or "check"
    a.lds_alias = a.lds_alias or "auto"
    if a.hazards and a.compiler != "check":
        ap.error('--hazards is the hazards= of a compiler="check" region: --compiler assist has none')
    # One line, not a traceback from deep in the lift.
    for name, value, base, sample in (("--addr", a.addr, 16, "1f00:2040"), ("--slice", a.slice, 10, "12:40")):
        try:
            if value is not None:
                _first, _last = (int(x, base) for x in value.split(":"))
        except ValueError:
            kind = "two hex addresses" if base == 16 else "two instruction numbers"
            ap.exit(2, f"asm2region: {name} takes A:B, {kind}, got {value!r}. fix: write it as {sample}\n")
    for path, what in ((a.listing, "the listing or code object"), (a.oplist, "the machine-op list of --oplist")):
        if path and path != "-" and not os.path.isfile(path):
            raise SystemExit(f"asm2region: {path}: no such file, {what}. fix: give the path of an existing file")
    try:
        a.arch = codeobject.lifter_arch(a.listing, a.arch)
    except ValueError as err:
        ap.error(str(err))

    if a.oplist or a.out:
        flow_oplist_path = a.oplist or os.path.join(a.out, f"machine-op-list-{a.arch}.tsv")
        if not a.oplist and not os.path.exists(flow_oplist_path):
            os.makedirs(a.out, exist_ok=True)
            write_oplist(a.arch, flow_oplist_path)
        if flow_oplist_path not in _OPLISTS:  # read once per process (asm2kernel.py lifts block after block)
            _OPLISTS[flow_oplist_path] = OpList(flow_oplist_path)
        oplist = _OPLISTS[flow_oplist_path]
    else:  # --steps without --out leaves no file behind
        with tempfile.TemporaryDirectory() as scratch:
            flow_oplist_path = os.path.join(scratch, f"machine-op-list-{a.arch}.tsv")
            write_oplist(a.arch, flow_oplist_path)
            oplist = OpList(flow_oplist_path)
    spans = None
    if a.listing != "-" and codeobject.is_code_object(a.listing):
        with open(a.listing, "rb") as fh:
            spans = {f.name: (f.addr, f.size) for f in codeobject.functions(codeobject.Elf(fh.read()))}
    lines = read_listing(load_text(a.listing, a.objdump), a.func, a.listing, spans)
    # the generated files name the listing by file name: its directory is the machine's, not part of the lift
    src = "standard input" if a.listing == "-" else os.path.basename(a.listing)
    if a.addr:
        lo, hi = (int(x, 16) for x in a.addr.split(":"))
        lines = [line for line in lines if lo <= line.addr <= hi]
        src += f" [{a.addr}]"
    base = 0  # the position of the first instruction, as the whole listing counts
    if a.slice:
        first, last = (int(x) for x in a.slice.split(":"))
        lines = slice_lines(lines, first, last)
        kept = [line.asm for line in lines[: next((k for k, line in enumerate(lines) if not line.pad), 0)]]
        src += f" [{a.slice}" + (f"; kept in front of {first}: " + ", ".join(kept) if kept else "") + "]"
        base = max(first, 0)
    if a.only:
        before = len(lines)
        lines = [line for line in lines if line.pad or re.search(a.only, line.asm)]
        src += f" [--only: {before - len(lines)} of {before} lines left out]"
    if not lines:
        raise SystemExit("asm2region: no instructions")
    groups = []
    for g in a.group:
        m = re.match(r"^([vsa])(\d+):(\d+)$", g)
        if not m:
            raise SystemExit(f"asm2region: --group {g!r}: expected vN:COUNT")
        groups.append((m.group(1), int(m.group(2)), int(m.group(2)) + int(m.group(3))))

    insts = [lift_one(line, oplist) for line in lines]
    if a.steps:
        for inst, line in zip(insts, lines):
            inst.pad = line.pad  # a position is what --slice counts: a v_nop keeps the place the listing gives it
        return steps(a, insts, src, base, oplist.extended)
    if a.census:
        return census(a, insts, src, oplist.extended)
    if a.m0_nop:
        # LLVM wants one wait state between a scalar write of M0 and a load into LDS; code made from inline
        # assembly has the load directly behind the write. The nop is written here, and marked as added.
        padded = []
        for inst in insts:
            before = padded[-1] if padded else None
            if (
                inst.kind == "mi"
                and inst.lds == "load"
                and before is not None
                and any(d.file == "m0" for d, _ in before.defs)
            ):
                padded.append(
                    Inst(
                        "s_nop 0",
                        True,
                        kind="nop",
                        call="fx.rocdl.s_nop(0)",
                        notes=["added by --m0-nop: not in the listing"],
                    )
                )
            padded.append(inst)
        insts = padded
    live_out = parse_regs(a.live_out)
    vskip = mark_ranges(insts)  # the s_setvskip ranges: the driver writes a uniform if round the skipped lines
    flow = settle(insts, groups, oplist.extended, a.loop, live_out=live_out)
    loop_marked = [k for k, i in enumerate(insts) if i.loop_control]

    # A region is straight-line code of instructions that can be written. An unwritten line with written
    # ones on both sides cuts the fragment: one region per piece, the author's code for the line between.
    def written(inst):
        return inst.kind in ("mi", "barrier") and not inst.loop_control

    cuts = [
        k
        for k, i in enumerate(insts)
        if i.kind == "gap"
        and not i.loop_control
        and any(written(x) for x in insts[:k])
        and any(written(x) for x in insts[k + 1 :])
    ]
    os.makedirs(a.out, exist_ok=True)
    files = {}
    if not cuts:
        text, data = report(a, insts, flow, src, loop_marked)
        skip = skip_if(insts, vskip)
        data["vskip_ranges"], data["skip_if"] = vskip, skip
        if skip:
            text += f"\nVSKIP: {skip} (the region runs only if the bit is clear; 'mixed': split by hand)\n"
        files[f"{a.name}_region.py"] = emit_region(a, insts, flow, a.name, src, skip if skip != "mixed" else None)
        files[f"{a.name}_report.txt"] = text
        files[f"{a.name}_report.json"] = json.dumps(data, indent=1) + "\n"
        files[f"{a.name}.expected.lst"] = emit_expected(insts, src)
        if a.test_kernel:
            files[f"{a.name}_test.py"] = emit_test(a, insts, flow, a.name)
    else:
        real = [i for i in insts if not i.pad]
        T = [f"asm2region report: {src}  (arch {a.arch})", ""]
        T.append(
            f"lines {len(insts)}: instructions {len(real)}; written {sum(1 for i in real if written(i))}, "
            f"cannot be written {sum(1 for i in real if i.kind == 'gap')}"
        )
        T.append(
            f"The fragment is cut at {len(cuts)} unwritten line(s) into {len(cuts) + 1} regions. Each region has its own"
        )
        T.append(
            "report; the author writes the code for each line between two regions (its inputs are live-outs of the"
        )
        T.append("region in front, its results live-ins of the one behind).")
        bounds = [-1] + cuts + [len(insts)]
        pieces = []
        a.loop = False  # a cut body has no single carry()
        for p in range(len(bounds) - 1):
            part = insts[bounds[p] + 1 : bounds[p + 1]]
            if not any(written(x) for x in part):
                continue
            pname = f"{a.name}_p{len(pieces)}"
            pflow = settle(part, groups, oplist.extended, live_out=live_behind(insts, bounds[p + 1], live_out))
            ptext, pdata = report(a, part, pflow, f"{src}, lines {bounds[p] + 1}..{bounds[p + 1] - 1}", [])
            skip = skip_if(part, vskip, bounds[p] + 1)
            pdata["skip_if"] = skip
            files[f"{pname}_region.py"] = emit_region(a, part, pflow, pname, src, skip if skip != "mixed" else None)
            files[f"{pname}_report.txt"] = ptext
            files[f"{pname}_report.json"] = json.dumps(pdata, indent=1) + "\n"
            files[f"{pname}.expected.lst"] = emit_expected(part, src)
            if a.test_kernel:
                files[f"{pname}_test.py"] = emit_test(a, part, pflow, pname)
            pieces.append((pname, bounds[p] + 1, bounds[p + 1] - 1, sum(1 for x in part if written(x)), skip))
        T.append("")
        for pname, lo, hi, n, skip in pieces:
            T.append(f"  region {pname}: lines {lo}..{hi}, {n} instructions" + (f"; VSKIP {skip}" if skip else ""))
        T.append("")
        T.append("unwritten lines:")
        for k, i in enumerate(insts):
            if i.kind == "gap":
                reads = ", ".join(str(r) for r, d in i.touched if not d) or "-"
                writes = ", ".join(str(r) for r, d in i.touched if d) or "-"
                T.append(f"  line {k} ({i.gap}): {i.asm}   reads {reads}; writes {writes}   [{i.why}]")
        text = "\n".join(T) + "\n"
        files[f"{a.name}_report.txt"] = text
        files[f"{a.name}_report.json"] = (
            json.dumps(
                {
                    "source": src,
                    "arch": a.arch,
                    "instructions": len(real),
                    "lifted": sum(1 for i in real if written(i)),
                    "pieces": [
                        {"name": n, "first_line": lo, "last_line": hi, "instructions": c}
                        | ({"skip_if": s} if s else {})
                        for n, lo, hi, c, s in pieces
                    ],
                    "gaps": [gap_entry(k, i) for k, i in enumerate(insts) if i.kind == "gap"],
                    "vskip_ranges": vskip,
                },
                indent=1,
            )
            + "\n"
        )
    for fname, content in files.items():
        with open(os.path.join(a.out, fname), "w") as fh:
            fh.write(content)
    sys.stdout.write(text)
    print("written: " + ", ".join(os.path.join(a.out, f) for f in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
