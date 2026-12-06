#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Lift the kernels of a code object one to one into regions the compiler adds nothing to.

Input: a code object (.co / .hsaco). Every kernel becomes one region of the none level
(`fx.region(name, mode="manual", compiler="none")`): its machine instructions on the registers the code
object uses, one `fx.rocdl.mir` each, with its labels and branches: the fallback that keeps any assembly
as it is. Nothing is interpreted: LLVM disassembles an instruction and assembles its text again
(`llvm-mc --show-inst`), which gives the operands the way the encoder takes them and must give the bytes
of the code object; the instruction is written back under the name of a code generation instruction with
that encoding, which the list LLVM writes with `-amdgpu-fly-machine-op-list` gives. A register the kernel
reads before it writes it holds what it held at the launch of the kernel; LLVM finds these registers itself.

A lift without --check verifies nothing: the files are written and the exit status is 0 whether or not
they give the kernel back. Only --check and --compare compare.

Output, in --out:

    <kernel>.ll          the kernel as LLVM IR: one none region (`llvm.amdgcn.fly.mir.raw`), for
                         `llc -amdgpu-fly-machine-op`
    <kernel>.py          the kernel as a FlyDSL kernel (--emit py); run as a script, it writes its code object
    <kernel>.report.txt  what was lifted and what was not, and with --check the comparison
    <kernel>.region.json the region report of the compile of --check (key "raw": findings, launch registers)

With --check the kernel is compiled into a code object (--built, default --out: <kernel>.hsaco): the IR
with llc and ld.lld, or, where --emit names py and not ll, the FlyDSL kernel by running <kernel>.py. With
--compare BUILT a code object built another way is taken. Compared with the original, each part on its own:

    instruction identity: same                the same instruction bytes, the same number of instructions,
    instruction identity: DIFFERENT (...)     and no `tail` finding in the region report (a kernel that
                                              does not end the program)
    instruction identity: same (N words differ only in unused bits)
                                              the same but for the unused bits of N scaled MFMAs (below);
                                              the line `check:` then has `bytes same but for unused bits`
    launch state: same                        what the kernel descriptor asks the hardware for at launch:
    launch state: DIFFERENT (fields)          every enable bit, the user SGPR count, the segment sizes, the
                                              register counts, the float modes, the entry
    other fields (reference):                 a line `field: original -> rebuilt` for every other difference
                                              of the descriptor, of the kernel's entry in the metadata note
                                              (the arguments key by key), of the other top-level keys of the
                                              note, and of the register counts of the note; what every
                                              rebuilt kernel's note says differently is left out and counted

and, from the region report, what LLVM would have added to the kernel (`findings: N (nop a, wait b, ...)`),
the registers the hardware loads at launch that it reads, and the registers it reads that nothing wrote.
The exit status of --check and --compare is 0 only if every kernel was lifted and its instruction identity
is `same`.

    python3 tools/asm2raw.py kernel.co --out out/ --llvm $MLIR_PATH --check
    python3 tools/asm2raw.py kernel.co --out out/ --llvm $MLIR_PATH --emit py --check

With --func, --ranges lists the loop ranges of the kernel and whether each can be cut, and --split
A:B[,C:D...] with --emit py writes the kernel cut at these ranges into several such regions,
<kernel>.split.py (tools/asm2raw_split.py).

Not lifted, with the reason in the report: a file that cannot be read or is not an AMDGPU code object (not
a 64-bit little-endian ELF file, such as a clang offload bundle or a file cut short, or the ELF file of
another machine; the reason on stdout only), a relocatable object, an instruction that LLVM does not
assemble back to its bytes, a branch out of the kernel or through a register, a kernel whose last
instruction does not end the program, a kernel whose arguments the hardware preloads into registers, a
kernel whose descriptor enters it elsewhere than at its symbol (the entry rounded down to 256 bytes). A
function without a kernel descriptor is not a kernel and is only named. One difference from LLVM's bytes is
lifted: bit 13 or 14 set in the first word of a v_mfma_scale_f32_16x16x128_f8f6f4, which LLVM's encoding of
it does not use; a `note:` line counts these instructions, and the rebuilt kernel has 0 there. Arguments that
the runtime fills (a `hidden_*` kind in the metadata) are parameters of the rebuilt kernel, which the caller fills:
a `warning:` line names them, and nothing else is done about them.

Experimental, like the rest of region modes (docs/experimental/region_modes.md).
"""

import argparse
import difflib
import itertools
import json
import keyword
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import namedtuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # codeobject.py is beside this file
from codeobject import (  # noqa: E402
    Elf,
    Function,
    descriptor_fields,
    disassemble,
    entry_point,
    functions,
    instruction_bounds,
)

# Whether a launch state that differs fails the run as different instruction bytes do.
LAUNCH_STATE_DECIDES_EXIT = False

# --------------------------------------------------------------------------------------------------
# The instructions LLVM can hold in a none region


class Row:
    """One instruction name of the list LLVM writes with -amdgpu-fly-machine-op-list (its raw-region columns)."""

    __slots__ = ("name", "encoding", "operands", "defs", "reads", "writes", "flags", "tied", "not_encoded")

    def __init__(self, fields):
        self.name, _, self.encoding, operands, defs, implicit, flags, tied, not_encoded = fields
        # Operand -> the definition it is the old value of.
        self.tied = {} if tied == "-" else {int(k): int(d) for k, d in (pair.split("=") for pair in tied.split(","))}
        # Operands the encoding has no field for (op_sel, op_sel_hi, neg_lo, neg_hi: it takes them from the
        # source modifiers).
        self.not_encoded = set() if not_encoded == "-" else {int(k) for k in not_encoded.split(",")}
        operands = operands.strip()[1:-1].strip()
        self.operands = [o.strip() for o in operands.split(",")] if operands else []
        self.defs = int(defs)
        reads, writes = implicit.split(" ")
        self.reads = [r for r in reads[len("reads=") :].split(",") if r]
        self.writes = [r for r in writes[len("writes=") :].split(",") if r]
        self.flags = set() if flags == "-" else set(flags.split(","))


def read_list(path: str) -> dict:
    """The rows of the list by the name of the encoding (what a disassembler calls the instruction), in its order."""
    by_encoding = {}
    with open(path) as fh:
        for line in fh:
            fields = line.rstrip("\n").split("\t")
            # 13 columns where a none region can hold the instruction: the name, 4 columns about a
            # llvm.amdgcn.fly.mir.* call, then "ok" and what the none region needs.
            if len(fields) == 13 and fields[5] == "ok":
                row = Row([fields[0]] + fields[5:])
                by_encoding.setdefault(row.encoding, []).append(row)
    if not by_encoding:
        raise ValueError(f"{path} holds no instruction: is it the list of -amdgpu-fly-machine-op-list?")
    return by_encoding


def _preference(row: Row):
    """Which of the rows that give the same bytes is named: decided by what the rows say, not by their names.

    1. A row with no tied operand: every operand is taken as written (an MFMA whose C is not its result).
    2. A row that does not read M0 where another one does: an LDS access is checked against M0 before gfx9
       only, and the list gives the later form as a row of its own.
    3. The row that reads the most implicitly: nothing a form of the instruction reads is left out.
    Rows equal in all of that are the same to a none region; the name only makes the pick the same every time.
    """
    return bool(row.tied), "m0" in row.reads, -len(row.reads), len(row.name), row.name


def candidates(table: dict, encoding: str) -> list:
    """The rows that give the bytes of ``encoding``, the one to name first."""
    # LLVM has a second encoding of the same bytes for an LDS access of gfx9 and later; the assembler gives
    # the first for both, and the list links the two by this name only.
    return sorted(table.get(encoding + "_gfx9", []) + table.get(encoding, []), key=_preference)


def complete(operands, row: Row):
    """The operands the assembler gives, as the description of ``row`` takes them, or None.

    The assembler leaves out an operand that is the old value of a definition, or writes 0 in its place
    (the bit set and clear instructions: ``s_bitset1_b32 s5, 13`` reads s5), and writes an immediate that
    the encoding has no field for: one more than the description has, or the copy of the modifier bits
    that it keeps in op_sel, op_sel_hi, neg_lo and neg_hi.
    """
    operands = list(operands)
    while len(operands) > len(row.operands) and operands[-1] == ("imm", 0):
        operands.pop()
    # A register operand that is the old value of a definition is that register, whatever the assembler wrote.
    for index, definition in row.tied.items():
        if (
            index < len(operands)
            and definition < len(operands)
            and operands[index] == ("imm", 0)
            and not row.operands[index].startswith("imm")
        ):
            operands[index] = operands[definition]
    while len(operands) < len(row.operands):
        index = len(operands)
        if index in row.tied and row.tied[index] < len(operands):
            operands.append(operands[row.tied[index]])
        elif row.operands[index].startswith("imm"):
            operands.append(("imm", 0))
        else:
            return None
    if len(operands) != len(row.operands):
        return None
    return [("imm", 0) if index in row.not_encoded else operand for index, operand in enumerate(operands)]


# --------------------------------------------------------------------------------------------------
# Decoding

Inst = namedtuple("Inst", "addr size raw text encoding operands canonical unused", defaults=(False,))
# operands: ("reg", name) | ("imm", value) | ("lit", value): a constant kept in a literal though it has an
# inline encoding. unused: not canonical, and the bytes differ from LLVM's in nothing but UNUSED_BITS.

# Bits that LLVM's encoding of an instruction does not use: (how the name of the encoding starts, which 32-bit
# word of the instruction, the bits of that word). The assembler writes 0 there and the disassembler gives the
# same text whether they are set or not; code written by hand may have them set. One entry, the scaled MFMA:
# its encoding class VOP3PXe (llvm/lib/Target/AMDGPU/VOPInstructions.td) assigns nothing to Inst{13} ("unused
# op_sel") and Inst{14} ("unused op_sel_hi2"). Nothing else is let through: any other bit LLVM does not write
# back, of this instruction too, keeps the kernel from being lifted.
UNUSED_BITS = (("V_MFMA_SCALE_F32_16X16X128_F8F6F4", 0, 0x6000),)
# The note of a lift that has such instructions.
UNUSED_BITS_NOTE = (
    "{count} instructions have bits set that LLVM's encoding does not use (v_mfma_scale_f32_16x16x128_f8f6f4, "
    "bits 13 and 14 of the first word); LLVM writes 0 there"
)


def unused_bits(encoding: str, size: int) -> bytes:
    """What UNUSED_BITS names of an instruction of ``size`` bytes with the encoding ``encoding``, as its bytes."""
    mask = bytearray(size)
    for prefix, word, bits in UNUSED_BITS:
        if encoding.startswith(prefix):
            for i, byte in enumerate(bits.to_bytes(4, "little")):
                mask[4 * word + i] |= byte
    return bytes(mask)


def only_unused_differ(a: bytes, b: bytes, mask: bytes) -> bool:
    """Whether ``a`` and ``b`` differ, and in no bit that is not set in ``mask``."""
    return a != b and len(a) == len(b) and not any((x ^ y) & ~m for x, y, m in zip(a, b, mask))


def objdump_bounds(objdump: str, path: str, arch: str = None) -> dict:
    """Address -> (size, text) of every instruction llvm-objdump decodes in the code object."""
    return instruction_bounds(disassemble(path, objdump, arch))


def _llvm_mc(llvm_mc: str, arch: str, source: str, *flags):
    return subprocess.run(
        [llvm_mc, "-triple=amdgcn", f"-mcpu={arch}", *flags], input=source, capture_output=True, text=True
    )


def decode(llvm_mc: str, arch: str, func: Function, bounds: dict):
    """The instructions of ``func``; raises ValueError where the bytes are not instructions."""
    pieces = []
    addr = func.addr
    end = func.addr + func.size
    while addr < end:
        if addr not in bounds:
            raise ValueError(f"no instruction at {addr:#x}: data or an unknown encoding in the code")
        size, text = bounds[addr]
        if addr + size > end:
            raise ValueError(f"the instruction at {addr:#x} runs over the end of the function")
        pieces.append((addr, size, text))
        addr += size

    # The text of each instruction as LLVM writes it: a branch with the number it holds, a constant
    # that is kept in a literal as lit().
    source = "\n".join(
        "[" + " ".join(f"{b:#04x}" for b in func.code[a - func.addr : a - func.addr + size]) + "]"
        for a, size, _ in pieces
    )
    run = _llvm_mc(llvm_mc, arch, source, "--disassemble")
    texts = [line.strip() for line in run.stdout.splitlines() if line.startswith("\t") and line.strip() != ".text"]
    if run.returncode or len(texts) != len(pieces):
        raise ValueError(
            f"llvm-mc disassembled {len(texts)} of {len(pieces)} instructions: "
            + (run.stderr.strip().splitlines() or ["?"])[0]
        )

    # Assembled again: the operands in the order of the instruction's description, complete, and the
    # bytes LLVM encodes them to.
    run = _llvm_mc(llvm_mc, arch, "\n".join(texts) + "\n", "--show-inst", "--show-encoding")
    chunks = re.split(r"\n(?=[^\n]*; encoding: \[)", "\n" + run.stdout)[1:]
    if run.returncode or len(chunks) != len(pieces):
        where = re.search(r"<stdin>:(\d+):\d+: error: (.*)", run.stderr)
        if where:
            n = int(where.group(1)) - 1
            raise ValueError(f"{pieces[n][0]:#x}: llvm-mc does not assemble {texts[n]!r}: {where.group(2)}")
        raise ValueError(f"llvm-mc assembled {len(chunks)} of {len(pieces)} instructions")

    insts = []
    for (addr, size, _), text, chunk in zip(pieces, texts, chunks):
        raw = func.code[addr - func.addr : addr - func.addr + size]
        head = re.search(r"; encoding: \[([^\]]*)\]", chunk)
        again = bytes(int(b, 16) for b in head.group(1).split(","))
        name = re.search(r"<MCInst #\d+ (\w+)", chunk)
        if not name:
            raise ValueError(f"llvm-mc printed no instruction for {text!r} at {addr:#x}")
        operands = []
        for line in chunk.splitlines():
            if "<MCOperand " not in line:
                continue
            kind, _, value = line.split("<MCOperand ", 1)[1].rstrip().rstrip(">").partition(":")
            if kind == "Reg":
                operands.append(("reg", value))
            elif kind == "Imm":
                operands.append(("imm", int(value)))
            elif kind == "Expr" and re.fullmatch(r"lit\((-?(?:0x[0-9a-fA-F]+|\d+))\)", value):
                operands.append(("lit", int(value[4:-1], 0)))
            else:
                raise ValueError(f"operand {value!r} of {text!r} at {addr:#x} is not a register or a number")
        unused = only_unused_differ(raw, again, unused_bits(name.group(1), size))
        insts.append(Inst(addr, size, raw, text, name.group(1), operands, again == raw, unused))
    return insts


_FILES = {"SGPR": "s", "VGPR": "v", "AGPR": "a", "TTMP": "ttmp"}
_FILE_REG = re.compile(r"(SGPR|VGPR|AGPR|TTMP)(\d+)")
_ENCODING_OF_REGISTER = re.compile(r"_(?:gfxpre11|gfx11plus|gfx9plus|vi)(?=_|$)")


def register_name(llvm_name: str) -> str:
    """The name of a register in a none region: "SGPR2_SGPR3" is "s[2:3]", "VCC" is "vcc"."""
    # A register whose number depends on the target has a name per encoding.
    llvm_name = _ENCODING_OF_REGISTER.sub("", llvm_name)
    parts = llvm_name.split("_")
    matches = [_FILE_REG.fullmatch(p) for p in parts]
    if all(matches) and len({m.group(1) for m in matches}) == 1:
        numbers = [int(m.group(2)) for m in matches]
        if numbers == list(range(numbers[0], numbers[0] + len(numbers))):
            prefix = _FILES[matches[0].group(1)]
            return f"{prefix}{numbers[0]}" if len(numbers) == 1 else f"{prefix}[{numbers[0]}:{numbers[-1]}]"
    return llvm_name.lower()


_NUMBERED = re.compile(r"^(?:s|v|a|ttmp)(?:\d+|\[(\d+):(\d+)\])$")
_CLASS_BITS = re.compile(r"_(\d+)")


def _misfit(operands, row: Row) -> int:
    """How many numbered registers have another width than the description of ``row`` gives their operand.

    The list has a D16 buffer access once with the packed and once with the unpacked register.
    """
    count = 0
    for (kind, value), takes in zip(operands, row.operands):
        m = _NUMBERED.match(register_name(value)) if kind == "reg" else None
        bits = _CLASS_BITS.search(takes)
        if m and bits:
            width = 32 * (int(m.group(2)) - int(m.group(1)) + 1) if m.group(1) else 32
            count += width != int(bits.group(1))
    return count


# --------------------------------------------------------------------------------------------------
# Lifting

# The instructions whose 16-bit immediate LLVM takes sign-extended, as its verifier does; the list has no
# column for it. The assembler gives the 16 bits as they are: 0xfffd where the instruction means -3.
SIGNED_IMM16 = frozenset(
    ["S_MOVK_I32", "S_CMOVK_I32", "S_ADDK_I32", "S_MULK_I32"]
    + [f"S_CMPK_{condition}_I32" for condition in ("EQ", "LG", "GT", "GE", "LT", "LE")]
)


class Item:
    """An instruction of a lifted kernel."""

    __slots__ = ("inst", "row", "operands", "target")

    def __init__(self, inst, row, operands, target):
        self.inst, self.row, self.operands, self.target = inst, row, operands, target


class Lifted:
    """A kernel as a none region: its items and the labels in front of them."""

    def __init__(self, func: Function):
        self.func = func
        self.items = []
        self.labels = {}  # address -> name
        self.problems = []  # why the region cannot be the kernel
        self.notes = []  # what the reader should know
        self.warnings = []  # what the rebuilt kernel does otherwise than the original, though it is the same code


def _label(addr: int) -> str:
    return f"L_{addr:x}"


def lift(func: Function, insts, table: dict) -> Lifted:
    out = Lifted(func)
    starts = {inst.addr for inst in insts}
    end = func.addr + func.size
    unknown = {}
    for inst in insts:
        rows = candidates(table, inst.encoding)
        if not rows:
            unknown.setdefault(inst.encoding, inst)
            continue
        # Of the rows that take the operands the assembler gives (S_WAKEUP with and without an operand), the
        # first whose registers have the widths the row names.
        fits = [(row, given) for row in rows for given in (complete(inst.operands, row),) if given is not None]
        if not fits:
            out.problems.append(
                f"{inst.addr:#x}: {inst.text!r} has {len(inst.operands)} operands and {rows[0].name} takes "
                f"{len(rows[0].operands)}"
            )
            continue
        row, given = min(fits, key=lambda fit: _misfit(fit[1], fit[0]))
        operands, target = [], None
        for (kind, value), takes in zip(given, row.operands):
            if takes == "label":
                offset = value - (1 << 16) if value >= (1 << 15) else value
                target = inst.addr + 4 + 4 * offset
                if target == end:
                    out.problems.append(f"{inst.addr:#x}: {inst.text!r} branches to the end of the kernel")
                elif target not in starts:
                    out.problems.append(f"{inst.addr:#x}: {inst.text!r} branches out of the kernel, to {target:#x}")
                out.labels.setdefault(target, _label(target))
                operands.append(_label(target))
            elif kind == "reg":
                operands.append(register_name(value))
            else:
                if row.name in SIGNED_IMM16 and (1 << 15) <= value < (1 << 16):
                    value -= 1 << 16
                operands.append(value)
                if kind == "lit":
                    out.problems.append(
                        f"{inst.addr:#x}: {inst.text!r} keeps a constant in a literal that has an inline encoding"
                    )
        if not inst.canonical and not inst.unused:
            out.problems.append(f"{inst.addr:#x}: {inst.text!r} is not encoded the way LLVM encodes it")
        if "branch" in row.flags and target is None:
            out.problems.append(f"{inst.addr:#x}: {inst.text!r} branches to an address in a register")
        out.items.append(Item(inst, row, operands, target))
    for encoding, inst in sorted(unknown.items()):
        out.problems.append(f"no code generation instruction for {encoding} ({inst.text!r} at {inst.addr:#x})")
    if not insts:
        out.problems.append("the function has no instruction")
    elif out.items and out.items[-1].inst is insts[-1] and not out.items[-1].row.flags & {"barrier", "return"}:
        # LLVM would end the program behind it, or run on: either way not the kernel.
        last = insts[-1]
        out.problems.append(
            f"the last instruction, {last.text!r} at {last.addr:#x}, does not end the program (no s_endpgm, no "
            "branch): the function is cut short (a symbol inside the kernel, a size that ends early) or runs on "
            "into what is behind it"
        )
    reads_pc = [item.inst for item in out.items if item.row.name.startswith("S_GETPC_B64")]
    if reads_pc:
        out.notes.append(
            f"reads the program counter ({reads_pc[0].text!r} at {reads_pc[0].addr:#x}"
            + (f" and {len(reads_pc) - 1} more" if len(reads_pc) > 1 else "")
            + "): data it addresses that way (a table behind the code, .rodata) is not rebuilt, and the rebuilt "
            "code object does not have it at that distance"
        )
    unused = sum(item.inst.unused for item in out.items)
    if unused:
        out.notes.append(UNUSED_BITS_NOTE.format(count=unused))
    preload = descriptor_fields(func.descriptor)["kernarg_preload_length"] if func.descriptor else 0
    if preload:
        # Seen on the device: the rebuilt kernel faults. The preloaded words are user SGPRs, and the
        # registers of the work-group ids come behind the user SGPRs.
        out.problems.append(
            f"the kernel descriptor has the hardware load {preload} words of arguments into scalar registers "
            "(kernarg_preload_length), which a rebuilt kernel cannot ask for: the registers behind them, the "
            "work-group ids, would not be where the code reads them"
        )
    entry = entry_point(func)
    if entry and entry[0] != func.addr:
        # LLVM enters a kernel at its symbol, which it aligns to 256 bytes.
        where = (
            f"kernel_code_entry_byte_offset enters the kernel at {entry[0]:#x}, the kernel symbol is at {func.addr:#x}"
        )
        if entry[1] == func.addr:
            out.notes.append(f"{where}: not aligned; rounded down to 256 bytes, {entry[1]:#x}, it is the symbol")
        else:
            out.problems.append(f"{where}: rounded down to 256 bytes, {entry[1]:#x}, it is not the symbol")
    if func.descriptor:
        try:
            register_counts(descriptor_fields(func.descriptor))
        except ValueError as err:
            out.problems.append(str(err))
    filled = runtime_filled(func)
    if filled:
        out.warnings.append(RUNTIME_FILLED.format(args=filled[0], params=filled[1]))
    return out


RUNTIME_FILLED = (
    "the runtime fills {args}; the rebuilt kernel has them as the parameters {params}, which the caller fills and "
    "the runtime does not (its metadata lists them as plain arguments). fix: pass each of these parameters, in "
    "the launch, the value the runtime gives it"
)


def runtime_filled(func: Function):
    """``(the hidden_* arguments, the parameters that hold them)`` as text, or None.

    The runtime writes an argument of a ``hidden_*`` kind (the work-group count, the work-group size, ...) into
    the argument segment itself; the rebuilt kernel's metadata names none of that kind, so the runtime leaves
    those bytes to the caller. A kernel that reads one of them reads what the caller passed.
    """
    try:
        params = parameters(func)
    except (ValueError, KeyError, TypeError):
        return None  # metadata the layout refuses is reported where the parameters are written
    hidden = [a for a in (func.metadata or {}).get(".args", []) if str(a.get(".value_kind", "")).startswith("hidden_")]
    if not params or not hidden:
        return None
    spans, pos = [], 0
    for name, nbytes in params:
        spans.append((pos, pos + nbytes, name))
        pos += nbytes
    args, names = [], []
    for arg in sorted(hidden, key=lambda a: a[".offset"]):
        start, end = arg[".offset"], arg[".offset"] + arg[".size"]
        held = [name for first, last, name in spans if first < end and start < last]
        if held:
            args.append(f"{arg['.value_kind']} (offset {start})")
            names += [name for name in held if name not in names]
    return (", ".join(args), ", ".join(names)) if args else None


# --------------------------------------------------------------------------------------------------
# Writing


def register_counts(fields: dict):
    """(V, A, S): the VGPRs, AGPRs and SGPRs a none region asks for ("amdgpu-fly-mir-raw-vgprs" ...).

    From the original descriptor, so that LLVM makes its three register-count fields back:
    accum_offset = ceil(V / 4) - 1, granulated_workitem_vgpr_count = ceil((alignTo(V, 4) + A) / 8) - 1,
    granulated_wavefront_sgpr_count = ceil(S / 8) - 1.
    """
    vgprs = 4 * (fields["accum_offset"] + 1)
    agprs = 8 * (fields["granulated_workitem_vgpr_count"] + 1) - vgprs
    sgprs = 8 * (fields["granulated_wavefront_sgpr_count"] + 1)
    if agprs < 0:
        raise ValueError(
            f"the kernel descriptor has accum_offset {fields['accum_offset']} behind its VGPRs "
            f"(granulated_workitem_vgpr_count {fields['granulated_workitem_vgpr_count']}): no AGPR count gives both"
        )
    return vgprs, agprs, sgprs


def launch_ids(fields: dict) -> dict:
    """What the descriptor has the hardware load besides the arguments, as the compile hint `launch_ids` takes it."""
    ids = {
        "workgroup": "".join(a for a in "xyz" if fields[f"enable_sgpr_workgroup_id_{a}"]),
        "workitem": "xyz"[: fields["enable_vgpr_workitem_id"] + 1],
    }
    ids.update({key: True for key in ("dispatch_id", "dispatch_ptr", "queue_ptr") if fields[f"enable_sgpr_{key}"]})
    return ids


def kernel_attributes(fields: dict, arch: str):
    """The function attributes that make LLVM ask the hardware for what the descriptor asks for."""
    # The kernel reads its argument segment itself; LLVM adds no hidden arguments to it.
    attrs = ["nounwind", f'"target-cpu"="{arch}"', '"amdgpu-no-implicitarg-ptr"']
    for field, attr in (
        ("enable_sgpr_dispatch_ptr", "amdgpu-no-dispatch-ptr"),
        ("enable_sgpr_queue_ptr", "amdgpu-no-queue-ptr"),
        ("enable_sgpr_dispatch_id", "amdgpu-no-dispatch-id"),
        # LLVM keeps the register of a work-group id for the cluster id of the same axis as well.
        ("enable_sgpr_workgroup_id_x", "amdgpu-no-workgroup-id-x"),
        ("enable_sgpr_workgroup_id_x", "amdgpu-no-cluster-id-x"),
        ("enable_sgpr_workgroup_id_y", "amdgpu-no-workgroup-id-y"),
        ("enable_sgpr_workgroup_id_y", "amdgpu-no-cluster-id-y"),
        ("enable_sgpr_workgroup_id_z", "amdgpu-no-workgroup-id-z"),
        ("enable_sgpr_workgroup_id_z", "amdgpu-no-cluster-id-z"),
    ):
        if not fields[field]:
            attrs.append(f'"{attr}"')
    ids = fields["enable_vgpr_workitem_id"]
    attrs += [f'"amdgpu-no-workitem-id-{axis}"' for axis, need in (("y", 1), ("z", 2)) if ids < need]
    # The registers the descriptor asks for, and the launch ids: LLVM takes them for a none region.
    vgprs, agprs, sgprs = register_counts(fields)
    attrs += [
        f'"amdgpu-fly-mir-raw-vgprs"="{vgprs}"',
        f'"amdgpu-fly-mir-raw-agprs"="{agprs}"',
        f'"amdgpu-fly-mir-raw-sgprs"="{sgprs}"',
    ]
    asked = launch_ids(fields)
    attrs.append(f'"amdgpu-fly-mir-raw-ids"="{asked["workgroup"]}/{asked["workitem"]}"')
    # The same inputs as the amdgpu-no-* attributes above leave on, for an LLVM that takes them from here.
    inputs = [key.replace("_", "-") for key in ("dispatch_ptr", "queue_ptr", "dispatch_id") if asked.get(key)]
    attrs.append(f'"amdgpu-fly-mir-raw-inputs"="{",".join(inputs)}"')
    if fields["group_segment_fixed_size"]:
        attrs.append(f'"amdgpu-lds-size"="{fields["group_segment_fixed_size"]}"')
    if not fields["enable_ieee_mode"]:
        attrs.append('"amdgpu-ieee"="false"')
    if not fields["enable_dx10_clamp"]:
        attrs.append('"amdgpu-dx10-clamp"="false"')

    # Denormals: bit 0 clear flushes the sources, bit 1 clear the results. LLVM keeps both.
    def env(mode):
        return ("ieee" if mode & 2 else "preservesign") + "|" + ("ieee" if mode & 1 else "preservesign")

    wide, single = fields["float_denorm_mode_16_64"], fields["float_denorm_mode_32"]
    parts = ([env(wide)] if wide != 3 else []) + ([f"float: {env(single)}"] if single != wide else [])
    if parts:
        attrs.append(f"denormal_fpenv({', '.join(parts)})")
    return attrs


def parameters(func: Function):
    """[(name, bytes)]: parameters that lay the argument segment out as the kernel's metadata does.

    An argument of 4 or 8 bytes at an offset LLVM would give it is a parameter of its name; anything else
    (a block of bytes, a gap, the rest of the segment) is covered by words. Without metadata, the size the
    descriptor gives. None where the descriptor does not have the hardware load the address of the segment:
    a parameter would make LLVM ask for it, and the registers behind it would move.
    """
    fields = descriptor_fields(func.descriptor) if func.descriptor else None
    if fields and not fields["enable_sgpr_kernarg_segment_ptr"]:
        return []
    meta = func.metadata or {}
    args = sorted(meta.get(".args", []), key=lambda a: a[".offset"])
    size = meta.get(".kernarg_segment_size", fields["kernarg_size"] if fields else 0)
    params, seen, pos = [], set(), 0

    def add(name, nbytes):
        nonlocal pos
        name = re.sub(r"\W", "_", name)
        if not name.isidentifier() or keyword.iskeyword(name):
            name = "arg_" + name
        if name in seen:
            name = f"{name}_{pos}"
        seen.add(name)
        params.append((name, nbytes))
        pos += nbytes

    def cover(end, name):
        while pos < end:
            add(f"{name}_{pos}", 4 if pos % 4 == 0 and end - pos >= 4 else 1)

    for index, arg in enumerate(args):
        offset, nbytes, name = arg[".offset"], arg[".size"], arg.get(".name") or f"arg{index}"
        if offset < pos:
            raise ValueError(f"argument {name!r} at offset {offset} lies over the argument in front of it")
        cover(offset, "pad")
        if nbytes in (4, 8) and offset % nbytes == 0:
            add(name, nbytes)
        else:
            cover(offset + nbytes, name)
    cover(size, "pad")
    return params


def work_group(func: Function):
    """(the work-group size the metadata requires or None, the largest number of work-items it allows or None)."""
    meta = func.metadata or {}
    return meta.get(".reqd_workgroup_size"), meta.get(".max_flat_workgroup_size")


def raw_region(lifted: Lifted):
    """(the call, the declaration of what it calls, its metadata nodes) of the kernel as one none region.

    The one place that knows the intrinsic: the text around it (write_ll) is the same for any other.
    """
    body = []
    for item in lifted.items:
        if item.inst.addr in lifted.labels:
            body.append(f'!"{lifted.labels[item.inst.addr]}"')
        ops = "".join(f', !"{o}"' if isinstance(o, str) else f", i64 {_signed(o)}" for o in item.operands)
        body.append(f'!{{!"{item.row.name}"{ops}}}')
    return (
        "  call void @llvm.amdgcn.fly.mir.raw(metadata !0)",
        "declare void @llvm.amdgcn.fly.mir.raw(metadata)",
        ["!0 = !{i32 1, !1}", "!1 = !{" + ", ".join(body) + "}"],
    )


def write_ll(lifted: Lifted, arch: str) -> str:
    func = lifted.func
    fields = descriptor_fields(func.descriptor) if func.descriptor else None
    call, declaration, nodes = raw_region(lifted)
    lines = [
        f"; {func.name}: lifted one to one by tools/asm2raw.py",
        'target triple = "amdgcn-amd-amdhsa"',
        "",
    ]
    params = [f"i{8 * nbytes} %{name}" for name, nbytes in parameters(func)]
    if not params and fields and fields["enable_sgpr_kernarg_segment_ptr"]:
        # A kernel gets the address of its arguments if it has any, also one of no size.
        params.append("[0 x i32]")
    # Arguments the hardware loads into scalar registers at launch (kernarg_preload_length) are not
    # asked for: LLVM would put its own header in front of the kernel, which holds one already.
    reqd, flat = work_group(func)
    attrs = kernel_attributes(fields, arch) if fields else ["nounwind"]
    if reqd:
        # LLVM takes a required work-group size only with the same number as the smallest and the largest.
        flat = reqd[0] * reqd[1] * reqd[2]
        attrs.append(f'"amdgpu-flat-work-group-size"="{flat},{flat}"')
    elif flat:
        attrs.append(f'"amdgpu-flat-work-group-size"="1,{flat}"')
    reqd_md = f" !reqd_work_group_size !{len(nodes)}" if reqd else ""
    # The parameters make the arguments of the metadata note; a none region uses none of them (LLVM would
    # load them in front of it).
    lines += [
        f"define amdgpu_kernel void @{func.name}({', '.join(params)}) #0{reqd_md} {{",
        call,
        "  ret void",
        "}",
        "",
        declaration,
        "",
        "attributes #0 = { " + " ".join(attrs) + " }",
        "",
        *nodes,
    ]
    if reqd:
        lines.append(f"!{len(nodes)} = !{{" + ", ".join(f"i32 {n}" for n in reqd) + "}")
    return "\n".join(lines) + "\n"


def _signed(value: int) -> int:
    return value - (1 << 64) if value >= (1 << 63) else value


_TYPES = {8: "fx.Int64", 4: "fx.Int32", 1: "fx.Int8"}


def compile_hints(fields: dict) -> dict:
    """The compile hints that make the FlyDSL kernel ask the hardware for what the descriptor asks for."""
    vgprs, agprs, sgprs = register_counts(fields)
    hints = {
        "launch_ids": launch_ids(fields),
        "descriptor_vgprs": vgprs,
        "descriptor_agprs": agprs,
        "descriptor_sgprs": sgprs,
    }
    if fields["group_segment_fixed_size"]:
        hints["static_lds_size"] = fields["group_segment_fixed_size"]
    for key in ("float_denorm_mode_32", "float_denorm_mode_16_64"):
        if fields[key] != 3:
            hints[key] = fields[key]
    for key, field in (("ieee_mode", "enable_ieee_mode"), ("dx10_clamp", "enable_dx10_clamp")):
        if not fields[field]:
            hints[key] = False
    return hints


def _source(value) -> str:
    """``value`` (a str, an int, a bool or a dict of them) as Python source, strings in double quotes."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_source(k)}: {_source(v)}" for k, v in value.items()) + "}"
    return json.dumps(value) if isinstance(value, str) else repr(value)


def write_py(lifted: Lifted, arch: str) -> str:
    """The kernel as a FlyDSL kernel: one region of the none level, one fx.rocdl.mir per instruction."""
    func = lifted.func
    name = re.sub(r"\W", "_", func.name)
    if not name.isidentifier() or keyword.iskeyword(name):
        name = "kernel_" + name
    fields = descriptor_fields(func.descriptor)
    params = [(param, _TYPES[nbytes]) for param, nbytes in parameters(func)]
    if not params and fields["enable_sgpr_kernarg_segment_ptr"]:
        # A kernel gets the address of its arguments only if it has one: a word nothing reads.
        params.append(("pad_0", _TYPES[4]))
    reqd, flat = work_group(func)

    def wrapped(head, entries, tail, indent):
        """`head(entries)tail` on one line if it fits 120 columns, else an entry per line."""
        one = f"{indent}{head}({', '.join(entries)}){tail}"
        if len(one) <= 120:
            return [one]
        return [f"{indent}{head}("] + [f"{indent}    {entry}," for entry in entries] + [f"{indent}){tail}"]

    known = f", known_block_size={list(reqd)!r}" if reqd else ""
    lines = [
        f'"""{func.name}: lifted one to one by tools/asm2raw.py; {len(lifted.items)} instructions on {arch}.',
        "",
        "The kernel is one region that the compiler adds nothing to. It reads its argument segment, its LDS and",
        "the registers the hardware loads at launch itself; what the kernel descriptor asks the hardware for is in",
        f"COMPILE_HINTS. Run as a script with FLYDSL_GPU_ARCH={arch}, this writes the compiled code object.",
        '"""',
        "",
        "import sys",
        "",
        "import flydsl.compiler as flyc",
        "import flydsl.expr as fx",
        "",
        f"ARCH = {_source(arch)}",
        f"KERNEL = {_source(func.name)}",
        "COMPILE_HINTS = {",
        *[f"    {_source(key)}: {_source(value)}," for key, value in compile_hints(fields).items()],
        "}",
        "",
        "",
        f"@flyc.kernel(name={_source(func.name)}{known})",
        *wrapped(f"def {name}", [f"{param}: {kind}" for param, kind in params], ":", ""),
        '    """The parameters lay the argument segment out and are read by no code: the kernel loads from it.',
        "",
        "    The code object's metadata gives an argument an offset and a size, and no type this file could use:",
        "    a parameter is typed by its size alone. 8 bytes at a multiple of 8 are an fx.Int64, 4 bytes at a",
        "    multiple of 4 an fx.Int32; an argument of another size or at another offset, a gap between two",
        "    arguments and the rest of the segment are covered by fx.Int32 and fx.Int8 parameters named",
        "    <argument>_<offset> and pad_<offset>.",
        '    """',
        f'    with fx.region("{name}", mode="manual", compiler="none") as r:',
        "        mir = fx.rocdl.mir",
    ]
    for item in lifted.items:
        if item.inst.addr in lifted.labels:
            lines.append(f'        r.label("{lifted.labels[item.inst.addr]}")')
        ops = "".join(f', "{o}"' if isinstance(o, str) else f", {_literal(o)}" for o in item.operands)
        # A branch as the assembly has it: the disassembler prints the number the instruction holds.
        text = item.inst.text if item.target is None else f"{item.inst.text.split()[0]} {_label(item.target)}"
        lines.append(f'        mir("{item.row.name}"{ops})  # {text}')

    runs = [f"[{kind}] * {len(list(group))}" for kind, group in itertools.groupby(kind for _, kind in params)]
    # Without a work-group size in the metadata the launch gives none either: its size is an argument.
    block = f"({', '.join(str(n) for n in reqd)})" if reqd else "(threads, 1, 1)"
    largest = f', value_attrs={{"rocdl.flat_work_group_size": "1,{flat}"}}' if flat and not reqd else ""
    lines += [
        "",
        "",
        "def build() -> bytes:",
        '    """The code object of the kernel, compiled and not run."""',
        "",
        "    @flyc.jit",
        f"    def launch({'' if reqd else 'threads: fx.Int32, '}stream: fx.Stream = fx.Stream(None)):",
        f"        zeros = [kind(0) for kind in {' + '.join(runs) or '[]'}]",
        f"        kernel = {name}(*zeros{largest})",
        f"        kernel.launch(grid=(1, 1, 1), block={block}, stream=stream)",
        "",
        "    launch.compile_hints.update(COMPILE_HINTS)",
        f"    compiled = flyc.compile(launch, {'' if reqd else f'{flat or 64}, '}compile_only=True)",
        "    (code_object,) = compiled.binaries().values()",
        "    return code_object",
        "",
        "",
        'if __name__ == "__main__":',
        # Built before the file is opened: a compile that fails leaves no file.
        "    code_object = build()",
        '    with open(sys.argv[1], "wb") as out:',
        "        out.write(code_object)",
        "",
    ]
    return "\n".join(lines)


def _literal(value: int) -> str:
    return hex(value) if value > 0xFFFF else str(value)


# --------------------------------------------------------------------------------------------------
# Checking


def _failed(what: str, run) -> dict:
    errors = [line for line in run.stderr.splitlines() if "error:" in line]
    return {"failed": what, "detail": (errors or run.stderr.strip().splitlines() or [what])[:5]}


def _checked(lifted: Lifted, built: str, tools: dict, report: str, kept: str) -> dict:
    """The comparison of the code object ``built`` with the kernel, with the region report of its compile.

    A none region is emitted as written, so the report is where a compile says what it would have added and
    whether the kernel ends: no report is a failed check.
    """
    if not os.path.exists(report):
        return {"failed": "no region report", "detail": [f"the compile of {lifted.func.name} wrote no region report"]}
    os.replace(report, kept)
    with open(kept) as fh:
        region = json.load(fh).get("raw")
    if region is None:
        return {"failed": "no region report", "detail": [f'{kept} has no "raw" entry: the kernel is not a none region']}
    return compare(lifted, built, tools, region)


def check(lifted: Lifted, ll_path: str, tools: dict, arch: str, workdir: str, built: str) -> dict:
    """Compile the IR, link it into the code object ``built`` and compare that with the kernel."""
    func = lifted.func
    obj = os.path.join(workdir, func.name + ".o")
    run = subprocess.run(
        # -amdgpu-fly-mir-fixes: the checks FlyDSL compiles a kernel with. The region report (written as
        # <prefix><kernel>.json) does not change the code.
        [tools["llc"], "-mtriple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-amdgpu-fly-machine-op", "-amdgpu-fly-mir-fixes"]
        + ["-amdgpu-fly-region-modes", f"-amdgpu-fly-region-report={os.path.join(workdir, 'region.')}"]
        + ["-O3", "-filetype=obj", ll_path, "-o", obj],
        capture_output=True,
        text=True,
    )
    if run.returncode or any("error:" in line for line in run.stderr.splitlines()):
        return _failed("llc failed", run)
    # llc writes a relocatable object; the loader takes a shared one, which places the descriptor and the code.
    link = subprocess.run([tools["ld.lld"], "-shared", obj, "-o", built], capture_output=True, text=True)
    if link.returncode:
        return _failed("link failed", link)
    report = os.path.join(workdir, f"region.{func.name}.json")
    return _checked(lifted, built, tools, report, os.path.splitext(ll_path)[0] + ".region.json")


def check_py(lifted: Lifted, py_path: str, tools: dict, arch: str, workdir: str, built: str) -> dict:
    """Run the generated FlyDSL kernel, which writes the code object ``built``, and compare that with the kernel."""
    reports = os.path.join(workdir, "reports")
    env = dict(
        os.environ,
        # A compile that finds the kernel in a cache compiles nothing: an empty one for every check.
        FLYDSL_RUNTIME_CACHE_DIR=os.path.join(workdir, "cache"),
        FLYDSL_REGION_REPORT=reports,
        FLYDSL_GPU_ARCH=arch,
        COMPILE_ONLY="1",
    )
    if os.path.exists(built):
        os.remove(built)  # a code object of an earlier run is not this compile's
    run = subprocess.run([sys.executable, py_path, built], env=env, capture_output=True, text=True)
    if run.returncode or not os.path.exists(built) or not os.path.getsize(built):
        # Any way the compile ends without a code object, a refusal of LLVM that ends the process included, is
        # a failed check. What was refused is an error line (the end of a traceback, an error of LLVM); behind
        # an error of LLVM comes a stack dump, so the last lines alone would not say it.
        if os.path.exists(built):
            os.remove(built)  # what a failed run left is no code object
        lines = run.stderr.strip().splitlines()
        errors = [line for line in lines if "error:" in line.lower()]
        detail = (errors or lines)[-5:] or [f"{py_path} wrote no code object"]
        return {"failed": "the FlyDSL kernel did not compile", "detail": [f"exit status {run.returncode}"] + detail}
    written = [name for name in (os.listdir(reports) if os.path.isdir(reports) else []) if name.endswith(".json")]
    report = os.path.join(reports, written[0]) if len(written) == 1 else os.path.join(reports, "<kernel>.json")
    return _checked(lifted, built, tools, report, os.path.splitext(py_path)[0] + ".region.json")


ABSENT = "<absent>"
COUNT_KEYS = (".vgpr_count", ".sgpr_count", ".agpr_count")
ENTRY = "kernel_code_entry_byte_offset"

# The fields of the descriptor, besides its enable bits, that say what the hardware sets up at launch.
# kernarg_size is not one of them: it is the size of the layout, which the parameters give.
LAUNCH_FIELDS = (
    "user_sgpr_count",
    "private_segment_fixed_size",
    "group_segment_fixed_size",
    "accum_offset",
    "granulated_workitem_vgpr_count",
    "granulated_wavefront_sgpr_count",
    "float_round_mode_32",
    "float_round_mode_16_64",
    "float_denorm_mode_32",
    "float_denorm_mode_16_64",
    ENTRY,
)

# Keys every compile writes into the note of a kernel (the last one: every compile of FlyDSL); a note written
# by hand has none of them.
WRITTEN_BY_LLVM = (".sgpr_spill_count", ".vgpr_spill_count", ".uses_dynamic_stack", ".uniform_work_group_size")
# What the note says of an argument that a parameter typed by its size cannot say.
NOT_IN_A_SIZE = ("value_kind", "address_space", "actual_access", "value_type", "is_const", "type_name")


def always_differs(key: str, theirs, ours) -> bool:
    """Whether a difference of the note is one every rebuilt kernel has, whatever the kernel."""
    if key in WRITTEN_BY_LLVM:
        return theirs is ABSENT
    if key == "amdhsa.version":
        return True  # LLVM writes the version of the note it writes
    if key == "amdhsa.target":
        # Hand-written targets leave the fourth field empty; LLVM writes "unknown".
        return theirs is ABSENT or (isinstance(theirs, str) and theirs.replace("--", "-unknown-") == ours)
    arg = re.fullmatch(r"\.args\[\d+\](?:\.(\w+))?", key)
    if not arg:
        return False
    if arg.group(1) is None:
        # The rest of the segment, which the note of the original leaves undescribed.
        return theirs is ABSENT and isinstance(ours, dict) and str(ours.get(".name", "pad_")).startswith("pad_")
    if arg.group(1) == "name":
        # A FlyDSL kernel names no argument; of two arguments of one name, the second has its offset behind it.
        return ours is ABSENT or (
            isinstance(theirs, str) and isinstance(ours, str) and bool(re.fullmatch(re.escape(theirs) + r"_\d+", ours))
        )
    return arg.group(1) in NOT_IN_A_SIZE


def _same(a, b) -> bool:
    """Equal with the same types all the way down (false is not 0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _keys(theirs: dict, ours: dict, prefix=""):
    """[(key, original, rebuilt)] of every key of either map whose values differ; ABSENT on the side without it."""
    out = []
    for key in list(theirs) + [k for k in ours if k not in theirs]:
        a, b = theirs.get(key, ABSENT), ours.get(key, ABSENT)
        if not _same(a, b):
            out.append((prefix + key, a, b))
    return out


def compare_note(func: Function, mine: Function):
    """(differences of the note but its register counts, differences of its register counts)."""
    theirs, ours = dict(func.metadata or {}), dict(mine.metadata or {})
    counts = _keys(
        {k: theirs.pop(k) for k in COUNT_KEYS if k in theirs}, {k: ours.pop(k) for k in COUNT_KEYS if k in ours}
    )
    args_a, args_b = theirs.pop(".args", ABSENT), ours.pop(".args", ABSENT)
    diffs = _keys(theirs, ours)
    if isinstance(args_a, list) and isinstance(args_b, list):
        for i in range(max(len(args_a), len(args_b))):
            a = args_a[i] if i < len(args_a) else ABSENT
            b = args_b[i] if i < len(args_b) else ABSENT
            if isinstance(a, dict) and isinstance(b, dict):
                diffs += _keys(a, b, f".args[{i}]")
            elif not _same(a, b):
                diffs.append((f".args[{i}]", a, b))
    elif not _same(args_a, args_b):
        diffs.append((".args", args_a, args_b))
    diffs += _keys(func.note, mine.note)
    return diffs, counts


def but_unused_bits(lifted: Lifted, ours: bytes):
    """(the code of the kernel as it is compared with ``ours``, how many words of it were not taken as they are).

    A word of an instruction of UNUSED_BITS that differs from the word of ``ours`` at its place in those bits
    only is taken as ``ours`` has it, and counted. Every other word is the original's, one of such an
    instruction that differs in another bit too included: its bytes are counted as bytes that differ.
    """
    func = lifted.func
    theirs, count = bytearray(func.code), 0
    for item in lifted.items:
        mask = unused_bits(item.inst.encoding, item.inst.size)
        for at in range(0, item.inst.size, 4):
            lo = item.inst.addr - func.addr + at
            if only_unused_differ(func.code[lo : lo + 4], ours[lo : lo + 4], mask[at : at + 4]):
                theirs[lo : lo + 4] = ours[lo : lo + 4]
                count += 1
    return bytes(theirs), count


def compare(lifted: Lifted, obj: str, tools: dict, region=None) -> dict:
    """Compare the kernel in the code object ``obj`` with the original: instructions, descriptor, note.

    ``region``: the region report of the compile that built ``obj``, where there is one.
    """
    func = lifted.func
    with open(obj, "rb") as fh:
        built = Elf(fh.read())
    mine = next((f for f in functions(built) if f.name == func.name), None)
    if mine is None:
        return {"failed": "kernel missing", "detail": [f"{func.name} is not in {obj}"]}
    # Counted on their own: what the disassembler finds in the rebuilt kernel, whatever its bytes are.
    bounds = objdump_bounds(tools["llvm-objdump"], obj)
    rebuilt = [bounds[a][1] for a in sorted(bounds) if mine.addr <= a < mine.addr + mine.size]
    # The original as it is compared: without the words that differ in bits LLVM's encoding does not use.
    theirs, unused = but_unused_bits(lifted, mine.code)
    result = {
        "bytes": (mine.code == theirs, len(func.code), len(mine.code)),
        "code": (theirs, mine.code),
        "unused": unused,
        "count": (len(lifted.items), len(rebuilt)),
        "descriptor": [],
        "launch": [],
        "notes": [],
    }
    if region is not None:
        result["region"] = region
    if func.descriptor or mine.descriptor:
        theirs = descriptor_fields(func.descriptor) if func.descriptor else {}
        ours = descriptor_fields(mine.descriptor) if mine.descriptor else {}
        # Where the descriptor enters the kernel: from the kernel symbol, rounded down to 256 bytes (the
        # offset itself depends on where the two are placed).
        ends = [entry_point(f) for f in (func, mine)]
        for side, point, f in zip((theirs, ours), ends, (func, mine)):
            if point:
                side[ENTRY] = point[1] - f.addr
        raw = [point[0] - f.addr if point else None for point, f in zip(ends, (func, mine))]
        if raw[0] != raw[1]:
            result["notes"].append(
                f"{ENTRY}: the original enters at the symbol + {raw[0]}, the rebuilt at the symbol + {raw[1]} "
                "(compared rounded down to 256 bytes)"
            )
        result["descriptor"] = _keys(theirs, ours)
        result["launch"] = [k for k, _, _ in result["descriptor"] if k.startswith("enable_") or k in LAUNCH_FIELDS]
    note, result["counts"] = compare_note(func, mine)
    result["note"] = [diff for diff in note if not always_differs(*diff)]
    result["always"] = len(note) - len(result["note"])
    if not result["bytes"][0]:
        # Which instructions are not the kernel's: the text of both, a branch without its target.
        def plain(text):
            return text.split()[0] if re.match(r"s_c?branch", text) else text

        text = [plain(t) for t in rebuilt]
        orig = [plain(item.inst.text) for item in lifted.items]
        added, removed = [], []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, orig, text, autojunk=False).get_opcodes():
            if tag != "equal":
                removed += orig[i1:i2]
                added += text[j1:j2]
        result["added"], result["removed"] = added, removed
    return result


def status(result: dict) -> str:
    """The verdict of a comparison: "same" only if nothing differs, else every part and how it compared."""
    if "failed" in result:
        return result["failed"]
    unused = f" but for unused bits ({result['unused']} words)" if result.get("unused") else ""
    parts = [
        "bytes " + ("same" + unused if result["bytes"][0] else "differ"),
        "descriptor " + (f"differs ({len(result['descriptor'])})" if result["descriptor"] else "same"),
        "note " + (f"differs ({len(result['note'])})" if result["note"] else "same"),
        "note counts " + (f"differ ({len(result['counts'])})" if result["counts"] else "same"),
    ]
    return "same" if all(p.endswith("same") for p in parts) else "; ".join(parts)


def _not_identical(result) -> list:
    """Why the rebuilt kernel is not the kernel instruction for instruction; [] if it is."""
    why = []
    theirs, ours = result["code"]
    if theirs != ours:
        differ = sum(a != b for a, b in zip(theirs, ours)) + abs(len(theirs) - len(ours))
        why.append(f"{differ} bytes of {len(theirs)}")
    lifted, rebuilt = result["count"]
    if lifted != rebuilt:
        why.append(f"{rebuilt} instructions for {lifted}")
    if any(finding.get("kind") == "tail" for finding in (result.get("region") or {}).get("findings", [])):
        why.append("a tail finding: the kernel does not end the program")
    return why


def identical(result) -> bool:
    """The criterion: the kernel was compiled and is the original instruction for instruction."""
    return bool(result) and "failed" not in result and not _not_identical(result)


def identity(result):
    """The line `instruction identity: ...` of a comparison; None where no code was compared."""
    if not result or "failed" in result:
        return None
    why = _not_identical(result)
    # Beside either verdict: the words that are not among the bytes that differ (but_unused_bits()).
    unused = [f"{result['unused']} words differ only in unused bits"] if result.get("unused") else []
    if why:
        return f"instruction identity: DIFFERENT ({'; '.join(why + unused)})"
    return "instruction identity: same" + (f" ({unused[0]})" if unused else "")


def launch_state(result) -> str:
    """The line `launch state: ...` of a comparison: the fields that set up the launch and differ."""
    return "launch state: " + (f"DIFFERENT ({', '.join(result['launch'])})" if result["launch"] else "same")


def passed(result) -> bool:
    """Whether a comparison lets the run exit with 0."""
    return identical(result) and not (LAUNCH_STATE_DECIDES_EXIT and result["launch"])


# The kinds of findings in the order the report counts them; a kind that is not here is counted behind them.
FINDING_KINDS = ("nop", "wait", "vccz", "dcache", "mode")


def region_lines(region: dict) -> list:
    """What the region report says of the none region: findings by kind, launch registers, undefined reads."""
    counts = {}
    for finding in region.get("findings", []):
        kind = finding.get("kind", "?")
        counts[kind] = counts.get(kind, 0) + 1
    kinds = [k for k in FINDING_KINDS if k in counts] + sorted(k for k in counts if k not in FINDING_KINDS)
    total = sum(counts.values())
    return [
        f"findings: {total}" + (f" ({', '.join(f'{k} {counts[k]}' for k in kinds)})" if total else ""),
        f"launch registers: {' '.join(region.get('launch_registers', [])) or '-'}",
        f"undefined reads: {' '.join(region.get('undefined_reads', [])) or '-'}",
    ]


def _show(value) -> str:
    return value if value is ABSENT else repr(value)


# --------------------------------------------------------------------------------------------------


def find_tools(llvm: str, lld: str = None) -> dict:
    root = llvm or os.environ.get("MLIR_PATH") or os.environ.get("REF_LLVM") or ""
    tools = {}
    for tool in ("llvm-objdump", "llvm-mc", "llc", "ld.lld"):
        path = os.path.join(root, "bin", tool) if root else tool
        tools[tool] = path if os.path.exists(path) else tool
    if lld:
        tools["ld.lld"] = lld
    return tools


def make_list(tools: dict, arch: str, path: str) -> None:
    """Have LLVM write the list of the instructions a none region can hold on ``arch``."""
    ir = "define void @f() {\n  ret void\n}\n"
    subprocess.run(
        [tools["llc"], "-mtriple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-amdgpu-fly-machine-op"]
        + [f"-amdgpu-fly-machine-op-list={path}", "-filetype=null"],
        input=ir,
        capture_output=True,
        text=True,
        check=True,
    )
    if not os.path.exists(path):
        raise RuntimeError("llc wrote no instruction list: it is not built with the fly.mir.raw LLVM extension")


def report_text(lifted: Lifted, result) -> str:
    func = lifted.func
    lines = [f"{func.name}: {len(lifted.items)} instructions, {func.size} bytes at {func.addr:#x}"]
    if identity(result):
        lines += [identity(result), launch_state(result)]
    lines += [f"note: {n}" for n in lifted.notes]
    lines += [f"warning: {w}" for w in lifted.warnings]
    lines += [f"NOT LIFTED: {p}" for p in lifted.problems]
    if result:
        # One line per difference, `part: field: original -> rebuilt`.
        lines.append(f"check: {status(result)}")
        for key in ("detail", "added", "removed"):
            for entry in result.get(key, [])[:40]:
                lines.append(f"  {key}: {entry}")
        if "bytes" in result and not result["bytes"][0]:
            lines.append(f"  bytes: {result['bytes'][1]} in the code object, {result['bytes'][2]} compiled")
        if "bytes" in result:
            lines.append("other fields (reference):")
        for field, theirs, ours in result.get("descriptor", []):
            where = " (entry - symbol, rounded down to 256)" if field == ENTRY else ""
            lines.append(f"  descriptor: {field}{where}: {_show(theirs)} -> {_show(ours)}")
        for part, key in (("note", "note"), ("note counts", "counts")):
            for field, theirs, ours in result.get(key, []):
                lines.append(f"  {part}: {field}: {_show(theirs)} -> {_show(ours)}")
        if result.get("always"):
            lines.append(f"  note: left out: {result['always']} differences that every rebuilt kernel has")
        if "counts" in result and not result["counts"]:
            lines.append("  note counts: equal")
        lines += [f"  note: {n}" for n in result.get("notes", [])]
        if "region" in result:
            lines += region_lines(result["region"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("code_object", help="a code object (.co, .hsaco)")
    ap.add_argument("--out", required=True, help="directory for the generated files")
    ap.add_argument("--arch", help="the target (default: read from the code object's ELF flags)")
    ap.add_argument("--func", help="the kernel to lift (default: every kernel of the code object)")
    ap.add_argument("--llvm", help="LLVM install with the fly.mir.raw extension (default: $MLIR_PATH, $REF_LLVM)")
    ap.add_argument("--lld", help="the linker for --check (default: bin/ld.lld of --llvm, else ld.lld on PATH)")
    ap.add_argument(
        "--oplist", help="the list LLVM writes with -amdgpu-fly-machine-op-list (default: written to --out)"
    )
    # Hidden, and defined so that argparse's prefix matching cannot read --list (or --lis) as another option.
    ap.add_argument("--list", help=argparse.SUPPRESS)
    ap.add_argument("--emit", default="ll,py", help="what to write: ll, py (default: both)")
    ap.add_argument(
        "--check",
        action="store_true",
        help="compile the kernel and compare it with the original: the IR, or with --emit py the FlyDSL kernel",
    )
    ap.add_argument("--built", help="directory for the code object --check builds, <kernel>.hsaco (default: --out)")
    ap.add_argument("--compare", metavar="BUILT", help="compare the kernel --func with the one in this code object")
    ap.add_argument("--ranges", action="store_true", help="list the loop ranges of the kernel --func")
    ap.add_argument("--split", metavar="A:B[,C:D...]", help="write the kernel --func cut at these ranges (--emit py)")
    ap.add_argument("--lift", metavar="range1[,range2...]", help="with --split: lift these ranges into check regions")
    ap.add_argument(
        "--hazards",
        choices=("warn", "error", "fix"),
        help="with --lift: the hazards= of the lifted regions (default: warn): a wait or nop the region needs and "
        "does not hold is a warning (warn), a compile error (error), or added by the compiler (fix)",
    )
    args = ap.parse_args(argv)
    if args.list is not None:
        ap.error("--list is spelled --oplist. fix: write --oplist FILE")

    emit = set(args.emit.split(","))
    if not emit or emit - {"ll", "py"}:
        ap.error(f"--emit takes ll, py or both, got {args.emit!r}")
    # Said before a kernel is read: also of a kernel that is not lifted.
    if args.lift is not None and args.split is None:
        ap.error("--lift names ranges of a split: give --split")
    if args.hazards and args.lift is None:
        ap.error("--hazards is the hazards= of the lifted ranges: give --lift")
    if args.ranges or args.split is not None:
        import asm2raw_split  # beside this file: the kernel cut into several regions

        given = asm2raw_split.read_flags(ap, args)
    tools = find_tools(args.llvm, args.lld)
    # The IR route links with ld.lld: a missing one is said before anything is compiled, not as the error of a run.
    if args.check and not args.compare and "ll" in emit and not shutil.which(tools["ld.lld"]):
        if args.lld:
            ap.error(f"--check: the linker {args.lld} given with --lld is not found")
        root = args.llvm or os.environ.get("MLIR_PATH") or os.environ.get("REF_LLVM")
        where = f"not in {os.path.join(root, 'bin')} and not on PATH" if root else "not on PATH"
        ap.error(f"--check of the IR links with ld.lld, which is {where}: --lld names one")
    try:
        with open(args.code_object, "rb") as fh:
            elf = Elf(fh.read())
    except (OSError, ValueError) as err:
        why = err.strerror if isinstance(err, OSError) else err
        sys.stdout.write(f"{args.code_object}: NOT LIFTED: {why}\n")
        return 1
    try:
        args.arch = elf.target(args.arch)  # every use below is of the resolved one
    except ValueError as err:
        ap.error(str(err))
    funcs = [f for f in functions(elf) if args.func in (None, f.name)]
    if not funcs:
        ap.error(f"no function {args.func!r} in {args.code_object}")
    os.makedirs(args.out, exist_ok=True)
    built_dir = args.built or args.out
    os.makedirs(built_dir, exist_ok=True)
    list_path = args.oplist or os.path.join(args.out, f"machine-op-list-{args.arch}.tsv")
    if not os.path.exists(list_path):
        make_list(tools, args.arch, list_path)
    table = read_list(list_path)

    relocations = elf.relocations(elf.section(".text"))
    bounds = objdump_bounds(tools["llvm-objdump"], args.code_object, args.arch)
    failed = 0
    for func in funcs:
        base = os.path.join(args.out, func.name)
        if func.descriptor is None:
            text = f"{func.name}: not a kernel (a function symbol without a kernel descriptor): not lifted\n"
        else:
            try:
                if relocations:
                    raise ValueError(
                        f"the code object has {relocations} relocations against .text (a relocatable object, "
                        "not a linked one): its code is not final"
                    )
                lifted = lift(func, decode(tools["llvm-mc"], args.arch, func, bounds), table)
            except ValueError as err:
                lifted = Lifted(func)
                lifted.problems.append(str(err))
            if (args.ranges or args.split is not None) and not lifted.problems:
                return asm2raw_split.run(args, lifted, tools, built_dir, given)
            result = None
            if not lifted.problems:
                if "py" in emit and not args.compare:
                    with open(base + ".py", "w") as fh:
                        fh.write(write_py(lifted, args.arch))
                if "ll" in emit and not args.compare:
                    with open(base + ".ll", "w") as fh:
                        fh.write(write_ll(lifted, args.arch))
                if args.compare:
                    result = compare(lifted, args.compare, tools)
                elif args.check:
                    with tempfile.TemporaryDirectory(dir=args.out) as workdir:
                        built = os.path.join(built_dir, func.name + ".hsaco")
                        # One route is compiled: the IR where it is written, else the FlyDSL kernel.
                        route, suffix = (check, ".ll") if "ll" in emit else (check_py, ".py")
                        result = route(lifted, base + suffix, tools, args.arch, workdir, built)
            text = report_text(lifted, result)
            failed += bool(lifted.problems) or bool(result and not passed(result))
        with open(base + ".report.txt", "w") as fh:
            fh.write(text)
        sys.stdout.write(text)
    # A function that is no kernel is neither a success nor a failure, unless it is all that was asked for.
    return 1 if failed or all(f.descriptor is None for f in funcs) else 0


if __name__ == "__main__":
    sys.exit(main())
