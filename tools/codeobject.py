# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""What the lifters (asm2region.py, asm2raw.py) read from a code object (.co / .hsaco).

The ELF sections and symbols, the functions of the code section with their bounds, the fields of a kernel
descriptor, the AMDGPU metadata note, and the text `llvm-objdump -d` gives with the bounds of its
instructions. Nothing here says what an instruction means.
"""

import os
import re
import struct
import subprocess
from collections import namedtuple

# --------------------------------------------------------------------------------------------------
# The ELF file

# EF_AMDGPU_MACH, the low byte of the ELF flags (e_flags) -> the processor it names, as -mcpu= takes it: the
# AMDGCN values of llvm/include/llvm/BinaryFormat/ELF.h.
AMDGPU_MACH = {
    0x20: "gfx600",
    0x21: "gfx601",
    0x22: "gfx700",
    0x23: "gfx701",
    0x24: "gfx702",
    0x25: "gfx703",
    0x26: "gfx704",
    0x28: "gfx801",
    0x29: "gfx802",
    0x2A: "gfx803",
    0x2B: "gfx810",
    0x2C: "gfx900",
    0x2D: "gfx902",
    0x2E: "gfx904",
    0x2F: "gfx906",
    0x30: "gfx908",
    0x31: "gfx909",
    0x32: "gfx90c",
    0x33: "gfx1010",
    0x34: "gfx1011",
    0x35: "gfx1012",
    0x36: "gfx1030",
    0x37: "gfx1031",
    0x38: "gfx1032",
    0x39: "gfx1033",
    0x3A: "gfx602",
    0x3B: "gfx705",
    0x3C: "gfx805",
    0x3D: "gfx1035",
    0x3E: "gfx1034",
    0x3F: "gfx90a",
    0x41: "gfx1100",
    0x42: "gfx1013",
    0x43: "gfx1150",
    0x44: "gfx1103",
    0x45: "gfx1036",
    0x46: "gfx1101",
    0x47: "gfx1102",
    0x48: "gfx1200",
    0x49: "gfx1250",
    0x4A: "gfx1151",
    0x4C: "gfx942",
    0x4E: "gfx1201",
    0x4F: "gfx950",
    0x51: "gfx9-generic",
    0x52: "gfx10-1-generic",
    0x53: "gfx10-3-generic",
    0x54: "gfx11-generic",
    0x55: "gfx1152",
    0x57: "gfx1154",
    0x58: "gfx1153",
    0x59: "gfx12-generic",
    0x5A: "gfx1251",
    0x5B: "gfx12-5-generic",
    0x5C: "gfx1172",
    0x5D: "gfx1170",
    0x5E: "gfx1171",
    0x5F: "gfx9-4-generic",
    0x62: "gfx11-7-generic",
    0x63: "gfx13-generic",
    0xEB: "gfx1250-strict",
}


class Elf:
    """The sections and symbols of an AMDGPU code object, a 64-bit little-endian ELF file."""

    Section = namedtuple("Section", "name type addr offset size link info entsize")
    Symbol = namedtuple("Symbol", "name value size type shndx")

    def __init__(self, data: bytes):
        not_elf = "not a 64-bit little-endian ELF file"
        if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
            bundle = data.startswith(b"__CLANG_OFFLOAD_BUNDLE__")
            why = " (a clang offload bundle: the code objects in it are not unpacked)" if bundle else ""
            raise ValueError(not_elf + why)
        self.data = data
        self.type, machine = struct.unpack_from("<HH", data, 0x10)
        if machine != 224:  # EM_AMDGPU
            raise ValueError(f"not an AMDGPU code object (e_machine {machine})")
        (shoff,) = struct.unpack_from("<Q", data, 0x28)
        (self.flags,) = struct.unpack_from("<I", data, 0x30)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
        if shoff + shnum * shentsize > len(data):  # cut short: the section table is not all there
            raise ValueError(not_elf)
        raw = []
        for i in range(shnum):
            name, type_, _flags, addr, offset, size, link, info, _align, entsize = struct.unpack_from(
                "<IIQQQQIIQQ", data, shoff + i * shentsize
            )
            raw.append((name, type_, addr, offset, size, link, info, entsize))
        names = raw[shstrndx]
        self.sections = [Elf.Section(self._string(names[3], name), *rest) for name, *rest in raw]
        self.symbols = []
        tables = [s for s in self.sections if s.type == 2] or [s for s in self.sections if s.type == 11]
        for table in tables:
            strings = self.sections[table.link]
            for i in range(table.size // 24):
                name, info, _other, shndx, value, size = struct.unpack_from("<IBBHQQ", data, table.offset + i * 24)
                self.symbols.append(Elf.Symbol(self._string(strings.offset, name), value, size, info & 15, shndx))

    def _string(self, table_offset: int, index: int) -> str:
        end = self.data.index(b"\0", table_offset + index)
        return self.data[table_offset + index : end].decode()

    def section(self, name: str):
        return next((s for s in self.sections if s.name == name), None)

    def arch(self):
        """The processor the ELF flags name (EF_AMDGPU_MACH), as -mcpu= takes it; None if they name none."""
        return AMDGPU_MACH.get(self.flags & 0xFF)

    def target(self, arch: str = None) -> str:
        """The processor to lift for: ``arch`` (the --arch of a lifter) if given, else the one the ELF flags name.

        ValueError if neither names one, or if both do and differ.
        """
        named, mach = self.arch(), self.flags & 0xFF
        if arch is None and named is None:
            raise ValueError(
                f"the code object's ELF flags name no architecture (EF_AMDGPU_MACH {mach:#04x}): --arch names one"
            )
        if arch is not None and named is not None and arch != named:
            raise ValueError(
                f"--arch {arch} was given and the code object's ELF flags name {named} (EF_AMDGPU_MACH {mach:#04x})"
            )
        return arch or named

    def read(self, section, addr: int, size: int) -> bytes:
        start = section.offset + (addr - section.addr)
        return self.data[start : start + size]

    def relocations(self, section) -> int:
        """How many relocation entries apply to ``section``: that many places of it are not final.

        A relocatable object names the section its entries apply to; a linked one gives addresses.
        """
        index, count = self.sections.index(section), 0
        for table in self.sections:
            size = {4: 24, 9: 16}.get(table.type)  # SHT_RELA, SHT_REL
            if size is None:
                continue
            if self.type == 1:  # ET_REL
                count += table.size // size if table.info == index else 0
                continue
            for i in range(table.size // size):
                (offset,) = struct.unpack_from("<Q", self.data, table.offset + i * size)
                count += section.addr <= offset < section.addr + section.size
        return count

    def metadata(self) -> dict:
        """The AMDGPU metadata of the code object (the NT_AMDGPU_METADATA note); {} if it has none."""
        for section in self.sections:
            pos, end = section.offset, section.offset + section.size
            while section.type == 7 and pos + 12 <= end:
                namesz, descsz, type_ = struct.unpack_from("<III", self.data, pos)
                name = self.data[pos + 12 : pos + 12 + namesz].rstrip(b"\0")
                desc = pos + 12 + (namesz + 3) // 4 * 4
                if type_ == 32 and name == b"AMDGPU":
                    return _msgpack(self.data[desc : desc + descsz], 0)[0]
                pos = desc + (descsz + 3) // 4 * 4
        return {}


def _msgpack(data: bytes, pos: int):
    """(value, position behind it) of the MessagePack value at ``pos``: what the metadata note is written in."""
    tag = data[pos]
    pos += 1

    def number(fmt):
        return struct.unpack_from(fmt, data, pos)[0], pos + struct.calcsize(fmt)

    def items(count, pos, pairs):
        out = []
        for _ in range(count * (2 if pairs else 1)):
            value, pos = _msgpack(data, pos)
            out.append(value)
        return (dict(zip(out[::2], out[1::2])) if pairs else out), pos

    if tag < 0x80:
        return tag, pos
    if tag >= 0xE0:
        return tag - 0x100, pos
    if tag < 0x90:
        return items(tag & 15, pos, True)
    if tag < 0xA0:
        return items(tag & 15, pos, False)
    if tag < 0xC0:
        return data[pos : pos + (tag & 31)].decode(), pos + (tag & 31)
    if tag in (0xC0, 0xC2, 0xC3):
        return {0xC0: None, 0xC2: False, 0xC3: True}[tag], pos
    if tag in (0xCA, 0xCB):
        return number(">f" if tag == 0xCA else ">d")
    if 0xCC <= tag <= 0xD3:
        return number(">" + "BHIQbhiq"[tag - 0xCC])
    if tag in (0xC4, 0xC5, 0xC6, 0xD9, 0xDA, 0xDB):
        size, pos = number(">" + "BHI"[(tag - 0xC4) % 3 if tag < 0xD9 else tag - 0xD9])
        raw = data[pos : pos + size]
        return (raw if tag < 0xD9 else raw.decode()), pos + size
    if tag in (0xDC, 0xDD, 0xDE, 0xDF):
        count, pos = number(">H" if tag in (0xDC, 0xDE) else ">I")
        return items(count, pos, tag >= 0xDE)
    raise ValueError(f"metadata note: MessagePack type {tag:#x} is not read")


# --------------------------------------------------------------------------------------------------
# The functions

Function = namedtuple("Function", "name addr size code descriptor metadata kd_addr note")
# metadata: the kernel's entry of amdhsa.kernels; note: the other top-level keys of the metadata note.


def functions(elf: Elf):
    """The functions of the code section: name, address, bytes, and the kernel descriptor if it is a kernel.

    A code object of the assembler gives its functions no size: a function goes on to the next one or to
    the end of the section.
    """
    text = elf.section(".text")
    if text is None:
        raise ValueError("the code object has no .text section")
    index = elf.sections.index(text)
    funcs = sorted({(s.value, s.name, s.size) for s in elf.symbols if s.type == 2 and s.shndx == index})
    objects = {s.name: s for s in elf.symbols if s.type == 1}
    note = elf.metadata()
    kernels = {k.get(".symbol"): k for k in note.get("amdhsa.kernels", [])}
    top = {key: value for key, value in note.items() if key != "amdhsa.kernels"}
    out = []
    for i, (addr, name, size) in enumerate(funcs):
        end = funcs[i + 1][0] if i + 1 < len(funcs) else text.addr + text.size
        if size:
            end = min(end, addr + size)
        descriptor, kd_addr = None, None
        kd = objects.get(name + ".kd")
        if kd is not None and kd.size == 64:
            descriptor, kd_addr = elf.read(elf.sections[kd.shndx], kd.value, 64), kd.value
        code = elf.read(text, addr, end - addr)
        out.append(Function(name, addr, end - addr, code, descriptor, kernels.get(name + ".kd"), kd_addr, top))
    return out


# --------------------------------------------------------------------------------------------------
# The kernel descriptor


def _bits(value, lo, width):
    return (value >> lo) & ((1 << width) - 1)


# Every field of a GFX9 kernel descriptor (compute_pgm_rsrc3 of GFX90A and later): (byte offset, size, kind),
# kind "u32" / "i64" / "bytes" or the bit fields of the word, (name, lowest bit, width), covering every bit.
DESCRIPTOR = (
    ("group_segment_fixed_size", 0, 4, "u32"),
    ("private_segment_fixed_size", 4, 4, "u32"),
    ("kernarg_size", 8, 4, "u32"),
    ("reserved0", 12, 4, "bytes"),
    ("kernel_code_entry_byte_offset", 16, 8, "i64"),
    ("reserved1", 24, 20, "bytes"),
    (
        "compute_pgm_rsrc3",
        44,
        4,
        (("accum_offset", 0, 6), ("rsrc3_reserved_6", 6, 10), ("tg_split", 16, 1), ("rsrc3_reserved_17", 17, 15)),
    ),
    (
        "compute_pgm_rsrc1",
        48,
        4,
        (
            ("granulated_workitem_vgpr_count", 0, 6),
            ("granulated_wavefront_sgpr_count", 6, 4),
            ("priority", 10, 2),
            ("float_round_mode_32", 12, 2),
            ("float_round_mode_16_64", 14, 2),
            ("float_denorm_mode_32", 16, 2),
            ("float_denorm_mode_16_64", 18, 2),
            ("priv", 20, 1),
            ("enable_dx10_clamp", 21, 1),
            ("debug_mode", 22, 1),
            ("enable_ieee_mode", 23, 1),
            ("bulky", 24, 1),
            ("cdbg_user", 25, 1),
            ("fp16_ovfl", 26, 1),
            ("rsrc1_reserved_27", 27, 5),
        ),
    ),
    (
        "compute_pgm_rsrc2",
        52,
        4,
        (
            ("enable_private_segment", 0, 1),
            ("user_sgpr_count", 1, 5),
            ("enable_trap_handler", 6, 1),
            ("enable_sgpr_workgroup_id_x", 7, 1),
            ("enable_sgpr_workgroup_id_y", 8, 1),
            ("enable_sgpr_workgroup_id_z", 9, 1),
            ("enable_sgpr_workgroup_info", 10, 1),
            ("enable_vgpr_workitem_id", 11, 2),
            ("enable_exception_address_watch", 13, 1),
            ("enable_exception_memory", 14, 1),
            ("granulated_lds_size", 15, 9),
            ("exceptions", 24, 7),
            ("rsrc2_reserved_31", 31, 1),
        ),
    ),
    (
        "kernel_code_properties",
        56,
        2,
        (
            ("enable_sgpr_private_segment_buffer", 0, 1),
            ("enable_sgpr_dispatch_ptr", 1, 1),
            ("enable_sgpr_queue_ptr", 2, 1),
            ("enable_sgpr_kernarg_segment_ptr", 3, 1),
            ("enable_sgpr_dispatch_id", 4, 1),
            ("enable_sgpr_flat_scratch_init", 5, 1),
            ("enable_sgpr_private_segment_size", 6, 1),
            ("properties_reserved_7", 7, 3),
            ("enable_wavesize32", 10, 1),
            ("uses_dynamic_stack", 11, 1),
            ("properties_reserved_12", 12, 4),
        ),
    ),
    ("kernarg_preload", 58, 2, (("kernarg_preload_length", 0, 7), ("kernarg_preload_offset", 7, 9))),
    ("reserved3", 60, 4, "bytes"),
)
assert sum(size for _, _, size, _ in DESCRIPTOR) == 64
assert all(isinstance(kind, str) or sum(width for _, _, width in kind) == 8 * size for _, _, size, kind in DESCRIPTOR)


def descriptor_fields(kd: bytes) -> dict:
    """Every field of a 64-byte kernel descriptor, in the order of its bytes; reserved bytes in hexadecimal."""
    out = {}
    for name, offset, size, kind in DESCRIPTOR:
        if kind == "bytes":
            out[name] = kd[offset : offset + size].hex()
        elif kind == "i64":
            (out[name],) = struct.unpack_from("<q", kd, offset)
        else:
            (word,) = struct.unpack_from("<I" if size == 4 else "<H", kd, offset)
            if kind == "u32":
                out[name] = word
            else:
                out.update((field, _bits(word, lo, width)) for field, lo, width in kind)
    return out


def entry_point(func: Function):
    """(the address the descriptor enters the kernel at, that address rounded down to 256 bytes) or None."""
    if func.descriptor is None:
        return None
    entry = func.kd_addr + descriptor_fields(func.descriptor)["kernel_code_entry_byte_offset"]
    return entry, entry & ~255


# --------------------------------------------------------------------------------------------------
# The disassembly

# A line of `llvm-objdump -d`: the instruction, its address, its words, the symbol of a branch target; and
# the line that heads a function.
OBJDUMP_LINE = re.compile(r"^\s*(\S.*?)\s*//\s*([0-9A-Fa-f]+):\s*((?:[0-9A-Fa-f]{8}\s*)+)(?:<([^>]+)>)?\s*$")
OBJDUMP_SYMBOL = re.compile(r"^([0-9a-fA-F]+) <([^>]+)>:\s*$")


def is_code_object(path: str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(4) == b"\x7fELF"


def lifter_arch(path: str, arch: str = None) -> str:
    """The processor a lifter works for on its input ``path``: for a code object, Elf.target(arch); for a listing
    (or "-", standard input), ``arch`` if given, else gfx942."""
    if path != "-" and is_code_object(path):
        with open(path, "rb") as fh:
            return Elf(fh.read()).target(arch)
    return arch or "gfx942"


def disassemble(path: str, objdump: str = None, arch: str = None) -> str:
    """The text `llvm-objdump -d` gives for the code object; ``objdump``: the tool, else $REF_LLVM's, else PATH's;
    ``arch``: the processor (default: the one the ELF flags name)."""
    tool = objdump or os.path.join(os.environ.get("REF_LLVM", ""), "bin", "llvm-objdump")
    if not os.path.isfile(tool):
        tool = "llvm-objdump"
    target = ["--triple=amdgcn-amd-amdhsa", f"--mcpu={arch}"] if arch else []
    return subprocess.run([tool, "-d", path, *target], capture_output=True, text=True, check=True).stdout


def instruction_bounds(text: str) -> dict:
    """Address -> (size, text) of every instruction of an `llvm-objdump -d` text."""
    bounds = {}
    for line in text.splitlines():
        m = OBJDUMP_LINE.match(line)
        if m:
            bounds[int(m.group(2), 16)] = (4 * len(m.group(3).split()), m.group(1))
    return bounds
