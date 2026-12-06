# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2raw.py: a whole kernel of a code object lifted into one raw region, as IR and as a FlyDSL kernel.

Two groups. The first is plain Python and needs nothing but the tool and the code object reader beside it:
the ELF and note reader on a code object built here byte by byte, the kernel descriptor, the register counts
and attributes, the rules of the lift on instructions written here, the two texts the tool writes, the verdict
and the note comparison. The second builds small gfx942 kernels from the assembly texts below with llvm-mc and
ld.lld, lifts them, compiles them again and compares; it is skipped when the LLVM tools (with the none level)
are not found. Only the test of the FlyDSL route runs FlyDSL, in a process of its own; no device is needed.
"""

import ast
import importlib.util
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", TOOLS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Nothing written next to the tool (tools/__pycache__).
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


tool = _load("asm2raw")
# The reader as the tool has it: a second copy would have classes of its own.
co = sys.modules[tool.Elf.__module__]

# --------------------------------------------------------------------------------------------------
# A code object written byte by byte


def _pack(value) -> bytes:
    """MessagePack, the forms the metadata note uses."""
    if value is None:
        return b"\xc0"
    if isinstance(value, bool):
        return b"\xc3" if value else b"\xc2"
    if isinstance(value, int):
        if 0 <= value < 0x80:
            return bytes([value])
        if -32 <= value < 0:
            return bytes([value & 0xFF])
        if 0 <= value < 0x10000:
            return b"\xcd" + struct.pack(">H", value)
        return b"\xd3" + struct.pack(">q", value)
    if isinstance(value, str):
        raw = value.encode()
        return (bytes([0xA0 | len(raw)]) if len(raw) < 32 else b"\xd9" + bytes([len(raw)])) + raw
    if isinstance(value, list):
        return bytes([0x90 | len(value)]) + b"".join(_pack(v) for v in value)
    if isinstance(value, dict):
        return bytes([0x80 | len(value)]) + b"".join(_pack(k) + _pack(v) for k, v in value.items())
    raise TypeError(value)


def _note(name: bytes, type_: int, desc: bytes) -> bytes:
    name += b"\0"
    pad = lambda b: b + b"\0" * (-len(b) % 4)  # noqa: E731
    return struct.pack("<III", len(name), len(desc), type_) + pad(name) + pad(desc)


def _elf(text: bytes, text_addr: int, funcs, kds, note: dict, relocations=(), type_=3, flags=0) -> bytes:
    """A 64-bit little-endian ELF file: .text at ``text_addr`` with the functions [(name, addr, size)], .rodata
    with the descriptors {name: 64 bytes} (objects <name>.kd), a note section (another note in front of the
    AMDGPU metadata note), .symtab, .strtab, .shstrtab, and a section of ``relocations`` [(offset, section it
    names)] with addends; ``flags`` is e_flags."""
    rodata = b"".join(kds.values())
    notes = _note(b"AMD", 1, b"\1\2\3\4\5") + _note(b"AMDGPU", 32, _pack(note))
    strtab, symtab = b"\0", b"\0" * 24
    for name, addr, size in funcs:
        symtab += struct.pack("<IBBHQQ", len(strtab), (1 << 4) | 2, 0, 1, addr, size)
        strtab += name.encode() + b"\0"
    for i, name in enumerate(kds):
        symtab += struct.pack("<IBBHQQ", len(strtab), (1 << 4) | 1, 0, 2, 0x400 + 64 * i, 64)
        strtab += (name + ".kd").encode() + b"\0"
    names = [b"", b".text", b".rodata", b".note", b".symtab", b".strtab", b".shstrtab", b".rela"]
    shstrtab = b"\0".join(names) + b"\0"
    # (name, type, addr, data, link, info)
    sections = [
        (1, 1, text_addr, text, 0, 0),
        (2, 1, 0x400, rodata, 0, 0),
        (3, 7, 0, notes, 0, 0),
        (4, 2, 0, symtab, 5, 0),
        (5, 3, 0, strtab, 0, 0),
        (6, 3, 0, shstrtab, 0, 0),
    ]
    for offset, names_section in relocations:
        sections.append((7, 4, 0, struct.pack("<QQq", offset, 0, 0), 4, names_section))
    body, headers = b"", [b"\0" * 64]
    for index, kind, addr, data, link, info in sections:
        offset = 64 + len(body)
        name = len(b"\0".join(names[:index])) + 1
        headers.append(struct.pack("<IIQQQQIIQQ", name, kind, 0, addr, offset, len(data), link, info, 1, 0))
        body += data + b"\0" * (-len(data) % 8)
    shoff = 64 + len(body)
    header = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9
    header += struct.pack("<HHIQQQIHHHHHH", type_, 224, 1, 0, 0, shoff, flags, 64, 0, 0, 64, len(headers), 6)
    return header + body + b"".join(headers)


def _descriptor(**fields) -> bytes:
    """A 64-byte descriptor written by its byte offsets and bits (the AMDHSA layout, independent of the tool)."""
    f = dict.fromkeys(
        (
            "group",
            "kernarg_size",
            "entry",
            "accum_offset",
            "vgpr",
            "sgpr",
            "rsrc1_rest",
            "user_sgprs",
            "wg_x",
            "wg_y",
            "wg_z",
            "workitem",
            "properties",
            "preload",
        ),
        0,
    )
    f.update(fields)
    kd = bytearray(64)
    struct.pack_into("<III", kd, 0, f["group"], 0, f["kernarg_size"])
    struct.pack_into("<q", kd, 16, f["entry"])
    struct.pack_into("<I", kd, 44, f["accum_offset"])
    struct.pack_into("<I", kd, 48, f["vgpr"] | f["sgpr"] << 6 | f["rsrc1_rest"])
    rsrc2 = f["user_sgprs"] << 1 | f["wg_x"] << 7 | f["wg_y"] << 8 | f["wg_z"] << 9 | f["workitem"] << 11
    struct.pack_into("<I", kd, 52, rsrc2)
    struct.pack_into("<HH", kd, 56, f["properties"], f["preload"])
    return bytes(kd)


# Bits of the descriptor words, as AMDHSA numbers them.
DISPATCH_PTR, QUEUE_PTR, KERNARG_PTR, DISPATCH_ID = 1 << 1, 1 << 2, 1 << 3, 1 << 4
DENORM_32, DENORM_16_64, DX10_CLAMP, IEEE = 16, 18, 1 << 21, 1 << 23


def _function(descriptor=None, addr=0x1000, kd_addr=0x400, metadata=None, note=None, size=4):
    return tool.Function("k", addr, size, b"\0\0\x81\xbf" * (size // 4), descriptor, metadata, kd_addr, note or {})


def _row(name, operands="()", defs=0, implicit="reads= writes=", flags="-", tied="-", not_encoded="-", encoding=None):
    """A row of the instruction list as the tool reads it (the raw-region columns)."""
    return tool.Row([name, "ok", encoding or name + "_vi", operands, str(defs), implicit, flags, tied, not_encoded])


ENDPGM = _row("S_ENDPGM", "(imm)", flags="barrier,return,terminator")
MOV = _row("S_MOV_B32", "(SReg_32, SReg_32)", defs=1)
BRANCH = _row("S_BRANCH", "(label)", flags="branch,barrier,terminator")
CBRANCH = _row("S_CBRANCH_SCC1", "(label)", implicit="reads=scc writes=", flags="branch,terminator")


def _table(*rows):
    table = {}
    for row in rows:
        table.setdefault(row.encoding, []).append(row)
    return table


def _lifted(insts, *rows, descriptor=_descriptor(entry=0xC00), metadata=None):
    """[(text, the row it is, its operands as the assembler gives them)] at 0x1000, 4 bytes each, lifted."""
    func = _function(descriptor, metadata=metadata, size=4 * len(insts))
    given = [
        tool.Inst(0x1000 + 4 * i, 4, b"\0" * 4, text, row.encoding, operands, True)
        for i, (text, row, operands) in enumerate(insts)
    ]
    return tool.lift(func, given, _table(*{id(row): row for _, row, _ in insts}.values(), *rows))


def _lift_endpgm(func):
    """``func`` lifted as one s_endpgm, with a one-row instruction table."""
    inst = tool.Inst(func.addr, 4, func.code, "s_endpgm", ENDPGM.encoding, [("imm", 0)], True)
    return tool.lift(func, [inst], _table(ENDPGM))


# --------------------------------------------------------------------------------------------------
# Plain Python: the code object


@pytest.mark.l0_backend_agnostic
def test_the_elf_reader_finds_the_functions_their_bytes_descriptor_and_note():
    text = bytes(range(48))
    kd = _descriptor(accum_offset=3)
    note = {
        "amdhsa.version": [1, 2],
        "amdhsa.kernels": [{".symbol": "k.kd", ".name": "k", ".sgpr_count": 300, ".args": [{".offset": 0}]}],
        "amdhsa.target": "amdgcn-amd-amdhsa--gfx942",
        # The signed forms of the note: a small and a wide negative number.
        "made.up": [-3, -70000, 70000],
    }
    # k has no size (as the assembler writes it): it goes on to h; h has a size of 8.
    data = _elf(text, 0x1100, [("k", 0x1100, 0), ("h", 0x1110, 8)], {"k": kd}, note)
    elf = co.Elf(data)
    assert [s.name for s in elf.sections] == ["", ".text", ".rodata", ".note", ".symtab", ".strtab", ".shstrtab"]
    assert elf.metadata() == note
    k, h = co.functions(elf)
    assert (k.name, k.addr, k.size, k.code) == ("k", 0x1100, 16, text[:16])
    assert (h.name, h.addr, h.size, h.code) == ("h", 0x1110, 8, text[16:24])
    assert (k.descriptor, k.kd_addr, h.descriptor, h.kd_addr) == (kd, 0x400, None, None)
    assert k.metadata == note["amdhsa.kernels"][0] and h.metadata is None
    assert k.note == {key: value for key, value in note.items() if key != "amdhsa.kernels"}
    # The tool reads a code object through this reader and has no second one.
    assert co.__name__ == "codeobject" and Path(co.__file__).parent == TOOLS_DIR
    assert tool.Elf is co.Elf and tool.functions is co.functions and tool.descriptor_fields is co.descriptor_fields
    assert not hasattr(tool, "DESCRIPTOR") and not hasattr(tool, "_msgpack")


@pytest.mark.l0_backend_agnostic
def test_the_elf_reader_refuses_what_is_not_an_elf_file_and_reads_no_note_as_empty():
    with pytest.raises(ValueError, match="not a 64-bit little-endian ELF"):
        co.Elf(b"\x7fELF\x01\x01" + b"\0" * 58)
    data = _elf(b"\0" * 8, 0x1000, [("k", 0x1000, 0)], {}, {})
    elf = co.Elf(data.replace(b"AMDGPU\0", b"NOTAMD\0"))
    assert elf.metadata() == {}


_SMALL_ELF = _elf(b"\0" * 8, 0x1000, [("k", 0x1000, 0)], {}, {})
_NOT_ELF = "not a 64-bit little-endian ELF file"


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize(
    "data, why",
    [
        pytest.param(b"\ts_endpgm\n", _NOT_ELF, id="text"),
        pytest.param(b"\x7fELF", _NOT_ELF, id="magic_alone"),
        pytest.param(_SMALL_ELF[:20], _NOT_ELF, id="short_header"),
        pytest.param(_SMALL_ELF[:-1], _NOT_ELF, id="short_section_table"),
        pytest.param(
            b"__CLANG_OFFLOAD_BUNDLE__\x02\0\0\0\0\0\0\0",
            _NOT_ELF + " (a clang offload bundle: the code objects in it are not unpacked)",
            id="bundle",
        ),
        pytest.param(
            _SMALL_ELF[:0x12] + struct.pack("<H", 62) + _SMALL_ELF[0x14:],
            "not an AMDGPU code object (e_machine 62)",
            id="another_machine",
        ),
        pytest.param(None, "No such file or directory", id="no_file"),
    ],
)
def test_a_file_that_is_not_a_code_object_is_refused_in_one_line_before_anything_is_run(tmp_path, capsys, data, why):
    """Exit status 1, one line on stdout, nothing in --out and no llc run."""
    install, marker = tmp_path / "llvm", tmp_path / "llc-ran"
    (install / "bin").mkdir(parents=True)
    (install / "bin" / "llc").write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
    (install / "bin" / "llc").chmod(0o755)
    path, out = tmp_path / "k.co", tmp_path / "out"
    if data is not None:
        path.write_bytes(data)
    assert tool.main([str(path), "--out", str(out), "--llvm", str(install)]) == 1
    assert capsys.readouterr().out == f"{path}: NOT LIFTED: {why}\n"
    assert not list(out.glob("*")) and not marker.exists()


MISMATCH = "--arch gfx942 was given and the code object's ELF flags name gfx950 (EF_AMDGPU_MACH 0x4f)"
NO_ARCH = "the code object's ELF flags name no architecture (EF_AMDGPU_MACH 0x00): --arch names one"


@pytest.mark.l0_backend_agnostic
def test_the_elf_flags_name_the_architecture_and_a_given_one_must_agree():
    def elf(flags):
        return co.Elf(_elf(b"\0" * 8, 0x1000, [("k", 0x1000, 0)], {}, {}, flags=flags))

    # EF_AMDGPU_MACH is the low byte; the bits above it (the target features) do not change it.
    assert [elf(flags).arch() for flags in (0x4C, 0x4F, 0x34F, 0)] == ["gfx942", "gfx950", "gfx950", None]
    assert elf(0x4F).target() == elf(0x4F).target("gfx950") == "gfx950"
    with pytest.raises(ValueError) as err:
        elf(0x34F).target("gfx942")
    assert str(err.value) == MISMATCH
    assert elf(0).target("gfx942") == "gfx942"
    with pytest.raises(ValueError) as err:
        elf(0).target()
    assert str(err.value) == NO_ARCH


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("flags, arch, message", [(0x4F, "gfx942", MISMATCH), (0x00, None, NO_ARCH)])
def test_an_architecture_the_flags_contradict_or_do_not_give_is_a_usage_error_before_anything_is_run(
    tmp_path, capsys, flags, arch, message
):
    install, marker = tmp_path / "llvm", tmp_path / "llc-ran"
    (install / "bin").mkdir(parents=True)
    (install / "bin" / "llc").write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
    (install / "bin" / "llc").chmod(0o755)
    path, out = tmp_path / "k.co", tmp_path / "out"
    path.write_bytes(_elf(b"\0" * 8, 0x1000, [("k", 0x1000, 0)], {}, {}, flags=flags))
    with pytest.raises(SystemExit) as stop:
        tool.main([str(path), "--out", str(out), "--llvm", str(install)] + (["--arch", arch] if arch else []))
    assert stop.value.code == 2 and f"error: {message}\n" in capsys.readouterr().err
    assert not list(out.glob("*")) and not marker.exists()


@pytest.mark.l0_backend_agnostic
def test_a_function_the_code_object_does_not_have_is_a_usage_error_before_anything_is_run(tmp_path, capsys):
    install, marker = tmp_path / "llvm", tmp_path / "llc-ran"
    (install / "bin").mkdir(parents=True)
    (install / "bin" / "llc").write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
    (install / "bin" / "llc").chmod(0o755)
    path, out = tmp_path / "k.co", tmp_path / "out"
    path.write_bytes(_elf(b"\0" * 8, 0x1000, [("k", 0x1000, 0)], {}, {}, flags=0x4C))
    with pytest.raises(SystemExit) as stop:
        tool.main([str(path), "--out", str(out), "--llvm", str(install), "--func", "nope"])
    assert stop.value.code == 2 and f"error: no function 'nope' in {path}\n" in capsys.readouterr().err
    assert not out.exists() and not marker.exists()


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("spelling", ["--list", "--lis"])
def test_the_option_of_the_other_tool_is_refused_with_the_spelling_to_write(tmp_path, capsys, spelling):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as stop:
        tool.main([str(tmp_path / "k.co"), "--out", str(out), spelling, str(tmp_path / "list.tsv")])
    err = capsys.readouterr().err
    assert stop.value.code == 2 and "--list is spelled --oplist. fix: write --oplist FILE" in err, err
    assert not out.exists()


@pytest.mark.l0_backend_agnostic
def test_an_abbreviation_shared_by_two_options_stays_ambiguous(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        tool.main([str(tmp_path / "k.co"), "--out", str(tmp_path / "out"), "--li", "x"])
    assert stop.value.code == 2 and "ambiguous option: --li" in capsys.readouterr().err


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("value", ["warn", "error", "fix"])
def test_every_value_of_hazards_is_taken_and_none_goes_without_lift(tmp_path, capsys, value):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as stop:
        tool.main([str(tmp_path / "k.co"), "--out", str(out), "--hazards", value])
    err = capsys.readouterr().err
    assert stop.value.code == 2 and "invalid choice" not in err, err
    assert "--hazards is the hazards= of the lifted ranges: give --lift" in err
    assert not out.exists()


@pytest.mark.l0_backend_agnostic
def test_help_writes_nothing(tmp_path):
    """--help prints the usage and creates no file, also no byte code beside the tool."""
    run = subprocess.run(
        [sys.executable, "-B", str(TOOLS_DIR / "asm2raw.py"), "--help"], cwd=tmp_path, capture_output=True, text=True
    )
    assert run.returncode == 0 and "--oplist" in run.stdout and "--list" not in run.stdout
    assert "{warn,error,fix}" in run.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.l0_backend_agnostic
def test_relocations_against_the_code_are_counted():
    code = b"\0" * 16
    linked = co.Elf(_elf(code, 0x1000, [("k", 0x1000, 0)], {}, {}))
    assert linked.relocations(linked.section(".text")) == 0
    # A relocatable object names the section its relocations apply to (1: .text, 2: .rodata).
    for names, count in ((1, 1), (2, 0)):
        elf = co.Elf(_elf(code, 0, [("k", 0, 0)], {}, {}, relocations=[(4, names)], type_=1))
        assert elf.relocations(elf.section(".text")) == count
    # A linked one gives addresses: 0x1004 is in .text, 0x400 is not.
    for address, count in ((0x1004, 1), (0x400, 0), (0x1010, 0)):
        elf = co.Elf(_elf(code, 0x1000, [("k", 0x1000, 0)], {}, {}, relocations=[(address, 0)]))
        assert elf.relocations(elf.section(".text")) == count


@pytest.mark.l0_backend_agnostic
def test_objdump_lines_give_the_bounds_of_the_instructions():
    text = (
        "\nk.co:\tfile format elf64-amdgpu\n\nDisassembly of section .text:\n\n0000000000001500 <k>:\n"
        "\ts_load_dwordx2 s[4:5], s[0:1], 0x0                         // 000000001500: C0060100 00000000 \n"
        "\ts_cbranch_scc1 5394                                        // 000000001508: BF85FFFD <k+0x4>\n"
        "\ts_endpgm                                                   // 00000000150C: BF810000 \n"
    )
    assert co.instruction_bounds(text) == {
        0x1500: (8, "s_load_dwordx2 s[4:5], s[0:1], 0x0"),
        0x1508: (4, "s_cbranch_scc1 5394"),
        0x150C: (4, "s_endpgm"),
    }
    assert co.OBJDUMP_SYMBOL.match("0000000000001500 <k>:").groups() == ("0000000000001500", "k")


@pytest.mark.l0_backend_agnostic
def test_every_field_of_the_descriptor_round_trips():
    """A value in every field, distinct where the width allows; written by the table, read back."""
    want, kd = {}, bytearray(64)
    for n, (name, offset, size, kind) in enumerate(co.DESCRIPTOR):
        if kind == "bytes":
            raw = bytes((n * 17 + i) & 0xFF for i in range(size))
            kd[offset : offset + size] = raw
            want[name] = raw.hex()
        elif kind == "i64":
            struct.pack_into("<q", kd, offset, -1234567)
            want[name] = -1234567
        elif kind == "u32":
            struct.pack_into("<I", kd, offset, 0x10000 * n + 0x1234)
            want[name] = 0x10000 * n + 0x1234
        else:
            word = 0
            for m, (field, lo, width) in enumerate(kind):
                value = (n * 5 + m * 3 + 1) % (1 << width) or 1
                word |= value << lo
                want[field] = value
            struct.pack_into("<I" if size == 4 else "<H", kd, offset, word)
    assert co.descriptor_fields(bytes(kd)) == want
    # Every bit is a field: all ones read back as all ones.
    ones = co.descriptor_fields(b"\xff" * 64)
    assert ones["kernel_code_entry_byte_offset"] == -1 and ones["reserved1"] == "ff" * 20
    assert ones["granulated_lds_size"] == 511 and ones["kernarg_preload_offset"] == 511


@pytest.mark.l0_backend_agnostic
def test_the_descriptor_fields_sit_at_their_amdhsa_offsets():
    kd = _descriptor(
        group=4096, kernarg_size=272, entry=-512, accum_offset=5, vgpr=11, sgpr=3, user_sgprs=2, wg_x=1, wg_z=1
    )
    fields = co.descriptor_fields(kd)
    assert (fields["group_segment_fixed_size"], fields["kernarg_size"]) == (4096, 272)
    assert fields["kernel_code_entry_byte_offset"] == -512
    assert (fields["accum_offset"], fields["granulated_workitem_vgpr_count"]) == (5, 11)
    assert (fields["granulated_wavefront_sgpr_count"], fields["user_sgpr_count"]) == (3, 2)
    assert [fields[f"enable_sgpr_workgroup_id_{a}"] for a in "xyz"] == [1, 0, 1]


# --------------------------------------------------------------------------------------------------
# Plain Python: what the descriptor asks for


@pytest.mark.l0_backend_agnostic
def test_the_register_counts_follow_the_descriptor():
    """V = 4 * (accum_offset + 1), A = 8 * (vgpr granules + 1) - V, S = 8 * (sgpr granules + 1)."""
    for accum, vgpr, sgpr in ((0, 0, 0), (1, 2, 1), (37, 51, 12), (63, 63, 15)):
        fields = co.descriptor_fields(_descriptor(accum_offset=accum, vgpr=vgpr, sgpr=sgpr))
        v = 4 * (accum + 1)
        assert tool.register_counts(fields) == (v, 8 * (vgpr + 1) - v, 8 * (sgpr + 1))
    with pytest.raises(ValueError, match="accum_offset 4 behind its VGPRs"):
        tool.register_counts(co.descriptor_fields(_descriptor(accum_offset=4, vgpr=1)))


@pytest.mark.l0_backend_agnostic
def test_the_attributes_ask_for_the_registers_and_the_launch_ids_of_the_descriptor():
    kd = _descriptor(accum_offset=1, vgpr=2, sgpr=1, wg_x=1, wg_z=1, workitem=1, properties=KERNARG_PTR)
    attrs = tool.kernel_attributes(co.descriptor_fields(kd), "gfx942")
    raw = {a.split("=")[0]: a.split("=")[1] for a in attrs if a.startswith('"amdgpu-fly-mir-raw')}
    assert raw == {
        '"amdgpu-fly-mir-raw-vgprs"': '"8"',
        '"amdgpu-fly-mir-raw-agprs"': '"16"',
        '"amdgpu-fly-mir-raw-sgprs"': '"16"',
        '"amdgpu-fly-mir-raw-ids"': '"xz/xy"',
        '"amdgpu-fly-mir-raw-inputs"': '""',
    }
    assert '"amdgpu-no-workgroup-id-y"' in attrs and '"amdgpu-no-workgroup-id-x"' not in attrs
    assert '"amdgpu-no-workitem-id-z"' in attrs and '"amdgpu-no-workitem-id-y"' not in attrs
    ids = [
        a
        for wg, wi in ((0, 0), (1, 2))
        for a in tool.kernel_attributes(co.descriptor_fields(_descriptor(wg_y=wg, workitem=wi)), "gfx942")
        if "raw-ids" in a
    ]
    assert ids == ['"amdgpu-fly-mir-raw-ids"="/x"', '"amdgpu-fly-mir-raw-ids"="y/xyz"']


@pytest.mark.l0_backend_agnostic
def test_every_attribute_follows_its_field_of_the_descriptor():
    """The whole list, for a descriptor that asks for everything and for one that asks for nothing."""
    counts = ['"amdgpu-fly-mir-raw-vgprs"="4"', '"amdgpu-fly-mir-raw-agprs"="4"', '"amdgpu-fly-mir-raw-sgprs"="8"']
    head = ["nounwind", '"target-cpu"="gfx942"', '"amdgpu-no-implicitarg-ptr"']
    everything = _descriptor(
        group=64,
        wg_x=1,
        wg_y=1,
        wg_z=1,
        workitem=2,
        properties=DISPATCH_PTR | QUEUE_PTR | KERNARG_PTR | DISPATCH_ID,
        rsrc1_rest=3 << DENORM_32 | 3 << DENORM_16_64 | DX10_CLAMP | IEEE,
    )
    assert tool.kernel_attributes(co.descriptor_fields(everything), "gfx942") == head + counts + [
        '"amdgpu-fly-mir-raw-ids"="xyz/xyz"',
        '"amdgpu-fly-mir-raw-inputs"="dispatch-ptr,queue-ptr,dispatch-id"',
        '"amdgpu-lds-size"="64"',
    ]
    # Both spellings of an input that is off: the attribute LLVM has, and its absence from the raw list.
    nothing = _descriptor(rsrc1_rest=1 << DENORM_16_64 | 2 << DENORM_32)
    assert tool.kernel_attributes(co.descriptor_fields(nothing), "gfx942") == head + [
        '"amdgpu-no-dispatch-ptr"',
        '"amdgpu-no-queue-ptr"',
        '"amdgpu-no-dispatch-id"',
        '"amdgpu-no-workgroup-id-x"',
        '"amdgpu-no-cluster-id-x"',
        '"amdgpu-no-workgroup-id-y"',
        '"amdgpu-no-cluster-id-y"',
        '"amdgpu-no-workgroup-id-z"',
        '"amdgpu-no-cluster-id-z"',
        '"amdgpu-no-workitem-id-y"',
        '"amdgpu-no-workitem-id-z"',
        *counts,
        '"amdgpu-fly-mir-raw-ids"="/x"',
        '"amdgpu-fly-mir-raw-inputs"=""',
        '"amdgpu-ieee"="false"',
        '"amdgpu-dx10-clamp"="false"',
        # 16 and 64 bits: mode 1 keeps the sources; 32 bits: mode 2 keeps the results.
        "denormal_fpenv(preservesign|ieee, float: ieee|preservesign)",
    ]
    # One axis on at a time: the cluster id of an axis goes with its work-group id.
    for axis in "xyz":
        attrs = tool.kernel_attributes(co.descriptor_fields(_descriptor(**{f"wg_{axis}": 1})), "gfx942")
        off = [a for a in attrs if a.startswith(('"amdgpu-no-workgroup-id', '"amdgpu-no-cluster-id'))]
        assert off == [
            f'"amdgpu-no-{kind}-id-{other}"' for other in "xyz" if other != axis for kind in ("workgroup", "cluster")
        ]
    dispatch_id_only = tool.kernel_attributes(co.descriptor_fields(_descriptor(properties=DISPATCH_ID)), "gfx942")
    assert '"amdgpu-fly-mir-raw-inputs"="dispatch-id"' in dispatch_id_only
    assert '"amdgpu-no-dispatch-id"' not in dispatch_id_only and '"amdgpu-no-dispatch-ptr"' in dispatch_id_only


@pytest.mark.l0_backend_agnostic
def test_the_compile_hints_say_what_the_descriptor_asks_for():
    plain = _descriptor(
        accum_offset=1, vgpr=2, sgpr=12, wg_x=1, rsrc1_rest=3 << DENORM_32 | 3 << DENORM_16_64 | DX10_CLAMP | IEEE
    )
    assert tool.compile_hints(co.descriptor_fields(plain)) == {
        "launch_ids": {"workgroup": "x", "workitem": "x"},
        "descriptor_vgprs": 8,
        "descriptor_agprs": 16,
        "descriptor_sgprs": 104,
    }
    asked = _descriptor(
        group=4096,
        wg_y=1,
        wg_z=1,
        workitem=2,
        properties=DISPATCH_PTR | QUEUE_PTR | DISPATCH_ID,
        rsrc1_rest=1 << DENORM_32,
    )
    assert tool.compile_hints(co.descriptor_fields(asked)) == {
        "launch_ids": {
            "workgroup": "yz",
            "workitem": "xyz",
            "dispatch_id": True,
            "dispatch_ptr": True,
            "queue_ptr": True,
        },
        "descriptor_vgprs": 4,
        "descriptor_agprs": 4,
        "descriptor_sgprs": 8,
        "static_lds_size": 4096,
        "float_denorm_mode_32": 1,
        "float_denorm_mode_16_64": 0,
        "ieee_mode": False,
        "dx10_clamp": False,
    }


@pytest.mark.l0_backend_agnostic
def test_the_parameters_lay_the_argument_segment_out():
    def params(args, size, properties=KERNARG_PTR):
        metadata = {".args": args, ".kernarg_segment_size": size}
        return tool.parameters(_function(_descriptor(properties=properties), metadata=metadata))

    arg = lambda name, offset, size: {".name": name, ".offset": offset, ".size": size}  # noqa: E731
    # A word and a pointer where LLVM would put them; the gap between them and the rest are words.
    assert params([arg("n", 0, 4), arg("out", 8, 8)], 24) == [
        ("n", 4),
        ("pad_4", 4),
        ("out", 8),
        ("pad_16", 4),
        ("pad_20", 4),
    ]
    # A pointer at an offset LLVM would not give it, a block of 6 bytes, a rest of 3 bytes.
    assert params([arg("p", 4, 8), arg("b", 12, 6)], 21) == [
        ("pad_0", 4),
        ("p_4", 4),
        ("p_8", 4),
        ("b_12", 4),
        ("b_16", 1),
        ("b_17", 1),
        ("pad_18", 1),
        ("pad_19", 1),
        ("pad_20", 1),
    ]
    # Names: what is no identifier, a keyword, the same name twice (its offset behind it), no name.
    names = [arg("a.b", 0, 4), arg("class", 4, 4), arg("pad", 8, 4), arg("pad", 12, 4), {".offset": 16, ".size": 4}]
    assert [name for name, _ in params(names, 20)] == ["a_b", "arg_class", "pad", "pad_12", "arg4"]
    with pytest.raises(ValueError, match="argument 'b' at offset 4 lies over the argument in front of it"):
        params([arg("a", 0, 8), arg("b", 4, 4)], 8)
    # Without the address of the segment in a register there is no parameter: one would make LLVM ask for it.
    assert params([arg("n", 0, 4)], 4, properties=0) == []
    # Without metadata: the size the descriptor gives.
    assert tool.parameters(_function(_descriptor(kernarg_size=8, properties=KERNARG_PTR))) == [
        ("pad_0", 4),
        ("pad_4", 4),
    ]


# --------------------------------------------------------------------------------------------------
# Plain Python: the rules of the lift


@pytest.mark.l0_backend_agnostic
def test_the_entry_is_rounded_down_to_256_bytes_and_must_be_the_symbol():
    # The descriptor at 0x400, the kernel at 0x1000: an offset of 0xC00 enters at the symbol.
    at_symbol = _function(_descriptor(entry=0xC00))
    assert tool.entry_point(at_symbol) == (0x1000, 0x1000)
    lifted = _lift_endpgm(at_symbol)
    assert lifted.problems == [] and lifted.notes == []

    plus_128 = _function(_descriptor(entry=0xC80))
    assert tool.entry_point(plus_128) == (0x1080, 0x1000)
    lifted = _lift_endpgm(plus_128)
    assert lifted.problems == []
    assert lifted.notes == [
        "kernel_code_entry_byte_offset enters the kernel at 0x1080, the kernel symbol is at 0x1000: not aligned; "
        "rounded down to 256 bytes, 0x1000, it is the symbol"
    ]

    plus_256 = _function(_descriptor(entry=0xD00))
    assert tool.entry_point(plus_256) == (0x1100, 0x1100)
    (problem,) = _lift_endpgm(plus_256).problems
    assert problem.endswith("rounded down to 256 bytes, 0x1100, it is not the symbol")

    assert tool.entry_point(_function(None)) is None


@pytest.mark.l0_backend_agnostic
def test_an_argument_preload_is_refused():
    (problem,) = _lift_endpgm(_function(_descriptor(entry=0xC00, preload=2))).problems
    assert "hardware load 2 words of arguments into scalar registers (kernarg_preload_length)" in problem


@pytest.mark.l0_backend_agnostic
def test_a_kernel_whose_last_instruction_does_not_end_the_program_is_not_lifted():
    mov = ("s_mov_b32 s5, s6", MOV, [("reg", "SGPR5"), ("reg", "SGPR6")])
    end = ("s_endpgm", ENDPGM, [("imm", 0)])
    back = lambda row: (f"{row.name.lower()} 65534", row, [("imm", 65534)])  # noqa: E731
    assert _lifted([mov, end]).problems == []
    # An unconditional branch ends it too: nothing runs on behind it.
    assert _lifted([mov, back(BRANCH)]).problems == []
    for last, text in ((mov, "s_mov_b32 s5, s6"), (back(CBRANCH), "s_cbranch_scc1 65534")):
        (problem,) = _lifted([mov, last]).problems
        assert problem.startswith(f"the last instruction, {text!r} at 0x1004, does not end the program")
    # The first part of a kernel whose size ends early is a kernel without its end.
    (problem,) = _lifted([mov]).problems
    assert "the function is cut short (a symbol inside the kernel, a size that ends early)" in problem
    assert _lifted([]).problems == ["the function has no instruction"]


@pytest.mark.l0_backend_agnostic
def test_a_branch_must_stay_in_the_kernel_and_name_its_target():
    end = ("s_endpgm", ENDPGM, [("imm", 0)])
    mov = ("s_mov_b32 s5, s6", MOV, [("reg", "SGPR5"), ("reg", "SGPR6")])
    branch = lambda offset: (f"s_cbranch_scc1 {offset}", CBRANCH, [("imm", offset)])  # noqa: E731
    # Forward, over the next instruction; backward, to the first one: the number counts words from the next.
    lifted = _lifted([branch(1), mov, end])
    assert lifted.problems == [] and lifted.labels == {0x1008: "L_1008"}
    assert (lifted.items[0].operands, lifted.items[0].target) == (["L_1008"], 0x1008)
    lifted = _lifted([mov, branch(65534), end])
    assert lifted.problems == [] and lifted.labels == {0x1000: "L_1000"}
    (problem,) = _lifted([mov, branch(1), end]).problems
    assert problem == "0x1004: 's_cbranch_scc1 1' branches to the end of the kernel"
    (problem,) = _lifted([mov, branch(7), end]).problems
    assert problem == "0x1004: 's_cbranch_scc1 7' branches out of the kernel, to 0x1024"
    # A branch whose target is in a register has no label operand.
    setpc = _row("S_SETPC_B64", "(SReg_64)", flags="branch,barrier,terminator")
    (problem,) = _lifted([mov, ("s_setpc_b64 s[4:5]", setpc, [("reg", "SGPR4_SGPR5")])]).problems
    assert problem == "0x1004: 's_setpc_b64 s[4:5]' branches to an address in a register"


@pytest.mark.l0_backend_agnostic
def test_what_llvm_would_not_give_back_is_a_problem():
    end = ("s_endpgm", ENDPGM, [("imm", 0)])
    literal = ("s_mov_b32 s5, lit(0x1)", _row("S_MOV_B32", "(SReg_32, imm)", defs=1), [("reg", "SGPR5"), ("lit", 1)])
    (problem,) = _lifted([literal, end]).problems
    assert problem == "0x1000: 's_mov_b32 s5, lit(0x1)' keeps a constant in a literal that has an inline encoding"
    # An encoding the list has no row for, and one LLVM assembles to other bytes.
    func = _function(_descriptor(entry=0xC00), size=8)
    odd = tool.Inst(0x1000, 4, b"\0" * 4, "s_odd", "S_ODD_vi", [], True)
    other = tool.Inst(0x1004, 4, b"\0" * 4, "s_endpgm", ENDPGM.encoding, [("imm", 0)], False)
    assert tool.lift(func, [odd, other], _table(ENDPGM)).problems == [
        "0x1004: 's_endpgm' is not encoded the way LLVM encodes it",
        "no code generation instruction for S_ODD_vi ('s_odd' at 0x1000)",
    ]
    # More operands than any row of the encoding takes.
    (problem,) = _lifted(
        [("s_mov_b32 s5, s6, s7", MOV, [("reg", "SGPR5"), ("reg", "SGPR6"), ("reg", "SGPR7")]), end]
    ).problems
    assert problem == "0x1000: 's_mov_b32 s5, s6, s7' has 3 operands and S_MOV_B32 takes 2"


@pytest.mark.l0_backend_agnostic
def test_a_read_of_the_program_counter_is_noted():
    getpc = ("s_getpc_b64 s[8:9]", _row("S_GETPC_B64", "(SReg_64)", defs=1), [("reg", "SGPR8_SGPR9")])
    end = ("s_endpgm", ENDPGM, [("imm", 0)])
    lifted = _lifted([getpc, getpc, end])
    assert lifted.problems == []
    assert lifted.notes == [
        "reads the program counter ('s_getpc_b64 s[8:9]' at 0x1000 and 1 more): data it addresses that way (a "
        "table behind the code, .rodata) is not rebuilt, and the rebuilt code object does not have it at that distance"
    ]
    assert _lifted([end]).notes == []


@pytest.mark.l0_backend_agnostic
def test_a_negative_16_bit_immediate_is_written_sign_extended():
    """The assembler gives the 16 bits; LLVM takes the signed instructions with the number they mean."""
    end = ("s_endpgm", ENDPGM, [("imm", 0)])

    def lifted_as(name, value, operands="(SReg_32, imm)", given=None):
        row = _row(name, operands, defs=1)
        item = _lifted([(name.lower(), row, given or [("reg", "SGPR9"), ("imm", value)]), end]).items[0]
        return item.operands[-1]

    assert lifted_as("S_MOVK_I32", 0xFFFD) == -3
    assert lifted_as("S_MOVK_I32", 0x8000) == -32768
    assert lifted_as("S_MOVK_I32", 0x7FFF) == 0x7FFF
    assert lifted_as("S_CMPK_LT_I32", 0xFF80) == -128
    assert lifted_as("S_CMOVK_I32", 0xFFFF) == -1
    tied = [("reg", "SGPR9"), ("reg", "SGPR9"), ("imm", 0xFFFE)]
    assert lifted_as("S_ADDK_I32", None, "(SReg_32, SReg_32, imm)", tied) == -2
    assert lifted_as("S_MULK_I32", None, "(SReg_32, SReg_32, imm)", tied) == -2
    # The unsigned compare and an instruction with a wider field keep the number.
    assert lifted_as("S_CMPK_EQ_U32", 0xFFFD) == 0xFFFD
    assert lifted_as("S_MOV_B32", 0xFFFD) == 0xFFFD
    lifted = _lifted(
        [
            (
                "s_movk_i32 s9, 0xfffd",
                _row("S_MOVK_I32", "(SReg_32, imm)", defs=1),
                [("reg", "SGPR9"), ("imm", 0xFFFD)],
            ),
            end,
        ]
    )
    assert '!{!"S_MOVK_I32", !"s9", i64 -3}' in tool.write_ll(lifted, "gfx942")
    assert 'mir("S_MOVK_I32", "s9", -3)  # s_movk_i32 s9, 0xfffd' in tool.write_py(lifted, "gfx942")


@pytest.mark.l0_backend_agnostic
def test_the_operands_are_completed_as_the_row_takes_them():
    mix = _row("V_MIX", "(VGPR_32, imm, VGPR_32, VGPR_32, imm)", defs=1, tied="3=0", not_encoded="1,4")
    v = lambda n: ("reg", f"VGPR{n}")  # noqa: E731
    # The old value of the result is left out by the assembler; a field the encoding does not have is 0.
    assert tool.complete([v(1), ("imm", 5), v(2)], mix) == [v(1), ("imm", 0), v(2), v(1), ("imm", 0)]
    assert tool.complete([v(1), ("imm", 5), v(2), v(3), ("imm", 9)], mix) == [v(1), ("imm", 0), v(2), v(3), ("imm", 0)]
    # One immediate of 0 more than the row has is the assembler's; anything else is not this row's.
    assert tool.complete([v(1), ("imm", 5), v(2), v(3), ("imm", 9), ("imm", 0)], mix) is not None
    assert tool.complete([v(1), ("imm", 5), v(2), v(3), ("imm", 9), ("imm", 1)], mix) is None
    assert tool.complete([v(1), v(2)], _row("V_THREE", "(VGPR_32, VGPR_32, VGPR_32)", defs=1)) is None
    assert tool.complete([v(1)], _row("V_TWO", "(VGPR_32, imm)", defs=1)) == [v(1), ("imm", 0)]
    assert tool.register_name("SGPR2_SGPR3") == "s[2:3]" and tool.register_name("VGPR7") == "v7"
    assert tool.register_name("AGPR0_AGPR1_AGPR2_AGPR3") == "a[0:3]" and tool.register_name("TTMP4") == "ttmp4"
    assert tool.register_name("VCC") == "vcc" and tool.register_name("SGPR_NULL_gfxpre11") == "sgpr_null"


LIST_ROWS = [
    "V_MAC_F32_e32\tno\t'V_MAC_F32_e32' is not available on gfx942\t\t\tno\t'V_MAC_F32_e32' is not available",
    "S_MOV_B32\tok\tSReg_32 = (SReg_32)\t\t\tok\tS_MOV_B32_vi\t(SReg_32, SReg_32)\t1\treads= writes=\t-\t-\t-",
    "S_MOV_B32_longer\tok\t-\t\t\tok\tS_MOV_B32_vi\t(SReg_32, SReg_32)\t1\treads= writes=\t-\t-\t-",
    "S_CBRANCH_SCC1\tno\tbranch\t\t\tok\tS_CBRANCH_SCC1_vi\t(label)\t0\treads=scc writes=\tbranch,terminator\t-\t-",
    "V_FMA_MIX\tok\t-\t\t\tok\tV_FMA_MIX_vi\t(VGPR_32, imm32, VGPR_32, VGPR_32)\t1\treads=exec,mode writes=vcc"
    "\t-\t3=0\t1,2",
    "S_SETPC\tno\t-\t\t\tno\tnot here\t()\t0\treads= writes=\t-\t-\t-",
    # Rows that give the same bytes, where the first and the shortest name is not the one to write:
    # a tied form in front of the plain one,
    "V_MM\tok\t-\t\t\tok\tV_MM_vi\t(AReg_128, VGPR_32, VGPR_32, AReg_128)\t1\treads=exec writes=\t-\t3=0\t-",
    "V_MM_plain_form\tok\t-\t\t\tok\tV_MM_vi\t(AReg_128, VGPR_32, VGPR_32, AReg_128)\t1\treads=exec writes=\t-\t-\t-",
    # an LDS access as targets before gfx9 have it, and its later form under the second encoding,
    "D_READ\tok\t-\t\t\tok\tD_READ_vi\t(VGPR_32, VGPR_32, imm)\t1\treads=m0,exec writes=\t-\t-\t-",
    "D_READ_later_form\tok\t-\t\t\tok\tD_READ_vi_gfx9\t(VGPR_32, VGPR_32, imm)\t1\treads=exec writes=\t-\t-\t-",
    # a form that reads nothing in front of the one that reads the mode,
    "S_GET\tok\t-\t\t\tok\tS_GET_vi\t(SReg_32, imm)\t1\treads= writes=\t-\t-\t-",
    "S_GET_reads_mode\tok\t-\t\t\tok\tS_GET_vi\t(SReg_32, imm)\t1\treads=mode writes=\t-\t-\t-",
    # the same instruction with and without an operand, and with a wide and a packed register.
    "S_WAKE\tok\t-\t\t\tok\tS_WAKE_vi\t()\t0\treads= writes=\t-\t-\t-",
    "S_WAKE_with_operand\tok\t-\t\t\tok\tS_WAKE_vi\t(imm)\t0\treads= writes=\t-\t-\t-",
    "B_LOAD\tok\t-\t\t\tok\tB_LOAD_vi\t(AV_128_Align2, SReg_32)\t1\treads=exec writes=\t-\t-\t-",
    "B_LOAD_packed_form\tok\t-\t\t\tok\tB_LOAD_vi\t(AV_64_Align2, SReg_32)\t1\treads=exec writes=\t-\t-\t-",
    # Two rows that say the same.
    "S_SAME_B_long\tok\t-\t\t\tok\tS_SAME_vi\t(SReg_32)\t1\treads= writes=\t-\t-\t-",
    "S_SAME_C\tok\t-\t\t\tok\tS_SAME_vi\t(SReg_32)\t1\treads= writes=\t-\t-\t-",
]


@pytest.mark.l0_backend_agnostic
def test_the_instruction_list_keeps_the_rows_a_raw_region_holds(tmp_path):
    path = tmp_path / "list.tsv"
    path.write_text("\n".join(LIST_ROWS) + "\n")
    table = tool.read_list(str(path))
    assert {"S_CBRANCH_SCC1_vi", "S_MOV_B32_vi", "V_FMA_MIX_vi"} < set(table)
    assert "V_MAC_F32_e32" not in table and not any(row.name == "S_SETPC" for rows in table.values() for row in rows)
    assert [row.name for row in table["S_MOV_B32_vi"]] == ["S_MOV_B32", "S_MOV_B32_longer"]
    (mov, _), (branch,), (mix,) = table["S_MOV_B32_vi"], table["S_CBRANCH_SCC1_vi"], table["V_FMA_MIX_vi"]
    assert (mov.name, mov.operands, mov.defs, mov.flags, mov.tied, mov.not_encoded) == (
        "S_MOV_B32",
        ["SReg_32", "SReg_32"],
        1,
        set(),
        {},
        set(),
    )
    assert (branch.operands, branch.reads, branch.writes, branch.flags) == (
        ["label"],
        ["scc"],
        [],
        {"branch", "terminator"},
    )
    assert (mix.reads, mix.writes, mix.tied, mix.not_encoded) == (["exec", "mode"], ["vcc"], {3: 0}, {1, 2})
    path.write_text(LIST_ROWS[0] + "\n")
    with pytest.raises(ValueError, match="holds no instruction"):
        tool.read_list(str(path))


@pytest.mark.l0_backend_agnostic
def test_the_name_is_picked_by_what_the_rows_say(tmp_path):
    """In each family below the row to name is neither the first of the list nor the one with the shortest name."""
    path = tmp_path / "list.tsv"
    path.write_text("\n".join(LIST_ROWS) + "\n")
    table = tool.read_list(str(path))
    first = lambda encoding: tool.candidates(table, encoding)[0].name  # noqa: E731
    assert first("V_MM_vi") == "V_MM_plain_form"  # no tied operand
    assert first("D_READ_vi") == "D_READ_later_form"  # no read of M0
    assert first("S_GET_vi") == "S_GET_reads_mode"  # the most implicit reads
    # Rows that say the same are the same instruction: the name only keeps the pick the same every time (the
    # shorter one, then by the alphabet, as the kernels lifted so far were written).
    assert first("S_MOV_B32_vi") == "S_MOV_B32" and first("S_SAME_vi") == "S_SAME_C"
    assert tool.candidates(table, "S_NONE_vi") == []
    assert [row.name for row in tool.candidates(table, "D_READ_vi")] == ["D_READ_later_form", "D_READ"]

    def named(encoding, operands, last=True):
        func = _function(_descriptor(entry=0xC00), size=8)
        insts = [tool.Inst(0x1000, 4, b"\0" * 4, "text", encoding, operands, True)]
        insts.append(tool.Inst(0x1004, 4, b"\0" * 4, "s_endpgm", ENDPGM.encoding, [("imm", 0)], True))
        lifted = tool.lift(func, insts, {**table, **_table(ENDPGM)})
        assert lifted.problems == []
        return lifted.items[0].row.name, lifted.items[0].operands

    # The operands the assembler gives choose between rows that take others.
    assert named("S_WAKE_vi", []) == ("S_WAKE", [])
    assert named("S_WAKE_vi", [("imm", 5)]) == ("S_WAKE_with_operand", [5])
    # So does the width of a register: two registers are the packed form, four the wide one.
    assert named("B_LOAD_vi", [("reg", "VGPR2_VGPR3"), ("reg", "SGPR4")])[0] == "B_LOAD_packed_form"
    assert named("B_LOAD_vi", [("reg", "VGPR4_VGPR5_VGPR6_VGPR7"), ("reg", "SGPR4")])[0] == "B_LOAD"
    assert named(
        "V_MM_vi",
        [("reg", "AGPR0_AGPR1_AGPR2_AGPR3"), ("reg", "VGPR1"), ("reg", "VGPR2"), ("reg", "AGPR4_AGPR5_AGPR6_AGPR7")],
    ) == (
        "V_MM_plain_form",
        ["a[0:3]", "v1", "v2", "a[4:7]"],
    )


# --------------------------------------------------------------------------------------------------
# Plain Python: the two texts

ARGS = [{".name": "out", ".offset": 0, ".size": 8}, {".name": "n", ".offset": 8, ".size": 4}]


def _small_kernel(descriptor=None, metadata=None):
    """Four instructions written here: a move, a loop on itself, the end."""
    descriptor = descriptor or _descriptor(entry=0xC00, accum_offset=1, vgpr=2, sgpr=1, wg_x=1, properties=KERNARG_PTR)
    insts = [
        ("s_mov_b32 s5, 0", _row("S_MOV_B32", "(SReg_32, imm)", defs=1), [("reg", "SGPR5"), ("imm", 0)]),
        ("s_mov_b32 s6, 0x12345", _row("S_MOV_B32", "(SReg_32, imm)", defs=1), [("reg", "SGPR6"), ("imm", 0x12345)]),
        ("s_cbranch_scc1 65535", CBRANCH, [("imm", 65535)]),
        ("s_endpgm", ENDPGM, [("imm", 0)]),
    ]
    metadata = {".args": ARGS, ".kernarg_segment_size": 16} if metadata is None else metadata
    lifted = _lifted(insts, descriptor=descriptor, metadata=metadata)
    assert lifted.problems == []
    return lifted


@pytest.mark.l0_backend_agnostic
def test_the_ir_is_the_call_the_attributes_and_the_layout_of_the_arguments():
    text = tool.write_ll(_small_kernel(), "gfx942")
    assert text.splitlines()[:9] == [
        "; k: lifted one to one by tools/asm2raw.py",
        'target triple = "amdgcn-amd-amdhsa"',
        "",
        "define amdgpu_kernel void @k(i64 %out, i32 %n, i32 %pad_12) #0 {",
        "  call void @llvm.amdgcn.fly.mir.raw(metadata !0)",
        "  ret void",
        "}",
        "",
        "declare void @llvm.amdgcn.fly.mir.raw(metadata)",
    ]
    assert text.splitlines()[-2:] == [
        "!0 = !{i32 1, !1}",
        '!1 = !{!{!"S_MOV_B32", !"s5", i64 0}, !{!"S_MOV_B32", !"s6", i64 74565}, !"L_1008", '
        '!{!"S_CBRANCH_SCC1", !"L_1008"}, !{!"S_ENDPGM", i64 0}}',
    ]
    attrs = re.search(r"attributes #0 = \{ (.*) \}", text).group(1)
    assert '"amdgpu-fly-mir-raw-ids"="x/x" "amdgpu-fly-mir-raw-inputs"=""' in attrs
    assert "amdgpu-flat-work-group-size" not in attrs
    # The one writer of the call: its three parts are all the text has of the intrinsic.
    call, declaration, nodes = tool.raw_region(_small_kernel())
    assert text.count("fly.mir.raw") == 2 and call in text and declaration in text
    assert nodes == text.splitlines()[-2:]

    # The largest work-group, and a required one (its product is both ends, its sizes a node behind the body).
    flat = tool.write_ll(_small_kernel(metadata={".max_flat_workgroup_size": 96}), "gfx942")
    assert '"amdgpu-flat-work-group-size"="1,96" }' in flat and "!reqd_work_group_size" not in flat
    reqd = tool.write_ll(_small_kernel(metadata={".reqd_workgroup_size": [2, 3, 4]}), "gfx942")
    assert '"amdgpu-flat-work-group-size"="24,24" }' in reqd
    assert (
        "@k([0 x i32]) #0 !reqd_work_group_size !2 {" in reqd and reqd.splitlines()[-1] == "!2 = !{i32 2, i32 3, i32 4}"
    )
    # Arguments of no size still have an address to load; without that address there is no parameter at all.
    assert "@k([0 x i32]) #0 {" in tool.write_ll(_small_kernel(metadata={}), "gfx942")
    no_pointer = _descriptor(entry=0xC00, wg_x=1)
    assert "@k() #0 {" in tool.write_ll(_small_kernel(no_pointer), "gfx942")
    assert "@k() #0 {" in tool.write_ll(_small_kernel(no_pointer, metadata={}), "gfx942")


def _kernel_of(text):
    """(the kernel function, the names the module assigns) of a generated FlyDSL file."""
    module = ast.parse(text)
    (kernel,) = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name != "build"]
    values = {node.targets[0].id: node.value for node in module.body if isinstance(node, ast.Assign)}
    return kernel, values


@pytest.mark.l0_backend_agnostic
def test_the_flydsl_kernel_is_one_none_region_of_mir_calls():
    text = tool.write_py(_small_kernel(), "gfx942")
    for retired in ("asm_inst", "asm_in", "asm_label", "asm_out", 'mode="exact"', "launch=True", "dispatch_ptr()"):
        assert retired not in text, retired
    kernel, values = _kernel_of(text)
    assert ast.literal_eval(values["COMPILE_HINTS"]) == {
        "launch_ids": {"workgroup": "x", "workitem": "x"},
        "descriptor_vgprs": 8,
        "descriptor_agprs": 16,
        "descriptor_sgprs": 16,
        "float_denorm_mode_32": 0,
        "float_denorm_mode_16_64": 0,
        "ieee_mode": False,
        "dx10_clamp": False,
    }
    assert ast.unparse(kernel.decorator_list[0]) == "flyc.kernel(name='k')"
    assert ast.unparse(kernel.args) == "out: fx.Int64, n: fx.Int32, pad_12: fx.Int32"
    # Nothing in the kernel but its docstring and the region; nothing in the region but the instructions.
    docstring, region = kernel.body
    assert "typed by its size alone" in ast.get_docstring(kernel) and isinstance(docstring.value, ast.Constant)
    assert ast.unparse(region.items[0]) == "fx.region('k', mode='manual', compiler='none') as r"
    assert [ast.unparse(statement) for statement in region.body] == [
        "mir = fx.rocdl.mir",
        "mir('S_MOV_B32', 's5', 0)",
        "mir('S_MOV_B32', 's6', 74565)",
        "r.label('L_1008')",
        "mir('S_CBRANCH_SCC1', 'L_1008')",
        "mir('S_ENDPGM', 0)",
    ]
    # The assembly behind each call, a branch with its label.
    assert '        mir("S_MOV_B32", "s6", 0x12345)  # s_mov_b32 s6, 0x12345\n' in text
    assert '        mir("S_CBRANCH_SCC1", "L_1008")  # s_cbranch_scc1 L_1008\n' in text
    assert "    launch.compile_hints.update(COMPILE_HINTS)\n" in text and "compile_only=True" in text
    assert "kernel = k(*zeros)\n" in text and "block=(threads, 1, 1)" in text
    # The file is opened with the code object in hand: a compile that fails leaves no file behind.
    assert text.endswith(
        'if __name__ == "__main__":\n'
        "    code_object = build()\n"
        '    with open(sys.argv[1], "wb") as out:\n'
        "        out.write(code_object)\n"
    )


@pytest.mark.l0_backend_agnostic
def test_the_flydsl_kernel_has_the_parameters_and_the_work_group_the_code_object_gives():
    # Without the address of the arguments in a register: no parameter, though the note lists arguments.
    kernel, _ = _kernel_of(tool.write_py(_small_kernel(_descriptor(entry=0xC00, wg_x=1)), "gfx942"))
    assert ast.unparse(kernel.args) == ""
    # With it and without arguments: one word, so that the address is asked for.
    kernel, _ = _kernel_of(tool.write_py(_small_kernel(metadata={}), "gfx942"))
    assert ast.unparse(kernel.args) == "pad_0: fx.Int32"
    # Types by size: 8, 4 and 1 bytes.
    sizes = {
        ".args": [{".name": "p", ".offset": 0, ".size": 8}, {".name": "b", ".offset": 8, ".size": 5}],
        ".kernarg_segment_size": 13,
    }
    kernel, _ = _kernel_of(tool.write_py(_small_kernel(metadata=sizes), "gfx942"))
    assert ast.unparse(kernel.args) == "p: fx.Int64, b_8: fx.Int32, b_12: fx.Int8"
    # The largest work-group as the attribute the front end has for it; a required one as the kernel's block size.
    flat = tool.write_py(_small_kernel(metadata={".max_flat_workgroup_size": 96}), "gfx942")
    assert 'kernel = k(*zeros, value_attrs={"rocdl.flat_work_group_size": "1,96"})\n' in flat
    assert "flyc.compile(launch, 96, compile_only=True)" in flat
    reqd = tool.write_py(_small_kernel(metadata={".reqd_workgroup_size": [2, 3, 4]}), "gfx942")
    assert '@flyc.kernel(name="k", known_block_size=[2, 3, 4])\n' in reqd and "block=(2, 3, 4)" in reqd
    assert "threads" not in reqd and "value_attrs" not in reqd and "flyc.compile(launch, compile_only=True)" in reqd
    # A symbol that is no Python name keeps its spelling as the kernel's name.
    odd = _small_kernel()
    odd.func = odd.func._replace(name="9.k")
    kernel, _ = _kernel_of(tool.write_py(odd, "gfx942"))
    assert kernel.name == "kernel_9_k" and ast.unparse(kernel.decorator_list[0]) == "flyc.kernel(name='9.k')"


# --------------------------------------------------------------------------------------------------
# Plain Python: the verdict


def _result(bytes_same=True, descriptor=0, note=0, counts=0, launch=(), count=(2, 2), findings=None):
    result = {
        "bytes": (bytes_same, 8, 8),
        "code": (b"\1\2\3\4\5\6\7\x08", b"\1\2\3\4\5\6\7\x08" if bytes_same else b"\1\2\3\0\5\6\7\0"),
        "count": count,
        "descriptor": [("f", 0, 1)] * descriptor,
        "launch": list(launch),
        "note": [("k", 0, 1)] * note,
        "counts": [(".sgpr_count", 8, 16)] * counts,
        "notes": [],
    }
    if findings is not None:
        result["region"] = {"findings": [{"kind": kind} for kind in findings]}
    return result


@pytest.mark.l0_backend_agnostic
def test_the_verdict_names_every_part_and_the_identity_follows_the_bytes():
    for bytes_same in (True, False):
        for descriptor in (0, 2):
            for note in (0, 3):
                for counts in (0, 1):
                    result = _result(bytes_same, descriptor, note, counts)
                    verdict = tool.status(result)
                    if bytes_same and not (descriptor or note or counts):
                        assert verdict == "same"
                        continue
                    assert verdict == "; ".join(
                        [
                            "bytes " + ("same" if bytes_same else "differ"),
                            "descriptor " + (f"differs ({descriptor})" if descriptor else "same"),
                            "note " + (f"differs ({note})" if note else "same"),
                            "note counts " + (f"differ ({counts})" if counts else "same"),
                        ]
                    )
                    assert tool.identical(result) is bytes_same
                    assert tool.identity(result) == (
                        "instruction identity: same" if bytes_same else "instruction identity: DIFFERENT (2 bytes of 8)"
                    )
    failed = {"failed": "llc failed", "detail": ["error: x"]}
    assert tool.status(failed) == "llc failed"
    assert not tool.identical(failed) and tool.identity(failed) is None
    assert tool.identity(None) is None
    # A rebuilt kernel of another length: the missing bytes differ too.
    longer = dict(_result(False), code=(b"\1\2\3\4", b"\1\2\3\4\0\0\0\0"))
    assert tool.identity(longer) == "instruction identity: DIFFERENT (4 bytes of 4)"


@pytest.mark.l0_backend_agnostic
def test_the_same_bytes_are_not_the_same_kernel_with_another_count_or_a_tail():
    """The number of instructions and the region report are asked on their own, whatever the bytes say."""
    assert tool.identical(_result(findings=["nop", "wait"]))
    count = _result(count=(4, 5))
    assert not tool.identical(count) and not tool.passed(count)
    assert tool.identity(count) == "instruction identity: DIFFERENT (5 instructions for 4)"
    # A kernel that does not end the program: LLVM emits the same bytes and says so in the report.
    tail = _result(findings=["nop", "tail"])
    assert not tool.identical(tail) and not tool.passed(tail)
    assert (
        tool.identity(tail) == "instruction identity: DIFFERENT (a tail finding: the kernel does not end the program)"
    )
    both = _result(False, count=(4, 5), findings=["tail"])
    assert tool.identity(both) == (
        "instruction identity: DIFFERENT (2 bytes of 8; 5 instructions for 4; a tail finding: the kernel does not "
        "end the program)"
    )


@pytest.mark.l0_backend_agnostic
def test_the_launch_state_has_a_line_and_one_switch_for_the_exit_status(monkeypatch):
    same, different = _result(), _result(descriptor=2, launch=["user_sgpr_count", "enable_sgpr_workgroup_info"])
    assert tool.launch_state(same) == "launch state: same"
    assert tool.launch_state(different) == "launch state: DIFFERENT (user_sgpr_count, enable_sgpr_workgroup_info)"
    assert tool.LAUNCH_STATE_DECIDES_EXIT is False
    assert tool.passed(same) and tool.passed(different) and tool.identical(different)
    monkeypatch.setattr(tool, "LAUNCH_STATE_DECIDES_EXIT", True)
    assert tool.passed(same) and not tool.passed(different) and tool.identical(different)
    assert not tool.passed(_result(False)) and not tool.passed({"failed": "llc failed"}) and not tool.passed(None)
    # Every enable bit and the fields that set the launch up; the size of the argument layout is not one.
    launch = [
        name for name in co.descriptor_fields(bytes(64)) if name.startswith("enable_") or name in tool.LAUNCH_FIELDS
    ]
    assert "kernarg_size" not in launch and "enable_sgpr_private_segment_size" in launch and len(launch) == 30
    assert {"user_sgpr_count", "float_round_mode_32", "accum_offset", "private_segment_fixed_size"} < set(launch)
    assert {"enable_ieee_mode", "enable_dx10_clamp", "enable_vgpr_workitem_id", tool.ENTRY} < set(launch)


@pytest.mark.l0_backend_agnostic
def test_the_report_has_identity_launch_state_reference_fields_and_findings():
    lifted = tool.Lifted(_function(_descriptor(entry=0xC00)))
    lifted.notes.append("what to know")
    result = _result(True, descriptor=1, counts=1, launch=["f"], count=(0, 0))
    result["always"] = 7
    result["descriptor"].append((tool.ENTRY, 0, 256))
    result["region"] = {
        "launch_registers": ["s[0:1]", "v0", "exec"],
        "undefined_reads": ["m0"],
        # Kinds in the order of the known ones; one the tool does not know and one without a kind behind them.
        "findings": [{"kind": k} for k in ("wait", "nop", "dcache", "nop", "vccz", "new", "fixup")] + [{}],
    }
    assert tool.report_text(lifted, result).splitlines() == [
        "k: 0 instructions, 4 bytes at 0x1000",
        "instruction identity: same",
        "launch state: DIFFERENT (f)",
        "note: what to know",
        "check: bytes same; descriptor differs (2); note same; note counts differ (1)",
        "other fields (reference):",
        "  descriptor: f: 0 -> 1",
        "  descriptor: kernel_code_entry_byte_offset (entry - symbol, rounded down to 256): 0 -> 256",
        "  note counts: .sgpr_count: 8 -> 16",
        "  note: left out: 7 differences that every rebuilt kernel has",
        "findings: 8 (nop 2, wait 1, vccz 1, dcache 1, ? 1, fixup 1, new 1)",
        "launch registers: s[0:1] v0 exec",
        "undefined reads: m0",
    ]
    assert tool.region_lines({"findings": [], "launch_registers": [], "undefined_reads": []}) == [
        "findings: 0",
        "launch registers: -",
        "undefined reads: -",
    ]
    # No line of the tool's own about registers: the two of the region report are the ones.
    assert "registers at launch" not in tool.report_text(lifted, result)
    equal = _result()
    equal["added"], equal["removed"] = [f"a{i}" for i in range(50)], ["r"]
    lines = tool.report_text(lifted, equal).splitlines()
    assert "  note counts: equal" in lines and "  added: a39" in lines and "  added: a40" not in lines
    lifted.problems.append("why")
    assert tool.report_text(lifted, None).splitlines()[1:] == ["note: what to know", "NOT LIFTED: why"]
    failed = tool.report_text(lifted, {"failed": "llc failed", "detail": ["error: x"]}).splitlines()
    assert failed[-2:] == ["check: llc failed", "  detail: error: x"]


@pytest.mark.l0_backend_agnostic
def test_the_note_is_compared_key_by_key_with_its_register_counts_apart():
    theirs = {
        ".name": "k",
        ".sgpr_count": 8,
        ".vgpr_count": 24,
        ".uniform_work_group_size": 1,
        ".args": [{".offset": 0, ".size": 8, ".address_space": "global"}],
    }
    ours = {
        ".name": "k",
        ".sgpr_count": 16,
        ".vgpr_count": 24,
        ".agpr_count": 0,
        ".uniform_work_group_size": True,
        ".args": [{".offset": 0, ".size": 8}, {".offset": 8, ".size": 4}],
    }
    a = _function(metadata=theirs, note={"amdhsa.version": [1, 2], "amdhsa.target": "t"})
    b = _function(metadata=ours, note={"amdhsa.version": [1, 2], "amdhsa.target": "u"})
    diffs, counts = tool.compare_note(a, b)
    assert counts == [(".sgpr_count", 8, 16), (".agpr_count", tool.ABSENT, 0)]
    assert diffs == [
        # 1 and True are not the same value
        (".uniform_work_group_size", 1, True),
        (".args[0].address_space", "global", tool.ABSENT),
        (".args[1]", tool.ABSENT, {".offset": 8, ".size": 4}),
        ("amdhsa.target", "t", "u"),
    ]
    assert tool.compare_note(a, a) == ([], [])


@pytest.mark.l0_backend_agnostic
def test_what_every_rebuilt_note_says_differently_is_told_from_a_real_difference():
    absent = tool.ABSENT
    always = [
        (".sgpr_spill_count", absent, 0),
        (".vgpr_spill_count", absent, 0),
        (".uses_dynamic_stack", absent, False),
        (".uniform_work_group_size", absent, 1),
        ("amdhsa.version", [1, 0], [1, 2]),
        ("amdhsa.target", absent, "amdgcn-amd-amdhsa-unknown-gfx942"),
        ("amdhsa.target", "amdgcn-amd-amdhsa--gfx942", "amdgcn-amd-amdhsa-unknown-gfx942"),
        (".args[0].value_kind", "global_buffer", "by_value"),
        (".args[0].address_space", "global", absent),
        (".args[12].actual_access", "read_only", absent),
        (".args[1].value_type", "i32", absent),
        (".args[1].is_const", True, absent),
        (".args[3].name", "pad", "pad_24"),
        (".args[0].name", "out", absent),
        (".args[2]", absent, {".name": "pad_12", ".offset": 12, ".size": 4, ".value_kind": "by_value"}),
        (".args[2]", absent, {".offset": 12, ".size": 4, ".value_kind": "by_value"}),
    ]
    real = [
        (".max_flat_workgroup_size", 256, 1024),
        (".kernarg_segment_size", 16, 12),
        (".kernarg_segment_align", 4, 8),
        (".args[1].offset", 8, 12),
        (".args[1].size", 4, 8),
        (".args[1].name", "n", "m"),
        (".args[2]", {".offset": 12, ".size": 4}, absent),
        (".args[2]", absent, {".name": "extra", ".offset": 12, ".size": 4}),
        (".sgpr_spill_count", 4, 0),
        (".uses_dynamic_stack", True, False),
        ("amdhsa.target", "amdgcn-amd-amdhsa--gfx942", "amdgcn-amd-amdhsa-unknown-gfx950"),
        (".wavefront_size", 64, 32),
    ]
    assert [diff for diff in always if not tool.always_differs(*diff)] == []
    assert [diff for diff in real if tool.always_differs(*diff)] == []


@pytest.mark.l0_backend_agnostic
def test_a_generated_file_that_ends_without_a_code_object_is_a_failed_check(tmp_path):
    """However the compile ends: a refusal of LLVM that ends the process, an exception, a silent exit."""
    script, built = tmp_path / "k.py", tmp_path / "k.hsaco"
    abort = "import os, sys\nsys.stderr.write('LLVM ERROR: the region is refused\\n' + 'frame\\n' * 8)\n"
    cases = [
        # The error of LLVM is in front of its stack dump, not among the last lines.
        (abort + "sys.stderr.flush()\nos.abort()\n", ["exit status -6", "LLVM ERROR: the region is refused"]),
        ("raise ValueError('refused by the front end')\n", ["exit status 1", "ValueError: refused by the front end"]),
        ("import sys\nsys.exit(3)\n", ["exit status 3", f"{script} wrote no code object"]),
        ("", ["exit status 0", f"{script} wrote no code object"]),
        # A part of a file, written before the compile failed; a file opened and never written.
        (
            "import sys\nopen(sys.argv[1], 'wb').write(b'a part')\nsys.exit(1)\n",
            ["exit status 1", f"{script} wrote no code object"],
        ),
        ("import sys\nopen(sys.argv[1], 'wb').close()\n", ["exit status 0", f"{script} wrote no code object"]),
        # The file of an earlier run is gone before the run, not only after it.
        (
            "import os, sys\nsys.exit(7 if os.path.exists(sys.argv[1]) else 5)\n",
            ["exit status 5", f"{script} wrote no code object"],
        ),
    ]
    for source, detail in cases:
        script.write_text(source)
        built.write_bytes(b"the code object of an earlier run")
        result = tool.check_py(_small_kernel(), str(script), {}, "gfx942", str(tmp_path), str(built))
        assert result == {"failed": "the FlyDSL kernel did not compile", "detail": detail}
        assert not built.exists() and not tool.passed(result) and tool.identity(result) is None


@pytest.mark.l0_backend_agnostic
def test_a_compile_of_the_ir_that_fails_is_a_failed_check(tmp_path):
    """llc is a script here: what counts is its exit status or an error line, and the error is the detail."""
    llc = tmp_path / "llc"
    cases = [
        ("echo 'warning: w' >&2; echo 'error: the region is refused' >&2; exit 1", ["error: the region is refused"]),
        ("echo 'error: said, with exit status 0' >&2; exit 0", ["error: said, with exit status 0"]),
        # No error line: the first lines of what it wrote.
        ("for n in 1 2 3 4 5 6 7; do echo line $n >&2; done; exit 1", [f"line {n}" for n in (1, 2, 3, 4, 5)]),
        ("exit 1", ["llc failed"]),
    ]
    for script, detail in cases:
        llc.write_text(f"#!/bin/sh\n{script}\n")
        llc.chmod(0o755)
        tools = {"llc": str(llc), "ld.lld": "/does/not/exist"}
        result = tool.check(
            _small_kernel(), str(tmp_path / "k.ll"), tools, "gfx942", str(tmp_path), str(tmp_path / "k")
        )
        assert result == {"failed": "llc failed", "detail": detail}
        assert tool.status(result) == "llc failed" and not tool.passed(result)


@pytest.mark.l0_backend_agnostic
def test_the_documentation_says_what_a_lift_without_a_check_is_worth():
    assert "A lift without --check verifies nothing" in tool.__doc__
    assert "exact" not in tool.__doc__ and "asm_inst" not in tool.__doc__


# --------------------------------------------------------------------------------------------------
# End to end: kernels assembled here, lifted, compiled again, compared

# Written for this test: a loop, a scalar load with its wait, a global load whose wait is left out
# ({wait} writes it), an AGPR, a store. 15 instructions.
KERNEL = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
\t.text
\t.globl\ttest_kernel
\t.p2align\t8
\t.type\ttest_kernel,@function
test_kernel:
\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\ts_load_dword s6, s[0:1], 0x8
\tv_lshlrev_b32_e32 v1, 2, v0
\ts_mov_b32 s7, 0
.Lloop:
\ts_add_u32 s7, s7, 1
\ts_cmp_lt_u32 s7, 4
\ts_cbranch_scc1 .Lloop
\ts_waitcnt lgkmcnt(0)
\tglobal_load_dword v2, v1, s[4:5]
\tv_add_u32_e32 v3, s6, v0
\tv_accvgpr_write_b32 a0, v3
{wait}\tv_add_u32_e32 v2, v2, v3
\tv_add_u32_e32 v2, s2, v2
\tglobal_store_dword v1, v2, s[4:5]
\ts_endpgm
.Lend:
\t.size\ttest_kernel, .Lend-test_kernel

\t.rodata
\t.p2align\t6
\t.amdhsa_kernel test_kernel
\t\t.amdhsa_kernarg_size 16
\t\t.amdhsa_user_sgpr_count {user_sgprs}
\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1
{preload}\t\t.amdhsa_system_sgpr_workgroup_id_x 1
\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr 24
\t\t.amdhsa_next_free_sgpr 8
\t\t.amdhsa_accum_offset 8
\t\t.amdhsa_reserve_vcc 0
\t.end_amdhsa_kernel

\t.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.target: amdgcn-amd-amdhsa--gfx942
amdhsa.kernels:
  - .name: test_kernel
    .symbol: test_kernel.kd
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: 8
    .vgpr_count: 24
    .agpr_count: 16
    .max_flat_workgroup_size: 256
    .args:
      - {{ .name: out, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }}
      - {{ .name: n, .offset: 8, .size: 4, .value_kind: by_value }}
...
\t.end_amdgpu_metadata
"""
NAME = "test_kernel"
WAIT = "\ts_waitcnt vmcnt(0)\n"
PRELOAD = "\t\t.amdhsa_user_sgpr_kernarg_preload_length 2\n"

# Written for this test: what the first kernel has none of. Signed 16-bit immediates with the sign bit set (and
# an unsigned one), a forward branch, an instruction with a tied operand (s_addk_i32), an LDS read and write,
# two MFMAs (an AGPR result that is also C; a VGPR result with another C), an instruction with an operand the
# encoding has no field for (v_add_i16), static LDS. 16 instructions.
SECOND = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
\t.text
\t.globl\tsecond_kernel
\t.p2align\t8
\t.type\tsecond_kernel,@function
second_kernel:
\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\ts_movk_i32 s9, 0xfffd
\ts_cmpk_lt_i32 s9, 0xff80
\ts_cbranch_scc0 .Lskip
\ts_addk_i32 s9, 0xfffe
\ts_mulk_i32 s9, 0xfff0
\ts_cmovk_i32 s9, 0x8000
\ts_cmpk_eq_u32 s9, 0xfffd
.Lskip:
\tv_mov_b32_e32 v1, 0
\tds_read_b64 v[2:3], v1 offset:16
\ts_waitcnt lgkmcnt(0)
\tv_mfma_f32_4x4x1_16b_f32 a[0:3], v2, v3, a[0:3]
\tv_mfma_f32_16x16x16_f16 v[4:7], v[2:3], v[2:3], v[8:11]
\tv_add_i16 v12, v2, v3
\tds_write_b32 v1, v12 offset:4
\ts_endpgm
.Lend:
\t.size\tsecond_kernel, .Lend-second_kernel

\t.rodata
\t.p2align\t6
\t.amdhsa_kernel second_kernel
\t\t.amdhsa_kernarg_size 8
\t\t.amdhsa_group_segment_fixed_size 64
\t\t.amdhsa_user_sgpr_count 2
\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1
\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr 24
\t\t.amdhsa_next_free_sgpr 16
\t\t.amdhsa_accum_offset 16
\t\t.amdhsa_reserve_vcc 0
\t.end_amdhsa_kernel

\t.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.target: amdgcn-amd-amdhsa--gfx942
amdhsa.kernels:
  - .name: second_kernel
    .symbol: second_kernel.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 64
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: 16
    .vgpr_count: 24
    .agpr_count: 8
    .max_flat_workgroup_size: 64
    .args:
      - { .name: out, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
...
\t.end_amdgpu_metadata
"""

# Written for this test: two instructions, and a descriptor that asks for what {ask} says.
TINY = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
\t.text
\t.globl\ttiny_kernel
\t.p2align\t8
\t.type\ttiny_kernel,@function
tiny_kernel:
\tv_mov_b32_e32 v1, v0
\ts_endpgm
.Lend:
\t.size\ttiny_kernel, .Lend-tiny_kernel

\t.rodata
\t.p2align\t6
\t.amdhsa_kernel tiny_kernel
\t\t.amdhsa_kernarg_size 16
{ask}\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr 8
\t\t.amdhsa_next_free_sgpr 8
\t\t.amdhsa_accum_offset 8
\t\t.amdhsa_reserve_vcc 0
\t.end_amdhsa_kernel

\t.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.target: amdgcn-amd-amdhsa--gfx942
amdhsa.kernels:
  - .name: tiny_kernel
    .symbol: tiny_kernel.kd
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: 8
    .vgpr_count: 8
    .max_flat_workgroup_size: 256
    .args:
      - {{ .name: out, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }}
      - {{ .name: n, .offset: 8, .size: 4, .value_kind: by_value }}
...
\t.end_amdgpu_metadata
"""
POINTER = "\t\t.amdhsa_user_sgpr_count 2\n\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1\n"


def _llvm_tools():
    """(tools, linker, why not): the tools as the tool finds them ($MLIR_PATH, else PATH), the linker of that
    install, else ld.lld on PATH, else ROCm's."""
    tools = tool.find_tools(None)
    found = {}
    for name in ("llc", "llvm-mc", "llvm-objdump"):
        path = tools[name] if os.path.isabs(tools[name]) else shutil.which(tools[name])
        if not path or not os.path.exists(path):
            return None, None, f"{name} not found ($MLIR_PATH unset or without it, and not on PATH)"
        found[name] = path
    candidates = [tools["ld.lld"], shutil.which("ld.lld"), "/opt/rocm/llvm/bin/ld.lld"]
    linker = next((p for p in candidates if p and os.path.isabs(p) and os.path.exists(p)), None)
    if linker is None:
        return None, None, "ld.lld not found"
    found["ld.lld"] = linker
    return found, linker, ""


TOOLS, LINKER, WHY = _llvm_tools()
needs_llvm = pytest.mark.skipif(TOOLS is None, reason=f"needs the LLVM tools with the none level: {WHY}")


def end_to_end(test):
    """The marks of a test that compiles for gfx942 with llc (no device), skipped without the tools."""
    return needs_llvm(pytest.mark.rocm_lower(pytest.mark.l1b_target_dialect(test)))


@pytest.fixture(scope="module")
def llvm(tmp_path_factory):
    """The tools and the instruction list; skips if llc has no none level (no list written)."""
    work = tmp_path_factory.mktemp("asm2raw")
    listing = work / "machine-op-list-gfx942.tsv"
    try:
        tool.make_list(TOOLS, "gfx942", str(listing))
    except (subprocess.CalledProcessError, RuntimeError, OSError) as err:
        pytest.skip(f"llc has no none level (fly.mir.raw): {err}")
    return {"tools": TOOLS, "list": str(listing), "work": work}


def _assemble(llvm, path: Path, source: str, link=True, arch="gfx942") -> Path:
    """``source`` assembled into the relocatable object ``path``, or linked into the code object ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".s").write_text(source)
    obj = path.with_suffix(".o") if link else path
    mc = [llvm["tools"]["llvm-mc"], "-triple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-filetype=obj"]
    subprocess.run(mc + [str(path.with_suffix(".s")), "-o", str(obj)], check=True, capture_output=True)
    if link:
        subprocess.run([LINKER, "-shared", str(obj), "-o", str(path)], check=True, capture_output=True)
    return path


def _build(llvm, path: Path, wait="", preload=False) -> Path:
    """The first kernel assembled and linked into the code object ``path``."""
    source = KERNEL.format(wait=wait, user_sgprs=4 if preload else 2, preload=PRELOAD if preload else "")
    return _assemble(llvm, path, source)


def _lift(llvm, code_object: Path, out: Path, *extra, name=NAME, emit="ll"):
    """(exit status, report text of the kernel ``name``) of the tool run on ``code_object``."""
    argv = [str(code_object), "--out", str(out), "--lld", LINKER, "--oplist", llvm["list"], "--emit", emit, *extra]
    rc = tool.main(argv)
    return rc, (out / f"{name}.report.txt").read_text()


def _patched(src: Path, dst: Path, offset: int, fmt: str, change) -> Path:
    """A copy of the code object with one word of the kernel descriptor changed."""
    data = bytearray(src.read_bytes())
    elf = co.Elf(bytes(data))
    (kd,) = [s for s in elf.symbols if s.name == NAME + ".kd" and s.type == 1]
    section = elf.sections[kd.shndx]
    at = section.offset + kd.value - section.addr + offset
    (value,) = struct.unpack_from(fmt, data, at)
    struct.pack_into(fmt, data, at, change(value))
    dst.write_bytes(bytes(data))
    return dst


def _kernel(path: Path, name=NAME):
    (func,) = [f for f in co.functions(co.Elf(path.read_bytes())) if f.name == name]
    return func


@pytest.fixture(scope="module")
def lifted(llvm):
    """The kernel (with its wait left out) lifted and checked: code object, outputs, exit status, report."""
    work = llvm["work"]
    original = _build(llvm, work / "original.co")
    out = work / "out"
    rc, report = _lift(llvm, original, out, "--check")
    return {"original": original, "out": out, "rc": rc, "report": report}


@end_to_end
def test_the_lifted_kernel_is_rebuilt_with_identical_instruction_bytes(lifted):
    report = lifted["report"].splitlines()
    assert report[0] == f"{NAME}: 15 instructions, 80 bytes at {_kernel(lifted['original']).addr:#x}"
    assert report[1:3] == ["instruction identity: same", "launch state: same"]
    original, rebuilt = _kernel(lifted["original"]), _kernel(lifted["out"] / f"{NAME}.hsaco")
    assert rebuilt.code == original.code
    theirs, ours = co.descriptor_fields(original.descriptor), co.descriptor_fields(rebuilt.descriptor)
    for field in ("accum_offset", "granulated_workitem_vgpr_count", "granulated_wavefront_sgpr_count"):
        assert ours[field] == theirs[field], field
    # What every rebuilt note says differently is left out: the note is the original's, the descriptor too.
    # The note's own register count never is (LLVM writes the granule): reference only, the exit status is 0.
    assert "check: bytes same; descriptor same; note same; note counts differ (1)" in report
    assert report[report.index("other fields (reference):") + 1] == "  note counts: .sgpr_count: 8 -> 16"
    assert "  note: left out: 7 differences that every rebuilt kernel has" in report
    assert not any(line.startswith("registers at launch") for line in report)
    assert lifted["rc"] == 0


@end_to_end
def test_the_ll_is_one_raw_call_with_the_attributes_of_both_llvm_states(lifted):
    text = (lifted["out"] / f"{NAME}.ll").read_text()
    body = re.search(r"define amdgpu_kernel void @test_kernel\(.*\) #0 \{\n(.*?)\n\}", text, re.S).group(1)
    assert body.splitlines() == ["  call void @llvm.amdgcn.fly.mir.raw(metadata !0)", "  ret void"]
    fields = co.descriptor_fields(_kernel(lifted["original"]).descriptor)
    sgprs = 8 * (fields["granulated_wavefront_sgpr_count"] + 1)
    attrs = re.search(r"attributes #0 = \{ (.*) \}", text).group(1)
    for attr in (
        '"amdgpu-fly-mir-raw-vgprs"="8"',
        '"amdgpu-fly-mir-raw-agprs"="16"',
        f'"amdgpu-fly-mir-raw-sgprs"="{sgprs}"',
        '"amdgpu-fly-mir-raw-ids"="x/x"',
        # No other input: said to an LLVM that reads the list, and to one that reads the amdgpu-no-* attributes.
        '"amdgpu-fly-mir-raw-inputs"=""',
        '"amdgpu-no-dispatch-ptr" "amdgpu-no-queue-ptr" "amdgpu-no-dispatch-id"',
    ):
        assert attr in attrs
    assert not (lifted["out"] / f"{NAME}.py").exists()


@end_to_end
def test_the_missing_wait_is_a_finding_and_the_written_one_is_not(lifted, llvm):
    report = lifted["report"].splitlines()
    assert (lifted["out"] / f"{NAME}.region.json").exists()
    assert "findings: 1 (wait 1)" in report
    assert "launch registers: s[0:2] v0 exec" in report and "undefined reads: -" in report

    written = _build(llvm, llvm["work"] / "written.co", wait=WAIT)
    rc, text = _lift(llvm, written, llvm["work"] / "written", "--check")
    (findings,) = [line for line in text.splitlines() if line.startswith("findings: ")]
    assert rc == 0 and "instruction identity: same" in text
    assert "wait" not in findings, findings


@end_to_end
def test_a_changed_instruction_is_named_and_fails(lifted, llvm):
    work = llvm["work"] / "changed"
    work.mkdir()
    text = (lifted["out"] / f"{NAME}.ll").read_text()
    assert text.count('!{!"S_MOV_B32", !"s7", i64 0}') == 1
    ll = work / "changed.ll"
    ll.write_text(text.replace('!{!"S_MOV_B32", !"s7", i64 0}', '!{!"S_MOV_B32", !"s7", i64 3}'))
    llc = [llvm["tools"]["llc"], "-mtriple=amdgcn-amd-amdhsa", "-mcpu=gfx942", "-amdgpu-fly-machine-op"]
    subprocess.run(
        llc + ["-amdgpu-fly-mir-fixes", "-O3", "-filetype=obj", str(ll), "-o", str(work / "c.o")],
        check=True,
        capture_output=True,
    )
    subprocess.run([LINKER, "-shared", str(work / "c.o"), "-o", str(work / "c.hsaco")], check=True)
    rc, report = _lift(llvm, lifted["original"], work / "out", "--func", NAME, "--compare", str(work / "c.hsaco"))
    lines = report.splitlines()
    assert lines[1:3] == ["instruction identity: DIFFERENT (1 bytes of 80)", "launch state: same"]
    assert next(line for line in lines if line.startswith("check: ")).startswith("check: bytes differ;")
    assert "  removed: s_mov_b32 s7, 0" in lines and "  added: s_mov_b32 s7, 3" in lines
    # A comparison writes no kernel, and has no region report to give findings from.
    assert not list((work / "out").glob("*.ll")) and not any(line.startswith("findings") for line in lines)
    assert rc == 1


@end_to_end
def test_a_changed_launch_field_is_named_and_the_switch_decides_the_exit_status(lifted, llvm, monkeypatch):
    work = llvm["work"] / "field"
    work.mkdir()
    # float_round_mode_32: bits 12-13 of compute_pgm_rsrc1, byte 48.
    rebuilt = _patched(lifted["out"] / f"{NAME}.hsaco", work / "round.hsaco", 48, "<I", lambda w: w | 1 << 12)
    rc, report = _lift(llvm, lifted["original"], work / "out", "--func", NAME, "--compare", str(rebuilt))
    lines = report.splitlines()
    assert lines[1:3] == ["instruction identity: same", "launch state: DIFFERENT (float_round_mode_32)"]
    assert "  descriptor: float_round_mode_32: 0 -> 1" in lines
    assert lines.index("other fields (reference):") < lines.index("  descriptor: float_round_mode_32: 0 -> 1")
    assert rc == 0
    monkeypatch.setattr(tool, "LAUNCH_STATE_DECIDES_EXIT", True)
    assert _lift(llvm, lifted["original"], work / "out", "--func", NAME, "--compare", str(rebuilt)) == (1, report)
    # kernarg_size (byte 8) is the size of the layout and no launch state; an entry rounded to another 256 bytes is.
    size = _patched(lifted["out"] / f"{NAME}.hsaco", work / "size.hsaco", 8, "<I", lambda w: w + 4)
    rc, report = _lift(llvm, lifted["original"], work / "out", "--func", NAME, "--compare", str(size))
    assert rc == 0 and "launch state: same" in report and "  descriptor: kernarg_size: 16 -> 20" in report
    entry = _patched(lifted["out"] / f"{NAME}.hsaco", work / "entry.hsaco", 16, "<q", lambda e: e + 256)
    rc, report = _lift(llvm, lifted["original"], work / "out", "--func", NAME, "--compare", str(entry))
    assert rc == 1 and "launch state: DIFFERENT (kernel_code_entry_byte_offset)" in report
    assert "  descriptor: kernel_code_entry_byte_offset (entry - symbol, rounded down to 256): 0 -> 256" in report


@end_to_end
def test_an_argument_preload_descriptor_is_not_lifted(llvm):
    original = _build(llvm, llvm["work"] / "preload.co", preload=True)
    rc, report = _lift(llvm, original, llvm["work"] / "preload", "--check")
    assert "NOT LIFTED: the kernel descriptor has the hardware load 2 words of arguments" in report
    assert "instruction identity" not in report and rc == 1


@end_to_end
def test_an_entry_128_bytes_behind_the_symbol_is_lifted_with_the_note(lifted, llvm):
    work = llvm["work"]
    copy = _patched(lifted["original"], work / "entry128.co", 16, "<q", lambda e: e + 128)
    rc, report = _lift(llvm, copy, work / "entry128", "--check")
    assert "not aligned; rounded down to 256 bytes" in report and "it is the symbol" in report
    assert "NOT LIFTED" not in report and "instruction identity: same\nlaunch state: same\n" in report
    assert "  note: kernel_code_entry_byte_offset: the original enters at the symbol + 128" in report
    assert rc == 0


@end_to_end
def test_an_aligned_entry_that_is_not_the_symbol_is_not_lifted(lifted, llvm):
    work = llvm["work"]
    copy = _patched(lifted["original"], work / "entry256.co", 16, "<q", lambda e: e + 256)
    rc, report = _lift(llvm, copy, work / "entry256", "--check")
    assert re.search(r"NOT LIFTED: .*rounded down to 256 bytes, 0x[0-9a-f]+, it is not the symbol", report)
    assert not (work / "entry256" / f"{NAME}.ll").exists() and rc == 1


@end_to_end
def test_a_second_kernel_with_mfma_lds_signed_immediates_and_a_forward_branch_comes_back(llvm):
    work = llvm["work"] / "second"
    original = _assemble(llvm, work / "second.co", SECOND)
    rc, report = _lift(llvm, original, work / "out", "--check", name="second_kernel")
    lines = report.splitlines()
    assert lines[:3] == [
        f"second_kernel: 16 instructions, 88 bytes at {_kernel(original, 'second_kernel').addr:#x}",
        "instruction identity: same",
        "launch state: same",
    ]
    assert rc == 0 and "undefined reads: v[8:11] a[0:3]" in lines
    assert (
        _kernel(work / "out" / "second_kernel.hsaco", "second_kernel").code == _kernel(original, "second_kernel").code
    )
    body = re.search(r"^!1 = !\{(.*)\}$", (work / "out" / "second_kernel.ll").read_text(), re.M).group(1)
    label = re.search(r'!\{!"S_CBRANCH_SCC0", !"(L_[0-9a-f]+)"\}', body).group(1)
    for written in (
        # The signed 16-bit immediates as the numbers they mean; the unsigned one as its bits.
        '!{!"S_MOVK_I32", !"s9", i64 -3}',
        '!{!"S_CMPK_LT_I32", !"s9", i64 -128}',
        '!{!"S_CMOVK_I32", !"s9", i64 -32768}',
        '!{!"S_CMPK_EQ_U32", !"s9", i64 65533}',
        # The operand the assembler leaves out, the old value of the result, is written again.
        '!{!"S_ADDK_I32", !"s9", !"s9", i64 -2}',
        '!{!"S_MULK_I32", !"s9", !"s9", i64 -16}',
        # The label behind the branch to it.
        f'!{{!"S_CMPK_EQ_U32", !"s9", i64 65533}}, !"{label}", !{{!"V_MOV_B32_e32", !"v1", i64 0}}',
        # The LDS forms that do not read M0; the MFMA forms that take C as written.
        '!{!"DS_READ_B64_gfx9", !"v[2:3]", !"v1", i64 16, i64 0}',
        '!{!"DS_WRITE_B32_gfx9", !"v1", !"v12", i64 4, i64 0}',
        '!{!"V_MFMA_F32_4X4X1F32_e64", !"a[0:3]", !"v2", !"v3", !"a[0:3]", i64 0, i64 0, i64 0}',
        '!{!"V_MFMA_F32_16X16X16F16_vgprcd_e64", !"v[4:7]", !"v[2:3]", !"v[2:3]", !"v[8:11]", i64 0, i64 0, i64 0}',
        # The modifier fields the encoding does not have are 0.
        '!{!"V_ADD_I16_e64", !"v12", i64 0, !"v2", i64 0, !"v3", i64 0, i64 0}',
    ):
        assert written in body, written
    attrs = re.search(r"attributes #0 = \{ (.*) \}", (work / "out" / "second_kernel.ll").read_text()).group(1)
    assert '"amdgpu-lds-size"="64"' in attrs and '"amdgpu-flat-work-group-size"="1,64"' in attrs


@end_to_end
def test_a_kernel_cut_short_is_never_the_same(llvm, lifted):
    """A size that ends early, a function symbol inside the kernel, a kernel without its end."""
    work = llvm["work"] / "short"
    source = KERNEL.format(wait="", user_sgprs=2, preload="")
    inside = "\t.type\tinner,@function\ninner:\n\ts_waitcnt lgkmcnt(0)\n"
    cases = {
        "size": (source.replace(".Lend-test_kernel", "16"), "s_load_dword s6, s[0:1], 0x8"),
        "symbol": (source.replace("\ts_waitcnt lgkmcnt(0)\n", inside), "s_cbranch_scc1 65533"),
        "end": (source.replace("\ts_endpgm\n", ""), "global_store_dword v1, v2, s[4:5]"),
    }
    for case, (changed, last) in cases.items():
        assert changed != source
        original = _assemble(llvm, work / f"{case}.co", changed)
        rc, report = _lift(llvm, original, work / case, "--check")
        assert f"NOT LIFTED: the last instruction, {last!r} at " in report, (case, report)
        assert "does not end the program" in report and "instruction identity" not in report and rc == 1
        assert not (work / case / f"{NAME}.ll").exists() and not (work / case / f"{NAME}.hsaco").exists()
    # The part behind the symbol has no descriptor of its own.
    assert (work / "symbol" / "inner.report.txt").read_text() == (
        "inner: not a kernel (a function symbol without a kernel descriptor): not lifted\n"
    )
    # Were the kernel without its end compiled all the same: LLVM ends the program behind it, which is the
    # whole kernel as rebuilt. Its first bytes are the cut one's; the length and the count are not.
    cut = _kernel(work / "end.co")
    bounds = tool.objdump_bounds(TOOLS["llvm-objdump"], str(work / "end.co"))
    short = tool.lift(cut, tool.decode(TOOLS["llvm-mc"], "gfx942", cut, bounds), tool.read_list(llvm["list"]))
    result = tool.compare(short, str(lifted["out"] / f"{NAME}.hsaco"), TOOLS)
    assert result["code"][1].startswith(result["code"][0]) and result["count"] == (14, 15)
    assert tool.identity(result) == "instruction identity: DIFFERENT (4 bytes of 76; 15 instructions for 14)"
    assert not tool.passed(result)


@end_to_end
def test_a_function_without_a_descriptor_is_named_and_not_lifted(llvm, capsys):
    work = llvm["work"] / "helper"
    source = KERNEL.format(wait="", user_sgprs=2, preload="")
    helper = "\t.type\thelper,@function\nhelper:\n\ts_mov_b32 s0, 0\n\ts_endpgm\n.Lhelper_end:\n\t.size\thelper, .Lhelper_end-helper\n\n\t.rodata\n"
    original = _assemble(llvm, work / "helper.co", source.replace("\n\t.rodata\n", "\n" + helper, 1))
    line = "helper: not a kernel (a function symbol without a kernel descriptor): not lifted\n"
    # Beside a kernel it is neither a success nor a failure; asked for alone, nothing was lifted.
    rc, report = _lift(llvm, original, work / "out", "--check", name="helper")
    assert (rc, report) == (0, line) and line in capsys.readouterr().out
    assert sorted(path.name for path in (work / "out").glob("helper*")) == ["helper.report.txt"]
    assert "instruction identity: same" in (work / "out" / f"{NAME}.report.txt").read_text()
    assert _lift(llvm, original, work / "alone", "--check", "--func", "helper", name="helper") == (1, line)


@end_to_end
def test_a_relocatable_object_is_refused_as_one(llvm):
    work = llvm["work"] / "relocatable"
    # The address of a table in another section, relative to the program counter: the linker fills it in.
    table = "\ts_getpc_b64 s[8:9]\n\ts_add_u32 s8, s8, table@rel32@lo+4\n\ts_addc_u32 s9, s9, table@rel32@hi+12\n"
    source = TINY.format(ask=POINTER).replace("\ts_endpgm\n", table + "\ts_endpgm\n")
    source = source.replace("\t.rodata\n", "\t.rodata\ntable:\n\t.long 7\n", 1)
    obj = _assemble(llvm, work / "tiny.o", source, link=False)
    rc, report = _lift(llvm, obj, work / "out", "--check", name="tiny_kernel")
    assert rc == 1 and "instruction identity" not in report
    assert report.splitlines()[1] == (
        "NOT LIFTED: the code object has 2 relocations against .text (a relocatable object, not a linked one): "
        "its code is not final"
    )
    assert not (work / "out" / "tiny_kernel.ll").exists()
    # A linked kernel that reads the program counter comes back; that what it addresses from there is not at
    # that distance any more is the note.
    reads_pc = "\ts_getpc_b64 s[8:9]\n\ts_add_u32 s8, s8, 0x1234\n\ts_endpgm\n"
    linked = _assemble(llvm, work / "tiny.co", TINY.format(ask=POINTER).replace("\ts_endpgm\n", reads_pc))
    rc, report = _lift(llvm, linked, work / "linked", "--check", name="tiny_kernel")
    lines = report.splitlines()
    assert rc == 0 and lines[1:3] == ["instruction identity: same", "launch state: same"]
    assert lines[3].startswith("note: reads the program counter ('s_getpc_b64 s[8:9]' at ")


@end_to_end
def test_without_arch_the_kernel_is_lifted_for_the_architecture_its_elf_flags_name(llvm):
    """A gfx950 and a gfx942 code object, no --arch: the instruction list, the IR, the FlyDSL kernel and the
    check are of the processor the flags name. Flags that name none take the one --arch names."""
    work = llvm["work"] / "arch"
    for arch in ("gfx950", "gfx942"):
        source = TINY.format(ask=POINTER).replace("gfx942", arch)
        original = _assemble(llvm, work / f"{arch}.co", source, arch=arch)
        out = work / arch
        assert tool.main([str(original), "--out", str(out), "--lld", LINKER, "--check"]) == 0
        assert "instruction identity: same" in (out / "tiny_kernel.report.txt").read_text()
        assert f'"target-cpu"="{arch}"' in (out / "tiny_kernel.ll").read_text()
        assert f'ARCH = "{arch}"' in (out / "tiny_kernel.py").read_text()
        assert [p.name for p in out.glob("machine-op-list-*")] == [f"machine-op-list-{arch}.tsv"]
    data = bytearray(original.read_bytes())
    struct.pack_into("<I", data, 0x30, 0)  # e_flags
    nameless = work / "nameless.co"
    nameless.write_bytes(bytes(data))
    rc, report = _lift(llvm, nameless, work / "nameless", "--check", "--arch", "gfx942", name="tiny_kernel")
    assert rc == 0 and "instruction identity: same" in report


@end_to_end
def test_bytes_llvm_would_not_write_again_are_not_lifted(llvm):
    """A bit set in a field the instruction does not use, a constant in a literal that has an inline encoding:
    no text gives these bytes back."""
    work = llvm["work"] / "bytes"
    odd = "\t.long 0xD29E0004, 0x00060702\n\t.long 0x7e0402ff, 0x00000001\n"
    source = TINY.format(ask=POINTER).replace("\ts_endpgm\n", odd + "\ts_endpgm\n")
    original = _assemble(llvm, work / "odd.co", source)
    at = _kernel(original, "tiny_kernel").addr
    rc, report = _lift(llvm, original, work / "out", "--check", name="tiny_kernel")
    assert rc == 1 and report.splitlines()[1:] == [
        f"NOT LIFTED: {at + 4:#x}: 'v_add_i16 v4, v2, v3' is not encoded the way LLVM encodes it",
        f"NOT LIFTED: {at + 12:#x}: 'v_mov_b32_e32 v2, lit(0x1)' keeps a constant in a literal that has an inline "
        "encoding",
    ]


@end_to_end
def test_a_descriptor_that_asks_for_more_than_the_kernel_can_is_a_launch_state_difference(llvm):
    work = llvm["work"] / "launch"
    asks = {
        "group_info": ("\t\t.amdhsa_system_sgpr_workgroup_info 1\n", "enable_sgpr_workgroup_info"),
        "private": (
            "\t\t.amdhsa_private_segment_fixed_size 64\n\t\t.amdhsa_enable_private_segment 1\n",
            "private_segment_fixed_size, enable_private_segment",
        ),
        "rounding": ("\t\t.amdhsa_float_round_mode_32 1\n", "float_round_mode_32"),
    }
    for case, (ask, fields) in asks.items():
        original = _assemble(llvm, work / f"{case}.co", TINY.format(ask=POINTER + ask))
        rc, report = _lift(llvm, original, work / case, "--check", name="tiny_kernel")
        assert report.splitlines()[1:3] == ["instruction identity: same", f"launch state: DIFFERENT ({fields})"], case
        assert rc == 0
    # Asked for and given: the ids of all axes, the dispatch pointer, the queue pointer, the dispatch id.
    ids = "".join(f"\t\t.amdhsa_system_sgpr_workgroup_id_{axis} 1\n" for axis in "xyz") + (
        "\t\t.amdhsa_user_sgpr_count 8\n\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1\n\t\t.amdhsa_user_sgpr_dispatch_ptr 1\n"
        "\t\t.amdhsa_user_sgpr_queue_ptr 1\n\t\t.amdhsa_user_sgpr_dispatch_id 1\n"
    )
    original = _assemble(llvm, work / "ids.co", TINY.format(ask=ids).replace("workitem_id 0", "workitem_id 2"))
    rc, report = _lift(llvm, original, work / "ids", "--check", name="tiny_kernel")
    assert rc == 0 and report.splitlines()[1:3] == ["instruction identity: same", "launch state: same"]
    attrs = re.search(r"attributes #0 = \{ (.*) \}", (work / "ids" / "tiny_kernel.ll").read_text()).group(1)
    assert (
        '"amdgpu-fly-mir-raw-ids"="xyz/xyz" "amdgpu-fly-mir-raw-inputs"="dispatch-ptr,queue-ptr,dispatch-id"' in attrs
    )
    assert "amdgpu-no-" not in attrs.replace('"amdgpu-no-implicitarg-ptr"', "")


@end_to_end
def test_a_kernel_without_the_argument_pointer_gets_no_parameters(llvm):
    """Its note lists arguments all the same; a parameter would make LLVM load the pointer and move the ids."""
    work = llvm["work"] / "pointer"
    original = _assemble(llvm, work / "none.co", TINY.format(ask="\t\t.amdhsa_system_sgpr_workgroup_id_x 1\n"))
    fields = co.descriptor_fields(_kernel(original, "tiny_kernel").descriptor)
    assert (fields["enable_sgpr_kernarg_segment_ptr"], fields["user_sgpr_count"]) == (0, 0)
    rc, report = _lift(llvm, original, work / "out", "--check", name="tiny_kernel")
    assert rc == 0 and report.splitlines()[1:3] == ["instruction identity: same", "launch state: same"]
    assert "define amdgpu_kernel void @tiny_kernel() #0 {" in (work / "out" / "tiny_kernel.ll").read_text()
    # The size of the layout and the arguments of the note are the reference part, and differ.
    assert "  descriptor: kernarg_size: 16 -> 0" in report and "note differs" in report


@end_to_end
def test_the_names_picked_on_the_real_list_follow_the_rows(llvm):
    """Over every encoding of the list of gfx942: the picks that are not the first row or the shortest name."""
    table = tool.read_list(llvm["list"])
    content = lambda row: (
        row.operands,
        row.defs,
        row.reads,
        row.writes,
        row.flags,
        row.tied,
        row.not_encoded,
    )  # noqa: E731
    untied, later, reads = [], [], []
    for encoding, rows in table.items():
        if encoding.endswith("_gfx9") and encoding[: -len("_gfx9")] in table:
            continue  # reached through the encoding the assembler gives
        choice = tool.candidates(table, encoding)
        pick = choice[0]
        # Whatever the pick is not, another row of the same bytes is not either.
        assert not pick.tied or all(row.tied for row in choice), encoding
        assert "m0" not in pick.reads or all("m0" in row.reads for row in choice), encoding
        shortest = min(rows, key=lambda row: (len(row.name), row.name))
        if pick is rows[0] and pick is shortest:
            continue
        if pick.encoding != encoding:
            later.append(pick.name)
            assert content(pick)[:2] == content(rows[0])[:2] and set(rows[0].reads) - set(pick.reads) == {"m0"}
        elif rows[0].tied and not pick.tied:
            untied.append(pick.name)
            assert pick is shortest and all(row.tied for row in rows if row is not pick)
        elif content(pick) != content(rows[0]) or content(pick) != content(shortest):
            reads.append(pick.name)
        else:
            # Rows that say the same: the pick is the shortest name, which the list does not have first.
            assert pick is shortest and all(content(row) == content(pick) for row in rows), encoding
    # The LDS accesses, in the form that does not read M0; the MFMAs the list has the tied form of first.
    assert "DS_READ_B32_gfx9" in later and "DS_WRITE_B64_gfx9" in later and len(later) == 100
    assert all(name.startswith("DS_") and name.endswith("_gfx9") for name in later)
    assert "V_MFMA_F32_16X16X1F32_vgprcd_e64" in untied and all("MFMA" in name for name in untied) and len(untied) == 18
    assert reads == []
    first = lambda encoding: tool.candidates(table, encoding)[0].name  # noqa: E731
    assert first("V_MFMA_F32_16X16X1F32_gfx940_acd") == "V_MFMA_F32_16X16X1F32_e64"
    # The form that reads the mode register, and the form without an operand in front of the one with it (an
    # LLVM that does not have the form with an operand on this target lists the other alone).
    assert first("S_GETREG_B32_vi") == "S_GETREG_B32"
    wakeup = [row.name for row in tool.candidates(table, "S_WAKEUP_vi")]
    assert wakeup in (["S_WAKEUP"], ["S_WAKEUP", "S_WAKEUP_imm"])
    # A D16 buffer load: the row with the packed register is first. An LLVM that lists the unpacked form for this
    # target too has it behind the packed one only by the name, and the width of the register picks between them.
    d16 = tool.candidates(table, "BUFFER_LOAD_FORMAT_D16_XYZW_OFFEN_gfx90a")
    packed = {row.operands[0] for row in d16}
    assert d16[0].name == "BUFFER_LOAD_FORMAT_D16_XYZW_OFFEN" and d16[0].operands[0] == "AV_64_Align2"
    assert packed <= {"AV_64_Align2", "AV_128_Align2"}
    if "AV_128_Align2" in packed:
        given = [
            ("reg", "VGPR4_VGPR5_VGPR6_VGPR7"),
            ("reg", "VGPR1"),
            ("reg", "SGPR4_SGPR5_SGPR6_SGPR7"),
            ("reg", "SGPR8"),
        ]
        fit = min(
            (row for row in d16 if tool.complete(given, row)),
            key=lambda row: tool._misfit(tool.complete(given, row), row),
        )
        assert fit.operands[0] == "AV_128_Align2"


def _flydsl_route(llvm, original: Path, out: Path, name: str):
    """(exit status, report) of --emit py --check; skips where the FlyDSL at hand has no none level."""
    rc, report = _lift(llvm, original, out, "--check", name=name, emit="py")
    if "check: the FlyDSL kernel did not compile" in report:
        detail = [line for line in report.splitlines() if line.startswith("  detail: ")]
        why = detail[-1] if detail else report
        if "No module named" in why or "NotImplementedError" in why:
            pytest.skip(f'needs FlyDSL with compiler="none": {why.strip()}')
    return rc, report


@end_to_end
def test_the_flydsl_kernel_compiles_to_the_same_kernel(llvm):
    work = llvm["work"] / "flydsl"
    original = _build(llvm, work / "original.co")
    rc, report = _flydsl_route(llvm, original, work / "out", NAME)
    lines = report.splitlines()
    assert lines[1:3] == ["instruction identity: same", "launch state: same"], report
    assert "check: bytes same; descriptor same; note same; note counts differ (1)" in lines
    assert "findings: 1 (wait 1)" in lines and "launch registers: s[0:2] v0 exec" in lines and rc == 0
    produced = sorted(path.name for path in (work / "out").iterdir())
    assert produced == [f"{NAME}.hsaco", f"{NAME}.py", f"{NAME}.region.json", f"{NAME}.report.txt"]
    assert _kernel(work / "out" / f"{NAME}.hsaco").code == _kernel(original).code

    second = _assemble(llvm, work / "second.co", SECOND)
    rc, report = _flydsl_route(llvm, second, work / "second", "second_kernel")
    assert report.splitlines()[1:3] == ["instruction identity: same", "launch state: same"], report
    assert rc == 0 and "undefined reads: v[8:11] a[0:3]" in report

    # Without the argument pointer: no parameter in the kernel, and the same registers at launch.
    bare = _assemble(llvm, work / "bare.co", TINY.format(ask="\t\t.amdhsa_system_sgpr_workgroup_id_x 1\n"))
    rc, report = _flydsl_route(llvm, bare, work / "bare", "tiny_kernel")
    assert report.splitlines()[1:3] == ["instruction identity: same", "launch state: same"], report
    assert rc == 0 and "\ndef tiny_kernel():\n" in (work / "bare" / "tiny_kernel.py").read_text()


@end_to_end
def test_the_generated_files_hold_no_directory_of_the_machine(llvm, tmp_path):
    """The files a user keeps name the code object by file name: no directory of it, of --out, of the LLVM
    install or of the tree is in them, on either route. The region report is the compiler's and is left out."""
    original = _build(llvm, tmp_path / "in" / "deep" / "k.co")
    rc, report = _lift(llvm, original, tmp_path / "ll", "--check")
    assert rc == 0 and "instruction identity: same" in report, report
    outs = [tmp_path / "ll"]
    try:
        rc, report = _flydsl_route(llvm, original, tmp_path / "py", NAME)
        assert rc == 0 and "instruction identity: same" in report, report
        outs.append(tmp_path / "py")
    finally:
        machine = [str(tmp_path), str(TOOLS_DIR.parent), os.path.dirname(os.path.dirname(TOOLS["llc"]))]
        written = [p for out in outs for p in out.iterdir() if not p.name.endswith(".region.json")]
        assert {p.suffix for p in written} >= {".ll", ".txt", ".hsaco"}, written
        for p in written:
            data = p.read_bytes()
            assert not [d for d in machine if d.encode() in data], (p, [d for d in machine if d.encode() in data])


@pytest.mark.l0_backend_agnostic
def test_a_check_of_the_ir_without_a_linker_is_a_set_up_error_before_any_compile(tmp_path, monkeypatch, capsys):
    """No ld.lld in the install, none on PATH and no --lld: the tool says so and compiles nothing."""
    install = tmp_path / "llvm"
    (install / "bin").mkdir(parents=True)
    marker = tmp_path / "llc-ran"
    llc = install / "bin" / "llc"
    llc.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
    llc.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    code_object = tmp_path / "k.co"
    code_object.write_bytes(b"not read")
    argv = [str(code_object), "--out", str(tmp_path / "out"), "--llvm", str(install), "--check"]
    with pytest.raises(SystemExit) as stop:
        tool.main(argv)
    err = capsys.readouterr().err
    assert stop.value.code == 2 and "Traceback" not in err
    assert f"ld.lld, which is not in {install / 'bin'} and not on PATH: --lld names one" in err, err
    assert not marker.exists() and not (tmp_path / "out").exists()
    with pytest.raises(SystemExit) as stop:
        tool.main(argv + ["--lld", str(tmp_path / "no-such-lld")])
    assert stop.value.code == 2 and f"the linker {tmp_path / 'no-such-lld'} given with --lld is not found" in (
        capsys.readouterr().err
    )
    assert not marker.exists()
    # The FlyDSL route links nothing itself: it gets past the check, to the instruction list (empty here).
    code_object.write_bytes(_elf(b"\0" * 8, 0x1000, [("k", 0x1000, 0)], {}, {}, flags=0x4C))
    empty = tmp_path / "list.tsv"
    empty.write_text("")
    with pytest.raises(ValueError, match="holds no instruction"):
        tool.main(argv + ["--emit", "py", "--oplist", str(empty)])
    assert not marker.exists()


# --------------------------------------------------------------------------------------------------
# Bits that LLVM's encoding does not use: the scaled MFMA of gfx950

SCALED_MFMA = "V_MFMA_SCALE_F32_16X16X128_F8F6F4"
SCALED_NAME = "scaled_kernel"
GFX950 = ("--arch", "gfx950")

# Written for this test, for gfx950: three scaled MFMAs with different operands (an AGPR result that is also C,
# one more with a modifier the encoding has a bit for, a VGPR result) between two other instructions. No register
# the hardware loads at launch is read; the register counts of the note are the ones LLVM writes.
SCALED = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.text
\t.globl\tscaled_kernel
\t.p2align\t8
\t.type\tscaled_kernel,@function
scaled_kernel:
\tv_mov_b32_e32 v24, 0
\tv_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[8:15], v[16:23], a[0:3], v24, v25
\tv_mfma_scale_f32_16x16x128_f8f6f4 a[4:7], v[16:23], v[8:15], a[4:7], v25, v24 op_sel:[1,0,0]
\tv_mfma_scale_f32_16x16x128_f8f6f4 v[28:31], v[8:15], v[16:23], v[28:31], v26, v27 op_sel_hi:[0,1,0]
\ts_endpgm
.Lend:
\t.size\tscaled_kernel, .Lend-scaled_kernel

\t.rodata
\t.p2align\t6
\t.amdhsa_kernel scaled_kernel
\t\t.amdhsa_kernarg_size 8
\t\t.amdhsa_user_sgpr_count 2
\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1
\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr 40
\t\t.amdhsa_next_free_sgpr 16
\t\t.amdhsa_accum_offset 32
\t\t.amdhsa_reserve_vcc 0
\t.end_amdhsa_kernel

\t.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.target: amdgcn-amd-amdhsa--gfx950
amdhsa.kernels:
  - .name: scaled_kernel
    .symbol: scaled_kernel.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: 24
    .vgpr_count: 40
    .agpr_count: 8
    .max_flat_workgroup_size: 256
    .args:
      - { .name: out, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }
...
\t.end_amdgpu_metadata
"""


def _unused_note(count: int) -> str:
    return (
        f"note: {count} instructions have bits set that LLVM's encoding does not use "
        "(v_mfma_scale_f32_16x16x128_f8f6f4, bits 13 and 14 of the first word); LLVM writes 0 there"
    )


def _unused_words(count: int) -> str:
    return f"{count} words differ only in unused bits"


def _unused_check(count: int) -> str:
    return f"check: bytes same but for unused bits ({count} words); "


@pytest.mark.l0_backend_agnostic
def test_the_unused_bits_are_two_bits_of_the_first_word_of_the_scaled_mfma():
    assert tool.UNUSED_BITS == ((SCALED_MFMA, 0, 0x6000),)
    mask = bytes([0, 0x60]) + bytes(14)
    for form in ("_f8_f8_gfx940_acd", "_f4_f4_gfx940_vcd", ""):
        assert tool.unused_bits(SCALED_MFMA + form, 16) == mask
    # The MFMA without a scale, another instruction: no bit.
    assert tool.unused_bits("V_MFMA_F32_16X16X128_F8F6F4_f8_f8_gfx940_acd", 8) == bytes(8)
    assert tool.unused_bits("S_ENDPGM_vi", 4) == bytes(4)
    word = bytes([0x00, 0x08, 0xAC, 0xD3])
    for bits, only in ((0x20, True), (0x40, True), (0x60, True), (0x00, False), (0x80, False), (0x10, False)):
        assert tool.only_unused_differ(bytes([0x00, 0x08 | bits, 0xAC, 0xD3]), word, mask[:4]) is only, hex(bits)
    # A bit of the mask and one more, in the same byte or in another; bytes of another length.
    assert not tool.only_unused_differ(bytes([0x00, 0x38, 0xAC, 0xD3]), word, mask[:4])
    assert not tool.only_unused_differ(bytes([0x01, 0x28, 0xAC, 0xD3]), word, mask[:4])
    assert not tool.only_unused_differ(bytes([0x00, 0x28, 0xAC]), word, mask[:4])
    assert not tool.only_unused_differ(bytes([0x00, 0x28, 0xAC, 0xD3]), word, bytes(4))


def _scaled_lifted(*words):
    """A kernel of one 16-byte scaled MFMA per first word given, and s_endpgm, lifted: (lifted, its code)."""
    row = _row(SCALED_MFMA + "_f8_f8", encoding=SCALED_MFMA + "_f8_f8_gfx940_acd")
    code = b"".join(struct.pack("<I", word) + bytes(12) for word in words) + b"\0\0\x81\xbf"
    func = tool.Function("k", 0x1000, len(code), code, _descriptor(entry=0xC00), None, 0x400, {})
    insts = [
        tool.Inst(0x1000 + 16 * i, 16, code[16 * i : 16 * i + 16], "v_scaled", row.encoding, [], word == 0xD3AC0000)
        for i, word in enumerate(words)
    ]
    insts = [inst._replace(unused=not inst.canonical and not inst.raw[0] & 1) for inst in insts]
    insts.append(tool.Inst(0x1000 + 16 * len(words), 4, code[-4:], "s_endpgm", ENDPGM.encoding, [("imm", 0)], True))
    return tool.lift(func, insts, _table(row, ENDPGM)), code


@pytest.mark.l0_backend_agnostic
def test_an_instruction_that_differs_in_unused_bits_only_is_lifted_and_counted():
    lifted, _ = _scaled_lifted(0xD3AC0000, 0xD3AC2000, 0xD3AC6000)
    assert not lifted.problems and lifted.notes == [_unused_note(2)[len("note: ") :]]
    assert len(lifted.items) == 4 and [item.operands for item in lifted.items[:3]] == [[], [], []]
    assert tool.report_text(lifted, None).splitlines()[1:] == [_unused_note(2)]
    # None of them: no note. One that differs in another bit too: refused, and not counted.
    lifted, _ = _scaled_lifted(0xD3AC0000)
    assert not lifted.problems and not lifted.notes
    lifted, _ = _scaled_lifted(0xD3AC4000, 0xD3AC2001)
    assert lifted.problems == ["0x1010: 'v_scaled' is not encoded the way LLVM encodes it"]
    assert lifted.notes == [_unused_note(1)[len("note: ") :]]


@pytest.mark.l0_backend_agnostic
def test_the_comparison_takes_a_word_that_differs_in_unused_bits_only_as_the_same_and_counts_it():
    lifted, code = _scaled_lifted(0xD3AC2000, 0xD3AC6000, 0xD3AC4000, 0xD3AC0000)

    def rebuilt(*words, tail=b"\0\0\x81\xbf"):
        return b"".join(struct.pack("<I", word) + bytes(12) for word in words) + tail

    # Every word with 0 in the bits: the three that have them set are counted, and the code is the rebuilt one.
    ours = rebuilt(0xD3AC0000, 0xD3AC0000, 0xD3AC0000, 0xD3AC0000)
    assert tool.but_unused_bits(lifted, ours) == (ours, 3)
    # The bits as in the original: nothing to count. Set where the original has 0, or other ones of the two: counted.
    assert tool.but_unused_bits(lifted, code) == (code, 0)
    ours = rebuilt(0xD3AC2000, 0xD3AC6000, 0xD3AC2000, 0xD3AC6000)
    assert tool.but_unused_bits(lifted, ours) == (ours, 2)
    # One more bit in the word (the same byte, another byte): the word stays the original's, its bytes differ.
    ours = rebuilt(0xD3AC0800, 0xD3AC0001, 0xD3AC0000, 0xD3AC0000)
    compared, count = tool.but_unused_bits(lifted, ours)
    assert count == 1 and compared == code[:32] + ours[32:48] + code[48:]
    assert sum(a != b for a, b in zip(compared, ours)) == 3
    # The same bits in a word that is not the first of the instruction, and in another instruction: bytes that differ.
    ours = bytearray(code)
    ours[5] |= 0x60
    ours[65] |= 0x60
    assert tool.but_unused_bits(lifted, bytes(ours)) == (code, 0)
    # A rebuilt kernel that is shorter: the words it does not have are not compared.
    assert tool.but_unused_bits(lifted, rebuilt(0xD3AC0000)[:16]) == (rebuilt(0xD3AC0000)[:16] + code[16:], 1)


@pytest.mark.l0_backend_agnostic
def test_the_verdict_counts_the_words_that_differ_in_unused_bits_only():
    same = dict(_result(), unused=3)
    assert tool.identity(same) == f"instruction identity: same ({_unused_words(3)})"
    assert tool.status(same) == _unused_check(3)[len("check: ") :] + "descriptor same; note same; note counts same"
    assert tool.identical(same) and tool.passed(same)
    lines = tool.report_text(tool.Lifted(_function(_descriptor(entry=0xC00))), same).splitlines()
    assert lines[1] == f"instruction identity: same ({_unused_words(3)})" and lines[3].startswith(_unused_check(3))
    assert not any(line.startswith("  bytes:") for line in lines)
    # Other bytes differ: they are the bytes counted, the words are named beside them, and the kernel fails.
    different = dict(_result(False), unused=3)
    assert tool.identity(different) == f"instruction identity: DIFFERENT (2 bytes of 8; {_unused_words(3)})"
    assert tool.status(different).startswith("bytes differ; ") and not tool.passed(different)
    tail = dict(_result(findings=["tail"]), unused=1)
    assert tool.identity(tail) == (
        f"instruction identity: DIFFERENT (a tail finding: the kernel does not end the program; {_unused_words(1)})"
    )
    # No such word: every line as without the count.
    for result in (_result(), _result(False)):
        zero = dict(result, unused=0)
        assert tool.identity(zero) == tool.identity(result) and tool.status(zero) == tool.status(result)


@pytest.fixture(scope="module")
def scaled(llvm):
    """The gfx950 kernel as a code object, the instruction list of gfx950, where its three scaled MFMAs start."""
    work = llvm["work"] / "scaled"
    work.mkdir()
    listing = work / "machine-op-list-gfx950.tsv"
    try:
        tool.make_list(TOOLS, "gfx950", str(listing))
    except (subprocess.CalledProcessError, RuntimeError, OSError) as err:
        pytest.skip(f"llc has no none level (fly.mir.raw) for gfx950: {err}")
    source, obj, original = work / "scaled.s", work / "scaled.o", work / "scaled.co"
    source.write_text(SCALED)
    mc = [TOOLS["llvm-mc"], "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx950", "-filetype=obj"]
    subprocess.run(mc + [str(source), "-o", str(obj)], check=True, capture_output=True)
    subprocess.run([LINKER, "-shared", str(obj), "-o", str(original)], check=True, capture_output=True)
    func = _kernel(original, SCALED_NAME)
    bounds = tool.objdump_bounds(TOOLS["llvm-objdump"], str(original))
    insts = tool.decode(TOOLS["llvm-mc"], "gfx950", func, bounds)
    mfmas = [inst.addr - func.addr for inst in insts if inst.text.startswith("v_mfma_scale_f32_16x16x128_f8f6f4 ")]
    assert mfmas == [4, 20, 36] and func.size == 56
    return {"llvm": dict(llvm, list=str(listing)), "work": work, "original": original, "mfmas": mfmas}


def _flipped(src: Path, dst: Path, words: dict) -> Path:
    """A copy of the code object with bits flipped in 32-bit words of the kernel: {offset in the kernel: bits}."""
    data = bytearray(src.read_bytes())
    code = _kernel(src, SCALED_NAME).code
    assert data.count(code) == 1
    start = data.find(code)
    for at, bits in words.items():
        (word,) = struct.unpack_from("<I", data, start + at)
        struct.pack_into("<I", data, start + at, word ^ bits)
    dst.write_bytes(bytes(data))
    return dst


@pytest.fixture(scope="module")
def unused(scaled):
    """The kernel with bit 13 set in its first scaled MFMA and bits 13 and 14 in its third, lifted and checked."""
    first, _, third = scaled["mfmas"]
    copy = _flipped(scaled["original"], scaled["work"] / "set.co", {first: 1 << 13, third: 3 << 13})
    out = scaled["work"] / "set"
    rc, report = _lift(scaled["llvm"], copy, out, "--check", *GFX950, name=SCALED_NAME)
    return {"copy": copy, "out": out, "rc": rc, "report": report}


@end_to_end
def test_a_scaled_mfma_with_unused_bits_set_is_lifted_and_counted(scaled):
    llvm, work, (first, second, third) = scaled["llvm"], scaled["work"], scaled["mfmas"]
    rc, report = _lift(llvm, scaled["original"], work / "clear", *GFX950, name=SCALED_NAME, emit="ll,py")
    assert rc == 0 and report.splitlines() == [
        f"{SCALED_NAME}: 5 instructions, 56 bytes at {_kernel(scaled['original'], SCALED_NAME).addr:#x}"
    ]
    written = (work / "clear" / f"{SCALED_NAME}.ll").read_text()
    assert written.count(f'!{{!"{SCALED_MFMA}') == 3
    cases = {
        "13": ({first: 1 << 13}, 1),
        "14": ({second: 1 << 14}, 1),
        "both": ({third: 3 << 13}, 1),
        "all": ({first: 1 << 13, second: 1 << 14, third: 3 << 13}, 3),
    }
    for case, (bits, count) in cases.items():
        copy = _flipped(scaled["original"], work / f"{case}.co", bits)
        rc, report = _lift(llvm, copy, work / case, *GFX950, name=SCALED_NAME, emit="ll,py")
        assert rc == 0 and report.splitlines()[1:] == [_unused_note(count)], (case, report)
        # The files are the ones of the kernel without the bits: nothing in them carries them.
        assert (work / case / f"{SCALED_NAME}.ll").read_text() == written, case
        assert (work / case / f"{SCALED_NAME}.py").read_text() == (work / "clear" / f"{SCALED_NAME}.py").read_text()


@end_to_end
def test_a_kernel_with_unused_bits_set_is_rebuilt_the_same_but_for_them(scaled, unused):
    lines = unused["report"].splitlines()
    assert lines[1:4] == [
        f"instruction identity: same ({_unused_words(2)})",
        "launch state: same",
        _unused_note(2),
    ], unused["report"]
    assert lines[4] == _unused_check(2) + "descriptor same; note same; note counts same" and unused["rc"] == 0
    # The rebuilt kernel has 0 in the bits: it is the kernel as assembled.
    rebuilt = _kernel(unused["out"] / f"{SCALED_NAME}.hsaco", SCALED_NAME)
    assert rebuilt.code == _kernel(scaled["original"], SCALED_NAME).code != _kernel(unused["copy"], SCALED_NAME).code
    assert [rebuilt.code[at + 1] & 0x60 for at in scaled["mfmas"]] == [0, 0, 0]
    # The kernel as assembled: no count anywhere.
    out = scaled["work"] / "plain"
    rc, report = _lift(scaled["llvm"], scaled["original"], out, "--check", *GFX950, name=SCALED_NAME)
    assert rc == 0 and report.splitlines()[1:3] == ["instruction identity: same", "launch state: same"]
    assert "check: same" in report.splitlines() and "unused" not in report


@end_to_end
def test_the_flydsl_kernel_of_a_kernel_with_unused_bits_set_is_the_same_but_for_them(scaled, unused):
    out = scaled["work"] / "flydsl"
    rc, report = _lift(scaled["llvm"], unused["copy"], out, "--check", *GFX950, name=SCALED_NAME, emit="py")
    if "check: the FlyDSL kernel did not compile" in report:
        detail = [line for line in report.splitlines() if line.startswith("  detail: ")]
        why = detail[-1] if detail else report
        if "No module named" in why or "NotImplementedError" in why:
            pytest.skip(f'needs FlyDSL with compiler="none": {why.strip()}')
    lines = report.splitlines()
    assert lines[1:4] == [
        f"instruction identity: same ({_unused_words(2)})",
        "launch state: same",
        _unused_note(2),
    ], report
    assert lines[4].startswith(_unused_check(2) + "descriptor same; ") and rc == 0
    rebuilt = _kernel(out / f"{SCALED_NAME}.hsaco", SCALED_NAME)
    assert rebuilt.code == _kernel(scaled["original"], SCALED_NAME).code
    assert (out / f"{SCALED_NAME}.py").read_text().count(f'mir("{SCALED_MFMA}') == 3


@end_to_end
def test_another_bit_llvm_does_not_write_back_keeps_a_scaled_mfma_from_being_lifted(scaled):
    """Bit 0 of the first word, which the encoding does not use either: alone, and with bit 13."""
    work, (first, second, third) = scaled["work"], scaled["mfmas"]
    copy = _flipped(scaled["original"], work / "bit0.co", {first: 1, second: 1 | 1 << 13, third: 1 << 14})
    at = _kernel(copy, SCALED_NAME).addr
    rc, report = _lift(scaled["llvm"], copy, work / "bit0", "--check", *GFX950, name=SCALED_NAME)
    lines = report.splitlines()
    assert rc == 1 and len(lines) == 4 and lines[1] == _unused_note(1), report
    for line, addr, result in zip(lines[2:], (at + first, at + second), ("a[0:3]", "a[4:7]")):
        assert line.startswith(f"NOT LIFTED: {addr:#x}: 'v_mfma_scale_f32_16x16x128_f8f6f4 {result}, "), line
        assert line.endswith(" is not encoded the way LLVM encodes it")
    assert not (work / "bit0" / f"{SCALED_NAME}.ll").exists() and not (work / "bit0" / f"{SCALED_NAME}.hsaco").exists()


@end_to_end
def test_a_difference_beside_the_unused_bits_is_different_and_the_same_bits_are_plainly_the_same(scaled, unused):
    llvm, work, (first, _, third) = scaled["llvm"], scaled["work"], scaled["mfmas"]
    rebuilt = unused["out"] / f"{SCALED_NAME}.hsaco"

    def compared(case, words):
        built = _flipped(rebuilt, work / f"{case}.hsaco", words)
        argv = ("--func", SCALED_NAME, "--compare", str(built), *GFX950)
        rc, report = _lift(llvm, unused["copy"], work / f"compare-{case}", *argv, name=SCALED_NAME)
        return rc, report.splitlines()

    # One bit of another instruction: 1 byte, beside the two words; a bit the encoding uses in the first word of
    # the third scaled MFMA: that word is then not one of them, and its byte is counted once.
    rc, lines = compared("elsewhere", {0: 1})
    assert rc == 1 and lines[1] == f"instruction identity: DIFFERENT (1 bytes of 56; {_unused_words(2)})", lines
    assert next(line for line in lines if line.startswith("check: ")).startswith("check: bytes differ; ")
    assert "  removed: v_mov_b32_e32 v24, 0" in lines and "  added: v_mov_b32_e32 v24, 1" in lines
    rc, lines = compared("used", {third: 1 << 11})
    assert rc == 1 and lines[1] == f"instruction identity: DIFFERENT (1 bytes of 56; {_unused_words(1)})", lines
    # The bits as the original has them: the same, with nothing to count. Those of one instruction only: one word.
    rc, lines = compared("set", {first: 1 << 13, third: 3 << 13})
    assert rc == 0 and lines[1] == "instruction identity: same" and "check: same" in lines, lines
    assert not any("unused" in line for line in lines if not line.startswith("note: "))
    rc, lines = compared("one", {third: 3 << 13})
    assert rc == 0 and lines[1] == f"instruction identity: same ({_unused_words(1)})", lines
