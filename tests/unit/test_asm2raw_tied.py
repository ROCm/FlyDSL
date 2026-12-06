# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2raw.py: an instruction that reads the register it writes, where the assembler writes 0 for that read.

``s_bitset1_b32 s7, 13`` sets bit 13 of s7: it reads s7. The assembler gives its operands as ``s7, 13, 0``, and
the 0 stands where the description of the instruction takes s7 again. A plain group on the operands, and a
small gfx942 kernel written here, lifted and rebuilt with llc (no device).
"""

import pytest
import test_asm2raw as base

tool = base.tool
llvm = base.llvm  # the fixture of test_asm2raw.py, once more for this module

S7, S6 = ("reg", "SGPR7"), ("reg", "SGPR6")
BITSET1 = base._row("S_BITSET1_B32", "(SReg_32, SReg_32, SReg_32)", defs=1, tied="2=0")


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("source", [("imm", 13), S6], ids=["immediate", "register"])
def test_the_read_of_the_written_register_is_that_register(source):
    assert tool.complete([S7, source, ("imm", 0)], BITSET1) == [S7, source, S7]
    assert tool.complete([S7, source], BITSET1) == [S7, source, S7]


@pytest.mark.l0_backend_agnostic
def test_an_immediate_operand_of_the_description_keeps_its_0():
    row = base._row("S_TIED_IMM", "(SReg_32, SReg_32, imm)", defs=1, tied="2=0")
    assert tool.complete([S7, S6, ("imm", 0)], row) == [S7, S6, ("imm", 0)]


BITS = "\ts_mov_b32 s7, 0\n\ts_bitset1_b32 s7, 13\n\ts_bitset0_b32 s7, 13\n\ts_bitset1_b32 s7, s6\n"


@base.end_to_end
def test_a_kernel_with_bit_set_instructions_is_rebuilt_with_identical_bytes(llvm, tmp_path):
    source = base.KERNEL.format(wait="", user_sgprs=2, preload="")
    assert source.count("\ts_mov_b32 s7, 0\n") == 1
    original = base._assemble(llvm, tmp_path / "bits.co", source.replace("\ts_mov_b32 s7, 0\n", BITS))
    rc, report = base._lift(llvm, original, tmp_path / "out", "--check")
    lines = report.splitlines()
    assert lines[1:3] == ["instruction identity: same", "launch state: same"], report
    assert rc == 0
    ll = (tmp_path / "out" / f"{base.NAME}.ll").read_text()
    assert '!{!"S_BITSET1_B32", !"s7", i64 13, !"s7"}' in ll, ll
