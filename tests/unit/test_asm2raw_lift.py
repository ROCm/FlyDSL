# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2raw_split.py --lift: a range of a split kernel written as a compiled loop around a check region.

Two groups, as in test_asm2raw_split.py, whose helpers are used here. The first is plain Python on instructions
written here: which range is a loop to lift, the words of each refusal, what is read out of the region report.
The second assembles small gfx942 kernels, splits them with a lifted range through the tool and compiles the
result with FlyDSL (no device): the same instructions as the original, nothing at the edges of the none
regions, and a check region to which the compiler added nothing.
"""

import ast
import importlib
import json
import re

import pytest
import test_asm2raw as base
import test_asm2raw_split as cut

tool = base.tool
split = cut.split
llvm = base.llvm  # the fixture of test_asm2raw.py, once more for this module

# --------------------------------------------------------------------------------------------------
# Plain Python: instructions written here, 4 bytes each from 0x1000

SCC = "reads= writes=scc"
COMPARE = base._row("S_CMP_LT_U32", "(SReg_32, SReg_32)", implicit=SCC)
ADD = base._row("S_ADD_U32", "(SReg_32, SReg_32, SReg_32)", defs=1, implicit=SCC)
ADD_CARRY = base._row("S_ADDC_U32", "(SReg_32, SReg_32, SReg_32)", defs=1, implicit="reads=scc writes=scc")
BACK_SCC0 = base._row("S_CBRANCH_SCC0", "(label)", implicit="reads=scc writes=", flags="branch,terminator")
BACK_VCC = base._row("S_CBRANCH_VCCNZ", "(label)", implicit="reads=vcc writes=", flags="branch,terminator")
S80, S81 = ("reg", "SGPR80"), ("reg", "SGPR81")
CMP = ("s_cmp_lt_u32 s80, s81", COMPARE, [S80, S81])
SHAPE = "a lifted loop ends in a compare of SCC and a conditional branch on SCC back to its first instruction"


def _branch(row, at: int, to: int):
    """The branch ``row`` as the instruction number ``at`` of a made-up kernel, to its instruction number ``to``."""
    offset = (to - at - 1) & 0xFFFF
    return (f"{row.name.lower()} {offset}", row, [("imm", offset)])


def _range(lifted, first: int, last: int):
    regions, _labels = split.plan(lifted, [(first, last)])
    return next(region for region in regions if region.span)


def _not_lifted(lifted, first: int, last: int) -> str:
    with pytest.raises(split.NotLifted) as refused:
        split.loop_condition(lifted, _range(lifted, first, last))
    assert "\n" not in str(refused.value)
    return str(refused.value)


@pytest.mark.l0_backend_agnostic
def test_a_loop_is_lifted_that_ends_in_a_compare_of_scc_and_a_branch_on_scc_back_to_its_top():
    lifted = cut._made_up("mov", "mov", CMP, ("cbranch", 1), "mov", "end")
    assert split.loop_condition(lifted, _range(lifted, 0x1004, 0x100C)) == "{}"
    # The branch that goes back while the flag is clear: the loop goes on with the flag's inverse.
    clear = cut._made_up("mov", "mov", CMP, _branch(BACK_SCC0, 3, 1), "mov", "end")
    assert split.loop_condition(clear, _range(clear, 0x1004, 0x100C)) == "~{}"
    assert sorted(split.GOES_ON) == ["S_CBRANCH_SCC0", "S_CBRANCH_SCC1"]
    # A flag read behind the loop that an instruction between wrote is not the flag of the loop's compare.
    carry = ("s_addc_u32 s80, s80, s81", ADD_CARRY, [S80, S80, S81])
    again = cut._made_up("mov", "mov", CMP, ("cbranch", 1), CMP, carry, "end")
    assert split.loop_condition(again, _range(again, 0x1004, 0x100C)) == "{}"


@pytest.mark.l0_backend_agnostic
def test_a_range_that_no_branch_back_to_its_first_instruction_ends_is_not_lifted():
    # A range of straight code, and a loop with an instruction in front of it in the range.
    straight = cut._made_up("mov", "mov", CMP, "mov", "end")
    assert _not_lifted(straight, 0x1004, 0x1008) == (
        f"0x1008: 's_cmp_lt_u32 s80, s81' is not a branch back to the range's first instruction: {SHAPE}"
    )
    inner = cut._made_up("mov", "mov", "mov", CMP, ("cbranch", 2), "mov", "end")
    assert _not_lifted(inner, 0x1004, 0x1010) == (
        f"0x1010: 's_cbranch_scc1 L_1008' is not a branch back to the range's first instruction: {SHAPE}"
    )


@pytest.mark.l0_backend_agnostic
def test_a_loop_whose_test_is_at_its_top_is_not_lifted():
    # The compare and the branch out of the loop first, the unconditional branch back last.
    lifted = cut._made_up("mov", CMP, ("cbranch", 5), "mov", ("branch", 1), "mov", "end")
    assert _not_lifted(lifted, 0x1004, 0x1010) == (
        f"0x1010: 's_branch L_1004' goes back unconditionally, so the loop's test is at its top: {SHAPE}"
    )


@pytest.mark.l0_backend_agnostic
def test_a_loop_with_another_branch_than_its_back_branch_is_not_lifted():
    held = "a region of the check level holds no branch, and a lifted loop none but its back branch"
    leaves = cut._made_up("mov", "mov", ("cbranch", 5), CMP, ("cbranch", 1), "mov", "end")
    assert _not_lifted(leaves, 0x1004, 0x1010) == f"0x1008: 's_cbranch_scc1 L_1014' leaves the loop: {held}"
    inside = cut._made_up("mov", "mov", ("cbranch", 4), "mov", CMP, ("cbranch", 1), "mov", "end")
    assert _not_lifted(inside, 0x1004, 0x1014) == (
        f"0x1008: 's_cbranch_scc1 L_1010' is a branch inside the loop: {held}"
    )


@pytest.mark.l0_backend_agnostic
def test_a_loop_whose_condition_is_not_scc_is_not_lifted():
    lifted = cut._made_up("mov", "mov", CMP, _branch(BACK_VCC, 3, 1), "mov", "end")
    assert _not_lifted(lifted, 0x1004, 0x100C) == (
        f"0x100c: 's_cbranch_vccnz L_1004': the loop condition is vcc, not SCC: {SHAPE}"
    )


@pytest.mark.l0_backend_agnostic
def test_a_back_branch_that_is_not_behind_a_compare_is_not_lifted():
    plain = cut._made_up("mov", "mov", "mov", ("cbranch", 1), "mov", "end")
    assert _not_lifted(plain, 0x1004, 0x100C) == (
        "0x100c: 's_cbranch_scc1 L_1004' is not behind a compare of SCC (0x1008: 's_mov_b32 s82, s83' is in front "
        f"of it): {SHAPE}"
    )
    # An instruction that writes a register beside the flag is no compare: its register is a value of the loop.
    add = ("s_add_u32 s80, s80, s81", ADD, [S80, S80, S81])
    counts = cut._made_up("mov", "mov", add, ("cbranch", 1), "mov", "end")
    assert "(0x1008: 's_add_u32 s80, s80, s81' is in front of it)" in _not_lifted(counts, 0x1004, 0x100C)
    alone = cut._made_up("mov", ("cbranch", 1), "mov", "end")
    assert "0x1004: 's_cbranch_scc1 L_1004' is not behind a compare of SCC (no instruction of the range is in" in (
        _not_lifted(alone, 0x1004, 0x1004)
    )


@pytest.mark.l0_backend_agnostic
def test_a_loop_whose_compare_leaves_its_flag_to_the_code_behind_it_is_not_lifted():
    carry = ("s_addc_u32 s80, s80, s81", ADD_CARRY, [S80, S80, S81])
    lifted = cut._made_up("mov", "mov", CMP, ("cbranch", 1), "mov", carry, "end")
    assert _not_lifted(lifted, 0x1004, 0x100C) == (
        "0x1014: 's_addc_u32 s80, s80, s81' reads the flag of the loop's compare (0x1008) behind the loop: the flag "
        "of a lifted loop's compare is the loop's condition, and nothing else reads it"
    )


@pytest.mark.l0_backend_agnostic
def test_the_registers_of_a_lifted_loop_are_written_as_values_parts_of_values_and_values_put_together():
    wide = split.lifter.Value("in_v100_103", "v", 100, 4, "int", "in")
    one = split.lifter.Value("s81_1", "s", 81, 1, "int", "def")
    assert split._registers([(wide, word) for word in range(4)]) == "in_v100_103"
    assert split._registers([(one, 0)]) == "s81_1"
    assert split._registers([(wide, 2)]) == "in_v100_103[2]"
    assert split._registers([(wide, 1), (wide, 2)]) == "in_v100_103[1:3]"
    assert split._registers([(wide, 0), (one, 0), (wide, 2), (wide, 3)]) == (
        "fx.Vector.from_elements([in_v100_103[0], s81_1, in_v100_103[2], in_v100_103[3]], fx.Int32)"
    )


@pytest.mark.l0_backend_agnostic
def test_the_report_names_what_the_compiler_added_to_a_lifted_region_and_its_violations(tmp_path):
    clean = {"waits": 0, "nops": 0, "copies": 0}
    regions = [
        # A region whose hazards the compiler fixes says nothing of what it needs.
        {"name": "range1", "compiler": "check", "status": "ok", "violations": [], "added": clean},
        {
            "name": "range2",
            "compiler": "check",
            "status": "error",
            "violations": [{"check": "pin-not-met", "message": "v100 is in use"}],
            "added": {"waits": 1, "nops": 1, "copies": 1},
            # What the region needs: what the compiler added, and what it reports.
            "needed": {"waits": 3, "nops": 1},
            # What the author wrote is not the compiler's.
            "added_lines": [
                {"asm": "s_nop 0", "origin": "compiler"},
                {"asm": "s_nop 2", "origin": "author"},
                {"asm": "s_waitcnt vmcnt(0)", "origin": "compiler"},
            ],
            "order": {"created": [{"pos": 3, "asm": "v_mov_b32 v101, v100", "by": "allocation"}]},
        },
    ]
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"raw_regions": [{"name": "part0"}], "regions": regions}))
    lines, added = split.lifted_regions(str(path), ["range1", "range2", "range3"])
    assert lines == [
        "lifted: range1: check, status ok, violations 0; added by the compiler: 0 waits, 0 nops, 0 copies; reported "
        "and not added: 0 waits, 0 nops",
        "lifted: range2: check, status error, violations 1; added by the compiler: 1 waits, 1 nops, 1 copies; "
        "reported and not added: 2 waits, 0 nops",
        "  added: range2: s_nop 0",
        "  added: range2: s_waitcnt vmcnt(0)",
        "  added: range2: v_mov_b32 v101, v100",
        "  violation: range2: pin-not-met: v100 is in use",
        "lifted: range3: not in the region report",
    ]
    assert added == ["s_nop 0", "s_waitcnt vmcnt(0)", "v_mov_b32 v101, v100"]
    # The default, in one place.
    assert split.HAZARDS == "warn" and split.LIFT_FLAG == "--lift" and split.HAZARDS_FLAG == "--hazards"


# --------------------------------------------------------------------------------------------------
# End to end: kernels assembled here, split with a lifted range, compiled again, compared

ASKS = dict(ask="", vgprs=105, accum=104, sgprs=96)
CLEAN = (
    "lifted: {}: check, status ok, violations 0; added by the compiler: 0 waits, 0 nops, 0 copies; reported and not "
    "added: 0 waits, 0 nops"
)

# A counted loop on single registers. It reads and writes the counter s81 and the sum v101, reads s80, s82 and
# v100, and uses v102 for itself; s83, s[90:91] and v103 pass it by.
COUNTED = """\
\ts_load_dwordx2 s[90:91], s[0:1], 0x0
\ts_load_dword s80, s[0:1], 0x8
\ts_load_dword s82, s[0:1], 0xc
\tv_lshl_or_b32 v100, s2, 6, v0
\tv_lshlrev_b32_e32 v103, 2, v100
\tv_mov_b32_e32 v101, 0
\ts_mov_b32 s81, 0
\ts_mov_b32 s83, 5
\ts_waitcnt lgkmcnt(0)
.Lloop:
\tv_add_u32_e32 v101, s82, v101
\tv_mul_lo_u32 v102, v101, v100
\tv_lshrrev_b32_e32 v102, 3, v102
\tv_xor_b32_e32 v101, v101, v102
\tv_add_u32_e32 v101, s81, v101
\ts_add_u32 s81, s81, 1
\ts_cmp_lt_u32 s81, s80
\ts_cbranch_scc1 .Lloop
\tv_add_u32_e32 v104, v100, v101
\tv_add_u32_e32 v104, s82, v104
\tv_add_u32_e32 v104, s81, v104
\tv_add_u32_e32 v104, s83, v104
\tglobal_store_dword v103, v104, s[90:91]
\ts_endpgm
"""

# A loop around an MFMA: its sum is one value in four accumulation registers, its factors one value in two
# registers each. The code behind the loop reads two registers of the sum and one of a factor. The nops in
# front of and behind the loop are the kernel's: where it has none there, LLVM adds them at the edges of the
# none regions.
WIDE = """\
\ts_load_dwordx2 s[90:91], s[0:1], 0x0
\ts_load_dword s80, s[0:1], 0x8
\ts_mov_b32 s81, 0
\tv_mov_b32_e32 v100, 1.0
\tv_mov_b32_e32 v101, 1.0
\tv_mov_b32_e32 v102, 2.0
\tv_mov_b32_e32 v103, 2.0
\tv_mov_b32_e32 v104, 0
\tv_accvgpr_write_b32 a60, v104
\tv_accvgpr_write_b32 a61, v104
\tv_accvgpr_write_b32 a62, v104
\tv_accvgpr_write_b32 a63, v104
\ts_waitcnt lgkmcnt(0)
\ts_nop 0
.Lloop:
\tv_mfma_f32_16x16x16_f16 a[60:63], v[100:101], v[102:103], a[60:63]
\ts_add_u32 s81, s81, 1
\ts_cmp_lt_u32 s81, s80
\ts_cbranch_scc1 .Lloop
\ts_nop 3
\tv_accvgpr_read_b32 v104, a60
\tv_accvgpr_read_b32 v102, a62
\tv_add_f32_e32 v104, v104, v102
\tv_add_f32_e32 v104, v104, v100
\tv_lshlrev_b32_e32 v103, 2, v0
\tglobal_store_dword v103, v104, s[90:91]
\ts_endpgm
"""

# The loop writes v101 and v102 without reading them first, and the code behind it reads v102; it reads s82
# and v100 and never writes them, and the code behind it reads both; s83 and s[90:91] pass it by. It goes
# back while the flag is clear.
VALUES = """\
\ts_load_dwordx2 s[90:91], s[0:1], 0x0
\ts_load_dword s80, s[0:1], 0x8
\ts_mov_b32 s81, 0
\ts_mov_b32 s82, 3
\ts_mov_b32 s83, 5
\tv_mov_b32_e32 v100, v0
\ts_waitcnt lgkmcnt(0)
.Lloop:
\tv_add_u32_e32 v101, s82, v100
\tv_mul_lo_u32 v102, v101, v100
\ts_add_u32 s81, s81, 1
\ts_cmp_ge_u32 s81, s80
\ts_cbranch_scc0 .Lloop
\tv_add_u32_e32 v104, v102, v100
\tv_add_u32_e32 v104, s82, v104
\tv_add_u32_e32 v104, s83, v104
\tv_lshlrev_b32_e32 v103, 2, v0
\tglobal_store_dword v103, v104, s[90:91]
\ts_endpgm
"""

# In the loop: a write of M0 for a load into LDS{nop}, a wait, a barrier and a nop.
PADS = """\
\ts_load_dwordx4 s[84:87], s[0:1], 0x0
\ts_load_dword s80, s[0:1], 0x8
\ts_mov_b32 s81, 0
\ts_mov_b32 s82, 0
\tv_mov_b32_e32 v100, 0
\ts_waitcnt lgkmcnt(0)
.Lloop:
\ts_add_u32 m0, s82, s81
{nop}\tbuffer_load_dword v100, s[84:87], 0 offen lds
\tv_add_u32_e32 v100, 0x800, v100
\ts_waitcnt vmcnt(0)
\ts_barrier
\ts_nop 2
\ts_add_u32 s81, s81, 0x800
\ts_cmp_lt_u32 s81, s80
\ts_cbranch_scc1 .Lloop
\tv_mov_b32_e32 v101, s81
\ts_endpgm
"""

# The kernel starts with the loop, which reads and writes the work-group id in s2 and v104, which nothing
# wrote, and reads the argument pointer.
START = """\
.Lloop:
\ts_load_dword s80, s[0:1], 0x8
\tv_add_u32_e32 v104, s2, v104
\ts_waitcnt lgkmcnt(0)
\tv_add_u32_e32 v104, s80, v104
\ts_sub_u32 s2, s2, 1
\ts_cmp_gt_i32 s2, 0
\ts_cbranch_scc1 .Lloop
\ts_load_dwordx2 s[90:91], s[0:1], 0x0
\tv_lshlrev_b32_e32 v103, 2, v0
\ts_waitcnt lgkmcnt(0)
\tglobal_store_dword v103, v104, s[90:91]
\ts_endpgm
"""

# Two loops with code in front of, between and behind them.
PAIR = """\
\ts_load_dword s80, s[0:1], 0x8
\ts_mov_b32 s81, 0
\tv_mov_b32_e32 v100, v0
\ts_waitcnt lgkmcnt(0)
.Lone:
\tv_add_u32_e32 v100, s81, v100
\ts_add_u32 s81, s81, 1
\ts_cmp_lt_u32 s81, s80
\ts_cbranch_scc1 .Lone
\ts_mov_b32 s82, 0
\tv_mov_b32_e32 v101, v100
.Ltwo:
\tv_add_u32_e32 v101, s81, v101
\tv_xor_b32_e32 v100, v101, v100
\ts_add_u32 s82, s82, 2
\ts_cmp_lt_u32 s82, s80
\ts_cbranch_scc1 .Ltwo
\tv_add_u32_e32 v102, v100, v101
\ts_endpgm
"""

# A loop of {body} between the load of its bound and {behind}: the frame of the kernels that are not lifted.
REFUSED = """\
\ts_load_dword s80, s[0:1], 0x8
\ts_mov_b32 s81, 0
\tv_mov_b32_e32 v100, v0
\ts_mov_b64 s[86:87], exec
\ts_waitcnt lgkmcnt(0)
.Lloop:
{body}{behind}\ts_endpgm
"""
STEP = "\ts_add_u32 s81, s81, 1\n\ts_cmp_lt_u32 s81, s80\n\ts_cbranch_scc1 .Lloop\n"
AT_TOP = "\ts_cmp_ge_u32 s81, s80\n\ts_cbranch_scc1 .Lout\n\ts_add_u32 s81, s81, 1\n\ts_branch .Lloop\n.Lout:\n"
WAY_OUT = "\ts_cmp_eq_u32 s81, 9\n\ts_cbranch_scc1 .Lout\n" + STEP + ".Lout:\n"
LANES = "\tv_add_u32_e32 v100, s81, v100\n\tv_cmp_gt_u32_e32 vcc, s80, v100\n\ts_cbranch_vccnz .Lloop\n"
# v102 is written again before anything reads it.
DEAD = "\tv_mov_b32_e32 v102, 5\n\tv_add_u32_e32 v102, s81, v100\n\tv_add_u32_e32 v100, v102, v100\n" + STEP
# v102 is read, by an add whose v103 is written again before anything reads it; then v102 is written again.
CHAIN = (
    "\tv_mov_b32_e32 v102, 5\n\tv_add_u32_e32 v103, v102, v100\n\tv_mov_b32_e32 v103, v100\n"
    "\tv_mov_b32_e32 v102, s81\n\tv_add_u32_e32 v100, v102, v103\n" + STEP
)
UNUSED = " cannot be written in a region of the check level: left out: " + split.NOT_USED


def _lift(llvm, name: str, body: str, lift="range1", *extra):
    """(exit status, the report, the loop ranges, the directory of the outputs, the code object) of the kernel
    ``body`` split at every one of its loop ranges with the ranges ``lift`` lifted, and checked."""
    work = llvm["work"] / name
    original = base._assemble(llvm, work / f"{name}.co", cut.FRAME.format(name=name, body=body, **ASKS))
    loops = cut._loops(llvm, original, work / "out", name)
    spans = [span for span, _verdict in loops]
    rc, report = cut._cut(llvm, original, work / "out", name, spans, split.LIFT_FLAG, lift, "--check", *extra)
    return rc, report, loops, work / "out", original


def _same(rc, report: str, out, original, name: str, lifted=("range1",)) -> str:
    """The generated file of a split with lifted ranges that passed its check: the instructions of the original,
    nothing at the edge of a none region, nothing added to a lifted one."""
    lines = report.splitlines()
    assert lines[2:4] == ["instruction identity: same", "launch state: same"], report
    assert "edge: 0" in lines and "SPLIT FAILED" not in report and rc == 0, report
    assert [line for line in lines if line.startswith("lifted: ")] == [CLEAN.format(one) for one in lifted], report
    assert base._kernel(out / f"{name}{split.SUFFIX}.hsaco", name).code == base._kernel(original, name).code
    regions = json.loads((out / f"{name}{split.SUFFIX}.region.json").read_text())
    assert all(entry["edge"] == [] and entry["name"] not in lifted for entry in regions["raw_regions"])
    checked = {entry["name"]: entry for entry in regions["regions"]}
    assert sorted(checked) == sorted(lifted)
    for entry in checked.values():
        assert (entry["compiler"], entry["status"], entry["violations"]) == ("check", "ok", []), entry
        assert entry["added"] == {"waits": 0, "nops": 0, "copies": 0}
    return (out / f"{name}{split.SUFFIX}.py").read_text()


def _body(text: str, name="range1") -> list:
    """The instruction names of the lifted region ``name`` in the generated file, as written."""
    region = text[text.index(f'        with fx.region("{name}", ') :].split("\n")
    lines = region[1 : next(n for n, line in enumerate(region) if n and not line.startswith(" " * 12))]
    return [re.search(r'fx\.rocdl\.(?:mir\("(\w+)"|(\w+)\()', line).group(1, 2) for line in lines]


@base.end_to_end
def test_a_counted_loop_is_lifted_into_a_check_region_and_compiles_to_the_same_instructions(llvm):
    name = "counted_kernel"
    rc, report, loops, out, original = _lift(llvm, name, COUNTED)
    ((span, verdict),) = loops
    assert verdict == f"8 instructions  can be cut  {split.LIFTABLE}"
    assert report.splitlines()[1] == (
        f"regions: part0 (9 instructions), range1 {span} (8 instructions, lifted), part1 (5 instructions)"
    )
    text = _same(rc, report, out, original, name)
    produced = sorted(path.name for path in out.iterdir() if split.SUFFIX in path.name)
    assert produced == [f"{name}{split.SUFFIX}.{kind}" for kind in ("hsaco", "py", "region.json", "report.txt")]
    # The loop is compiled code around the region: the body runs before the first test, and the flag of its
    # compare is the condition. The back branch is no instruction of the file.
    opening = (
        "    range1_goes_on = fx.Boolean(True)\n"
        "    while range1_goes_on:\n"
        '        with fx.region("range1", mode="manual", compiler="check", hazards="warn"):\n'
    )
    assert opening in text and "S_CBRANCH_SCC1" not in text
    assert [opcode for opcode, _call in _body(text)] == [
        "V_ADD_U32_e32",
        "V_MUL_LO_U32_e64",
        "V_LSHRREV_B32_e32",
        "V_XOR_B32_e32",
        "V_ADD_U32_e32",
        "S_ADD_U32",
        "S_CMP_LT_U32",
    ]
    # Each register the body reads first is a value placed in front of the loop; the two it also writes go
    # round, and the code behind the loop takes every register the loop names from the loop.
    for register in ("s80", "s81", "s82", "v100", "v101"):
        place = f"SG[{register[1:]}]" if register[0] == "s" else f"V[{register[1:]}]"
        assert f"    in_{register} = {place}(part0_{register})\n" in text
    assert re.search(
        r"\n        in_s81 = s81_\d+\n        in_v101 = v101_\d+\n        range1_goes_on = scc_\d+\n"
        r"    range1_s81 = in_s81\n    range1_s82 = in_s82\n    range1_v100 = in_v100\n    range1_v101 = in_v101\n",
        text,
    ), text
    behind = text[text.index('    with fx.region("part1", ') :]
    for register, source in (("s81", "range1"), ("s82", "range1"), ("v100", "range1"), ("v101", "range1")):
        assert f'        r.bind("{register}", {source}_{register})\n' in behind
    # What the loop does not name passes it by.
    assert '        r.bind("s83", part0_s83)\n' in behind and '        r.bind("v103", part0_v103)\n' in behind


@base.end_to_end
def test_a_value_in_several_registers_is_put_together_in_front_of_a_lifted_loop_and_taken_apart_behind_it(llvm):
    name = "wide_kernel"
    rc, report, loops, out, original = _lift(llvm, name, WIDE)
    assert loops[0][1] == f"4 instructions  can be cut  {split.LIFTABLE}"
    text = _same(rc, report, out, original, name)
    assert _body(text)[0] == ("V_MFMA_F32_16X16X16F16_e64", None)
    # The none regions hand over 32-bit registers; the value of the body is made of them and placed.
    for line in (
        "    in_a60_63 = AG[60:64](fx.Vector.from_elements([part0_a60, part0_a61, part0_a62, part0_a63], fx.Int32))",
        "    in_v100_101 = V[100:102](fx.Vector.from_elements([part0_v100, part0_v101], fx.Int32))",
        "    in_v102_103 = V[102:104](fx.Vector.from_elements([part0_v102, part0_v103], fx.Int32))",
        "    range1_v100 = in_v100_101[0]",
        "    range1_a60 = in_a60_63[0]",
        "    range1_a62 = in_a60_63[2]",
        '        r.bind("a62", range1_a62)',
    ):
        assert line + "\n" in text, line
    # The sum goes round as one value.
    assert re.search(r"\n        in_a60_63 = a60_\d+\n", text), text


@base.end_to_end
def test_what_a_lifted_loop_only_writes_only_reads_or_does_not_name_reaches_the_code_behind_it(llvm):
    name = "values_kernel"
    rc, report, _loops, out, original = _lift(llvm, name, VALUES)
    text = _same(rc, report, out, original, name)
    # Only written, and read behind the loop: a variable of the loop that starts undefined. Only written and
    # read by nothing behind it: a value of the body alone.
    assert re.search(r"\n    v102_\d+ = _unwritten\(\)\n    range1_goes_on = fx.Boolean\(True\)\n", text), text
    assert re.search(r"\n    range1_v102 = v102_\d+\n", text) and "range1_v101" not in text, text
    # Only read: no variable of the loop, and still taken from the loop behind it.
    assert "    range1_s82 = in_s82\n    range1_v100 = in_v100\n" in text and "        in_s82 = " not in text
    behind = text[text.index('    with fx.region("part1", ') :]
    for bind in ('r.bind("s82", range1_s82)', 'r.bind("v100", range1_v100)', 'r.bind("s83", part0_s83)'):
        assert f"        {bind}\n" in behind, bind
    # The back branch on the clear flag: the loop goes on with the flag's inverse.
    assert re.search(r"\n        range1_goes_on = ~scc_\d+\n", text), text


@base.end_to_end
def test_the_waits_nops_barriers_and_m0_of_a_lifted_loop_are_the_ones_written(llvm):
    name = "pads_kernel"
    rc, report, _loops, out, original = _lift(llvm, name, PADS.format(nop="\ts_nop 0\n"))
    text = _same(rc, report, out, original, name)
    assert _body(text) == [
        ("S_ADD_U32", None),
        (None, "s_nop"),
        ("BUFFER_LOAD_DWORD_LDS_OFFEN", None),
        ("V_ADD_U32_e32", None),
        (None, "s_waitcnt"),
        (None, "s_barrier"),
        (None, "s_nop"),
        ("S_ADD_U32", None),
        ("S_CMP_LT_U32", None),
    ]
    # What the lifter's region names beside its instructions is in the file: a function once, its call in
    # front of the loop.
    assert text.count("\ndef make_lds_scopes(name):\n") == 1
    assert '    lds_loads, lds_accesses = make_lds_scopes("range1")\n    range1_goes_on = ' in text
    ast.parse(text)


@base.end_to_end
def test_a_lifted_loop_at_the_kernels_start_takes_its_values_from_the_launch_and_from_nowhere(llvm):
    name = "start_kernel"
    rc, report, _loops, out, original = _lift(llvm, name, START)
    assert report.splitlines()[1].startswith("regions: range1 ") and ", lifted), part1 (4 instructions)" in report
    text = _same(rc, report, out, original, name)
    # The argument pointer is put together from its halves like any value in two registers; the work-group id
    # and the register nothing wrote go round.
    for line in (
        "    kernarg_s0 = kernarg.to(fx.Int32)",
        "    kernarg_s1 = (kernarg >> 32).to(fx.Int32)",
        "    unwritten_v104 = _unwritten()",
        "    in_s0_1 = SG[0:2](fx.Vector.from_elements([kernarg_s0, kernarg_s1], fx.Int32))",
        "    in_s2 = SG[2](group_x)",
        "    in_v104 = V[104](unwritten_v104)",
        "    range1_s0 = in_s0_1[0]",
        "    range1_s1 = in_s0_1[1]",
        "    range1_v104 = in_v104",
    ):
        assert line + "\n" in text, line
    assert re.search(r"\n        in_s2 = s2_\d+\n        in_v104 = v104_\d+\n", text), text
    assert report.splitlines()[-1] == "undefined reads: range1: v104", report


@base.end_to_end
def test_of_two_ranges_one_or_both_are_lifted(llvm):
    name = "pair_kernel"
    rc, report, loops, out, original = _lift(llvm, name, PAIR, "range2")
    assert [verdict.split("  ")[1:] for _span, verdict in loops] == [["can be cut", split.LIFTABLE]] * 2
    assert report.splitlines()[1] == (
        f"regions: part0 (4 instructions), range1 {loops[0][0]} (4 instructions), part1 (2 instructions), "
        f"range2 {loops[1][0]} (5 instructions, lifted), part2 (1 instructions)"
    )
    text = _same(rc, report, out, original, name, ["range2"])
    regions = cut._regions(out, name)
    assert list(regions) == ["part0", "range1", "part1", "part2"]
    # The lifted range takes each register from the region that wrote it last, and the part behind it from it.
    for line in (
        "    in_s80 = SG[80](part0_s80)",
        "    in_s81 = SG[81](range1_s81)",
        "    in_s82 = SG[82](part1_s82)",
        "    in_v101 = V[101](part1_v101)",
        '        r.bind("v100", range2_v100)',
    ):
        assert line + "\n" in text, line
    assert 'fx.region("range1", mode="manual", compiler="none"' in text and "while range1_goes_on" not in text
    # Both, in the order the kernel has them whatever the order they are named in.
    rc, report, _loops, out, original = _lift(llvm, name, PAIR, "range2,range1")
    text = _same(rc, report, out, original, name, ["range1", "range2"])
    assert list(cut._regions(out, name)) == ["part0", "part1", "part2"]
    assert text.index("while range1_goes_on:") < text.index("while range2_goes_on:")
    assert "    in_s81 = SG[81](range1_s81)\n" in text and '        r.bind("v100", range1_v100)\n' in text


@base.end_to_end
def test_a_lifted_region_that_reports_its_hazards_compiles_beside_none_regions_to_the_instructions_written(llvm):
    """The load reads M0 directly behind its write, where the region needs a nop that the original does not have."""
    name = "hazard_kernel"
    body = PADS.format(nop="")
    rc, report, _loops, out, original = _lift(llvm, name, body)
    lines = report.splitlines()
    assert lines[2:4] == ["instruction identity: same", "launch state: same"] and "edge: 0" in lines and rc == 0, report
    assert [line for line in lines if line.startswith("lifted: ")] == [
        "lifted: range1: check, status ok, violations 0; added by the compiler: 0 waits, 0 nops, 0 copies; reported "
        "and not added: 0 waits, 1 nops"
    ], report
    assert base._kernel(out / f"{name}{split.SUFFIX}.hsaco", name).code == base._kernel(original, name).code
    assert 'compiler="check", hazards="warn"):\n' in (out / f"{name}{split.SUFFIX}.py").read_text()


@base.end_to_end
def test_a_lifted_region_whose_hazards_the_compiler_fixes_passes_the_check_by_what_it_added(llvm):
    """Under --hazards fix the compiler adds the nop the region needs: the instructions differ by it alone."""
    name = "fixed_kernel"
    rc, report, _loops, out, _original = _lift(llvm, name, PADS.format(nop=""), "range1", split.HAZARDS_FLAG, "fix")
    lines = report.splitlines()
    assert lines[2].startswith("instruction identity: DIFFERENT (") and lines[3] == "launch state: same", report
    assert "18 instructions for 17" in lines[2] and "edge: 0" in lines, report
    at = lines.index(
        "lifted: range1: check, status ok, violations 0; added by the compiler: 0 waits, 1 nops, 0 copies; reported "
        "and not added: 0 waits, 0 nops"
    )
    assert lines[at + 1] == "  added: range1: s_nop 0", report
    said = "the instructions differ only by the 1 instructions the compiler added in the lifted regions"
    assert said in lines and "SPLIT FAILED" not in report and rc == 0, report
    produced = sorted(path.name for path in out.iterdir() if split.SUFFIX in path.name)
    assert produced == [f"{name}{split.SUFFIX}.{kind}" for kind in ("hsaco", "py", "region.json", "report.txt")]
    assert 'compiler="check", hazards="fix"):\n' in (out / f"{name}{split.SUFFIX}.py").read_text()


@base.end_to_end
def test_a_lifted_region_is_written_with_the_hazards_asked_and_its_note_says_what_that_does(llvm):
    """Only the written text: the split is not compiled, so the nop the region lacks is no error here."""
    work = llvm["work"] / "hazards_text"
    original = base._assemble(
        llvm, work / "pads.co", cut.FRAME.format(name="pads_kernel", body=PADS.format(nop=""), **ASKS)
    )
    spans = [span for span, _verdict in cut._loops(llvm, original, work / "out", "pads_kernel")]
    says = {
        "warn": "reports what it needs.",
        "error": "refuses the compile for a wait or nop it needs and does not hold.",
        "fix": "adds the waits and nops the region needs.",
    }
    for hazards, note in says.items():
        out = work / f"out_{hazards}"
        flags = (split.LIFT_FLAG, "range1", split.HAZARDS_FLAG, hazards)
        rc, report = cut._cut(llvm, original, out, "pads_kernel", spans, *flags)
        text = (out / f"pads_kernel{split.SUFFIX}.py").read_text()
        assert rc == 0, report
        assert f'compiler="check", hazards="{hazards}"):\n' in text
        assert f'under hazards="{hazards}" it ' in " ".join(text.split()) and note in " ".join(text.split()), text


@base.end_to_end
def test_a_lifted_region_whose_hazards_are_errors_compiles_only_where_it_holds_what_it_needs(llvm):
    """Under --hazards error the compiler adds nothing: the loop that lacks its nop does not compile and fails the
    check, the same loop with the nop written is the original."""
    name = "refused_kernel"
    rc, report, _loops, out, _original = _lift(llvm, name, PADS.format(nop=""), "range1", split.HAZARDS_FLAG, "error")
    lines = report.splitlines()
    assert rc == 1 and "check: the FlyDSL kernel did not compile" in lines, report
    refused = 'detail: RegionError: a compiler="check" region needs a wait or nop that is not written'
    assert any(line.strip().startswith(refused) for line in lines), report
    assert lines[-1] == (
        f"SPLIT FAILED: it did not compile; {name}{split.SUFFIX}.py and its code object are not kept"
    ), report
    produced = sorted(path.name for path in out.iterdir() if split.SUFFIX in path.name)
    assert produced == [f"{name}{split.SUFFIX}.{kind}" for kind in ("region.json", "report.txt")]

    name = "held_kernel"
    held = _lift(llvm, name, PADS.format(nop="\ts_nop 0\n"), "range1", split.HAZARDS_FLAG, "error")
    rc, report, _loops, out, original = held
    assert 'compiler="check", hazards="error"):\n' in _same(rc, report, out, original, name)


@base.end_to_end
def test_what_the_compiler_added_in_a_lifted_region_fails_the_check_where_the_region_was_to_report(llvm, monkeypatch):
    """The check is told that the region reports its hazards: then the kernel is to be the original, and the
    nop the compiler added is a difference like any other."""
    module = importlib.import_module("asm2raw_split")
    check = module.check
    monkeypatch.setattr(module, "check", lambda *args: check(*args[:-1], "warn"))
    name = "reporting_kernel"
    rc, report, _loops, out, _original = _lift(llvm, name, PADS.format(nop=""), "range1", split.HAZARDS_FLAG, "fix")
    assert rc == 1 and "  added: range1: s_nop 0" in report.splitlines(), report
    assert report.splitlines()[-1] == (
        f"SPLIT FAILED: the instructions differ; {name}{split.SUFFIX}.py and its code object are not kept"
    ), report
    produced = sorted(path.name for path in out.iterdir() if split.SUFFIX in path.name)
    assert produced == [f"{name}{split.SUFFIX}.{kind}" for kind in ("region.json", "report.txt")]


@base.end_to_end
def test_a_difference_beside_what_the_compiler_added_in_a_lifted_region_fails_the_check(llvm, monkeypatch):
    """The comparison is made to miss one more instruction of the original than the compiler's nop explains."""
    module = importlib.import_module("asm2raw_split")
    compare = module.raw.compare

    def missing(*args):
        result = compare(*args)
        result["removed"] = result.get("removed", []) + ["s_nop 0"]
        return result

    monkeypatch.setattr(module.raw, "compare", missing)
    name = "missing_kernel"
    rc, report, _loops, out, _original = _lift(llvm, name, PADS.format(nop=""), "range1", split.HAZARDS_FLAG, "fix")
    lines = report.splitlines()
    assert rc == 1 and lines[2].startswith("instruction identity: DIFFERENT ("), report
    assert lines[-1] == (
        f"SPLIT FAILED: the instructions differ; {name}{split.SUFFIX}.py and its code object are not kept"
    ), report
    produced = sorted(path.name for path in out.iterdir() if split.SUFFIX in path.name)
    assert produced == [f"{name}{split.SUFFIX}.{kind}" for kind in ("region.json", "report.txt")]


@base.end_to_end
@pytest.mark.parametrize(
    "name, body, behind, at, said",
    [
        # (the instruction named, counted from the range's first or last one, the refusal behind its text)
        ("top", AT_TOP, "", ("last", 0), " goes back unconditionally, so the loop's test is at its top: " + SHAPE),
        ("exit", WAY_OUT, "", ("first", 1), " leaves the loop: a region of the check level holds no branch, and a "),
        ("lanes", LANES, "", ("last", 0), ": the loop condition is vcc, not SCC: " + SHAPE),
        (
            "flag",
            STEP,
            "\ts_cselect_b32 s82, s81, s80\n",
            ("last", 1),
            " reads the flag of the loop's compare ({compare:#x}) behind the loop: the flag of a lifted loop's ",
        ),
        (
            "exec",
            "\ts_mov_b64 exec, s[86:87]\n" + STEP,
            "",
            ("first", 0),
            " cannot be written in a region of the check level: exec-write: exec as the destination of S_MOV_B64",
        ),
        (
            "carry",
            "\ts_addc_u32 s82, s81, s80\n" + STEP,
            "",
            ("first", 0),
            " cannot be written in a region of the check level: register-carry: reads SCC, which no instruction",
        ),
        ("dead", DEAD, "", ("first", 0), UNUSED),
        ("chain", CHAIN, "", ("first", 0), UNUSED),
    ],
    ids=["top", "exit", "lanes", "flag", "exec", "carry", "dead", "chain"],
)
def test_a_range_that_cannot_be_lifted_is_refused_before_anything_is_written(llvm, name, body, behind, at, said):
    name = f"{name}_kernel"
    work = llvm["work"] / name
    source = cut.FRAME.format(name=name, body=REFUSED.format(body=body, behind=behind), **ASKS)
    original = base._assemble(llvm, work / f"{name}.co", source)
    ((span, verdict),) = cut._loops(llvm, original, work / "out", name)
    first, last = (int(end, 16) for end in span.split(":"))
    # Every instruction of these loops and behind them is 4 bytes.
    address = first + 4 * at[1] if at[0] == "first" else last + 4 * at[1]
    _counted, cuttable, lifting = verdict.split("  ")
    assert cuttable == "can be cut" and lifting.startswith(f"not lifted: {address:#x}: '"), verdict
    assert said.format(compare=last - 4) in lifting, verdict
    # --split says the same reason, and writes nothing.
    rc, printed = cut._cut(llvm, original, work / "out", name, [span], split.LIFT_FLAG, "range1", "--check")
    reason = lifting[len("not lifted: ") :]
    assert rc == 1 and printed.splitlines()[-1] == f"NOT SPLIT: range1 {span} cannot be lifted: {reason}", printed
    assert not [path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name or path.is_dir()]


@base.end_to_end
def test_the_flags_of_a_lifted_range_go_with_a_split_and_name_its_ranges(llvm, capsys):
    work = llvm["work"] / "lift_flags"
    original = base._assemble(llvm, work / "pair.co", cut.FRAME.format(name="pair_kernel", body=PAIR, **ASKS))
    loops = cut._loops(llvm, original, work / "out", "pair_kernel")
    cutting = ["--func", "pair_kernel", "--emit", "py", split.SPLIT_FLAG, ",".join(span for span, _verdict in loops)]
    cases = [
        (["--func", "pair_kernel", split.RANGES_FLAG, split.LIFT_FLAG, "range1"], "--lift names ranges of a split"),
        # Without --ranges and --split too: not a lift of the whole kernel.
        (["--func", "pair_kernel", split.LIFT_FLAG, "range1"], "--lift names ranges of a split: give --split"),
        (["--func", "pair_kernel", split.HAZARDS_FLAG, "warn"], "--hazards is the hazards= of the lifted ranges"),
        ([*cutting, split.HAZARDS_FLAG, "fix"], "--hazards is the hazards= of the lifted ranges: give --lift"),
        ([*cutting, split.LIFT_FLAG, "range1", split.HAZARDS_FLAG, "bogus"], "invalid choice: 'bogus'"),
        ([*cutting, split.LIFT_FLAG, "range3"], "--lift 'range3' is not a range of this split: it has range1, range2"),
        ([*cutting, split.LIFT_FLAG, "range1,part1"], "--lift 'part1' is not a range of this split: it has range1, "),
        ([*cutting, split.LIFT_FLAG, ""], "--lift '' is not a range of this split"),
    ]
    for flags, said in cases:
        with pytest.raises(SystemExit) as stop:
            cut._run(llvm, original, work / "out", *flags)
        assert stop.value.code == 2 and said in capsys.readouterr().err, flags
    assert not [path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name or path.is_dir()]
    # Of a kernel that is not lifted too, here one without its end: the flags are refused before it is read.
    source = cut.FRAME.format(name="pair_kernel", body=PAIR, **ASKS)
    endless = base._assemble(llvm, work / "endless.co", source.replace("\ts_endpgm\n", ""))
    assert cut._run(llvm, endless, work / "endless", "--func", "pair_kernel")[0] == 1
    for flags, said in cases[1:3]:
        with pytest.raises(SystemExit) as stop:
            cut._run(llvm, endless, work / "unread", *flags)
        assert stop.value.code == 2 and said in capsys.readouterr().err, flags
    assert not (work / "unread").exists()  # nothing is left where the outputs would go
    assert split.LIFT_FLAG in split.__doc__ and split.HAZARDS_FLAG in split.__doc__
