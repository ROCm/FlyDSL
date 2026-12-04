# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2raw_split.py: a lifted kernel cut at ranges of addresses into several none regions.

Two groups, as in test_asm2raw.py, whose helpers and kernels' conventions are used here. The first is plain
Python on instructions written here: which cuts are taken and which refused, the names of the regions, where
a value comes from, the text of the generated file, what is read out of the region report. The second assembles
small gfx942 kernels, cuts them through the tool and compiles the result with FlyDSL (no device): the same
instructions as the original, and no instruction of the compiler at the edge of a region.
"""

import ast
import contextlib
import importlib
import io
import json
import subprocess
from pathlib import Path

import pytest
import test_asm2raw as base

tool = base.tool
split = base._load("asm2raw_split")
llvm = base.llvm  # the fixture of test_asm2raw.py, once more for this module

# --------------------------------------------------------------------------------------------------
# Plain Python: instructions written here, 4 bytes each from 0x1000

# The argument pointer and the work-group id x: the launch state of the kernels below.
LAUNCH = dict(entry=0xC00, user_sgprs=2, properties=base.KERNARG_PTR, wg_x=1)
INDEXED = base._row("S_SET_GPR_IDX_ON", "(SReg_32, imm)", implicit="reads=m0,mode writes=m0,mode")
SAVED = base._row("S_ENDPGM_SAVED", "()", flags="barrier,return,terminator")


def _made_up(*code, **descriptor):
    """The kernel of ``code`` lifted: "mov", "end", ("branch", index of its target), ("cbranch", index), or
    (text, row, operands) as test_asm2raw._lifted takes it."""
    # Bits of compute_pgm_rsrc2 the descriptor of test_asm2raw.py does not name.
    rsrc2 = descriptor.pop("rsrc2_rest", 0)
    insts = []
    for n, what in enumerate(code):
        if what == "mov":
            insts.append((f"s_mov_b32 s{80 + n % 8}, s{81 + n % 8}", base.MOV, [("reg", "SGPR80"), ("reg", "SGPR81")]))
        elif what == "end":
            insts.append(("s_endpgm", base.ENDPGM, [("imm", 0)]))
        elif what[0] in ("branch", "cbranch"):
            row = base.BRANCH if what[0] == "branch" else base.CBRANCH
            offset = (what[1] - n - 1) & 0xFFFF
            insts.append((f"{row.name.lower()} {offset}", row, [("imm", offset)]))
        else:
            insts.append(what)
    kd = bytearray(base._descriptor(**{**LAUNCH, **descriptor}))
    kd[52:56] = (int.from_bytes(kd[52:56], "little") | rsrc2).to_bytes(4, "little")
    lifted = base._lifted(insts, descriptor=bytes(kd))
    assert not lifted.problems, lifted.problems
    return lifted


def _refusal(lifted, *ranges) -> str:
    with pytest.raises(split.Refused) as refused:
        split.plan(lifted, list(ranges))
    assert "\n" not in str(refused.value)
    return str(refused.value)


# A loop from 0x1008 to 0x1010 between two parts.
LOOP = ("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", "mov", "end")
RANGE = (0x1008, 0x1010)


@pytest.mark.l0_backend_agnostic
def test_the_regions_are_named_by_their_place_and_an_empty_part_is_left_out():
    lifted = _made_up("mov", "mov", "mov", "mov", "mov", "mov", "end")

    def cut(*ranges):
        regions, _labels = split.plan(lifted, list(ranges))
        return [(r.name, r.items[0].inst.addr, r.items[-1].inst.addr, r.behind) for r in regions]

    assert cut((0x1008, 0x100C)) == [
        ("part0", 0x1000, 0x1004, 0x1008),
        ("range1", 0x1008, 0x100C, 0x1010),
        ("part1", 0x1010, 0x1014, 0x1018),
    ]
    # A range at the kernel's start, two back to back, one that ends in front of the last s_endpgm: the part
    # there has no instruction, and the others keep their numbers. The ranges are given in any order.
    assert [name for name, *_ in cut((0x1000, 0x1004))] == ["range1", "part1"]
    assert [name for name, *_ in cut((0x1008, 0x100C), (0x1004, 0x1004))] == ["part0", "range1", "range2", "part2"]
    assert [name for name, *_ in cut((0x100C, 0x1014))] == ["part0", "range1"]
    assert cut((0x1000, 0x1014)) == [("range1", 0x1000, 0x1014, 0x1018)]
    # The last instruction is in no region: the compiler writes it.
    assert all(item.row.name != "S_ENDPGM" for r in split.plan(lifted, [(0x1000, 0x1014)])[0] for item in r.items)
    assert split.PART.format(0) == "part0" and split.RANGE.format(1) == "range1"


@pytest.mark.l0_backend_agnostic
def test_the_ranges_of_a_split_are_instructions_of_the_kernel_and_apart():
    lifted = _made_up("mov", "mov", "mov", "mov", "end")
    assert "0x1006 is not the address of an instruction" in _refusal(lifted, (0x1004, 0x1006))
    assert "0x2000 is not the address of an instruction" in _refusal(lifted, (0x2000, 0x2004))
    # The kernel's last instruction is no instruction of a range.
    assert "0x1010 is not the address of an instruction of the kernel in front of its last one" in _refusal(
        lifted, (0x1008, 0x1010)
    )
    assert "0x1008:0x1004: the range ends in front of its first instruction" in _refusal(lifted, (0x1008, 0x1004))
    assert "0x1004:0x100c: the range lies over the range in front of it" in _refusal(
        lifted, (0x1004, 0x100C), (0x1000, 0x1008)
    )
    assert all(split.SPLIT_FLAG in _refusal(lifted, bad) for bad in ((0x1006, 0x1008), (0x1008, 0x1004)))


@pytest.mark.l0_backend_agnostic
def test_a_branch_stays_in_its_region_or_goes_to_the_first_instruction_behind_it():
    # 0x1008..0x1014 is the range: its back branch, and a branch out of it to the instruction behind it.
    lifted = _made_up("mov", "mov", "mov", ("cbranch", 6), "mov", ("cbranch", 2), "mov", ("branch", 8), "end")
    regions, labels = split.plan(lifted, [(0x1008, 0x1014)])
    assert labels == {0x100C: "L_1018", 0x1014: "L_1008", 0x101C: "L_1020"}
    text = split.write(lifted, "gfx942", regions, labels)
    kernel, _values = base._kernel_of(text)
    bodies = {ast.unparse(node.items[0]).split("'")[1]: node.body for node in kernel.body if isinstance(node, ast.With)}
    assert list(bodies) == ["part0", "range1", "part1"]
    # The label of the instruction behind a region stands at the region's end, and the branch names it; the
    # part behind it, whose own branch goes to the end of the kernel, has its label at its end too.
    assert [ast.unparse(statement) for statement in bodies["range1"]] == [
        "mir = fx.rocdl.mir",
        "r.label('L_1008')",
        "mir('S_MOV_B32', 's80', 's81')",
        "mir('S_CBRANCH_SCC1', 'L_1018')",
        "mir('S_MOV_B32', 's80', 's81')",
        "mir('S_CBRANCH_SCC1', 'L_1008')",
        "r.label('L_1018')",
    ]
    assert [ast.unparse(statement) for statement in bodies["part1"]][-2:] == [
        "mir('S_BRANCH', 'L_1020')",
        "r.label('L_1020')",
    ]
    assert '        mir("S_CBRANCH_SCC1", "L_1018")  # s_cbranch_scc1 L_1018\n' in text


@pytest.mark.l0_backend_agnostic
def test_a_branch_into_a_range_from_outside_is_refused():
    # From the part in front into the range, and to its first instruction; from the part behind into it.
    inside = _made_up("mov", ("cbranch", 3), "mov", "mov", ("cbranch", 2), "mov", "end")
    said = _refusal(inside, RANGE)
    assert said.startswith("0x1004: 's_cbranch_scc1 L_100c' enters the range 0x1008:0x1010 from outside it"), said
    top = _made_up(("cbranch", 2), "mov", "mov", "mov", ("cbranch", 2), "mov", "end")
    assert _refusal(top, RANGE).startswith("0x1000: 's_cbranch_scc1 L_1008' enters the range 0x1008:0x1010")
    back = _made_up("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", ("branch", 3), "end")
    assert _refusal(back, RANGE).startswith("0x1018: 's_branch L_100c' enters the range 0x1008:0x1010")
    # Out of one range into the next one: the first instruction behind it, and still a way into a range.
    pair = _made_up("mov", ("cbranch", 3), ("cbranch", 0), "mov", ("cbranch", 3), "end")
    assert _refusal(pair, (0x1000, 0x1008), (0x100C, 0x1010)).startswith(
        "0x1004: 's_cbranch_scc1 L_100c' enters the range 0x100c:0x1010 from outside it"
    )


@pytest.mark.l0_backend_agnostic
def test_a_branch_out_of_a_range_to_another_place_than_behind_it_is_refused():
    far = _made_up("mov", "mov", "mov", ("cbranch", 6), ("cbranch", 2), "mov", "mov", "end")
    said = _refusal(far, RANGE)
    assert said.startswith("0x100c: 's_cbranch_scc1 L_1018' leaves the range 0x1008:0x1010 to another place"), said
    assert "the first instruction behind it (0x1014)" in said
    # To the kernel's end, and back in front of the range.
    end = _made_up("mov", "mov", "mov", ("cbranch", 7), ("cbranch", 2), "mov", "mov", "end")
    assert _refusal(end, RANGE).startswith("0x100c: 's_cbranch_scc1 L_101c' leaves the range 0x1008:0x1010")
    front = _made_up("mov", "mov", "mov", ("cbranch", 0), ("cbranch", 2), "mov", "mov", "end")
    assert _refusal(front, RANGE).startswith("0x100c: 's_cbranch_scc1 L_1000' leaves the range 0x1008:0x1010")


@pytest.mark.l0_backend_agnostic
def test_a_branch_between_the_parts_in_front_of_and_behind_a_range_is_refused():
    over = _made_up("mov", ("cbranch", 6), "mov", "mov", ("cbranch", 2), "mov", "mov", "end")
    said = _refusal(over, RANGE)
    assert said.startswith("0x1004: 's_cbranch_scc1 L_1018' goes between the parts in front of and behind a range")
    assert "from part0 to part1" in said
    around = _made_up("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", ("cbranch", 1), "end")
    said = _refusal(around, RANGE)
    assert said.startswith("0x1018: 's_cbranch_scc1 L_1004' goes between the parts") and "from part1 to part0" in said
    # The end of the kernel is the first instruction behind the last part only.
    leave = _made_up("mov", ("cbranch", 7), "mov", "mov", ("cbranch", 2), "mov", "mov", "end")
    assert "0x1004: 's_cbranch_scc1 L_101c' goes between" in _refusal(leave, RANGE)
    assert "from part0 to the end of the kernel" in _refusal(leave, RANGE)


@pytest.mark.l0_backend_agnostic
def test_an_end_of_the_program_in_front_of_the_last_instruction_is_refused():
    early = _made_up("mov", "mov", "end", "mov", ("cbranch", 3), "mov", "end")
    said = _refusal(early, (0x100C, 0x1010))
    assert said.startswith("0x1008: 's_endpgm' ends the program in front of the kernel's last instruction"), said
    assert "LLVM refuses" in said
    # A kernel that ends another way than the compiler ends one.
    saved = _made_up("mov", "mov", ("cbranch", 1), "mov", ("s_endpgm_saved", SAVED, []))
    said = _refusal(saved, (0x1004, 0x1008))
    assert said.startswith("0x1010: the kernel's last instruction is 's_endpgm_saved'") and "'s_endpgm'" in said


@pytest.mark.l0_backend_agnostic
def test_the_indexed_register_mode_is_refused():
    on = ("s_set_gpr_idx_on s80, 1", INDEXED, [("reg", "SGPR80"), ("imm", 1)])
    lifted = _made_up("mov", "mov", "mov", on, ("cbranch", 2), "mov", "end")
    said = _refusal(lifted, RANGE)
    assert said.startswith("0x100c: 's_set_gpr_idx_on s80, 1' is an instruction of the indexed-register mode"), said
    assert "LLVM refuses" in said


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize(
    "descriptor, named",
    [
        (dict(properties=base.KERNARG_PTR | 1, user_sgprs=6), "the private segment buffer"),
        (dict(properties=base.KERNARG_PTR | base.DISPATCH_PTR, user_sgprs=4), "the dispatch pointer"),
        (dict(properties=base.KERNARG_PTR | base.QUEUE_PTR, user_sgprs=4), "the queue pointer"),
        (dict(properties=base.KERNARG_PTR | base.DISPATCH_ID, user_sgprs=4), "the dispatch id"),
        (dict(properties=base.KERNARG_PTR | 1 << 5, user_sgprs=4), "the flat scratch init"),
        (dict(properties=base.KERNARG_PTR | 1 << 6, user_sgprs=3), "the private segment size"),
        (dict(rsrc2_rest=1 << 10), "the work-group info (enable_sgpr_workgroup_info)"),
        (dict(rsrc2_rest=1), "the private segment wave offset (enable_private_segment)"),
        (dict(workitem=1), "the work-item id y (enable_vgpr_workitem_id):"),
        (dict(workitem=2), "the work-item id y and z (enable_vgpr_workitem_id):"),
        (dict(wg_x=0, wg_y=1), "the work-group id y without every axis in front of it (enable_sgpr_workgroup_id_y)"),
        (dict(wg_z=1), "the work-group id x and z without every axis in front of it (enable_sgpr_workgroup_id_x, "),
        (dict(user_sgprs=3), "3 user SGPRs (user_sgpr_count), where a split kernel has 2"),
        (dict(user_sgprs=1), "1 user SGPRs (user_sgpr_count)"),
        (dict(properties=0, user_sgprs=0), "does not have the hardware load the argument pointer"),
    ],
)
def test_a_launch_state_with_other_registers_is_refused_by_its_name(descriptor, named):
    said = _refusal(_made_up(*LOOP, **descriptor), RANGE)
    assert said.startswith(("the launch state cannot be reproduced: ", "the kernel descriptor")) and named in said, said
    # A value that moves the work-group ids is named, and not counted.
    assert "user_sgpr_count" not in said or "properties" not in descriptor, said


@pytest.mark.l0_backend_agnostic
def test_what_the_launch_state_cannot_have_is_said_in_one_line_with_what_a_split_kernel_has():
    lifted = _made_up(*LOOP, properties=base.KERNARG_PTR | base.QUEUE_PTR, user_sgprs=4, workitem=1)
    assert _refusal(lifted, RANGE) == (
        "the launch state cannot be reproduced: the queue pointer (enable_sgpr_queue_ptr), the work-item id y "
        "(enable_vgpr_workitem_id): a kernel is split only with the argument pointer, the work-group ids x, x and y "
        "or x, y and z, and the work-item id x"
    )
    # --ranges gives it as the reason of every range.
    assert split.ranges_text(lifted).split("  ")[-1].startswith("the launch state cannot be reproduced: the queue")


@pytest.mark.l0_backend_agnostic
def test_the_launch_values_follow_the_descriptor():
    def values(**descriptor):
        return split.launch_values(base.co.descriptor_fields(base._descriptor(**{**LAUNCH, **descriptor})))

    assert values(wg_x=0) == {
        "s0": ("s[0:1]", "kernarg", "fx.rocdl.kernarg_segment_ptr()"),
        "s1": ("s[0:1]", "kernarg", "fx.rocdl.kernarg_segment_ptr()"),
        "v0": ("v0", "item_x", "fx.Int32(fx.thread_idx.x)"),
    }
    assert values()["s2"] == ("s2", "group_x", "fx.Int32(fx.block_idx.x)") and "s3" not in values()
    assert values(wg_y=1, wg_z=1)["s4"] == ("s4", "group_z", "fx.Int32(fx.block_idx.z)")
    assert values(wg_y=1)["s3"] == ("s3", "group_y", "fx.Int32(fx.block_idx.y)") and "s4" not in values(wg_y=1)


@pytest.mark.l0_backend_agnostic
def test_the_loop_ranges_are_listed_with_what_refuses_each():
    # 0x1008..0x1010 inside 0x1004..0x1018, whose back branch goes around it, and a loop behind them that the
    # branch at 0x101c enters. The outer and the inner range are both listed.
    code = ("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", ("cbranch", 1), ("cbranch", 9), "mov", "mov")
    lifted = _made_up(*code, ("cbranch", 8), "end")
    assert split.ranges_text(lifted).splitlines() == [
        "0x1004:0x1018  6 instructions  can be cut",
        "0x1008:0x1010  3 instructions  0x1018: 's_cbranch_scc1 L_1004' goes between the parts in front of and "
        "behind a range, from part1 to part0: a branch goes to a label of its region",
        "0x1020:0x1028  3 instructions  0x101c: 's_cbranch_scc1 L_1024' enters the range 0x1020:0x1028 from outside "
        "it: a range is entered only by falling into it",
    ]
    assert split.ranges_text(_made_up("mov", "end")) == "no loop range: the kernel has no backward branch\n"
    # What no cut gets past is the reason of every range.
    early = _made_up("mov", "end", ("cbranch", 2), "end")
    assert split.ranges_text(early).startswith("0x1008:0x1008  1 instructions  0x1004: 's_endpgm' ends the program")


@pytest.mark.l0_backend_agnostic
def test_a_value_comes_from_the_last_region_that_wrote_it_else_the_launch_else_nowhere():
    lifted = _made_up(*LOOP, wg_y=1)
    regions, _labels = split.plan(lifted, [RANGE])
    launch = split.launch_values(base.co.descriptor_fields(lifted.func.descriptor))
    reads = {
        "part0": ["s0", "s1", "v0"],
        "range1": ["s80", "v100", "s3"],
        "part1": ["s80", "s81", "v100", "s2", "a60", "s92"],
    }
    written = {"part0": {"s80", "s81", "v100", "s82"}, "range1": {"v100", "s83"}, "part1": {"s90"}}
    wires, lines, helper = split.wire(regions, reads, written, launch, set())
    assert lines == [
        "    kernarg = fx.rocdl.kernarg_segment_ptr()",
        "    group_x = fx.Int32(fx.block_idx.x)",
        "    group_y = fx.Int32(fx.block_idx.y)",
        "    item_x = fx.Int32(fx.thread_idx.x)",
    ]
    assert helper == "_unwritten"
    # The argument pointer is one value in a pair of registers; every other value is one register.
    assert wires["part0"] == split.Wires(
        [],
        [("s[0:1]", "kernarg"), ("v0", "item_x")],
        # Read out once, for the two regions that read it.
        [("s80", "part0_s80"), ("v100", "part0_v100"), ("s81", "part0_s81")],
    )
    # A work-group id is bound where it is read first, also behind a cut.
    assert wires["range1"] == split.Wires(
        [], [("s80", "part0_s80"), ("v100", "part0_v100"), ("s3", "group_y")], [("v100", "range1_v100")]
    )
    assert wires["part1"] == split.Wires(
        ["    unwritten_a60 = _unwritten()", "    unwritten_s92 = _unwritten()"],
        [
            ("s80", "part0_s80"),
            ("s81", "part0_s81"),
            ("v100", "range1_v100"),
            ("s2", "group_x"),
            ("a60", "unwritten_a60"),
            ("s92", "unwritten_s92"),
        ],
        [],
    )
    # A name the kernel has for a parameter is not taken again.
    wires, lines, helper = split.wire(regions, reads, written, launch, {"kernarg", "part0_s80", "_unwritten"})
    assert lines[0] == "    kernarg_ = fx.rocdl.kernarg_segment_ptr()" and helper == "_unwritten_"
    assert wires["part0"].binds[0] == ("s[0:1]", "kernarg_") and wires["range1"].binds[0] == ("s80", "part0_s80_")
    assert wires["part1"].before[0] == "    unwritten_a60 = _unwritten_()"


@pytest.mark.l0_backend_agnostic
def test_one_half_of_the_argument_pointer_is_bound_alone_where_an_earlier_region_wrote_the_other():
    lifted = _made_up(*LOOP, wg_y=1)
    regions, _labels = split.plan(lifted, [RANGE])
    launch = split.launch_values(base.co.descriptor_fields(lifted.func.descriptor))

    def wire(reads, written):
        names = [region.name for region in regions]
        return split.wire(
            regions, {n: reads.get(n, []) for n in names}, {n: written.get(n, set()) for n in names}, launch, set()
        )

    entry = [
        "    kernarg = fx.rocdl.kernarg_segment_ptr()",
        "    group_x = fx.Int32(fx.block_idx.x)",
        "    group_y = fx.Int32(fx.block_idx.y)",
        "    item_x = fx.Int32(fx.thread_idx.x)",
    ]
    # range1 wrote s1: part1 takes s1 from it, and the low half of the pointer from the launch, computed in front
    # of the first region. Whether part1 reads s1 or not.
    for read in (["s0", "s1"], ["s0"]):
        wires, lines, helper = wire({"part1": read}, {"range1": {"s1", "s80"}})
        assert wires["part1"].binds == [("s0", "kernarg_s0"), ("s1", "range1_s1")][: len(read)], read
        assert lines == entry + ["    kernarg_s0 = kernarg.to(fx.Int32)"] and helper is None
    # The high half, where an earlier region wrote s0.
    wires, lines, _helper = wire({"range1": ["s1"]}, {"part0": {"s0"}})
    assert wires["range1"].binds == [("s1", "kernarg_s1")]
    assert lines[-1] == "    kernarg_s1 = (kernarg >> 32).to(fx.Int32)"
    # No earlier writer: the pair, bound once, whether a region reads one half of it or both.
    for read in (["s0"], ["s1", "s0"]):
        wires, lines, _helper = wire({"range1": read}, {"range1": {"s1"}})
        assert wires["range1"].binds == [("s[0:1]", "kernarg")] and lines == entry, read


@pytest.mark.l0_backend_agnostic
def test_what_the_hardware_loads_and_no_region_takes_from_the_launch_is_bound_in_the_first_region():
    lifted = _made_up(*LOOP, wg_y=1, wg_z=1)
    regions, _labels = split.plan(lifted, [RANGE])
    launch = split.launch_values(base.co.descriptor_fields(lifted.func.descriptor))
    # range1 reads the work-group id y, part1 reads s4 after range1 wrote it; nothing reads s0, s1, s2 or v0.
    reads = {"part0": ["s80"], "range1": ["s3"], "part1": ["s4"]}
    written = {"part0": set(), "range1": {"s4"}, "part1": set()}
    wires, lines, helper = split.wire(regions, reads, written, launch, set())
    assert wires["part0"].binds == [
        ("s80", "unwritten_s80"),
        ("s[0:1]", "kernarg"),
        ("s2", "group_x"),
        ("s4", "group_z"),
        ("v0", "item_x"),
    ]
    assert wires["range1"].binds == [("s3", "group_y")] and wires["part1"].binds == [("s4", "range1_s4")]
    assert len(lines) == 5 and lines[3] == "    group_z = fx.Int32(fx.block_idx.z)"


@pytest.mark.l0_backend_agnostic
def test_the_generated_file_states_the_rules_and_follows_them():
    lifted = _made_up(*LOOP)
    regions, labels = split.plan(lifted, [RANGE])
    whole = tool.write_py(lifted, "gfx942")
    bare = split.write(lifted, "gfx942", regions, labels)
    wires = {
        "part0": split.Wires([], [("s[0:1]", "kernarg")], [("s80", "part0_s80")]),
        "part1": split.Wires(
            ["    unwritten_v104 = _unwritten()"], [("s80", "part0_s80"), ("v104", "unwritten_v104")], []
        ),
    }
    launch = ["    kernarg = fx.rocdl.kernarg_segment_ptr()"]
    text = split.write(lifted, "gfx942", regions, labels, wires, launch, "_unwritten")
    for file in (bare, text):
        # The head of asm2raw.py's file, with the rules, one line each, in place of its paragraph.
        assert file.splitlines()[0] == whole.splitlines()[0]
        tree = ast.parse(file)
        doc = ast.get_docstring(tree)
        assert "cut into 3 regions, in the kernel's order: part0, range1, part1." in doc.replace("\n", " ")
        rules = [line for line in doc.splitlines() if line[:2] in ("1.", "2.", "3.", "4.")]
        assert [rule[:2] for rule in rules] == ["1.", "2.", "3.", "4."]
        assert "hardware loads at launch is bound" in rules[0] and "last s_endpgm is not written" in rules[1]
        assert 'preserves=("exec", "mode")' in rules[2] and "undefined value, _unwritten()" in rules[3]
        assert max(len(line) for line in file.splitlines()) <= 120
        # The hints of a kernel that is one region are not written; the others are.
        (hints,) = [
            node.value for node in tree.body if isinstance(node, ast.Assign) and node.targets[0].id == "COMPILE_HINTS"
        ]
        assert not set(ast.literal_eval(hints)) & set(split.WHOLE_KERNEL_HINTS) and "ieee_mode" in ast.literal_eval(
            hints
        )
        assert file.endswith(whole[whole.index("\n\ndef build()") :])
        assert file.count("with fx.region(") == 3 == file.count('compiler="none", preserves=("exec", "mode")) as r:')
        assert "S_ENDPGM" not in file and file.count("        mir(") == len(lifted.items) - 1
    # Nothing in the kernel but the regions, and nothing in a region but its instructions, where no value passes.
    (kernel,) = [node for node in ast.parse(bare).body if isinstance(node, ast.FunctionDef) and node.name == "k"]
    assert [type(node) for node in kernel.body[1:]] == [ast.With] * 3
    assert "def _unwritten" not in bare and "kernarg_segment_ptr" not in bare and "mlir_undef" not in bare
    assert "r.bind(" not in bare and "r.read(" not in bare
    # With values: the launch value in front of the first region, the undefined one in front of its region,
    # the binds in front of the first instruction and the reads behind the last.
    tree = ast.parse(text)
    (helper,) = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_unwritten"]
    assert ast.unparse(helper.body[-1]) == "return fx.Int32(llvm.mlir_undef(T.i32))"
    (kernel,) = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "k"]
    shape = [ast.unparse(node).splitlines()[0] for node in kernel.body[1:]]
    assert shape == [
        "kernarg = fx.rocdl.kernarg_segment_ptr()",
        "with fx.region('part0', mode='manual', compiler='none', preserves=('exec', 'mode')) as r:",
        "with fx.region('range1', mode='manual', compiler='none', preserves=('exec', 'mode')) as r:",
        "unwritten_v104 = _unwritten()",
        "with fx.region('part1', mode='manual', compiler='none', preserves=('exec', 'mode')) as r:",
    ]
    first, last = kernel.body[2], kernel.body[5]
    assert [ast.unparse(s) for s in first.body][:2] == ["mir = fx.rocdl.mir", "r.bind('s[0:1]', kernarg)"]
    assert ast.unparse(first.body[-1]) == "part0_s80 = r.read('s80', fx.Int32)"
    assert [ast.unparse(s) for s in last.body][1:3] == ["r.bind('s80', part0_s80)", "r.bind('v104', unwritten_v104)"]


def _trial(stderr="", ok=False, report=None):
    """A compile that ended with ``stderr`` and the region report at ``report``, as the tool takes a compile; and
    {name: text} of the files it was given."""
    seen = {}

    def trial(name, text):
        seen[name] = text
        return ok, subprocess.CompletedProcess([], 0 if ok else 1, "", stderr), report

    return trial, seen


# In front of RANGE: a load into four registers from the argument pointer, a copy of EXEC; behind it: a read of an
# accumulation register.
LOAD = base._row("S_LOAD_DWORDX4_IMM", "(SReg_128, SReg_64, i32imm)", defs=1)
MOV64 = base._row("S_MOV_B64", "(SReg_64, SReg_64)", defs=1)
ACC = base._row("V_ACCVGPR_READ_B32", "(VGPR_32, AGPR_32)", defs=1)
NAMED = (
    (
        "s_load_dwordx4 s[84:87], s[0:1], 0x0",
        LOAD,
        [("reg", "SGPR84_SGPR85_SGPR86_SGPR87"), ("reg", "SGPR0_SGPR1"), ("imm", 0)],
    ),
    ("s_mov_b64 s[86:87], exec", MOV64, [("reg", "SGPR86_SGPR87"), ("reg", "EXEC")]),
    "mov",
    "mov",
    ("cbranch", 2),
    ("v_accvgpr_read_b32 v102, a60", ACC, [("reg", "VGPR102"), ("reg", "AGPR60")]),
    "end",
)


@pytest.mark.l0_backend_agnostic
def test_what_a_region_reads_first_and_writes_is_what_the_region_report_of_one_compile_says(tmp_path):
    lifted = _made_up(*NAMED)
    regions, labels = split.plan(lifted, [RANGE])
    report = tmp_path / "k.regions.json"
    said = {"part0": (["s[0:1]", "exec"], ["s[84:87]", "scc"]), "range1": ([], ["s80"]), "part1": (["a60"], ["v102"])}
    entries = [{"name": name, "read_first": first, "written": written} for name, (first, written) in said.items()]
    report.write_text(json.dumps({"raw_regions": entries}))
    trial, seen = _trial(ok=True, report=str(report))
    # A register that is no vector, scalar or accumulation register is no value of the split.
    assert split.read_and_written(lifted, "gfx942", regions, labels, trial) == (
        {"part0": ["s0", "s1"], "range1": [], "part1": ["a60"]},
        {"part0": {"s84", "s85", "s86", "s87"}, "range1": {"s80"}, "part1": {"v102"}},
    )
    # One compile, with a placeholder bound in each region to every register its instructions name.
    assert list(seen) == ["lists"]
    kernel, _values = base._kernel_of(seen["lists"])
    binds = {
        ast.unparse(node.items[0]).split("'")[1]: [ast.unparse(s) for s in node.body if "r.bind(" in ast.unparse(s)]
        for node in kernel.body
        if isinstance(node, ast.With)
    }
    assert binds == {
        "part0": [f"r.bind('{register}', 0)" for register in ("s84", "s85", "s86", "s87", "s0", "s1")],
        "range1": ["r.bind('s80', 0)", "r.bind('s81', 0)"],
        "part1": ["r.bind('v102', 0)", "r.bind('a60', 0)"],
    }
    assert split.singles(["s[4:6]", "v100", "a[60:61]", "vcc", "exec", "scc", "ttmp3"]) == (
        ["s4", "s5", "s6", "v100", "a60", "a61"],
        ["vcc", "exec", "scc", "ttmp3"],
    )


@pytest.mark.l0_backend_agnostic
def test_a_region_llvm_refuses_in_that_compile_is_refused_in_its_words(tmp_path):
    lifted = _made_up(*LOOP)
    regions, labels = split.plan(lifted, [RANGE])

    def refused(trial) -> str:
        with pytest.raises(split.Refused) as caught:
            split.read_and_written(lifted, "gfx942", regions, labels, trial)
        return str(caught.value)

    flag = (
        "RegionError: in function k void (): fly.mir.raw: raw region 2: reads scc before the raw region writes it "
        "(first at pos 0 ('S_ADDC_U32')): a flag cannot be passed into a raw region\n"
        '  note: raw region 2 is the region "range1"\n'
    )
    assert refused(_trial(flag)[0]) == (
        "range1: LLVM refuses: reads scc before the raw region writes it (first at pos 0 ('S_ADDC_U32')): a flag "
        "cannot be passed into a raw region"
    )
    # A register no value can be bound to.
    other = flag.replace("scc", "ttmp3").replace("): a flag cannot be passed into a raw region", "), and no value is")
    assert refused(_trial(other)[0]).startswith("range1: LLVM refuses: reads ttmp3 before the raw region writes it")
    # A compile that failed another way: its last error.
    assert refused(_trial("Traceback\nValueError: refused by the front end\n")[0]) == (
        "the kernel with placeholders for its values did not compile: ValueError: refused by the front end"
    )
    report = tmp_path / "k.regions.json"
    report.write_text(json.dumps({"raw_regions": [{"name": "part0"}]}))
    assert refused(_trial(ok=True, report=str(report))[0]).endswith("does not have the region range1, part1")
    assert refused(_trial(ok=True)[0]).endswith("does not have the region part0, range1, part1")


# --------------------------------------------------------------------------------------------------
# End to end: kernels assembled here, cut, compiled again, compared

# Written for this test: the frame of a kernel ({body}), with what its descriptor asks for ({ask}).
FRAME = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
\t.text
\t.globl\t{name}
\t.p2align\t8
\t.type\t{name},@function
{name}:
{body}.Lend:
\t.size\t{name}, .Lend-{name}

\t.rodata
\t.p2align\t6
\t.amdhsa_kernel {name}
\t\t.amdhsa_kernarg_size 16
\t\t.amdhsa_user_sgpr_count 2
\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1
\t\t.amdhsa_system_sgpr_workgroup_id_x 1
{ask}\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr {vgprs}
\t\t.amdhsa_next_free_sgpr {sgprs}
\t\t.amdhsa_accum_offset {accum}
\t\t.amdhsa_reserve_vcc 0
\t.end_amdhsa_kernel

\t.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.target: amdgcn-amd-amdhsa--gfx942
amdhsa.kernels:
  - .name: {name}
    .symbol: {name}.kd
    .kernarg_segment_size: 16
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 64
    .sgpr_count: {sgprs}
    .vgpr_count: {vgprs}
    .max_flat_workgroup_size: 256
    .args:
      - {{ .name: out, .offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global }}
      - {{ .name: n, .offset: 8, .size: 4, .value_kind: by_value }}
...
\t.end_amdgpu_metadata
"""

# One loop between two parts. In front of it: the arguments, a counter and a sum for the loop, a value for the
# code behind it. The loop leaves for the first instruction behind it, which is the top of a second loop. Behind
# it: both work-group ids and the work-item id, three registers nothing wrote, a write of EXEC, the store.
ONE = """\
\ts_load_dwordx2 s[80:81], s[0:1], 0x0
\ts_load_dword s82, s[0:1], 0x8
\ts_mov_b32 s83, 0
\ts_mov_b32 s84, 3
\tv_mov_b32_e32 v100, 0
\ts_waitcnt lgkmcnt(0)
.Lloop:
\tv_add_u32_e32 v100, s83, v100
\ts_add_u32 s83, s83, 1
\ts_cmp_eq_u32 s83, 9
\ts_cbranch_scc1 .Lbehind
\ts_cmp_lt_u32 s83, s82
\ts_cbranch_scc1 .Lloop
.Lbehind:
\tv_add_u32_e32 v100, s84, v100
\ts_sub_u32 s84, s84, 1
\ts_cmp_lg_u32 s84, 0
\ts_cbranch_scc1 .Lbehind
\tv_add_u32_e32 v100, s2, v100
\tv_add_u32_e32 v100, s3, v100
\tv_add_u32_e32 v101, v100, v0
\tv_add_u32_e32 v101, v101, v104
\tv_add_u32_e32 v101, s92, v101
\tv_accvgpr_read_b32 v102, a60
\tv_add_u32_e32 v101, v101, v102
\ts_mov_b64 s[86:87], exec
\ts_mov_b64 exec, s[86:87]
\tv_lshlrev_b32_e32 v103, 2, v0
\tglobal_store_dword v103, v101, s[80:81]
\ts_endpgm
"""
# The descriptor declares more registers than the code names: 128 VGPRs and 64 AGPRs.
ONE_ASKS = dict(ask="\t\t.amdhsa_system_sgpr_workgroup_id_y 1\n", vgprs=192, accum=128, sgprs=96)

# Three loops: at the kernel's start, directly behind it, and up to the last instruction in front of s_endpgm,
# which its branch out of the loop goes to. The first two count in the register of the work-group id; the code
# between reads the argument pointer and the work-item id. The descriptor asks for a denormal mode.
TWO = """\
.Lone:
\ts_sub_u32 s2, s2, 1
\ts_cmp_gt_i32 s2, 0
\ts_cbranch_scc1 .Lone
.Ltwo:
\ts_add_u32 s2, s2, 2
\ts_cmp_lt_i32 s2, 8
\ts_cbranch_scc1 .Ltwo
\ts_load_dword s80, s[0:1], 0x8
\tv_mov_b32_e32 v100, v0
\ts_mov_b32 s81, 0
\ts_waitcnt lgkmcnt(0)
.Lthree:
\tv_add_u32_e32 v100, s2, v100
\ts_add_u32 s81, s81, 1
\ts_cmp_eq_u32 s81, s80
\ts_cbranch_scc1 .Lout
\ts_cmp_lt_u32 s81, 16
\ts_cbranch_scc1 .Lthree
.Lout:
\ts_endpgm
"""
TWO_ASKS = dict(ask="\t\t.amdhsa_float_denorm_mode_32 0\n", vgprs=104, accum=104, sgprs=80)

# The loop reads the carry that the instruction in front of it leaves in SCC.
CARRY = """\
\ts_mov_b32 s81, 0
\ts_cmp_eq_u32 s2, 0
.Lloop:
\ts_addc_u32 s81, s81, 1
\ts_cmp_lt_u32 s81, 8
\ts_cbranch_scc1 .Lloop
\ts_endpgm
"""
# The loop writes s85 on one of its two ways out only, and the code behind the loop reads it.
ONE_WAY = """\
\ts_mov_b32 s83, 0
\ts_mov_b32 s85, 7
.Lloop:
\ts_add_u32 s83, s83, 1
\ts_cmp_eq_u32 s83, 9
\ts_cbranch_scc1 .Lbehind
\ts_mov_b32 s85, s83
\ts_cmp_lt_u32 s83, 4
\ts_cbranch_scc1 .Lloop
.Lbehind:
\tv_mov_b32_e32 v100, s85
\ts_endpgm
"""
# A branch to an address in a register.
JUMP = """\
\ts_mov_b32 s80, 0
.Lloop:
\ts_add_u32 s80, s80, 1
\ts_cmp_lt_u32 s80, 8
\ts_cbranch_scc1 .Lloop
\ts_setpc_b64 s[82:83]
\ts_endpgm
"""
PLAIN = dict(ask="", vgprs=104, accum=104, sgprs=80)
# The loop writes one half of the argument pointer ({wrote}); the code behind it reads both halves.
HALF = """\
\ts_mov_b32 s80, 0
.Lloop:
\ts_add_u32 s80, s80, 1
\ts_mov_b32 {wrote}, s80
\ts_cmp_lt_u32 s80, 8
\ts_cbranch_scc1 .Lloop
\tv_mov_b32_e32 v100, s0
\tv_mov_b32_e32 v101, s1
\ts_endpgm
"""


def _run(llvm, code_object: Path, out: Path, *extra):
    """(exit status, what the tool printed) of the tool on ``code_object`` with the flags ``extra``."""
    argv = [str(code_object), "--out", str(out), "--lld", base.LINKER, "--list", llvm["list"], *extra]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        rc = tool.main(argv)
    return rc, printed.getvalue()


def _loops(llvm, code_object: Path, out: Path, name: str):
    """The loop ranges of the kernel as the tool lists them: [(the range as --split takes it, the rest of its line)]."""
    rc, printed = _run(llvm, code_object, out, "--func", name, split.RANGES_FLAG)
    assert rc == 0, printed
    return [tuple(line.split("  ", 1)) for line in printed.splitlines()[1:]]


def _cut(llvm, code_object: Path, out: Path, name: str, ranges, *extra):
    """(exit status, report) of --split at ``ranges`` with --emit py; skips where FlyDSL has no none level."""
    rc, printed = _run(
        llvm, code_object, out, "--func", name, "--emit", "py", split.SPLIT_FLAG, ",".join(ranges), *extra
    )
    if "No module named" in printed or "NotImplementedError" in printed:
        pytest.skip(f'needs FlyDSL with compiler="none": {printed.strip().splitlines()[-1]}')
    return rc, printed


def _regions(out: Path, name: str):
    """{region name: (bound, read, edge)} of the region report a checked split keeps."""
    report = json.loads((out / f"{name}{split.SUFFIX}.region.json").read_text())
    return {
        entry["name"]: ([b["reg"] for b in entry["bound"]], [r["reg"] for r in entry["read"]], entry["edge"])
        for entry in report["raw_regions"]
    }


@base.end_to_end
def test_a_kernel_cut_at_one_range_compiles_to_the_same_instructions_with_nothing_at_the_edges(llvm):
    work = llvm["work"] / "one"
    original = base._assemble(llvm, work / "one.co", FRAME.format(name="one_kernel", body=ONE, **ONE_ASKS))
    loops = _loops(llvm, original, work / "out", "one_kernel")
    # The second loop is not one to cut at: the first loop's branch out goes to its top.
    assert loops[0][1].split("  ")[:2] == ["6 instructions", "can be cut"]
    assert (
        loops[1][1].startswith("4 instructions  ") and f"enters the range {loops[1][0]} from outside it" in loops[1][1]
    )
    rc, report = _cut(llvm, original, work / "out", "one_kernel", [loops[0][0]], "--check")
    lines = report.splitlines()
    assert (
        lines[1] == f"regions: part0 (6 instructions), range1 {loops[0][0]} (6 instructions), part1 (15 instructions)"
    )
    assert lines[2:4] == ["instruction identity: same", "launch state: same"], report
    # The descriptor declared more registers than the code names: LLVM's counts are shown, and decide nothing.
    assert (
        lines[4] == f"{split.COUNTS_REFERENCE}: accum_offset 31 -> 26, granulated_workitem_vgpr_count 23 -> 21"
    ), report
    assert "edge: 0" in lines and "SPLIT FAILED" not in report and rc == 0
    # The registers bound to the undefined value, by region, as the whole kernel's report words them.
    assert lines[-1] == "undefined reads: part1: s92 v104 a60", report
    produced = sorted(path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name)
    assert produced == [f"one_kernel{split.SUFFIX}.{kind}" for kind in ("hsaco", "py", "region.json", "report.txt")]
    assert (work / "out" / f"one_kernel{split.SUFFIX}.report.txt").read_text() == report
    rebuilt = base._kernel(work / "out" / f"one_kernel{split.SUFFIX}.hsaco", "one_kernel")
    assert rebuilt.code == base._kernel(original, "one_kernel").code

    regions = _regions(work / "out", "one_kernel")
    assert list(regions) == ["part0", "range1", "part1"]
    assert all(edge == [] for _bound, _read, edge in regions.values())
    # In front of the range: the argument pointer; out of it, what the loop and the code behind the loop read.
    assert regions["part0"][0] == ["s[0:1]"]
    assert regions["part0"][1] == ["s82", "s83", "v100", "s80", "s81", "s84"]
    # Through the range: the counter's bound and the sum go in, the sum comes out; s84, s80 and s81 pass it by.
    assert regions["range1"][:2] == (["s82", "s83", "v100"], ["v100"])
    # Behind the range: the ids of the launch, and three registers that nothing wrote.
    assert regions["part1"][0] == ["s2", "s3", "s80", "s81", "s84", "s92", "v0", "v100", "v104", "a60"]
    text = (work / "out" / f"one_kernel{split.SUFFIX}.py").read_text()
    for line in (
        "    group_x = fx.Int32(fx.block_idx.x)",
        "    group_y = fx.Int32(fx.block_idx.y)",
        "    item_x = fx.Int32(fx.thread_idx.x)",
        "    unwritten_s92 = _unwritten()",
        '        r.bind("s2", group_x)',
        '        r.bind("s84", part0_s84)',
        '        r.bind("v100", range1_v100)',
        '        r.bind("a60", unwritten_a60)',
    ):
        assert line + "\n" in text, line
    # The loop's branch to the instruction behind it names a label at the loop's end; the part behind has a
    # label of the same name at its top, for its own loop.
    behind = loops[1][0].split(":")[0][2:]
    assert text.count(f'        r.label("L_{behind}")\n') == 2
    end = text.index(f'        r.label("L_{behind}")\n')
    assert text[end:].startswith(f'        r.label("L_{behind}")\n        range1_v100 = r.read("v100", fx.Int32)\n')


@base.end_to_end
def test_ranges_at_the_start_back_to_back_and_at_the_end_compile_to_the_same_instructions(llvm):
    work = llvm["work"] / "two"
    original = base._assemble(llvm, work / "two.co", FRAME.format(name="two_kernel", body=TWO, **TWO_ASKS))
    loops = _loops(llvm, original, work / "out", "two_kernel")
    assert [verdict.split("  ")[1] for _range, verdict in loops] == ["can be cut"] * 3
    # The ranges in another order than the kernel's.
    rc, report = _cut(llvm, original, work / "out", "two_kernel", [loops[n][0] for n in (2, 0, 1)], "--check")
    lines = report.splitlines()
    assert lines[1] == (
        f"regions: range1 {loops[0][0]} (3 instructions), range2 {loops[1][0]} (3 instructions), "
        f"part2 (4 instructions), range3 {loops[2][0]} (6 instructions)"
    )
    # The mode the descriptor asks for is a compile hint of the split kernel as of the whole one.
    assert lines[2:4] == ["instruction identity: same", "launch state: same"], report
    assert lines[4] == f"{split.COUNTS_REFERENCE}: same" and "edge: 0" in lines and rc == 0, report
    rebuilt = base._kernel(work / "out" / f"two_kernel{split.SUFFIX}.hsaco", "two_kernel")
    assert rebuilt.code == base._kernel(original, "two_kernel").code
    regions = _regions(work / "out", "two_kernel")
    assert list(regions) == ["range1", "range2", "part2", "range3"]
    assert all(edge == [] for _bound, _read, edge in regions.values())
    # The work-group id is bound in the first range, the other launch values in the part that reads them first.
    assert [regions[name][0] for name in regions] == [["s2"], ["s2"], ["s[0:1]", "v0"], ["s2", "s80", "s81", "v100"]]
    assert [regions[name][1] for name in regions] == [["s2"], ["s2"], ["s80", "s81", "v100"], []]
    text = (work / "out" / f"two_kernel{split.SUFFIX}.py").read_text()
    assert "_unwritten" not in text.replace("_unwritten().", "") and "S_ENDPGM" not in text
    # The branch out of the last loop goes to the kernel's end: a label at the end of the last region.
    end = f'        mir("S_CBRANCH_SCC1", "L_{loops[2][0].split(":")[0][2:]}")'
    assert text[text.index(end) :].split("\n")[1].startswith('        r.label("L_') and "\n\n\ndef build()" in text


@base.end_to_end
def test_a_split_is_compiled_once_and_once_more_for_its_check(llvm, monkeypatch):
    module = importlib.import_module("asm2raw_split")
    compiles = []

    def counted(*args):
        compiles.append(args[0])
        return compile_py(*args)

    compile_py = module.compile_py
    monkeypatch.setattr(module, "compile_py", counted)
    work = llvm["work"] / "count"
    original = base._assemble(llvm, work / "count.co", FRAME.format(name="count_kernel", body=TWO, **TWO_ASKS))
    spans = [span for span, _verdict in _loops(llvm, original, work / "out", "count_kernel")]
    for extra, count in (((), 1), (("--check",), 2)):
        compiles.clear()
        rc, report = _cut(llvm, original, work / "out", "count_kernel", spans, *extra)
        assert rc == 0 and len(compiles) == count, (extra, compiles, report)


@base.end_to_end
def test_a_flag_read_across_a_cut_is_refused_in_llvms_words(llvm):
    work = llvm["work"] / "carry"
    original = base._assemble(llvm, work / "carry.co", FRAME.format(name="carry_kernel", body=CARRY, **PLAIN))
    ((loop, verdict),) = _loops(llvm, original, work / "out", "carry_kernel")
    assert verdict.split("  ")[:2] == ["3 instructions", "can be cut"]
    rc, printed = _cut(llvm, original, work / "out", "carry_kernel", [loop])
    assert rc == 1 and printed.splitlines()[-1] == (
        "NOT SPLIT: range1: LLVM refuses: reads scc before the raw region writes it (first at pos 0 "
        "('S_ADDC_U32')): a flag cannot be passed into a raw region"
    ), printed
    assert not [path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name or path.is_dir()]


@base.end_to_end
def test_a_refusal_of_the_result_is_said_in_llvms_words_and_fails_the_check(llvm):
    """LLVM takes a value out of a region only if the region writes its register on every way to its end."""
    work = llvm["work"] / "one_way"
    original = base._assemble(llvm, work / "one_way.co", FRAME.format(name="one_way_kernel", body=ONE_WAY, **PLAIN))
    ((loop, _verdict),) = _loops(llvm, original, work / "out", "one_way_kernel")
    rc, report = _cut(llvm, original, work / "out", "one_way_kernel", [loop], "--check")
    assert rc == 1 and report.splitlines()[2:] == [
        "check: the FlyDSL kernel did not compile",
        "  detail: exit status 1",
        "  detail: range1: LLVM refuses: the value read from s85 is neither written by the raw region on every "
        "path nor bound",
        f"SPLIT FAILED: it did not compile; one_way_kernel{split.SUFFIX}.py and its code object are not kept",
    ], report
    produced = sorted(path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name)
    assert produced == [f"one_way_kernel{split.SUFFIX}.report.txt"]


@base.end_to_end
def test_a_check_that_fails_keeps_the_reports_and_not_the_kernel(llvm, monkeypatch):
    """Without preserves=("exec", "mode") the compiler saves and restores EXEC around the region that writes it."""
    work = llvm["work"] / "unsaved"
    original = base._assemble(llvm, work / "unsaved.co", FRAME.format(name="unsaved_kernel", body=ONE, **ONE_ASKS))
    loops = _loops(llvm, original, work / "out", "unsaved_kernel")
    monkeypatch.setattr(importlib.import_module("asm2raw_split"), "PRESERVES", ())
    rc, report = _cut(llvm, original, work / "out", "unsaved_kernel", [loops[0][0]], "--check")
    lines = report.splitlines()
    assert rc == 1 and lines[2].startswith("instruction identity: DIFFERENT"), report
    assert lines[-1].startswith("SPLIT FAILED: the instructions differ; the compiler added "), report
    assert lines[-1].endswith(f"; unsaved_kernel{split.SUFFIX}.py and its code object are not kept"), report
    produced = sorted(path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name)
    assert produced == [f"unsaved_kernel{split.SUFFIX}.{kind}" for kind in ("region.json", "report.txt")]


@base.end_to_end
def test_a_launch_state_that_differs_fails_the_check(llvm, monkeypatch):
    """The split reproduces no rounding mode: it is refused; let through, the instructions are the same and the
    kernel is not."""
    work = llvm["work"] / "round"
    asks = dict(TWO_ASKS, ask=TWO_ASKS["ask"] + "\t\t.amdhsa_float_round_mode_32 1\n")
    original = base._assemble(llvm, work / "round.co", FRAME.format(name="round_kernel", body=TWO, **asks))
    refused = "the launch state cannot be reproduced: a rounding mode of 32-bit floats (float_round_mode_32 1): "
    loops = _loops(llvm, original, work / "out", "round_kernel")
    assert loops and all(verdict.split("  ")[1].startswith(refused) for _range, verdict in loops), loops
    rc, printed = _cut(llvm, original, work / "out", "round_kernel", [loops[0][0]], "--check")
    assert rc == 1 and printed.splitlines()[-1].startswith(f"NOT SPLIT: {refused}"), printed
    assert not [path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name]
    monkeypatch.setattr(importlib.import_module("asm2raw_split"), "NOT_SET", {})
    rc, report = _cut(llvm, original, work / "out", "round_kernel", [loops[0][0]], "--check")
    lines = report.splitlines()
    assert lines[2:4] == ["instruction identity: same", "launch state: DIFFERENT (float_round_mode_32)"], report
    assert rc == 1 and lines[-1] == (
        "SPLIT FAILED: the launch state differs (float_round_mode_32); "
        f"round_kernel{split.SUFFIX}.py and its code object are not kept"
    ), report
    produced = sorted(path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name)
    assert produced == [f"round_kernel{split.SUFFIX}.{kind}" for kind in ("region.json", "report.txt")]


@base.end_to_end
def test_a_launch_state_the_split_cannot_reproduce_is_refused_before_it(llvm):
    """The hardware loads the private segment size into s2, and the work-group ids behind it."""
    work = llvm["work"] / "size"
    frame = FRAME.replace("user_sgpr_count 2\n", "user_sgpr_count 3\n")
    asks = dict(ONE_ASKS, ask=ONE_ASKS["ask"] + "\t\t.amdhsa_user_sgpr_private_segment_size 1\n")
    original = base._assemble(llvm, work / "size.co", frame.format(name="size_kernel", body=ONE, **asks))
    refused = (
        "the launch state cannot be reproduced: the private segment size (enable_sgpr_private_segment_size): a "
        "kernel is split only with the argument pointer"
    )
    loops = _loops(llvm, original, work / "out", "size_kernel")
    assert loops and all(verdict.split("  ")[1].startswith(refused) for _range, verdict in loops), loops
    rc, printed = _cut(llvm, original, work / "out", "size_kernel", [loops[0][0]], "--check")
    assert rc == 1 and printed.splitlines()[-1].startswith(f"NOT SPLIT: {refused}"), printed
    assert not [path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name or path.is_dir()]


@base.end_to_end
def test_a_work_group_id_no_code_reads_is_loaded_as_in_the_original(llvm):
    """The descriptor has the hardware load the work-group id z, which no instruction reads."""
    work = llvm["work"] / "unread"
    asks = dict(ONE_ASKS, ask=ONE_ASKS["ask"] + "\t\t.amdhsa_system_sgpr_workgroup_id_z 1\n")
    original = base._assemble(llvm, work / "unread.co", FRAME.format(name="unread_kernel", body=ONE, **asks))
    loops = _loops(llvm, original, work / "out", "unread_kernel")
    rc, report = _cut(llvm, original, work / "out", "unread_kernel", [loops[0][0]], "--check")
    lines = report.splitlines()
    assert lines[2:4] == ["instruction identity: same", "launch state: same"], report
    assert "edge: 0" in lines and "SPLIT FAILED" not in report and rc == 0, report
    # Bound in the first region, where no instruction reads it.
    regions = _regions(work / "out", "unread_kernel")
    assert regions["part0"][0] == ["s[0:1]", "s4"] and "s4" not in regions["part1"][0]


@base.end_to_end
def test_one_half_of_the_argument_pointer_read_from_the_launch_compiles_to_the_same_instructions(llvm):
    for wrote, read in (("s1", "s0"), ("s0", "s1")):
        name = f"half_{read}_kernel"
        work = llvm["work"] / name
        body = HALF.format(wrote=wrote)
        original = base._assemble(llvm, work / f"{name}.co", FRAME.format(name=name, body=body, **PLAIN))
        ((loop, _verdict),) = _loops(llvm, original, work / "out", name)
        rc, report = _cut(llvm, original, work / "out", name, [loop], "--check")
        lines = report.splitlines()
        assert lines[2:4] == ["instruction identity: same", "launch state: same"], report
        assert "edge: 0" in lines and "SPLIT FAILED" not in report and rc == 0, report
        regions = _regions(work / "out", name)
        # The part behind the loop: one half from the launch, the other out of the loop. The work-group id and
        # the work-item id, which no instruction reads, are bound in the first region.
        assert regions["part1"][0] == ["s0", "s1"] and regions["part0"][0] == ["s2", "v0"], regions
        text = (work / "out" / f"{name}{split.SUFFIX}.py").read_text()
        assert f'        r.bind("{read}", kernarg_{read})\n' in text and f'r.bind("{wrote}", range1_{wrote})' in text


@base.end_to_end
def test_a_branch_through_a_register_is_not_lifted_and_not_split(llvm):
    work = llvm["work"] / "jump"
    original = base._assemble(llvm, work / "jump.co", FRAME.format(name="jump_kernel", body=JUMP, **PLAIN))
    at = base._kernel(original, "jump_kernel").addr + 16
    for flags in ((split.RANGES_FLAG,), ("--emit", "py", split.SPLIT_FLAG, f"{at - 12:#x}:{at - 4:#x}")):
        rc, printed = _run(llvm, original, work / "out", "--func", "jump_kernel", *flags)
        assert rc == 1, printed
        assert f"NOT LIFTED: {at:#x}: 's_setpc_b64 s[82:83]' branches to an address in a register" in printed
        assert not [path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name]


@base.end_to_end
def test_the_two_flags_take_one_kernel_and_one_at_a_time(llvm, capsys):
    work = llvm["work"] / "flags"
    original = base._assemble(llvm, work / "carry.co", FRAME.format(name="carry_kernel", body=CARRY, **PLAIN))
    named = ["--func", "carry_kernel"]
    cases = [
        ([split.RANGES_FLAG], "--ranges and --split take one kernel: name it with --func"),
        ([*named, split.RANGES_FLAG, split.SPLIT_FLAG, "0:4"], "are two runs"),
        ([*named, split.RANGES_FLAG, "--compare", str(original)], "do not go with --compare"),
        ([*named, split.SPLIT_FLAG, "0:4"], "--split writes a FlyDSL kernel: give --emit py"),
        # An empty --split is given, and is no range: neither the loop ranges nor the whole kernel.
        ([*named, split.RANGES_FLAG, split.SPLIT_FLAG, ""], "are two runs"),
    ]
    for given in ("", "loop", "zz", "10", "0x10:", "0x10:0x20,"):
        said = f"--split {given.split(',')[-1]!r} is not a range A:B of two addresses as --ranges lists them"
        cases.append(([*named, "--emit", "py", split.SPLIT_FLAG, given, "--check"], said))
    lifting = [*named, "--emit", "py", split.SPLIT_FLAG, "0:4", split.LIFT_FLAG, "range2"]
    cases.append((lifting, "--lift 'range2' is not a range of this split: it has range1"))
    # Of a kernel that is not lifted too, here one without its end: the flags are refused before it is read.
    source = FRAME.format(name="carry_kernel", body=CARRY.replace("\ts_endpgm\n", ""), **PLAIN)
    endless = base._assemble(llvm, work / "endless.co", source)
    assert _run(llvm, endless, work / "endless", "--func", "carry_kernel")[0] == 1
    for code_object in (original, endless):
        for flags, said in cases:
            with pytest.raises(SystemExit) as stop:
                _run(llvm, code_object, work / "out", *flags)
            assert stop.value.code == 2 and said in capsys.readouterr().err, flags
            assert not (work / "out").exists(), flags  # nothing is left where the outputs would go
    assert f"{split.RANGES_FLAG} lists" in tool.__doc__ and split.SPLIT_FLAG in tool.__doc__
    assert f"<kernel>{split.SUFFIX}.py" in tool.__doc__
