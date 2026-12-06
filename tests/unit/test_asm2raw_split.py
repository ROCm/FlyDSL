# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tools/asm2raw_split.py: a lifted kernel cut at ranges of addresses into several none regions.

Two groups, as in test_asm2raw.py, whose helpers and kernels' conventions are used here. The first is plain
Python on instructions written here: which cuts are taken and which refused, the names of the regions, where
a value comes from, the text of the generated file, what is read out of the region report. The second assembles
small gfx942 kernels, cuts them through the tool and compiles the result with FlyDSL (no device): the same
instructions as the original, but for what the compiler adds at the edges of the regions and the region report
lists.
"""

import ast
import contextlib
import hashlib
import importlib
import io
import json
import re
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


def _planned(lifted, *ranges):
    """[(name, first address, behind)] of the regions of ``lifted`` cut at ``ranges``, and their labels."""
    regions, labels = split.plan(lifted, list(ranges))
    return [(r.name, r.items[0].inst.addr, r.behind) for r in regions], labels


def _ways(lifted, *ranges):
    return split.ways(*split.plan(lifted, list(ranges)))


# Kernels without an exit, which are written with no place and no exit: the regions (name, first
# address, instructions, span, behind), the labels, and the sha256 of the generated file.
WITHOUT_EXITS = [
    (
        LOOP,
        [RANGE],
        [("part0", 0x1000, 2, None, 0x1008), ("range1", 0x1008, 3, RANGE, 0x1014), ("part1", 0x1014, 2, None, 0x101C)],
        {0x1010: "L_1008"},
        "f8c734b7f0239a89b65761a2804cf66a76d7305747b522df16eea128666b4fee",
    ),
    (
        ("mov", "mov", "mov", ("cbranch", 6), "mov", ("cbranch", 2), "mov", ("branch", 8), "end"),
        [(0x1008, 0x1014)],
        [
            ("part0", 0x1000, 2, None, 0x1008),
            ("range1", 0x1008, 4, (0x1008, 0x1014), 0x1018),
            ("part1", 0x1018, 2, None, 0x1020),
        ],
        {0x100C: "L_1018", 0x1014: "L_1008", 0x101C: "L_1020"},
        "416483b8839ff602bda27e78127c3bfb8af99623a42784d875d2e4361e29d485",
    ),
    (
        ("mov", ("cbranch", 0), "mov", "mov", ("cbranch", 3), ("cbranch", 6), "mov", ("cbranch", 8), "end"),
        [(0x1000, 0x1004), (0x100C, 0x1010)],
        [
            ("range1", 0x1000, 2, (0x1000, 0x1004), 0x1008),
            ("part1", 0x1008, 1, None, 0x100C),
            ("range2", 0x100C, 2, (0x100C, 0x1010), 0x1014),
            ("part2", 0x1014, 3, None, 0x1020),
        ],
        {0x1004: "L_1000", 0x1010: "L_100c", 0x1014: "L_1018", 0x101C: "L_1020"},
        "6631689acf102fb1af8b8531cf8fe015253fe265143ea358658af7412ac905fa",
    ),
    # The last part ends in an unconditional branch to a label of its own.
    (
        ("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", ("branch", 6), "end"),
        [RANGE],
        [("part0", 0x1000, 2, None, 0x1008), ("range1", 0x1008, 3, RANGE, 0x1014), ("part1", 0x1014, 2, None, 0x101C)],
        {0x1010: "L_1008", 0x1018: "L_1018"},
        "9f1c9bc7f90cfcf15cad5a635c96ea5b5b530be239e595838f3f23218b869a11",
    ),
]


@pytest.mark.l0_backend_agnostic
@pytest.mark.parametrize("code, ranges, regions, labels, digest", WITHOUT_EXITS)
def test_a_kernel_cut_without_an_exit_is_planned_and_written_with_no_place(code, ranges, regions, labels, digest):
    lifted = _made_up(*code)
    planned, given = split.plan(lifted, ranges)
    assert [(r.name, r.items[0].inst.addr, len(r.items), r.span, r.behind) for r in planned] == regions
    assert given == labels and all(isinstance(label, str) for label in given.values())
    text = split.write(lifted, "gfx942", planned, given)
    assert hashlib.sha256(text.encode()).hexdigest() == digest
    # With values passed, as split() writes it.
    if code == LOOP:
        wires = {
            "part0": split.Wires([], [("s[0:1]", "kernarg")], [("s80", "part0_s80")]),
            "part1": split.Wires(
                ["    unwritten_v104 = _unwritten()"], [("s80", "part0_s80"), ("v104", "unwritten_v104")], []
            ),
        }
        launch = ["    kernarg = fx.rocdl.kernarg_segment_ptr()"]
        text = split.write(lifted, "gfx942", planned, given, wires, launch, "_unwritten")
        assert hashlib.sha256(text.encode()).hexdigest() == (
            "10ff600b7b8c853cfb652014905aa100462f25b812c6b0265a55692212c07189"
        )


@pytest.mark.l0_backend_agnostic
def test_a_branch_into_a_range_from_outside_cuts_it_or_ends_the_region_in_front():
    # Into the middle of the range: it is cut there, and its loop is entered at both pieces.
    inside = _made_up("mov", ("cbranch", 3), "mov", "mov", ("cbranch", 2), "mov", "end")
    assert _refusal(inside, RANGE) == (
        "0x1004: 's_cbranch_scc1 L_100c' cannot be an exit: two entries: the loop range1, range1_2 is entered at "
        "range1 and at range1_2"
    )
    # To the range's first instruction from the part in front: a label at that part's end, and no exit.
    top = _made_up(("cbranch", 2), "mov", "mov", "mov", ("cbranch", 2), "mov", "end")
    assert _planned(top, RANGE)[1] == {0x1000: "L_1008", 0x1010: "L_1008"}
    # From the part behind into the range: an exit to its second piece, which the range's back branch leaves.
    back = _made_up("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", ("branch", 3), "end")
    assert _planned(back, RANGE) == (
        [
            ("part0", 0x1000, 0x1008),
            ("range1", 0x1008, 0x100C),
            ("range1_2", 0x100C, 0x1014),
            ("part1", 0x1014, 0x101C),
        ],
        {0x1010: split.Exit("range1"), 0x1018: split.Exit("range1_2")},
    )
    # Out of one range to the first instruction of the next one, which is behind it: a label, no exit.
    pair = _made_up("mov", ("cbranch", 3), ("cbranch", 0), "mov", ("cbranch", 3), "end")
    assert _planned(pair, (0x1000, 0x1008), (0x100C, 0x1010))[1] == {
        0x1004: "L_100c",
        0x1008: "L_1000",
        0x1010: "L_100c",
    }


@pytest.mark.l0_backend_agnostic
def test_a_branch_out_of_a_range_to_another_place_than_behind_it_is_an_exit():
    far = _made_up("mov", "mov", "mov", ("cbranch", 6), ("cbranch", 2), "mov", "mov", "end")
    regions, labels = _planned(far, RANGE)
    assert [name for name, *_ in regions] == ["part0", "range1", "part1", "part1_2"]
    assert labels == {0x100C: split.Exit("part1_2"), 0x1010: "L_1008"}
    assert _ways(far, RANGE)["range1"] == ["part1_2", "part1"]
    # To the kernel's end: no cut, and the exit goes to END.
    end = _made_up("mov", "mov", "mov", ("cbranch", 7), ("cbranch", 2), "mov", "mov", "end")
    assert _planned(end, RANGE)[1] == {0x100C: split.Exit(split.END), 0x1010: "L_1008"}
    assert _ways(end, RANGE) == {"part0": ["range1"], "range1": ["end", "part1"], "part1": ["end"], "end": []}
    # Back to the kernel's first instruction, in front of which the compiler writes code of its own.
    front = _made_up("mov", "mov", "mov", ("cbranch", 0), ("cbranch", 2), "mov", "mov", "end")
    assert _refusal(front, RANGE) == (
        "0x100c: 's_cbranch_scc1 L_1000' cannot be an exit: it goes to the kernel's first instruction, and code "
        "that is no region stands in front of it"
    )


@pytest.mark.l0_backend_agnostic
def test_a_branch_between_the_parts_in_front_of_and_behind_a_range_is_an_exit():
    over = _made_up("mov", ("cbranch", 6), "mov", "mov", ("cbranch", 2), "mov", "mov", "end")
    regions, labels = _planned(over, RANGE)
    assert [name for name, *_ in regions] == ["part0", "range1", "part1", "part1_2"]
    assert labels == {0x1004: split.Exit("part1_2"), 0x1010: "L_1008"}
    # Back from the part behind into the part in front: a loop of regions entered at its first one.
    around = _made_up("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", ("cbranch", 1), "end")
    regions, labels = _planned(around, RANGE)
    assert [name for name, *_ in regions] == ["part0", "part0_2", "range1", "part1"]
    assert labels == {0x1010: "L_1008", 0x1018: split.Exit("part0_2")}
    graph = _ways(around, RANGE)
    assert graph["part1"] == ["part0_2", "end"]
    assert split.loops(graph) == [({"part0_2", "range1", "part1"}, {"part0_2"})]
    # An early way out to the kernel's end from a region that is not the last one goes to END.
    leave = _made_up("mov", ("cbranch", 7), "mov", "mov", ("cbranch", 2), "mov", "mov", "end")
    assert _planned(leave, RANGE)[1] == {0x1004: split.Exit(split.END), 0x1010: "L_1008"}
    assert _ways(leave, RANGE)["part0"] == ["end", "range1"]
    # From the last region the kernel's end is the first instruction behind it: a label at its end, no exit.
    last = _made_up("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", ("cbranch", 8), "mov", "end")
    assert _planned(last, RANGE)[1] == {0x1010: "L_1008", 0x1018: "L_1020"}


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
    # branch at 0x101c enters. The outer and the inner range are both listed: the outer without an exit, the
    # inner with the outer's back branch as one, and the loop behind is entered at two places.
    code = ("mov", "mov", "mov", "mov", ("cbranch", 2), "mov", ("cbranch", 1), ("cbranch", 9), "mov", "mov")
    lifted = _made_up(*code, ("cbranch", 8), "end")
    assert split.ranges_text(lifted).splitlines() == [
        "0x1004:0x1018  6 instructions  can be cut",
        "0x1008:0x1010  3 instructions  can be cut with exits: 4 regions, 1 exits",
        "0x1020:0x1028  3 instructions  0x101c: 's_cbranch_scc1 L_1024' cannot be an exit: two entries: the loop "
        "range1, range1_2 is entered at range1 and at range1_2",
    ]
    # A range whose cut has exits has no lift verdict: a lifted range and exits do not go together yet.
    listed = split.ranges_text(lifted, oplist=object()).splitlines()
    assert "  not lifted: " in listed[0] and listed[1].endswith("can be cut with exits: 4 regions, 1 exits")
    assert split.ranges_text(_made_up("mov", "end")) == "no loop range: the kernel has no backward branch\n"
    # What no cut gets past is the reason of every range.
    early = _made_up("mov", "end", ("cbranch", 2), "end")
    assert split.ranges_text(early).startswith("0x1008:0x1008  1 instructions  0x1004: 's_endpgm' ends the program")


# A branch over a loop of regions to the region the loop leaves for (0x1018), which two ways reach.
JOINED = (("cbranch", 6), "mov", "mov", ("cbranch", 2), "mov", ("cbranch", 1), "mov", "end")


@pytest.mark.l0_backend_agnostic
def test_a_range_whose_cut_has_exits_is_listed_with_its_regions_and_exits_alone():
    lifted = _made_up(*JOINED)
    regions, labels = split.plan(lifted, [(0x1008, 0x100C)])
    assert [r.name for r in regions] == ["part0", "part0_2", "range1", "part1", "part1_2"]
    # Cut at the outer loop the branch goes around a range to the region behind it.
    regions, labels = split.plan(lifted, [(0x1004, 0x1014)])
    assert split.ways(regions, labels)["part0"] == ["part1", "range1"]
    assert split.ranges_text(lifted).splitlines() == [
        "0x1004:0x1014  5 instructions  can be cut with exits: 3 regions, 1 exits",
        "0x1008:0x100c  2 instructions  can be cut with exits: 5 regions, 2 exits",
    ]


@pytest.mark.l0_backend_agnostic
def test_a_loop_tested_at_its_top_cut_as_two_ranges_has_an_exit_from_each():
    # 0x1004 a compare, 0x1008 the test that leaves the loop, 0x100c..0x1014 the body and its branch back to the top.
    lifted = _made_up("mov", "mov", ("cbranch", 6), "mov", "mov", ("branch", 1), "mov", "end")
    regions, labels = _planned(lifted, (0x1004, 0x1008), (0x100C, 0x1014))
    # The part between the two ranges has no instruction.
    assert regions == [
        ("part0", 0x1000, 0x1004),
        ("range1", 0x1004, 0x100C),
        ("range2", 0x100C, 0x1018),
        ("part2", 0x1018, 0x101C),
    ]
    assert labels == {0x1008: split.Exit("part2"), 0x1014: split.Exit("range1")}
    # The body ends in its branch back: it does not fall into the part behind it.
    assert _ways(lifted, (0x1004, 0x1008), (0x100C, 0x1014)) == {
        "part0": ["range1"],
        "range1": ["part2", "range2"],
        "range2": ["range1"],
        "part2": ["end"],
        "end": [],
    }


@pytest.mark.l0_backend_agnostic
def test_a_region_that_ends_in_an_unconditional_branch_goes_on_only_by_its_branches_where_the_kernel_has_exits():
    # part1 ends in a branch to itself; its branch back to range1 is its one way on.
    lifted = _made_up("mov", "mov", ("cbranch", 1), "mov", ("cbranch", 1), ("branch", 5), "end")
    regions, labels = _planned(lifted, (0x1004, 0x1008))
    assert labels == {0x1008: "L_1004", 0x1010: split.Exit("range1"), 0x1014: "L_1014"}
    assert _ways(lifted, (0x1004, 0x1008)) == {
        "part0": ["range1"],
        "range1": ["part1"],
        "part1": ["range1"],
        "end": [],
    }
    # part1 also branches to the kernel's end, the first instruction behind it. Without an exit in the kernel that
    # is a label at its end; with one, an exit, and part1 has no label at its end.
    code = ("mov", "mov", "mov", "mov", ("cbranch", 2), ("cbranch", 8), "mov", ("branch", 7), "end")
    assert _planned(_made_up(*code), RANGE)[1] == {0x1010: "L_1008", 0x1014: "L_1020", 0x101C: "L_101c"}
    assert _ways(_made_up(*code), RANGE)["part1"] == ["end"]
    early = _made_up(("cbranch", 8), *code[1:])
    assert _planned(early, RANGE)[1] == {
        0x1000: split.Exit("end"),
        0x1010: "L_1008",
        0x1014: split.Exit("end"),
        0x101C: "L_101c",
    }
    assert _ways(early, RANGE) == {"part0": ["end", "range1"], "range1": ["part1"], "part1": ["end"], "end": []}


@pytest.mark.l0_backend_agnostic
def test_a_region_cut_again_is_named_in_the_kernels_order_and_keeps_no_span():
    # Two exits of the range at the kernel's start into the part behind it, which is cut twice; part0 has no
    # instruction and is left out.
    lifted = _made_up(("cbranch", 5), ("cbranch", 4), ("cbranch", 0), "mov", "mov", "mov", "end")
    regions, labels = split.plan(lifted, [(0x1000, 0x1008)])
    assert [(r.name, r.items[0].inst.addr, r.span, r.behind) for r in regions] == [
        ("range1", 0x1000, (0x1000, 0x1008), 0x100C),
        ("part1", 0x100C, None, 0x1010),
        ("part1_2", 0x1010, None, 0x1014),
        ("part1_3", 0x1014, None, 0x1018),
    ]
    assert labels == {0x1000: split.Exit("part1_3"), 0x1004: split.Exit("part1_2"), 0x1008: "L_1000"}
    # A range cut again is no range --split was given: none of its pieces keeps its span.
    inside = _made_up("mov", ("cbranch", 4), "mov", ("cbranch", 2), "mov", "mov", "end")
    regions, _labels = split.plan(inside, [(0x1008, 0x1010)])
    assert [(r.name, r.span) for r in regions] == [
        ("part0", None),
        ("range1", None),
        ("range1_2", None),
        ("part1", None),
    ]
    assert split.SUB.format("range1", 2) == "range1_2"
    # The branch at 0x1014 over the else part leaves part1 only once part1 is cut at the else part (0x1018), which
    # the branch at 0x1004 goes to: cut until nothing changes.
    ifelse = _made_up("mov", ("cbranch", 6), "mov", ("cbranch", 2), "mov", ("branch", 8), "mov", "mov", "mov", "end")
    regions, labels = _planned(ifelse, (0x1008, 0x100C))
    assert [name for name, *_ in regions] == ["part0", "range1", "part1", "part1_2", "part1_3"]
    assert labels == {0x1004: split.Exit("part1_2"), 0x100C: "L_1008", 0x1014: split.Exit("part1_3")}


@pytest.mark.l0_backend_agnostic
def test_a_region_that_falls_into_a_loop_and_has_another_way_on_is_cut_again_behind_its_last_branch():
    # part0 leaves for part2 and falls into range1, the test of a loop that nothing else enters from outside.
    code = (_mov(83, 0), ("cbranch", 6), _mov(80, 0), ("cbranch", 7), _mov(83, 83), ("branch", 3), _mov(80, 1))
    lifted = _made_up(*code, _mov(84, 80), "end")
    ranges = [(0x100C, 0x100C), (0x1010, 0x1014)]
    regions, labels = _planned(lifted, *ranges)
    # The piece behind the branch has one way on, the loop's test.
    assert regions == [
        ("part0", 0x1000, 0x1008),
        ("part0_2", 0x1008, 0x100C),
        ("range1", 0x100C, 0x1010),
        ("range2", 0x1010, 0x1018),
        ("part2", 0x1018, 0x101C),
        ("part2_2", 0x101C, 0x1020),
    ]
    assert labels == {0x1004: split.Exit("part2"), 0x100C: split.Exit("part2_2"), 0x1014: split.Exit("range1")}
    assert _ways(lifted, *ranges)["part0"] == ["part2", "part0_2"] and _ways(lifted, *ranges)["part0_2"] == ["range1"]
    # Where the branch is the region's last instruction, nothing is behind it to cut: planned as it is.
    last = (_mov(83, 0), ("cbranch", 5), ("cbranch", 6), _mov(83, 83), ("branch", 2), _mov(80, 1), "mov", "end")
    regions, _labels = _planned(_made_up(*last), (0x1008, 0x1008), (0x100C, 0x1010))
    assert [name for name, *_ in regions] == ["part0", "range1", "range2", "part2", "part2_2"]


@pytest.mark.l0_backend_agnostic
def test_a_graph_of_regions_the_compiler_cannot_take_is_refused_in_one_line():
    # The second entry of the loop of range1 and range2 is reached by falling into it from part1.
    fall = _made_up(("cbranch", 3), "mov", ("branch", 4), "mov", "mov", ("cbranch", 1), "mov", "end")
    assert _refusal(fall, (0x1004, 0x1008), (0x1010, 0x1014)) == (
        "two entries: the loop range1, range2 is entered at range1 and at range2"
    )
    # A loop inside a loop of regions with one entry, entered at two of its regions.
    code = ("mov", "mov", ("cbranch", 7), "mov", "mov", "mov", ("cbranch", 5), "mov", ("cbranch", 4), "mov")
    nested = _made_up(*code, ("cbranch", 1), "mov", "end")
    assert _refusal(nested, (0x1014, 0x1018)) == (
        "0x1008: 's_cbranch_scc1 L_101c' cannot be an exit: two entries: the loop part0_3, range1, part1 is entered "
        "at part0_3 and at part1"
    )
    # A loop of regions that leaves for part1_2 first, then for the kernel's end.
    code = ("mov", "mov", "mov", ("cbranch", 7), ("cbranch", 2), ("cbranch", 9), ("cbranch", 1), "mov", "mov", "end")
    assert _refusal(_made_up(*code), RANGE) == (
        "0x1014: 's_cbranch_scc1 L_1024' cannot be an exit: two exit blocks: the loop part0_2, range1, part1 leaves "
        "for part1_2 and for end"
    )
    # For the kernel's end first, then by falling into a region outside it: no exit to name.
    code = ("mov", "mov", "mov", ("cbranch", 9), ("cbranch", 2), "mov", ("cbranch", 1), "mov", "mov", "end")
    assert _refusal(_made_up(("cbranch", 7), *code[1:]), RANGE) == (
        "two exit blocks: the loop part0_2, range1, part1 leaves for end and for part1_2"
    )
    # part0 branches over range1, which nothing else reaches.
    over = _made_up("mov", ("branch", 5), "mov", "mov", ("cbranch", 2), "mov", "end")
    assert _refusal(over, RANGE) == "range1 (0x1008 to 0x1010) is never reached: the compiler would not write it"
    # part1 ends in a branch to itself, behind an exit of part0 to the kernel's end.
    stuck = _made_up(("cbranch", 7), "mov", "mov", "mov", ("cbranch", 2), "mov", ("branch", 6), "end")
    assert _refusal(stuck, RANGE) == (
        "0x1018: 's_branch L_1018' ends part1, which has no way out: where the kernel has exits, every region "
        "needs a way on"
    )
    assert (split.TWO_ENTRIES, split.TWO_EXIT_BLOCKS) == ("two entries", "two exit blocks")
    # The notes of the region report name the two shapes by the same words.
    report = importlib.import_module("flydsl.compiler.region_report")
    assert (split.TWO_ENTRIES, split.TWO_EXIT_BLOCKS) == (report.RAW_TWO_ENTRIES, report.RAW_TWO_EXIT_BLOCKS)


@pytest.mark.l0_backend_agnostic
def test_a_range_of_a_kernel_cut_with_exits_is_not_lifted(tmp_path):
    lifted = _made_up("mov", "mov", "mov", ("cbranch", 6), ("cbranch", 2), "mov", "mov", "end")
    with pytest.raises(split.Refused) as refused:
        split.split(lifted, "gfx942", [RANGE], str(tmp_path), ["range1"])
    assert str(refused.value) == (
        "range1 0x1008:0x1010 cannot be lifted: the kernel is cut with exits (a lifted range and exits do not go "
        "together yet)"
    )
    assert not list(tmp_path.iterdir())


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


# A kernel cut with exits: every region but the first behind its place, where it reads what it takes over.


def _mov(to: int, source: int):
    """s_mov_b32 s<to>, s<source>: the instruction names the registers it writes and reads."""
    return (f"s_mov_b32 s{to}, s{source}", base.MOV, [("reg", f"SGPR{to}"), ("reg", f"SGPR{source}")])


# A loop tested at its top, given as two ranges: range1 the test, which leaves for part2; range2 the body, which
# branches back to range1.
TOP = (_mov(80, 0), _mov(81, 80), ("cbranch", 6), _mov(82, 81), _mov(81, 82), ("branch", 1), _mov(83, 81), "end")
TOP_RANGES = [(0x1004, 0x1008), (0x100C, 0x1014)]
# What LLVM says each region reads first and writes: range2 also reads s90, which nothing writes.
TOP_NEED = {"part0": ["s0"], "range1": ["s80"], "range2": ["s81", "s90"], "part2": ["s81"]}
TOP_WRITTEN = {"part0": {"s80"}, "range1": {"s81"}, "range2": {"s81", "s82"}, "part2": {"s83"}}
# The registers the hardware loads for the kernels of _made_up().
LOADED = {"s0", "s1", "s2", "v0"}


def _carried(code, ranges, need, written):
    """The kernel of ``code`` cut at ``ranges`` and written with what carry() makes of ``need`` and ``written``:
    (one line per statement of the kernel, a region as the registers it binds; the generated file)."""
    lifted = _made_up(*code)
    regions, labels = split.plan(lifted, list(ranges))
    launch = split.launch_values(base.co.descriptor_fields(lifted.func.descriptor))
    text = split.write(lifted, "gfx942", regions, labels, *split.carry(regions, labels, need, written, launch, set()))
    (kernel,) = [node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == "k"]
    shape = []
    for node in kernel.body[1:]:
        if isinstance(node, ast.With):
            statements = [ast.unparse(statement) for statement in node.body]
            binds = [s[len("r.bind(") : -1].replace("'", "").replace(", ", "=") for s in statements if "r.bind(" in s]
            shape.append(f"region {ast.unparse(node.items[0]).split(chr(39))[1]}: {' '.join(binds)}")
        else:
            shape.append(ast.unparse(node))
    return shape, text


def _carry_refusal(code, ranges, need, written) -> str:
    with pytest.raises(split.Refused) as refused:
        _carried(code, ranges, need, written)
    assert "\n" not in str(refused.value)
    return str(refused.value)


# Ways out of part0 to part1_2 in front of and behind the write of s88; in range1 a branch over the write of s82;
# in part1 a loop that writes the pair s[86:87].
LEFT = (
    _mov(80, 0),
    ("cbranch", 10),
    _mov(88, 80),
    ("cbranch", 10),
    _mov(81, 80),
    ("cbranch", 7),
    _mov(82, 80),
    _mov(83, 80),
    ("s_mov_b64 s[86:87], exec", MOV64, [("reg", "SGPR86_SGPR87"), ("reg", "EXEC")]),
    ("cbranch", 8),
    _mov(85, 86),
    "end",
)


@pytest.mark.l0_backend_agnostic
def test_what_a_region_leaves_on_a_way_out_is_what_it_writes_on_every_path_there():
    regions, labels = split.plan(_made_up(*LEFT), [(0x1010, 0x101C)])
    assert split.ways(regions, labels)["part0"] == ["part1_2", "part1_2", "range1"]
    assert split.left(regions, labels) == {
        # Two ways to part1_2: what both leave. s88 is written behind the first and in front of the end.
        "part0": {"part1_2": {"s80"}, "range1": {"s80", "s88"}},
        # s82 is written on one of the two paths to the end only.
        "range1": {"part1": {"s81", "s83"}},
        # A loop inside the region; the pair is two registers.
        "part1": {"part1_2": {"s86", "s87"}},
        "part1_2": {"end": {"s85"}},
    }
    # The instruction list has range1 write s83 on every path, and the compiler does not have it write s83.
    need = {"part0": ["s0"], "range1": ["s80"], "part1": [], "part1_2": ["s86"]}
    written = {"part0": {"s80", "s88"}, "range1": {"s81", "s82"}, "part1": {"s86", "s87"}, "part1_2": {"s85"}}
    assert _carry_refusal(LEFT, [(0x1010, 0x101C)], need, written) == (
        "the instruction list and the compiler do not agree on what range1 writes: s83"
    )


# part0 branches over range1 to part1; range1 branches over its write of s81, which part1 reads.
OVER = (_mov(80, 0), ("cbranch", 4), ("cbranch", 4), _mov(81, 80), _mov(83, 81), "end")
OVER_RANGES = [(0x1008, 0x100C)]
OVER_NEED = {"part0": ["s0"], "range1": ["s80"], "part1": ["s81"]}
OVER_WRITTEN = {"part0": {"s80"}, "range1": {"s81"}, "part1": {"s83"}}


@pytest.mark.l0_backend_agnostic
def test_the_instruction_list_and_the_compiler_agree_on_every_register_a_region_writes():
    # The compiler misses the write of s81, which range1 does on one of its paths only.
    short = dict(OVER_WRITTEN, range1=set())
    assert _carry_refusal(OVER, OVER_RANGES, OVER_NEED, short) == (
        "the instruction list and the compiler do not agree on what range1 writes: s81"
    )
    # The compiler has part1 write registers no instruction of it writes.
    more = dict(OVER_WRITTEN, part1={"s83", "s84", "a1"})
    assert _carry_refusal(OVER, OVER_RANGES, OVER_NEED, more) == (
        "the instruction list and the compiler do not agree on what part1 writes: a1, s84"
    )
    # Both at once: the registers of both, in one line.
    other = dict(OVER_WRITTEN, range1={"s82"})
    assert _carry_refusal(OVER, OVER_RANGES, OVER_NEED, other) == (
        "the instruction list and the compiler do not agree on what range1 writes: s81, s82"
    )


@pytest.mark.l0_backend_agnostic
def test_a_write_the_compiler_misses_refuses_the_kernel_and_is_not_bound_an_undefined_value(tmp_path, monkeypatch):
    # Without the write of s81 in range1, part1 would bind an undefined value where range1 may have written s81.
    said = {name: (OVER_NEED[name], OVER_WRITTEN[name]) for name in OVER_NEED}
    _compiled(monkeypatch, dict(said, range1=(["s80"], [])))
    with pytest.raises(split.Refused) as refused:
        split.split(_made_up(*OVER), "gfx942", OVER_RANGES, str(tmp_path))
    assert str(refused.value) == "the instruction list and the compiler do not agree on what range1 writes: s81"


@pytest.mark.l0_backend_agnostic
def test_what_is_live_may_be_written_and_is_surely_written_settles_over_the_graph_of_regions():
    lifted = _made_up(*TOP)
    regions, labels = split.plan(lifted, TOP_RANGES)
    gone, live, may, sure = split.flow(regions, labels, TOP_NEED, TOP_WRITTEN, LOADED)
    assert gone["range2"] == {"range1": {"s81", "s82"}}
    # s90 is read in the loop's body and passes through its test from the kernel's start; s80 is read in the test
    # and passes through the body.
    assert live == {
        "part0": {"s0", "s90"},
        "range1": {"s80", "s90"},
        "range2": {"s80", "s81", "s90"},
        "part2": {"s81"},
        "end": set(),
    }
    body = {"s80", "s81", "s82"}
    assert may == {"part0": set(), "range1": body, "range2": body, "part2": body}
    # The body does not run on the way from part0 to part2: s82 is not surely written behind the loop.
    assert sure == {
        "part0": LOADED,
        "range1": LOADED | {"s80"},
        "range2": LOADED | {"s80", "s81"},
        "part2": LOADED | {"s80", "s81"},
    }
    # A loop tested at its bottom: s9, written in front of it and not named in it, passes through it; s82, written
    # in its body, is read behind it; s81, written in the body before it is read there, goes nowhere.
    code = (_mov(80, 0), _mov(9, 0), _mov(81, 80), _mov(82, 81), ("cbranch", 2), _mov(83, 82), _mov(84, 9), "end")
    need = {"part0": ["s0"], "range1": ["s80"], "range2": [], "part2": ["s9", "s82"]}
    written = {"part0": {"s9", "s80"}, "range1": {"s81", "s82"}, "range2": set(), "part2": {"s83", "s84"}}
    shape, _text = _carried(code, [(0x1008, 0x100C), (0x1010, 0x1010)], need, written)
    assert shape[3:] == [
        "region part0: s[0:1]=kernarg s2=group_x v0=item_x",
        "at_range1 = fx.place('range1')",
        "range1_s9 = at_range1.read('s9', fx.Int32)",
        "range1_s80 = at_range1.read('s80', fx.Int32)",
        "region range1: s9=range1_s9 s80=range1_s80",
        "at_range2 = fx.place('range2')",
        "range2_s9 = at_range2.read('s9', fx.Int32)",
        "range2_s80 = at_range2.read('s80', fx.Int32)",
        "range2_s82 = at_range2.read('s82', fx.Int32)",
        "region range2: s9=range2_s9 s80=range2_s80 s82=range2_s82",
        "at_part2 = fx.place('part2')",
        "part2_s9 = at_part2.read('s9', fx.Int32)",
        "part2_s82 = at_part2.read('s82', fx.Int32)",
        "region part2: s9=part2_s9 s82=part2_s82",
    ]


@pytest.mark.l0_backend_agnostic
def test_a_region_binds_what_was_read_at_its_place_else_the_launch_value_else_an_undefined_value():
    shape, text = _carried(TOP, TOP_RANGES, TOP_NEED, TOP_WRITTEN)
    assert shape == [
        # Every line that is neither a place nor a place read in front of the first region.
        "kernarg = fx.rocdl.kernarg_segment_ptr()",
        "group_x = fx.Int32(fx.block_idx.x)",
        "item_x = fx.Int32(fx.thread_idx.x)",
        "unwritten_s90 = _unwritten()",
        # (b) s0 from the launch; what no region binds from the launch in the first region.
        "region part0: s[0:1]=kernarg s2=group_x v0=item_x",
        # (a) what a region in front may have written, read at the place.
        "at_range1 = fx.place('range1')",
        "range1_s80 = at_range1.read('s80', fx.Int32)",
        "region range1: s80=range1_s80",
        "at_range2 = fx.place('range2')",
        "range2_s80 = at_range2.read('s80', fx.Int32)",
        "range2_s81 = at_range2.read('s81', fx.Int32)",
        # (c) s90, which nothing writes on any way, where it is read; not where it only passes.
        "region range2: s80=range2_s80 s81=range2_s81 s90=unwritten_s90",
        "at_part2 = fx.place('part2')",
        "part2_s81 = at_part2.read('s81', fx.Int32)",
        "region part2: s81=part2_s81",
    ]
    assert '        mir("S_CBRANCH_SCC1", r.exit("part2"))  # s_cbranch_scc1 L_1018\n' in text
    assert '        mir("S_BRANCH", r.exit("range1"))  # s_branch L_1004\n' in text
    assert "r.read(" not in text and "r.label(" not in text and 'fx.place("end")' not in text
    # part0 wrote s1, the high half of the argument pointer: range1 and part1 bind the low half alone.
    half = (_mov(1, 80), ("cbranch", 4), _mov(81, 0), _mov(82, 81), _mov(83, 0), "end")
    need = {"part0": ["s80"], "range1": ["s0"], "part1": ["s0"]}
    written = {"part0": {"s1"}, "range1": {"s81", "s82"}, "part1": {"s83"}}
    assert _carried(half, [(0x1008, 0x100C)], need, written)[0] == [
        "kernarg = fx.rocdl.kernarg_segment_ptr()",
        "group_x = fx.Int32(fx.block_idx.x)",
        "item_x = fx.Int32(fx.thread_idx.x)",
        "kernarg_s0 = kernarg.to(fx.Int32)",
        "unwritten_s80 = _unwritten()",
        # part0 passes s0 on before anything wrote it: the pair.
        "region part0: s[0:1]=kernarg s80=unwritten_s80 s2=group_x v0=item_x",
        "at_range1 = fx.place('range1')",
        "region range1: s0=kernarg_s0",
        "at_part1 = fx.place('part1')",
        "region part1: s0=kernarg_s0",
    ]


# part0 branches over range1 to part1, which reads s81: written by range1 only.
DIAMOND = (_mov(80, 0), ("cbranch", 4), _mov(81, 80), _mov(82, 80), _mov(83, 81), "end")


@pytest.mark.l0_backend_agnostic
def test_a_register_written_on_one_way_in_only_is_read_where_it_is_taken_over_and_undefined_on_the_other_way():
    need = {"part0": ["s0"], "range1": ["s80"], "part1": ["s81"]}
    written = {"part0": {"s80"}, "range1": {"s81", "s82"}, "part1": {"s83"}}
    shape, _text = _carried(DIAMOND, [(0x1008, 0x100C)], need, written)
    assert shape == [
        "kernarg = fx.rocdl.kernarg_segment_ptr()",
        "group_x = fx.Int32(fx.block_idx.x)",
        "item_x = fx.Int32(fx.thread_idx.x)",
        "unwritten_s81 = _unwritten()",
        # part0 only passes s81 on, to part1, which takes it over on one way in only: an undefined value.
        "region part0: s[0:1]=kernarg s81=unwritten_s81 s2=group_x v0=item_x",
        "at_range1 = fx.place('range1')",
        "range1_s80 = at_range1.read('s80', fx.Int32)",
        "region range1: s80=range1_s80",
        "at_part1 = fx.place('part1')",
        "part1_s81 = at_part1.read('s81', fx.Int32)",
        "region part1: s81=part1_s81",
    ]
    # Written on both ways: read at part1's place.
    both = (_mov(81, 0),) + DIAMOND[1:]
    written["part0"] = {"s81"}
    shape, _text = _carried(both, [(0x1008, 0x100C)], dict(need, part0=["s0"], range1=["s80"]), written)
    assert shape[-3:] == [
        "at_part1 = fx.place('part1')",
        "part1_s81 = at_part1.read('s81', fx.Int32)",
        "region part1: s81=part1_s81",
    ]
    # A loop tested at its top: the body's s82 is not written on the way from part0, and range1 passes it on to
    # part2. s90, which no region takes over on one way in only, is bound where it is read alone.
    need = dict(TOP_NEED, part2=["s82"])
    shape, _text = _carried(TOP, TOP_RANGES, need, TOP_WRITTEN)
    assert shape[3:] == [
        "unwritten_s82 = _unwritten()",
        "unwritten_s90 = _unwritten()",
        "region part0: s[0:1]=kernarg s82=unwritten_s82 s2=group_x v0=item_x",
        "at_range1 = fx.place('range1')",
        "range1_s80 = at_range1.read('s80', fx.Int32)",
        "range1_s82 = at_range1.read('s82', fx.Int32)",
        "region range1: s80=range1_s80 s82=range1_s82",
        "at_range2 = fx.place('range2')",
        "range2_s80 = at_range2.read('s80', fx.Int32)",
        "range2_s81 = at_range2.read('s81', fx.Int32)",
        "region range2: s80=range2_s80 s81=range2_s81 s90=unwritten_s90",
        "at_part2 = fx.place('part2')",
        "part2_s82 = at_part2.read('s82', fx.Int32)",
        "region part2: s82=part2_s82",
    ]
    # Written on one arm of a branch inside the one region in front: no way in leaves it, and part0, which writes
    # it on one path, binds the undefined value at its start.
    arm = (("cbranch", 6), ("cbranch", 3), _mov(81, 80), _mov(82, 80), _mov(83, 81), _mov(84, 83), "end")
    need = {"part0": ["s0"], "range1": ["s81"], "part1": ["s83"]}
    written = {"part0": {"s81", "s82"}, "range1": {"s83"}, "part1": {"s84"}}
    shape, _text = _carried(arm, [(0x1010, 0x1010)], need, written)
    assert shape[3:] == [
        "unwritten_s81 = _unwritten()",
        "region part0: s[0:1]=kernarg s81=unwritten_s81 s2=group_x v0=item_x",
        "at_range1 = fx.place('range1')",
        "range1_s81 = at_range1.read('s81', fx.Int32)",
        "region range1: s81=range1_s81",
        "at_part1 = fx.place('part1')",
        "part1_s83 = at_part1.read('s83', fx.Int32)",
        "region part1: s83=part1_s83",
        "at_end = fx.place('end')",
    ]
    assert split.ONE_WAY == "a value written on one way in only"


@pytest.mark.l0_backend_agnostic
def test_the_report_names_what_was_taken_over_on_one_way_in_only_beside_the_undefined_reads(tmp_path, monkeypatch):
    # range1 writes s81 on one of its paths only: it passes s81 on, as part0 does, and binds the undefined value.
    _compiled(monkeypatch, {name: (OVER_NEED[name], OVER_WRITTEN[name]) for name in OVER_NEED})
    _regions, text, report = split.split(_made_up(*OVER), "gfx942", OVER_RANGES, str(tmp_path))
    assert report == ["undefined reads: part0: s81; range1: s81", "written on one way in only: part1: s81"]
    assert '        r.bind("s81", unwritten_s81)\n' in text and text.count("    unwritten_s81 = _unwritten()\n") == 1
    assert '    part1_s81 = at_part1.read("s81", fx.Int32)\n' in text
    # Of the loop tested at its top: two regions, in the kernel's order.
    said = {name: (TOP_NEED[name], TOP_WRITTEN[name]) for name in TOP_NEED}
    _compiled(monkeypatch, dict(said, part2=(["s82"], TOP_WRITTEN["part2"])))
    report = split.split(_made_up(*TOP), "gfx942", TOP_RANGES, str(tmp_path))[2]
    assert report == [
        "undefined reads: part0: s82; range2: s90",
        "written on one way in only: range1: s82; part2: s82",
    ]


# part1 leaves the loop of part0_2, range1 and part1 for part1_2, which part0 branches to as well.
LEAVES_LOOP = (_mov(80, 0), ("cbranch", 7), _mov(81, 80), _mov(82, 81), ("cbranch", 3), _mov(83, 82), ("cbranch", 2))


@pytest.mark.l0_backend_agnostic
def test_a_region_reached_by_leaving_a_loop_and_another_way_reads_at_its_place_what_every_way_leaves():
    need = {"part0": ["s0"], "part0_2": ["s80"], "range1": ["s81"], "part1": ["s82"], "part1_2": ["s80"]}
    written = {"part0": {"s80"}, "part0_2": {"s81"}, "range1": {"s82"}, "part1": {"s83"}, "part1_2": {"s84"}}
    shape, _text = _carried(LEAVES_LOOP + (_mov(84, 80), "end"), [(0x100C, 0x1010)], need, written)
    assert shape[-3:] == [
        "at_part1_2 = fx.place('part1_2')",
        "part1_2_s80 = at_part1_2.read('s80', fx.Int32)",
        "region part1_2: s80=part1_2_s80",
    ]
    # part1_2 reads the argument pointer, which the hardware loads: bound from the launch, nothing read there.
    code = LEAVES_LOOP + (_mov(84, 0), "end")
    shape, _text = _carried(code, [(0x100C, 0x1010)], dict(need, part1_2=["s0"]), written)
    assert shape[-2:] == ["at_part1_2 = fx.place('part1_2')", "region part1_2: s[0:1]=kernarg"]


# part0 leaves for the kernel's end; part1 ends in a branch to a label of its own and leaves for range2 only.
STUCK = (("cbranch", 7), _mov(81, 0), ("cbranch", 1), ("cbranch", 6), _mov(82, 81), ("branch", 4), _mov(83, 81), "end")
STUCK_RANGES = [(0x1004, 0x1008), (0x1018, 0x1018)]


@pytest.mark.l0_backend_agnostic
def test_the_place_of_the_kernels_end_is_the_last_statement_where_an_exit_names_it():
    need = {"part0": [], "range1": ["s0"], "part1": ["s81"], "range2": ["s81"]}
    written = {"part0": set(), "range1": {"s81"}, "part1": {"s82"}, "range2": {"s83"}}
    shape, text = _carried(STUCK, STUCK_RANGES, need, written)
    assert shape[3:] == [
        "region part0: s[0:1]=kernarg s2=group_x v0=item_x",
        "at_range1 = fx.place('range1')",
        "region range1: s[0:1]=kernarg",
        "at_part1 = fx.place('part1')",
        "part1_s81 = at_part1.read('s81', fx.Int32)",
        "region part1: s81=part1_s81",
        # Directly behind part1, which has no label at its end.
        "at_range2 = fx.place('range2')",
        "range2_s81 = at_range2.read('s81', fx.Int32)",
        "region range2: s81=range2_s81",
        "at_end = fx.place('end')",
    ]
    assert '        mir("S_CBRANCH_SCC1", r.exit("end"))  # s_cbranch_scc1 L_101c\n' in text
    assert '        mir("S_CBRANCH_SCC1", r.exit("range2"))  # s_cbranch_scc1 L_1018\n' in text
    part1 = text[text.index('fx.region("part1"') : text.index("at_range2 =")]
    assert part1.rstrip().endswith('mir("S_BRANCH", "L_1010")  # s_branch L_1010') and 'L_1018")' not in part1


def _compiled(monkeypatch, said):
    """split() with a compile that writes a region report of ``said`` {name: (read first, written)}: the files it
    was given, in order."""
    given = []

    def compile_py(py_path, built, arch, workdir):
        given.append(Path(py_path).read_text())
        report = Path(workdir) / "report.json"
        entries = [{"name": name, "read_first": first, "written": sorted(w)} for name, (first, w) in said.items()]
        report.write_text(json.dumps({"raw_regions": entries}))
        return True, subprocess.CompletedProcess([], 0, "", ""), str(report)

    monkeypatch.setattr(split, "compile_py", compile_py)
    return given


@pytest.mark.l0_backend_agnostic
def test_a_kernel_cut_with_exits_is_written_with_its_places_after_one_compile(tmp_path, monkeypatch):
    given = _compiled(monkeypatch, {name: (TOP_NEED[name], TOP_WRITTEN[name]) for name in TOP_NEED})
    regions, text, report = split.split(_made_up(*TOP), "gfx942", TOP_RANGES, str(tmp_path))
    assert [region.name for region in regions] == ["part0", "range1", "range2", "part2"]
    assert report == ["undefined reads: range2: s90"]
    # The compile that says what each region reads and writes: the places and the exits, a placeholder bound to
    # every register a region names, and nothing read at a place.
    (trial,) = given
    assert trial.count('fx.place("') == 3 and trial.count('r.exit("') == 2 and ".read(" not in trial
    assert (
        'at_range2 = fx.place("range2")\n' in trial and '        r.bind("s82", 0)\n        r.bind("s81", 0)\n' in trial
    )
    # The file: Python, every exit names a place of it, nothing read out of a region.
    ast.parse(text)
    exits, places = re.findall(r'r\.exit\("(\w+)"\)', text), re.findall(r'fx\.place\("(\w+)"\)', text)
    assert exits == ["part2", "range1"] and places == ["range1", "range2", "part2"] and "r.read(" not in text
    doc = ast.get_docstring(ast.parse(text)).replace("\n", " ")
    assert "cut into 4 regions, in the kernel's order: part0, range1, range2, part2." in doc
    assert "bound in every region that reads it or passes it on before    anything wrote it" in doc
    assert "nothing wrote on any way to it is bound to an undefined value" in doc
    assert "behind its place (fx.place, named as the region)" in doc and "written r.exit(place)" in doc
    # No region takes a register over on one way in only: the file, byte for byte.
    assert (
        hashlib.sha256(text.encode()).hexdigest() == "93798bd4cbec4b6cb290794096a53442cd3cad9547c9e725e1d4aac100d0f536"
    )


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

# Kernels cut with exits. A loop tested at its top: a compare and a branch out at its top, the body and a branch
# back. The body counts in s83 and sums in v100; the code behind the loop reads both and stores.
AT_TOP = """\
\ts_load_dwordx2 s[80:81], s[0:1], 0x0
\ts_load_dword s82, s[0:1], 0x8
\ts_mov_b32 s83, 0
\tv_mov_b32_e32 v100, 0
\ts_waitcnt lgkmcnt(0)
.Ltop:
\ts_cmp_ge_u32 s83, s82
\ts_cbranch_scc1 .Lbehind
\tv_add_u32_e32 v100, s83, v100
\ts_add_u32 s83, s83, 1
\ts_branch .Ltop
.Lbehind:
\tv_add_u32_e32 v101, s83, v100
\tv_lshlrev_b32_e32 v103, 2, v0
\tglobal_store_dword v103, v101, s[80:81]
\ts_endpgm
"""
# The same loop; the work-group id is read only behind it.
LAUNCHED = """\
\ts_mov_b32 s83, 0
.Ltop:
\ts_cmp_ge_u32 s83, 5
\ts_cbranch_scc1 .Lbehind
\ts_add_u32 s83, s83, 1
\ts_branch .Ltop
.Lbehind:
\tv_mov_b32_e32 v100, s2
\tv_add_u32_e32 v100, s83, v100
\ts_endpgm
"""
# The code in front of the loop goes to the kernel's end where the argument it loads is 0.
EARLY = """\
\ts_load_dword s82, s[0:1], 0x8
\ts_waitcnt lgkmcnt(0)
\ts_cmp_eq_u32 s82, 0
\ts_cbranch_scc1 .Ldone
\ts_mov_b32 s83, 0
.Lloop:
\ts_add_u32 s83, s83, 1
\ts_cmp_lt_u32 s83, s82
\ts_cbranch_scc1 .Lloop
\tv_mov_b32_e32 v100, s83
.Ldone:
\ts_endpgm
"""
# The loop branches over the first instruction behind it to the second.
SKIP = """\
\ts_load_dword s82, s[0:1], 0x8
\ts_mov_b32 s83, 0
\ts_waitcnt lgkmcnt(0)
.Lloop:
\ts_add_u32 s83, s83, 1
\ts_cmp_eq_u32 s83, 7
\ts_cbranch_scc1 .Lskip
\ts_cmp_lt_u32 s83, s82
\ts_cbranch_scc1 .Lloop
\tv_mov_b32_e32 v100, s83
.Lskip:
\tv_mov_b32_e32 v101, s82
\ts_endpgm
"""
# A loop tested at its top, entered by the fall out of the code in front of it, which may branch over the loop and
# has an instruction behind its branch.
FALLS_IN = """\
\ts_mov_b32 s83, 0
\ts_cmp_eq_u32 s2, 0
\ts_cbranch_scc1 .Lother
\ts_mov_b32 s80, 0
.Ltop:
\ts_cmp_ge_u32 s83, 5
\ts_cbranch_scc1 .Ljoin
\ts_add_u32 s83, s83, 1
\ts_add_u32 s80, s80, 2
\ts_branch .Ltop
.Lother:
\ts_mov_b32 s80, 9
.Ljoin:
\tv_mov_b32_e32 v100, s80
\ts_endpgm
"""
# A loop tested at its top that the code in front of it also enters at its body.
ENTERED = """\
\ts_mov_b32 s83, 0
\ts_cmp_eq_u32 s2, 0
\ts_cbranch_scc1 .Lbody
.Ltop:
\ts_cmp_ge_u32 s83, 5
\ts_cbranch_scc1 .Lbehind
.Lbody:
\ts_add_u32 s83, s83, 1
\ts_branch .Ltop
.Lbehind:
\tv_mov_b32_e32 v100, s83
\ts_endpgm
"""
# A loop tested at its top whose body leaves it for another place than its test does.
LEFT_TWICE = """\
\ts_mov_b32 s83, 0
.Ltop:
\ts_cmp_ge_u32 s83, 9
\ts_cbranch_scc1 .Lbehind
\ts_add_u32 s83, s83, 1
\ts_cmp_eq_u32 s83, s2
\ts_cbranch_scc1 .Lother
\ts_branch .Ltop
.Lbehind:
\tv_mov_b32_e32 v100, s83
.Lother:
\tv_mov_b32_e32 v101, s83
\ts_endpgm
"""
# A loop tested at its top whose body writes s85, which nothing in front of the loop writes, read behind it.
BODY_ONLY = """\
\ts_mov_b32 s83, 0
.Ltop:
\ts_cmp_ge_u32 s83, 9
\ts_cbranch_scc1 .Lbehind
\ts_add_u32 s83, s83, 1
\ts_mov_b32 s85, s83
\ts_branch .Ltop
.Lbehind:
\tv_mov_b32_e32 v100, s85
\ts_endpgm
"""
# An if and an else, the if cut out as a range: it branches over the else, which only the branch in front of the
# if reaches, to the code behind both.
IF_ELSE = """\
\ts_load_dword s82, s[0:1], 0x8
\ts_waitcnt lgkmcnt(0)
\ts_cmp_eq_u32 s82, 0
\ts_cbranch_scc1 .Lelse
\tv_mov_b32_e32 v100, 1
\ts_branch .Ljoin
.Lelse:
\tv_mov_b32_e32 v100, 2
.Ljoin:
\tv_add_u32_e32 v101, v100, v0
\ts_endpgm
"""
# A loop tested at its top that the code in front of it may branch over. The loop's test leaves it for the code
# that reads s80, which the code the branch goes to falls into: both write s80.
JOINED_BEHIND = """\
\ts_mov_b32 s80, 0
\ts_mov_b32 s83, 0
\ts_cmp_eq_u32 s2, 0
\ts_cbranch_scc1 .Lother
.Ltop:
\ts_cmp_ge_u32 s83, 5
\ts_cbranch_scc1 .Ljoin
\ts_add_u32 s83, s83, 1
\ts_add_u32 s80, s80, 2
\ts_branch .Ltop
.Lother:
\ts_mov_b32 s80, 9
.Ljoin:
\tv_mov_b32_e32 v100, s80
\ts_endpgm
"""


def _run(llvm, code_object: Path, out: Path, *extra):
    """(exit status, what the tool printed) of the tool on ``code_object`` with the flags ``extra``."""
    argv = [str(code_object), "--out", str(out), "--lld", base.LINKER, "--oplist", llvm["list"], *extra]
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
    # The first loop's branch out goes to the top of the second, the first instruction behind the part in front of
    # it: a label at that part's end, and the second loop can be cut too.
    assert loops[0][1].split("  ")[:2] == ["6 instructions", "can be cut"]
    assert loops[1][1].split("  ")[:2] == ["4 instructions", "can be cut"]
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
        "NOT SPLIT: range1: LLVM refuses: reads scc before the none region writes it (first at pos 0 "
        "('S_ADDC_U32')): a flag cannot be passed into a none region"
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
        "  detail: range1: LLVM refuses: the value read from s85 is neither written by the none region on every "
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


def _assembled(llvm, key: str, body: str, arch="gfx942"):
    """(the code object, its work directory) of the kernel ``<key>_kernel`` written with ``body``."""
    work = llvm["work"] / f"{key}_{arch}"
    source = FRAME.format(name=f"{key}_kernel", body=body, **PLAIN).replace("gfx942", arch)
    return base._assemble(llvm, work / f"{key}.co", source, arch=arch), work


def _test_and_body(loop: str):
    """The two ranges of a loop tested at its top as --ranges lists it: its compare and branch out, its body."""
    first, last = (int(address, 16) for address in loop.split(":"))
    return [f"{first:#x}:{first + 4:#x}", f"{first + 8:#x}:{last:#x}"]


def _place(name: str, *reads: str) -> str:
    """The lines of the generated kernel from the place of the region ``name`` to the region."""
    lines = [f'    at_{name} = fx.place("{name}")']
    lines += [f'    {name}_{reg} = at_{name}.read("{reg}", fx.Int32)' for reg in reads]
    return "\n".join([*lines, f'    with fx.region("{name}", '])


def _same(original: Path, work: Path, name: str, report: str, rc: int):
    """The regions of the region report of a check that passed, and the generated file; the code is the original's."""
    lines = report.splitlines()
    assert lines[2:4] == ["instruction identity: same", "launch state: same"], report
    assert "edge: 0" in lines and "SPLIT FAILED" not in report and rc == 0, report
    rebuilt = base._kernel(work / "out" / f"{name}{split.SUFFIX}.hsaco", name)
    assert rebuilt.code == base._kernel(original, name).code
    regions = _regions(work / "out", name)
    assert all(edge == [] for _bound, _read, edge in regions.values()), regions
    return regions, (work / "out" / f"{name}{split.SUFFIX}.py").read_text()


@base.end_to_end
def test_a_loop_tested_at_its_top_cut_as_its_test_and_its_body_compiles_to_the_same_instructions(llvm):
    original, work = _assembled(llvm, "top", AT_TOP)
    ((loop, _verdict),) = _loops(llvm, original, work / "out", "top_kernel")
    test, body = _test_and_body(loop)
    rc, report = _cut(llvm, original, work / "out", "top_kernel", [test, body], "--check")
    assert report.splitlines()[1] == (
        f"regions: part0 (5 instructions), range1 {test} (2 instructions), range2 {body} (3 instructions), "
        "part2 (3 instructions)"
    ), report
    regions, text = _same(original, work, "top_kernel", report, rc)
    # The test leaves for the code behind the loop, the body goes back to the test.
    assert re.findall(r'r\.exit\("(\w+)"\)', text) == ["part2", "range1"]
    # A place in front of every region but the first, in their order. The loop's regions read what the loop reads
    # and what the code behind it reads; behind the loop, s82 (the bound of the counter) is read no more.
    assert re.findall(r"^    at_(\w+) = fx\.place\(", text, re.M) == ["range1", "range2", "part2"]
    loop_reads = ("s80", "s81", "s82", "s83", "v100")
    for name, reads in (("range1", loop_reads), ("range2", loop_reads), ("part2", ("s80", "s81", "s83", "v100"))):
        assert _place(name, *reads) in text, name
        assert all(f'        r.bind("{reg}", {name}_{reg})\n' in text for reg in reads), name
        assert regions[name][0] == sorted([*reads, "v0"], key=lambda reg: (reg[0], int(reg[1:]))), regions
    # The work-item id, which the code behind the loop reads, is bound from the launch in every region.
    assert text.count('        r.bind("v0", item_x)\n') == 4
    assert regions["part0"][0] == ["s[0:1]", "v0", "s2"]


@base.end_to_end
def test_an_exit_to_the_kernels_end_from_a_region_in_front_of_the_last_has_the_end_place_last(llvm):
    original, work = _assembled(llvm, "early", EARLY)
    ((loop, _verdict),) = _loops(llvm, original, work / "out", "early_kernel")
    rc, report = _cut(llvm, original, work / "out", "early_kernel", [loop], "--check")
    assert (
        report.splitlines()[1]
        == f"regions: part0 (5 instructions), range1 {loop} (3 instructions), part1 (1 instructions)"
    )
    regions, text = _same(original, work, "early_kernel", report, rc)
    assert list(regions) == ["part0", "range1", "part1"]
    end = base._kernel(original, "early_kernel").addr + 0x28
    assert f'        mir("S_CBRANCH_SCC1", r.exit("end"))  # s_cbranch_scc1 L_{end:x}\n' in text
    kernel, _values = base._kernel_of(text)
    assert ast.unparse(kernel.body[-1]) == "at_end = fx.place('end')"


@base.end_to_end
def test_a_branch_out_of_a_range_over_a_part_to_the_part_behind_it_compiles_to_the_same_instructions(llvm):
    original, work = _assembled(llvm, "skip", SKIP)
    ((loop, _verdict),) = _loops(llvm, original, work / "out", "skip_kernel")
    rc, report = _cut(llvm, original, work / "out", "skip_kernel", [loop], "--check")
    assert report.splitlines()[1] == (
        f"regions: part0 (3 instructions), range1 {loop} (5 instructions), part1 (1 instructions), "
        "part1_2 (1 instructions)"
    ), report
    regions, text = _same(original, work, "skip_kernel", report, rc)
    assert list(regions) == ["part0", "range1", "part1", "part1_2"]
    assert re.findall(r'r\.exit\("(\w+)"\)', text) == ["part1_2"]
    assert _place("part1", "s82", "s83") in text and _place("part1_2", "s82") in text


@base.end_to_end
def test_a_region_that_falls_into_a_loop_and_has_another_way_on_is_cut_again_and_compiles(llvm):
    """The piece cut again behind the branch over the loop stands in front of the loop's test, with one way on."""
    original, work = _assembled(llvm, "falls_in", FALLS_IN)
    ((loop, _verdict),) = _loops(llvm, original, work / "out", "falls_in_kernel")
    test, body = _test_and_body(loop)
    rc, report = _cut(llvm, original, work / "out", "falls_in_kernel", [test, body], "--check")
    assert report.splitlines()[1] == (
        f"regions: part0 (3 instructions), part0_2 (1 instructions), range1 {test} (2 instructions), range2 {body} "
        "(3 instructions), part2 (1 instructions), part2_2 (1 instructions)"
    ), report
    regions, text = _same(original, work, "falls_in_kernel", report, rc)
    assert list(regions) == ["part0", "part0_2", "range1", "range2", "part2", "part2_2"]
    assert re.findall(r'r\.exit\("(\w+)"\)', text) == ["part2", "part2_2", "range1"]


@base.end_to_end
def test_a_launch_value_read_behind_a_loop_cut_with_exits_is_bound_in_every_region_it_passes(llvm):
    original, work = _assembled(llvm, "launched", LAUNCHED)
    ((loop, _verdict),) = _loops(llvm, original, work / "out", "launched_kernel")
    rc, report = _cut(llvm, original, work / "out", "launched_kernel", _test_and_body(loop), "--check")
    regions, text = _same(original, work, "launched_kernel", report, rc)
    assert list(regions) == ["part0", "range1", "range2", "part2"]
    # The work-group id: from the launch in every region, never read at a place.
    assert all("s2" in bound for bound, _read, _edge in regions.values()), regions
    assert text.count('        r.bind("s2", group_x)\n') == 4 and '.read("s2"' not in text
    assert [regions[name][0] for name in ("range1", "range2", "part2")] == [["s2", "s83"]] * 3


@base.end_to_end
def test_a_cut_with_exits_the_compiler_cannot_take_is_refused_in_one_line_and_nothing_is_written(llvm):
    entered, entered_work = _assembled(llvm, "entered", ENTERED)
    left, left_work = _assembled(llvm, "left", LEFT_TWICE)
    top, top_work = _assembled(llvm, "lift", AT_TOP)
    at = {name: base._kernel(code, f"{name}_kernel").addr for name, code in (("entered", entered), ("left", left))}
    test, body = _test_and_body(_loops(llvm, top, top_work / "out", "lift_kernel")[0][0])
    cases = [
        (
            entered,
            entered_work,
            "entered",
            (),
            f"{at['entered'] + 8:#x}: 's_cbranch_scc1 L_{at['entered'] + 0x14:x}' cannot be an exit: two entries: "
            "the loop range1, range2 is entered at range1 and at range2",
        ),
        (
            left,
            left_work,
            "left",
            (),
            f"{at['left'] + 0x14:#x}: 's_cbranch_scc1 L_{at['left'] + 0x20:x}' cannot be an exit: two exit blocks: "
            "the loop range1, range2 leaves for part2 and for part2_2",
        ),
        (
            top,
            top_work,
            "lift",
            (split.LIFT_FLAG, "range2"),
            f"range2 {body} cannot be lifted: the kernel is cut with exits (a lifted range and exits do not go "
            "together yet)",
        ),
    ]
    for code_object, work, key, extra, said in cases:
        ((loop, _verdict),) = _loops(llvm, code_object, work / "out", f"{key}_kernel")
        rc, printed = _cut(llvm, code_object, work / "out", f"{key}_kernel", _test_and_body(loop), "--check", *extra)
        assert rc == 1 and printed.splitlines()[-1] == f"NOT SPLIT: {said}", printed
        assert not [path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name or path.is_dir()]


@base.end_to_end
def test_a_value_written_on_one_way_into_a_region_only_is_read_at_its_place_at_the_command_line(llvm):
    original, work = _assembled(llvm, "body_only", BODY_ONLY)
    ((loop, _verdict),) = _loops(llvm, original, work / "out", "body_only_kernel")
    rc, report = _cut(llvm, original, work / "out", "body_only_kernel", _test_and_body(loop), "--check")
    assert report.splitlines()[-2:] == [
        "undefined reads: part0: s85",
        "written on one way in only: range1: s85; part2: s85",
    ], report
    regions, text = _same(original, work, "body_only_kernel", report, rc)
    # part0 passes s85 on to the loop's test: an undefined value. The test and the code behind the loop read it at
    # their places; the body writes it before it reads it.
    assert '        r.bind("s85", unwritten_s85)\n' in text
    assert _place("range1", "s83", "s85") in text and _place("part2", "s85") in text
    assert [regions[name][0] for name in regions] == [["s85", "s[0:1]", "s2", "v0"], ["s83", "s85"], ["s83"], ["s85"]]


@base.end_to_end
def test_the_loop_ranges_whose_cut_has_exits_are_listed_with_their_regions_and_exits(llvm):
    for key, body, at, said in (
        ("early", EARLY, (0x18, 0x20), "3 instructions  can be cut with exits: 3 regions, 1 exits"),
        ("skip", SKIP, (0x10, 0x20), "5 instructions  can be cut with exits: 4 regions, 1 exits"),
        ("left", LEFT_TWICE, (0x4, 0x18), "6 instructions  can be cut with exits: 4 regions, 2 exits"),
    ):
        original, work = _assembled(llvm, key, body)
        first = base._kernel(original, f"{key}_kernel").addr
        assert _loops(llvm, original, work / "out", f"{key}_kernel") == [
            (f"{first + at[0]:#x}:{first + at[1]:#x}", said)
        ], key


@base.end_to_end
def test_an_else_reached_only_by_an_exit_stays_where_it_is_written_and_compiles_to_the_same_instructions(llvm):
    """The else is reached only by an exit and stands in front of the code both reach: in a function with a raw
    region with exits the blocks keep the order they are written in, so the split compiles to the original, with no
    branch of the compiler at an edge."""
    original, work = _assembled(llvm, "if_else", IF_ELSE)
    first = base._kernel(original, "if_else_kernel").addr
    span = f"{first + 0x14:#x}:{first + 0x18:#x}"
    rc, report = _cut(llvm, original, work / "out", "if_else_kernel", [span], "--check")
    assert report.splitlines()[1] == (
        f"regions: part0 (4 instructions), range1 {span} (2 instructions), part1 (1 instructions), "
        "part1_2 (1 instructions)"
    ), report
    regions, _text = _same(original, work, "if_else_kernel", report, rc)
    assert list(regions) == ["part0", "range1", "part1", "part1_2"], regions


@base.end_to_end
@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_a_region_reached_by_leaving_a_loop_and_from_another_region_reads_its_value_at_its_place(llvm, arch):
    """The code behind the loop reads s80, which the loop and the code the branch in front of it goes to write."""
    if arch != "gfx942":
        listing = llvm["work"] / f"machine-op-list-{arch}.tsv"
        try:
            tool.make_list(base.TOOLS, arch, str(listing))
        except (subprocess.CalledProcessError, RuntimeError, OSError) as err:
            pytest.skip(f"llc has no none level (fly.mir.raw) for {arch}: {err}")
        llvm = dict(llvm, list=str(listing))
    original, work = _assembled(llvm, "joined", JOINED_BEHIND, arch)
    ((loop, verdict),) = _loops(llvm, original, work / "out", "joined_kernel")
    assert verdict == "5 instructions  can be cut with exits: 4 regions, 2 exits"
    test, body = _test_and_body(loop)
    rc, report = _cut(llvm, original, work / "out", "joined_kernel", [test, body], "--check", "--arch", arch)
    assert report.splitlines()[1] == (
        f"regions: part0 (4 instructions), range1 {test} (2 instructions), range2 {body} (3 instructions), "
        "part2 (1 instructions), part2_2 (1 instructions)"
    ), report
    regions, text = _same(original, work, "joined_kernel", report, rc)
    assert re.findall(r'r\.exit\("(\w+)"\)', text) == ["part2", "part2_2", "range1"]
    # part2 writes s80 and does not read it: its place reads nothing. part2_2 reads at its place what either way left.
    assert _place("part2") in text and _place("part2_2", "s80") in text
    assert '        r.bind("s80", part2_2_s80)\n' in text
    assert regions["part2"][0] == [] and regions["part2_2"][0] == ["s80"], regions


# --------------------------------------------------------------------------------------------------
# What the compiler adds at the edges of the regions

# A loop between two parts, cut at the loop: part0, range1, part1. Its test leaves it for the first instruction
# behind it. Assembled once as the original and once, by _rebuilt(), as a compile could have written it.
EDGES = """\
\ts_load_dword s82, s[0:1], 0x8
\ts_mov_b32 s83, 0
.Lloop:
\ts_add_u32 s83, s83, 1
\ts_cmp_eq_u32 s83, 9
\ts_cbranch_scc1 .Lbehind
\ts_cmp_lt_u32 s83, s82
\ts_cbranch_scc1 .Lloop
.Lbehind:
\tv_mov_b32_e32 v100, s83
\ts_endpgm
"""
WAIT_FRONT = {"where": "front", "kind": "wait", "pass": "si-insert-waitcnts", "asm": "s_waitcnt lgkmcnt(0)"}
NOP_FRONT = {"where": "front", "kind": "nop", "pass": "post-RA-hazard-rec", "asm": "s_nop 0"}
BRANCH_BEHIND = {"where": "behind", "kind": "branch", "pass": "amdgpu-fly-mir-raw", "asm": "s_branch"}


def _rebuilt(*changes, body=EDGES) -> str:
    """``body`` with each (line, what replaces it) of ``changes``."""
    for line, replaced in changes:
        assert line in body, line
        body = body.replace(line, replaced, 1)
    return body


# The wait in front of the loop, the nop in front of the part behind it: the branch out of the loop crosses the
# nop and goes to the instruction behind it (its displacement differs) or to the nop.
WAITED = ("\ts_mov_b32 s83, 0\n", "\ts_mov_b32 s83, 0\n\ts_waitcnt lgkmcnt(0)\n")
NOP_CROSSED = (".Lbehind:\n", "\ts_nop 0\n.Lbehind:\n")
NOP_REACHED = (".Lbehind:\n", ".Lbehind:\n\ts_nop 0\n")
LISTED = {"range1": [WAIT_FRONT], "part1": [NOP_FRONT]}


def _at_edges(llvm, key: str, rebuilt: str, edge: dict):
    """What only_at_edges() says of the kernel ``rebuilt`` against EDGES lifted and cut at its loop, with a region
    report whose regions have the records ``edge`` {region name: [record]}."""
    work = llvm["work"] / f"edges_{key}"
    paths = {}
    for side, body in (("original", EDGES), ("rebuilt", rebuilt)):
        source = FRAME.format(name="edges_kernel", body=body, **PLAIN)
        paths[side] = base._assemble(llvm, work / f"{side}.co", source)
    tools = llvm["tools"]
    func = base._kernel(paths["original"], "edges_kernel")
    bounds = tool.objdump_bounds(tools["llvm-objdump"], str(paths["original"]))
    insts = tool.decode(tools["llvm-mc"], "gfx942", func, bounds)
    lifted = tool.lift(func, insts, tool.read_list(llvm["list"]))
    regions, _labels = split.plan(lifted, [(func.addr + 12, func.addr + 28)])
    assert [region.name for region in regions] == ["part0", "range1", "part1"]
    reported = {region.name: {"name": region.name, "edge": edge.get(region.name, [])} for region in regions}
    return split.only_at_edges(lifted, regions, str(paths["rebuilt"]), tools, reported)


@base.end_to_end
def test_a_wait_and_a_nop_the_report_lists_in_front_of_regions_are_taken_also_where_a_branch_crosses_one(llvm):
    assert _at_edges(llvm, "crossed", _rebuilt(WAITED, NOP_CROSSED), LISTED) == 2
    assert _at_edges(llvm, "reached", _rebuilt(WAITED, NOP_REACHED), LISTED) == 2
    # Positive control of the helpers: the original itself, with nothing listed.
    assert _at_edges(llvm, "none", EDGES, {}) == 0


@base.end_to_end
def test_an_instruction_of_a_region_changed_beside_what_the_compiler_added_at_the_edges_is_not_taken(llvm):
    for key, line in (
        ("operand", ("\ts_cmp_lt_u32 s83, s82\n", "\ts_cmp_lt_u32 s83, s84\n")),
        ("before", ("\ts_load_dword s82, s[0:1], 0x8\n", "\ts_load_dword s82, s[0:1], 0xc\n")),
        ("behind", ("\tv_mov_b32_e32 v100, s83\n", "\tv_mov_b32_e32 v101, s83\n")),
    ):
        assert _at_edges(llvm, key, _rebuilt(WAITED, NOP_CROSSED, line), LISTED) is None, key


@base.end_to_end
def test_a_branch_of_a_region_to_another_instruction_beside_what_the_compiler_added_is_not_taken(llvm):
    # The back branch to the second instruction of the loop; the branch out of it to the kernel's end, not to the
    # instruction behind the loop.
    back = ("\ts_cbranch_scc1 .Lloop\n", "\ts_cbranch_scc1 .Lsecond\n")
    second = ("\ts_cmp_eq_u32 s83, 9\n", ".Lsecond:\n\ts_cmp_eq_u32 s83, 9\n")
    assert _at_edges(llvm, "back", _rebuilt(WAITED, NOP_CROSSED, back, second), LISTED) is None
    out = ("\ts_cbranch_scc1 .Lbehind\n", "\ts_cbranch_scc1 .Llast\n")
    end = ("\ts_endpgm\n", ".Llast:\n\ts_endpgm\n")
    assert _at_edges(llvm, "out", _rebuilt(WAITED, NOP_CROSSED, out, end), LISTED) is None


@base.end_to_end
def test_an_addition_not_listed_one_listed_and_not_there_and_one_inside_a_region_are_not_taken(llvm):
    inside = ("\ts_cmp_eq_u32 s83, 9\n", "\ts_waitcnt lgkmcnt(0)\n\ts_cmp_eq_u32 s83, 9\n")
    for key, rebuilt, edge in (
        ("unlisted", _rebuilt(WAITED, NOP_CROSSED), {"range1": [WAIT_FRONT]}),
        ("missing", _rebuilt(WAITED), LISTED),
        ("inside", _rebuilt(inside, NOP_CROSSED), LISTED),
        # Listed at the other edge, or at the front of another region.
        ("behind", _rebuilt(WAITED, NOP_CROSSED), {"range1": [WAIT_FRONT], "part0": [dict(NOP_FRONT, where="behind")]}),
        ("other", _rebuilt(WAITED, NOP_CROSSED), {"part0": [WAIT_FRONT], "part1": [NOP_FRONT]}),
    ):
        assert _at_edges(llvm, key, rebuilt, edge) is None, key


@base.end_to_end
def test_a_branch_behind_a_region_is_taken_where_it_goes_to_the_region_behind_it(llvm):
    behind = ("\ts_cbranch_scc1 .Lloop\n", "\ts_cbranch_scc1 .Lloop\n\ts_branch .Lbehind\n")
    edge = {"range1": [WAIT_FRONT, BRANCH_BEHIND]}
    assert _at_edges(llvm, "branch", _rebuilt(WAITED, behind), edge) == 2
    # To the top of the loop, and to itself.
    to_loop = ("\ts_cbranch_scc1 .Lloop\n", "\ts_cbranch_scc1 .Lloop\n\ts_branch .Lloop\n")
    assert _at_edges(llvm, "branch_back", _rebuilt(WAITED, to_loop), edge) is None
    to_itself = ("\ts_cbranch_scc1 .Lloop\n", "\ts_cbranch_scc1 .Lloop\n.Lself:\n\ts_branch .Lself\n")
    assert _at_edges(llvm, "branch_self", _rebuilt(WAITED, to_itself), edge) is None


@base.end_to_end
def test_an_instruction_at_an_edge_of_another_kind_is_not_taken(llvm):
    copied = ("\ts_cbranch_scc1 .Lloop\n", "\ts_cbranch_scc1 .Lloop\n\ts_mov_b32 s84, s83\n")
    copy = {"where": "behind", "kind": "copy", "pass": "amdgpu-fly-mir-raw", "asm": "s_mov_b32 s84, s83"}
    assert _at_edges(llvm, "copy", _rebuilt(copied), {"range1": [copy]}) is None
    # The same record named a wait: an instruction that is no wait is not taken as one.
    assert _at_edges(llvm, "copy_wait", _rebuilt(copied), {"range1": [dict(copy, kind="wait")]}) is None


# The loop's first instruction reads s82, which the load in front of it writes, with no wait between them: the
# compiler owes the wait at the front of the loop's region.
OWED = """\
\ts_load_dword s82, s[0:1], 0x8
\ts_mov_b32 s83, 0
.Lloop:
\ts_add_u32 s83, s83, s82
\ts_cmp_lt_u32 s83, 64
\ts_cbranch_scc1 .Lloop
\tv_mov_b32_e32 v100, s83
\ts_endpgm
"""

# The same, the loop tested at its top and cut as its test and its body: a kernel cut with exits.
OWED_AT_TOP = """\
\ts_load_dword s82, s[0:1], 0x8
\ts_mov_b32 s83, 0
.Ltop:
\ts_cmp_ge_u32 s83, s82
\ts_cbranch_scc1 .Lbehind
\ts_add_u32 s83, s83, 1
\ts_branch .Ltop
.Lbehind:
\tv_mov_b32_e32 v100, s83
\ts_endpgm
"""


@base.end_to_end
@pytest.mark.parametrize(
    "key, body, at_top, differ",
    [
        ("owed", OWED, False, "22 bytes of 32; 8 instructions for 7"),
        ("owed_top", OWED_AT_TOP, True, "26 bytes of 36; 9 instructions for 8"),
    ],
    ids=["a loop", "a loop tested at its top"],
)
def test_a_wait_the_compiler_adds_in_front_of_a_region_is_listed_and_passes_the_check(llvm, key, body, at_top, differ):
    original, work = _assembled(llvm, key, body)
    ((loop, _verdict),) = _loops(llvm, original, work / "out", f"{key}_kernel")
    ranges = _test_and_body(loop) if at_top else [loop]
    rc, report = _cut(llvm, original, work / "out", f"{key}_kernel", ranges, "--check")
    lines = report.splitlines()
    # The whole kernel's line says what differs; the split's lines say that it is the wait alone.
    assert lines[2] == f"instruction identity: DIFFERENT ({differ})", report
    assert lines[-3:] == [
        "edge: 1 instructions of the compiler in front of or behind a region",
        "  edge: range1: front wait [si-insert-waitcnts]: s_waitcnt lgkmcnt(0)",
        "the instructions differ only by the 1 instructions the compiler added at the edges of the regions",
    ], report
    assert rc == 0 and "SPLIT FAILED" not in report, report
    produced = sorted(path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name)
    assert produced == [f"{key}_kernel{split.SUFFIX}.{kind}" for kind in ("hsaco", "py", "region.json", "report.txt")]
    regions = _regions(work / "out", f"{key}_kernel")
    behind = [[]] * (2 if at_top else 1)
    assert [edge for _bound, _read, edge in regions.values()] == [[], [WAIT_FRONT], *behind], regions


@base.end_to_end
def test_an_instruction_changed_inside_a_region_fails_the_check_beside_a_wait_at_an_edge(llvm, monkeypatch):
    module = importlib.import_module("asm2raw_split")
    compile_py = module.compile_py
    changed = []

    def compile_changed(py_path, built, arch, workdir):
        # The file the check compiles, not the one that asks what each region reads and writes.
        if py_path.endswith(f"{split.SUFFIX}.py"):
            text = Path(py_path).read_text()
            line = '        mir("S_CMP_LT_U32", "s83", 64)'
            changed.append(text.count(line))
            Path(py_path).write_text(text.replace(line, '        mir("S_CMP_LT_U32", "s83", 63)'))
        return compile_py(py_path, built, arch, workdir)

    monkeypatch.setattr(module, "compile_py", compile_changed)
    original, work = _assembled(llvm, "owed_changed", OWED)
    ((loop, _verdict),) = _loops(llvm, original, work / "out", "owed_changed_kernel")
    rc, report = _cut(llvm, original, work / "out", "owed_changed_kernel", [loop], "--check")
    lines = report.splitlines()
    assert changed == [1] and rc == 1, (changed, report)
    assert lines[-3:-1] == [
        "edge: 1 instructions of the compiler in front of or behind a region",
        "  edge: range1: front wait [si-insert-waitcnts]: s_waitcnt lgkmcnt(0)",
    ], report
    assert lines[-1] == (
        "SPLIT FAILED: the instructions differ; the compiler added 1 instructions at the edges of the regions; "
        f"owed_changed_kernel{split.SUFFIX}.py and its code object are not kept"
    ), report
    produced = sorted(path.name for path in (work / "out").iterdir() if split.SUFFIX in path.name)
    assert produced == [f"owed_changed_kernel{split.SUFFIX}.{kind}" for kind in ("region.json", "report.txt")]
