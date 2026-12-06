#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Cut a kernel that asm2raw.py lifted into several regions the compiler adds nothing to.

Reached through tools/asm2raw.py, with --func: --ranges lists the loop ranges of the kernel, --split A:B[,C:D...]
writes the kernel cut in front of and behind each range of addresses. The instructions stay as they are and
in their order; the kernel becomes the regions part0, range1, part1, range2, ... (a part without an
instruction is left out), each a region of the none level inside other code: a value goes into it with
`r.bind` and comes out of it with `r.read`, or, in a kernel cut with exits, is read at the place of the region that
takes it over.

The file is written by four rules, meant to keep the compiler from adding an instruction in a region or in
front of or behind one; the generated file states them (1 and 4 in other words for a kernel cut with exits, see
below):

    1. what the hardware loads at launch is bound to its register in the region that reads it first, and
       what no region takes from the launch in the first region: the compiled kernel has the hardware load
       what the original has it load;
    2. the kernel's last s_endpgm is not written: the compiler ends the kernel;
    3. every region is written with preserves=("exec", "mode");
    4. a register the code reads that nothing wrote is bound to an undefined value, and the report names it.

The rules are no proof: only --check shows what the compiler added. Without it the file is written
and neither compiled as it stands nor compared.

Which registers a region reads before it writes them, and which it writes, LLVM says: in a region of the none
level nothing here follows a value through the code (a lifted range is the lifter's, see --lift). One compile with a placeholder bound to every register the instructions of a region
name reports both, region by region; nothing else of it is taken. Where a region reads one half of the argument
pointer from the launch and an earlier region wrote the other half, that half alone is bound, cut out of the
pointer in front of the first region. --check compiles the result and compares it with the original as for
the whole kernel; it fails if an instruction differs (but for what the compiler added in a lifted range, see
--lift) or if the launch state differs (the register counts aside, which LLVM sets). Where nothing is lifted, a
wait, a nop or a branch the compiler added at the edge of a region (`edge` in the region report) does not fail
it if the region report lists each of them and the code is the original's instructions in their order with the
listed ones at their edges: a branch goes to the place of its target or to the first of the additions directly
in front of it. Any other instruction of the compiler at an edge fails it. A failed check keeps the report and
the region report, and removes the FlyDSL kernel and its code object.

A branch goes to a label of its own region, or leaves it for the first instruction behind it, a range's too.
Any other branch is an exit of its region: the regions are cut again in front of its target until nothing
changes (range1 cut so is range1, range1_2, ...), and a graph of regions the compiler cannot take is refused
in one line: a loop of regions entered at two of them or left for two places, an exit to the kernel's first
instruction, a region no way reaches, a region with no way out. Such a kernel is written with a place
(fx.place) in front of every region but the first, where the region reads what it takes over, and a branch that
leaves its region names the place it goes to (r.exit). A region takes a register over where a region on a way
to it wrote it; else it binds what the hardware loads, also where it only passes it on, or, where it reads it,
an undefined value. A register a region takes over that is written on one way into it and not on another is
taken over all the same: on a way that holds no value it is bound to the undefined value, also where a region
only passes it on, and the report names it in one line (written on one way in only).
An instruction that ends the program in front of the kernel's last and the indexed-register mode are refused
in one line that names the instruction; a launch state with anything but the argument pointer in s[0:1],
the work-group ids x, x and y or x, y and z and the work-item id x is refused in one line that names each
descriptor field, as is a rounding mode or a private segment, which no compile hint sets. Nothing is then
written. `can be cut` in the list of --ranges is the verdict of these rules except the one that the instruction
list and the compiler agree on every register a region writes, which only the compile of --split shows: --split
can still refuse the range for it, and LLVM can still refuse the split, a flag read across a cut for one.
`can be cut with exits` counts an exit once for each region and place it goes to.

--lift range1[,range2...] beside --split writes these ranges one level up: a range that is a counted loop (its
last instructions are a compare of SCC and a conditional branch on SCC back to its first instruction, and it
holds no other branch) becomes a loop of compiled code whose body is a region of the check level, the range's
instructions without the back branch as tools/asm2region.py writes them, on values placed in the registers
the original has them in. The interface is the split's, register by register: a register the body reads
before it writes it is put together with its neighbours into the value the body takes and placed in front of
the loop; one the body writes and a later region reads is taken out of the body's value behind the loop; one
the body reads and writes is a variable of the loop. A region behind the loop takes a register the loop names
from the loop, also one the loop only reads: beside a value put together from several registers and placed,
LLVM refuses those registers' values of the region in front. The compiler checks a lifted region: by default
(--hazards warn) it adds nothing and the report names the waits and nops the region needs; under --hazards error
it adds nothing either, and a wait or nop the region needs and does not hold is a compile error
(flydsl.RegionError), which fails the --check; under --hazards fix it adds them and the report names them: where
the instructions differ by these alone, --check says so and passes, and any other difference fails it. A range
that is no such loop, or holds what asm2region.py cannot write, is refused before anything is written, and
--ranges says of each range that can be cut whether it is such a loop with every instruction one asm2region.py
can write; whether the lifted kernel compiles to the original's instructions only --check says.

Experimental, like the rest of region modes (docs/experimental/region_modes.md).
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from collections import namedtuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # asm2raw.py is beside this file
# Where asm2raw.py runs as a script it is __main__, and this is a second copy of it: the same code.
import asm2raw as raw  # noqa: E402
import asm2region as lifter  # noqa: E402

# The spellings, each in this one place (the flags also where asm2raw.py declares them).
RANGES_FLAG, SPLIT_FLAG = "--ranges", "--split"
LIFT_FLAG, HAZARDS_FLAG = "--lift", "--hazards"
SUFFIX = ".split"  # <kernel>.split.py, and the files of its check under the same name
PART, RANGE = "part{}", "range{}"
# A region cut again in front of the target of a branch: the first piece keeps its name, the others are numbered
# from 2 in the kernel's order.
SUB = "{}_{}"
# Where an exit to the kernel's last instruction goes: the compiler writes that instruction, and the kernel ends.
END = "end"
# The branch whose region the front end takes as one that does not reach its end, by that instruction alone.
UNCONDITIONAL = "S_BRANCH"
# The shapes of the graph of regions the compiler cannot take.
TWO_ENTRIES, TWO_EXIT_BLOCKS = "two entries", "two exit blocks"
# What --ranges says of a range whose cut has exits: no lift verdict, since a lifted range and exits do not go
# together yet.
WITH_EXITS = "can be cut with exits: {} regions, {} exits"
EXITS_NOT_LIFTED = "the kernel is cut with exits (a lifted range and exits do not go together yet)"
# A kernel cut with exits: every region but the first stands behind a place of its name, where it reads what it
# takes over. The variable of a place, by the name of its region.
PLACE = "at_{}"
# A value a region takes over that one way into it holds and another does not; the line of the report that names
# those registers, region by region.
ONE_WAY_READS = "written on one way in only"
ONE_WAY = f"a value {ONE_WAY_READS}"
COUNTS_REFERENCE = "register counts (reference)"
# The hazards= of a lifted region where --hazards names none: the region reports the waits and nops it needs and
# the compiler adds none, so that a lifted loop compiles to the instructions of the original.
HAZARDS = "warn"
# The branches a lifted loop can end in: how the loop's condition is written from the flag of its compare.
GOES_ON = {"S_CBRANCH_SCC1": "{}", "S_CBRANCH_SCC0": "~{}"}
GOES_ON_VARIABLE = "{}_goes_on"  # the variable of that condition, by the name of the range
# What the lifter is told the code behind a loop body reads: every register, since only LLVM says which, and
# the flag of the compare, which is the loop's condition.
READ_BEHIND = {(file, number) for file in "vsa" for number in range(256)} | {("scc", 0)}
# Why the lifter took an instruction of a loop body out as read only by control flow: with every register read
# behind the loop, it is one whose result nothing that stays uses.
NOT_USED = "its result is not used: the loop writes it again, and anything that reads it before that is not used either"
# The verdict of --ranges on a range that can be cut and lifted: what it checked, not that the lift compiles to
# the original's instructions, which only --split --lift --check says.
LIFTABLE = "a counted loop the lifter can write"

# The compile hints of a kernel that is one region: FlyDSL refuses them where a region stands inside other code.
WHOLE_KERNEL_HINTS = ("launch_ids", "descriptor_vgprs", "descriptor_agprs", "descriptor_sgprs")
# What the last three of them would set in the descriptor: without them LLVM counts the registers the code names.
COUNT_FIELDS = ("accum_offset", "granulated_workitem_vgpr_count", "granulated_wavefront_sgpr_count")
# The region keeps EXEC and the mode as the original code leaves them: a save and a restore would be added code.
PRESERVES = ("exec", "mode")

# What the hardware loads at launch: (the register or pair it is bound to, variable, expression). None of the
# expressions is an instruction. The work-group ids follow the argument pointer, in s2, s3 and s4.
ARGUMENTS = ("s[0:1]", "kernarg", "fx.rocdl.kernarg_segment_ptr()")
GROUP_ID = ("s{register}", "group_{axis}", "fx.Int32(fx.block_idx.{axis})")
ITEM_ID = ("v0", "item_x", "fx.Int32(fx.thread_idx.x)")
# A value in more than one register, one part per register: the argument pointer, low half in s0, high in s1.
PARTS = ("{}.to(fx.Int32)", "({} >> 32).to(fx.Int32)")
# Every other value the descriptor can have the hardware load, by its field: none of them in a split kernel.
NOT_LOADED = {
    "enable_sgpr_private_segment_buffer": "the private segment buffer",
    "enable_sgpr_dispatch_ptr": "the dispatch pointer",
    "enable_sgpr_queue_ptr": "the queue pointer",
    "enable_sgpr_dispatch_id": "the dispatch id",
    "enable_sgpr_flat_scratch_init": "the flat scratch init",
    "enable_sgpr_private_segment_size": "the private segment size",
    "enable_sgpr_workgroup_info": "the work-group info",
    "enable_private_segment": "the private segment wave offset",
}
# What else the descriptor can ask for that no compile hint of FlyDSL sets, by its field.
NOT_SET = {
    "float_round_mode_32": "a rounding mode of 32-bit floats",
    "float_round_mode_16_64": "a rounding mode of 16-bit and 64-bit floats",
    "private_segment_fixed_size": "a private segment",
}
UNWRITTEN = "_unwritten"  # the helper of the generated file that gives an undefined value
UNDEFINED = "unwritten_{}"  # the variable of the undefined value bound to a register


class Refused(ValueError):
    """Why the kernel is not split: one line."""


class NotLifted(Refused):
    """Why a range is not lifted: one line that names the instruction."""


Region = namedtuple("Region", "name items span behind")
# span: the addresses of the first and the last instruction of a range; None for a part, and for every piece of
# a range that is cut again: none of them is the range --split was given.
# behind: the address of the first instruction behind the region.

Exit = namedtuple("Exit", "to")
# A branch that leaves its region for the first instruction of another region than the one behind it, or for the
# kernel's end; where the kernel has exits, also a branch to the first instruction behind a region that ends in an
# unconditional branch. to: the name of that region, or END.

Loop = namedtuple("Loop", "flow module setup lines goes_on")
# A lifted range. flow: the values of its body, as the lifter follows them; module, setup, lines: what the
# lifter wrote for it, the statements of its module, the statements in front of its region and the lines of
# the region; goes_on: the loop's condition, to be formatted with the flag of its compare.

Wires = namedtuple("Wires", "before binds reads")
# What passes the values of one region: the lines in front of it, [(register, value)] bound in it,
# [(register, variable)] read out of it.


def _text(item) -> str:
    """An instruction as a message names it: a branch with its label, not the number it holds."""
    return item.inst.text if item.target is None else f"{item.inst.text.split()[0]} {raw._label(item.target)}"


def _span(region: Region) -> str:
    """A range as --ranges lists it and --split takes it."""
    return f"{region.span[0]:#x}:{region.span[1]:#x}"


# --------------------------------------------------------------------------------------------------
# What can be cut


def launch_values(fields: dict) -> dict:
    """{register: (the register or pair to bind, variable, expression)} of what the hardware loads at launch.

    Refused: a launch state with any other value, or with these in other registers. What is left is in these
    registers alone, so that every register the hardware loads is bound to what it loads.
    """
    asked = raw.launch_ids(fields)
    more = [f"{name} ({field})" for field, name in NOT_LOADED.items() if fields[field]]
    if asked["workitem"] != "x":
        more.append(f"the work-item id {' and '.join(asked['workitem'][1:])} (enable_vgpr_workitem_id)")
    if asked["workgroup"] not in ("", "x", "xy", "xyz"):
        ids = ", ".join(f"enable_sgpr_workgroup_id_{axis}" for axis in asked["workgroup"])
        more.append(f"the work-group id {' and '.join(asked['workgroup'])} without every axis in front of it ({ids})")
    if more:
        raise Refused(
            f"the launch state cannot be reproduced: {', '.join(more)}: a kernel is split only with the argument "
            "pointer, the work-group ids x, x and y or x, y and z, and the work-item id x"
        )
    if not fields["enable_sgpr_kernarg_segment_ptr"]:
        raise Refused(
            "the kernel descriptor does not have the hardware load the argument pointer: the work-group ids "
            "would not be in the registers behind it"
        )
    # Anything else in front of the work-group ids, a preloaded argument for one, moves them.
    if fields["user_sgpr_count"] != 2:
        raise Refused(
            f"the launch state cannot be reproduced: {fields['user_sgpr_count']} user SGPRs (user_sgpr_count), "
            "where a split kernel has 2, those of the argument pointer"
        )
    unset = [f"{name} ({field} {fields[field]})" for field, name in NOT_SET.items() if fields[field]]
    if unset:
        raise Refused(
            f"the launch state cannot be reproduced: {', '.join(unset)}: no compile hint sets it in a split kernel"
        )
    values = {"s0": ARGUMENTS, "s1": ARGUMENTS}
    for register, axis in enumerate(asked["workgroup"], 2):
        values[f"s{register}"] = tuple(part.format(register=register, axis=axis) for part in GROUP_ID)
    values["v0"] = ITEM_ID
    return values


def not_cut_anywhere(lifted) -> None:
    """Refused for what no choice of ranges gets past: the launch state, and instructions LLVM refuses in a
    region inside other code wherever the cuts are."""
    launch_values(raw.descriptor_fields(lifted.func.descriptor))
    last = lifted.items[-1]
    if last.row.name != "S_ENDPGM" or last.operands != [0]:
        raise Refused(
            f"{last.inst.addr:#x}: the kernel's last instruction is {_text(last)!r}, and the compiler ends a "
            "kernel with 's_endpgm': the last instruction is not written, and the kernel would end otherwise"
        )
    for item in lifted.items[:-1]:
        where = f"{item.inst.addr:#x}: {_text(item)!r}"
        if "return" in item.row.flags:
            raise Refused(
                f"{where} ends the program in front of the kernel's last instruction: LLVM refuses an "
                "instruction that ends the program in a region inside other code"
            )
        if item.row.name.startswith("S_SET_GPR_IDX_"):
            raise Refused(
                f"{where} is an instruction of the indexed-register mode, which LLVM refuses in a region inside "
                "other code"
            )


def cut(lifted, ranges) -> list:
    """The regions of the kernel cut at ``ranges`` [(first address, last address)], in the kernel's order.

    The kernel's last instruction is in none of them: the compiler writes it.
    """
    body = lifted.items[:-1]
    index = {item.inst.addr: n for n, item in enumerate(body)}
    pieces, at = [], 0
    for number, (first, last) in enumerate(sorted(ranges), 1):
        for addr in (first, last):
            if addr not in index:
                raise Refused(
                    f"{SPLIT_FLAG} {first:#x}:{last:#x}: {addr:#x} is not the address of an instruction of the "
                    "kernel in front of its last one"
                )
        lo, hi = index[first], index[last] + 1
        if lo >= hi:
            raise Refused(f"{SPLIT_FLAG} {first:#x}:{last:#x}: the range ends in front of its first instruction")
        if lo < at:
            raise Refused(f"{SPLIT_FLAG} {first:#x}:{last:#x}: the range lies over the range in front of it")
        pieces += [(PART.format(number - 1), at, lo, None), (RANGE.format(number), lo, hi, (first, last))]
        at = hi
    pieces.append((PART.format(len(ranges)), at, len(body), None))
    # A part without an instruction is left out; the numbers of the others stay.
    return [Region(name, body[lo:hi], span, lifted.items[hi].inst.addr) for name, lo, hi, span in pieces if lo < hi]


def _pieces(regions, cuts) -> list:
    """``regions`` cut in front of each address of ``cuts``; a region with no cut in it stays as it is."""
    pieces = []
    for region in regions:
        at = [n for n, item in enumerate(region.items) if n == 0 or item.inst.addr in cuts] + [len(region.items)]
        if len(at) == 2:
            pieces.append(region)
            continue
        for number, (lo, hi) in enumerate(zip(at, at[1:]), 1):
            name = region.name if number == 1 else SUB.format(region.name, number)
            behind = region.items[hi].inst.addr if hi < len(region.items) else region.behind
            pieces.append(Region(name, region.items[lo:hi], None, behind))
    return pieces


def cut_at_targets(lifted, regions, extra=frozenset()) -> list:
    """``regions`` cut again at the addresses ``extra``, and, until nothing changes, in front of the target of every
    branch that goes to another place than an instruction of its region or the first instruction behind it: such a
    branch is an exit, and an exit goes to the first instruction of a region. Never behind a branch. A branch to
    the kernel's last instruction needs no cut: it goes to the kernel's end."""
    end = lifted.items[-1].inst.addr
    cuts = set(extra)
    while True:
        pieces = _pieces(regions, cuts)
        more = {
            item.target
            for piece in pieces
            for item in piece.items
            if item.target not in (None, end) and not piece.items[0].inst.addr <= item.target <= piece.behind
        } - {piece.items[0].inst.addr for piece in pieces}
        if not more:
            return pieces
        cuts |= more


def branch_label(item, region: Region, first: dict):
    """The label the branch ``item`` of ``region`` is written with, or the Exit it is.

    The one place that decides it. ``first`` gives the region an address is the first instruction of; the
    kernel's last instruction has none. A label of the region itself is in front of an instruction of it, or at
    its end: the branch then leaves the region for the first instruction behind it, which is entered by falling
    into it, a range too. With the regions cut at the targets, any other branch goes to the first instruction of
    a region or to the kernel's end.
    """
    if region.items[0].inst.addr <= item.target <= region.behind:
        return raw._label(item.target)
    to = first.get(item.target)
    return Exit(to.name if to else END)


def _exits(regions, labels: dict) -> list:
    """[(region, branch, Exit)] of every exit of ``regions``, in the kernel's order."""
    return [
        (region, item, labels[item.inst.addr])
        for region in regions
        for item in region.items
        if isinstance(labels.get(item.inst.addr), Exit)
    ]


def _behind(regions, number: int) -> str:
    """The name of the region behind the region ``number``, END behind the last one."""
    return regions[number + 1].name if number + 1 < len(regions) else END


def _falls(regions, labels: dict, number: int):
    """The name of the region the region ``number`` goes on to at its end, or None: it falls into the region
    behind it, or a branch to the label at its end goes there, unless its last instruction is an unconditional
    branch and no branch goes to that label."""
    region = regions[number]
    at_end = raw._label(region.behind)
    if region.items[-1].row.name != UNCONDITIONAL or at_end in (labels.get(item.inst.addr) for item in region.items):
        return _behind(regions, number)
    return None


def ways(regions, labels: dict) -> dict:
    """{region name: the names of the regions it goes on to}, END among them without a way on: one per exit, in
    the kernel's order (two to one place are two), and the one it goes on to at its end."""
    graph = {region.name: [] for region in regions}
    for region, _item, label in _exits(regions, labels):
        graph[region.name].append(label.to)
    for number, region in enumerate(regions):
        graph[region.name] += [to for to in [_falls(regions, labels, number)] if to]
    graph[END] = []
    return graph


def _reached(graph: dict) -> dict:
    """``graph`` without the regions that no way from the first one reaches."""
    start = next(iter(graph))
    seen, todo = {start}, [start]
    while todo:
        for to in graph[todo.pop()]:
            if to not in seen:
                seen.add(to)
                todo.append(to)
    return {name: out for name, out in graph.items() if name in seen}


def _cycles(nodes: set, graph: dict) -> list:
    """The strongly connected parts of ``graph`` on ``nodes`` that hold a cycle, in the kernel's order."""
    reach = {}
    for node in nodes:
        seen, todo = set(), [node]
        while todo:
            for to in graph[todo.pop()]:
                if to in nodes and to not in seen:
                    seen.add(to)
                    todo.append(to)
        reach[node] = seen
    found, done = [], set()
    for node in [name for name in graph if name in nodes]:
        if node not in done and node in reach[node]:
            found.append({other for other in reach[node] if node in reach[other]})
            done |= found[-1]
    return found


def loops(graph: dict) -> list:
    """[(the names of a loop's regions, its entries)] of ``graph``, outer loops first: every strongly connected
    part is a loop, and so is every one of what is left of a loop without its entries. An entry is a region of
    the loop with a way in from outside it; the kernel's start is a way into the first region."""
    start = next(iter(graph))
    into = {}
    for name, out in graph.items():
        for to in out:
            into.setdefault(to, set()).add(name)
    found, work = [], [set(graph)]
    for nodes in work:  # what is appended is looked at too: the loops inside, one level deeper
        for loop in _cycles(nodes, graph):
            entries = {name for name in loop if name == start or into.get(name, set()) - loop}
            found.append((loop, entries))
            work.append(loop - entries)
    return found


def refuse_shapes(regions, labels: dict) -> None:
    """Refused for a graph of the regions that the compiler cannot take, in one line, which names the exit to blame
    where one is: a loop with two entries, then one left for two places, an exit to the kernel's first
    instruction, a region no way reaches, a region with no way out."""
    graph = ways(regions, labels)
    reached = _reached(graph)
    nest = loops(reached)
    exits = [(region, item, label) for region, item, label in _exits(regions, labels) if region.name in reached]

    def listed(names):
        return [name for name in reached if name in names]

    def blamed(item, why):
        return f"{item.inst.addr:#x}: {_text(item)!r} cannot be an exit: {why}" if item else why

    for loop, entries in nest:
        if len(entries) > 1:
            head, *more = listed(entries)
            item = next((item for region, item, (to,) in exits if region.name not in loop and to in more), None)
            said = f"the loop {', '.join(listed(loop))} is entered at {' and at '.join([head, *more])}"
            raise Refused(blamed(item, f"{TWO_ENTRIES}: {said}"))
    for loop, _entries in nest:
        # Every way out, where it leaves: a branch at its address, the end of a region at its last instruction.
        out = [(item.inst.addr, 0, to, item) for region, item, (to,) in exits if region.name in loop and to not in loop]
        for number, region in enumerate(regions):
            to = _falls(regions, labels, number)
            if region.name in loop and to and to not in loop:
                out.append((region.items[-1].inst.addr, 1, to, None))
        out.sort(key=lambda way: way[:2])
        places = list(dict.fromkeys(to for _addr, _kind, to, _item in out))
        if len(places) > 1:
            item = next((item for _addr, _kind, to, item in out if item and to != places[0]), None)
            said = f"the loop {', '.join(listed(loop))} leaves for {' and for '.join(places)}"
            raise Refused(blamed(item, f"{TWO_EXIT_BLOCKS}: {said}"))
    for _region, item, (to,) in exits:
        if to == regions[0].name:
            front = "it goes to the kernel's first instruction, and code that is no region stands in front of it"
            raise Refused(blamed(item, front))
    for region in regions:
        if region.name not in reached:
            first, last = region.items[0].inst.addr, region.items[-1].inst.addr
            raise Refused(f"{region.name} ({first:#x} to {last:#x}) is never reached: the compiler would not write it")
    for region in regions:
        if not graph[region.name]:
            last = region.items[-1]
            raise Refused(
                f"{last.inst.addr:#x}: {_text(last)!r} ends {region.name}, which has no way out: where the kernel has "
                "exits, every region needs a way on"
            )


def _preheader_cuts(regions, labels: dict) -> set:
    """The addresses to cut at so that a loop's first region, where the only way into it from outside the loop is
    the fall out of the region in front of it and that region has another way on, gets a region in front of it
    with one way on: behind the last branch of the region in front. The compiler's loop form can put a block of its
    own on such a way in, in front of the place, and not take the read behind it. Not covered: an exit that
    is the last instruction of the region in front (nothing to cut behind it), and a head with two ways in from
    outside the loop."""
    graph = ways(regions, labels)
    into = {}
    for name, out in graph.items():
        for to in out:
            into.setdefault(to, []).append(name)
    number = {region.name: at for at, region in enumerate(regions)}
    cuts = set()
    for loop, entries in loops(_reached(graph)):
        for head in entries if len(entries) == 1 else ():
            outside = [name for name in into.get(head, []) if name not in loop]
            if len(outside) != 1 or outside[0] == END:
                continue
            at = number[outside[0]]
            region = regions[at]
            if len(graph[region.name]) < 2 or _falls(regions, labels, at) != head:
                continue
            last = max(at_item for at_item, item in enumerate(region.items) if item.target is not None)
            if last + 1 < len(region.items):
                cuts.add(region.items[last + 1].inst.addr)
    return cuts


def plan(lifted, ranges, extra=frozenset()):
    """(the regions, {address of a branch: its label, or the Exit it is}) of the kernel cut at ``ranges`` and at
    ``extra``, and again at the targets of the branches that leave their region for another place than behind it,
    and once more where _preheader_cuts() asks; Refused if it cannot be."""
    not_cut_anywhere(lifted)
    regions = cut_at_targets(lifted, cut(lifted, ranges), extra)
    first = {region.items[0].inst.addr: region for region in regions}
    labels = {
        item.inst.addr: branch_label(item, region, first)
        for region in regions
        for item in region.items
        if item.target is not None
    }
    if not _exits(regions, labels):
        return regions, labels
    # The front end takes a region that ends in an unconditional branch as one that does not reach its end, by
    # that instruction alone: where the kernel has exits, such a region has no label at its end, and a branch to
    # the first instruction behind it is an exit too.
    for number, region in enumerate(regions):
        if region.items[-1].row.name == UNCONDITIONAL:
            for item in region.items:
                if item.target == region.behind:
                    labels[item.inst.addr] = Exit(_behind(regions, number))
    more = _preheader_cuts(regions, labels) - set(extra)
    if more:
        return plan(lifted, ranges, set(extra) | more)
    refuse_shapes(regions, labels)
    return regions, labels


def ranges_text(lifted, oplist=None) -> str:
    """The loop ranges of the kernel, one line each: from the target of a backward branch to the branch.

    ``oplist``: the instruction list as the lifter reads it; with it, a range that can be cut without an exit is
    listed with whether it is a counted loop the lifter can write.
    """
    index = {item.inst.addr: n for n, item in enumerate(lifted.items)}
    branches = [item for item in lifted.items if item.target is not None]
    loops = sorted({(item.target, item.inst.addr) for item in branches if item.target <= item.inst.addr})
    lines = []
    for first, last in loops:
        try:
            regions, labels = plan(lifted, [(first, last)])
            verdict = "can be cut"
        except Refused as why:
            verdict = str(why)
        else:
            exits = _exits(regions, labels)
            if exits:
                # An exit is counted once per region and place it goes to: two branches there are one way.
                verdict = WITH_EXITS.format(len(regions), len({(region.name, to) for region, _item, (to,) in exits}))
            elif oplist is not None:
                try:
                    lift_loop(lifted, next(region for region in regions if region.span), oplist)
                    verdict += f"  {LIFTABLE}"
                except NotLifted as why:
                    verdict += f"  not lifted: {why}"
        lines.append(f"{first:#x}:{last:#x}  {index[last] - index[first] + 1} instructions  {verdict}")
    return "\n".join(lines or ["no loop range: the kernel has no backward branch"]) + "\n"


# --------------------------------------------------------------------------------------------------
# What can be lifted


def loop_condition(lifted, region: Region) -> str:
    """How the range ``region`` goes round again, to be formatted with the flag of its compare; NotLifted
    where it is not a loop that a compare of SCC and a branch on SCC back to its first instruction end.

    The one place that says which loop is lifted. The tool names the loop's control itself, the back branch
    and the compare in front of it: the body it hands the lifter is the range without the back branch.
    """
    *body, back = region.items
    where = f"{back.inst.addr:#x}: {_text(back)!r}"
    counted = "a lifted loop ends in a compare of SCC and a conditional branch on SCC back to its first instruction"
    if back.target != region.span[0]:
        raise NotLifted(f"{where} is not a branch back to the range's first instruction: {counted}")
    if not back.row.reads:
        raise NotLifted(f"{where} goes back unconditionally, so the loop's test is at its top: {counted}")
    if back.row.name not in GOES_ON:
        raise NotLifted(f"{where}: the loop condition is {', '.join(back.row.reads)}, not SCC: {counted}")
    for item in body:
        if item.target is not None or "branch" in item.row.flags:
            what = "leaves the loop" if item.target == region.behind else "is a branch inside the loop"
            raise NotLifted(
                f"{item.inst.addr:#x}: {_text(item)!r} {what}: a region of the check level holds no branch, and a "
                "lifted loop none but its back branch"
            )
    # A compare: an instruction whose one result is SCC.
    if not body or body[-1].row.defs or "scc" not in body[-1].row.writes:
        front = f"{body[-1].inst.addr:#x}: {_text(body[-1])!r}" if body else "no instruction of the range"
        raise NotLifted(f"{where} is not behind a compare of SCC ({front} is in front of it): {counted}")
    # The flag is the loop's condition and no value of the kernel: nothing behind the loop can take it.
    for item in lifted.items[lifted.items.index(region.items[-1]) + 1 :]:
        if "scc" in item.row.reads:
            raise NotLifted(
                f"{item.inst.addr:#x}: {_text(item)!r} reads the flag of the loop's compare "
                f"({body[-1].inst.addr:#x}) behind the loop: the flag of a lifted loop's compare is the loop's "
                "condition, and nothing else reads it"
            )
        if "scc" in item.row.writes or item.target is not None:
            break
    return GOES_ON[back.row.name]


def _lifter_wrote(text: str, name: str):
    """(the statements of the module, the statements in front of the region, the lines of the region) of what
    the lifter wrote for the region ``name``: the function ``name`` in a module of its own.

    The one place that takes the lifter's file apart. Not taken: the tables of the function's interface,
    which the wires of the split replace, and what the generated file has already.
    """
    rows = text.split("\n")
    tree = ast.parse(text)

    def source(node):
        return "\n".join(rows[node.lineno - 1 : node.end_lineno])

    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    region = next(node for node in function.body if isinstance(node, ast.With))
    module = [
        source(node)
        for node in tree.body
        if node is not function
        and not isinstance(node, ast.Expr)
        and not (isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Dict, ast.Set)))
        and source(node) != "import flydsl.expr as fx"
    ]
    # In front of its region the function names its parameters: the region's name, and scopes the caller can
    # give, which a split kernel does not.
    setup = [
        source(node).replace("lds_scopes or ", "").replace("(name)", f'("{name}")')
        for node in function.body[: function.body.index(region)]
        if not isinstance(node, ast.Expr)
    ]
    return module, setup, rows[region.lineno : region.end_lineno]


def lift_loop(lifted, region: Region, oplist) -> Loop:
    """The range ``region`` as a lifted loop; NotLifted where it is no loop to lift or the lifter cannot write
    an instruction of its body, in the lifter's words.

    ``oplist``: the instruction list as the lifter reads it.
    """
    goes_on = loop_condition(lifted, region)
    body = region.items[:-1]
    texts = [" ".join(item.inst.text.split()) for item in body]
    insts = [
        lifter.lift_one(lifter.Line(text, lifter.is_wait(text) or lifter.is_nop(text), item.inst.addr), oplist)
        for item, text in zip(body, texts)
    ]
    flow = lifter.settle(insts, extended=oplist.extended, live_out=READ_BEHIND)
    for item, inst in zip(body, insts):
        if inst.kind == "gap" or inst.loop_control:
            # settle() without loop=True marks loop_control only through control_only(), whose words (control
            # flow) do not fit a loop body: the reason is the split's.
            why = NOT_USED if inst.loop_control else inst.why
            raise NotLifted(
                f"{item.inst.addr:#x}: {_text(item)!r} cannot be written in a region of the check level: "
                f"{inst.gap or 'left out'}: {why}"
            )
    # The lifter's own defaults; the line that opens the region, with its hazards=, is written here.
    asked = argparse.Namespace(compiler="check", plain_manual=False, hazards=None, lds_alias="auto", loop=False)
    module, setup, lines = _lifter_wrote(lifter.emit_region(asked, insts, flow, region.name, "the range"), region.name)
    return Loop(flow, module, setup, lines, goes_on)


def loop_registers(loop: Loop):
    """({register: (value, word)} of the values the body of ``loop`` takes, the same of what is in each register
    it names at its end): 32-bit registers as the split names them, values as the lifter follows them."""
    taken = {f"{value.file}{value.lo + word}": (value, word) for value in loop.flow.live_in for word in range(value.n)}
    at_end = {f"{file}{n}": held for (file, n), held in loop.flow.bind.items() if file not in lifter.CARRIED}
    return taken, at_end


# --------------------------------------------------------------------------------------------------
# Writing

NO_WIRES = Wires([], [], [])


def _exit(to: str) -> str:
    """The operand of a branch that leaves its region for the place ``to``: the front end numbers the exits."""
    return f'r.exit("{to}")'


def _place(variable: str, name: str) -> str:
    """The line of the place ``name``, the block a region of that name begins, or the kernel's end."""
    return f'    {variable} = fx.place("{name}")'


def _place_read(variable: str, place: str, register: str) -> str:
    """The line that reads ``register`` at the place in ``place``: one of the first statements there."""
    return f'    {variable} = {place}.read("{register}", fx.Int32)'


def _order(register: str):
    """Where ``register`` stands among the registers a region takes over: a, s, v, then by number."""
    return "asv".index(register[0]), int(register[1:])


def _mir(item, label=None) -> str:
    """The line of one instruction. The one place that spells a branch: ``label`` is what branch_label gave; an
    exit keeps its label in the comment."""
    operands = [label if takes == "label" else given for given, takes in zip(item.operands, item.row.operands)]
    ops = "".join(
        f", {_exit(o.to)}" if isinstance(o, Exit) else f', "{o}"' if isinstance(o, str) else f", {raw._literal(o)}"
        for o in operands
    )
    text = (
        item.inst.text
        if label is None
        else _text(item) if isinstance(label, Exit) else f"{item.inst.text.split()[0]} {label}"
    )
    return f'        mir("{item.row.name}"{ops})  # {text}'


def _region_lines(region: Region, labels: dict, wires: Wires) -> list:
    """The region as it is written: the values in, the instructions with their labels, the values out."""
    preserves = ", ".join(raw._source(name) for name in PRESERVES)
    lines = [
        *wires.before,
        f'    with fx.region("{region.name}", mode="manual", compiler="none", preserves=({preserves})) as r:',
        "        mir = fx.rocdl.mir",
        *[f'        r.bind("{register}", {value})' for register, value in wires.binds],
    ]
    needed = {labels[item.inst.addr] for item in region.items if item.target is not None}
    for item in region.items:
        if raw._label(item.inst.addr) in needed:
            lines.append(f'        r.label("{raw._label(item.inst.addr)}")')
        lines.append(_mir(item, labels.get(item.inst.addr)))
    if raw._label(region.behind) in needed:
        lines.append(f'        r.label("{raw._label(region.behind)}")')
    return lines + [f'        {variable} = r.read("{register}", fx.Int32)' for register, variable in wires.reads]


def _registers(held) -> str:
    """The value in a run of registers, where ``held`` gives (value, word) of what is in each: a value of the
    lifted body, a part of one, or several put together."""
    first, at = held[0]
    if all(value is first and word == at + n for n, (value, word) in enumerate(held)):
        if len(held) == first.n:
            return first.name
        return f"{first.name}[{at}]" if len(held) == 1 else f"{first.name}[{at}:{at + len(held)}]"
    return f"fx.Vector.from_elements([{', '.join(_registers([one]) for one in held)}], fx.Int32)"


def _loop_lines(region: Region, loop: Loop, wires: Wires, hazards: str, helper) -> list:
    """The lifted range as it is written: its values placed, the loop with the region the lifter wrote, the
    variables of the loop, and behind it the registers later regions read.

    ``wires`` is the split's, register by register: what is bound is put together into the values the body
    takes, what is read is taken out of the values the body leaves.
    """
    taken, at_end = loop_registers(loop)
    source = dict(wires.binds)
    lines = list(wires.before)
    for value in loop.flow.live_in:
        words = [source[f"{value.file}{value.lo + word}"] for word in range(value.n)]
        whole = words[0] if value.n == 1 else f"fx.Vector.from_elements([{', '.join(words)}], fx.Int32)"
        # Placed in the registers the original has it in: the lifter's region takes its values placed.
        lines.append(f"    {value.name} = {value.place}({whole})")
    # A register the body writes and does not read first is no variable of the loop yet: the value in it is
    # made one, so that the code behind the loop sees it. It starts undefined; the loop runs at least once.
    results = []
    for register, _variable in wires.reads:
        if register not in taken and not any(value is at_end[register][0] for value in results):
            results.append(at_end[register][0])
    for value in results:
        undefined = f"{helper}()" if value.n == 1 else f"fx.Vector.from_elements([{helper}()] * {value.n}, fx.Int32)"
        lines.append(f"    {value.name} = {undefined}")
    goes_on = GOES_ON_VARIABLE.format(region.name)
    lines += [
        *loop.setup,
        f"    {goes_on} = fx.Boolean(True)",  # the body runs before the first test, as in the original
        f"    while {goes_on}:",
        f'        with fx.region("{region.name}", mode="manual", compiler="check", hazards="{hazards}"):',
        *[f"    {line}" for line in loop.lines],
    ]
    # What the body leaves in the registers of a value it takes is that value in the next round.
    for value in loop.flow.live_in:
        held = [at_end[f"{value.file}{value.lo + word}"] for word in range(value.n)]
        if any(one is not value or word != n for n, (one, word) in enumerate(held)):
            lines.append(f"        {value.name} = {_registers(held)}")
    lines.append(f"        {goes_on} = {loop.goes_on.format(loop.flow.flag_outs[0].name)}")
    # A register of a value the body takes is read out of that variable, which holds what the last round left.
    for register, variable in wires.reads:
        lines.append(f"    {variable} = {_registers([taken[register] if register in taken else at_end[register]])}")
    return lines


def write(lifted, arch: str, regions, labels: dict, wires=None, launch=(), helper=None, loops=None, hazards=HAZARDS):
    """The kernel as a FlyDSL kernel of ``regions``.

    ``wires``: {region name: Wires}, and under END the place of the kernel's end where an exit names it;
    ``launch``: the lines in front of the first region; ``helper``: the name
    of the function that gives an undefined value, where one is bound; ``loops``: {range name: Loop} of the
    ranges that are lifted, written with ``hazards``.
    """
    wires = wires or {}
    loops = loops or {}
    # What stands around the regions is what asm2raw.py writes around the one region of the whole kernel.
    whole = raw.write_py(lifted, arch).split("\n")
    close = whole.index('"""')
    kernel = next(n for n, line in enumerate(whole) if line.startswith("@flyc.kernel("))
    first = next(n for n, line in enumerate(whole) if line.startswith("    with fx.region("))
    behind = whole.index("", first)
    preserves = ", ".join(raw._source(name) for name in PRESERVES)
    exits = bool(_exits(regions, labels))
    lines = [
        whole[0],
        "",
        *textwrap.wrap(
            f"The kernel is cut into {len(regions)} regions, in the kernel's order: "
            f"{', '.join(region.name for region in regions)}. It is written by four rules, so that the compiler "
            "adds nothing in a region and nothing in front of or behind one; only asm2raw.py --check shows that "
            "it added nothing:",
            110,
        ),
        "",
    ]
    if not exits:
        lines += [
            "1. What the hardware loads at launch is bound in the region that reads it first, else in the first one.",
            "2. The kernel's last s_endpgm is not written: the compiler ends the kernel.",
            f"3. Every region is written with preserves=({preserves}): the compiler saves neither around it.",
            f"4. A register the code reads that nothing wrote is bound to an undefined value, {UNWRITTEN}().",
            "",
            "A value that a region reads and an earlier one wrote is read out there (r.read) and bound here (r.bind).",
            "A branch goes to a label of its own region; a label at the end of a region is the first instruction",
            "behind it. What else the kernel descriptor asks the hardware for is in COMPILE_HINTS. Run as a script",
            f"with FLYDSL_GPU_ARCH={arch}, this writes the compiled code object.",
        ]
    else:
        lines += [
            "1. What the hardware loads at launch is bound in every region that reads it or passes it on before",
            "   anything wrote it, else in the first one.",
            "2. The kernel's last s_endpgm is not written: the compiler ends the kernel.",
            f"3. Every region is written with preserves=({preserves}): the compiler saves neither around it.",
            f"4. A register the code reads that nothing wrote on any way to it is bound to an undefined value, "
            f"{UNWRITTEN}().",
            "",
            *textwrap.wrap(
                "Every region but the first stands behind its place (fx.place, named as the region) and reads there "
                "the registers it takes over (read), which it binds (r.bind). A branch that is an exit of its region "
                "is written r.exit(place); any other branch goes to a label of its own region, and a label at the end "
                "of a region is the first instruction behind it. The place end, where an exit names it, is the "
                "kernel's end. What else the kernel descriptor asks the hardware for is in COMPILE_HINTS. Run as a "
                f"script with FLYDSL_GPU_ARCH={arch}, this writes the compiled code object.",
                110,
            ),
        ]
    if loops:
        lines += [
            "",
            *textwrap.wrap(
                f"Lifted, and none of the regions the rules are about: {', '.join(loops)}. Each is a loop of compiled "
                "code whose body is a region of the check level: the instructions of the range without its back "
                "branch, as tools/asm2region.py writes them, on values placed in the registers the original has "
                "them in. The loop goes round as long as the range's compare says, and its body runs before the "
                f'first test. The compiler checks such a region, and under hazards="{hazards}" it '
                + {
                    "fix": "adds the waits and nops the region needs.",
                    "error": "refuses the compile for a wait or nop it needs and does not hold.",
                }.get(hazards, "reports what it needs."),
                110,
            ),
        ]
    hints = tuple(f"    {raw._source(hint)}:" for hint in WHOLE_KERNEL_HINTS)
    lines += [line for line in whole[close:kernel] if not line.startswith(hints)]
    # What the regions of the lifter name: once, whichever loop names it. Its imports go behind the file's.
    named = list(dict.fromkeys(statement for loop in loops.values() for statement in loop.module))
    imports = [statement for statement in named if statement.startswith(("import ", "from "))]
    at = lines.index("import flydsl.expr as fx") + 1
    lines[at:at] = imports
    if helper:
        lines += [
            f"def {helper}():",
            '    """The value of a register that the code reads and nothing wrote: any value, and no instruction."""',
            "    from flydsl._mlir.dialects import llvm",
            "    from flydsl.expr.typing import T",
            "",
            "    return fx.Int32(llvm.mlir_undef(T.i32))",
            "",
            "",
        ]
    for statement in named:
        if statement not in imports:
            apart = statement.startswith("def ")  # a function stands two lines from its neighbours
            lines += ["", ""] * (apart and lines[-1] != "") + [statement] + ["", ""] * apart
    if named and lines[-1] != "":
        lines += ["", ""]
    lines += whole[kernel:first] + list(launch)
    for region in regions:
        mine = wires.get(region.name, NO_WIRES)
        if region.name in loops:
            lines += _loop_lines(region, loops[region.name], mine, hazards, helper)
        else:
            lines += _region_lines(region, labels, mine)
    # The place of the kernel's end, where an exit names it: the last statement.
    lines += wires.get(END, NO_WIRES).before
    return "\n".join(lines + whole[behind:])


# --------------------------------------------------------------------------------------------------
# What LLVM says of the regions

_VALUE_REGISTER = re.compile(r"([sva])(?:(\d+)|\[(\d+):(\d+)\])")
# LLVM says "raw region", the error of the compile relays it as "none region".
_REFUSAL = re.compile(r"fly\.mir\.raw: (?:raw|none) region (\d+): (.*)")
_REGION_NAME = re.compile(r'(?:raw|none) region (\d+) is the region "([^"]+)"')


def singles(names):
    """(the vector, scalar and accumulation registers among ``names`` as LLVM lists them, one by one; the rest)."""
    registers, rest = [], []
    for name in names:
        m = _VALUE_REGISTER.fullmatch(name)
        if not m:
            rest.append(name)
            continue
        lo, hi = int(m.group(2) or m.group(3)), int(m.group(2) or m.group(4))
        registers += [f"{m.group(1)}{n}" for n in range(lo, hi + 1)]
    return registers, rest


def refusals(stderr: str) -> list:
    """[(the region's name, LLVM's text)] of every region that LLVM refused in a compile."""
    named = dict(_REGION_NAME.findall(stderr))
    found = (_REFUSAL.search(line) for line in stderr.splitlines())
    return [(named.get(m.group(1), f"none region {m.group(1)}"), m.group(2).strip()) for m in found if m]


def compile_py(py_path: str, built: str, arch: str, workdir: str):
    """Run the generated file ``py_path``: (whether it wrote the code object ``built``, the run, the path of
    its region report or None). A compile that a region check fails writes the report and no code object.

    The environment is that of asm2raw.py's check, with an empty cache for every compile.
    """
    scratch = tempfile.mkdtemp(dir=workdir)
    reports = os.path.join(scratch, "reports")
    env = dict(
        os.environ,
        FLYDSL_RUNTIME_CACHE_DIR=os.path.join(scratch, "cache"),
        FLYDSL_REGION_REPORT=reports,
        FLYDSL_GPU_ARCH=arch,
        COMPILE_ONLY="1",
    )
    if os.path.exists(built):
        os.remove(built)
    run = subprocess.run([sys.executable, py_path, built], env=env, capture_output=True, text=True)
    ok = not run.returncode and os.path.exists(built) and os.path.getsize(built) > 0
    written = [name for name in (os.listdir(reports) if os.path.isdir(reports) else []) if name.endswith(".json")]
    return ok, run, os.path.join(reports, written[0]) if len(written) == 1 else None


def reported_regions(report) -> dict:
    """{region name: what the region report at the path ``report`` says of it}; {} without a report."""
    if report is None:
        return {}
    with open(report) as fh:
        return {entry.get("name"): entry for entry in json.load(fh).get("raw_regions", [])}


def not_compiled(run) -> list:
    """Why a compile gave no code object: LLVM's refusal of each region, else the last error lines."""
    refused = [f"{name}: LLVM refuses: {text}" for name, text in refusals(run.stderr)]
    lines = run.stderr.strip().splitlines()
    errors = [line.strip() for line in lines if "error:" in line.lower()]
    return refused or (errors or lines)[-3:] or [f"exit status {run.returncode} and no code object"]


def read_and_written(lifted, arch: str, regions, labels: dict, trial):
    """({region name: the registers the region reads before it writes them}, {region name: the registers it
    writes}) of the kernel cut into ``regions``.

    The one place that knows where the lists come from: the region report of one compile of the kernel with a
    placeholder bound in each region to every vector, scalar and accumulation register its instructions name.
    Nothing else of that compile is taken: its values are not the kernel's. A region that LLVM refuses, one that
    reads another register before it writes it for one, cannot stand where the cuts put it: Refused.
    """
    # A kernel cut with exits has its places, and no place reads.
    taken = {name for name, _bytes in raw.parameters(lifted.func)}
    placeholders = {name: Wires([line], [], []) for name, (_variable, line) in places(regions, labels, taken).items()}
    for region in regions:
        named = singles(operand for item in region.items for operand in item.operands if isinstance(operand, str))[0]
        before = placeholders.get(region.name, NO_WIRES).before
        placeholders[region.name] = Wires(before, [(register, "0") for register in dict.fromkeys(named)], [])
    ok, run, report = trial("lists", write(lifted, arch, regions, labels, placeholders))
    if not ok:
        # LLVM's refusal of each region it refused, in its words; else how the compile failed.
        failed = "" if refusals(run.stderr) else "the kernel with placeholders for its values did not compile: "
        raise Refused(failed + "; ".join(not_compiled(run)))
    reported = reported_regions(report)
    missing = [region.name for region in regions if region.name not in reported]
    if missing:
        raise Refused(f"the region report of the compile does not have the region {', '.join(missing)}")
    reads = {region.name: singles(reported[region.name].get("read_first", []))[0] for region in regions}
    written = {region.name: set(singles(reported[region.name].get("written", []))[0]) for region in regions}
    return reads, written


def wire(regions, reads: dict, written: dict, launch: dict, taken, lifted=()):
    """({region name: Wires}, the lines of the launch values, the helper's name or None): where each value a
    region reads comes from.

    The last earlier region that writes the register; else, for a register the hardware loads, the launch;
    else nothing wrote it, and it is undefined. A launch value in several registers is bound whole, unless an
    earlier region wrote one of them: then the part in the register read, computed in front of the first
    region. What the hardware loads and no region takes from the launch is bound in the first region, so that
    the compiled kernel has the hardware load it too. ``taken``: the names the generated file has already.

    ``lifted``: the names of the ranges that are lifted. Such a range binds and reads nothing: its wires are
    the registers its values are put together from and taken apart into, one by one, a launch value in several
    registers too. What no region takes from the launch is bound in the first region that is not lifted, and a
    register a lifted range writes without reading it is a variable that starts undefined: the helper.
    """

    def fresh(name):
        while name in taken:
            name += "_"
        return name

    wires = {region.name: Wires([], [], []) for region in regions}
    loaded, parts, helper = set(), {}, None
    for number, region in enumerate(regions):
        mine = wires[region.name]
        for register in reads[region.name]:
            source = next((r for r in reversed(regions[:number]) if register in written[r.name]), None)
            if source:
                bind = (register, fresh(f"{source.name}_{register}"))
                if bind not in wires[source.name].reads:
                    wires[source.name].reads.append(bind)
            elif register in launch:
                pair, variable, _expression = launch[register]
                loaded.add(variable)
                held = [r for r, value in launch.items() if value == launch[register]]
                apart = region.name in lifted and len(held) > 1
                if apart or any(r in written[earlier.name] for r in held for earlier in regions[:number]):
                    bind = (register, fresh(f"{variable}_{register}"))
                    parts[bind[1]] = PARTS[held.index(register)].format(fresh(variable))
                else:
                    bind = (pair, fresh(variable))
            else:
                helper = fresh(UNWRITTEN)
                bind = (register, fresh(UNDEFINED.format(register)))
                mine.before.append(f"    {bind[1]} = {helper}()")
            if bind not in mine.binds:
                mine.binds.append(bind)
    home = next((region.name for region in regions if region.name not in lifted), None)
    for pair, variable, _expression in dict.fromkeys(launch.values()):
        if variable not in loaded and home:
            wires[home].binds.append((pair, fresh(variable)))
    if any(register not in reads[name] for name in lifted for register, _variable in wires[name].reads):
        helper = fresh(UNWRITTEN)
    lines = [f"    {fresh(variable)} = {expression}" for _pair, variable, expression in dict.fromkeys(launch.values())]
    return wires, lines + [f"    {name} = {expression}" for name, expression in parts.items()], helper


def crosses(loop: Loop, wires: Wires) -> None:
    """NotLifted where a register that a later region takes from a lifted range holds no value of the lifter at
    the range's end: LLVM and the lifter each say what the range writes, and the split wires by both."""
    _taken, at_end = loop_registers(loop)
    for register, _variable in wires.reads:
        if register not in at_end:
            raise NotLifted(
                f"LLVM has the range write {register}, which a later region reads, and the lifter has no value in it"
            )


# --------------------------------------------------------------------------------------------------
# What goes over a cut with exits


def _fresh(name: str, taken) -> str:
    """``name``, or as many underscores behind it as make it none of ``taken``, as wire() names its variables."""
    while name in taken:
        name += "_"
    return name


def places(regions, labels: dict, taken) -> dict:
    """{name: (variable, line)} of the places of a kernel cut with exits: one in front of every region but the
    first, named as the region, and END where an exit names the kernel's end; {} for a kernel without an exit.
    ``taken``: the names the generated file has already."""
    exits = _exits(regions, labels)
    named = [region.name for region in regions[1:]] * bool(exits)
    named += [END] * any(to == END for _region, _item, (to,) in exits)
    variables = {name: _fresh(PLACE.format(name), taken) for name in named}
    return {name: (variable, _place(variable, name)) for name, variable in variables.items()}


def _writes(item) -> set:
    """The registers ``item`` writes, by the roles of its operands: its first definitions that are register names,
    and what it writes besides; a range taken apart, and nothing but vector, scalar and accumulation registers."""
    named = [operand for operand in item.operands[: item.row.defs] if isinstance(operand, str)]
    return set(singles(named + item.row.writes)[0])


def left(regions, labels: dict) -> dict:
    """{region name: {a region it goes on to: the registers written on every path from the region's start to
    every way there}}, from the instruction list.

    The paths are those of the region's own blocks: one begins at the region's start, at the target of a branch
    of the region that is in it, and behind every branch. A block is entered with what every way into it left,
    and the first one with nothing.
    """
    found = {}
    for number, region in enumerate(regions):
        items, behind = region.items, _behind(regions, number)
        at = {item.inst.addr: n for n, item in enumerate(items)}
        starts = {0} | {at[item.target] for item in items if item.target in at}
        starts |= {n + 1 for n, item in enumerate(items[:-1]) if item.target is not None}
        starts = sorted(starts)
        blocks = list(zip(starts, starts[1:] + [len(items)]))
        writes = [set().union(*(_writes(item) for item in items[lo:hi])) for lo, hi in blocks]
        # Each block's ways on: (True, a block of the region) or (False, the region it goes on to).
        ways_on = []
        for k, (_lo, hi) in enumerate(blocks):
            last, mine = items[hi - 1], []
            label = labels.get(last.inst.addr)
            if isinstance(label, Exit):
                mine.append((False, label.to))
            elif last.target in at:
                mine.append((True, starts.index(at[last.target])))
            elif last.target is not None:
                mine.append((False, behind))  # to the label at the region's end
            if last.row.name != UNCONDITIONAL:
                mine.append((True, k + 1) if k + 1 < len(blocks) else (False, behind))
            ways_on.append(mine)
        # Until nothing changes, from all the region writes: a block no way enters takes nothing away.
        everything = set().union(*writes)
        entered = [set()] + [set(everything) for _block in blocks[1:]]
        changed = True
        while changed:
            changed = False
            for k in range(1, len(blocks)):
                into = [entered[j] | writes[j] for j, mine in enumerate(ways_on) if (True, k) in mine]
                new = set.intersection(*into) if into else set(everything)
                if new != entered[k]:
                    entered[k], changed = new, True
        found[region.name] = {}
        for k, mine in enumerate(ways_on):
            for inside, to in mine:
                if not inside:
                    there = found[region.name].get(to)
                    done = entered[k] | writes[k]
                    found[region.name][to] = done if there is None else there & done
    return found


def _settle(sets: dict, names, step) -> dict:
    """``sets`` with each of ``names`` given ``step(name)`` until nothing changes."""
    changed = True
    while changed:
        changed = False
        for name in names:
            new = step(name)
            if new != sets[name]:
                sets[name], changed = new, True
    return sets


def flow(regions, labels: dict, need: dict, written: dict, launch) -> tuple:
    """(left(), live, may, sure) of a kernel cut with exits, each {region name: registers}, over the graph of
    ways(): ``live``, what a region reads before it writes it or passes on to a region it goes on to, which does
    not get it written on the way there; ``may``, what a region on some way from the kernel's start wrote;
    ``sure``, what holds a written or launch value on every way into it, the launch values at the start.

    ``need``, ``written``: {region name: the registers it reads before it writes them, the registers it writes},
    as LLVM says; ``launch``: the registers the hardware loads. Refused where the instruction list has a region
    write another set of registers than LLVM has it write: a write LLVM misses would have a region bind an
    undefined value where the register may hold a written one.
    """
    gone = left(regions, labels)
    for region in regions:
        listed = set().union(*(_writes(item) for item in region.items))
        differ = sorted(listed ^ set(written[region.name]), key=_order)
        if differ:
            raise Refused(
                f"the instruction list and the compiler do not agree on what {region.name} writes: {', '.join(differ)}"
            )
    graph = ways(regions, labels)
    names = [region.name for region in regions]
    into = {name: [source for source in names for to in graph[source] if to == name] for name in names}
    live, may = {name: set() for name in graph}, {name: set() for name in names}
    _settle(live, names[::-1], lambda name: set(need[name]).union(*(live[to] - gone[name][to] for to in graph[name])))
    _settle(may, names, lambda name: set().union(*(may[q] | written[q] for q in into[name])))
    # From every register down: a loop keeps only what every way round it holds.
    sure = {name: set(launch).union(*need.values(), *written.values()) for name in names}
    sure[names[0]] = set(launch)
    _settle(sure, names[1:], lambda name: set.intersection(*(sure[q] | gone[q][name] for q in into[name])))
    return gone, live, may, sure


def one_way(live: dict, may: dict, sure: dict) -> dict:
    """{region name: the registers it takes over, in their order, that a region on a way to it may have written
    and not every way into it holds}, in the kernel's order, of what flow() gives; a region without one is left
    out."""
    found = {name: sorted(live[name] & may[name] - sure[name], key=_order) for name in may}
    return {name: registers for name, registers in found.items() if registers}


def carry(regions, labels: dict, need: dict, written: dict, launch: dict, taken):
    """({region name: Wires}, the lines in front of the first region, the helper's name or None) of a kernel cut
    with exits: what each region binds, and what it reads at its place.

    ``need``, ``written``: as flow() takes them; ``launch``: launch_values(); ``taken``: the names the generated
    file has already. A region binds each register it has live: what was read at its place where a region may
    have written it, also where a way into it does not hold a value (one_way()), else the launch value, else, where
    it reads it, an undefined value. A register that a region takes over on one way in only is bound to the
    undefined value also where a region only passes it on: on a way in that holds no value, it is live, and the
    compiler takes the read at the place only where something is bound. Every line that is neither a place nor a
    place read stands in front of the first region. Refused, in one line: what flow() refuses.
    """
    _gone, live, may, sure = flow(regions, labels, need, written, launch)
    taken_over = set().union(*one_way(live, may, sure).values())
    names = [region.name for region in regions]
    at = places(regions, labels, taken)
    wires, loaded, parts, undefined, helper = {}, set(), {}, {}, None
    for region in regions:
        name, before, binds = region.name, [], []
        if name in at:
            before.append(at[name][1])
        for register in sorted(live[name], key=_order):
            if register in may[name]:
                bind = (register, _fresh(f"{name}_{register}", taken))
                before.append(_place_read(bind[1], at[name][0], register))
            elif register in launch:
                pair, variable, _expression = launch[register]
                loaded.add(variable)
                held = [r for r, value in launch.items() if value == launch[register]]
                # The other half of a pair written on a way here: the half alone, cut out of the pair.
                if any(r in may[name] for r in held):
                    bind = (register, _fresh(f"{variable}_{register}", taken))
                    parts[bind[1]] = PARTS[held.index(register)].format(_fresh(variable, taken))
                else:
                    bind = (pair, _fresh(variable, taken))
            elif register in need[name] or register in taken_over:
                helper = _fresh(UNWRITTEN, taken)
                bind = (register, _fresh(UNDEFINED.format(register), taken))
                undefined[bind[1]] = f"    {bind[1]} = {helper}()"
            else:
                continue
            if bind not in binds:
                binds.append(bind)
        wires[name] = Wires(before, binds, [])
    for pair, variable, _expression in dict.fromkeys(launch.values()):
        if variable not in loaded:
            wires[names[0]].binds.append((pair, _fresh(variable, taken)))
    if END in at:
        wires[END] = Wires([at[END][1]], [], [])
    lines = [f"    {_fresh(variable, taken)} = {expr}" for _pair, variable, expr in dict.fromkeys(launch.values())]
    lines += [f"    {name} = {expression}" for name, expression in parts.items()]
    return wires, lines + list(undefined.values()), helper


def split(lifted, arch: str, ranges, workdir: str, lift=(), hazards=HAZARDS, oplist=None):
    """(the regions, the generated file, the lines of the report on it) of the kernel cut at ``ranges``; Refused
    if it cannot be cut there, or if a range named in ``lift`` cannot be lifted.

    ``oplist``: the instruction list as the lifter reads it, where a range is lifted.
    """
    regions, labels = plan(lifted, ranges)
    exits = _exits(regions, labels)
    if exits:
        for number, (first, last) in enumerate(sorted(ranges), 1):
            if RANGE.format(number) in lift:
                raise Refused(f"{RANGE.format(number)} {first:#x}:{last:#x} cannot be lifted: {EXITS_NOT_LIFTED}")
    loops = {}

    def lifting(region, step, *args):
        try:
            return step(*args)
        except NotLifted as why:
            raise Refused(f"{region.name} {_span(region)} cannot be lifted: {why}") from None

    # Before any compile: what cannot be lifted is said at once.
    for region in regions:
        if region.name in lift:
            loops[region.name] = lifting(region, lift_loop, lifted, region, oplist)

    def trial(name, text):
        base = os.path.join(workdir, name)
        with open(base + ".py", "w") as fh:
            fh.write(text)
        return compile_py(base + ".py", base + ".hsaco", arch, workdir)

    reads, written = read_and_written(lifted, arch, regions, labels, trial)
    # A lifted range takes its values as the lifter follows them, and a later region takes from it every
    # register it names, also one it only reads: beside a value that is put together from several registers
    # and placed for the loop, LLVM refuses those registers' values of the region in front.
    for name, loop in loops.items():
        takes, at_end = loop_registers(loop)
        reads[name], written[name] = list(takes), written[name] | set(at_end)
    launch = launch_values(raw.descriptor_fields(lifted.func.descriptor))
    taken = {name for name, _bytes in raw.parameters(lifted.func)}
    taken_over = {}
    if exits:
        wires, lines, helper = carry(regions, labels, reads, written, launch, taken)
        taken_over = one_way(*flow(regions, labels, reads, written, launch)[1:])
    else:
        wires, lines, helper = wire(regions, reads, written, launch, taken, set(loops))
    for region in regions:
        if region.name in loops:
            lifting(region, crosses, loops[region.name], wires[region.name])
    # The registers bound to the undefined value, as the report of the whole kernel words them.
    unwritten = {
        name: [r for r, value in w.binds if value.startswith(UNDEFINED.format(""))] for name, w in wires.items()
    }
    undefined = [f"{name}: {' '.join(registers)}" for name, registers in unwritten.items() if registers]
    report = [f"undefined reads: {'; '.join(undefined)}"] if undefined else []
    if taken_over:
        said = "; ".join(f"{name}: {' '.join(registers)}" for name, registers in taken_over.items())
        report.append(f"{ONE_WAY_READS}: {said}")
    return regions, write(lifted, arch, regions, labels, wires, lines, helper, loops, hazards), report


# --------------------------------------------------------------------------------------------------
# Checking


def lifted_regions(report: str, names):
    """(the lines of the split's report, the instructions the compiler added) of what the region report at
    ``report`` says of the lifted regions ``names``: the status, what the compiler added, what the region reports
    it needs beyond that, the violations."""
    with open(report) as fh:
        entries = {entry.get("name"): entry for entry in json.load(fh).get("regions", [])}
    lines, added = [], []
    for name in names:
        entry = entries.get(name)
        if entry is None:
            lines.append(f"lifted: {name}: not in the region report")
            continue
        # A wait or nop the compiler put into the region, and an instruction it made itself, a copy for one.
        mine = [rec.get("asm") for rec in entry.get("added_lines", []) if rec.get("origin", "compiler") == "compiler"]
        mine += [rec.get("asm") for rec in entry.get("order", {}).get("created", [])]
        counts, violations = entry.get("added", {}), entry.get("violations", [])
        # What the region needs and the compiler did not add: what it reports. A region whose hazards the
        # compiler fixes says nothing of what it needs: that is what was added.
        needed = entry.get("needed", counts)
        reported = {kind: needed.get(kind, 0) - counts.get(kind, 0) for kind in ("waits", "nops")}
        lines.append(
            f"lifted: {name}: {entry.get('compiler')}, status {entry.get('status')}, violations {len(violations)}; "
            f"added by the compiler: {counts.get('waits', 0)} waits, {counts.get('nops', 0)} nops, "
            f"{counts.get('copies', 0)} copies; reported and not added: {reported['waits']} waits, "
            f"{reported['nops']} nops"
        )
        lines += [f"  added: {name}: {asm}" for asm in mine]
        lines += [f"  violation: {name}: {v.get('check')}: {v.get('message')}" for v in violations]
        added += mine
    return lines, added


# The kinds of the instructions the compiler may add at the edge of a region, as the region report names them,
# and the names an instruction of each kind has.
EDGE_KINDS = {"wait": ("s_waitcnt", "s_wait_"), "nop": ("s_nop",), "branch": ("s_branch",)}


def _goes_to(at: int, code: bytes) -> int:
    """Where the branch at ``at`` with the bytes ``code`` goes, read from its encoding as raw.lift() reads it."""
    offset = int.from_bytes(code[:2], "little")
    return at + 4 + 4 * (offset - (1 << 16) if offset >= (1 << 15) else offset)


def only_at_edges(lifted, regions, built: str, tools: dict, reported: dict):
    """How many instructions the compiler added at the edges of ``regions``, where the kernel in the code object
    ``built`` is the original but for them and the region report ``reported`` lists each of them; else None.

    The code is, in order: for each region its additions in front of it, its instructions and its additions
    behind it, then what stands in no region (the kernel's end). An addition is the next one listed at its edge,
    by its text (a branch by its name), of a kind of EDGE_KINDS and with a name of that kind. An instruction of
    the original has its bytes, but for bits the encoding does not use; a branch may differ in its displacement
    and goes to the place of its target or to the first of the additions directly in front of it. An added branch
    goes to the first instruction behind it, or to the first of the additions between them.
    """
    with open(built, "rb") as fh:
        mine = next((f for f in raw.functions(raw.Elf(fh.read())) if f.name == lifted.func.name), None)
    if mine is None:
        return None
    bounds = raw.objdump_bounds(tools["llvm-objdump"], built)
    ours = [
        (at, mine.code[at - mine.addr : at - mine.addr + bounds[at][0]], bounds[at][1])
        for at in sorted(bounds)
        if mine.addr <= at < mine.addr + mine.size
    ]
    records = [record for entry in reported.values() for record in entry.get("edge", [])]
    if any(
        r.get("kind") not in EDGE_KINDS
        or r.get("where") not in ("front", "behind")
        or not (r.get("asm") or "").strip().startswith(EDGE_KINDS[r["kind"]])
        for r in records
    ):
        return None
    # What the code is to be: (an instruction of the original, None) or (None, the record of an addition).
    expected, inside = [], set()
    for region in regions:
        edge = reported.get(region.name, {}).get("edge", [])
        expected += [(None, record) for record in edge if record["where"] == "front"]
        expected += [(item, None) for item in region.items]
        expected += [(None, record) for record in edge if record["where"] == "behind"]
        inside |= {id(item) for item in region.items}
    expected += [(item, None) for item in lifted.items if id(item) not in inside]
    if len(expected) != len(ours) or len(expected) - len(lifted.items) != len(records):
        return None
    place = {item.inst.addr: n for n, (item, _record) in enumerate(expected) if item is not None}

    def lands(target: int, n: int, after: int = -1) -> bool:
        # At the place n, or at the first of the additions directly in front of it (behind the place ``after``).
        first = n
        while first - 1 > after and expected[first - 1][0] is None:
            first -= 1
        return target in (ours[n][0], ours[first][0])

    for n, ((item, record), (at, code, text)) in enumerate(zip(expected, ours)):
        if item is None:
            if record["kind"] == "branch":
                behind = next((m for m in range(n + 1, len(expected)) if expected[m][0] is not None), None)
                if text.split()[0] != record.get("asm", "").strip() or behind is None:
                    return None
                if not lands(_goes_to(at, code), behind, n):
                    return None
            elif " ".join(text.split()) != " ".join(record.get("asm", "").split()):
                return None
            continue
        theirs = item.inst.raw
        if len(code) != len(theirs):
            return None
        if item.target is not None:
            if code[2:] != theirs[2:] or not lands(_goes_to(at, code), place[item.target]):
                return None
            continue
        mask = raw.unused_bits(item.inst.encoding, item.inst.size)
        for word in range(0, len(theirs), 4):
            a, b = theirs[word : word + 4], code[word : word + 4]
            if a != b and not raw.only_unused_differ(a, b, mask[word : word + 4]):
                return None
    return len(records)


def check(
    lifted, regions, py_path: str, tools: dict, arch: str, workdir: str, built: str, kept: str, lift=(), hazards=HAZARDS
):
    """(the comparison of asm2raw.py, the lines of the split, why the check failed or []).

    ``lift``: the names of the lifted ranges, whose part of the region report goes into the lines, written
    with ``hazards``.
    """
    ok, run, report = compile_py(py_path, built, arch, workdir)
    if not ok:
        if os.path.exists(built):
            os.remove(built)
        detail = [f"exit status {run.returncode}"] + not_compiled(run)
        said = []
        # A lifted region that fails its check fails the compile, and the report says of it what failed: kept.
        if report is not None and lift:
            os.replace(report, kept)
            said = lifted_regions(kept, lift)[0]
        return {"failed": "the FlyDSL kernel did not compile", "detail": detail}, said, ["it did not compile"]
    if report is None:
        failed = {"failed": "no region report", "detail": [f"the compile of {lifted.func.name} wrote no region report"]}
        return failed, [], ["no region report"]
    os.replace(report, kept)
    result = raw.compare(lifted, built, tools)
    if "failed" in result:
        return result, [], [result["failed"]]
    # The register counts are LLVM's own in a split kernel: shown, and no part of the launch state.
    counts = [f"{field} {theirs} -> {ours}" for field, theirs, ours in result["descriptor"] if field in COUNT_FIELDS]
    result["launch"] = [field for field in result["launch"] if field not in COUNT_FIELDS]
    reported = reported_regions(kept)
    findings = [finding for entry in reported.values() for finding in entry.get("findings", [])]
    edges = [
        f"  edge: {name}: {edge.get('where')} {edge.get('kind')} [{edge.get('pass')}]: {edge.get('asm')}"
        for name, entry in reported.items()
        for edge in entry.get("edge", [])
    ]
    lines = [
        f"{COUNTS_REFERENCE}: {', '.join(counts) or 'same'}",
        raw.region_lines({"findings": findings})[0],
        f"edge: {len(edges)}" + (" instructions of the compiler in front of or behind a region" if edges else ""),
        *edges,
    ]
    said, added = lifted_regions(kept, lift)
    lines += said
    why, at_edges = [], None
    if not raw.identical(result):
        # With what the compiler added in a lifted region the kernel is not the original. Where the author asked
        # for it (--hazards fix) and nothing else differs, that is said and is no failure: the instructions it
        # added are named above.
        ours = sorted(" ".join(text.split()) for text in result.get("added", []))
        asked = hazards == "fix" and added and not result.get("removed")
        if asked and ours == sorted(" ".join(asm.split()) for asm in added):
            lines.append(
                f"the instructions differ only by the {len(added)} instructions the compiler added in the lifted regions"
            )
        else:
            # Where nothing is lifted and no finding says that the kernel does not end the program: what the compiler
            # added at the edges of the regions alone is no failure, and the edge lines above name it.
            tail = any(finding.get("kind") == "tail" for finding in findings)
            if not lift and edges and not tail:
                at_edges = only_at_edges(lifted, regions, built, tools, reported)
            if at_edges:
                lines.append(
                    f"the instructions differ only by the {at_edges} instructions the compiler added at the edges of "
                    "the regions"
                )
            else:
                why.append("the instructions differ")
    # Unlike the whole kernel's, a split kernel's launch state decides: the split reproduces only its own.
    if result["launch"]:
        why.append(f"the launch state differs ({', '.join(result['launch'])})")
    if edges and not at_edges:
        why.append(f"the compiler added {len(edges)} instructions at the edges of the regions")
    if list(reported) != [region.name for region in regions if region.name not in lift]:
        why.append(f"the region report has the regions {', '.join(map(str, reported)) or 'none'}")
    return result, lines, why


def report_text(lifted, regions, result=None, lines=(), why=(), lift=()) -> str:
    """The report of a split: that of asm2raw.py with the regions, the lines of the split and the verdict."""
    shown = [
        region.name
        + (f" {_span(region)}" if region.span else "")
        + f" ({len(region.items)} instructions{', lifted' if region.name in lift else ''})"
        for region in regions
    ]
    text = raw.report_text(lifted, result).splitlines()
    text.insert(1, f"regions: {', '.join(shown)}")
    lines = list(lines)
    state = next((n for n, line in enumerate(text) if line.startswith("launch state:")), None)
    if state is not None and lines:
        text.insert(state + 1, lines.pop(0))
    text += lines
    if why:
        kept = f"{lifted.func.name}{SUFFIX}.py and its code object are not kept"
        text.append(f"SPLIT FAILED: {'; '.join(why)}; {kept}")
    return "\n".join(text) + "\n"


def given_ranges(given: str) -> list:
    """[(first address, last address)] of what --split was given: ranges as --ranges lists them."""
    ranges = []
    for one in given.split(","):
        ends = re.fullmatch(r"(?:0x)?([0-9a-fA-F]+):(?:0x)?([0-9a-fA-F]+)", one.strip())
        if not ends:
            raise ValueError(f"{SPLIT_FLAG} {one!r} is not a range A:B of two addresses as {RANGES_FLAG} lists them")
        ranges.append((int(ends.group(1), 16), int(ends.group(2), 16)))
    return ranges


def read_flags(ap, args):
    """(the ranges of --split, the ranges of --lift in the kernel's order) of asm2raw.py's arguments; ([], []) for
    --ranges. A usage error stops the run before the code object is read, so that it leaves nothing behind."""
    flags = f"{RANGES_FLAG} and {SPLIT_FLAG}"
    if not args.func:
        ap.error(f"{flags} take one kernel: name it with --func")
    if args.ranges and args.split is not None:
        ap.error(f"{flags} are two runs: first the ranges, then the split at the ones picked")
    if args.compare:
        ap.error(f"{flags} do not go with --compare")
    if args.ranges:
        return [], []
    if args.emit != "py":
        ap.error(f"{SPLIT_FLAG} writes a FlyDSL kernel: give --emit py")
    try:
        ranges = given_ranges(args.split)
    except ValueError as malformed:
        ap.error(str(malformed))
    lift = [name.strip() for name in args.lift.split(",")] if args.lift is not None else []
    names = [RANGE.format(number) for number in range(1, len(ranges) + 1)]
    for name in lift:
        if name not in names:
            ap.error(f"{LIFT_FLAG} {name!r} is not a range of this split: it has {', '.join(names)}")
    return ranges, [name for name in names if name in lift]  # in the kernel's order, as the report lists them


def run(args, lifted, tools: dict, built_dir: str, given) -> int:
    """--ranges and --split of asm2raw.py on the lifted kernel, with --lift and --hazards; the exit status.
    ``given``: what read_flags() made of the arguments."""
    func = lifted.func

    def oplist():
        # The list asm2raw.py read the kernel with, as the lifter reads it.
        return lifter.OpList(args.oplist or os.path.join(args.out, f"machine-op-list-{args.arch}.tsv"))

    if args.ranges:
        sys.stdout.write(raw.report_text(lifted, None) + ranges_text(lifted, oplist()))
        return 0
    ranges, lift = given
    base = os.path.join(args.out, func.name + SUFFIX)
    try:
        with tempfile.TemporaryDirectory(dir=args.out) as workdir:
            hazards = args.hazards or HAZARDS
            regions, text, undefined = split(
                lifted, args.arch, ranges, workdir, lift, hazards, oplist() if lift else None
            )
            with open(base + ".py", "w") as fh:
                fh.write(text)
            result, lines, why = None, [], []
            if args.check:
                built, kept = os.path.join(built_dir, func.name + SUFFIX + ".hsaco"), base + ".region.json"
                result, lines, why = check(
                    lifted, regions, base + ".py", tools, args.arch, workdir, built, kept, lift, hazards
                )
                # A kernel whose check failed is not left to look like a result: the reports say why.
                for path in (base + ".py", built) if why else ():
                    if os.path.exists(path):
                        os.remove(path)
    except Refused as refused:
        sys.stdout.write(raw.report_text(lifted, None) + f"NOT SPLIT: {refused}\n")
        return 1
    text = report_text(lifted, regions, result, lines + undefined, why, lift)
    with open(base + ".report.txt", "w") as fh:
        fh.write(text)
    sys.stdout.write(text)
    return 1 if why else 0
