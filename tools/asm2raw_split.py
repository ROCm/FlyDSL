#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Cut a kernel that asm2raw.py lifted into several regions the compiler adds nothing to.

Reached through tools/asm2raw.py, with --func: --ranges lists the loop ranges of the kernel, --split A:B[,C:D...]
writes the kernel cut in front of and behind each range of addresses. The instructions stay as they are and
in their order; the kernel becomes the regions part0, range1, part1, range2, ... (a part without an
instruction is left out), each a region of the none level inside other code: a value goes into it with
`r.bind` and comes out of it with `r.read`.

The file is written by four rules, meant to keep the compiler from adding an instruction in a region or in
front of or behind one; the generated file states them:

    1. what the hardware loads at launch is bound to its register in the region that reads it first, and
       what no region takes from the launch in the first region: the compiled kernel has the hardware load
       what the original has it load;
    2. the kernel's last s_endpgm is not written: the compiler ends the kernel;
    3. every region is written with preserves=("exec", "mode");
    4. a register the code reads that nothing wrote is bound to an undefined value, and the report names it.

The rules are no proof: only --check shows that the compiler added nothing. Without it the file is written
and neither compiled as it stands nor compared.

Which registers a region reads before it writes them, and which it writes, LLVM says: in a region of the none
level nothing here follows a value through the code (a lifted range is the lifter's, see --lift). One compile with a placeholder bound to every register the instructions of a region
name reports both, region by region; nothing else of it is taken. Where a region reads one half of the argument
pointer from the launch and an earlier region wrote the other half, that half alone is bound, cut out of the
pointer in front of the first region. --check compiles the result and compares it with the original as for
the whole kernel; it fails if an instruction differs (but for what the compiler added in a lifted range, see
--lift), if the launch state differs (the register counts aside, which LLVM sets), or if the region report
lists an instruction of the compiler at the edge of a region (`edge`). A failed check keeps the report and the
region report, and removes the FlyDSL kernel and its code object.

A branch goes to a label of its own region, or leaves it for the first instruction behind it, unless that
is the first instruction of a range: a range is entered only by falling into it. Any other branch, an
instruction that ends the program in front of the kernel's last and the indexed-register mode are refused
in one line that names the instruction; a launch state with anything but the argument pointer in s[0:1],
the work-group ids x, x and y or x, y and z and the work-item id x is refused in one line that names each
descriptor field, as is a rounding mode or a private segment, which no compile hint sets. Nothing is then
written. `can be cut` in the list of --ranges is the verdict of these rules: LLVM can still refuse the
split, a flag read across a cut for one.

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
(--hazards warn) it adds nothing and the report names the waits and nops the region needs; under --hazards fix
it adds them and the report names them: where the instructions differ by these alone, --check says so and
passes, and any other difference fails it. A range that is no such loop, or holds what asm2region.py cannot
write, is refused before anything is written, and --ranges says of each range that can be cut whether it is
such a loop with every instruction one asm2region.py can write; whether the lifted kernel compiles to the
original's instructions only --check says.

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
# span: the addresses of the first and the last instruction of a range; None for a part.
# behind: the address of the first instruction behind the region.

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


def branch_label(item, region: Region, home: dict) -> str:
    """The label the branch ``item`` of ``region`` is written with; Refused where it cannot be written.

    The one place that decides it. ``home`` gives the region of an address; the kernel's last instruction
    has none. A label of the region itself is in front of an instruction of it, or at its end: the branch
    then leaves the region for the first instruction behind it.
    """
    where = f"{item.inst.addr:#x}: {_text(item)!r}"
    to = home.get(item.target)
    if to is region:
        return raw._label(item.target)
    if to is not None and to.span:
        raise Refused(
            f"{where} enters the range {_span(to)} from outside it: a range is entered only by falling into it"
        )
    if item.target == region.behind:
        return raw._label(item.target)
    if region.span:
        raise Refused(
            f"{where} leaves the range {_span(region)} to another place than the first instruction behind it "
            f"({region.behind:#x}): a branch goes to a label of its region"
        )
    raise Refused(
        f"{where} goes between the parts in front of and behind a range, from {region.name} to "
        f"{to.name if to else 'the end of the kernel'}: a branch goes to a label of its region"
    )


def plan(lifted, ranges):
    """(the regions, {address of a branch: its label}) of the kernel cut at ``ranges``; Refused if it cannot be."""
    not_cut_anywhere(lifted)
    regions = cut(lifted, ranges)
    home = {item.inst.addr: region for region in regions for item in region.items}
    labels = {
        item.inst.addr: branch_label(item, region, home)
        for region in regions
        for item in region.items
        if item.target is not None
    }
    return regions, labels


def ranges_text(lifted, oplist=None) -> str:
    """The loop ranges of the kernel, one line each: from the target of a backward branch to the branch.

    ``oplist``: the instruction list as the lifter reads it; with it, a range that can be cut is listed with
    whether it is a counted loop the lifter can write.
    """
    index = {item.inst.addr: n for n, item in enumerate(lifted.items)}
    branches = [item for item in lifted.items if item.target is not None]
    loops = sorted({(item.target, item.inst.addr) for item in branches if item.target <= item.inst.addr})
    lines = []
    for first, last in loops:
        try:
            regions, _labels = plan(lifted, [(first, last)])
            verdict = "can be cut"
        except Refused as why:
            verdict = str(why)
        else:
            if oplist is not None:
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


def _mir(item, label=None) -> str:
    """The line of one instruction. The one place that spells a branch: ``label`` is what branch_label gave."""
    operands = [label if takes == "label" else given for given, takes in zip(item.operands, item.row.operands)]
    ops = "".join(f', "{o}"' if isinstance(o, str) else f", {raw._literal(o)}" for o in operands)
    text = item.inst.text if label is None else f"{item.inst.text.split()[0]} {label}"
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

    ``wires``: {region name: Wires}; ``launch``: the lines in front of the first region; ``helper``: the name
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
    if loops:
        lines += [
            "",
            *textwrap.wrap(
                f"Lifted, and none of the regions the rules are about: {', '.join(loops)}. Each is a loop of compiled "
                "code whose body is a region of the check level: the instructions of the range without its back "
                "branch, as tools/asm2region.py writes them, on values placed in the registers the original has "
                "them in. The loop goes round as long as the range's compare says, and its body runs before the "
                f'first test. The compiler checks such a region, and under hazards="{hazards}" it '
                + ("adds the waits and nops the region needs." if hazards == "fix" else "reports what it needs."),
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
    return "\n".join(lines + whole[behind:])


# --------------------------------------------------------------------------------------------------
# What LLVM says of the regions

_VALUE_REGISTER = re.compile(r"([sva])(?:(\d+)|\[(\d+):(\d+)\])")
_REFUSAL = re.compile(r"fly\.mir\.raw: raw region (\d+): (.*)")
_REGION_NAME = re.compile(r'raw region (\d+) is the region "([^"]+)"')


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
    return [(named.get(m.group(1), f"raw region {m.group(1)}"), m.group(2).strip()) for m in found if m]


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
    placeholders = {}
    for region in regions:
        named = singles(operand for item in region.items for operand in item.operands if isinstance(operand, str))[0]
        placeholders[region.name] = Wires([], [(register, "0") for register in dict.fromkeys(named)], [])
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


def split(lifted, arch: str, ranges, workdir: str, lift=(), hazards=HAZARDS, oplist=None):
    """(the regions, the generated file, the lines of the report on it) of the kernel cut at ``ranges``; Refused
    if it cannot be cut there, or if a range named in ``lift`` cannot be lifted.

    ``oplist``: the instruction list as the lifter reads it, where a range is lifted.
    """
    regions, labels = plan(lifted, ranges)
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
    wires, lines, helper = wire(regions, reads, written, launch, taken, set(loops))
    for region in regions:
        if region.name in loops:
            lifting(region, crosses, loops[region.name], wires[region.name])
    # The registers bound to the undefined value, as the report of the whole kernel words them.
    undefined = [
        f"{name}: {' '.join(register for register, value in w.binds if value.startswith(UNDEFINED.format('')))}"
        for name, w in wires.items()
        if w.before
    ]
    report = [f"undefined reads: {'; '.join(undefined)}"] if undefined else []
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
        mine = [rec.get("asm") for rec in entry.get("padding", []) if rec.get("origin", "compiler") == "compiler"]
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
    why = []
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
            why.append("the instructions differ")
    # Unlike the whole kernel's, a split kernel's launch state decides: the split reproduces only its own.
    if result["launch"]:
        why.append(f"the launch state differs ({', '.join(result['launch'])})")
    if edges:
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
        return lifter.OpList(args.list or os.path.join(args.out, f"machine-op-list-{args.arch}.tsv"))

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
