# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Regions: a span of a kernel with its own mode.

A kernel has a default mode, the compile hint ``region_mode`` (``"auto"`` unless
set). ``with fx.region(name, mode=...)`` overrides it for the code written
inside the block; ``mode=`` and ``compiler=`` are given by keyword::

    for k in range(0, n, 2):
        with fx.region("mma", mode="manual"):
            fx.copy(...)   # emitted in the order written here
            fx.gemm(...)

Modes:

``"auto"``
    The compiler decides the instruction order inside the span, and the region
    report names the span. The region is not transparent: its two ends are
    scheduling boundaries, so the code differs from the same kernel without it.
``"manual"``
    The written instruction order is the emitted order. Checked after code
    generation: a moved, reordered or duplicated instruction is a
    :class:`flydsl.RegionError` that names it. That includes an instruction the
    compiler took out of the region or out of the loop it was written in, such
    as a loop-invariant load: write it where it is to run.

A region written ``mode="manual"`` says with ``compiler=`` what the compiler
still does in it. The level is written in the source, with the mode, and
nowhere else; not written it is ``"assist"``, whatever is around the region.

``"assist"``
    The compiler chooses the registers nobody placed and the encodings, and it
    adds the waits and nops the code needs; the region report lists them.
``"check"``
    What is written is what is emitted: nothing is added, removed or changed,
    only checked. On top of ``"assist"``: every register an instruction of the
    region defines has a placement from the author (``register_place``, or
    ``out=`` of ``fx.rocdl.mir``); every instruction is an instruction-level
    op, that is a memory access, an MMA or an ``fx.rocdl.mir`` op, so
    arithmetic and address computations are written before the region; and
    ``fx.rocdl.mir`` ops are kept as written, not shrunk, folded, commuted or
    merged. Each miss is a :class:`flydsl.RegionError` that names the
    instruction.

    ``hazards=`` of such a region says what a wait or nop the compiler needs in
    it, and the author did not write, becomes. ``"warn"`` (not written, on
    gfx942 and gfx950): the compiler does not add it, and a
    :class:`flydsl.RegionWarning` names the instruction it is for and what to
    write; the compile goes on, and its binary is the region as written, without
    the wait. ``"error"``: a :class:`flydsl.RegionError` with the same lines.
    ``"fix"`` (not written, on any other target): the compiler adds it and the
    region report lists it as the compiler's, nothing else. There the wait or
    nop is often one that no call writes, so a warning would name something
    the author cannot do.
    What the first instruction of the region needs in straight-line code is
    pending from the code in front of the region: the compiler adds that, in
    front of the region, under every value, and it is a warning, under
    ``"error"`` too. To have none, write the wait in the region, or change
    the order or the registers so that none is needed. For a target other
    than gfx942 and gfx950 the compiler adds every wait and nop it needs under
    ``"warn"`` and ``"error"`` too, and the warning or the error names what it
    added.
``"none"``
    The compiler does nothing but encode: the region is machine instructions
    written on registers, with labels and branches, and it is emitted as
    written, these instructions in this order with these registers. Nothing is
    added, removed, changed or checked against a hazard; the waits and nops
    the compiler would have added are listed in the region report. Such a
    region is the whole kernel::

        @flyc.kernel
        def count(a: fx.Int64, n: fx.Int32):       # declared with their types, never used
            with fx.region("count", mode="manual", compiler="none") as r:
                fx.rocdl.mir("S_MOV_B32", "s5", 0)
                r.label("loop")
                fx.rocdl.mir("S_ADD_U32", "s5", "s5", 1)
                fx.rocdl.mir("S_CMP_LT_U32", "s5", "s4")
                fx.rocdl.mir("S_CBRANCH_SCC1", "loop")
                fx.rocdl.mir("S_ENDPGM", 0)

    or it stands inside a kernel with other code, and values pass through
    registers::

        with fx.region("step", mode="manual", compiler="none") as r:
            r.bind("s80", n)                               # values in: in front of the first instruction
            r.bind("v100", x)
            fx.rocdl.mir("V_ADD_U32_e32", "v101", "s80", "v100")
            y = r.read("v101", fx.Int32)                   # values out: the last thing in the region

    An instruction is ``fx.rocdl.mir`` with its name and every explicit
    operand: a register (``"v5"``, ``"s[0:1]"``, ``"vcc"``) or a label as a
    string, an immediate as an ``int``; no keyword. ``r.label(name)`` of the
    region object puts a label in front of the next instruction; a branch may
    name a label that is defined behind it. Any other statement in the region
    is an error that names its line. ``lock=`` and ``hazards=`` are not for
    such a region, and no switch sets the mode of one.

    ``r.bind(register, value)`` puts a value into a vector, scalar or
    accumulation register or range (``"v100"``, ``"s[80:81]"``, ``"a60"``)
    when the region starts: a value whose bits are the bits of the register,
    or a Python ``int`` for one register or a pair. ``r.read(register, type)``
    gives the value the region leaves in such a register, as a value of
    ``type``, which is what ``type=`` of ``fx.rocdl.mir`` takes; the compiler
    takes the read of a vector or accumulation register as a value per lane
    and the read of a scalar register as one value for the wave. The binds
    stand in front of the first instruction and label, the reads behind the
    last, and a register is bound once and read once. A register the region
    reads before it writes it has a value bound to it; SCC, VCC and M0 cannot
    be passed in, and a region inside other code that reads one of them
    before it writes it is refused.

    Inside other code, EXEC and the fields of the mode register that the
    region writes with an ``S_SETREG`` instruction are saved by the compiler
    in front of the region and restored behind it, outside the region, and
    the region report lists what was saved and the instructions added; a
    write of the mode register that the compiler cannot save is refused.
    ``preserves=("exec", "mode")`` names what the region leaves as it found
    it: the compiler then adds neither for it. Not written, nothing is
    promised; for a name of something the region does not write there is
    nothing to save either way.
    A wait, a nop or a register copy that the first instructions of the
    region need because of the code in front of it is placed in front of the
    region and listed in the report the same way; inside the region the
    compiler adds nothing: what it cannot place in front is a finding of the
    report, or a refusal.

    A kernel that is one such region and nothing else, without a bind, a read
    or ``preserves=``, is the whole kernel: it declares its arguments and
    does not use them, a register the code reads before it writes it holds
    what the hardware loaded at launch, and what the hardware loads and what
    the kernel descriptor declares are compile hints of the kernel
    (``launch_ids``, ``descriptor_vgprs``, ``descriptor_agprs``,
    ``descriptor_sgprs``). In any other kernel the region stands inside other
    code: it is emitted once, where it is written, and is left at its end;
    it cannot end the program or branch through a register, and it cannot
    write a register the kernel keeps for itself (its stack pointer, in a
    kernel that calls a function; its frame pointer). Such a region
    stands in ``"auto"`` code: inside another region, or in a kernel whose
    mode a switch sets to ``"manual"``, it is not supported yet. What the
    compiler refuses of such a region is a :class:`flydsl.RegionError` with
    its text and the line.

An ``"auto"`` or ``"manual"`` region may hold dynamic branches (``if``) and
loops, and other regions::

    with fx.region("hot", mode="manual"):
        fx.copy(...)
        if lane < n:                              # a branch on a device value
            fx.copy(...)
        for i in range(0, k):                     # a loop, with its control, is covered
            with fx.region("mma", mode="manual", compiler="check"):  # a region of its own, with its level
                ...

The region is then checked, reported and locked as its **parts**: one per basic
block, named by its place in the structure written here (``0``, ``0.then.0``,
``1.loop.0``, ...). Inside a part the written order is the emitted order;
between parts the compiler lays out the blocks and writes the branch
instructions, and every part is emitted once. A loop is emitted in the shape it
is written. The control flow has to be made of ``if`` / ``else`` and loops with
one exit; anything else is a :class:`flydsl.RegionError` that says so.

A ``compiler="check"`` region is straight-line code: no branch, loop or region
inside. A ``compiler="none"`` region holds no region either. An ``"auto"``
region inside ``"manual"`` code, a kernel or a region, is rejected.

In manual-mode code arithmetic (index and address computation) stays the
compiler's: it is not hoisted out of a loop as written, so write loop-invariant
arithmetic before the loop, but a pass that rewrites it (an address that
depends on the loop counter, cheap arithmetic of a branch arm) may emit it in
another place. The region report counts and lists these (``relocated``).

Without editing the kernel, ``FLYDSL_REGION_MODE`` and the compile hint
``region_mode`` override the modes, in one grammar: ``"manual"`` sets the kernel
default, ``"*=auto,mma=manual"`` the default and single regions by name. The
environment variable wins over the hint, the hint over the kernel source. The
mode of a region, first match:

1. its name in a switch;
2. ``"*=auto"`` (or ``"auto"``): every region except a ``compiler="none"``
   one is ``"auto"``, also one written ``mode="manual"``, so one switch gives
   the compiler's build of a migrated kernel;
3. the mode written on the region;
4. the kernel default (``"manual"`` or ``"*=manual"`` sets it; else ``"auto"``).

These switches set the mode only, ``"auto"`` or ``"manual"``: a
``compiler="check"`` region set to ``"auto"`` is an auto region, without the
checks of its level, and set to ``"manual"`` it stays a check region. The first
is a :class:`flydsl.RegionWarning` for each such region. A
``compiler="none"`` region is machine instructions: ``"*"`` leaves it as it is,
and naming it is an error. A name in a switch that no region of the compile
has is a ``ValueError`` for the hint and a :class:`flydsl.RegionWarning` for
the variable, which every kernel of the process sees. A locked region that a
switch makes ``"auto"`` is a trial, not what the lock holds: its lock is not
compared, a :class:`flydsl.RegionWarning` says so, and
``FLYDSL_REGION_LOCK=update`` under such a switch is a ``RegionError``.

A scheduling hint in ``"manual"`` code is an error. A helper shared with
``"auto"`` code that emits hints is called inside :func:`drop_hints_in_manual`:
there its hints are dropped in ``"manual"`` code and emitted in ``"auto"`` code,
so the helper is used as it is, not copied.
"""

import json
import re
import sys
import threading
import warnings
from contextlib import contextmanager
from typing import Literal, Sequence, Union

from .._mlir import ir
from .._mlir.dialects import cf
from ..utils import env
from .meta import _frame_position, _is_framework_file, _source_path_and_positions, capture_user_location, file_location

__all__ = ["region", "place"]

MODES = ("auto", "manual")
#: What the compiler still does in a ``"manual"`` region: the values of ``compiler=``.
COMPILER_NONE = "none"  # the none level; spelled here and in the annotation of ``region`` only
COMPILERS = ("assist", "check", COMPILER_NONE)
#: What a wait or nop the compiler needs in a ``compiler="check"`` region becomes: the values of ``hazards=``.
HAZARDS = ("warn", "error", "fix")
FLAG_MANUAL = 1
FLAG_EXACT = 2
#: With the two above: the compiler adds no wait and no nop in the region and reports the ones it needs.
FLAG_REPORT = 4
#: With ``FLAG_MANUAL`` only: the compiler may move loop-invariant arithmetic of the region out of its loop.
FLAG_HOIST = 8
#: The targets whose compiler reads ``FLAG_REPORT``. For any other the compiler adds what it needs.
_REPORT_ARCHS = ("gfx942", "gfx950")
_SWITCH_SETS = 'a switch sets only "auto" / "manual"'
#: The two switches, as a message names them.
_HINT, _VARIABLE = "the region_mode hint", "FLYDSL_REGION_MODE"
#: The spellings that are gone: the exception, the line to write instead, and what else to know.
#: Every refusal of one comes from :func:`retired`.
_RETIRED = {
    'fx.region(mode="exact")': (ValueError, 'mode="manual", compiler="check"', ""),
    "fx.region(padding=...)": (
        TypeError,
        'hazards="{hazards}"',
        'on a mode="manual", compiler="check" region: padding="report" is hazards="fix", padding="error" is '
        'hazards="error"',
    ),
    "fx.rocdl.mi": (AttributeError, "fx.rocdl.mir", ""),
    'the switch value "exact"': (ValueError, 'mode="manual", compiler="check"', f"in the source; {_SWITCH_SETS}"),
    "the compile hint region_modes": (TypeError, 'region_mode="{spec}"', "the grammar of FLYDSL_REGION_MODE{level}"),
}
#: Attribute of a kernel's ``gpu.func``: its regions as a JSON list.
REGIONS_ATTR = "fly.regions"

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
#: The op a ``compiler="none"`` region becomes, and the two ops a kernel that is one such region holds.
RAW_OP = "rocdl.fly.mir.raw"
_RETURN_OP = "gpu.return"
#: The op of a ``compiler="none"`` region inside other code.
_RAW_REGION_OP = "rocdl.fly.mir.raw.region"
#: Attribute of a kernel's ``gpu.func`` that has a place (``fx.place``): its places as JSON.
PLACES_ATTR = "fly.places"
#: What a ``compiler="none"`` region can promise to leave as it found it: the values of ``preserves=``.
PRESERVES = ("exec", "mode")
#: The registers ``r.bind`` and ``r.read`` take: one register or a range of the vector, scalar or accumulation
#: file. The two numbers of a range are its groups.
_VALUE_REGISTER = re.compile(r"^[vsa](?:\d+|\[(\d+):(\d+)\])$")
#: What to write for a register that has a name, by the call that refused it.
_THROUGH_A_REGISTER = {
    "bind": 'Bind the value to one and copy it in the region: r.bind("s80", value), then '
    'fx.rocdl.mir("S_MOV_B32", "m0", "s80")',
    "read": 'Copy it into one in the region and read that: fx.rocdl.mir("S_MOV_B64", "s[80:81]", "vcc"), then '
    'r.read("s[80:81]", fx.Int64)',
    # No instruction copies a register into SCC: a bound value cannot become it.
    "bind scc": "No instruction copies a value into it: compute it in the region, with an instruction that sets it",
}
#: A label of a ``compiler="none"`` region.
_LABEL = re.compile(r"^[A-Za-z_.$][A-Za-z0-9_.$]*$")
#: The spellings of a register in a ``compiler="none"`` region: one register or a range of a register file,
#: and the registers that have a name. Which of them the target has, and up to which number, LLVM checks.
_REGISTER = re.compile(
    r"^(?:(?:v|s|a|ttmp)(?:\d+|\[\d+:\d+\])"
    r"|vcc|vcc_lo|vcc_hi|exec|exec_lo|exec_hi|m0|scc|src_shared_base|sgpr_null)$"
)
#: Default of a parameter that no longer exists: giving it is an error that says what replaces it.
_REMOVED = object()


class _NotWritten:
    """Default of ``mode=``, ``compiler=``, ``hazards=`` and ``preserves=``.

    ``None`` is not it, so every written value is seen.
    """

    def __repr__(self):
        return "not written"


_NOT_WRITTEN = _NotWritten()
_active = threading.local()


def _refused(value, *types) -> type:
    """The exception for an argument that is not one of its values: ``TypeError`` if it is none of ``types``."""
    return ValueError if isinstance(value, types) else TypeError


def retired(spelling: str, source: str = "", **fill) -> Exception:
    """The error for a spelling that is gone: it says so and gives what to write instead on a line of its own.

    ``spelling`` is a key of ``_RETIRED``; ``source`` names the switch a value came from.
    """
    error, line, note = _RETIRED[spelling]
    text = f"{source}: {spelling} is gone" if source else f"{spelling} is gone"
    return error(f"{text}. Write:\n    {line.format(**fill)}" + (f"\n({note.format(**fill)})" if note else ""))


def _parse_modes(spec, source: str) -> dict:
    """``"manual"`` or ``"*=auto,mma=manual"``, as ``{name or "*": mode}``."""
    if not spec:
        return {}
    if not isinstance(spec, str):
        raise TypeError(f'{source}: expected a string such as "manual" or "*=auto,mma=manual", got {spec!r}')
    if "=" not in spec:
        modes = {"*": spec.strip()}
    else:
        modes = {}
        for part in spec.split(","):
            name, sep, mode = part.partition("=")
            if not sep or not name.strip():
                raise ValueError(f"{source}: expected name=mode, got {part!r}")
            modes[name.strip()] = mode.strip()
    for name, mode in modes.items():
        if mode in MODES:
            continue
        if mode == "exact":
            raise retired('the switch value "exact"', source)
        if mode in COMPILERS:
            raise ValueError(
                f"{source}: {mode!r} is a compiler level, which is written in the source (compiler=); {_SWITCH_SETS}. "
                f'fix: write "manual" or "auto" in the switch, and write compiler={mode!r} on the region in the source'
            )
        if name == "*":
            raise ValueError(f'{source}: a kernel\'s mode must be "auto" or "manual", got {mode!r}')
        raise ValueError(f'{source}: the mode of region {name!r} must be "auto" or "manual", got {mode!r}')
    return modes


def resolve_modes(compile_hints: dict) -> dict:
    """The mode overrides in force: ``{"*": kernel default, region name: mode}``.

    The compile hint ``region_mode`` and ``FLYDSL_REGION_MODE`` have one grammar; the variable wins.
    """
    if "region_modes" in compile_hints:
        spec, level = compile_hints["region_modes"], ""
        if isinstance(spec, dict):
            if "exact" in spec.values():
                # The line to write is one that is accepted: the old hint took the level, a switch does not.
                level = f'; {_SWITCH_SETS}: the level of "exact", compiler="check", is written in the source'
            spec = ",".join(f"{name}={'manual' if mode == 'exact' else mode}" for name, mode in spec.items())
        raise retired("the compile hint region_modes", spec=spec, level=level)
    modes = {}
    for _source, named in _switches(compile_hints):
        modes.update(named)
    return modes


def _switches(compile_hints: dict) -> list:
    """``[(source, {name or "*": mode})]`` of the two switches, the one that wins last."""
    return [
        (_HINT, _parse_modes(compile_hints.get("region_mode"), _HINT)),
        (_VARIABLE, _parse_modes(env.region.mode, _VARIABLE)),
    ]


def check_switch_names(compile_hints: dict, bases) -> None:
    """A region name in a switch that no region of the compile has: such a switch switches nothing.

    ``bases`` are the names, as written, of the regions of every kernel of the
    compile. For the hint it is a ``ValueError``. The variable is seen by every
    kernel of the process, so for it it is a :class:`flydsl.RegionWarning`.
    """
    from ..compiler.region_report import RegionWarning

    bases = sorted(set(bases))
    there = f"the regions of this compile are: {', '.join(bases)}" if bases else "this compile has no region"
    for source, named in _switches(compile_hints):
        missing = sorted(name for name in named if name != "*" and name not in bases)
        if not missing:
            continue
        names = ", ".join(map(repr, missing))
        how = "name one of them" if bases else "write the region in the kernel with fx.region(...)"
        text = f"{source}: no region is named {names}; {there}. fix: {how}, or drop {names} from {source}"
        if source == _HINT:
            raise ValueError(text)
        warnings.warn(RegionWarning(text), stacklevel=2)


def _mode_from(switches: list, base: str, written) -> str:
    """The mode under ``switches`` (as :func:`_switches` gives them) of the region written as ``base``."""
    modes = {}
    for _source, named in switches:
        modes.update(named)
    if base in modes:
        return modes[base]
    if modes.get("*") == "auto" or not written:
        return modes.get("*", "auto")
    return written


def region_mode(compile_hints: dict, base: str, written) -> str:
    """The mode of the region written as ``base`` with ``mode=written`` (``None``: not written).

    The order is the module's: a name, ``"*=auto"``, the written mode, the kernel default.
    """
    return _mode_from(_switches(compile_hints), base, written)


def switched_to_auto(compile_hints: dict, base: str, written=None) -> str:
    """The switch, as a message names it, that sets the region written as ``base`` to ``"auto"``; empty if none does.

    A switch does so when it decides the mode and the region would be
    ``"manual"`` without the ``"auto"`` the switches give it, by the mode
    written on the region or by a kernel default a switch sets.
    """
    switches = _switches(compile_hints)
    if _mode_from(switches, base, written) != "auto":
        return ""
    key = base if any(base in named for _source, named in switches) else "*"
    deciding = [i for i, (_source, named) in enumerate(switches) if key in named]
    if not deciding:
        return ""  # the written mode or the default decided
    i = deciding[-1]  # the variable wins over the hint
    source, named = switches[i]
    if named[key] != "auto":
        return ""  # a "*" that is not "auto" leaves the written mode to decide
    # Both switches may say "auto": taking only the deciding one away would leave the other.
    without = [
        (src, {k: v for k, v in modes.items() if k not in (base, "*") or v != "auto"}) for src, modes in switches
    ]
    if _mode_from(without, base, written) != "manual":
        return ""
    if key != "*":
        return source
    spec = compile_hints.get("region_mode") if source == _HINT else env.region.mode
    return f'{source} ("{spec}")'


def _switched_regions() -> dict:
    """``{(kernel symbol, region id): switch}`` of the regions of the last trace a switch makes auto.

    Kept beside the region table, not in it: the table is part of what is
    compiled, and a switched region compiles as one written ``"auto"``.
    """
    if not hasattr(_active, "switched_regions"):
        _active.switched_regions = {}
    return _active.switched_regions


def region_switch(symbol: str, region_id: int) -> str:
    """The switch that makes the region ``region_id`` of the last trace of ``symbol`` auto; empty if none does."""
    return _switched_regions().get((symbol, region_id), "")


def _dropped_hints() -> dict:
    """``{(kernel symbol, region id): {hint op: count}}`` of the hints the last trace dropped in manual code."""
    if not hasattr(_active, "dropped_hints"):
        _active.dropped_hints = {}
    return _active.dropped_hints


def count_dropped_hint(op: str) -> None:
    """Count a scheduling hint ``op`` that :func:`drop_hints_in_manual` dropped in the innermost region."""
    stack = _open_regions()
    if stack:
        region = stack[-1]
        symbol = ir.StringAttr(region._func.attributes["sym_name"]).value
        counts = _dropped_hints().setdefault((symbol, region.id), {})
        counts[op] = counts.get(op, 0) + 1


def region_dropped_hints(symbol: str, region_id: int) -> dict:
    """``{hint op: count}`` of the hints dropped in the region ``region_id`` of the last trace of ``symbol``."""
    return dict(_dropped_hints().get((symbol, region_id), {}))


def kernel_mode(compile_hints: dict) -> str:
    """A kernel's default mode: ``"auto"`` or ``"manual"``."""
    return resolve_modes(compile_hints).get("*", "auto")


def _open_regions() -> list:
    """The regions being traced right now, outermost first."""
    if not hasattr(_active, "stack"):
        _active.stack = []
    return _active.stack


def current_mode() -> str:
    """The mode of the code being traced right now."""
    stack = _open_regions()
    if stack:
        return stack[-1].mode
    from ..compiler.kernel_function import CompilationContext

    return kernel_mode(CompilationContext.get_compile_hints())


@contextmanager
def drop_hints_in_manual():
    """Inside the block, a scheduling hint traced in ``"manual"`` code is dropped instead of refused.

    For a helper shared with ``"auto"`` code whose fences or group barriers are
    meaningless where the written order is final: ``sched_group_barrier`` and
    ``sched_barrier`` with a mask, and the ``sched_*`` helpers built on them.
    In ``"auto"`` code they are emitted as without the block, so the helper's
    other callers get the same code. ``sched_barrier(0)``, which
    ``"manual"`` code takes, is emitted either way.
    """
    _active.drop_hints = getattr(_active, "drop_hints", 0) + 1
    try:
        yield
    finally:
        _active.drop_hints -= 1


def hints_dropped() -> bool:
    """Whether a scheduling hint traced in ``"manual"`` code now is dropped (:func:`drop_hints_in_manual`)."""
    return getattr(_active, "drop_hints", 0) > 0


def current_compiler() -> str:
    """The compiler level of the code being traced right now: ``"assist"``, ``"check"`` or ``"none"``.

    It is the level of the innermost region. Outside every region, and in
    ``"auto"`` code, it is ``"assist"``: the compiler does there what it does,
    and no level was written. Ask :func:`current_mode` for the mode.
    """
    stack = _open_regions()
    return stack[-1].compiler if stack else "assist"


def none_region():
    """The ``compiler="none"`` region being written right now, or ``None``."""
    stack = _open_regions()
    return stack[-1] if stack and stack[-1].compiler == COMPILER_NONE else None


def kernel_regions(func_op) -> list:
    """The regions recorded on a kernel's ``gpu.func``: dicts with id, name, mode, compiler, hazards, lock, file.

    ``file`` and ``line`` are where the ``with`` statement of the region is
    written: the lock lives beside that file, and a message names the place.

    The entry of a ``compiler="none"`` region also has ``raw``, where each
    entry of its body is written: ``files``; ``items``, a ``[file index,
    line]`` per entry, labels included, in the order of the body; ``labels``,
    the numbers of the entries that are labels; and ``region``, the same pair
    for the ``with`` statement. Only where the region has them: ``bound`` and
    ``read``, a ``{"reg": register, "line": [file index, line]}`` per
    ``r.bind`` and ``r.read`` in the order written, ``preserves``, the
    names it promises, and ``exits``, a ``{"place": name, "branches": [[file
    index, line], ...]}`` per exit in the order of its number.
    """
    if REGIONS_ATTR not in func_op.attributes:
        return []
    return json.loads(ir.StringAttr(func_op.attributes[REGIONS_ATTR]).value)


def kernel_places(func_op):
    """The places of a kernel's ``gpu.func`` (``fx.place``), or ``None`` for a kernel without one.

    ``files``, and ``places``, per place in the order written: ``name``;
    ``line``, ``[file index, line]``; ``reads``, a ``{"reg": register,
    "line": [file index, line]}`` per read; ``reached``, the numbers of the
    regions whose end or exit goes to it.
    """
    if PLACES_ATTR not in func_op.attributes:
        return None
    return json.loads(ir.StringAttr(func_op.attributes[PLACES_ATTR]).value)


def is_register(text) -> bool:
    """Whether ``text`` is the name of a register as a ``compiler="none"`` region spells one: ``"v5"``, ``"s[0:1]"``.

    The spelling only, and no stricter than the code generator's: whether the
    target has the register, and whether the instruction takes it, is checked
    when code is generated.
    """
    return isinstance(text, str) and _REGISTER.match(text) is not None


def _preserves(name: str, value) -> tuple:
    """``preserves=`` of region ``name`` as the names it promises, in the order of ``PRESERVES``.

    The one reader of the argument: not written and empty are the same,
    nothing is promised; ``None`` and a bare string, which would be read
    letter by letter, are not values.
    """
    if value is _NOT_WRITTEN:
        return ()
    names = ", ".join(f'"{known}"' for known in PRESERVES)
    if not isinstance(value, (tuple, list)):
        raise TypeError(
            f'region "{name}": preserves={value!r} is not a tuple of names: write preserves=({names}) with the names '
            "the region leaves as it found them, or leave it out to promise nothing"
        )
    for item in value:
        if not isinstance(item, str) or item not in PRESERVES:
            raise _refused(item, str)(f'region "{name}": preserves= takes the names {names}, got {item!r}')
    return tuple(known for known in PRESERVES if known in value)


def _value_register(what: str, name: str, register, kind: str = "region") -> None:
    """Refuse a register that ``r.bind`` / ``r.read`` (``what``) of region ``name`` does not take.

    ``kind`` is what ``name`` names: ``"place"`` for a read at a place.

    The one place that says which registers a value passes through: the
    vector, scalar and accumulation files. A register that has a name is
    refused with what to write instead.
    """
    if isinstance(register, str) and _VALUE_REGISTER.match(register):
        return
    if is_register(register):
        raise ValueError(
            f'{what}: {register!r} is not a register a value passes through, in {kind} "{name}": r.bind and r.read '
            'take a vector, scalar or accumulation register or range ("v100", "s[80:81]", "a60"). '
            f"{_THROUGH_A_REGISTER.get(f'{what} {register}', _THROUGH_A_REGISTER[what])}"
        )
    raise _refused(register, str)(
        f'{what}: the register is a name such as "v100", "s[80:81]" or "a60", got {register!r}, in {kind} "{name}"'
    )


def _bound_value(call: str, name: str, register: str, value):
    """The value ``r.bind`` puts into ``register`` of region ``name``, as an ``ir.Value``.

    The one place that says which values are accepted. A FlyDSL value goes in
    as it is: its bits are the bits of the register or range, and its size
    and type are checked where the kernel is compiled. A Python ``int`` is
    the constant of the size of one register or of a pair.
    """
    from .typing import as_ir_value

    where = f'{call} of region "{name}"'
    if isinstance(value, int) and not isinstance(value, bool):
        low, high = _VALUE_REGISTER.match(register).groups()
        bits = 32 if low is None else 32 * (int(high) - int(low) + 1)
        if bits not in (32, 64):
            raise TypeError(
                f"{where}: the value is the Python int {value}, and a Python int is the constant of one register "
                f"(32 bits) or of a pair (64). Bind a value of the size of {register}"
            )
        if not -(1 << (bits - 1)) <= value < (1 << bits):
            raise ValueError(
                f"{where}: {value} does not fit the {bits} bits of {register}. "
                f"fix: bind a value from {-(1 << (bits - 1))} to {(1 << bits) - 1}"
            )
        from .._mlir.dialects import arith

        # A pattern with the top bit set is that constant: the type has no sign.
        signed = value - (1 << bits) if value >= (1 << (bits - 1)) else value
        return arith.constant(ir.IntegerType.get_signless(bits), signed)
    result = None if isinstance(value, (bool, float)) else as_ir_value(value)
    if not isinstance(result, ir.Value):
        raise TypeError(
            f"{where}: the value is {value!r}, a {type(value).__name__}: a value is a FlyDSL value or a Python int. "
            "Write fx.Float32(1.0) for a float and 1 or 0 for a bool"
        )
    if isinstance(result.type, ir.IndexType):
        # An index has no size of its own, and nothing is converted on the way into a register.
        raise TypeError(
            f"{where}: the value is an index, which has no size of its own: bind it as the 32 or 64 bits it is to "
            "be, fx.Int32(value) or fx.Int64(value), computed in front of the region"
        )
    return result


def _read_type(call: str, name: str, type_, kind: str = "region") -> tuple:
    """``(ir type, DSL type or None)`` of the value ``r.read`` gives: what ``type=`` of ``fx.rocdl.mir`` takes."""
    from .rocdl.mir import _result_type  # one rule for the type of a value that comes out of a register

    try:
        return _result_type(type_)
    except TypeError:
        raise TypeError(
            f'{call} of {kind} "{name}": the second argument is the type of the value, a DSL type such as fx.Int32 '
            f"or an ir.Type, as type= of fx.rocdl.mir takes it, got {type_!r}"
        ) from None


def _user_position() -> tuple:
    """``(file, line, column)`` of the statement being traced: the innermost frame that is not the library's."""
    frame = sys._getframe(1)
    while frame is not None and _is_framework_file(frame.f_code.co_filename):
        frame = frame.f_back
    return _frame_position(frame) if frame is not None else ("", 0, 0)


def _user_places() -> list:
    """Where the statement being traced is written, as :func:`_op_places` says it of an op: innermost first."""
    from ..compiler.diagnostics import location_chain

    return [(frame.filename, frame.line, frame.col) for frame in location_chain(capture_user_location())]


def _source_error(findings, error=None) -> Exception:
    """The compile error for ``[(message, [(file, line, column), ...])]``: each message with its source lines.

    A place is where the statement the message is about is written, innermost
    first, as the locations of an op are; it is shown as the other compile
    errors show the line of an op. ``error`` is the class of the error, a
    ``DSLCompileError`` that takes ``diagnostics``.
    """
    from ..compiler.diagnostics import DiagRecord, DSLCompileError, SourceFrame

    records = [
        DiagRecord(message, [SourceFrame(file, line, col) for file, line, col in places if file and line])
        for message, places in findings
    ]
    return (error or DSLCompileError)(records[0].message, diagnostics=records)


def _op_places(op) -> list:
    """Where the statement that made ``op`` is written: ``[(file, line, column), ...]``, innermost first."""
    from ..compiler.diagnostics import location_chain

    return [(frame.filename, frame.line, frame.col) for frame in location_chain(op.location)]


def _statements(ops, text) -> list:
    """One finding of :func:`_source_error` per statement that made some of ``ops``; ``text(its ops)`` is its message."""
    statements = {}
    for op in ops:
        places = _op_places(op)
        # A statement is several ops: it is named once, where it is written.
        statements.setdefault(tuple(places[:1]), (places, []))[1].append(op)
    return [(text(made), places) for places, made in statements.values()]


def _op_names(ops) -> str:
    return ", ".join(dict.fromkeys(op.operation.name for op in ops))


def _preserves_keywords(preserves) -> dict:
    """How the names of ``preserves=`` reach the region op: the one place that knows the attribute."""
    return {"preserves": ir.ArrayAttr.get([ir.StringAttr.get(name) for name in preserves])} if preserves else {}


def _raw_region_op(number, body, bound=(), preserves=(), loc=None):
    """Make the op of a ``compiler="none"`` region inside other code, ``rocdl.fly.mir.raw.region``, where code goes.

    ``number`` and ``body`` are those of ``rocdl.fly.mir.raw``; ``bound`` is a
    ``(register, value)`` per value that goes in.
    """
    from .rocdl.mir import _ods  # the op is a target op; keep this module importable without it

    keywords = _preserves_keywords(preserves)
    if bound:
        keywords["regs"] = ir.ArrayAttr.get([ir.StringAttr.get(register) for register, _value in bound])
    return _ods("fly_mir_raw_region")(number, body, [value for _register, value in bound], loc=loc, **keywords)


def _ops(op):
    """Every op inside ``op``, at any depth."""
    for region in op.regions:
        for block in region.blocks:
            for inner in block.operations:
                yield inner
                yield from _ops(inner)


def none_kernel(func_op, compile_hints: dict) -> tuple:
    """The ``compiler="none"`` regions of the kernel ``func_op``, by their level: ``(kernel, inside)``.

    The one place that tells the two levels apart, where the kernel is
    complete. Kernel level: the region is the whole kernel, its only region
    and, with the return, its only op, and it has no bind, no read and no
    ``preserves=``. ``kernel`` is its table entry, and its op stays the
    ``rocdl.fly.mir.raw`` that LLVM takes as a kernel. Region level: every
    other kernel with a none region. ``inside`` is the entries of its none
    regions, and each of them is a ``rocdl.fly.mir.raw.region`` op where it
    stands: one that ended as ``rocdl.fly.mir.raw`` is replaced here. Such a
    kernel is ``"auto"`` code: one that a switch makes ``"manual"`` is an
    error with the line of each of the regions.
    """
    table = kernel_regions(func_op)
    inside = [entry for entry in table if entry["compiler"] == COMPILER_NONE]
    if not inside:
        return None, []
    # A region with a value or a promise is no RAW_OP.
    names = [op.operation.name for block in func_op.regions[0].blocks for op in block.operations]
    if len(table) == 1 and names == [RAW_OP, _RETURN_OP]:
        return inside[0], []
    if kernel_mode(compile_hints) == "manual":
        from ..compiler.region_report import RegionError

        source = next(source for source, named in reversed(_switches(compile_hints)) if "*" in named)
        findings = []
        for entry in inside:
            file, line = entry["raw"]["region"]
            findings.append(
                (
                    f'region "{entry["name"]}" is compiler="{COMPILER_NONE}" in a kernel with other code, and '
                    f'{source} sets the mode of the kernel to "manual": that is not supported yet: such a region '
                    'stands in "auto" code. Leave the kernel "auto" and write mode="manual" on the regions that '
                    "keep their order",
                    [(entry["raw"]["files"][file], line, 0)],
                )
            )
        raise _source_error(findings, RegionError)
    for op in [op for op in _ops(func_op) if op.operation.name == RAW_OP]:
        with ir.InsertionPoint(op):
            _raw_region_op(op.attributes["id"], op.attributes["body"], loc=op.location)
        op.operation.erase()
    return None, inside


def _enclosing_kernel():
    op = ir.InsertionPoint.current.block.owner.operation
    while op is not None:
        if op.name == "gpu.func":
            return op
        op = op.parent
    raise ValueError("fx.region must be used inside a @flyc.kernel")


def _target_arch() -> str:
    """The arch the kernel being traced is compiled for, such as ``"gfx942"``."""
    from ..compiler.backends import current_target

    return current_target().arch


def _user_file() -> str:
    frame = sys._getframe(2)
    while frame is not None and _is_framework_file(frame.f_code.co_filename):
        frame = frame.f_back
    return _source_path_and_positions(frame.f_code)[0] if frame is not None else ""


def _user_line() -> int:
    """The line of the ``with`` statement being entered: messages name it beside the region's name."""
    frame = sys._getframe(2)
    while frame is not None and _is_framework_file(frame.f_code.co_filename):
        frame = frame.f_back
    return _frame_position(frame)[1] if frame is not None else 0


def _kernel_config():
    """``(digest, text)`` of the plain constants in the closure of the kernel being traced, or ``None``.

    Two kernels made by one factory with different arguments have the same
    signature; this is what tells their region locks apart.
    """
    from ..compiler.kernel_function import KernelFunction
    from ..compiler.region_report import config_digest

    func = getattr(KernelFunction._current, "_func", None)
    cells = getattr(func, "__closure__", None) or ()
    values = {}
    for name, cell in zip(func.__code__.co_freevars if cells else (), cells):
        try:
            values[name] = cell.cell_contents
        except ValueError:  # a cell that is not filled yet
            pass
    digest, text = config_digest(values)
    return (digest, text) if text else None


class region:
    """``with fx.region(name, lock=False)``, or with ``mode="manual", compiler="assist"``: see the module.

    Everything but the name is given by keyword. ``mode=`` not written is the
    kernel's mode. ``compiler=`` is written only
    together with ``mode="manual"``; not written it is ``"assist"``.
    ``hazards=`` is written only together with ``mode="manual",
    compiler="check"``; not written it is ``"warn"`` on gfx942 and gfx950 and
    ``"fix"`` on other targets. ``None`` is not a value of any of the three:
    leave the argument out.

    ``hoist=True``, only with ``mode="manual"`` at level ``"assist"``, lets the
    compiler move the region's loop-invariant arithmetic out of its loop; the
    report lists it under ``hoisted``. A nested region does not inherit it.

    ``lock=True`` keeps the region in ``<file>.regions.lock`` beside the source
    file that holds the ``with fx.region(...)`` statement, and compares it on
    every compile (``FLYDSL_REGION_LOCK=update`` rewrites the file): the
    instruction order, the waits and nops written in it, and the registers the
    author planned (``register_place``, ``register_value``, ``out=``; every
    register of a ``compiler="check"`` region). A register nobody planned is
    compared as a value, which instruction it feeds, not by its number, so an
    edit elsewhere that only renumbers registers does not fail the lock.
    ``lock="literal"`` compares every register as emitted. ``lock="digest"``
    keeps one sha256 line per part instead of its lines; a difference names the
    part, and a rewrite with ``lock=True`` shows the lines. A change of the
    waves per SIMD that the registers of the kernel allow fails the lock too;
    a change of the waits, nops and register copies the compiler adds is a
    :class:`flydsl.RegionWarning`, since code in front of the region can change them.
    A region written ``mode="auto"`` has no lock: what a lock records is what
    such a region leaves to the compiler. Nor has a region without ``mode=``
    that the kernel's own mode makes ``"auto"``: ``lock=`` there is a
    :class:`flydsl.RegionError` that names its line. One that a switch makes
    ``"auto"`` is a trial, as the module says.

    A ``compiler="none"`` region is written with ``fx.rocdl.mir`` on registers
    and with :meth:`label`, :meth:`bind` and :meth:`read` of the region object
    (``with fx.region(...) as r``). It takes neither ``lock=`` nor
    ``hazards=``. ``preserves=`` is written only together with
    ``compiler="none"``: a tuple of the names ``"exec"`` and ``"mode"``, what
    the region leaves as it found it; not written, nothing is promised.

    The mode and level of the code being traced, and the block that drops
    scheduling hints in manual code, are reached from the class too:
    ``fx.region.current_mode()``, ``fx.region.current_compiler()`` and
    ``with fx.region.drop_hints_in_manual():``.
    """

    # The same objects as the module's functions, so one spelling reaches them from ``fx``.
    current_mode = staticmethod(current_mode)
    current_compiler = staticmethod(current_compiler)
    drop_hints_in_manual = staticmethod(drop_hints_in_manual)

    def __init__(
        self,
        name: str,
        *,
        mode: Literal["auto", "manual"] = _NOT_WRITTEN,
        compiler: Literal["assist", "check", "none"] = _NOT_WRITTEN,
        hazards: Literal["warn", "error", "fix"] = _NOT_WRITTEN,
        preserves: Sequence[Literal["exec", "mode"]] = _NOT_WRITTEN,
        lock: Union[bool, Literal["literal", "digest"]] = False,
        hoist: bool = False,
        padding=_REMOVED,
    ):
        if not isinstance(name, str) or not _NAME.match(name):
            raise _refused(name, str)(f"region name must match {_NAME.pattern}, got {name!r}")
        if padding is not _REMOVED:
            raise retired("fx.region(padding=...)", hazards="fix" if padding == "report" else "error")
        if mode is None:
            raise TypeError(f'region "{name}": mode=None is not a mode: leave it out for the kernel\'s mode')
        if mode is _NOT_WRITTEN:
            mode = None  # what the checks and messages below call a mode that is not written
        if mode == "exact":
            raise retired('fx.region(mode="exact")')
        if mode is not None and mode not in MODES:
            raise _refused(mode, str)(f"region mode must be one of {', '.join(MODES)}, got {mode!r}")
        if compiler is None:
            raise TypeError(
                f'region "{name}": compiler=None is not a level: leave it out for assist; the none level is the '
                f'string "{COMPILER_NONE}"'
            )
        if hazards is None:
            raise TypeError(
                f'region "{name}": hazards=None is not a value. fix: leave hazards= out, which is "warn" on gfx942 and '
                'gfx950 and "fix" on other targets.'
            )
        # Not written, the level is "assist"; every written one, that one too, is checked against the mode.
        if compiler is not _NOT_WRITTEN and compiler not in COMPILERS:
            raise _refused(compiler, str)(f"region compiler must be one of {', '.join(COMPILERS)}, got {compiler!r}")
        if compiler is not _NOT_WRITTEN and mode != "manual":
            raise ValueError(
                f'region "{name}": compiler= goes with a written mode="manual", got mode={mode!r}, '
                f'compiler={compiler!r}. fix: write mode="manual" on the region, or leave compiler= out'
            )
        if hazards is not _NOT_WRITTEN and hazards not in HAZARDS:
            raise _refused(hazards, str)(f"region hazards must be one of {', '.join(HAZARDS)}, got {hazards!r}")
        if hazards is not _NOT_WRITTEN and compiler == COMPILER_NONE:
            raise ValueError(
                f'region "{name}": hazards={hazards!r} on a compiler="{compiler}" region: hazards= says what a '
                'compiler="check" region does with a wait or nop the compiler needs. In such a region nothing is '
                "added, and what the compiler would have added is listed in the region report. Leave hazards= out"
            )
        if hazards is not _NOT_WRITTEN and compiler != "check":
            raise ValueError(
                f'region "{name}": hazards= goes with a written mode="manual", compiler="check", got mode={mode!r}, '
                f'compiler={compiler!r}: compiler="assist" always adds what it needs, and in "auto" code the '
                f'compiler decides everything. fix: leave hazards= out, or write fx.region("{name}", mode="manual", '
                f'compiler="check", hazards={hazards!r}), the level that adds no wait or nop and lets hazards= say '
                "what is done with one the compiler needs"
            )
        promised = _preserves(name, preserves)
        if preserves is not _NOT_WRITTEN and compiler != COMPILER_NONE:
            raise ValueError(
                f'region "{name}": preserves= goes with compiler="{COMPILER_NONE}", got mode={mode!r}, '
                f"compiler={compiler!r}: it names what a none region leaves as it found it. "
                "Leave preserves= out"
            )
        # A bool, "literal" or "digest", as the annotation says: 1 is neither, although 1 == True.
        if not isinstance(lock, (bool, str)) or lock not in (False, True, "literal", "digest"):
            raise _refused(lock, bool, str)(
                f'region lock must be False, True, "literal" or "digest", got {lock!r}. fix: pass one of them, or '
                "leave lock= out"
            )
        if lock and mode == "auto":
            raise ValueError(
                f'region "{name}": lock={lock!r} on a region written mode="auto": a lock records the instruction '
                'order and the registers, which an "auto" region leaves to the compiler. Lock a mode="manual" region'
            )
        if lock and compiler == COMPILER_NONE:
            raise ValueError(
                f'region "{name}": lock={lock!r} on a compiler="{compiler}" region: its code is emitted as written, '
                "so there is nothing a lock could keep. Leave lock= out"
            )
        if not isinstance(hoist, bool):
            raise _refused(hoist, bool)(f"region hoist must be True or False, got {hoist!r}")
        if hoist and (mode != "manual" or compiler in ("check", COMPILER_NONE)):
            level = "assist" if compiler is _NOT_WRITTEN else compiler
            raise ValueError(
                f'region "{name}": hoist=True is written only with mode="manual" and compiler="assist", got '
                f"mode={mode!r}, compiler={level!r}: "
                + (
                    'mode= is not written. fix: write mode="manual" on the region itself, or leave hoist= out'
                    if mode is None
                    else (
                        'in "auto" code the compiler moves loop invariants anyway. fix: leave hoist= out'
                        if mode != "manual"
                        else f'a compiler="{level}" region is emitted as written, nothing leaves it. '
                        'fix: leave hoist= out, or write compiler="assist"'
                    )
                )
            )
        self.base_name = name
        self.declared = mode
        self.declared_compiler = "assist" if compiler is _NOT_WRITTEN else compiler
        self.declared_hazards = hazards
        self.preserves = promised
        self.lock = lock
        self.declared_hoist = hoist

    def __enter__(self):
        from ..compiler.kernel_function import CompilationContext

        hints = CompilationContext.get_compile_hints()
        default = kernel_mode(hints)
        if self.declared_compiler == COMPILER_NONE:
            # Written on registers, the code has one meaning. A switch for the whole kernel leaves it as it is.
            named = [source for source, modes in _switches(hints) if self.base_name in modes]
            if named:
                raise ValueError(
                    f'{" and ".join(named)}: region "{self.base_name}" is compiler="{COMPILER_NONE}", and no switch '
                    f"sets the mode of such a region: it is machine instructions, emitted as written. Take "
                    f'"{self.base_name}=" out of the switch'
                )
            self.mode = "manual"
        else:
            self.mode = region_mode(hints, self.base_name, self.declared)
        # A switch sets the mode only: a check region it makes "auto" is an auto region.
        self.compiler = self.declared_compiler if self.mode == "manual" else "assist"
        # Outside a check region there is nothing to choose: the compiler adds what it needs.
        # Not written, the value follows the target: on gfx942 and gfx950 every wait and nop has a call the author
        # can write, so "warn" can be met; elsewhere it is often an instruction no call writes, and it would only nag.
        if self.compiler != "check":
            self.hazards = "fix"
        elif self.declared_hazards is _NOT_WRITTEN:
            self.hazards = "warn" if _target_arch().startswith(_REPORT_ARCHS) else "fix"
        else:
            self.hazards = self.declared_hazards
        # A region a switch makes "auto" is auto code, which the compiler hoists from anyway.
        self.hoist = self.declared_hoist and self.mode == "manual"
        stack = _open_regions()
        outer = stack[-1] if stack else None
        if outer is not None and outer.compiler == "check":
            raise ValueError(
                f'region "{self.base_name}" is inside the compiler="check" region "{outer.name}": '
                "such a region is straight-line code and holds no other region. "
                f'fix: write region "{self.base_name}" in front of or behind region "{outer.name}", not inside it'
            )
        if outer is not None and outer.compiler == COMPILER_NONE:
            raise ValueError(
                f'region "{self.base_name}" is inside the compiler="{COMPILER_NONE}" region "{outer.name}": '
                "such a region holds machine instructions (fx.rocdl.mir), labels, r.bind and r.read, and no other "
                f'region. fix: write region "{self.base_name}" in front of or behind region "{outer.name}", '
                "not inside it"
            )
        if outer is not None and self.declared_compiler == COMPILER_NONE:
            raise ValueError(
                f'region "{self.base_name}": compiler="{COMPILER_NONE}" inside the "{outer.mode}" region '
                f'"{outer.name}" is not supported yet: end "{outer.name}" in front of it and begin a new region '
                "behind it"
            )
        if self.mode == "auto" and (outer.mode if outer is not None else default) == "manual":
            where = f'the "manual" region "{outer.name}"' if outer is not None else 'a "manual" kernel'
            raise ValueError(
                f'region "{self.base_name}" is "auto" inside {where}, which is not supported: '
                'make the outer code "auto" and its hand-ordered parts "manual" regions'
            )

        self._func = _enclosing_kernel()
        table = kernel_regions(self._func)
        # The regions still open are not in the table yet.
        opened = [r for r in stack if r._func == self._func]
        # A helper traced twice declares its region twice: name, name.2, name.3 ...
        seen = sum(1 for entry in table if entry["base"] == self.base_name)
        seen += sum(1 for r in opened if r.base_name == self.base_name)
        self.name = self.base_name if not seen else f"{self.base_name}.{seen + 1}"
        switched = switched_to_auto(hints, self.base_name, self.declared) if self.mode == "auto" else ""
        # A switch that makes a locked region auto is a trial its lock waits out; without one the lock never applies.
        if self.lock and self.mode == "auto" and not switched:
            from ..compiler.region_report import RegionError

            raise _source_error(
                [
                    (
                        f'region "{self.name}": lock={self.lock!r} on a region that is "auto" in this kernel: mode= '
                        'is not written and the kernel\'s mode is "auto", so the compiler orders this code and the '
                        'lock has nothing to keep. fix: write mode="manual" on the region, or leave lock= out.',
                        _user_places(),
                    )
                ],
                RegionError,
            )
        if self.declared_compiler == "check" and self.mode == "auto":
            from ..compiler.region_report import RegionWarning

            # A check region is written mode="manual": only a switch does this.
            source = switched.partition(" (")[0]
            text = (
                f'{switched}: region "{self.name}" is compiled as "auto" for this compile: the checks of its '
                "level are off and its instructions are not kept as written (order and encodings are the "
                "compiler's); placements and the register plan still apply. fix: run the checks of the region on a "
                f"build without {source}."
            )
            # The variable is a setting of the build, so a build with warnings as errors still runs the trial;
            # the hint is written in the code, so it is a warning.
            if source == _VARIABLE:
                print(text, file=sys.stderr)
            else:
                warnings.warn(RegionWarning(text), stacklevel=2)
        self.id = len(table) + len(opened) + 1
        symbol = ir.StringAttr(self._func.attributes["sym_name"]).value
        noted = _switched_regions()
        if self.id == 1:
            for table in (noted, _dropped_hints()):
                for key in [key for key in table if key[0] == symbol]:  # a new trace of the kernel
                    del table[key]
        if switched:
            noted[(symbol, self.id)] = switched
        self._file = _user_file()
        self._line = _user_line()
        self._block = ir.InsertionPoint.current.block
        self._begin = self._kept = None
        # reg.anchor in a check region: (the value it was given, the anchor's last op, where it is written).
        self._anchored = []
        if self.compiler == COMPILER_NONE:
            # No markers: the region becomes one op when it ends. Until then it is this list.
            self._written = _user_position()
            self._items = []  # (label, place) or ((opcode, operand, ...), place), in the order written
            self._labels = set()
            self._bound = []  # (register, value, place), in the order written
            self._read = []  # (register, place), in the order written; not empty: the op is made
            self._exits = {}  # place name: [place of each branch that names it], in the order of first use
            self._traced = len(self._block.operations)
            stack.append(self)
            return self

        from . import rocdl  # the markers are target ops; keep this module importable without them

        # The only way the level reaches LLVM, which calls a manual region with compiler="check" "exact".
        flags = FLAG_MANUAL if self.mode == "manual" else 0
        if self.compiler == "check":
            flags |= FLAG_EXACT
            # hazards="fix" is the compiler adding the waits and nops it needs; the other two are it adding none.
            if self.hazards != "fix" and _target_arch().startswith(_REPORT_ARCHS):
                flags |= FLAG_REPORT
        if self.hoist:
            flags |= FLAG_HOIST
        self._begin = rocdl.fly_region_begin(self.id, flags)
        if self.compiler == "check":
            # What is written in a check region is what is emitted: its machine-instruction
            # ops are not shrunk, folded, commuted or merged.
            from .rocdl.mir import kept_as_written

            self._kept = kept_as_written()
            self._kept.__enter__()
        stack.append(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        _open_regions().remove(self)
        if self._kept is not None:
            self._kept.__exit__(None, None, None)
        if exc_type is not None:
            return False
        block = ir.InsertionPoint.current.block
        if block != self._block:
            raise ValueError(
                f'region "{self.name}" ends in another block than it begins in: a region begins and ends at the '
                "same level of the code, around the branches and loops it holds. fix: write each branch or loop "
                "wholly inside the with block or wholly outside it"
            )
        if self.compiler == "check":
            inside = False
            for op in block.operations:
                if op.operation == self._begin.operation:
                    inside = True
                elif inside and len(op.operation.regions):
                    raise ValueError(
                        f'region "{self.name}" is compiler="check" and must be straight-line code without a '
                        f"dynamic loop or branch: {op.operation.name} is inside it. fix: end the region in front of "
                        'the loop or branch, or write compiler="assist" on it, which may hold them'
                    )
                elif inside and op.operation.name == "llvm.inline_asm":
                    # The op of a raw builder has no source line of its own: the message quotes its text.
                    asm = op.operation.attributes["asm_string"].value
                    quoted = json.dumps(asm if len(asm) <= 60 else asm[:60] + "...")
                    raise ValueError(
                        f'region "{self.name}" is compiler="check" and holds no inline asm: the compiler does not '
                        "look into its text, so its instructions, registers and waits would not be checked "
                        f"({quoted}). Write each instruction as fx.rocdl.mir(..., out=...), or write the inline asm "
                        "in front of or behind the region"
                    )
            ops = list(block.operations)
            first = next(i for i, op in enumerate(ops) if op.operation == self._begin.operation) + 1
            # The values come back as DSL values, whose == is traced arithmetic: compare the IR values.
            same = ir.Value.__eq__
            for value, last, (_file, line, _col) in self._anchored:
                behind = next(i for i, op in enumerate(ops) if op.operation == last) + 1
                # An instruction written here without out=; a placed one is read through fly.register_value.
                made = next((op for op in ops[first:behind] if any(same(r, value) for r in op.operation.results)), None)
                if made is not None and made.operation.name.startswith("rocdl.fly.mir"):
                    raise ValueError(
                        f'region "{self.name}" is compiler="check": the value anchored at line {line} is made in the '
                        "region and has no register: an anchor is not a placement. Write out= on the instruction "
                        "that makes it"
                    )
                if any(same(operand, value) for op in ops[behind:] for operand in op.operation.operands):
                    raise ValueError(
                        f'region "{self.name}" is compiler="check": the value anchored at line {line} is read again '
                        "without the anchor, which costs a copy nobody wrote. Read the anchored value from there on, "
                        "or anchor in front of the region"
                    )

        from . import rocdl

        entry = {
            "id": self.id,
            "name": self.name,
            "base": self.base_name,
            "mode": self.mode,
            "compiler": self.compiler,
            "hazards": self.hazards,
            "lock": self.lock,
            "file": self._file,
            "line": self._line,
        }
        if self.hoist:
            entry["hoist"] = True  # left out otherwise: the table of a region that does not ask is unchanged
        if self.compiler == COMPILER_NONE:
            # The first read made the op: nothing but reads stands behind it.
            if self._read:
                self._nothing_else(last=True)
            else:
                self._emit_none()
            entry["raw"] = self._where()
        else:
            rocdl.fly_region_end(self.id)
        table = kernel_regions(self._func)
        config = _kernel_config() if self.lock else None
        if config:
            entry["config"] = list(config)
        table.append(entry)
        self._func.attributes[REGIONS_ATTR] = ir.StringAttr.get(json.dumps(table, sort_keys=True))
        if self.compiler == COMPILER_NONE and self._exits:
            # The region ends its block; the code behind it goes on in a new one, which a place behind it takes.
            state = _kernel_places(self._func)
            names = list(self._exits)
            last = self._items[-1][0]
            end = None
            if not isinstance(last, str) and last[0] == "S_BRANCH":
                # A region whose last entry is S_BRANCH ends where it goes: an exit's place, for a label of its body
                # exit 0's. With a label behind the branch the region reaches its end.
                operand = last[1] if len(last) > 1 else None
                end = names[int(operand[5:])] if isinstance(operand, str) and operand.startswith("@exit") else names[0]
            state.regions[self.id] = (names, end)
            state.fresh = self._block.create_after()
            state.begin(state.fresh)
        return False

    # -- a compiler="none" region: machine instructions on registers ------

    def _none(self, what: str) -> None:
        """``what`` is written in the ``with`` block of a ``compiler="none"`` region: anywhere else it is an error."""
        if self.declared_compiler != COMPILER_NONE:
            raise ValueError(
                f'{what} is for a none region: fx.region("{self.base_name}", mode="manual", '
                f'compiler="{COMPILER_NONE}"). Region "{self.base_name}" is compiler="{self.declared_compiler}"'
            )
        if none_region() is not self:
            raise ValueError(
                f'{what} is written inside the with block of region "{self.base_name}". fix: move the call into '
                "that with block, or call it on the region it is for"
            )

    def _order(self, what: str, bind: bool = False) -> None:
        """The order of what a ``compiler="none"`` region holds, in one place: binds, instructions and labels, reads."""
        if self._read:
            raise ValueError(
                f'{what} stands behind r.read("{self._read[0][0]}", ...) of region "{self.name}": the reads are the '
                "last thing in such a region. Write it in front of the first r.read"
            )
        if bind and self._items:
            raise ValueError(
                f'{what} stands behind an instruction or a label of region "{self.name}": the values are bound '
                "first. Write it in front of the first instruction and label"
            )

    def label(self, name: str) -> None:
        """Put the label ``name`` in front of the next instruction of a ``compiler="none"`` region.

        A branch of the region names it as its operand, in front of the label
        or behind it. A label is not an instruction and emits nothing.
        """
        self._none("label")
        self._order("label")
        if not isinstance(name, str) or not _LABEL.match(name):
            raise _refused(name, str)(f"label: a label is a name that matches {_LABEL.pattern}, got {name!r}")
        if name in self._labels:
            raise ValueError(
                f'label: {name!r} is defined twice in region "{self.name}". fix: give each label of the region '
                "a name of its own"
            )
        self._nothing_else()
        self._labels.add(name)
        self._items.append((name, _user_position()))

    def _instruction(self, opcode: str, operands: tuple) -> None:
        """One more instruction of a ``compiler="none"`` region, as ``fx.rocdl.mir`` checked it."""
        self._none(f"mir: {opcode}")
        self._order(f"mir: {opcode}")
        self._nothing_else()
        place = _user_position()
        # An exit is the operand "@exit<k>", k its number: the order of first use.
        for operand in operands:
            if isinstance(operand, _Exit):
                if operand.region is not self:
                    raise ValueError(
                        f'mir: {opcode}: this exit to "{operand}" is an exit of region "{operand.region.name}": write '
                        f'the exit with the region it leaves, region "{self.name}"'
                    )
                self._exits.setdefault(str(operand), []).append(place)
        exits = list(self._exits)
        operands = [f"@exit{exits.index(o)}" if isinstance(o, _Exit) else o for o in operands]
        self._items.append(((opcode, *operands), place))

    def exit(self, name: str) -> str:
        """The operand of a branch of a ``compiler="none"`` region that leaves the region to the place ``name``.

        Written as an operand of ``fx.rocdl.mir`` in the region, where a label
        may stand; the place (``fx.place``) is written in front of the region
        or behind it. The exits of a region are numbered in the order of their
        first use. A region with an exit is a statement at the top level of
        the kernel, and its values leave it at its places, not with ``r.read``.

        Experimental, as ``fx.place``.
        """
        self._none("exit")
        if not isinstance(name, str) or not _LABEL.match(name):
            raise _refused(name, str)(
                f"exit: an exit names a place, a name that matches {_LABEL.pattern}, got {name!r}"
            )
        if self._block.owner.operation.name != "gpu.func":
            raise ValueError(
                f'r.exit("{name}"): region "{self.name}" stands under an if or in a loop: a region with an exit is a '
                "statement at the top level of the kernel. fix: write the region at the top level of the kernel, "
                "not under an if or in a loop"
            )
        made = _Exit(name)
        made.region = self
        return made

    def bind(self, register: str, value) -> None:
        """Put ``value`` into ``register`` when a ``compiler="none"`` region starts.

        ``register`` is a vector, scalar or accumulation register or range
        (``"v100"``, ``"s[80:81]"``, ``"a60"``). ``value`` is a value whose
        bits are the bits of the register, 32 per register, or a Python
        ``int``, the constant of one register or of a pair. A value per lane
        does not go into a scalar register. The binds stand in front of the
        first instruction and label, and a register is bound once; a register
        the region reads before it writes it has a value bound to it. SCC, VCC
        and M0 cannot be bound.
        """
        self._none("bind")
        _value_register("bind", self.name, register)
        call = f'r.bind("{register}", ...)'
        self._order(call, bind=True)
        if any(register == bound for bound, _value, _place in self._bound):
            raise ValueError(
                f'{call}: {register} is bound twice in region "{self.name}": a register is bound once. '
                "fix: drop one of the two binds, or bind the second value to another register"
            )
        self._nothing_else()
        self._bound.append((register, _bound_value(call, self.name, register, value), _user_position()))
        # The constant of a Python int is the region's own.
        self._traced = len(self._block.operations)

    def read(self, register: str, type):
        """The value a ``compiler="none"`` region leaves in ``register``, as a value of ``type``.

        ``register`` is spelled as for :meth:`bind`; ``type`` is what
        ``type=`` of ``fx.rocdl.mir`` takes for one result, of the size of the
        register. The compiler takes the read of a vector or accumulation
        register as a value per lane and the read of a scalar register as one
        value for the wave. The reads are the last thing
        in the region: the first one ends its body. A register is read once,
        and the region writes it on every path to its end, or binds it.
        """
        from .rocdl.mir import _ods  # the op is a target op; keep this module importable without it

        self._none("read")
        _value_register("read", self.name, register)
        call = f'r.read("{register}", ...)'
        if self._exits:
            raise ValueError(
                f'{call}: region "{self.name}" has an exit, and the values of such a region leave it at its places: '
                f'read the register at the place: p.read("{register}", ...)'
            )
        if any(register == read for read, _place in self._read):
            raise ValueError(
                f'{call}: {register} is read twice in region "{self.name}": a register is read once: use the value '
                "of the first r.read"
            )
        ir_type, dsl_type = _read_type(call, self.name, type)
        file, line, col = place = _user_position()
        if self._read:
            self._nothing_else()
        else:
            self._emit_none(read=True)
        value = _ods("fly_mir_raw_region_read")(
            ir_type, self.id, register, loc=file_location(file, line, col) if file else None
        )
        self._read.append((register, place))
        self._traced = len(self._block.operations)
        return value if dsl_type is None else dsl_type(value)

    def _nothing_else(self, last: bool = False) -> None:
        """Nothing but instructions, labels, binds and reads is written in the region: any other statement is an op.

        Checked by the next thing the region sees. The op of a raw builder
        (``fx.rocdl.s_nop``, ``llvm.inline_asm``) has no line of its own, its
        place is the kernel's: it is named by the lines of what is written
        behind it, innermost first as the places of an op are (what is written
        behind it may be in a helper). ``last``: the region ends, and nothing is.
        """
        other = list(self._block.operations)[self._traced :]
        if not other:
            return
        kernel, here = _op_places(self._func)[:1], _user_places()
        findings = []
        for ops, places in _statements(other, lambda ops: ops):
            bare = not last and places[:1] == kernel
            several = bare and len(ops) > 1
            statement = "this statement is"
            if bare:
                statement = f"the statement{'s' if several else ''} in front of this line {'are' if several else 'is'}"
            findings.append(
                (
                    f'region "{self.name}" is compiler="{COMPILER_NONE}" and holds machine instructions '
                    f"(fx.rocdl.mir), labels, r.bind and r.read only: {statement} none of them "
                    f"({_op_names(ops)}). Write {'them' if several else 'it'} as machine instructions, or in front "
                    "of or behind the region",
                    here if bare else places,
                )
            )
        raise _source_error(findings)

    def _emit_none(self, read: bool = False) -> None:
        """Make the region the one op it is; ``read`` says that a read follows.

        Checked here, where every label of the region is known: a string
        operand is a register or one of the labels, and nothing but
        instructions, labels and binds was written in the region. A region
        with a value or a promise is the op of a region inside other code;
        any other is ``rocdl.fly.mir.raw``, and :func:`none_kernel` decides,
        where the kernel is complete, whether it stays that.
        """
        from .rocdl.mir import _ods  # the op is a target op; keep this module importable without it

        self._nothing_else(last=not read)
        findings = []
        exits = {f"@exit{number}" for number in range(len(self._exits))}
        for item, place in self._items:
            if isinstance(item, str):
                continue
            for number, operand in enumerate(item[1:], 1):
                if isinstance(operand, str) and not is_register(operand) and operand not in self._labels | exits:
                    labels = ", ".join(sorted(self._labels)) or "none"
                    findings.append(
                        (
                            f"mir: operand {number} of {item[0]} is {operand!r}, which is neither a register nor a "
                            f'label of region "{self.name}" (its labels: {labels}). Define the label in the region: '
                            f'r.label("{operand}")',
                            [place],
                        )
                    )
        if findings:
            raise _source_error(findings)

        i64 = ir.IntegerType.get_signless(64)

        def field(operand):
            if isinstance(operand, str):
                return ir.StringAttr.get(operand)
            # An immediate is its 64-bit pattern, which the op holds as a signed number.
            return ir.IntegerAttr.get(i64, operand - (1 << 64) if operand >= (1 << 63) else operand)

        body = [
            ir.StringAttr.get(item) if isinstance(item, str) else ir.ArrayAttr.get([field(f) for f in item])
            for item, _place in self._items
        ]
        file, line, col = self._written
        loc = file_location(file, line, col) if file else None
        if read or self._bound or self.preserves:
            bound = [(register, value) for register, value, _place in self._bound]
            _raw_region_op(self.id, ir.ArrayAttr.get(body), bound, self.preserves, loc)
        else:
            _ods("fly_mir_raw")(self.id, ir.ArrayAttr.get(body), loc=loc)
        self._traced = len(self._block.operations)

    def _where(self) -> dict:
        """Where the region, each entry of its body, each bind and each read are written (``raw`` of its table entry)."""
        file, line, _col = self._written
        bound = [(register, place) for register, _value, place in self._bound]
        places = [place for _entry, place in self._items + bound + self._read]
        files = sorted({place[0] for place in places} | {file})

        def at(place):
            return [files.index(place[0]), place[1]]

        raw = {
            "files": files,
            "items": [at(place) for _item, place in self._items],
            "labels": [number for number, (item, _place) in enumerate(self._items) if isinstance(item, str)],
            "region": [files.index(file), line],
        }
        for key, registers in (("bound", bound), ("read", self._read)):
            if registers:
                raw[key] = [{"reg": register, "line": at(place)} for register, place in registers]
        if self.preserves:
            raw["preserves"] = list(self.preserves)
        if self._exits:
            raw["exits"] = [{"place": name, "branches": [at(p) for p in where]} for name, where in self._exits.items()]
        return raw


class _Exit(str):
    """What ``r.exit(name)`` gives: an operand that names the place ``name``; ``region`` is the region ``r``."""


class _Places:
    """The places of the kernel being traced, and what its blocks need where the kernel is complete."""

    def __init__(self, func):
        self.func = func
        self.entered = []  # the insertion points of the blocks begun here, the current one last
        self.places = {}  # name: place, in the order written
        self.fresh = None  # the block begun behind the last region with an exit
        self.regions = {}  # id of a region with an exit: (the places of its exits by number, the place its end is)

    def begin(self, block) -> None:
        point = ir.InsertionPoint(block)
        point.__enter__()
        self.entered.append(point)


def _kernel_places(func) -> _Places:
    if getattr(_active, "places", None) is None:
        _active.places = _Places(func)
    return _active.places


class place:
    """``fx.place(name)``: a block of the kernel begins here; exits of ``compiler="none"`` regions go to it.

    A statement at the top level of the kernel, outside every region. The code
    in front of it falls into it, and a ``compiler="none"`` region that stands
    directly in front of it ends in it. ``name`` is spelled as a label and is
    used once in a kernel. :meth:`read` gives the value a register holds when
    the code arrives.

    Experimental: ``fx.place``, ``place.read`` and ``r.exit`` are the form in
    which ``tools/asm2raw.py --split`` writes a kernel whose regions branch to
    one another.
    """

    def __init__(self, name: str):
        if not isinstance(name, str) or not _LABEL.match(name):
            raise _refused(name, str)(
                f"fx.place: a place is named as a label, a name that matches {_LABEL.pattern}, got {name!r}"
            )
        stack = _open_regions()
        if stack:
            raise ValueError(
                f'fx.place("{name}") is a statement at the top level of the kernel: it stands inside the region '
                f'"{stack[-1].name}". fix: end the region in front of it'
            )
        func = _enclosing_kernel()
        block = ir.InsertionPoint.current.block
        if block.owner.operation.name != "gpu.func":
            raise ValueError(
                f'fx.place("{name}") is a statement at the top level of the kernel: it stands under an if or in a '
                "loop. fix: write it at the top level of the kernel"
            )
        state = _kernel_places(func)
        if name in state.places:
            raise ValueError(
                f'fx.place("{name}"): the kernel has a place "{name}" already: a place name is used once in a kernel. '
                "fix: give the second place another name"
            )
        self.name = name
        self._position = _user_position()
        self._reads = []  # (register, place, op), in the order written
        if state.fresh is not None and block == state.fresh and not len(block.operations):
            self._block, state.fresh = block, None
        else:
            self._block = block.create_after()
            ops = list(block.operations)
            # A none region that ends the block ends in the place; any other code falls into it.
            if not ops or ops[-1].operation.name not in (RAW_OP, _RAW_REGION_OP):
                cf.br([], self._block)
            state.begin(self._block)
        state.places[name] = self

    def read(self, register: str, type):
        """The value ``register`` holds when the code arrives at the place, as a value of ``type``.

        ``register`` and ``type`` are those of ``r.read``. The reads are the
        first statements at the place, and a register is read once at a place.

        Experimental, as ``fx.place``.
        """
        from .rocdl.mir import _ods  # the op is a target op; keep this module importable without it

        _value_register("read", self.name, register, "place")
        call = f'read("{register}", ...)'
        if any(register == read for read, _place, _op in self._reads):
            raise ValueError(
                f'{call}: {register} is read twice at place "{self.name}": a register is read once at a place: use '
                "the value of the first read"
            )
        if ir.InsertionPoint.current.block != self._block or len(self._block.operations) != len(self._reads):
            raise ValueError(
                f'{call} of place "{self.name}" stands behind another statement: the reads are the first statements '
                f'at the place. Write it directly behind fx.place("{self.name}")'
            )
        ir_type, dsl_type = _read_type(call, self.name, type, "place")
        file, line, col = position = _user_position()
        value = _ods("fly_mir_raw_region_read")(
            ir_type, 0, register, loc=file_location(file, line, col) if file else None
        )
        self._reads.append((register, position, value.owner))
        return value if dsl_type is None else dsl_type(value)


def _m0_states(func) -> list:
    """The ``fly.atom.set_value`` ops of the field ``m0`` in ``func``: one per ``fx.copy(..., m0=)``."""
    states = []

    def visit(op):
        if op.name == "fly.atom.set_value" and ir.StringAttr(op.attributes["field"]).value == "m0":
            states.append(op)
        return ir.WalkResult.ADVANCE

    func.walk(visit, ir.WalkOrder.PRE_ORDER)
    return states


def complete_places() -> None:
    """Complete the blocks of the kernel just traced, if it has a place or an exit.

    A ``compiler="none"`` region that ends a block other than the last is
    ``rocdl.fly.mir.raw.region.br``: its exits go to their places and its end
    to the next block, or, if it ends in ``S_BRANCH``, to the place that
    branch goes to (exit 0's for a label of its body), and then the block
    behind it holds nothing but the return. A read at a place gets the number
    of the first region that reaches the place. The places are recorded on the
    ``gpu.func`` (:func:`kernel_places`).
    """
    states = _m0_states(_enclosing_kernel())
    if states or getattr(_active, "m0_writes", None):
        from .rocdl.m0 import check_writes

        check_writes(states)
    state = getattr(_active, "places", None)
    if state is None:
        return
    from ..compiler.region_report import RegionError
    from .rocdl.mir import _ods  # the op is a target op; keep this module importable without it

    func = state.func
    entries = {entry["id"]: entry for entry in kernel_regions(func)}
    known = ", ".join(sorted(state.places)) or "none"
    findings = []
    for number in state.regions:
        entry = entries[number]
        for exit_ in entry["raw"]["exits"]:
            if exit_["place"] not in state.places:
                findings += [
                    (
                        f'region "{entry["name"]}" branches to the place "{exit_["place"]}", and the kernel has no such '
                        f'place (its places: {known}). Write fx.place("{exit_["place"]}") where the branch goes',
                        [(entry["raw"]["files"][file], line, 0)],
                    )
                    for file, line in exit_["branches"]
                ]
    if findings:
        raise _source_error(findings)

    blocks = list(func.regions[0].blocks)
    begins = [next((p for p in state.places.values() if p._block == block), None) for block in blocks]
    reached = [set() for _block in blocks]
    for n, block in enumerate(blocks[:-1]):
        op = list(block.operations)[-1]
        if op.operation.name not in (RAW_OP, _RAW_REGION_OP):
            continue
        number = ir.IntegerAttr(op.attributes["id"]).value
        names, end = state.regions.get(number, ([], None))
        exits = [state.places[name]._block for name in names]
        target = blocks[n + 1] if end is None else state.places[end]._block
        stray = [o for o in blocks[n + 1].operations if o.operation.name != _RETURN_OP]
        if end is not None and begins[n + 1] is None and stray:
            findings.append(
                (
                    f'this statement is never reached: region "{entries[number]["name"]}" ends in S_BRANCH and never '
                    "reaches its end, and no place begins behind it. Write the statement at a place (fx.place), or in "
                    "front of the region",
                    _op_places(stray[0]),
                )
            )
        for successor in [target, *exits]:
            reached[blocks.index(successor)].add(number)
        keywords = {key: op.attributes[key] for key in ("regs", "preserves") if key in op.attributes}
        with ir.InsertionPoint(op):
            _ods("fly_mir_raw_region_br")(
                op.attributes["id"],
                op.attributes["body"],
                list(op.operands),
                target,
                exits,
                loc=op.location,
                **keywords,
            )
        op.operation.erase()
    if findings:
        raise _source_error(findings)

    for n, begun in enumerate(begins):
        if begun is None or not begun._reads:
            continue
        register, position, _op = begun._reads[0]
        call = f'read("{register}", ...) of place "{begun.name}"'
        front = list(blocks[n - 1].operations)
        if front[-1].operation.name == "cf.br":
            findings.append(
                (
                    f"{call}: compiled code falls into the place, and it leaves no value in a register: the code that "
                    f'arrives at a place with reads is the end or an exit of a compiler="{COMPILER_NONE}" region. End '
                    "the code in front of the place with such a region",
                    [position],
                )
            )
            if len(front) > 1:
                findings.append((f'this statement falls into place "{begun.name}"', _op_places(front[-2])))
        elif not reached[n]:
            findings.append(
                (
                    f"{call}: no region reaches the place: the code that arrives at a place with reads is the end or "
                    f'an exit of a compiler="{COMPILER_NONE}" region. Branch to it: r.exit("{begun.name}")',
                    [position],
                )
            )
    if findings:
        raise _source_error(findings, RegionError)

    i32 = ir.IntegerType.get_signless(32)
    places = list(state.places.values())
    files = sorted({p._position[0] for p in places} | {read[1][0] for p in places for read in p._reads})

    def at(position):
        return [files.index(position[0]), position[1]]

    recorded = []
    for begun in places:
        edges = sorted(reached[blocks.index(begun._block)])
        for _register, _position, op in begun._reads:
            op.attributes["id"] = ir.IntegerAttr.get(i32, edges[0])
        reads = [{"reg": register, "line": at(position)} for register, position, _op in begun._reads]
        recorded.append({"name": begun.name, "line": at(begun._position), "reads": reads, "reached": edges})
    func.attributes[PLACES_ATTR] = ir.StringAttr.get(json.dumps({"files": files, "places": recorded}, sort_keys=True))


def leave_places() -> None:
    """The trace of the kernel is over: leave the blocks that it began for its places, behind its return."""
    _active.m0_writes = None  # fx.rocdl.write_m0 calls of the kernel
    state = getattr(_active, "places", None)
    _active.places = None
    for point in reversed(state.entered if state is not None else []):
        point.__exit__(None, None, None)
