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
    it, and the author did not write, becomes. ``"warn"`` (not written): the
    compiler does not add it, and a :class:`flydsl.RegionWarning` names the
    instruction it is for and what to write; the compile goes on, and its
    binary is the region as written, without the wait. ``"error"``: a
    :class:`flydsl.RegionError` with the same lines. ``"fix"``: the compiler
    adds it and the region report lists it as the compiler's, nothing else.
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
    the compiler would have added are listed in the region report. In this
    version such a region is the whole kernel::

        @flyc.kernel
        def count(a: fx.Int64, n: fx.Int32):       # declared with their types, never used
            with fx.region("count", mode="manual", compiler="none") as r:
                fx.rocdl.mir("S_MOV_B32", "s5", 0)
                r.label("loop")
                fx.rocdl.mir("S_ADD_U32", "s5", "s5", 1)
                fx.rocdl.mir("S_CMP_LT_U32", "s5", "s4")
                fx.rocdl.mir("S_CBRANCH_SCC1", "loop")
                fx.rocdl.mir("S_ENDPGM", 0)

    An instruction is ``fx.rocdl.mir`` with its name and every explicit
    operand: a register (``"v5"``, ``"s[0:1]"``, ``"vcc"``) or a label as a
    string, an immediate as an ``int``; no keyword. ``r.label(name)`` of the
    region object puts a label in front of the next instruction; a branch may
    name a label that is defined behind it. No value passes in or out: the
    kernel declares its arguments and does not use them, and a register the
    code reads before it writes it holds what the hardware loaded at launch.
    Any other statement in the kernel, in the region or outside it, is an
    error that names its line. ``lock=`` and ``hazards=`` are not for such a
    region, and no switch sets the mode of one. What the hardware loads and
    what the kernel descriptor declares are compile hints of the kernel
    (``launch_ids``, ``descriptor_vgprs``, ``descriptor_agprs``,
    ``descriptor_sgprs``).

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
environment variable wins over the hint, the hint over the kernel source. These
switches set the mode only, ``"auto"`` or ``"manual"``: a ``compiler="check"`` region set
to ``"auto"`` is an auto region, without the checks of its level, and set to
``"manual"`` it stays a check region. The first is a
:class:`flydsl.RegionWarning` for each such region. A name in a switch that no
region of the compile has is a ``ValueError`` for the hint and a
:class:`flydsl.RegionWarning` for the variable, which every kernel of the
process sees.
"""

import json
import re
import sys
import threading
import warnings
from typing import Literal, Optional, Union

from .._mlir import ir
from ..utils import env
from .meta import _frame_position, _is_framework_file, _source_path_and_positions, file_location

__all__ = ["region"]

MODES = ("auto", "manual")
#: What the compiler still does in a ``"manual"`` region: the values of ``compiler=``.
COMPILER_NONE = "none"  # the raw level; spelled here and in the annotation of ``region`` only
COMPILERS = ("assist", "check", COMPILER_NONE)
#: What a wait or nop the compiler needs in a ``compiler="check"`` region becomes: the values of ``hazards=``.
HAZARDS = ("warn", "error", "fix")
FLAG_MANUAL = 1
FLAG_EXACT = 2
#: With the two above: the compiler adds no wait and no nop in the region and reports the ones it needs.
FLAG_REPORT = 4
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
    """Default of ``mode=``, ``compiler=`` and ``hazards=``. ``None`` is not it, so every written value is seen."""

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
                f"{source}: {mode!r} is a compiler level, which is written in the source (compiler=); {_SWITCH_SETS}"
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
        text = f"{source}: no region is named {', '.join(map(repr, missing))}; {there}"
        if source == _HINT:
            raise ValueError(text)
        warnings.warn(RegionWarning(text), stacklevel=2)


def switched_to_auto(compile_hints: dict, base: str) -> str:
    """The switch, as a message names it, that sets the region written as ``base`` to ``"auto"``; empty if none does."""
    for source, named in reversed(_switches(compile_hints)):  # the variable wins over the hint
        if base in named:
            return source if named[base] == "auto" else ""
    return ""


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

    The entry of a ``compiler="none"`` region also has ``raw``, where each
    entry of its body is written: ``files``; ``items``, a ``[file index,
    line]`` per entry, labels included, in the order of the body; ``labels``,
    the numbers of the entries that are labels; and ``region``, the same pair
    for the ``with`` statement.
    """
    if REGIONS_ATTR not in func_op.attributes:
        return []
    return json.loads(ir.StringAttr(func_op.attributes[REGIONS_ATTR]).value)


def is_register(text) -> bool:
    """Whether ``text`` is the name of a register as a ``compiler="none"`` region spells one: ``"v5"``, ``"s[0:1]"``.

    The spelling only, and no stricter than the code generator's: whether the
    target has the register, and whether the instruction takes it, is checked
    when code is generated.
    """
    return isinstance(text, str) and _REGISTER.match(text) is not None


def _user_position() -> tuple:
    """``(file, line, column)`` of the statement being traced: the innermost frame that is not the library's."""
    frame = sys._getframe(1)
    while frame is not None and _is_framework_file(frame.f_code.co_filename):
        frame = frame.f_back
    return _frame_position(frame) if frame is not None else ("", 0, 0)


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


def none_kernel(func_op) -> Optional[dict]:
    """The table entry of the ``compiler="none"`` region that the kernel ``func_op`` is, or ``None`` if it has none.

    The one place that tells the two forms of the none level apart and refuses
    the second. Kernel level: the region is the whole kernel, its only region
    and, with the return, its only op; that is what LLVM takes. Region level, a
    none region inside compiled code, does not exist yet: every other region
    and every other statement of the kernel is an error here, where the kernel
    is complete, with the line it is written on.
    """
    table = kernel_regions(func_op)
    entry = next((entry for entry in table if entry["compiler"] == COMPILER_NONE), None)
    if entry is None:
        return None
    refusal = (
        f'region "{entry["name"]}" is compiler="none", and a none region inside compiled code is not supported yet: '
        "the region is the whole kernel"
    )

    def written(region):
        raw = region.get("raw") or entry["raw"]
        file, line = raw["region"]
        return [(raw["files"][file], line, 0)]

    findings = [
        (f'{refusal}. The kernel has another region, "{other["name"]}": write the kernel as one region', written(other))
        for other in table
        if other is not entry
    ]
    front, behind, seen = [], [], False
    for block in func_op.regions[0].blocks:
        for op in block.operations:
            name = op.operation.name
            if name == RAW_OP:
                seen = True
            # The markers of another region: that region is named above.
            elif name != _RETURN_OP and not name.startswith("rocdl.fly.region."):
                (behind if seen else front).append(op)

    def statement(side):
        def text(ops):
            uses = any(isinstance(operand.owner, ir.Block) for op in ops for operand in op.operands)
            return (
                f"{refusal}. This statement is {side} ({_op_names(ops)})"
                + ("; it uses a kernel argument, which such a kernel declares and never uses" if uses else "")
                + ": write it as machine instructions in the region, or leave it out"
            )

        return text

    findings += _statements(front, statement("in front of the region"))
    findings += _statements(behind, statement("behind the region"))
    if findings:
        from ..compiler.region_report import RegionError

        raise _source_error(findings, RegionError)
    return entry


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
    compiler="check"``; not written it is ``"warn"``. ``None`` is not a value
    of any of the three: leave the argument out.

    ``lock=True`` keeps the region in ``<kernel file>.regions.lock`` and compares
    it on every compile (``FLYDSL_REGION_LOCK=update`` rewrites the file): the
    instruction order, the waits and nops written in it, and the registers the
    author planned (``register_place``, ``register_value``, ``out=``; every
    register of a ``compiler="check"`` region). A register nobody planned is
    compared as a value, which instruction it feeds, not by its number, so an
    edit elsewhere that only renumbers registers does not fail the lock.
    ``lock="literal"`` compares every register as emitted. A change of the
    waits, nops and register copies the compiler adds, or of the waves per
    SIMD that the registers of the kernel allow, fails the lock too.
    A region written ``mode="auto"`` has no lock: what a lock records is what
    such a region leaves to the compiler.

    A ``compiler="none"`` region is written with ``fx.rocdl.mir`` on registers
    and with :meth:`label` of the region object (``with fx.region(...) as r``).
    It takes neither ``lock=`` nor ``hazards=``.
    """

    def __init__(
        self,
        name: str,
        *,
        mode: Literal["auto", "manual"] = _NOT_WRITTEN,
        compiler: Literal["assist", "check", "none"] = _NOT_WRITTEN,
        hazards: Literal["warn", "error", "fix"] = _NOT_WRITTEN,
        lock: Union[bool, Literal["literal"]] = False,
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
                f'region "{name}": compiler=None is not a level: leave it out for assist; the raw level is the '
                f'string "{COMPILER_NONE}"'
            )
        if hazards is None:
            raise TypeError(f'region "{name}": hazards=None is not a value: leave it out for warn')
        # Not written, the level is "assist"; every written one, that one too, is checked against the mode.
        if compiler is not _NOT_WRITTEN and compiler not in COMPILERS:
            raise _refused(compiler, str)(f"region compiler must be one of {', '.join(COMPILERS)}, got {compiler!r}")
        if compiler is not _NOT_WRITTEN and mode != "manual":
            raise ValueError(
                f'region "{name}": compiler= goes with a written mode="manual", got mode={mode!r}, '
                f"compiler={compiler!r}"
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
                "compiler decides everything"
            )
        # A bool or "literal", as the annotation says: 1 is neither, although 1 == True.
        if not isinstance(lock, (bool, str)) or lock not in (False, True, "literal"):
            raise _refused(lock, bool, str)(f'region lock must be False, True or "literal", got {lock!r}')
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
        self.base_name = name
        self.declared = mode
        self.declared_compiler = "assist" if compiler is _NOT_WRITTEN else compiler
        self.declared_hazards = "warn" if hazards is _NOT_WRITTEN else hazards
        self.lock = lock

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
            self.mode = resolve_modes(hints).get(self.base_name, self.declared or default)
        # A switch sets the mode only: a check region it makes "auto" is an auto region.
        self.compiler = self.declared_compiler if self.mode == "manual" else "assist"
        # Outside a check region there is nothing to choose: the compiler adds what it needs.
        self.hazards = self.declared_hazards if self.compiler == "check" else "fix"
        stack = _open_regions()
        outer = stack[-1] if stack else None
        if outer is not None and outer.compiler == "check":
            raise ValueError(
                f'region "{self.base_name}" is inside the compiler="check" region "{outer.name}": '
                "such a region is straight-line code and holds no other region"
            )
        if outer is not None and outer.compiler == COMPILER_NONE:
            raise ValueError(
                f'region "{self.base_name}" is inside the compiler="{COMPILER_NONE}" region "{outer.name}": '
                "such a region holds machine instructions (fx.rocdl.mir) and labels, and no other region"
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
        if self.declared_compiler == "check" and self.mode == "auto":
            from ..compiler.region_report import RegionWarning

            # Only a switch that names the region does this.
            source = switched_to_auto(hints, self.base_name)
            warnings.warn(
                RegionWarning(
                    f'{source}: region "{self.name}" is compiled as "auto" for this compile: the checks of its '
                    "level are off and its instructions are not kept as written (order and encodings are the "
                    "compiler's); placements, the register plan and a lock still apply"
                ),
                stacklevel=2,
            )
        self.id = len(table) + len(opened) + 1
        self._file = _user_file()
        self._block = ir.InsertionPoint.current.block
        self._begin = self._kept = None
        if self.compiler == COMPILER_NONE:
            # No markers: the region becomes one op when it ends. Until then it is this list.
            self._written = _user_position()
            self._items = []  # (label, place) or ((opcode, operand, ...), place), in the order written
            self._labels = set()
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
                "same level of the code, around the branches and loops it holds"
            )
        if self.compiler == "check":
            inside = False
            for op in block.operations:
                if op.operation == self._begin.operation:
                    inside = True
                elif inside and len(op.operation.regions):
                    raise ValueError(
                        f'region "{self.name}" is compiler="check" and must be straight-line code without a '
                        f"dynamic loop or branch: {op.operation.name} is inside it"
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
        }
        if self.compiler == COMPILER_NONE:
            entry["raw"] = self._emit_none(block)
        else:
            rocdl.fly_region_end(self.id)
        table = kernel_regions(self._func)
        config = _kernel_config() if self.lock else None
        if config:
            entry["config"] = list(config)
        table.append(entry)
        self._func.attributes[REGIONS_ATTR] = ir.StringAttr.get(json.dumps(table, sort_keys=True))
        return False

    # -- a compiler="none" region: machine instructions on registers ------

    def _none(self, what: str) -> None:
        """``what`` is written in the ``with`` block of a ``compiler="none"`` region: anywhere else it is an error."""
        if self.declared_compiler != COMPILER_NONE:
            raise ValueError(
                f'{what} is for a region written on registers: fx.region("{self.base_name}", mode="manual", '
                f'compiler="{COMPILER_NONE}"). Region "{self.base_name}" is compiler="{self.declared_compiler}"'
            )
        if none_region() is not self:
            raise ValueError(f'{what} is written inside the with block of region "{self.base_name}"')

    def label(self, name: str) -> None:
        """Put the label ``name`` in front of the next instruction of a ``compiler="none"`` region.

        A branch of the region names it as its operand, in front of the label
        or behind it. A label is not an instruction and emits nothing.
        """
        self._none("label")
        if not isinstance(name, str) or not _LABEL.match(name):
            raise _refused(name, str)(f"label: a label is a name that matches {_LABEL.pattern}, got {name!r}")
        if name in self._labels:
            raise ValueError(f'label: {name!r} is defined twice in region "{self.name}"')
        self._labels.add(name)
        self._items.append((name, _user_position()))

    def _instruction(self, opcode: str, operands: tuple) -> None:
        """One more instruction of a ``compiler="none"`` region, as ``fx.rocdl.mir`` checked it."""
        self._none(f"mir: {opcode}")
        self._items.append(((opcode, *operands), _user_position()))

    def _emit_none(self, block) -> dict:
        """Make the region the one op it is, and return where its body is written (``raw`` of its table entry).

        Checked here, where every label of the region is known: a string
        operand is a register or one of the labels, and nothing but
        instructions and labels was written in the region.
        """
        from .rocdl.mir import _ods  # the op is a target op; keep this module importable without it

        other = list(block.operations)[self._traced :]
        if other:
            raise _source_error(
                _statements(
                    other,
                    lambda ops: (
                        f'region "{self.name}" is compiler="{COMPILER_NONE}" and holds machine instructions '
                        f"(fx.rocdl.mir) and labels only: this statement is neither ({_op_names(ops)}). Write it "
                        "as machine instructions, or leave it out"
                    ),
                )
            )
        findings = []
        for item, place in self._items:
            if isinstance(item, str):
                continue
            for number, operand in enumerate(item[1:], 1):
                if isinstance(operand, str) and not is_register(operand) and operand not in self._labels:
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
        _ods("fly_mir_raw")(self.id, ir.ArrayAttr.get(body), loc=file_location(file, line, col) if file else None)
        files = sorted({place[0] for _item, place in self._items} | {file})
        return {
            "files": files,
            "items": [[files.index(place[0]), place[1]] for _item, place in self._items],
            "labels": [number for number, (item, _place) in enumerate(self._items) if isinstance(item, str)],
            "region": [files.index(file), line],
        }
