# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Regions: a span of a kernel with its own mode.

A kernel has a default mode, the compile hint ``region_mode`` (``"auto"`` unless
set). ``with fx.region(name, mode=...)`` overrides it for the code written
inside the block; ``mode=`` is given by keyword::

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
    as a loop-invariant load: write it where it is to run. The compiler
    chooses the registers nobody placed and the encodings, and it adds the
    waits and nops the code needs; the region report lists them.

A region may hold dynamic branches (``if``) and loops, and other regions::

    with fx.region("hot", mode="manual"):
        fx.copy(...)
        if lane < n:                              # a branch on a device value
            fx.copy(...)
        for i in range(0, k):                     # a loop, with its control, is covered
            with fx.region("mma", mode="manual"):  # a region of its own
                ...

The region is then checked and reported as its **parts**: one per basic
block, named by its place in the structure written here (``0``, ``0.then.0``,
``1.loop.0``, ...). Inside a part the written order is the emitted order;
between parts the compiler lays out the blocks and writes the branch
instructions, and every part is emitted once. A loop is emitted in the shape it
is written. The control flow has to be made of ``if`` / ``else`` and loops with
one exit; anything else is a :class:`flydsl.RegionError` that says so.

An ``"auto"`` region inside ``"manual"`` code, a kernel or a region, is
rejected.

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
2. ``"*=auto"`` (or ``"auto"``): every region is ``"auto"``, also one written
   ``mode="manual"``, so one switch gives the compiler's build of a migrated
   kernel;
3. the mode written on the region;
4. the kernel default (``"manual"`` or ``"*=manual"`` sets it; else ``"auto"``).

A name in a switch that no region of the compile has is a ``ValueError`` for
the hint and a :class:`flydsl.RegionWarning` for the variable, which every
kernel of the process sees.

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
from typing import Literal

from .._mlir import ir
from ..utils import env
from .meta import _frame_position, _is_framework_file, _source_path_and_positions, capture_user_location

__all__ = ["region"]

MODES = ("auto", "manual")
FLAG_MANUAL = 1
#: The two switches, as a message names them.
_HINT, _VARIABLE = "the region_mode hint", "FLYDSL_REGION_MODE"
#: Attribute of a kernel's ``gpu.func``: its regions as a JSON list.
REGIONS_ATTR = "fly.regions"

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")


class _NotWritten:
    """Default of ``mode=``.

    ``None`` is not it, so every written value is seen.
    """

    def __repr__(self):
        return "not written"


_NOT_WRITTEN = _NotWritten()
_active = threading.local()


def _refused(value, *types) -> type:
    """The exception for an argument that is not one of its values: ``TypeError`` if it is none of ``types``."""
    return ValueError if isinstance(value, types) else TypeError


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
        if name == "*":
            raise ValueError(f'{source}: a kernel\'s mode must be "auto" or "manual", got {mode!r}')
        raise ValueError(f'{source}: the mode of region {name!r} must be "auto" or "manual", got {mode!r}')
    return modes


def resolve_modes(compile_hints: dict) -> dict:
    """The mode overrides in force: ``{"*": kernel default, region name: mode}``.

    The compile hint ``region_mode`` and ``FLYDSL_REGION_MODE`` have one grammar; the variable wins.
    """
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


def kernel_regions(func_op) -> list:
    """The regions recorded on a kernel's ``gpu.func``: dicts with id, name, base, mode, file, line.

    ``file`` and ``line`` are where the ``with`` statement of the region is
    written: a message names the place.
    """
    if REGIONS_ATTR not in func_op.attributes:
        return []
    return json.loads(ir.StringAttr(func_op.attributes[REGIONS_ATTR]).value)


def _user_places() -> list:
    """Where the statement being traced is written: ``[(file, line, column), ...]``, innermost first."""
    from ..compiler.diagnostics import location_chain

    return [(frame.filename, frame.line, frame.col) for frame in location_chain(capture_user_location())]


def _enclosing_kernel():
    op = ir.InsertionPoint.current.block.owner.operation
    while op is not None:
        if op.name == "gpu.func":
            return op
        op = op.parent
    raise ValueError("fx.region must be used inside a @flyc.kernel")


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


class region:
    """``with fx.region(name)``, or with ``mode="manual"``: see the module.

    The mode is given by keyword; not written it is the kernel's mode.
    ``None`` is not a mode: leave the argument out.

    The mode of the code being traced, and the block that drops scheduling
    hints in manual code, are reached from the class too:
    ``fx.region.current_mode()`` and ``with fx.region.drop_hints_in_manual():``.
    """

    # The same objects as the module's functions, so one spelling reaches them from ``fx``.
    current_mode = staticmethod(current_mode)
    drop_hints_in_manual = staticmethod(drop_hints_in_manual)

    def __init__(self, name: str, *, mode: Literal["auto", "manual"] = _NOT_WRITTEN):
        if not isinstance(name, str) or not _NAME.match(name):
            raise _refused(name, str)(f"region name must match {_NAME.pattern}, got {name!r}")
        if mode is None:
            raise TypeError(f'region "{name}": mode=None is not a mode: leave it out for the kernel\'s mode')
        if mode is _NOT_WRITTEN:
            mode = None  # what the checks and messages below call a mode that is not written
        if mode is not None and mode not in MODES:
            raise _refused(mode, str)(f"region mode must be one of {', '.join(MODES)}, got {mode!r}")
        self.base_name = name
        self.declared = mode

    def __enter__(self):
        from ..compiler.kernel_function import CompilationContext

        hints = CompilationContext.get_compile_hints()
        default = kernel_mode(hints)
        self.mode = region_mode(hints, self.base_name, self.declared)
        stack = _open_regions()
        outer = stack[-1] if stack else None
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
        self.id = len(table) + len(opened) + 1
        if self.id == 1:
            symbol = ir.StringAttr(self._func.attributes["sym_name"]).value
            dropped = _dropped_hints()
            for key in [key for key in dropped if key[0] == symbol]:  # a new trace of the kernel
                del dropped[key]
        self._file = _user_file()
        self._line = _user_line()
        self._block = ir.InsertionPoint.current.block

        from . import rocdl  # the markers are target ops; keep this module importable without them

        rocdl.fly_region_begin(self.id, FLAG_MANUAL if self.mode == "manual" else 0)
        stack.append(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        _open_regions().remove(self)
        if exc_type is not None:
            return False
        block = ir.InsertionPoint.current.block
        if block != self._block:
            raise ValueError(
                f'region "{self.name}" ends in another block than it begins in: a region begins and ends at the '
                "same level of the code, around the branches and loops it holds. fix: write each branch or loop "
                "wholly inside the with block or wholly outside it"
            )

        from . import rocdl

        entry = {
            "id": self.id,
            "name": self.name,
            "base": self.base_name,
            "mode": self.mode,
            "file": self._file,
            "line": self._line,
        }
        rocdl.fly_region_end(self.id)
        table = kernel_regions(self._func)
        table.append(entry)
        self._func.attributes[REGIONS_ATTR] = ir.StringAttr.get(json.dumps(table, sort_keys=True))
        return False
