# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Regions: a span of a kernel with its own mode, ``"auto"`` or ``"manual"``.

``with fx.region(name, mode=...)`` overrides the kernel's mode for the code
written inside the block; ``mode=`` is given by keyword::

    for k in range(0, n, 2):
        with fx.region("mma", mode="manual"):
            fx.copy(...)   # emitted in the order written here
            fx.gemm(...)

The modes, nesting, the switches and the rules of manual-mode code:
``docs/experimental/region_modes.md``.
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
from .meta import _frame_position, _is_framework_file, capture_user_location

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


def _user_file() -> tuple:
    """File and line of the ``with`` statement being entered: messages name them beside the region's name."""
    frame = sys._getframe(2)
    while frame is not None and _is_framework_file(frame.f_code.co_filename):
        frame = frame.f_back
    return _frame_position(frame)[:2] if frame is not None else ("", 0)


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
        self.mode = _mode_from(_switches(hints), self.base_name, self.declared)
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
        self._file, self._line = _user_file()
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


def manual_code(call: str, fix: str) -> bool:
    """Refuse ``call`` outside manual code; return whether the code being traced is compiled ``"manual"``.

    Manual code is written so: a region with ``mode="manual"``, or a kernel with the compile hint
    ``region_mode="manual"`` outside its ``"auto"`` regions. Code written ``"manual"`` that a switch
    compiles ``"auto"`` passes and gives ``False``: the caller then leaves the order to the compiler.
    """
    from ..compiler.kernel_function import CompilationContext

    hints = CompilationContext.get_compile_hints()
    hint = _parse_modes(hints.get("region_mode"), _HINT)
    stack = _open_regions()
    mode = current_mode()
    written = (stack[-1].declared or hint.get(stack[-1].base_name) if stack else None) or hint.get("*")
    if "manual" not in (mode, written):
        raise ValueError(
            f'{call}: only in manual code, a mode="manual" region or a kernel compiled with region_mode="manual", '
            f"where the written order is kept. fix: {fix}"
        )
    return mode == "manual"


def check_m0_writes(func) -> None:
    """Check each ``fx.copy(..., m0=)`` of the kernel ``func`` just traced against its ``fx.rocdl.write_m0`` calls.

    Here and not at the copy: only when the trace is over are all the copies known that read a write.
    """
    writes = getattr(_active, "m0_writes", None)
    _active.m0_writes = None
    states = []

    def visit(op):
        if op.name == "fly.atom.set_value" and ir.StringAttr(op.attributes["field"]).value == "m0":
            states.append(op)
        return ir.WalkResult.ADVANCE

    func.operation.walk(visit, ir.WalkOrder.PRE_ORDER)
    if states or writes:
        from .rocdl.m0 import check_writes  # a target module; keep this one importable without it

        check_writes(states, writes or [])


def forget_m0_writes() -> None:
    """The trace of a kernel is over or failed: its ``fx.rocdl.write_m0`` calls are of no later kernel."""
    _active.m0_writes = None
