# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Select the named or instruction scheduler at construction, check nesting at entry."""

from typing import Literal, Optional, Union, overload

from ....numeric import Int32
from ....region import _open_regions, region
from . import _sched

_MIXED = "Named and instruction ScheduleRegion blocks cannot be nested. Use separate blocks."


class _NamedRegion(region):
    def __enter__(self):
        if _sched._open.get() is not None:
            raise RuntimeError(_MIXED)
        return super().__enter__()


class _InstructionEntry:
    """Return the original bound method so force=True sees the user's with statement."""

    def __get__(self, instance, owner):
        if instance is None:
            return self
        if _open_regions():
            raise RuntimeError(_MIXED)
        return _sched.ScheduleRegion.__enter__.__get__(instance, owner)

    def __call__(self, instance):
        # ExitStack looks up __enter__ on the type.
        return instance.__enter__()


class ScheduleRegion(_sched.ScheduleRegion):
    """Pass a name to select a region mode, or omit it for instruction scheduling.

    ScheduleRegion("hot", mode="manual") verifies order after code generation.
    ScheduleRegion("hot") inherits the kernel mode. Instruction scheduling accepts
    priority, max_priority and force. The two forms cannot nest inside each other.
    """

    current_mode = staticmethod(region.current_mode)
    drop_hints_in_manual = staticmethod(region.drop_hints_in_manual)
    __enter__ = _InstructionEntry()

    @overload
    def __new__(cls, name: str, *, mode: Literal["auto", "manual"] = ...) -> _NamedRegion: ...

    @overload
    def __new__(
        cls, priority: Optional[Union[int, Int32]] = None, max_priority: int = 3, force: bool = False
    ) -> "ScheduleRegion": ...

    def __new__(cls, *args, **kwargs):
        if "name" in kwargs or (args and isinstance(args[0], str)):
            return _NamedRegion(*args, **kwargs)
        return super().__new__(cls)
