# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Control AMDGPU instruction selection and scheduling in kernels.

Choose the target architecture module for instructions. Pass ``force=True``
to select one instruction's machine implementation. Import ``ScheduleRegion``
and ``ScheduleMode`` from this package to schedule a group of calls.

See ``docs/experimental/inst/quickstart.md`` for a tiled GEMM example.
"""

from . import cdna3 as cdna3
from . import cdna4 as cdna4
from ._operands import Literal as Literal
from ._sched import ScheduleMode as ScheduleMode
from ._sched import ScheduleRegion as ScheduleRegion

for _arch, _mod in (("gfx942", cdna3), ("gfx950", cdna4)):
    for _inst in _mod._instructions.values():
        _arches = _inst.arches or ()
        if _arch not in _arches:
            _inst.arches = (*_arches, _arch)
del _arch, _mod, _inst, _arches

__all__ = [
    "cdna3",
    "cdna4",
    "ScheduleMode",
    "ScheduleRegion",
    "Literal",
]
