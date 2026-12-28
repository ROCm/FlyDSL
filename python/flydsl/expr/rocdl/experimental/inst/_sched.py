# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Scheduling modes for experimental AMDGPU instructions.

Group mode uses AMDGPU scheduling barriers to constrain instruction classes.
An instruction of an exclusive class (``sched`` names it: MFMA, VMEM, DS, LDS DMA) is followed by
``sched_group_barrier(<its class>, 1, 0)``. A scheduling region forms one pipeline of these groups in barrier order; the
solver walks the instructions in their incoming order and gives each the earliest group with room that it matches,
which is its own barrier, so the instructions keep their written order through the pre-RA and post-RA schedulers.
SelectionDAG emits a block in source order on GCN, so the incoming order is the written one; the barriers, which have
side effects, also keep the memory optimizer from merging neighboring loads. A scheduling region that holds a group
barrier runs the IGroupLP mutation alone, without LLVM's load clustering.

An explicit VALU instruction (``sched`` is ``"valu"``) has no exclusive class: every VALU instruction of the region
would compete for its group. The explicit VALUs written between two ordered instructions form a span instead, walled in
by ``sched_barrier(salu)`` before the first and after the last. Only SALU crosses a wall, so the span's VALUs stay
between the ordered instructions around it, in any order among themselves. The closing wall is emitted after every
explicit VALU and the previous one erased, so it stands after the last. A wall has instructions on both sides, so it
keeps its place through both schedulers. The walls also stop the region's other VALU code, which the backend cannot
tell from explicit VALUs: it cannot enter or cross a span, and is free elsewhere. An instruction without a class
(``sched`` is None, scalar memory) gets nothing and is scheduled freely.

A scheduling region lies within one basic block, so run-time control flow splits the region into straight-line pieces,
each ordered on its own; the barriers of an instruction are emitted in the block the instruction is, and a span does not
reach into another block, so every piece has its own. The barriers count as memory accesses of unknown effect, so LLVM
does not move loads across them, out of a loop or into another piece. A group takes any instruction of its class, so
the region must not hold other instructions of the same classes (``fx.copy``, ``fx.gemm``, LDS loads); see
:class:`ScheduleRegion`.

``priority`` puts ``s_setprio`` at the region's edges. LLVM ends a scheduling region at ``s_setprio`` as at
``sched_barrier(0)`` (``SIInstrInfo::isSchedulingBoundary``), so the prioritized span is exactly the region. The
instruction takes only an immediate, so a run-time priority ``p`` is read from the first active lane and raises the
priority one scalar ``if`` at a time: ``s_setprio 0``, then ``if p >= k: s_setprio k`` for k = 1 .. max_priority. The
last ``s_setprio`` taken wins, so the chain also clamps ``p`` to 0 .. max_priority without a mask. The branches
have to be scalar, since ``s_setprio`` ignores EXEC: a lane-masked branch would issue it on both sides. ``>=`` tests in
one-sided ``if`` keep the control flow as written; ``==`` tests fold into a ``switch``, and the structurizer gives that
or an if-else flow blocks several times longer.
"""

import re
from contextvars import ContextVar

from ....._mlir import ir
from ....._mlir.dialects import _rocdl_ops_gen as _rocdl
from ....._mlir.dialects import scf
from .....utils import env
from ....meta import capture_user_location
from ....numeric import Int32
from ....typing import as_ir_value

# A region is its own scheduling region, so one group id serves every region.
_GROUP_ID = 0
_GROUP_BARRIER = "rocdl.sched.group.barrier"
_BARRIER = "rocdl.sched.barrier"

_MODES = ("auto", "group", "manual")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")

_open = ContextVar("open_schedule_region", default=None)


def _mask(names):
    return ir.Attribute.parse(f"#rocdl.sched_group_mask<{names}>")


def _resolve_mode(name, mode):
    """Use the trace snapshot, or the live setting for standalone IR construction."""
    from .....compiler.kernel_function import CompilationContext

    ctx = CompilationContext.get_current()
    spec = ctx.region_mode_spec if ctx is not None else env.region.mode
    if not spec:
        return mode
    overrides = {}
    for item in spec.split(","):
        key, _, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if (key != "*" and not _NAME.fullmatch(key)) or value not in _MODES or key in overrides:
            raise ValueError(f"Invalid or duplicate FLYDSL_REGION_MODE entry {item!r}, expected e.g. *=auto,hot=manual")
        overrides[key] = value
    return overrides.get(name, overrides.get("*", mode))


class ScheduleRegion:
    """Choose instruction scheduling for a block of kernel code.

    - ``auto`` (default) leaves scheduling to the compiler.
    - ``group`` orders instruction wrappers by class using scheduling barriers.
    - ``manual`` uses the LLVM region extension to request written order for
      memory, matrix and synchronization instructions within each basic block.
      Check an IR dump with ``tools/region_check.py`` to verify the result.

    An optional ``name`` selects a per-region override in ``FLYDSL_REGION_MODE``.
    A named override takes precedence over ``*`` and the source mode.
    Regions cannot nest. Explicit wave priority applies independently of the mode.
    In group mode, avoid other operations of the same classes (including
    ``fx.copy``, ``fx.gemm`` and LDS loads) as they can occupy a group's slot. ::

        with ScheduleRegion(mode="group"):
            x0 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off)
            x1 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off + 1024)
            c = cdna3.V_MFMA_F32_16X16X16_F16(a(x0), b(x0), c)  # issued before the third load
            h = cdna3.V_CVT_PKRTZ_F16_F32(p, q)  # between the MFMA and the third load
            x2 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off + 2048)

    ``priority`` (uniform ``i32``, 0 lowest to 3 highest) runs the block at that wave priority: the region opens with
    ``s_setprio priority`` and closes with ``s_setprio 0``, the priority kernel waves start at. A run-time value, such
    as one computed from the wave index, is taken from the wave's first active lane, clamped to 0 .. ``max_priority``,
    and selects the immediate by scalar branches before the region: one compare and branch per priority above 0, so a
    smaller ``max_priority`` tests fewer::

        wave = fx.Int32(fx.thread_idx.x) // 64
        with ScheduleRegion(priority=1 - wave % 2, max_priority=1):  # even waves at priority 1, odd waves at 0
            ...
    """

    def __init__(self, *, mode="auto", name=None, priority=None, max_priority=3):
        if name is not None and (not isinstance(name, str) or not _NAME.fullmatch(name)):
            raise ValueError(f"ScheduleRegion: invalid name {name!r}, expected {_NAME.pattern}")
        if mode not in _MODES:
            raise ValueError(f"ScheduleRegion: expected mode auto, group or manual, got {mode!r}")
        self.name = name
        self.mode = mode
        self.priority = priority
        self.max_priority = max_priority

    def __enter__(self):
        if _open.get() is not None:
            raise RuntimeError("ScheduleRegion: regions do not nest")
        region = _ActiveRegion(self, _resolve_mode(self.name, self.mode))
        region.token = _open.set(region)
        return self

    def __exit__(self, exc_type, exc, tb):
        region = _open.get()
        _open.reset(region.token)
        region.close(exc_type)


def _next_region_id():
    """Number marked regions within the current kernel, including calls through helpers."""
    if not hasattr(_rocdl, "fly_region_begin") or not hasattr(_rocdl, "fly_region_end"):
        raise RuntimeError("ScheduleRegion: manual mode requires the LLVM region extension")
    op = ir.InsertionPoint.current.block.owner.operation
    while op is not None and op.name != "gpu.func":
        op = op.parent
    if op is None:
        raise RuntimeError("ScheduleRegion: manual mode requires a GPU kernel")
    key = "fly.region_count"
    number = 1 + (op.attributes[key].value if key in op.attributes else 0)
    op.attributes[key] = ir.IntegerAttr.get(Int32.ir_type, number)
    return number


class _ActiveRegion:
    """Per-entry state, even when concurrent traces reuse a ScheduleRegion."""

    def __init__(self, config, mode):
        self.mode = mode
        self._region_id = _next_region_id() if mode == "manual" else None
        self.priority = config.priority
        self._block = ir.InsertionPoint.current.block
        if self.priority is not None:
            _set_priority(self.priority, config.max_priority)
        if mode == "auto":
            return
        self._entry = (
            _rocdl.fly_region_begin(self._region_id, 1, loc=capture_user_location())
            if self._region_id is not None
            else _rocdl.SchedBarrier(_mask("none"))
        )
        if mode == "manual" and config.name is not None:
            self._entry.operation.attributes["fly.region_name"] = ir.StringAttr.get(config.name)
        self._emitted = {_GROUP_BARRIER: 0, _BARRIER: 0}  # barriers the region has in the block
        self._span = None  # (block, closing wall or None) of the open span of explicit VALUs

    def close(self, exc_type):
        if ir.InsertionPoint.current.block != self._block:
            if exc_type is not None:
                return
            raise RuntimeError("ScheduleRegion: the block ends in another block than it started")
        end = None
        if self.mode == "manual":
            end = _rocdl.fly_region_end(self._region_id)
        elif self.mode == "group":
            end = _rocdl.SchedBarrier(_mask("none"))
        if self.priority is not None:
            _rocdl.s_setprio(0)
        if end is not None and exc_type is None:
            ops = [op.operation for op in self._block.operations]
            self._finish(ops[ops.index(self._entry.operation) + 1 : ops.index(end.operation)])

    def _finish(self, ops):
        found = dict.fromkeys(self._emitted, 0)
        for op in ops:
            _count(op, found)
        for name, n in found.items():
            if n != self._emitted[name]:
                raise RuntimeError(f"ScheduleRegion: '{name}' in the region; the region already orders it")

    def _wall(self):
        """``sched_barrier(salu)``: only SALU crosses it."""
        self._emitted[_BARRIER] += 1
        return _rocdl.SchedBarrier(_mask("salu"))


def _set_priority(priority, max_priority):
    """``s_setprio priority``; a run-time ``priority`` is taken from its first active lane, clamped to 0 .. max."""
    p = as_ir_value(Int32(priority), keep_static=True)
    if isinstance(p, int):
        _rocdl.s_setprio(p)
        return
    p = Int32(_rocdl.readfirstlane(p.type, p))
    _rocdl.s_setprio(0)
    for k in range(1, max_priority + 1):
        if_op = scf.IfOp(as_ir_value(p >= k))
        with ir.InsertionPoint(if_op.then_block):
            _rocdl.s_setprio(k)
            scf.YieldOp([])


def _count(op, found):
    """Add the barriers in ``op`` and the ops nested in it to ``found``; raise at an ``iglp_opt``."""
    if op.name == "rocdl.iglp.opt":
        raise RuntimeError("ScheduleRegion: 'rocdl.iglp.opt' in the region; the region already orders it")
    if op.name in found:
        found[op.name] += 1
    for region in op.regions:
        for block in region.blocks:
            for inner in block.operations:
                _count(inner.operation, found)


def check(instr):
    """Before ``instr`` is built in the open region (if any): an ordered instruction ends the span of explicit VALUs,
    and the first explicit VALU after it opens one with a wall."""
    region = _open.get()
    if region is None or region.mode != "group" or instr.sched is None:
        return
    if instr.sched != "valu":
        region._span = None
        return
    block = ir.InsertionPoint.current.block
    if region._span is None or region._span[0] != block:
        region._wall()
        region._span = (block, None)


def order(instr):
    """After ``instr`` is built in the open region (if any): a group barrier after an ordered instruction; after an
    explicit VALU, the wall that closes its span, in place of the previous one."""
    region = _open.get()
    if region is None or region.mode != "group" or instr.sched is None:
        return
    if instr.sched != "valu":
        _rocdl.SchedGroupBarrier(_mask(instr.sched), 1, _GROUP_ID)
        region._emitted[_GROUP_BARRIER] += 1
        return
    block, wall = region._span
    if wall is not None:
        wall.operation.erase()
        region._emitted[_BARRIER] -= 1
    region._span = (block, region._wall())
