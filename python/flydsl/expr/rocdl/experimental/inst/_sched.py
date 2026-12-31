# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``ScheduleRegion``: issue the ordered instruction wrappers called in a block in the order they are written, and keep
the explicit VALU wrappers between the ordered instructions they are written between.

Built on the AMDGPU backend's ``sched_barrier`` and ``sched_group_barrier`` (``AMDGPUIGroupLP.cpp``). The region is
opened and closed by ``sched_barrier(0)``, which ends the backend's scheduling region, so the region is scheduled on its
own.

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

With the region extension, ``force=True`` marks straight-line instruction order in a GPU kernel.
The optional diagnostic tool reads the markers from an IR dump. On builds without the extension,
``force`` replaces the groups and walls with a ``sched_barrier(0)`` between the statements of the block. While the block
is traced, the MLIR Python bindings set the location of every op they build to the Python call stack
(``ir.loc_tracebacks``; FlyDSL's own files are left out of it). On exit, each op belongs to the statement of the block
that its innermost frame in the block's lines executes, and a ``sched_barrier(0)`` goes before the first op of each
statement, in every block of the region. An op without such a frame, one built in C++, stays with the statement before
it.

``priority`` puts ``s_setprio`` at the region's edges. LLVM ends a scheduling region at ``s_setprio`` as at
``sched_barrier(0)`` (``SIInstrInfo::isSchedulingBoundary``), so the prioritized span is exactly the region. The
instruction takes only an immediate, so a run-time priority ``p`` is read from the first active lane and raises the
priority one scalar ``if`` at a time: ``s_setprio 0``, then ``if p >= k: s_setprio k`` for k = 1 .. max_priority. The
last ``s_setprio`` taken wins, so the chain also clamps ``p`` to 0 .. max_priority without a mask. The branches
have to be scalar, since ``s_setprio`` ignores EXEC: a lane-masked branch would issue it on both sides. ``>=`` tests in
one-sided ``if`` keep the control flow as written; ``==`` tests fold into a ``switch``, and the structurizer gives that
or an if-else flow blocks several times longer.
"""

import ast
import linecache
import sys
from contextlib import ExitStack
from contextvars import ContextVar
from threading import Lock

from ....._mlir import ir
from ....._mlir._mlir_libs._mlir import globals as _mlir_globals
from ....._mlir.dialects import _rocdl_ops_gen as _rocdl
from ....._mlir.dialects import scf
from ....meta import _FLYDSL_PKG_ROOT, capture_user_location
from ....numeric import Int32
from ....typing import as_ir_value

# A region is its own scheduling region, so one group id serves every region.
_GROUP_ID = 0
_GROUP_BARRIER = "rocdl.sched.group.barrier"
_BARRIER = "rocdl.sched.barrier"

_open = ContextVar("open_schedule_region", default=None)


# FlyRegionFlags in AMDGPUFlyRegion.h. Bit 0 marks a manual region.
_INSERT_FLAGS = {
    "all": 1 << 1,
    "s_nop": 1 << 2,
    "s_delay_alu": 1 << 3,
    "v_nop": 1 << 4,
    "s_wait_alu": 1 << 5,
    "s_waitcnt_depctr": 1 << 5,  # pre-GFX12 spelling of s_wait_alu
    "s_waitcnt": 1 << 6,
    "s_wait_loadcnt": 1 << 7,
    "s_wait_storecnt": 1 << 8,
    "s_wait_dscnt": 1 << 9,
    "s_wait_kmcnt": 1 << 10,
    "s_wait_loadcnt_dscnt": 1 << 11,
    "s_wait_storecnt_dscnt": 1 << 12,
    "s_wait_asynccnt": 1 << 13,
    "s_wait_tensorcnt": 1 << 14,
    "s_wait_xcnt": 1 << 15,
    "s_wait_expcnt": 1 << 16,
    "s_wait_samplecnt": 1 << 17,
    "s_wait_bvhcnt": 1 << 18,
    "s_wait_idle": 1 << 19,
    "s_waitcnt_vscnt": 1 << 20,
    "s_waitcnt_vmcnt": 1 << 21,
    "s_waitcnt_expcnt": 1 << 22,
    "s_waitcnt_lgkmcnt": 1 << 23,
}


def _insert_flags(value):
    if value is None:
        return 0
    names = (value,) if isinstance(value, str) else value
    if not isinstance(names, (tuple, list)) or not all(isinstance(n, str) for n in names):
        raise TypeError("ScheduleRegion: disable_insert expects an instruction name or a tuple/list of names")
    if not names or ("all" in names and len(names) != 1):
        raise ValueError("ScheduleRegion: disable_insert expects one or more instructions or 'all' alone")
    flags = 0
    for name in names:
        if name not in _INSERT_FLAGS:
            raise ValueError(f"ScheduleRegion: unknown disable_insert instruction {name!r}")
        flags |= _INSERT_FLAGS[name]
    return flags


def _mask(names):
    return ir.Attribute.parse(f"#rocdl.sched_group_mask<{names}>")


class ScheduleRegion:
    """Issue the ordered instructions called in the ``with`` block in the order they are written.

    Every instruction wrapper of an exclusive scheduling class (``V_MFMA_*``, ``BUFFER_LOAD_*``, ``DS_READ_*``, ...)
    called in the block appears in the final ISA in call order. The explicit VALU wrappers (``V_CVT_*``, ``V_DOT*``,
    ``V_MED3_*``, ...) called between two of them stay between them, in any order among themselves. The rest of the
    block (address arithmetic and other VALU code, register moves, scalar loads, the ``s_waitcnt`` the backend inserts)
    is scheduled freely, except that VALU code cannot enter or cross a stretch of explicit VALUs; all of it stays
    inside the region: nothing moves into or out of it. ::

        with ScheduleRegion():
            x0 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off)
            x1 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off + 1024)
            c = cdna3.V_MFMA_F32_16X16X16_F16(a(x0), b(x0), c)  # issued before the third load
            h = cdna3.V_CVT_PKRTZ_F16_F32(p, q)  # between the MFMA and the third load
            x2 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off + 2048)

    Run-time control flow (``if`` / ``for`` / ``while``) may appear in the block. It splits the block into
    straight-line pieces, one per basic block: the code before it, each branch or loop body, the code after it. The
    order holds within each piece, and the pieces run as the control flow says; in the ISA text they appear in the
    block layout LLVM chooses. A loop is unrolled or not as anywhere else: by LLVM's own choice, or as ``unroll=N`` /
    ``unroll_full=True`` / ``unroll=1`` asks. Every copy of an unrolled body keeps the order, so the body repeats.

    ``priority`` (uniform ``i32``, 0 lowest to 3 highest) runs the block at that wave priority: the region opens with
    ``s_setprio priority`` and closes with ``s_setprio 0``, the priority kernel waves start at. A run-time value, such
    as one computed from the wave index, is taken from the wave's first active lane, clamped to 0 .. ``max_priority``,
    and selects the immediate by scalar branches before the region: one compare and branch per priority above 0, so a
    smaller ``max_priority`` tests fewer::

        wave = fx.Int32(fx.thread_idx.x) // 64
        with ScheduleRegion(priority=1 - wave % 2, max_priority=1):  # even waves at priority 1, odd waves at 0
            ...

    In kernels built with the LLVM region extension, ``force=True`` requests written order for memory
    accesses, matrix operations, waits and barriers within each basic block. The compiler can still
    optimize arithmetic and insert waits. Use ``tools/region_check.py`` on an IR dump to check the result.

    With the extension and ``force=True``, ``disable_insert`` accepts an instruction name, a tuple/list
    of names, or ``"all"`` for all supported waits, nops and ALU delays. Optional
    padding is skipped. Suppressing a supported data wait emits a warning and
    can produce incorrect results. Verify the dependency before execution.
    Other restricted insertions fail compilation. Explicit instructions stay.

    Without the extension, ``force=True`` orders statements: the code of a statement is issued after that of the
    statements written before it and before that of the statements after it, everything included (DSL arithmetic,
    copies, scalar loads, ``fx.copy`` / ``fx.gemm``). Within a statement the backend orders freely, so instruction
    wrappers called in one statement keep no order among themselves. A statement is one however much it does: a call
    to a helper defined outside the block, or a call written over several lines, is one statement; statements on one
    line are one. Each iteration of a Python loop runs its body statements in order. The ops built in the block get a
    location from the Python call stack, FlyDSL's own files left out. ::

        with ScheduleRegion(force=True):
            acc = cdna3.V_MFMA_F32_16X16X16_F16(a, b, acc)
            b = dequant(w, scale)  # all of dequant's code after the MFMA and before the load, in any order
            x = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off)

    Requirements, checked where possible:

    - No ``sched_barrier`` / ``sched_group_barrier`` / ``iglp_opt`` of your own in the block; regions do not nest.

    Not checked: without ``force``, the block must not issue other instructions of the classes it orders (MFMA, VMEM,
    DS, LDS DMA), such as ``fx.copy`` / ``fx.gemm`` or a load from an LDS tensor; one of those can take an
    instruction's place in the order. Register spills (scratch VMEM) can do the same. Explicit VALUs are held in place
    only in a piece that also holds an ordered instruction: without one, LLVM's load clustering runs there too, and its
    edges can override the walls. In either case, an explicit VALU wrapper may compile to no instruction or to another
    one when its operands allow (a uniform ``V_READFIRSTLANE_B32``, a ``V_MED3_F32`` with constant bounds). Buffer
    resources and ``soffset`` must be wave-uniform: otherwise the backend wraps the instruction in a loop of its own.
    Branch conditions that are wave-uniform give scalar branches (``s_cbranch_scc*``); others give EXEC-mask code
    around the branch.
    """

    def __init__(self, priority=None, max_priority=3, force=False, *, disable_insert=None):
        self._insert_flags = _insert_flags(disable_insert)
        if self._insert_flags and not force:
            raise ValueError("ScheduleRegion: disable_insert requires force=True")
        self.priority = priority
        self.max_priority = max_priority
        self.force = force

    def __enter__(self):
        if _open.get() is not None:
            raise RuntimeError("ScheduleRegion: regions do not nest")
        region_id = _next_region_id() if self.force and hasattr(_rocdl, "fly_region_begin") else None
        if self.force and region_id is None:
            if self._insert_flags:
                raise RuntimeError("ScheduleRegion: disable_insert requires the LLVM region extension in a kernel")
            region = _StatementRegion(self, sys._getframe(1))
        else:
            region = _ActiveRegion(self, region_id)
        region.token = _open.set(region)
        return self

    def __exit__(self, exc_type, exc, tb):
        region = _open.get()
        _open.reset(region.token)
        region.close(exc_type)


def _next_region_id():
    """Number marked regions within the current kernel, including calls through helpers."""
    op = ir.InsertionPoint.current.block.owner.operation
    while op is not None and op.name != "gpu.func":
        op = op.parent
    if op is None:
        return None
    key = "fly.region_count"
    number = 1 + (op.attributes[key].value if key in op.attributes else 0)
    op.attributes[key] = ir.IntegerAttr.get(Int32.ir_type, number)
    return number


class _ActiveRegion:
    """Per-entry state, even when concurrent traces reuse a ScheduleRegion."""

    def __init__(self, config, region_id=None):
        self._region_id = region_id
        self.force = config.force
        self.priority = config.priority
        self._block = ir.InsertionPoint.current.block
        if self.priority is not None:
            _set_priority(self.priority, config.max_priority)
        self._entry = (
            _rocdl.fly_region_begin(region_id, 1 | config._insert_flags, loc=capture_user_location())
            if region_id is not None
            else _rocdl.SchedBarrier(_mask("none"))
        )
        self._emitted = {_GROUP_BARRIER: 0, _BARRIER: 0}  # barriers the region has in the block
        self._span = None  # (block, closing wall or None) of the open span of explicit VALUs

    def close(self, exc_type):
        if ir.InsertionPoint.current.block != self._block:
            if exc_type is not None:
                return
            raise RuntimeError("ScheduleRegion: the block ends in another block than it started")
        end = (
            _rocdl.fly_region_end(self._region_id)
            if self._region_id is not None
            else _rocdl.SchedBarrier(_mask("none"))
        )
        if self.priority is not None:
            _rocdl.s_setprio(0)
        if exc_type is None:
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


# Frames of user code kept in a traceback location; the block's frame lies within the innermost few.
_TRACEBACK_DEPTH = 64


class _SharedTracebacks:
    """MLIR traceback settings are process-wide. Overlapping regions can exit in either order."""

    def __init__(self):
        self._lock = Lock()
        self._users = 0
        self._stack = ExitStack()

    def acquire(self):
        with self._lock:
            if self._users == 0:
                _mlir_globals.register_traceback_file_exclusion(_FLYDSL_PKG_ROOT)
                self._stack.enter_context(
                    ir.loc_tracebacks(max_depth=_TRACEBACK_DEPTH, on_explicit_actn=ir.OnExplicitAction.USE_TRACEBACK)
                )
            self._users += 1

    def release(self):
        with self._lock:
            self._users -= 1
            if self._users == 0:
                self._stack.close()


class _StatementRegion(_ActiveRegion):
    """Order source statements using the locations captured during this entry."""

    _tracebacks = _SharedTracebacks()

    def __init__(self, config, frame):
        self._file, self._statements = _statements(frame)
        super().__init__(config)
        self._tracebacks.acquire()

    def close(self, exc_type):
        self._tracebacks.release()
        super().close(exc_type)

    def _finish(self, ops):
        super()._finish(ops)
        self._split(ops)

    def _statement(self, loc):
        """The statement of the block that the innermost frame of ``loc`` in the block's lines executes, or None."""
        if isinstance(loc, ir.CallSiteLoc):
            return self._statement(loc.callee) or self._statement(loc.caller)
        if isinstance(loc, ir.NameLoc):
            return self._statement(loc.child_loc)
        if isinstance(loc, ir.FileLineColLoc) and loc.filename == self._file:
            return self._statements.get(loc.start_line)
        return None

    def _split(self, ops):
        """A ``sched_barrier(0)`` before the first op of each statement in ``ops``, and in the blocks nested in them."""
        current = None
        for op in ops:
            statement = self._statement(op.location)
            if statement is not None and statement != current:
                if current is not None:
                    with ir.InsertionPoint(op):
                        _rocdl.SchedBarrier(_mask("none"))
                current = statement
            for region in op.regions:
                for block in region.blocks:
                    self._split([inner.operation for inner in block.operations])


def _statements(frame):
    """The file of ``frame``, and {line: the innermost statement on it, as its line range} for the body of the ``with``
    statement ``frame`` is entering."""
    file, line = frame.f_code.co_filename, frame.f_lineno
    tree = ast.parse("".join(linecache.getlines(file)))
    heads = [n for n in ast.walk(tree) if isinstance(n, ast.With) and n.lineno <= line < n.body[0].lineno]
    if not heads:
        raise RuntimeError("ScheduleRegion(force=True): enter it with a with statement")
    body = max(heads, key=lambda n: n.lineno).body
    statements = sorted(
        (n for s in body for n in ast.walk(s) if isinstance(n, ast.stmt)), key=lambda n: (n.lineno, -n.end_lineno)
    )
    lines = {}
    for s in statements:  # an inner statement comes after the one holding it, and overrides its lines
        for k in range(s.lineno, s.end_lineno + 1):
            lines[k] = (s.lineno, s.end_lineno)
    return file, lines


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
    if region is None or region.force or instr.sched is None:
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
    if region is None or region.force or instr.sched is None:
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
