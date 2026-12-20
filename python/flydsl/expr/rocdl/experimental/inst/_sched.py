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
import threading

from ....._mlir import ir
from ....._mlir._mlir_libs._mlir import globals as _mlir_globals
from ....._mlir.dialects import _rocdl_ops_gen as _rocdl
from ....._mlir.dialects import scf
from ....meta import _FLYDSL_PKG_ROOT
from ....numeric import Int32
from ....typing import AddressSpace, as_ir_value, is_generic_address_space

# A region is its own scheduling region, so one group id serves every region.
_GROUP_ID = 0
_GROUP_BARRIER = "rocdl.sched.group.barrier"
_BARRIER = "rocdl.sched.barrier"
# Frames of user code kept in a traceback location; the block's frame lies within the innermost few.
_TRACEBACK_DEPTH = 64
_MAX_PRIORITY = 3

_TERMINATORS = frozenset(
    {
        "cf.br",
        "cf.cond_br",
        "func.return",
        "gpu.return",
        "llvm.br",
        "llvm.cond_br",
        "llvm.return",
        "scf.condition",
        "scf.yield",
    }
)
_VALU_WALL_BREAKERS = frozenset(
    {
        "gpu.barrier",
        "rocdl.asyncmark",
        "rocdl.barrier",
        "rocdl.s.barrier",
        "rocdl.s.barrier.join",
        "rocdl.s.barrier.signal",
        "rocdl.s.barrier.wait",
        "rocdl.s.nop",
        "rocdl.s.setprio",
        "rocdl.s.waitcnt",
        "rocdl.wait.asyncmark",
    }
)
_FLY_ATOM_OPS = frozenset(
    {
        "fly.copy_atom_call",
        "fly.copy_atom_call_ssa",
        "fly.gemm",
        "fly.mma_atom_call",
        "fly.mma_atom_call_ssa",
    }
)
_FLY_MEM_OPS = frozenset(
    {
        "fly.copy",
        "fly.memref.load",
        "fly.memref.load_vec",
        "fly.memref.store",
        "fly.memref.store_vec",
        "fly.ptr.load",
        "fly.ptr.store",
    }
)
_LLVM_MEM_OPS = frozenset({"llvm.atomicrmw", "llvm.cmpxchg", "llvm.load", "llvm.store"})
_MEMREF_MEM_OPS = frozenset({"memref.atomic_rmw", "memref.load", "memref.store"})
_ROCDL_COMPETING_PREFIXES = (
    "rocdl.cluster.load.",
    "rocdl.ds.",
    "rocdl.ds_",
    "rocdl.global.load.",
    "rocdl.global.store.",
    "rocdl.mfma.",
    "rocdl.raw.ptr.buffer.",
    "rocdl.smfmac.",
    "rocdl.swmmac.",
    "rocdl.tensor.load.",
    "rocdl.tensor.store.",
    "rocdl.wmma.",
)
_ROCDL_TRANSCENDENTAL_OPS = frozenset({"rocdl.exp2", "rocdl.rcp"})

_open = None  # the open ScheduleRegion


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

    ``force=True`` orders the statements of the block instead: the code of a statement is issued after that of the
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
    - No ``s_setprio`` of your own in a region with ``priority=``; ``priority`` and ``max_priority`` must be in 0 .. 3.
    - Without ``force``, no untracked instructions of the classes the region orders (``fx.copy`` / ``fx.gemm``,
      global/LDS loads or stores, raw ``rocdl`` MFMA / VMEM / DS / LDS DMA ops): one of those would take an
      instruction's place in the order. Register-memory ``fx.Tensor`` fragments and scalar loads are allowed.

    Not checked: register spills (scratch VMEM) can still enter the VMEM class during register allocation. Explicit
    VALUs are held in place only in a piece that also holds an ordered instruction: without one, LLVM's load clustering
    runs there too, and its edges can override the walls. In either case, an explicit VALU wrapper may compile to no
    instruction or to another one when its operands allow (a uniform ``V_READFIRSTLANE_B32``, a ``V_MED3_F32`` with
    constant bounds). Buffer resources and ``soffset`` must be wave-uniform: otherwise the backend wraps the instruction
    in a loop of its own. Branch conditions that are wave-uniform give scalar branches (``s_cbranch_scc*``); others
    give EXEC-mask code around the branch.
    """

    def __init__(self, priority=None, max_priority=3, force=False):
        self.priority = priority
        self.max_priority = max_priority
        self.force = force

    def __enter__(self):
        global _open
        if _open is not None:
            raise RuntimeError("ScheduleRegion: regions do not nest")
        if self.force:
            frame = sys._getframe(1)
            file, statements = _statements(frame)
        if self.priority is not None:
            _validate_priority_bound("max_priority", self.max_priority)
            _set_priority(self.priority, self.max_priority)
        self._block = ir.InsertionPoint.current.block
        self._entry = _rocdl.SchedBarrier(_mask("none"))
        self._emitted = {_GROUP_BARRIER: 0, _BARRIER: 0}  # barriers the region has in the block
        self._owned = set()  # MLIR ops built by inst wrappers in this region
        self._ordered_classes = set()  # sched classes ordered by inst wrappers in this region
        self._call_mark = None  # (block, last op before current inst call)
        self._span = None  # (block, closing wall or None) of the open span of explicit VALUs
        self._tracker = None
        if self.force:
            self._file, self._statements = file, statements
            self._tracker = _LineTracker(file, statements, frame)
            self._tracker.start()
        _open = self
        return self

    def __exit__(self, exc_type, exc, tb):
        global _open
        _open = None
        if self._tracker is not None:
            self._tracker.stop()
        if exc_type is not None:
            return
        if ir.InsertionPoint.current.block != self._block:
            raise RuntimeError("ScheduleRegion: the block ends in another block than it started")
        found = dict.fromkeys(self._emitted, 0)
        ops = [op.operation for op in self._block.operations]
        ops = ops[ops.index(self._entry.operation) + 1 :]
        for op in ops:
            _count(op, found, self)
        for name, n in found.items():
            if n != self._emitted[name]:
                raise RuntimeError(f"ScheduleRegion: '{name}' in the region; the region already orders it")
        if self.force:
            if self._tracker.uses_tracebacks:
                self._split(ops)
            else:
                self._apply_splits(ops, self._tracker.after_ops)
        _rocdl.SchedBarrier(_mask("none"))
        if self.priority is not None:
            _rocdl.s_setprio(0)

    def _wall(self):
        """``sched_barrier(salu)``: only SALU crosses it."""
        self._emitted[_BARRIER] += 1
        return _rocdl.SchedBarrier(_mask("salu"))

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
        """Fallback splitter using MLIR traceback locations when no Python line hook is available."""
        current = None
        for op in ops:
            if op.name not in _TERMINATORS:
                statement = self._statement(op.location)
                if statement is not None and statement != current:
                    if current is not None:
                        with ir.InsertionPoint(op):
                            _rocdl.SchedBarrier(_mask("none"))
                    current = statement
            for region in op.regions:
                for block in region.blocks:
                    self._split([inner.operation for inner in block.operations])

    def _apply_splits(self, ops, after_ops):
        """Insert ``sched_barrier(0)`` after each statement boundary recorded in ``after_ops``."""
        for idx, op in enumerate(ops):
            if op in after_ops and idx + 1 < len(ops):
                nxt = ops[idx + 1]
                if nxt.name not in _TERMINATORS and not _is_full_barrier(op) and not _is_full_barrier(nxt):
                    with ir.InsertionPoint(nxt):
                        _rocdl.SchedBarrier(_mask("none"))
            for region in op.regions:
                for block in region.blocks:
                    self._apply_splits([inner.operation for inner in block.operations], after_ops)


def _is_full_barrier(op):
    return op.name == _BARRIER and "none" in str(op.attributes)


def _last_op(block):
    last = None
    for op in block.operations:
        last = op.operation
    return last


class _LineTracker:
    """Track dynamic statement transitions inside ``ScheduleRegion(force=True)``.

    Prefers ``sys.monitoring`` (Python 3.12+) on an unused tool slot so it never conflicts with debuggers or coverage,
    falls back to ``sys.settrace`` when unoccupied, and finally to ``ir.loc_tracebacks``.
    """

    def __init__(self, file, statements, frame):
        self._file = file
        self._statements = statements
        self._frame = frame
        self._prev_f_trace = None
        self._tid = threading.get_ident()
        self._last_stmt = None
        self.after_ops = set()
        self._mode = None
        self._tool_id = None
        self._tracebacks = None

    @property
    def uses_tracebacks(self):
        return self._mode == "tracebacks"

    def _on_line(self, code, lineno):
        if threading.get_ident() != self._tid or code.co_filename != self._file:
            return
        stmt = self._statements.get(lineno)
        if stmt is None or stmt == self._last_stmt:
            return
        self._last_stmt = stmt
        try:
            block = ir.InsertionPoint.current.block
        except (RuntimeError, ValueError):
            return
        last = _last_op(block)
        if last is not None:
            self.after_ops.add(last)

    def _trace(self, frame, event, arg):
        if event == "line":
            self._on_line(frame.f_code, frame.f_lineno)
        return self._trace

    def start(self):
        mon = getattr(sys, "monitoring", None)
        if mon is not None:
            for tid in (3, 4, 2, 1, 0, 5):
                if mon.get_tool(tid) is None:
                    mon.use_tool_id(tid, "flydsl_schedule_region")
                    mon.register_callback(tid, mon.events.LINE, self._on_line)
                    mon.set_events(tid, mon.events.LINE)
                    self._mode = "monitoring"
                    self._tool_id = tid
                    return
        if sys.gettrace() is None:
            self._prev_f_trace = self._frame.f_trace
            self._frame.f_trace = self._trace
            sys.settrace(self._trace)
            self._mode = "settrace"
            return
        _mlir_globals.register_traceback_file_exclusion(_FLYDSL_PKG_ROOT)
        self._tracebacks = ir.loc_tracebacks(
            max_depth=_TRACEBACK_DEPTH, on_explicit_actn=ir.OnExplicitAction.USE_TRACEBACK
        )
        self._tracebacks.__enter__()
        self._mode = "tracebacks"

    def stop(self):
        if self._mode == "monitoring":
            mon = sys.monitoring
            mon.set_events(self._tool_id, 0)
            mon.register_callback(self._tool_id, mon.events.LINE, None)
            mon.free_tool_id(self._tool_id)
        elif self._mode == "settrace":
            sys.settrace(None)
            self._frame.f_trace = self._prev_f_trace
        elif self._mode == "tracebacks":
            self._tracebacks.__exit__(None, None, None)
        self._frame = None
        self._mode = None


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


def _validate_priority_bound(what, value):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_PRIORITY:
        raise ValueError(f"ScheduleRegion: {what} must be an int in [0, {_MAX_PRIORITY}], got {value!r}")


def _set_priority(priority, max_priority):
    """``s_setprio priority``; a run-time ``priority`` is taken from its first active lane, clamped to 0 .. max."""
    if isinstance(priority, bool):
        raise ValueError(f"ScheduleRegion: priority must be an int in [0, {_MAX_PRIORITY}], got {priority!r}")
    p = as_ir_value(Int32(priority), keep_static=True)
    if isinstance(p, int):
        _validate_priority_bound("priority", p)
        _rocdl.s_setprio(p)
        return
    p = Int32(_rocdl.readfirstlane(p.type, p))
    _rocdl.s_setprio(0)
    for k in range(1, max_priority + 1):
        if_op = scf.IfOp(as_ir_value(p >= k))
        with ir.InsertionPoint(if_op.then_block):
            _rocdl.s_setprio(k)
            scf.YieldOp([])


def _has_non_register_fly_operand(op):
    for operand in op.operands:
        addr = getattr(operand.type, "address_space", None)
        if addr is not None and not is_generic_address_space(addr, AddressSpace.Register):
            return True
    return False


def _has_non_private_llvm_ptr(op):
    for operand in op.operands:
        ty_str = str(operand.type)
        if ty_str.startswith("!llvm.ptr") and ty_str != "!llvm.ptr<5>":
            return True
    return False


def _has_non_private_memref(op):
    for operand in op.operands:
        if isinstance(operand.type, ir.MemRefType):
            ms = operand.type.memory_space
            if ms is None or str(ms) != "5 : i64":
                return True
    return False


def _is_competing_op(op, ordered_classes):
    name = op.name
    if name in _FLY_ATOM_OPS:
        return True
    if name in _FLY_MEM_OPS:
        return _has_non_register_fly_operand(op)
    if name in _LLVM_MEM_OPS:
        return _has_non_private_llvm_ptr(op)
    if name in _MEMREF_MEM_OPS:
        return _has_non_private_memref(op)
    if name.startswith(_ROCDL_COMPETING_PREFIXES):
        return True
    if name in _ROCDL_TRANSCENDENTAL_OPS and "transcendental" in ordered_classes:
        return True
    return False


def _breaks_valu_span(op):
    if op.regions:
        return True
    return op.name in _VALU_WALL_BREAKERS or op.name.startswith("rocdl.s.wait.")


def _span_interrupted(block, wall):
    seen = False
    wall_op = wall.operation
    for op in block.operations:
        cur = op.operation
        if seen:
            if _breaks_valu_span(cur):
                return True
        elif cur == wall_op:
            seen = True
    return False


def _count(op, found, region):
    """Validate barriers, priority, and untracked competing ops in ``op`` and its nested regions."""
    if op.name == "rocdl.iglp.opt":
        raise RuntimeError("ScheduleRegion: 'rocdl.iglp.opt' in the region; the region already orders it")
    if region.priority is not None and op.name == "rocdl.s.setprio":
        raise RuntimeError(
            "ScheduleRegion: 'rocdl.s.setprio' in a prioritized region; the region already manages wave priority"
        )
    if not region.force and op not in region._owned and _is_competing_op(op, region._ordered_classes):
        raise RuntimeError(
            f"ScheduleRegion: untracked op '{op.name}' competes with ordered scheduling classes; "
            "use an inst wrapper or ScheduleRegion(force=True)"
        )
    if op.name in found:
        found[op.name] += 1
    for nested in op.regions:
        for block in nested.blocks:
            for inner in block.operations:
                _count(inner.operation, found, region)


def _record_owned(region):
    if region._call_mark is None:
        return
    block, prev = region._call_mark
    region._call_mark = None
    seen = prev is None
    for op in block.operations:
        cur = op.operation
        if seen:
            region._owned.add(cur)
        elif cur == prev:
            seen = True


def check(instr):
    """Before ``instr`` is built in the open region (if any): an ordered instruction ends the span of explicit VALUs,
    and the first explicit VALU after it opens one with a wall."""
    if _open is None or _open.force:
        return
    block = ir.InsertionPoint.current.block
    if instr.sched is not None:
        if instr.sched != "valu":
            _open._span = None
        else:
            if _open._span is None or _open._span[0] != block:
                _open._wall()
                _open._span = (block, None)
            elif _open._span[1] is not None and _span_interrupted(block, _open._span[1]):
                _open._wall()
                _open._span = (block, None)
    _open._call_mark = (block, _last_op(block))


def order(instr):
    """After ``instr`` is built in the open region (if any): record its emitted ops, emit a group barrier after an
    ordered instruction, and move the closing wall after an explicit VALU."""
    if _open is None or _open.force:
        return
    _record_owned(_open)
    if instr.sched is None:
        return
    if instr.sched != "valu":
        _open._ordered_classes.add(instr.sched)
        _rocdl.SchedGroupBarrier(_mask(instr.sched), 1, _GROUP_ID)
        _open._emitted[_GROUP_BARRIER] += 1
        return
    block, wall = _open._span
    if wall is not None:
        wall.operation.erase()
        _open._emitted[_BARRIER] -= 1
    _open._span = (block, _open._wall())
