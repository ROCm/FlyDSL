# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Instruction scheduling local to an experimental AMDGPU ``ScheduleRegion``.

The default policy uses ``sched_barrier(0)`` boundaries and the AMDGPU IGroupLP
solver. An exclusive instruction class (MFMA, VMEM, DS or LDS DMA) gets a one-instruction group. An explicit
VALU shares its class with ordinary arithmetic. A pair of ``sched_barrier(salu)`` walls encloses each run
of explicit VALUs so only SALU can cross it. Moving the closing wall on each call extends the run.

With ``force=True``, GPU kernels use the Fly region markers and offline order checker. Explicit
CDNA instructions also emit typed AMDGPU intrinsics. For standalone IR and explicit block layouts,
``llvm.amdgcn.sched.mir`` selects the IGroupLP-only path and chains consecutive
scheduling units in incoming MIR order, before and after register allocation. One marker covers the
whole machine scheduling region. Marking each explicit instruction also separates adjacent accesses
for the load/store combiner. Markers keep the machine branch folder from merging identical tails.
Only explicit instruction calls request scheduling. Other operations keep their normal lowering.

``priority`` puts ``s_setprio`` at the region's edges. LLVM ends a scheduling region at ``s_setprio`` as at
``sched_barrier(0)`` (``SIInstrInfo::isSchedulingBoundary``), so the prioritized span is exactly the region. The
instruction takes only an immediate, so a run-time priority ``p`` is read from the first active lane and raises the
priority one scalar ``if`` at a time: ``s_setprio 0``, then ``if p >= k: s_setprio k`` for k = 1 .. max_priority. The
last ``s_setprio`` taken wins, so the chain also clamps ``p`` to 0 .. max_priority without a mask. The branches
have to be scalar, since ``s_setprio`` ignores EXEC: a lane-masked branch would issue it on both sides. ``>=`` tests in
one-sided ``if`` keep the control flow as written; ``==`` tests fold into a ``switch``, and the structurizer gives that
or an if-else flow blocks several times longer.
"""

from contextvars import ContextVar
from dataclasses import dataclass
from threading import local

from ....._mlir import ir
from ....._mlir.dialects import _rocdl_ops_gen as _rocdl
from ....._mlir.dialects import llvm, scf
from ....meta import capture_user_location
from ....numeric import Int32
from ....typing import as_ir_value

# A region is its own scheduling region, so one group id serves every region.
_GROUP_ID = 0
_GROUP_BARRIER = "rocdl.sched.group.barrier"
_BARRIER = "rocdl.sched.barrier"
_MIR = "llvm.amdgcn.sched.mir"
_BLOCK_ORDER = "llvm.amdgcn.inst.block.order"
_SITE_COUNT = "fly.inst_site_count"

_active = ContextVar("inst_schedule_region", default=None)


@dataclass(frozen=True, slots=True)
class Request:
    """A source request within one straight-line segment, before compiler optimizations."""

    segment: int
    index: int
    operation: str
    binding: str | None
    location: str
    site: int | None


def _mask(names):
    return ir.Attribute.parse(f"#rocdl.sched_group_mask<{names}>")


def extension_intrinsic(result_type, name, operands):
    # build_llvm.sh installs the FlyDSL extensions together. An unknown intrinsic
    # can crash LLVM IR export on the pinned MLIR version.
    if not hasattr(_rocdl, "fly_region_begin"):
        raise RuntimeError(
            f"{name} requires the FlyDSL LLVM extensions. Rebuild LLVM and FlyDSL without FLYDSL_LLVM_NO_EXT."
        )
    return llvm.call_intrinsic(result_type, name, operands, [], [])


def _mark_immediate(name, number):
    # Keep distinct ranks and sites constant when MLIR merges similar branches.
    marker = extension_intrinsic(None, name, [as_ir_value(Int32(number))])
    marker.attributes["rocdl.inst_imm"] = ir.IntegerAttr.get(Int32.ir_type, number)


class ScheduleRegion:
    """Control AMDGPU instruction scheduling inside the ``with`` block.

    The same instruction calls work outside a region, in a grouped region and in a forced region.
    A forced region requests machine selection for each call, including calls through helpers.
    Passing ``force=True`` to one instruction selects it without changing the enclosing schedule.

    By default, order exclusive instruction classes (``V_MFMA_*``, ``BUFFER_LOAD_*``, ``DS_READ_*``, ...)
    and keep explicit VALUs (``V_CVT_*``, ``V_DOT*``, ``V_MED3_*``, ...) between the surrounding groups.
    VALUs within a span, address arithmetic and scalar loads retain scheduling freedom. ::

        with ScheduleRegion():
            x0 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off)
            x1 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off + 1024)
            c = cdna3.V_MFMA_F32_16X16X16_F16(a(x0), b(x0), c)  # issued before the third load
            h = cdna3.V_CVT_PKRTZ_F16_F32(p, q)  # between the MFMA and the third load
            x2 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off + 2048)

    Run-time control flow (``if`` / ``for`` / ``while``) may appear in the block. It splits the block into
    straight-line pieces, one per basic block: the code before it, each branch or loop body, the code after it. The
    order holds within each piece, and the pieces run as the control flow says; in the ISA text they appear in the
    block layout LLVM chooses unless a complete ``set_block_order`` request is honored.
    Manual GPU regions fence LLVM loop unrolling. Python loops still unroll during tracing.
    Use ``tools/region_check.py`` on the IR dump to check the resulting instruction order.
    Explicit ``set_block_order`` requests use MIR ordering and site tracing instead of region reports.

    ``priority`` (uniform ``i32``, 0 lowest to 3 highest) runs the block at that wave priority: the region opens with
    ``s_setprio priority`` and closes with ``s_setprio 0``, the priority kernel waves start at. A run-time value, such
    as one computed from the wave index, is taken from the wave's first active lane, clamped to 0 .. ``max_priority``,
    and selects the immediate by scalar branches before the region: one compare and branch per priority above 0, so a
    smaller ``max_priority`` tests fewer::

        wave = fx.Int32(fx.thread_idx.x) // 64
        with ScheduleRegion(priority=1 - wave % 2, max_priority=1):  # even waves at priority 1, odd waves at 0
            ...

    ``force=True`` requests machine selection and ordering for explicit instruction calls within
    each straight-line segment. Ordinary DSL expressions, including arguments to instructions,
    remain available for optimization and do not create scheduling requests. ::

        with ScheduleRegion(force=True):
            offset = fx.Int32(fx.thread_idx.x) * 4
            x = cdna3.BUFFER_LOAD_DWORD(src, offset, dtype=fx.Float32)
            y = cdna3.V_FMA_F32(x + 1.0, scale, bias)
            cdna3.BUFFER_STORE_DWORD(y * 0.5, dst, offset)

    CDNA bindings use the ``inst-isa`` LLVM extension. Semantic aliases marked ``bound`` in the
    architecture's ``CATALOG`` select their machine form. For example, ``V_FMA_F32(x, y, x)`` retains
    a three-source FMA and ``V_FMAC_F32(x, y, c)`` ties the destination to the accumulator. Explicit
    forms like ``V_ADD_F32_e64`` retain their encoding in either mode. LLVM may insert register moves
    to satisfy operand constraints and choose address modes for LDS transfers. Register allocation and
    hazard handling can still insert moves, waits and nops.

    With ``force=True, trace=True``, ``requests`` records the segment, index, operation, binding,
    source location and optional site number of each request. The backend emits zero-byte labels
    on selected instructions and at site boundaries. Unrolling can duplicate a site.

    Requirements, checked where possible:

    - No ``sched_barrier`` / ``sched_group_barrier`` / ``iglp_opt`` of your own in the block; regions do not nest.

    Backend limits: grouping matches instruction classes (MFMA, VMEM, DS, LDS DMA). An instruction from
    ``fx.copy``, ``fx.gemm`` or a spill can still match a group. Forced ordering can affect other operations
    in the same machine scheduling region. Explicit VALUs are held in place
    only in a piece that also holds an ordered instruction: without one, LLVM's load clustering runs there too, and its
    edges can override the walls. In either case, an explicit VALU wrapper may compile to no instruction or to another
    one when its operands allow (a uniform ``V_READFIRSTLANE_B32``, a ``V_MED3_F32`` with constant bounds). Buffer
    resources and ``soffset`` must be wave-uniform: otherwise the backend wraps the instruction in a loop of its own.
    Branch conditions that are wave-uniform give scalar branches (``s_cbranch_scc*``); others give EXEC-mask code
    around the branch.
    """

    def __init__(self, priority=None, max_priority=3, force: bool = False, *, trace=False):
        if not isinstance(force, bool):
            raise TypeError("ScheduleRegion: force must be a bool")
        self.priority = priority
        self.max_priority = max_priority
        self.force = force
        self.trace = force and trace
        self._local = local()

    @property
    def requests(self):
        """Requests from the latest entry in this thread."""
        return getattr(self._local, "requests", [])

    def __enter__(self):
        if _active.get() is not None:
            raise RuntimeError("ScheduleRegion: regions do not nest")
        region = _ActiveRegion(self)
        self._local.requests = region.requests
        region.token = _active.set(region)
        return self

    def __exit__(self, exc_type, exc, tb):
        region = _active.get()
        _active.reset(region.token)
        region.close(exc_type)

    def set_block_order(self, rank: int):
        """Request this block's position in a fully scheduled kernel, independently of tracing.

        Give every basic block one distinct nonnegative rank, starting with the entry block.
        If lowering changes the block structure or cannot rewrite the terminators, the backend
        keeps its usual placement. The request never changes the CFG or suppresses hazards.
        """
        region = _active.get()
        if region is None or region.config is not self or not self.force:
            raise RuntimeError("set_block_order requires the active ScheduleRegion(force=True)")
        if not isinstance(rank, int) or not 0 <= rank < 2**31:
            raise ValueError("block order must be a nonnegative i32 constant")
        region.ranked = True
        _mark_immediate(_BLOCK_ORDER, rank)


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

    def __init__(self, config):
        self.config = config
        self.trace = config.trace
        self.ranked = False
        self.force = config.force
        self.priority = config.priority
        self._block = ir.InsertionPoint.current.block
        if self.priority is not None:
            _set_priority(self.priority, config.max_priority)
        self._entry = _rocdl.SchedBarrier(_mask("none")).operation
        self._markers = {}
        self._span = None  # (block, closing wall or None) of the open span of explicit VALUs
        self.requests = []
        self._segment = 0
        if self.trace:
            owner = self._entry
            while owner.parent is not None:
                owner = owner.parent
            self._module = owner
            count = owner.attributes.get(_SITE_COUNT)
            self._next_site = count.value if count is not None else 0

    def close(self, exc_type):
        if ir.InsertionPoint.current.block != self._block:
            if exc_type is not None:
                return
            raise RuntimeError("ScheduleRegion: the block ends in another block than it started")
        end = _rocdl.SchedBarrier(_mask("none")).operation
        if self.priority is not None:
            _rocdl.s_setprio(0)
        if exc_type is not None:
            return

        ops = [op.operation for op in self._block.operations]
        self._finish_block(ops[ops.index(self._entry) + 1 : ops.index(end)])
        if self.trace and self._next_site:
            self._module.attributes[_SITE_COUNT] = ir.IntegerAttr.get(Int32.ir_type, self._next_site)

        # A block order request anywhere in the region requires keeping the MIR markers.
        if not self.force or self.ranked:
            return
        region_id = _next_region_id() if hasattr(_rocdl, "fly_region_begin") else None
        if region_id is None:
            if not self._markers and self.priority is None:
                self._entry.erase()
                end.erase()
            return
        with ir.InsertionPoint(self._entry):
            _rocdl.fly_region_begin(region_id, 1, loc=capture_user_location())
        with ir.InsertionPoint(end):
            _rocdl.fly_region_end(region_id)
        self._entry.erase()
        end.erase()
        for marker in self._markers:
            marker.erase()

    def _record(self, op, index, instr, binding):
        site = None
        if instr.form is None:
            binding = None
        elif instr.form.encoding is not None:
            self._next_site += 1
            site = self._next_site
            with op.location, ir.InsertionPoint.after(op):
                _mark_immediate("llvm.amdgcn.inst.site", site)
        self.requests.append(Request(self._segment, index, instr.__name__, binding, str(op.location), site))

    def _finish_block(self, ops):
        """Check conflicting hints and number explicit calls in control-flow order."""
        index = 0
        binding = None
        for op in ops:
            name = op.name
            if name in (_GROUP_BARRIER, _BARRIER, "rocdl.iglp.opt") and op not in self._markers:
                raise RuntimeError(f"ScheduleRegion: '{name}' in the region; the region already orders it")
            if self.trace:
                if op in self._markers:
                    self._record(op, index, self._markers[op], binding)
                    binding = None
                    index += 1
                elif name == "llvm.call_intrinsic" and op.attributes["intrin"].value != _BLOCK_ORDER:
                    binding = op.attributes["intrin"].value
            for region in op.regions:
                for block in region.blocks:
                    self._segment += 1
                    self._finish_block([inner.operation for inner in block.operations])
            if op.regions:
                self._segment += 1
                index = 0

    def _wall(self):
        """``sched_barrier(salu)``: only SALU crosses it."""
        marker = _rocdl.SchedBarrier(_mask("salu")).operation
        self._markers[marker] = None
        return marker


def forced() -> bool:
    """Return the instruction policy of this trace, including calls through helpers."""
    region = _active.get()
    return region is not None and region.force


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


def check(instr):
    """Before ``instr`` is built in the open region (if any): an ordered instruction ends the span of explicit VALUs,
    and the first explicit VALU after it opens one with a wall."""
    region = _active.get()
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
    """Emit the MIR marker or the default group or VALU boundary after an explicit instruction."""
    region = _active.get()
    if region is None:
        return
    if region.force:
        marker = extension_intrinsic(None, _MIR, [])
        region._markers[marker.operation] = instr
        return
    if instr.sched is None:
        return
    if instr.sched != "valu":
        marker = _rocdl.SchedGroupBarrier(_mask(instr.sched), 1, _GROUP_ID)
        region._markers[marker.operation] = instr
        return
    block, wall = region._span
    if wall is not None:
        del region._markers[wall]
        wall.erase()
    region._span = (block, region._wall())
