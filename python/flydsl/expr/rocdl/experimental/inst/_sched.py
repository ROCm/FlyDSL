# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Instruction scheduling local to an experimental AMDGPU ``ScheduleRegion``.

Group mode uses ``sched_barrier(0)`` boundaries and the AMDGPU IGroupLP
solver. An exclusive instruction class (MFMA, VMEM, DS or LDS DMA) gets a one-instruction group. An explicit
VALU shares its class with ordinary arithmetic. A pair of ``sched_barrier(salu)`` walls encloses each run
of explicit VALUs so only SALU can cross it. Moving the closing wall on each call extends the run.

With ``ScheduleMode.Manual``, GPU kernels use Fly region markers for optional offline checks. Explicit
CDNA instructions name a machine opcode. For standalone IR and explicit block layouts,
``llvm.amdgcn.sched.mir`` selects the IGroupLP-only path and chains consecutive
scheduling units in incoming MIR order, before and after register allocation. One marker covers the
whole machine scheduling region. Marking each explicit instruction also separates adjacent accesses
for the load/store combiner. Markers keep the machine branch folder from merging identical tails.
Only explicit instruction calls request scheduling. Other operations keep their normal lowering.
"""

from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from threading import local

from ....._mlir import ir
from ....._mlir.dialects import _rocdl_ops_gen as _rocdl
from ....._mlir.dialects import llvm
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


def _binding_id(mir):
    """Keep the original per-form identifiers in reports across LLVM transport changes."""
    return "llvm.amdgcn.inst." + mir.replace("_mac_", "_").lower().replace("_", ".")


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


class ScheduleMode(str, Enum):
    """Scheduling policy for explicit AMDGPU instructions."""

    Auto = "auto"
    Group = "group"
    Manual = "manual"


class ScheduleRegion:
    """Control AMDGPU instruction scheduling inside the ``with`` block.

    The required keyword ``mode`` accepts a ``ScheduleMode`` or its lowercase string value.
    ``Auto`` leaves scheduling to LLVM. ``Group`` orders instruction classes.
    ``Manual`` requests machine selection and source order for explicit calls, including calls through helpers.
    Passing ``force=True`` to one instruction selects it without changing the enclosing schedule.

    Group mode orders exclusive instruction classes (``V_MFMA_*``, ``BUFFER_LOAD_*``, ``DS_READ_*``, ...)
    and keeps explicit VALUs (``V_CVT_*``, ``V_DOT*``, ``V_MED3_*``, ...) between the surrounding groups.
    VALUs within a span, address arithmetic and scalar loads retain scheduling freedom. ::

        with ScheduleRegion(mode="group"):
            x0 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off)
            x1 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off + 1024)
            c = cdna3.V_MFMA_F32_16X16X16_F16(a(x0), b(x0), c)  # issued before the third load
            h = cdna3.V_CVT_PKRTZ_F16_F32(p, q)  # between the MFMA and the third load
            x2 = cdna3.BUFFER_LOAD_DWORDX4(rsrc, off + 2048)

    Run-time control flow (``if`` / ``for`` / ``while``) may appear in the block. It splits the block into
    straight-line pieces, one per basic block: the code before it, each branch or loop body, the code after it. The
    order holds within each piece. Branches determine which pieces execute. LLVM normally chooses their layout.
    When the entire Manual region is one multi-block ``scf.execute_region``, the scheduler requests its
    MLIR block order. LLVM can fall back to its own layout if lowering changes the control-flow graph.
    Manual GPU regions fence LLVM loop unrolling. Python loops still unroll during tracing.
    Use ``tools/region_check.py`` on the IR dump to check the resulting instruction order.
    Explicit block layouts use MIR scheduling and instruction site tracing for offline inspection.

    ``ScheduleMode.Manual`` requests machine selection and ordering for explicit instruction calls within
    each straight-line segment. Ordinary DSL expressions, including arguments to instructions,
    remain available for optimization and do not create scheduling requests. ::

        with ScheduleRegion(mode=ScheduleMode.Manual):
            offset = fx.Int32(fx.thread_idx.x) * 4
            x = cdna3.BUFFER_LOAD_DWORD(src, offset, dtype=fx.Float32)
            y = cdna3.V_FMA_F32(x + 1.0, scale, bias)
            cdna3.BUFFER_STORE_DWORD(y * 0.5, dst, offset)

    CDNA bindings use the ``fly-machine-op`` LLVM extension. In Manual mode, ``V_FMA_F32(x, y, x)`` retains
    a three-source FMA and ``V_FMAC_F32(x, y, c)`` ties the destination to the accumulator. Explicit
    forms like ``V_ADD_F32_e64`` retain their encoding in all three modes. LLVM may insert register moves
    to satisfy operand constraints and choose address modes for LDS transfers. Register allocation and
    hazard handling can still insert moves, waits and nops.

    With ``mode=ScheduleMode.Manual``, ``requests`` records the segment, index, operation, binding,
    source location and optional site number of each request. The backend emits zero-byte labels
    on selected instructions and at site boundaries. Unrolling can duplicate a site.
    Auto and Group leave ``requests`` empty. Tracing does not verify the final instruction order.

    Requirements, checked where possible:

    - No ``sched_barrier`` / ``sched_group_barrier`` / ``iglp_opt`` of your own in the block; regions do not nest.

    Backend limits: grouping matches instruction classes (MFMA, VMEM, DS, LDS DMA). An instruction from
    ``fx.copy``, ``fx.gemm`` or a spill can still match a group. Manual ordering can affect other operations
    in the same machine scheduling region. Explicit VALUs are held in place
    only in a piece that also holds an ordered instruction: without one, LLVM's load clustering runs there too, and its
    edges can override the walls. In either case, an explicit VALU wrapper may compile to no instruction or to another
    one when its operands allow (a uniform ``V_READFIRSTLANE_B32``, a ``V_MED3_F32`` with constant bounds). Buffer
    resources and ``soffset`` must be wave-uniform: otherwise the backend wraps the instruction in a loop of its own.
    Branch conditions that are wave-uniform give scalar branches (``s_cbranch_scc*``); others give EXEC-mask code
    around the branch.
    """

    _preserve_layout = True

    def __init__(self, *, mode: ScheduleMode | str):
        self.mode = ScheduleMode(mode)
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
        region._close(exc_type)

    def set_block_order(self, rank: int):
        """Request this block's position within an active Manual region.

        Give every basic block one distinct nonnegative rank, starting with the entry block.
        If lowering changes the block structure or cannot rewrite the terminators, the backend
        keeps its usual placement. The request never changes the CFG or suppresses hazards.
        """
        region = _active.get()
        if region is None or region.config is not self or self.mode is not ScheduleMode.Manual:
            raise RuntimeError("set_block_order requires the active ScheduleRegion(mode=ScheduleMode.Manual)")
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
        self.ranked = False
        self.mode = config.mode
        self._block = ir.InsertionPoint.current.block
        self._entry = _rocdl.SchedBarrier(_mask("none")).operation
        self._markers = {}
        self._span = None  # (block, closing wall or None) of the open span of explicit VALUs
        self.requests = []
        self._segment = 0
        if self.mode is ScheduleMode.Manual:
            owner = self._entry
            while owner.parent is not None:
                owner = owner.parent
            self._module = owner
            count = owner.attributes.get(_SITE_COUNT)
            self._next_site = count.value if count is not None else 0

    def _close(self, exc_type):
        if ir.InsertionPoint.current.block != self._block:
            if exc_type is not None:
                return
            raise RuntimeError("ScheduleRegion: the block ends in another block than it started")
        end = _rocdl.SchedBarrier(_mask("none")).operation
        if exc_type is not None:
            return

        ops = [op.operation for op in self._block.operations]
        body = ops[ops.index(self._entry) + 1 : ops.index(end)]
        self._finish_block(body)
        if not self._markers:
            self._entry.erase()
            end.erase()
            return
        if self.mode is ScheduleMode.Manual and self._next_site:
            self._module.attributes[_SITE_COUNT] = ir.IntegerAttr.get(Int32.ir_type, self._next_site)

        if self.mode is not ScheduleMode.Manual or self.ranked:
            return
        # Only an explicit CFG provides a single ordering for all its blocks.
        # Keep the MIR markers so region splitting cannot invalidate that order.
        if self.config._preserve_layout and len(body) == 1 and body[0].name == "scf.execute_region":
            blocks = body[0].regions[0].blocks
            if len(blocks) > 1:
                for rank, block in enumerate(blocks):
                    with ir.InsertionPoint.at_block_begin(block):
                        _mark_immediate(_BLOCK_ORDER, rank)
                return
        if not hasattr(_rocdl, "fly_region_begin"):
            return
        region_id = _next_region_id()
        if region_id is None:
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
            if self.mode is ScheduleMode.Manual:
                if op in self._markers:
                    self._record(op, index, self._markers[op], binding)
                    binding = None
                    index += 1
                elif name == "rocdl.fly.mir.se":
                    binding = _binding_id(op.attributes["opcode"].value)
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


def _forced() -> bool:
    """Return the instruction policy of this trace, including calls through helpers."""
    region = _active.get()
    return region is not None and region.mode is ScheduleMode.Manual


def _check(instr):
    """Before ``instr`` is built in the open region (if any): an ordered instruction ends the span of explicit VALUs,
    and the first explicit VALU after it opens one with a wall."""
    region = _active.get()
    if region is None or region.mode is not ScheduleMode.Group or instr.sched is None:
        return
    if instr.sched != "valu":
        region._span = None
        return
    block = ir.InsertionPoint.current.block
    if region._span is None or region._span[0] != block:
        region._wall()
        region._span = (block, None)


def _order(instr):
    """Emit the MIR marker or the group or VALU boundary after an explicit instruction."""
    region = _active.get()
    if region is None:
        return
    if region.mode is ScheduleMode.Manual:
        marker = extension_intrinsic(None, _MIR, [])
        region._markers[marker.operation] = instr
        return
    if region.mode is not ScheduleMode.Group or instr.sched is None:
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
