# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The rest of the kernel ABI, scratch and constant data (provisional names, unstable).

For a kernel that reads what its kernel descriptor makes the hardware load,
like one lifted from assembly: the user SGPRs (dispatch packet, queue,
dispatch id; the argument segment is ``fx.rocdl.kernarg_segment_ptr``), the
packed work-item ids in ``v0``, a private segment (scratch) of a declared
size, and constant data defined in the code object. Each user SGPR getter
enables its SGPR when it is called, whether or not its value is used, so the
kernel has the user SGPRs, in the ABI's order, that the assembly enabled.
None of the names is in ``rocdl.__all__``.

Not reachable on gfx942 with LLVM at the pin: the private segment buffer
(LLVM uses flat scratch on targets that have it), the flat scratch init
(architected flat scratch), the private segment size user SGPR and the
workgroup info SGPR (LLVM never enables either).
"""

import hashlib

from ..._mlir import ir
from ..meta import dsl_loc_tracing

__all__ = [
    "PrivateSegment",
    "dispatch_id",
    "dispatch_ptr",
    "global_constant",
    "private_segment",
    "queue_ptr",
    "workitem_id_packed",
]


def _i(width):
    return ir.IntegerType.get_signless(width)


def _keep(pointer):
    """Keep the call that made ``pointer`` until LLVM has decided the kernel's user SGPRs; no instruction.

    The AMDGPU attributor gives a kernel a user SGPR only if it calls the
    intrinsic that reads it, and an unused call is deleted before that.
    ``llvm.var.annotation`` of the value is never deleted by an IR pass and is
    dropped by instruction selection. Its pointer operand is ``nocapture
    readnone``, so the attributor does not take it as a read through the
    pointer (the ``keep_hidden_args`` hint does the same).
    """
    from ..._mlir.dialects import llvm

    null = llvm.mlir_zero(llvm.PointerType.get())
    line = llvm.ConstantOp(_i(32), ir.IntegerAttr.get(_i(32), 0)).result
    unit = ir.UnitAttr.get()
    attrs = [ir.DictAttr.get({"llvm.nocapture": unit, "llvm.readnone": unit})] + [ir.DictAttr.get({})] * 4
    llvm.call_intrinsic(
        None, "llvm.var.annotation", [pointer, null, null, line, null], [], [], arg_attrs=ir.ArrayAttr.get(attrs)
    )


def _user_sgpr_pointer(intrinsic):
    from ..._mlir.dialects import llvm
    from ..numeric import Int64

    pointer = llvm.call_intrinsic(llvm.PointerType.get(4), intrinsic, [], [], [])
    _keep(pointer)
    return Int64(llvm.ptrtoint(_i(64), pointer))


@dsl_loc_tracing
def dispatch_ptr():
    """The address of the kernel's AQL dispatch packet, an ``fx.Int64`` (provisional name, unstable).

    The user SGPR pair ``.amdhsa_user_sgpr_dispatch_ptr`` enables, the first
    of the user SGPRs (``s[0:1]``); calling this enables it, and the argument
    segment pointer moves behind it. The packet holds the work-group sizes
    (16-bit, offsets 4, 6, 8) and the grid sizes (32-bit, offsets 12, 16,
    20). ``llvm.amdgcn.dispatch.ptr``.
    """
    return _user_sgpr_pointer("llvm.amdgcn.dispatch.ptr")


@dsl_loc_tracing
def queue_ptr():
    """The address of the HSA queue the kernel was dispatched to, an ``fx.Int64`` (provisional name, unstable).

    The user SGPR pair ``.amdhsa_user_sgpr_queue_ptr`` enables, behind the
    dispatch pointer; calling this enables it. ``llvm.amdgcn.queue.ptr``.
    """
    return _user_sgpr_pointer("llvm.amdgcn.queue.ptr")


@dsl_loc_tracing
def dispatch_id():
    """The 64-bit dispatch id, an ``fx.Int64`` (provisional name, unstable).

    The user SGPR pair ``.amdhsa_user_sgpr_dispatch_id`` enables, behind the
    argument segment pointer; calling this enables it. The id grows by one
    with each dispatch on the queue. ``llvm.amdgcn.dispatch.id``.
    """
    from ..._mlir.dialects import llvm
    from ..numeric import Int64

    value = llvm.call_intrinsic(_i(64), "llvm.amdgcn.dispatch.id", [], [], [])
    _keep(llvm.inttoptr(llvm.PointerType.get(), value))
    return Int64(value)


@dsl_loc_tracing
def workitem_id_packed():
    """``v0`` as the hardware loads it on gfx90a and later: ``x | y << 10 | z << 20`` (provisional name, unstable).

    The work-item ids x, y and z, 10 bits each, packed into one VGPR
    (``.amdhsa_system_vgpr_workitem_id 2``); for code that takes the packed
    word apart itself, as assembly does with ``v_bfe_u32 v1, v0, 10, 10``.
    LLVM reads the three ids from ``v0`` and packs them again (a few VALU
    instructions; it does not fold them back into ``v0``). Calling this
    enables all three ids.

    Returns:
        ``fx.Int32``.
    """
    from ..._mlir.dialects import llvm
    from ..numeric import Int32

    x, y, z = (Int32(llvm.call_intrinsic(_i(32), f"llvm.amdgcn.workitem.id.{d}", [], [], [])) for d in "xyz")
    return x | (y << 10) | (z << 20)


def _entry_block():
    op = ir.InsertionPoint.current.block.owner.operation
    while op is not None:
        if op.name == "gpu.func":
            return op.regions[0].blocks[0]
        op = op.parent
    raise ValueError("private_segment must be used inside a @flyc.kernel")


class PrivateSegment:
    """Scratch memory of one lane, declared by :func:`private_segment` (provisional, unstable).

    ``address`` is the lane's private address of byte 0. ``load`` and
    ``store`` access the bytes at ``offset`` from it: a Python ``int`` is the
    immediate offset of the instruction (``scratch_load_dword v, off, off
    offset:16``), a value is a per-lane address register
    (``scratch_load_dword v, v1, off``). Both lower to LLVM loads and stores
    of address space 5, which LLVM may combine, forward or reorder like any
    other private memory access; nothing outside the lane sees them.
    """

    def __init__(self, address, nbytes):
        self.address = address
        self.nbytes = nbytes

    def _pointer(self, offset):
        from ..._mlir.dialects import llvm

        if isinstance(offset, int) and not 0 <= offset < self.nbytes:
            raise ValueError(f"private segment offset {offset} is outside the {self.nbytes} declared bytes")
        return llvm.inttoptr(llvm.PointerType.get(5), (self.address + offset).ir_value())

    @dsl_loc_tracing
    def load(self, offset, type):
        """The value of DSL type ``type`` (or ``ir.Type``) at ``offset``."""
        from ..._mlir.dialects import llvm

        ir_type = type if isinstance(type, ir.Type) else type.ir_type
        value = llvm.load(ir_type, self._pointer(offset))
        return value if isinstance(type, ir.Type) else type(value)

    @dsl_loc_tracing
    def store(self, value, offset):
        """Store ``value`` (a DSL value or ``ir.Value``) at ``offset``."""
        from ..._mlir.dialects import llvm
        from ..typing import as_ir_value

        llvm.store(as_ir_value(value), self._pointer(offset))


@dsl_loc_tracing
def private_segment(nbytes, *, align=16):
    """Declare ``nbytes`` of scratch per lane and return it, a :class:`PrivateSegment` (provisional, unstable).

    The kernel's private segment: ``.amdhsa_private_segment_fixed_size``
    becomes at least ``nbytes`` (LLVM adds its own slots and rounds up)
    and ``.amdhsa_enable_private_segment`` is set, as
    in the assembly that declares it. It is one ``alloca`` at the kernel's
    entry; when it is the kernel's only stack object its address is 0, as
    the assembly's ``scratch_*`` offsets assume, and the offsets of
    ``load`` / ``store`` are relative to it in any case. Call it once, at the
    top of the kernel.

    ``fx.rocdl.mir`` cannot emit a ``scratch_*`` instruction (the instruction
    reads FLAT_SCRATCH implicitly, which a named instruction cannot take):
    write those lines as ``load`` / ``store``.

    Args:
        nbytes: Bytes per lane, a Python ``int`` > 0.
        align: Alignment of the segment in bytes.
    """
    from ..._mlir.dialects import llvm
    from ..numeric import Int32

    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes <= 0:
        raise ValueError(f"private_segment: nbytes must be an int > 0, got {nbytes!r}")
    with ir.InsertionPoint.at_block_begin(_entry_block()), ir.Location.unknown():
        one = llvm.ConstantOp(_i(32), ir.IntegerAttr.get(_i(32), 1)).result
        slot = llvm.AllocaOp(llvm.PointerType.get(5), one, llvm.ArrayType.get(_i(8), nbytes), alignment=align).result
        # The address escapes into the integer, so no pass splits the segment or turns it into registers;
        # the annotation keeps it when nothing reads the address.
        _keep(slot)
        address = llvm.ptrtoint(_i(32), slot)
    return PrivateSegment(Int32(address), nbytes)


@dsl_loc_tracing
def global_constant(data, *, align=16):
    """Define the bytes ``data`` as constant data in the kernel's code object; return its address (provisional).

    An internal constant global of address space 4 in the kernel's module,
    one per distinct ``data`` (a second call with the same bytes returns the
    same global). LLVM addresses it relative to the PC, ``s_getpc_b64
    s[0:1]; s_add_u32 s0, s0, sym@rel32@lo+4; s_addc_u32 s1, s1,
    sym@rel32@hi+12``: the form of assembly that reads data embedded in its
    code object, so such a read is this address plus the assembly's offset
    into the data. Unstable.

    Args:
        data: The bytes (``bytes`` or ``bytearray``), not empty.
        align: Alignment of the data in bytes.

    Returns:
        ``fx.Int64``, the address.
    """
    from ..._mlir.dialects import llvm
    from ...compiler.kernel_function import CompilationContext
    from ..numeric import Int64

    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError(f"global_constant: data must be non-empty bytes, got {type(data).__name__}")
    data = bytes(data)
    ctx = CompilationContext.get_current()
    if ctx is None or ctx.gpu_module_body is None:
        raise RuntimeError("global_constant can only be called inside a @flyc.kernel body")
    name = f"__fly_const_{hashlib.sha256(data + align.to_bytes(4, 'little')).hexdigest()[:16]}"
    body = ctx.gpu_module_body
    if not any(
        "sym_name" in op.operation.attributes and ir.StringAttr(op.operation.attributes["sym_name"]).value == name
        for op in body.operations
    ):
        with ir.InsertionPoint.at_block_begin(body), ir.Location.unknown():
            llvm.GlobalOp(
                llvm.ArrayType.get(_i(8), len(data)),
                name,
                ir.Attribute.parse("#llvm.linkage<internal>"),
                constant=True,
                value=ir.StringAttr.get(data),
                addr_space=4,
                alignment=align,
            )
    address = llvm.AddressOfOp(llvm.PointerType.get(4), name).result
    return Int64(llvm.ptrtoint(_i(64), address))
