# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""M0 written by manual code for a load into LDS: ``fx.rocdl.write_m0`` and the check of ``fx.copy(m0=)``."""

import math
import warnings

from ..meta import capture_user_location, dsl_loc_tracing

__all__ = ["write_m0"]

# The LDS copy atoms are the ones whose state has the field ``m0``.
_LDS_COPY = "buffer_copy_lds<"

_NOT_LDS = (
    "fx.copy(m0=): {atom} does not load into LDS and reads no M0. fix: drop m0=, or use "
    "fx.rocdl.BufferCopyLDS32b() / BufferCopyLDS128b()"
)
_OTHER_DST = "fx.copy(m0=): dst is not the value given to fx.rocdl.write_m0(). fix: pass the same dst to both calls"
_UNUSED = (
    "fx.rocdl.write_m0(): the value is used by no fx.copy(m0=), so the M0 write is dropped. fix: pass it as m0=, "
    "or remove the call"
)
_NOT_VIEW = (
    "fx.rocdl.write_m0(dst): dst is not a view of LDS memory. fix: pass the view the copy writes to, for example "
    "fx.slice(lds_tile, (None, k))"
)
_SPANS = (
    "fx.rocdl.write_m0(dst): the fx.copy that reads it is {calls} atom calls over dst, each a load into LDS at an "
    "address of its own, and M0 holds one. fix: write one fx.copy per atom, each with fx.rocdl.write_m0() of its "
    "own slice of one atom (dst[None, i]), or drop m0="
)
_NOT_WRITTEN = (
    "fx.copy(m0=): the value is not one that fx.rocdl.write_m0() returned. fix: pass the value of write_m0(dst) "
    "as m0=, or drop m0="
)


def _writes() -> list:
    """``[(value, dst, op or None)]`` (``None``: nothing written, the code is compiled "auto") of the
    ``write_m0`` calls of the kernel being traced."""
    from ..region import _active

    if getattr(_active, "m0_writes", None) is None:
        _active.m0_writes = []
    return _active.m0_writes


def _source_error(message, loc) -> Exception:
    """The compile error ``message`` at the source frames of the MLIR location ``loc``."""
    from ...compiler.diagnostics import DiagRecord, DSLCompileError, location_chain

    record = DiagRecord(message, [frame for frame in location_chain(loc) if frame.filename and frame.line])
    return DSLCompileError(message, diagnostics=[record])


def _pointer(dst):
    # A view made by fx.make_view has no .ptr: its iterator is the pointer.
    from .. import primitive

    return dst.ptr if hasattr(dst, "ptr") else primitive.get_iter(dst)


@dsl_loc_tracing
def write_m0(dst):
    """Write the LDS address of ``dst`` into M0 here; return the value for ``fx.copy(..., m0=)``.

    Only in manual code: a ``mode="manual"`` region, or a kernel with the
    compile hint ``region_mode="manual"`` outside its ``"auto"`` regions. Pass
    the returned value only as ``m0=``, unchanged, of the ``fx.copy`` of a load
    into LDS whose ``dst`` is the same object as the ``dst`` given here. In code
    written ``"manual"`` that a switch compiles ``"auto"``, nothing is written
    and the copy writes M0 itself, as without ``m0=``.

    Args:
        dst: The view of LDS memory the copy that reads M0 writes to (an ``fx.slice`` or
            ``fx.make_view`` result), not an element of it. It holds one atom of the
            copy: a copy of several atoms is several loads, each at its own address,
            and M0 holds one, so that is refused.

    Returns:
        An ``Int32``: the M0 write, for ``m0=``.
    """
    from ..._mlir import ir
    from ..._mlir.dialects.fly import AddressSpace, MemRefType
    from .. import primitive
    from ..numeric import Int32
    from ..region import manual_code
    from ..typing import address_space_from_attr, as_ir_value
    from .mir import _ods

    manual = manual_code(
        "fx.rocdl.write_m0()", "move the call into the manual region, or drop it and call fx.copy() without m0="
    )
    target = as_ir_value(dst)
    # M0 holds an LDS address: an element (a number) or a view of other memory has none.
    if not (
        isinstance(target, ir.Value)
        and isinstance(target.type, MemRefType)
        and address_space_from_attr(target.type.address_space) == AddressSpace.Shared
    ):
        raise _source_error(_NOT_VIEW, capture_user_location())
    address = as_ir_value(Int32(primitive.ptrtoint(_pointer(dst))))
    if not manual:
        # The compiler's order, so the compiler's M0 write: the copy takes the address itself, the pointer of
        # its dst again, and the compiler writes M0 in front of the load as it does without m0=.
        _writes().append((address, target, None))
        return Int32(address)
    i32 = ir.IntegerType.get_signless(32)
    props = ir.ArrayAttr.get([ir.StringAttr.get("def1=m0")])
    # Kept: an M0 write moved or merged by the compiler would no longer be where it is written.
    value = _ods("fly_mir_se")([i32], "S_MOV_B32", [address], keep=True, props=props)
    _writes().append((value, target, value.owner))
    return Int32(value)


def _atom_name(atom) -> str:
    return str(atom.type)


def _static_size(shape):
    """The number of elements of the static ``IntTupleType`` ``shape``; ``None`` where a mode is dynamic."""
    if shape.is_leaf:
        return shape.static_value if shape.is_static else None
    sizes = [_static_size(shape.at(i)) for i in range(shape.rank)]
    return None if None in sizes else math.prod(sizes)


def _atom_calls(atom, dst):
    """How many atom calls a ``fx.copy`` of ``atom`` writes ``dst`` with; ``None`` where a size is not static."""
    from ..._mlir.dialects.fly import ComposedLayoutType, CopyAtomType, LayoutType, MemRefType

    layout = MemRefType(dst.type).layout
    # A swizzled view: the outer layout takes the coordinates of the copy, the inner one only moves addresses.
    while layout.typeid == ComposedLayoutType.static_typeid:
        layout = ComposedLayoutType(layout).outer
    values = _static_size(LayoutType(CopyAtomType(atom.type).tv_layout_dst).shape.at(1))
    size = _static_size(LayoutType(layout).shape)
    return None if not values or size is None else size // values


def _copies(state_op):
    """The ``fly.copy`` ops that take the atom ``state_op`` makes, through further state of the atom."""
    for use in state_op.result.uses:
        user = use.owner
        if user.name == "fly.atom.set_value":
            yield from _copies(user)
        elif user.name == "fly.copy":
            yield user


def check_writes(states, writes) -> None:
    """Check the ``m0=`` of the kernel just traced against its ``write_m0`` calls.

    ``states`` are the kernel's ``fly.atom.set_value`` ops of the field ``m0``,
    one per ``fx.copy(m0=)``; ``writes`` are what :func:`_writes` held. Raises the error of the first ``fx.copy(m0=)`` whose value is not a
    ``write_m0`` result, whose atom reads no M0, or whose copy has another
    ``dst``; drops, with a ``RegionWarning``, a write that no copy reads.
    """
    from ..._mlir import ir
    from ...compiler.diagnostics import location_chain
    from ...compiler.region_report import RegionWarning

    same = ir.Value.__eq__
    read = [0] * len(writes)
    for state in states:
        value = state.operands[1]
        # By identity: a value computed from the write is an address of its own, which the load would take.
        index = next((i for i, (written, _, _) in enumerate(writes) if same(written, value)), None)
        if index is None:
            raise _source_error(_NOT_WRITTEN, state.location)
        atom = state.operands[0]
        if _LDS_COPY not in _atom_name(atom):
            raise _source_error(_NOT_LDS.format(atom=_atom_name(atom)), state.location)
        _, dst, op = writes[index]
        for copy in _copies(state):
            # Two slices of one tensor are two values: the check is by identity, as the text says.
            if not same(copy.operands[2], dst):
                raise _source_error(_OTHER_DST, copy.location)
            # Every atom call of the copy would read the one address: all but the first load to the wrong place.
            calls = _atom_calls(atom, dst)
            if calls and calls > 1:
                raise _source_error(_SPANS.format(calls=calls), copy.location)
            read[index] += 1
    for (value, _, op), copies in zip(writes, read):
        if copies or op is None:
            continue
        frames = location_chain(op.location)
        file, line = (frames[0].filename, frames[0].line) if frames else ("<unknown>", 0)
        warnings.warn_explicit(RegionWarning(_UNUSED), RegionWarning, file, line)
        # Kept and unread, the write is refused by the compiler: its readers take the address itself.
        value.replace_all_uses_with(op.operands[0])
        op.erase()
