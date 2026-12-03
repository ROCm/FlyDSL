# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Lane masks, EXEC and inactive lanes (provisional names, unstable).

For code that does with the lanes of a wave what assembly does with EXEC: run
a block on the lanes of a 64-bit lane mask, read EXEC, and read or write
lanes that are switched off. Every function here is one LLVM AMDGPU
intrinsic; none is in ``rocdl.__all__``.

What LLVM guarantees about inactive lanes (the pin, ``IntrinsicsAMDGPU.td``,
``SIWholeQuadMode.cpp``): outside whole-wave mode nothing. A value is defined
per lane, on the lanes that computed it; the register's other lanes are not
part of it, and the register allocator may hand them to anything. Inside
:func:`strict_wwm` every instruction that computes its operand, followed back
through operands and across blocks, runs with all lanes on: a lane that is
off computes the value it would have computed (a phi on that path is
undefined there). The way to give the inactive lanes a chosen value instead,
such as the value a register held before a branch, is :func:`set_inactive`,
which only has an effect inside :func:`strict_wwm` (outside it LLVM lowers it
to a copy).
"""

from ..._mlir import ir
from ..meta import dsl_loc_tracing

__all__ = ["exec_mask", "lane_in_mask", "set_inactive", "strict_wwm", "writelane"]


def _suffix(ty):
    """The overload suffix of an intrinsic for ``ty`` (``i32``, ``f32``, ``v2i32``, ``p1``)."""
    from ..._mlir.dialects import llvm

    if isinstance(ty, ir.IntegerType):
        return f"i{ty.width}"
    if isinstance(ty, ir.VectorType):
        return f"v{ty.shape[0]}{_suffix(ty.element_type)}"
    if isinstance(ty, llvm.PointerType):
        return f"p{ty.address_space}"
    for name, cls in (("f16", ir.F16Type), ("bf16", ir.BF16Type), ("f32", ir.F32Type), ("f64", ir.F64Type)):
        if isinstance(ty, cls):
            return name
    raise TypeError(f"no lane intrinsic for values of type {ty}")


def _raw(value, like=None):
    """``ir.Value`` of a DSL value; a Python number becomes a constant of ``like``'s type (else i32 / f32)."""
    from .. import arith
    from ..typing import as_ir_value

    if like is not None and isinstance(value, (bool, int, float)):
        return arith.unwrap(arith.constant(value, type=like.type))
    return as_ir_value(value)


def _wrap_like(value, result):
    """Give ``result`` the DSL type of ``value``: a ``Numeric`` or ``Vector`` stays one, an ``ir.Value`` stays raw."""
    from ..numeric import Numeric
    from ..typing import Vector

    if isinstance(value, Vector):
        return Vector(result)
    if isinstance(value, Numeric):
        return type(value)(result)
    if isinstance(value, (bool, int, float)):
        return Numeric.from_ir_type(result.type)(result)
    return result


def _call(name, result_type, operands):
    from ..._mlir.dialects import llvm

    return llvm.call_intrinsic(result_type, f"{name}.{_suffix(result_type)}", operands, [], [])


def _wave_size():
    from ...runtime.device import get_warp_size

    return get_warp_size()


def _mask_value(mask):
    """The ``i64`` (wave64) or ``i32`` (wave32) value of a lane mask, or an ``i1`` for a per-lane Boolean."""
    from ..._mlir.dialects import llvm
    from .. import arith

    if isinstance(mask, bool):
        raise TypeError("lane_in_mask: a Python bool is no lane mask; give an int with one bit per lane")
    if isinstance(mask, int):
        width = _wave_size()
        bits = mask & ((1 << width) - 1)
        signed = bits - (1 << width) if bits >> (width - 1) else bits
        return arith.unwrap(arith.constant(signed, type=ir.IntegerType.get_signless(width)))
    value = _raw(mask)
    ty = value.type
    if isinstance(ty, ir.VectorType):
        element = ty.element_type
        if ty.shape == [2] and isinstance(element, ir.IntegerType) and element.width == 32:
            return llvm.bitcast(ir.IntegerType.get_signless(64), value)
    if isinstance(ty, ir.IntegerType) and ty.width in (1, 32, 64):
        return value
    raise TypeError(
        f"lane_in_mask: a lane mask is an Int64 (wave64), an Int32 (wave32) or the two 32-bit words of an "
        f"SGPR pair as a 2-element Int32 vector; got a value of type {ty}"
    )


@dsl_loc_tracing
def lane_in_mask(mask):
    """This lane's bit of the lane mask ``mask``, a per-lane ``fx.Boolean`` (provisional name, unstable).

    ``if fx.rocdl.lane_in_mask(m):`` runs the block on the lanes of ``m``
    that are on: LLVM lowers it to the save-exec idiom, ``s_and_saveexec_b64
    s[..], m`` in front of the block and ``s_or_b64 exec, exec, s[..]``
    behind it (EXEC becomes EXEC & m). It is the ``if`` for a mask that
    assembly keeps in an SGPR pair, the result of a long compare, a carry or a
    mask computed by SALU instructions, written with ``fx.rocdl.mir``::

        m = fx.rocdl.mir("V_CMP_GT_I32_e64", s24, v2, type=fx.Int64)  # v_cmp_gt_i32_e64 s[2:3], s24, v2
        if fx.rocdl.lane_in_mask(m):                                   # s_and_saveexec_b64 s[..], s[2:3]
            ...

    An assembly block behind an explicit EXEC write, ``s_mov_b64 exec, m`` ...
    ``s_mov_b64 exec, saved``, is this ``if`` when ``m`` has no lane that
    EXEC has off, which holds for any mask a compare or a ``ballot`` computed
    under the current EXEC: lanes of ``m`` that are off stay off. A mask that
    switches lanes on can only feed values computed with all lanes on
    (:func:`strict_wwm`); a store on such lanes has no FlyDSL form.

    Args:
        mask: The lane mask, the same for every lane: an ``fx.Int64`` on a
            wave64 target (``fx.Int32`` on wave32), the two 32-bit words of an
            SGPR pair as an ``fx.Vector[fx.Int32, 2]`` (low word first), or a
            Python ``int``. A per-lane ``fx.Boolean`` (a compare result that
            is already one bit per lane) is returned as it is.

    Returns:
        ``fx.Boolean``. ``llvm.amdgcn.inverse.ballot``; a mask that differs
        between lanes is undefined behaviour in LLVM.
    """
    from ..._mlir.dialects import llvm
    from ..numeric import Boolean

    value = _mask_value(mask)
    if ir.IntegerType(value.type).width == 1:
        return mask if isinstance(mask, Boolean) else Boolean(value)
    width = ir.IntegerType(value.type).width
    i1 = ir.IntegerType.get_signless(1)
    return Boolean(llvm.call_intrinsic(i1, f"llvm.amdgcn.inverse.ballot.i{width}", [value], [], []))


@dsl_loc_tracing
def exec_mask():
    """EXEC as a value: the lanes that are on here (provisional name, unstable).

    ``llvm.amdgcn.ballot`` of ``true``: one bit per lane, set for the lanes
    that run this code (``s_mov_b64 s[..], exec``, or EXEC itself where it is
    read). Inside an ``if`` it is the mask of the ``if``; it is not the EXEC
    of a whole-wave computation (:func:`strict_wwm`).

    Returns:
        ``fx.Int64`` on a wave64 target, ``fx.Int32`` on wave32.
    """
    from ..._mlir.dialects import llvm
    from ..numeric import Int32, Int64

    width = _wave_size()
    true = _raw(True)
    result = llvm.call_intrinsic(ir.IntegerType.get_signless(width), f"llvm.amdgcn.ballot.i{width}", [true], [], [])
    return (Int64 if width == 64 else Int32)(result)


@dsl_loc_tracing
def strict_wwm(value):
    """``value`` computed in whole-wave mode, with every lane on (provisional name, unstable).

    ``llvm.amdgcn.strict.wwm``. Every instruction that computes ``value``,
    followed back through its operands and across blocks, runs with EXEC =
    all lanes (``s_or_saveexec_b64 s[..], -1`` ... ``s_mov_b64 exec, s[..]``),
    so DPP, ``readlane`` and cross-lane reads inside it see the lanes that are
    off. The result is the value of the lanes that are on.

    What a lane that is off holds inside it is the value it computes there,
    not what its register held before: an input from a phi (a value merged at
    a join, a loop-carried value) is undefined there, and a load in the chain
    runs on every lane. To give the lanes that are off the value the assembly
    relies on (the register's value before the branch, an identity for a
    reduction), pass the input through :func:`set_inactive`::

        old = tid + 100                                   # every lane, before the branch
        if tid < 32:
            new = tid * 2                                 # lanes 0..31
            # v_readlane_b32 s0, v1, 40 with lane 40 off: the 140 it held before the branch
            s = fx.rocdl.strict_wwm(fx.rocdl.readlane(fx.Int32.ir_type,
                                                      fx.rocdl.set_inactive(new, old), 40))

    Without ``set_inactive`` that read gives 80, lane 40's ``tid * 2``.

    Args:
        value: The value: a DSL numeric, a vector or an ``ir.Value`` of an
            integer, float or vector type.

    Returns:
        A value of the type of ``value``.
    """
    raw = _raw(value)
    return _wrap_like(value, _call("llvm.amdgcn.strict.wwm", raw.type, [raw]))


@dsl_loc_tracing
def set_inactive(value, inactive):
    """``value`` on the lanes that are on, ``inactive`` on the lanes that are off (provisional name, unstable).

    ``llvm.amdgcn.set.inactive``, lowered to ``v_cndmask_b32`` on the saved
    EXEC inside whole-wave mode. It has an effect only in the input of a
    :func:`strict_wwm`; elsewhere LLVM makes it a copy of ``value``.
    ``inactive`` is computed with every lane on, so a value computed before
    the branch (not a phi) is what each lane that is off computed then.

    Args:
        value: The value of the lanes that are on.
        inactive: The value of the lanes that are off: a value of the same
            type, or a Python number (a constant of that type).

    Returns:
        A value of the type of ``value``.
    """
    raw = _raw(value)
    other = _raw(inactive, like=raw)
    if other.type != raw.type:
        raise TypeError(f"set_inactive: inactive has type {other.type}, value {raw.type}")
    return _wrap_like(value, _call("llvm.amdgcn.set.inactive", raw.type, [raw, other]))


@dsl_loc_tracing
def writelane(value, lane, old):
    """``old`` with lane ``lane`` replaced by ``value`` (provisional name, unstable).

    ``llvm.amdgcn.writelane`` (``v_writelane_b32``, which writes the lane
    whether it is on or off). ``value`` and ``lane`` are the same for every
    lane. A lane that is off keeps what is written only inside the
    whole-wave computation that wrote it: read it there (a ``readlane`` in the
    same :func:`strict_wwm`). Behind the branch a lane that was off has the
    value of the path it took, whatever its register holds.

    Args:
        value: The value to write, the same for every lane.
        lane: The lane, an ``fx.Int32`` or a Python ``int``, the same for
            every lane.
        old: The value of every other lane; it gives the type.

    Returns:
        A value of the type of ``old``.
    """
    raw_old = _raw(old)
    raw_value = _raw(value, like=raw_old)
    if raw_value.type != raw_old.type:
        raise TypeError(f"writelane: value has type {raw_value.type}, old {raw_old.type}")
    raw_lane = _raw(lane)
    return _wrap_like(old, _call("llvm.amdgcn.writelane", raw_old.type, [raw_value, raw_lane, raw_old]))
