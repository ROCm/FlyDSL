# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: I001

"""Integer and floating-point arithmetic: minimum and maximum, ceiling division, fast-math flags and rounding modes.

Usage::

    import flydsl.expr as fx

    m = fx.max(a, b, 0.0)
    n = fx.ceildiv(size, 64)
    with fx.fastmath("fast"):
        y = a * b + c
"""

from __future__ import annotations

import builtins
import math as _math
from typing import TYPE_CHECKING

from .._mlir import ir
from .._mlir.dialects.arith import *
from .._mlir.dialects import arith
from .math import dsl_math_wrap_result
from .meta import dsl_loc_tracing
from .utils.arith import (  # noqa: F401
    ArithValue,
    _to_raw,
    andi,
    constant,
    constant_vector,
    fastmath,
    index,
    index_cast,
    int_to_fp,
    select,
    shli,
    sitofp,
    trunc_f,
    unwrap,
    xori,
    resolve_fastmath,
)
from .typing import as_ir_value

if TYPE_CHECKING:
    from .numeric import Float, Integer, Numeric
    from .typing import NumericOrVectorT, Vector

__all__ = [
    "constant_vector",  # Deprecated: will be removed in a future release
    "index_cast",  # Deprecated: will be removed in a future release
    # Enums
    "FastMathFlags",
    "RoundingMode",
    # Fastmath context
    "fastmath",
    # Binary ops
    "cmpi",
    "cmpf",
    "max",
    "min",
    "maxnumf",
    "minnumf",
    "maximumf",
    "minimumf",
    "ceildiv",
    "shrui",
]


@dsl_loc_tracing
def cmpi(
    predicate,
    lhs: Integer | Vector,
    rhs: Integer | Vector,
):
    """Compare integers ``lhs`` and ``rhs`` by ``predicate`` (it sets signedness); return raw ``i1``, or a ``Boolean`` vector.

    The result is a raw ``i1`` ``ir.Value`` for scalars and a ``Boolean`` ``Vector`` for vectors. Both operands
    must have the same type; a Python int becomes an ``Int32``.

    Args:
        predicate: ``arith.CmpIPredicate`` (e.g., ``eq``, ``slt``, ``uge``).
        lhs: Left-hand operand.
        rhs: Right-hand operand.

    :prefer: the comparison operators (``a < b``), which return ``Boolean`` values.
    """
    return arith.cmpi(predicate, as_ir_value(lhs), as_ir_value(rhs))


@dsl_loc_tracing
def cmpf(
    predicate,
    lhs: Float | Vector,
    rhs: Float | Vector,
    **kwargs,
):
    """Compare floats ``lhs`` and ``rhs`` by an ordered or unordered ``predicate``; return raw ``i1``, or a ``Boolean`` vector.

    The result is a raw ``i1`` ``ir.Value`` for scalars and a ``Boolean`` ``Vector`` for vectors. Both operands
    must have the same type; a Python float becomes a ``Float32``. Fast-math flags are taken only from a
    ``fastmath=`` keyword, not from an enclosing ``fastmath(...)`` block; extra keyword arguments are passed to the
    MLIR op builder.

    Args:
        predicate: ``arith.CmpFPredicate`` (e.g., ``olt``, ``oeq``, ``une``).
        lhs: Left-hand operand.
        rhs: Right-hand operand.

    :prefer: the comparison operators (``a < b``), which return ``Boolean`` values.
    """
    return arith.cmpf(predicate, as_ir_value(lhs), as_ir_value(rhs), **kwargs)


def _flatten_extreme_operands(operands):
    flat = []
    for operand in operands:
        if isinstance(operand, (list, tuple)):
            flat.extend(_flatten_extreme_operands(operand))
        else:
            flat.append(operand)
    return flat


def _normalize_typed_operand(value, operation):
    from .numeric import Numeric, as_numeric
    from .typing import Vector

    if isinstance(value, (Numeric, Vector)):
        return value
    if isinstance(value, ir.Value):
        try:
            if isinstance(value.type, ir.VectorType):
                return Vector(value)
            return Numeric.from_ir_type(value.type)(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise TypeError(f"{operation} does not support raw value type {value.type}") from exc
    if isinstance(value, (bool, int, float)):
        return as_numeric(value)
    raise TypeError(f"{operation} expects Numeric, Vector, ir.Value, or a numeric literal, got {type(value).__name__}")


def _validated_operand_dtype(dtype, operation, *, bool_widen, integer_only):
    from .numeric import BFloat16, Boolean, Float16, Float32, Float64, Index, Int32

    if dtype is Index:
        raise TypeError(f"{operation} does not support Index; cast to an explicit-width integer type")
    if dtype is Boolean:
        if not bool_widen:
            raise TypeError(f"{operation} does not support Boolean operands")
        return Int32
    if integer_only and not dtype.is_integer:
        raise TypeError(f"{operation} requires integer operands, got {dtype.__name__}")
    if dtype.is_float and dtype not in (Float16, BFloat16, Float32, Float64):
        raise TypeError(f"{operation} does not support narrow storage float {dtype.__name__}")
    return dtype


def _resolve_typed_operands(values, operation, *, bool_widen=False, integer_only=False):
    from .numeric import Numeric, _resolve_numeric_type
    from .typing import Vector

    normalized = [_normalize_typed_operand(value, operation) for value in values]
    dtypes = []
    for value in normalized:
        dtype = value.dtype if isinstance(value, Vector) else type(value)
        dtypes.append(
            _validated_operand_dtype(
                dtype,
                operation,
                bool_widen=bool_widen,
                integer_only=integer_only,
            )
        )

    common_dtype = dtypes[0]
    for dtype in dtypes[1:]:
        common_dtype = _resolve_numeric_type(common_dtype, dtype)
    if integer_only and not common_dtype.is_integer:
        raise TypeError(f"{operation} requires integer operands, got {common_dtype.__name__}")

    result_shape = None
    for value in normalized:
        if isinstance(value, Vector):
            result_shape = (
                value.shape if result_shape is None else Vector._infer_broadcast_shape(result_shape, value.shape)
            )

    prepared = []
    for value, dtype in zip(normalized, dtypes, strict=True):
        if isinstance(value, Vector):
            item = value if value.dtype is dtype else value.to(dtype)
            item = item if item.dtype is common_dtype else item.to(common_dtype)
            if item.shape != result_shape:
                item = item.broadcast_to(result_shape)
        else:
            item = value if type(value) is dtype else value.to(dtype)
            item = item if type(item) is common_dtype else item.to(common_dtype)
            if result_shape is not None:
                item = Vector.filled(result_shape, item, common_dtype)
        prepared.append(item)

    all_static = result_shape is None and all(isinstance(value, Numeric) and value.is_static() for value in prepared)
    return prepared, common_dtype, result_shape, all_static


def _wrap_typed_result(result, dtype, shape):
    if shape is None:
        return dtype(result)
    from .typing import Vector

    return Vector(result, shape, dtype)


def _fold_float_extreme(lhs, rhs, is_max):
    if _math.isnan(lhs) or _math.isnan(rhs):
        return float("nan")
    if lhs == 0.0 and rhs == 0.0:
        lhs_negative = _math.copysign(1.0, lhs) < 0.0
        rhs_negative = _math.copysign(1.0, rhs) < 0.0
        if is_max:
            return -0.0 if lhs_negative and rhs_negative else 0.0
        return -0.0 if lhs_negative or rhs_negative else 0.0
    return builtins.max(lhs, rhs) if is_max else builtins.min(lhs, rhs)


def _fold_float_extreme_num(lhs, rhs, is_max):
    if _math.isnan(lhs):
        return rhs
    if _math.isnan(rhs):
        return lhs
    return _fold_float_extreme(lhs, rhs, is_max)


def _extreme(is_max, operands, *, fastmath=None, propagate_nan=True):
    operands = _flatten_extreme_operands(operands)
    if not operands:
        name = "max" if is_max else "min"
        raise ValueError(f"fx.{name} requires at least one operand")

    prepared, dtype, shape, all_static = _resolve_typed_operands(
        operands,
        "max" if is_max else "min",
        bool_widen=True,
    )
    if len(prepared) == 1:
        return prepared[0]

    if all_static:
        result = prepared[0].value
        for operand in prepared[1:]:
            if dtype.is_float:
                fold = _fold_float_extreme if propagate_nan else _fold_float_extreme_num
                result = fold(result, operand.value, is_max)
            else:
                result = builtins.max(result, operand.value) if is_max else builtins.min(result, operand.value)
        return dtype(result)

    lhs = as_ir_value(prepared[0])
    if dtype.is_float:
        if propagate_nan:
            op = arith.maximumf if is_max else arith.minimumf
        else:
            op = arith.maxnumf if is_max else arith.minnumf
        fastmath = resolve_fastmath(fastmath)
        for operand in prepared[1:]:
            lhs = op(lhs, as_ir_value(operand), fastmath=fastmath)
    else:
        if dtype.signed:
            op = arith.maxsi if is_max else arith.minsi
        else:
            op = arith.maxui if is_max else arith.minui
        for operand in prepared[1:]:
            lhs = op(lhs, as_ir_value(operand))
    return _wrap_typed_result(lhs, dtype, shape)


@dsl_loc_tracing
def max(
    *operands: Numeric | Vector,
    fastmath: str | FastMathFlags | None = None,
    propagate_nan: bool = True,
) -> Numeric | Vector:
    """Return the largest ``operands`` in their promoted type; a NaN wins unless ``propagate_nan=False``; static inputs
    fold.

    Nested lists or tuples of operands are flattened, ``Vector`` operands broadcast, and when every operand is
    static the result is a static value computed at trace time. ``Boolean`` operands widen to ``Int32``; ``Index``
    and floats narrower than 16 bits are rejected. Floating-point operands use ``arith.maximumf``, which returns
    NaN if any operand is NaN, or with ``propagate_nan=False`` ``arith.maxnumf``, which ignores a NaN operand like libm
    ``fmax``. Signed and unsigned integers use ``arith.maxsi`` and ``arith.maxui`` and ignore ``propagate_nan``.
    """
    return _extreme(True, operands, fastmath=fastmath, propagate_nan=propagate_nan)


@dsl_loc_tracing
def min(
    *operands: Numeric | Vector,
    fastmath: str | FastMathFlags | None = None,
    propagate_nan: bool = True,
) -> Numeric | Vector:
    """Return the smallest ``operands`` in their promoted type; a NaN wins unless ``propagate_nan=False``; static inputs
    fold.

    Nested lists or tuples of operands are flattened, ``Vector`` operands broadcast, and when every operand is
    static the result is a static value computed at trace time. ``Boolean`` operands widen to ``Int32``; ``Index``
    and floats narrower than 16 bits are rejected. Floating-point operands use ``arith.minimumf``, which returns
    NaN if any operand is NaN, or with ``propagate_nan=False`` ``arith.minnumf``, which ignores a NaN operand like libm
    ``fmin``. Signed and unsigned integers use ``arith.minsi`` and ``arith.minui`` and ignore ``propagate_nan``.
    """
    return _extreme(False, operands, fastmath=fastmath, propagate_nan=propagate_nan)


@dsl_loc_tracing
def ceildiv(
    lhs: Integer | Vector,
    rhs: Integer | Vector,
) -> Integer | Vector:
    """Return integer ``lhs / rhs`` rounded toward positive infinity, in the promoted type; static inputs fold.

    When both operands are static the quotient is computed at trace time, and a zero divisor raises
    ``ZeroDivisionError``. The operation dispatches to ``arith.ceildivsi`` or ``arith.ceildivui`` from
    the promoted operand signedness. It is distinct from the layout/int-tuple
    :func:`flydsl.expr.ceil_div` API.
    """
    prepared, dtype, shape, all_static = _resolve_typed_operands(
        (lhs, rhs),
        "ceildiv",
        integer_only=True,
    )
    lhs, rhs = prepared
    if all_static:
        if rhs.value == 0:
            raise ZeroDivisionError("fx.ceildiv division by zero")
        if dtype.signed and lhs.value == -(1 << (dtype.width - 1)) and rhs.value == -1:
            raise OverflowError("fx.ceildiv signed division overflow")
        return dtype(-(-lhs.value // rhs.value))

    op = arith.ceildivsi if dtype.signed else arith.ceildivui
    result = op(as_ir_value(lhs), as_ir_value(rhs))
    return _wrap_typed_result(result, dtype, shape)


@dsl_loc_tracing
@dsl_math_wrap_result
def maxnumf(
    a: NumericOrVectorT,
    b: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the larger of floats ``a`` and ``b``, ignoring a NaN operand (libm ``fmax``), elementwise for vectors.

    Same as ``fx.max(a, b, propagate_nan=False)``.

    :prefer: ``fx.max``; one function for both NaN rules; this one is ``propagate_nan=False``
    """
    return arith.maxnumf(as_ir_value(a), as_ir_value(b), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def minnumf(
    a: NumericOrVectorT,
    b: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the smaller of floats ``a`` and ``b``, ignoring a NaN operand (libm ``fmin``), elementwise for vectors.

    Same as ``fx.min(a, b, propagate_nan=False)``.

    :prefer: ``fx.min``; one function for both NaN rules; this one is ``propagate_nan=False``
    """
    return arith.minnumf(as_ir_value(a), as_ir_value(b), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def maximumf(
    a: NumericOrVectorT,
    b: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the larger of floats ``a`` and ``b``, NaN if either is NaN, elementwise for vectors.

    Same as ``fx.max(a, b)``.

    :prefer: ``fx.max``; one function for both NaN rules; this one is ``propagate_nan=True``
    """
    return arith.maximumf(as_ir_value(a), as_ir_value(b), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def minimumf(
    a: NumericOrVectorT,
    b: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the smaller of floats ``a`` and ``b``, NaN if either is NaN, elementwise for vectors.

    Same as ``fx.min(a, b)``.

    :prefer: ``fx.min``; one function for both NaN rules; this one is ``propagate_nan=True``
    """
    return arith.minimumf(as_ir_value(a), as_ir_value(b), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result(preserve_numeric_type=True)
def shrui(
    value: NumericOrVectorT,
    amount: NumericOrVectorT,
    *,
    is_exact: bool | None = None,
) -> NumericOrVectorT:
    """Shift ``value`` right by ``amount`` bits filling with zeros, keeping its type; ``>>`` sign-fills signed values.

    ``is_exact=True`` asserts that no set bit is shifted out; the result is undefined (poison) otherwise. For a logical
    shift of a signed value, bitcast it to the unsigned type and use ``>>``.

    :prefer: ``Integer.__rshift__``, ``Vector.__rshift__``; ``>>`` zero-fills unsigned and sign-fills signed types
    """
    return arith.shrui(as_ir_value(value), as_ir_value(amount), is_exact=is_exact)
