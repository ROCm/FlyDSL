# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Elementwise math functions on DSL scalars and vectors: exponentials, logarithms, trigonometry, rounding, bit counts.

Usage::

    import flydsl.expr as fx

    y = fx.exp(x)
    y = fx.sqrt(x, fastmath="fast")
    y = fx.fma(a, b, c)
    pred = fx.isnan(x)
"""

from __future__ import annotations

import inspect
from functools import wraps
from typing import TYPE_CHECKING, overload

from .._mlir import ir
from .._mlir.dialects import math
from .meta import dsl_loc_tracing
from .numeric import Numeric
from .typing import as_ir_value
from .utils.arith import current_fastmath

if TYPE_CHECKING:
    from typing import Callable, ParamSpec, TypeVar

    from .._mlir.dialects.arith import FastMathFlags
    from .numeric import Boolean, Float, Integer
    from .typing import NumericOrVectorT, Vector

    _P = ParamSpec("_P")
    _R = TypeVar("_R")

__all__ = [
    "absf",
    "ceil",
    "floor",
    "trunc",
    "round",
    "roundeven",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    "sqrt",
    "rsqrt",
    "cbrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "erf",
    "erfc",
    "sincos",
    "absi",
    "ctlz",
    "cttz",
    "ctpop",
    "powf",
    "fpowi",
    "ipowi",
    "atan2",
    "copysign",
    "fma",
    "clampf",
    "isnan",
    "isinf",
    "isfinite",
    "isnormal",
]


@overload
def dsl_math_wrap_result(fn: Callable[_P, _R]) -> Callable[_P, _R]: ...
@overload
def dsl_math_wrap_result(
    fn: None = None,
    *,
    exemplar: str | None = None,
    preserve_numeric_type: bool = False,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...
def dsl_math_wrap_result(fn=None, *, exemplar=None, preserve_numeric_type=False):
    """Wrap raw builder results back into DSL ``Numeric`` / ``Vector`` values.

    The DSL type of the result is shaped after an *exemplar* operand:

    - ``exemplar=None`` (default): the first positional argument is the
      exemplar. This fits the ``x``-first math builders (``exp(x)``, ...).
    - ``exemplar="<name>"``: the argument bound to that parameter name is the
      exemplar. Use this for builders whose first argument is not the operand,
      e.g. ``cmpi(predicate, lhs, rhs)`` -> ``exemplar="lhs"``.
    - ``preserve_numeric_type=True``: preserve the exemplar's exact DSL scalar
      type or vector dtype. Use this for same-type operations whose MLIR result
      does not encode DSL metadata such as integer signedness.

    The decorated function is annotated with the wrapped result type, which the
    typed overloads pass through to static checkers.

    :meta private:
    """
    if fn is None:
        return lambda f: dsl_math_wrap_result(
            f,
            exemplar=exemplar,
            preserve_numeric_type=preserve_numeric_type,
        )

    sig = inspect.signature(fn)
    accepts_fastmath = "fastmath" in sig.parameters

    @wraps(fn)
    def wrapper(*args, **kwargs):
        from .typing import Vector

        if accepts_fastmath and kwargs.get("fastmath") is None:
            ambient = current_fastmath()
            if ambient is not None:
                kwargs["fastmath"] = ambient

        if exemplar is None:
            first = args[0] if args else None
        else:
            try:
                bound = sig.bind_partial(*args, **kwargs)
                first = bound.arguments.get(exemplar)
            except TypeError:
                first = kwargs.get(exemplar)
        is_vector = isinstance(first, Vector)
        is_numeric = isinstance(first, Numeric)

        result = fn(*args, **kwargs)

        if not (is_vector or is_numeric):
            return tuple(result) if not isinstance(result, ir.Value) and hasattr(result, "__iter__") else result

        def dsl_wrap(value):
            if not isinstance(value, ir.Value):
                return value
            if is_vector:
                if preserve_numeric_type:
                    return Vector(value, first.shape, first.dtype)
                elem_dtype = Numeric.from_ir_type(ir.VectorType(value.type).element_type)
                return Vector(value, first.shape, elem_dtype)
            if preserve_numeric_type:
                return type(first)(value)
            return Numeric.from_ir_type(value.type)(value)

        if isinstance(result, ir.Value):
            return dsl_wrap(result)
        return tuple(dsl_wrap(r) for r in result)

    return wrapper


# ---------------------------------------------------------------------------
# Unary float ops
# ---------------------------------------------------------------------------


@dsl_loc_tracing
@dsl_math_wrap_result
def absf(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the absolute value of floating-point ``x``.

    :prefer: ``fx.Numeric.__abs__``, ``fx.Vector.__abs__``; ``abs()`` picks the float or integer form from the type
    """
    return math.absf(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def ceil(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``x`` rounded up (toward +inf) to an integral value."""
    return math.ceil(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def floor(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``x`` rounded down (toward -inf) to an integral value."""
    return math.floor(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def trunc(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``x`` rounded toward zero to an integral value."""
    return math.trunc(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def round(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``x`` rounded to the nearest integral value, halfway cases away from zero."""
    return math.round(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def roundeven(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``x`` rounded to the nearest integral value, halfway cases to even."""
    return math.roundeven(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def exp(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``e ** x``."""
    return math.exp(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def exp2(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``2 ** x``."""
    return math.exp2(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def expm1(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``e ** x - 1``, accurate for ``x`` near zero."""
    return math.expm1(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def log(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the natural logarithm of ``x``."""
    return math.log(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def log2(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the base-2 logarithm of ``x``."""
    return math.log2(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def log10(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the base-10 logarithm of ``x``."""
    return math.log10(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def log1p(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``log(1 + x)``, accurate for ``x`` near zero."""
    return math.log1p(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def sqrt(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the square root of ``x``."""
    return math.sqrt(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def rsqrt(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``1 / sqrt(x)``."""
    return math.rsqrt(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def cbrt(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the cube root of ``x``."""
    return math.cbrt(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def sin(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the sine of ``x`` (radians)."""
    return math.sin(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def cos(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the cosine of ``x`` (radians)."""
    return math.cos(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def tan(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the tangent of ``x`` (radians)."""
    return math.tan(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def asin(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the arc sine of ``x`` in radians."""
    return math.asin(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def acos(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the arc cosine of ``x`` in radians."""
    return math.acos(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def atan(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the arc tangent of ``x`` in radians."""
    return math.atan(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def sinh(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the hyperbolic sine of ``x``."""
    return math.sinh(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def cosh(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the hyperbolic cosine of ``x``."""
    return math.cosh(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def tanh(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the hyperbolic tangent of ``x``."""
    return math.tanh(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def asinh(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the inverse hyperbolic sine of ``x``."""
    return math.asinh(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def acosh(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the inverse hyperbolic cosine of ``x``."""
    return math.acosh(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def atanh(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the inverse hyperbolic tangent of ``x``."""
    return math.atanh(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def erf(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the error function of ``x``."""
    return math.erf(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def erfc(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the complementary error function ``1 - erf(x)``."""
    return math.erfc(as_ir_value(x), fastmath=fastmath)


# ---------------------------------------------------------------------------
# Multi-result unary float ops
# ---------------------------------------------------------------------------


@dsl_loc_tracing
@dsl_math_wrap_result
def sincos(
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> tuple[NumericOrVectorT, NumericOrVectorT]:
    """Return ``(sin(x), cos(x))`` (radians) computed together."""
    return math.sincos(as_ir_value(x), fastmath=fastmath)


# ---------------------------------------------------------------------------
# Unary integer ops
# ---------------------------------------------------------------------------


@dsl_loc_tracing
@dsl_math_wrap_result
def absi(x: Integer | Vector) -> Integer | Vector:
    """Return the absolute value of integer ``x`` as the signed type of its width.

    :prefer: ``fx.Numeric.__abs__``, ``fx.Vector.__abs__``; ``abs()`` picks the float or integer form from the type
    """
    return math.absi(as_ir_value(x))


@dsl_loc_tracing
@dsl_math_wrap_result
def ctlz(x: Integer | Vector) -> Integer | Vector:
    """Return the number of leading zero bits of integer ``x`` as the signed type of its width."""
    return math.ctlz(as_ir_value(x))


@dsl_loc_tracing
@dsl_math_wrap_result
def cttz(x: Integer | Vector) -> Integer | Vector:
    """Return the number of trailing zero bits of integer ``x`` as the signed type of its width."""
    return math.cttz(as_ir_value(x))


@dsl_loc_tracing
@dsl_math_wrap_result
def ctpop(x: Integer | Vector) -> Integer | Vector:
    """Return the number of one bits of integer ``x`` as the signed type of its width."""
    return math.ctpop(as_ir_value(x))


# ---------------------------------------------------------------------------
# Binary ops
# ---------------------------------------------------------------------------


@dsl_loc_tracing
@dsl_math_wrap_result
def powf(
    base: NumericOrVectorT,
    exp: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``base ** exp`` for floating-point values.

    :prefer: ``fx.Numeric.__pow__``, ``fx.Vector.__pow__``; ``**`` gives powf for floats and ipowi for integers
    """
    return math.powf(as_ir_value(base), as_ir_value(exp), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def fpowi(
    base: NumericOrVectorT,
    exp: Integer | Vector,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return floating-point ``base`` raised to the integer power ``exp`` (of any width)."""
    return math.fpowi(as_ir_value(base), as_ir_value(exp), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def ipowi(
    base: Integer | Vector,
    exp: Integer | Vector,
) -> Integer | Vector:
    """Return ``base ** exp`` for integers of the same type, as the signed type of that width.

    :prefer: ``fx.Numeric.__pow__``, ``fx.Vector.__pow__``; ``**`` gives powf for floats and ipowi for integers
    """
    return math.ipowi(as_ir_value(base), as_ir_value(exp))


@dsl_loc_tracing
@dsl_math_wrap_result
def atan2(
    y: NumericOrVectorT,
    x: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return the arc tangent of ``y / x`` in radians, in the quadrant given by both signs."""
    return math.atan2(as_ir_value(y), as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def copysign(
    mag: NumericOrVectorT,
    sign: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``mag`` with the sign of ``sign``."""
    return math.copysign(as_ir_value(mag), as_ir_value(sign), fastmath=fastmath)


# ---------------------------------------------------------------------------
# Ternary ops
# ---------------------------------------------------------------------------


@dsl_loc_tracing
@dsl_math_wrap_result
def fma(
    a: NumericOrVectorT,
    b: NumericOrVectorT,
    c: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
    **kwargs,
) -> NumericOrVectorT:
    """Return ``a * b + c`` rounded once (fused multiply-add)."""
    return math.fma(as_ir_value(a), as_ir_value(b), as_ir_value(c), fastmath=fastmath, **kwargs)


@dsl_loc_tracing
@dsl_math_wrap_result
def clampf(
    x: NumericOrVectorT,
    lo: NumericOrVectorT,
    hi: NumericOrVectorT,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> NumericOrVectorT:
    """Return ``x`` clamped to ``[lo, hi]``."""
    return math.clampf(as_ir_value(x), as_ir_value(lo), as_ir_value(hi), fastmath=fastmath)


# ---------------------------------------------------------------------------
# Predicates :: Float -> Boolean
# ---------------------------------------------------------------------------


@dsl_loc_tracing
@dsl_math_wrap_result
def isnan(
    x: Float | Vector,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> Boolean | Vector:
    """Return whether ``x`` is NaN."""
    return math.isnan(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def isinf(
    x: Float | Vector,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> Boolean | Vector:
    """Return whether ``x`` is positive or negative infinity."""
    return math.isinf(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def isfinite(
    x: Float | Vector,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> Boolean | Vector:
    """Return whether ``x`` is neither infinite nor NaN."""
    return math.isfinite(as_ir_value(x), fastmath=fastmath)


@dsl_loc_tracing
@dsl_math_wrap_result
def isnormal(
    x: Float | Vector,
    *,
    fastmath: str | FastMathFlags | None = None,
) -> Boolean | Vector:
    """Return whether ``x`` is a normal number (not zero, subnormal, infinite or NaN)."""
    return math.isnormal(as_ir_value(x), fastmath=fastmath)
