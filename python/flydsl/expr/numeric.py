# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""DSL scalar types: integers, floats, ``Boolean`` and ``Index``, each a compile-time number or a run-time value.

Arithmetic between compile-time scalars folds while tracing. Mixed operands are converted to a common type first (see
the arithmetic types page of the language documentation).

A parameter annotated with a DSL type also takes the Python values covariant to it, so signatures name only the DSL
type: ``bool <: Boolean``, ``int <: Integer`` types, ``float <: Float`` types, and all three ``<: Numeric`` (``bool <:
int <: float``, as in Python).
"""

from __future__ import annotations

import ctypes
import operator
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from .._mlir import ir
from .._mlir.dialects import arith
from .._mlir.extras import types as T
from .meta import dsl_loc_tracing
from .utils.arith import (
    ArithValue,
    _to_raw,
    arith_const,
    fp_to_fp,
    fp_to_int,
    index_cast,
    int_to_fp,
    int_to_int,
    is_float_type,
)

if TYPE_CHECKING:
    from typing import Self

    from .._mlir.dialects.arith import RoundingMode
    from .typing import Vector

__all__ = [
    "NumericMeta",
    "Numeric",
    "NumericT",
    "as_numeric",
    "Integer",
    "Float",
    "Boolean",
    "Int4",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "Int128",
    "Uint4",
    "Uint8",
    "Uint16",
    "Uint32",
    "Uint64",
    "Uint128",
    "Float16",
    "BFloat16",
    "Float32",
    "Float64",
    "Float8E5M2",
    "Float8E4M3FN",
    "Float8E4M3FNUZ",
    "Float8E5M2FNUZ",
    "Float8E4M3B11FNUZ",
    "Float8E4M3",
    "Float6E2M3FN",
    "Float6E3M2FN",
    "Float8E8M0FNU",
    "Float4E2M1FN",
    "Index",
]

NumericT = TypeVar("NumericT", bound="Numeric")
"""A DSL scalar type kept from argument to result; ``(value: NumericT) -> NumericT`` returns the type it was given."""


def _wrap_int(value, ty):
    """Reduce a Python int to *ty*'s width, wrapping around like a C cast.

    Matches ``numpy.astype`` for the widths numpy can express, and additionally
    covers ``Int4`` / ``Int128`` / ``Uint128``, which it cannot. Unlike the numpy
    round trip it has no intermediate machine integer, so a value at or above
    ``2**64`` wraps instead of raising ``OverflowError``.
    """
    if ty.width == 1:
        # ``Boolean`` is signed with width 1; reducing it would map True to -1.
        return int(bool(value))
    value = int(value) & ((1 << ty.width) - 1)
    if ty.signed and value >= 1 << (ty.width - 1):
        value -= 1 << ty.width
    return value


def _infer_np_dtype(width, signed, name):
    if signed is not None:
        if width == 1:
            return np.bool_
        elif width < 8:
            return None
        elif signed:
            return getattr(np, f"int{width}", None)
        return getattr(np, f"uint{width}", None)
    return getattr(np, name.lower(), None)


_CMP_OPS = frozenset({operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne})
_BOOL_WIDEN_OPS = frozenset(
    {
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.mod,
    }
)
_INT_ONLY_OPS = frozenset(
    {
        operator.and_,
        operator.or_,
        operator.xor,
        operator.lshift,
        operator.rshift,
    }
)


def _resolve_float_type(ta, tb):
    """Pick the common float type for a mixed pair."""
    # Uses module-level _FLOAT_RANK / _widen_float (defined after all classes).
    if ta.is_float and not tb.is_float:
        return _widen_float(ta, tb.width)
    if tb.is_float and not ta.is_float:
        return _widen_float(tb, ta.width)
    wa, wb = ta.width, tb.width
    if wa != wb:
        wider = ta if wa > wb else tb
        if wider.width >= 16:
            return wider
    ra = _FLOAT_RANK.get(ta, 0)
    rb = _FLOAT_RANK.get(tb, 0)
    if ra != rb and max(ra, rb) > 0:
        return ta if ra > rb else tb
    if ra == rb and ra > 0:
        # Same width, same rank, distinct types (f16 vs bf16): widen up.
        return _widen_float(ta, wa + 1)
    raise ValueError(f"no common float type for {ta} and {tb}; cast explicitly")


def _resolve_numeric_type(ta, tb):
    """Return the common Numeric type class for two Numeric type classes."""
    if ta is tb:
        return ta

    if ta.is_float or tb.is_float:
        return _resolve_float_type(ta, tb)

    # Both integers — pick wider; on tie, prefer unsigned when mixed sign
    if ta.signed == tb.signed:
        return ta if ta.width >= tb.width else tb

    u, s = (ta, tb) if not ta.signed else (tb, ta)
    return u if u.width >= s.width else s


def _operand_type_for_op(dtype, op):
    """Normalize a Numeric type before applying the common-type lattice."""
    if op in _BOOL_WIDEN_OPS and dtype is Boolean:
        return Int32
    return dtype


def _common_numeric_type_for_op(ta, tb, op):
    ta = _operand_type_for_op(ta, op)
    tb = _operand_type_for_op(tb, op)
    common_type = _resolve_numeric_type(ta, tb)
    if op in _INT_ONLY_OPS and common_type.is_float:
        raise TypeError(f"{op.__name__} requires integer operands, got {common_type.__name__}")
    return common_type


def _result_numeric_type_for_op(common_type, op):
    if op in _CMP_OPS:
        return Boolean
    if op is operator.truediv and common_type.is_integer:
        return Float64 if common_type.width > 32 else Float32
    return common_type


def _coerce_operands(a, b, op):
    """Promote *a* and *b* to the operation's common scalar type."""
    ta = _operand_type_for_op(type(a), op)
    tb = _operand_type_for_op(type(b), op)
    if type(a) is not ta:
        a = a.to(ta)
    if type(b) is not tb:
        b = b.to(tb)

    dest = _common_numeric_type_for_op(ta, tb, op)
    return (a if ta is dest else a.to(dest), b if tb is dest else b.to(dest), dest)


def _try_coerce_rhs(rhs):
    """Try converting *rhs* to a Numeric; return None on failure."""
    if isinstance(rhs, Numeric):
        return rhs
    if isinstance(rhs, ArithValue):
        if isinstance(rhs.type, ir.VectorType):
            return None
        if isinstance(rhs.type, ir.IndexType):
            return Index(rhs)
        try:
            return Numeric.from_ir_type(rhs.type)(rhs)
        except (ValueError, KeyError):
            return None
    if isinstance(rhs, (int, float, bool)):
        return as_numeric(rhs)
    return None


def _extract_arith(val, signed):
    """Unwrap Numeric.value, attaching signedness if it's an ArithValue."""
    v = val.value
    return v.with_signedness(signed) if isinstance(v, ArithValue) else v


def _make_binop(op, swap=False):
    """Create a binary-operator closure for Numeric subclasses."""

    def _apply(lhs, rhs):
        rhs = _try_coerce_rhs(rhs)
        if rhs is None:
            return NotImplemented

        lhs, rhs, common_type = _coerce_operands(lhs, rhs, op)
        out_type = _result_numeric_type_for_op(common_type, op)

        lv, rv = _extract_arith(lhs, lhs.signed), _extract_arith(rhs, rhs.signed)
        if swap:
            lv, rv = rv, lv
        return out_type(op(lv, rv))

    return _apply


_IR2DSL_BY_NAME = None


class NumericMeta(type):
    """:meta private:"""

    width: int
    log_width: int
    _ir_type = None
    _np_dtype = None

    def __new__(
        cls,
        name,
        bases,
        attrs,
        width=8,
        np_dtype=None,
        ir_type=None,
        signed=None,
        zero=None,
        **kwargs,
    ):
        def _extract_to_ir_values(self):
            return [self.ir_value()]

        def _construct_from_ir_values(cls, values, exemplar=None):
            return cls(values[0])

        inferred_np = np_dtype if np_dtype is not None else _infer_np_dtype(width, signed, name)
        is_storable = width >= 8

        def _dsl_size_of(cls):
            return 1 if cls.width < 8 else (cls.width + 7) // 8

        def _dsl_align_of(cls):
            return 1 if cls.width < 8 else (cls.width + 7) // 8

        def _peek_from_ptr(cls, ptr):
            from .primitive import ptr_load, recast_iter

            typed_ptr = recast_iter(cls, ptr)
            return cls(ptr_load(typed_ptr, cls))

        def _poke_into_ptr(cls, ptr, value):
            from .primitive import ptr_store, recast_iter

            typed_ptr = recast_iter(cls, ptr)
            coerced = value.to(cls) if isinstance(value, Numeric) else cls(value)
            ptr_store(coerced.ir_value(), typed_ptr)

        def _not_storable(cls):
            raise TypeError(f"sub-byte type {cls.__name__} (width={cls.width}) is not Storable")

        new_attrs = {
            "__extract_to_ir_values__": _extract_to_ir_values,
            "__construct_from_ir_values__": classmethod(_construct_from_ir_values),
        }
        if is_storable:
            new_attrs["__dsl_size_of__"] = classmethod(_dsl_size_of)
            new_attrs["__dsl_align_of__"] = classmethod(_dsl_align_of)
            new_attrs["__peek_from_ptr__"] = classmethod(_peek_from_ptr)
            new_attrs["__poke_into_ptr__"] = classmethod(_poke_into_ptr)
        elif any(hasattr(base, "__dsl_size_of__") for base in bases):
            new_attrs["__dsl_size_of__"] = classmethod(_not_storable)
            new_attrs["__dsl_align_of__"] = classmethod(_not_storable)
            new_attrs["__peek_from_ptr__"] = classmethod(_not_storable)
            new_attrs["__poke_into_ptr__"] = classmethod(lambda cls, ptr, value: _not_storable(cls))
        if signed is not None:

            def __c_abi_spec__(self):
                w = self.width
                ct = ctypes.c_bool if w == 1 else getattr(ctypes, f"c_{'int' if self.signed else 'uint'}{w}", None)
                if ct is None:
                    raise TypeError(
                        f"{type(self).__name__} (width={w}) has no host C-ABI and cannot be a launch argument"
                    )

                def fill(a, s):
                    # ``a`` may be a bare Python int (fast path) or a Numeric
                    # instance (slow path); read via the ``hasattr(a, "value")`` shim.
                    s.value = a.value if hasattr(a, "value") else a

                return [(ct, fill)]

            new_attrs["__c_abi_spec__"] = __c_abi_spec__

        new_cls = super().__new__(cls, name, bases, new_attrs | attrs)
        if ir_type is not None:
            new_cls._ir_type = staticmethod(ir_type)
        new_cls.width = width
        new_cls.log_width = (width - 1).bit_length()
        new_cls._np_dtype = inferred_np
        new_cls.signed = signed
        new_cls._zero = zero
        if signed is not None:
            prefix = "c_int" if signed else "c_uint"
            ctype = getattr(ctypes, f"{prefix}{width}", None)
            if ctype is not None:
                new_cls._reusable_ctype = ctype
        return new_cls

    def __str__(cls):
        return f"{cls.__name__}"

    @property
    def numpy_dtype(cls) -> type | None:
        """The NumPy scalar type of this type (``np.int32`` for ``Int32``), or ``None`` if NumPy has none.

        :meta private:
        """
        return cls._np_dtype

    @property
    def ir_type(cls) -> ir.Type | None:
        """The MLIR type of the scalar type, signless for integers (``i32`` for both ``Int32`` and ``Uint32``)."""
        if cls._ir_type is not None:
            return cls._ir_type()
        return None

    @property
    def is_integer(cls) -> bool:
        """Whether this is an integer type; ``Boolean`` and ``Index`` count as integers."""
        return cls.signed is not None

    @property
    def is_float(cls) -> bool:
        """Whether this is a floating-point type."""
        return cls.signed is None and cls._ir_type is not None

    @property
    def zero(cls) -> int | float:
        """The zero of the type as a Python number, ``0`` for an integer type and ``0.0`` for a float type."""
        if cls._zero is not None:
            return cls._zero
        elif cls.is_integer:
            return 0
        elif cls.is_float:
            return 0.0
        else:
            raise ValueError(f"no zero value for {cls}")


class Numeric(metaclass=NumericMeta):
    """Base class of the DSL scalar types; a value is a compile-time Python number or a run-time value.

    Sub-byte types (``Boolean``, ``Int4``, ``Float6E2M3FN``, ``Float6E3M2FN``, ``Float4E2M1FN``) are not ``Storable``.
    """

    width: int
    """Bit width of the type, such as 32 for ``Int32``, 16 for ``BFloat16``, 1 for ``Boolean``."""
    log_width: int
    """``ceil(log2(width))``, e.g. 5 for ``Int32``."""
    signed: bool | None
    """``True`` for signed integers and ``Boolean``, ``False`` for unsigned ones and ``Index``, ``None`` for floats."""

    def __init__(self, value):
        """:meta private:"""
        self.value = value

    def __str__(self) -> str:
        return "?"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({repr(self.value)})"

    def __hash__(self):
        return hash(type(self)) ^ hash(self.value)

    def is_static(self) -> bool:
        """Whether this holds a compile-time value rather than a run-time one."""
        return not isinstance(self.value, ir.Value)

    def select(
        self,
        true_value: Numeric | Vector,
        false_value: Numeric | Vector,
    ) -> Numeric | Vector:
        """Return ``true_value`` where this value is nonzero, else ``false_value``, converting scalars to their
        common type.

        With a static condition and scalar values the choice is made at trace time and no operation is emitted.
        """
        from .typing import as_dsl_value

        cond = self if isinstance(self, Boolean) else self.__dsl_bool__()

        tv = _try_coerce_rhs(true_value)
        fv = _try_coerce_rhs(false_value)
        if tv is not None and fv is not None:
            dest = _resolve_numeric_type(type(tv), type(fv))
            true_value, false_value, exemplar = tv.to(dest), fv.to(dest), dest
            if cond.is_static():
                return true_value if bool(cond.value) else false_value
        else:
            exemplar = true_value
        result = ArithValue(cond).select(true_value, false_value)
        return as_dsl_value(result, exemplar)

    @classmethod
    def __coerce__(cls, value):
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except Exception:
            raise TypeError(f"expects {cls.__name__}, got {type(value).__name__}")

    @property
    def dtype(self) -> type[Numeric]:
        """The scalar type of this value, ``type(self)``."""
        return type(self)

    def to(
        self,
        dtype: type[NumericT],
        *,
        rounding_mode: RoundingMode | None = None,
    ) -> NumericT:
        """Convert to the scalar type ``dtype`` by value, like a C cast; ``rounding_mode`` rounds a run-time float
        narrowing.

        Integer conversions wrap to the target width; float-to-integer conversions truncate toward zero.
        ``rounding_mode`` is accepted only between float types and only for a run-time value; it is ignored when the
        target is wider. ``dtype`` may also be ``int``, ``float``, ``bool`` (the Python value of a static scalar).
        """
        if dtype is type(self):
            return self

        if rounding_mode is not None:
            src = type(self)
            if not isinstance(rounding_mode, arith.RoundingMode):
                raise TypeError(f"rounding_mode must be an RoundingMode, got {type(rounding_mode).__name__}")
            if not (isinstance(dtype, type) and issubclass(dtype, Numeric)):
                raise TypeError(f"rounding_mode requires a Numeric target type, got {dtype!r}")
            if not (src.is_float and dtype.is_float):
                raise TypeError(
                    f"rounding_mode is only supported for float-to-float casts, got {src.__name__} -> {dtype.__name__}"
                )
            if self.is_static():
                raise ValueError(
                    f"rounding_mode requires a run-time value, but this {src.__name__} holds the "
                    f"compile-time constant {self.value!r}"
                )
            rounding_mode = rounding_mode if dtype.width <= src.width else None
            return dtype(fp_to_fp(self.ir_value(), dtype.ir_type, rounding_mode=rounding_mode))

        if isinstance(dtype, type) and issubclass(dtype, Numeric):
            return dtype(self)
        elif dtype is ir.Value:
            if isinstance(self.value, (int, float, bool)):
                return arith_const(self.value, type(self).ir_type)
            elif isinstance(self.value, ir.Value):
                res = self.value
                if not isinstance(res, ArithValue):
                    raise ValueError(f"expected ArithValue, got {type(res)}")
                return res.with_signedness(getattr(type(self), "signed", None))
            else:
                raise ValueError(f"cannot convert {type(self)} to {dtype}")
        elif dtype in (int, float, bool):
            if isinstance(self.value, ir.Value):
                raise ValueError(f"dynamic IR value cannot be materialized as {dtype}")
            return dtype(self.value)
        else:
            raise ValueError(f"unable to convert {type(self)} to {dtype}")

    def ir_value(self) -> ir.Value:
        """Return the value as an ``ir.Value``, emitting a constant for a compile-time value."""
        return self.to(ir.Value)

    def __get_ir_types__(self):
        return [type(self).ir_type]

    def __cache_signature__(self):
        return (type(self),)

    def __neg__(self):
        if isinstance(self.value, (bool, int, float)):
            return type(self)(-self.value)
        return type(self)(-self.value)

    def __pos__(self):
        return self

    def __abs__(self):
        # Match the IR-level restriction (_abs_op) for both static and run-time
        # values: abs is undefined for a boolean.
        if type(self) is Boolean:
            raise TypeError("abs is not supported for boolean type")
        if isinstance(self.value, (int, float, bool)):
            return type(self)(abs(self.value))
        return type(self)(abs(self.ir_value()))

    def __dsl_bool__(self):
        if isinstance(self.value, (int, float, bool)):
            return Boolean(bool(self.value))
        zero = arith_const(type(self).zero, type(self).ir_type)
        return self.__ne__(type(self)(zero))

    def __dsl_not__(self):
        b = self.__dsl_bool__()
        if b.is_static():
            return Boolean(not b.value)
        zero = arith_const(0, T.bool())
        return Boolean(b.ir_value().__eq__(zero))

    def __dsl_and__(self, other):
        lhs = self.__dsl_bool__()
        rhs = as_numeric(other).__dsl_bool__()
        if lhs.is_static() and rhs.is_static():
            return Boolean(lhs.value and rhs.value)
        return Boolean(lhs.ir_value().__and__(rhs.ir_value()))

    def __dsl_or__(self, other):
        lhs = self.__dsl_bool__()
        rhs = as_numeric(other).__dsl_bool__()
        if lhs.is_static() and rhs.is_static():
            return Boolean(lhs.value or rhs.value)
        return Boolean(lhs.ir_value().__or__(rhs.ir_value()))

    def __bool__(self):
        if isinstance(self.value, (int, float, bool)):
            return bool(self.value)
        raise RuntimeError(f"cannot evaluate dynamic '{type(self).__name__}' as Python bool during tracing")

    def __index__(self):
        if isinstance(self.value, (int, float, bool)):
            return int(self.value)
        raise RuntimeError(f"dynamic '{type(self.value).__name__}' has no Python integer representation")

    @staticmethod
    def from_python_value(value):
        """:prefer: ``fx.as_numeric``; the same conversion; ``as_numeric`` also passes DSL values through"""
        if isinstance(value, Numeric):
            return value
        elif isinstance(value, ArithValue):
            return Numeric.from_ir_type(value.type)(value)
        elif isinstance(value, bool):
            return Boolean(value)
        elif isinstance(value, int):
            return Int32(value) if -2147483648 <= value <= 2147483647 else Int64(value)
        elif isinstance(value, float):
            return Float32(value)
        raise ValueError(f"cannot convert {value} ({type(value)}) to Numeric")

    @staticmethod
    def from_ir_type(ir_type: ir.Type) -> type[Numeric]:
        """Return the scalar type of the MLIR type ``ir_type``: ``i32`` and ``si32`` give ``Int32``, ``ui32`` gives
        ``Uint32``.

        Raises ``ValueError`` for a type with no scalar counterpart, such as a vector type.

        :meta private:
        """
        # Types belong to a context and every trace has its own, so build the table once keyed by type text.
        global _IR2DSL_BY_NAME
        if isinstance(ir_type, ir.IndexType):
            return Index
        if _IR2DSL_BY_NAME is None:
            ir2dsl_map = {
                T.bool(): Boolean,
                T.f64(): Float64,
                T.f32(): Float32,
                T.f16(): Float16,
                T.bf16(): BFloat16,
                T.i64(): Int64,
                T.i32(): Int32,
                T.i16(): Int16,
                T.i8(): Int8,
                T.i(4): Int4,
                T.si64(): Int64,
                T.si32(): Int32,
                T.si16(): Int16,
                T.si8(): Int8,
                T.si(4): Int4,
                T.ui64(): Uint64,
                T.ui32(): Uint32,
                T.ui16(): Uint16,
                T.ui8(): Uint8,
                T.ui(4): Uint4,
                T.i(128): Int128,
                T.si(128): Int128,
                T.ui(128): Uint128,
                T.f8E5M2(): Float8E5M2,
                T.f8E4M3(): Float8E4M3,
                T.f8E4M3FN(): Float8E4M3FN,
                Float8E4M3FNUZ.ir_type: Float8E4M3FNUZ,  # not in upstream MLIR extras T
                Float8E5M2FNUZ.ir_type: Float8E5M2FNUZ,  # not in upstream MLIR extras T
                T.f8E4M3B11FNUZ(): Float8E4M3B11FNUZ,
                T.f8E8M0FNU(): Float8E8M0FNU,
                T.f6E2M3FN(): Float6E2M3FN,
                T.f6E3M2FN(): Float6E3M2FN,
                T.f4E2M1FN(): Float4E2M1FN,
            }
            _IR2DSL_BY_NAME = {str(ty): dsl for ty, dsl in ir2dsl_map.items()}
        dsl = _IR2DSL_BY_NAME.get(str(ir_type))
        if dsl is None:
            raise ValueError(f"unsupported mlir type: {ir_type}")
        return dsl

    def __add__(self, other):
        return _make_binop(operator.add)(self, other)

    def __sub__(self, other):
        return _make_binop(operator.sub)(self, other)

    def __mul__(self, other):
        return _make_binop(operator.mul)(self, other)

    def __floordiv__(self, other):
        return _make_binop(operator.floordiv)(self, other)

    def __truediv__(self, other):
        return _make_binop(operator.truediv)(self, other)

    def __mod__(self, other):
        return _make_binop(operator.mod)(self, other)

    def __radd__(self, other):
        return self.__add__(other)

    def __rsub__(self, other):
        return _make_binop(operator.sub, swap=True)(self, other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __rfloordiv__(self, other):
        return _make_binop(operator.floordiv, swap=True)(self, other)

    def __rtruediv__(self, other):
        return _make_binop(operator.truediv, swap=True)(self, other)

    def __rmod__(self, other):
        return _make_binop(operator.mod, swap=True)(self, other)

    def __pow__(self, other):
        return _make_binop(operator.pow)(self, other)

    def __rpow__(self, other):
        return _make_binop(operator.pow, swap=True)(self, other)

    def __divmod__(self, other):
        quotient = self.__floordiv__(other)
        if quotient is NotImplemented:
            return NotImplemented
        return (quotient, self.__mod__(other))

    def __rdivmod__(self, other):
        quotient = self.__rfloordiv__(other)
        if quotient is NotImplemented:
            return NotImplemented
        return (quotient, self.__rmod__(other))

    def __eq__(self, other):
        return _make_binop(operator.eq)(self, other)

    def __ne__(self, other):
        return _make_binop(operator.ne)(self, other)

    # ── Proxy methods: delegate ArithValue-specific ops via ir_value() ──
    def maximumf(self, other):
        """
        :prefer: ``fx.max``; ``fx.max`` also promotes types and accepts Python numbers
        """
        return type(self)(self.ir_value().maximumf(_to_raw(other)))

    def minimumf(self, other):
        """
        :prefer: ``fx.min``; ``fx.min`` also promotes types and accepts Python numbers
        """
        return type(self)(self.ir_value().minimumf(_to_raw(other)))

    def exp2(self, *, fastmath=None):
        """
        :prefer: ``fx.exp2``; the same operation; the free function also takes vectors
        """
        return type(self)(self.ir_value().exp2(fastmath=fastmath))

    def shuffle_xor(self, offset, width):
        """
        :prefer: ``fx.gpu.shuffle``; the same operation as the free function
        """
        return type(self)(self.ir_value().shuffle_xor(offset, width))

    def shrui(self, amount: Integer) -> Self:
        """
        :prefer: ``fx.Integer.__rshift__``; ``>>`` zero-fills unsigned and sign-fills signed types
        """
        return type(self)(self.ir_value().shrui(amount))

    def addf(self, other, *, fastmath=None):
        """
        :prefer: ``fx.Numeric.__add__``, ``fx.fastmath``; ``+`` takes the flags of the enclosing ``fastmath(...)``
        """
        return type(self)(self.ir_value().addf(_to_raw(other), fastmath=fastmath))

    def __lt__(self, other):
        return _make_binop(operator.lt)(self, other)

    def __le__(self, other):
        return _make_binop(operator.le)(self, other)

    def __gt__(self, other):
        return _make_binop(operator.gt)(self, other)

    def __ge__(self, other):
        return _make_binop(operator.ge)(self, other)

    @dsl_loc_tracing
    def bitcast(self, dtype: type[NumericT]) -> NumericT:
        """Reinterpret this value's bits as ``dtype``, a scalar type of the same width, giving a run-time value."""
        if not (isinstance(dtype, type) and issubclass(dtype, Numeric)):
            raise TypeError(f"dtype must be a Numeric subclass, but got {dtype!r}")
        res = arith.bitcast(dtype.ir_type, self.ir_value())
        return dtype(res)


def as_numeric(obj: Numeric) -> Numeric:
    """Return ``obj`` as a scalar: ``int`` gives ``Int32`` if it fits, else ``Int64``; ``float`` ``Float32``; ``bool``
    ``Boolean``.

    A DSL scalar is returned unchanged; Python values give static scalars.
    """
    if isinstance(obj, Numeric):
        return obj
    return Numeric.from_python_value(obj)


class Integer(Numeric, metaclass=NumericMeta, width=32, signed=True, ir_type=T.i32):
    """Base class of the integer scalar types, which add bitwise and shift operators."""

    def __init__(self, x: Numeric) -> None:
        """Create from ``x`` (Python number or DSL scalar) like a C cast."""
        ty = type(self)

        if isinstance(x, (bool, int, float)):
            if isinstance(x, float):
                if np.isnan(x):
                    raise ValueError("float NaN is not representable as integer")
                elif np.isinf(x):
                    raise OverflowError("float infinity is not representable as integer")
                np_dtype = ty.numpy_dtype
                x_val = int(np.array(x).astype(np_dtype)) if np_dtype is not None else int(x)
            else:
                x_val = _wrap_int(x, ty)
        elif type(x) is ty:
            x_val = x.value
        elif isinstance(x, ir.Value):
            x_val = x
            if isinstance(x.type, ir.IndexType):
                x_val = index_cast(ty.ir_type, x)
            elif isinstance(x.type, ir.IntegerType):
                if x.type.width != ty.width:
                    x_val = int_to_int(x, ty, signed=ty.signed)
            elif is_float_type(x.type):
                x_val = fp_to_int(x, ty.signed, ty.ir_type)
        elif isinstance(x, Integer):
            if isinstance(x.value, ir.Value):
                raw = x.ir_value()
                if isinstance(raw.type, ir.IndexType):
                    x_val = index_cast(ty.ir_type, raw)
                else:
                    x_val = int_to_int(raw, ty)
            else:
                # ``x.value`` already carries the source type's sign, so reducing
                # it to *ty*'s width sign-extends or truncates as a C cast would.
                x_val = _wrap_int(x.value, ty)
        elif isinstance(x, Float):
            Integer.__init__(self, x.value)
            return
        else:
            raise ValueError(f"{x} to integer conversion is not supported")

        super().__init__(x_val)

    def __invert__(self):
        res_type = type(self)
        if isinstance(self.value, (bool, int)):
            if res_type is Boolean:
                return Boolean(not self.value)
            return res_type(~int(self.value))
        return res_type(self.ir_value().__invert__())

    def __lshift__(self, other):
        return _make_binop(operator.lshift)(self, other)

    def __rlshift__(self, other):
        other_ = as_numeric(other)
        if not isinstance(other_, Integer):
            raise TypeError(f"left-shift requires integer operands, got {other_}")
        return other_.__lshift__(self)

    def __rshift__(self, other):
        return _make_binop(operator.rshift)(self, other)

    def __rrshift__(self, other):
        other_ = as_numeric(other)
        if not isinstance(other_, Integer):
            raise TypeError(f"right-shift requires integer operands, got {other_}")
        return other_.__rshift__(self)

    def __and__(self, other):
        return _make_binop(operator.and_)(self, other)

    def __rand__(self, other):
        return self.__and__(other)

    def __or__(self, other):
        return _make_binop(operator.or_)(self, other)

    def __ror__(self, other):
        return self.__or__(other)

    def __xor__(self, other):
        return _make_binop(operator.xor)(self, other)

    def __rxor__(self, other):
        return self.__xor__(other)


class Float(Numeric, metaclass=NumericMeta, width=32, ir_type=T.f32):
    """Base class of the floating-point scalar types."""

    def __init__(self, x: Numeric) -> None:
        """Create from ``x`` (Python number or DSL scalar), converting by value.

        A static value keeps the Python ``float`` unrounded until it is emitted as a constant. A run-time integer is
        converted by its signedness.
        """
        ty = type(self)

        if isinstance(x, (bool, int, float)):
            super().__init__(float(x))
        elif isinstance(x, ir.Value):
            if isinstance(x.type, ir.IntegerType):
                raise ValueError("bare signless integer cannot be promoted to float; use a typed wrapper")
            elif is_float_type(x.type):
                if x.type != ty.ir_type:
                    x = fp_to_fp(x, ty.ir_type)
            super().__init__(x)
        elif isinstance(x, Integer):
            if isinstance(x.value, ir.Value):
                x = int_to_fp(x.value, type(x).signed, ty.ir_type)
            else:
                x = float(x.value)
            super().__init__(x)
        elif isinstance(x, Float):
            Float.__init__(self, x.value)
        else:
            raise ValueError(f"{x} to float conversion is not supported")


class Boolean(Integer, metaclass=NumericMeta, width=1, signed=True, ir_type=T.bool):
    """The 1-bit truth type that comparisons return; a static value is ``0`` or ``1``."""

    def __init__(self, a: Numeric) -> None:
        """Create a truth value that is true when ``a`` (Python value or DSL scalar) is nonzero."""
        value = None
        if isinstance(a, (bool, int, float)):
            value = bool(a)
        elif isinstance(a, Numeric):
            Boolean.__init__(self, a.value)
            return
        elif isinstance(a, ArithValue):
            if a.type == T.bool():
                value = a
            else:
                value = a != arith_const(0, a.type)
        if value is None:
            raise ValueError(f"no Boolean coercion defined for {a}")
        super().__init__(value)

    def __neg__(self):
        raise TypeError("unary minus is undefined for booleans")


class Int4(Integer, metaclass=NumericMeta, width=4, signed=True, ir_type=lambda: T.IntegerType.get_signless(4)):
    """A signed 4-bit integer.

    Neither ``Storable`` nor a host launch argument.
    """


class Int8(Integer, metaclass=NumericMeta, width=8, signed=True, ir_type=T.i8):
    """A signed 8-bit integer."""


class Int16(Integer, metaclass=NumericMeta, width=16, signed=True, ir_type=T.i16):
    """A signed 16-bit integer."""


class Int32(Integer, metaclass=NumericMeta, width=32, signed=True, ir_type=T.i32):
    """A signed 32-bit integer."""


class Int64(Integer, metaclass=NumericMeta, width=64, signed=True, ir_type=T.i64):
    """A signed 64-bit integer."""


class Int128(Integer, metaclass=NumericMeta, width=128, signed=True, ir_type=lambda: T.i(128)):
    """A signed 128-bit integer.

    Not a host launch argument.
    """

    def __get_c_pointers__(self):
        raise TypeError("Int128 is not a JitArgument for now. ctypes has no support for 128b integers.")


class Uint4(Integer, metaclass=NumericMeta, width=4, signed=False, ir_type=lambda: T.IntegerType.get_signless(4)):
    """An unsigned 4-bit integer.

    Neither ``Storable`` nor a host launch argument.
    """


class Uint8(Integer, metaclass=NumericMeta, width=8, signed=False, ir_type=T.i8):
    """An unsigned 8-bit integer."""


class Uint16(Integer, metaclass=NumericMeta, width=16, signed=False, ir_type=T.i16):
    """An unsigned 16-bit integer."""


class Uint32(Integer, metaclass=NumericMeta, width=32, signed=False, ir_type=T.i32):
    """An unsigned 32-bit integer."""


class Uint64(Integer, metaclass=NumericMeta, width=64, signed=False, ir_type=T.i64):
    """An unsigned 64-bit integer."""


class Uint128(Integer, metaclass=NumericMeta, width=128, signed=False, ir_type=lambda: T.i(128)):
    """An unsigned 128-bit integer.

    Not a host launch argument.
    """

    def __get_c_pointers__(self):
        raise TypeError("Uint128 is not a JitArgument for now. ctypes has no support for 128b integers.")


class Float16(Float, metaclass=NumericMeta, width=16, ir_type=T.f16):
    def __c_abi_spec__(self):
        def fill(a, s):
            v = a.value if hasattr(a, "value") else a
            s.value = int(np.float16(v).view(np.uint16))

        return [(ctypes.c_short, fill)]


class BFloat16(Float, metaclass=NumericMeta, width=16, ir_type=T.bf16):
    def __c_abi_spec__(self):
        def fill(a, s):
            v = a.value if hasattr(a, "value") else a
            bits = np.float32(v).view(np.uint32)
            s.value = int(np.uint16(bits >> 16))

        return [(ctypes.c_short, fill)]


class Float32(Float, metaclass=NumericMeta, width=32, ir_type=T.f32):
    def __c_abi_spec__(self):
        def fill(a, s):
            s.value = a.value if hasattr(a, "value") else a

        return [(ctypes.c_float, fill)]


class Float64(Float, metaclass=NumericMeta, width=64, ir_type=T.f64):
    def __c_abi_spec__(self):
        def fill(a, s):
            s.value = a.value if hasattr(a, "value") else a

        return [(ctypes.c_double, fill)]


class Float8E5M2(Float, metaclass=NumericMeta, width=8, ir_type=T.f8E5M2):
    """An 8-bit float with 5 exponent and 2 mantissa bits, infinities and NaN; finite range ±57344."""


class Float8E4M3FN(Float, metaclass=NumericMeta, width=8, ir_type=T.f8E4M3FN):
    """An 8-bit float with 4 exponent and 3 mantissa bits, NaN, no infinities; finite range ±448."""


class Float8E4M3FNUZ(
    Float, metaclass=NumericMeta, width=8, ir_type=lambda: ir.Float8E4M3FNUZType.get()
):  # not in upstream MLIR extras T
    """An 8-bit float with 4 exponent and 3 mantissa bits, NaN, no infinities or negative zero; finite range ±240."""


class Float8E5M2FNUZ(
    Float, metaclass=NumericMeta, width=8, ir_type=lambda: ir.Float8E5M2FNUZType.get()
):  # not in upstream MLIR extras T
    """An 8-bit float with 5 exponent and 2 mantissa bits, NaN, no infinities or negative zero; finite range ±57344."""


class Float8E4M3B11FNUZ(Float, metaclass=NumericMeta, width=8, ir_type=T.f8E4M3B11FNUZ):
    """An 8-bit float with 4 exponent (bias 11) and 3 mantissa bits, NaN, no infinities or negative zero; finite
    range ±30.
    """


class Float8E4M3(Float, metaclass=NumericMeta, width=8, ir_type=T.f8E4M3):
    """An 8-bit float with 4 exponent and 3 mantissa bits, infinities and NaN; finite range ±240."""


class Float6E2M3FN(Float, metaclass=NumericMeta, width=6, ir_type=T.f6E2M3FN):
    """A 6-bit float with 2 exponent and 3 mantissa bits, no infinities or NaN; finite range ±7.5."""


class Float6E3M2FN(Float, metaclass=NumericMeta, width=6, ir_type=T.f6E3M2FN):
    """A 6-bit float with 3 exponent and 2 mantissa bits, no infinities or NaN; finite range ±28."""


class Float8E8M0FNU(Float, metaclass=NumericMeta, width=8, ir_type=T.f8E8M0FNU):
    """An 8-bit unsigned power-of-two scale ``2**(e - 127)`` with no zero or infinities; all ones is NaN."""


class Float4E2M1FN(Float, metaclass=NumericMeta, width=4, ir_type=T.f4E2M1FN):
    """A 4-bit float with 2 exponent bits and 1 mantissa bit, no infinities or NaN; finite range ±6."""


# Float type rank for promotion (must be after class definitions)
_FLOAT_RANK = {Float64: 3, Float32: 2, Float16: 1, BFloat16: 1}

# ── Type promotion (added to Numeric after all subclasses exist) ──────

_FLOAT_BY_MIN_WIDTH = {16: Float16, 32: Float32, 64: Float64}


def _widen_float(float_type, min_width):
    """Return the narrowest standard float type with width >= *min_width*."""
    if float_type.width >= min_width:
        return float_type
    for w in (32, 64):
        if w >= min_width:
            return _FLOAT_BY_MIN_WIDTH[w]
    return Float64


class Index(Integer, metaclass=NumericMeta, width=64, signed=False, ir_type=lambda: ir.IndexType.get()):
    """An integer of the MLIR ``index`` type.

    Usage:
        fx.Index(64)       # compile-time constant → arith.index(64)
        fx.Index(i32_val)  # cast a DSL integer to index
    """

    def __init__(self, x: Integer) -> None:
        """Create the index from a Python ``int`` (static), or cast a DSL integer (run-time).

        A static DSL integer is cast too, so ``Index(Int32(5))`` is a run-time value.
        """
        from .utils.arith import index_cast

        # Unwrap DSL Numeric to ir.Value first
        if isinstance(x, Index):
            x = x.value
        elif isinstance(x, Numeric):
            x = x.ir_value()
        # Cast integer ir.Value to index (skip if already index type)
        if isinstance(x, ir.Value) and not isinstance(x.type, ir.IndexType):
            x = index_cast(ir.IndexType.get(), x)
        # x is now either: Python int, or index-typed ir.Value
        # Pass directly to Numeric.__init__ (bypass Integer conversion logic)
        Numeric.__init__(self, x)
