# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

from __future__ import annotations

import builtins
import ctypes
import enum
import operator
import types
from collections.abc import Callable as AbcCallable
from fractions import Fraction
from inspect import isclass
from typing import TYPE_CHECKING, Callable, List, Type, TypeVar, get_origin, overload

from .._mlir import ir
from .._mlir.dialects import arith, fly, gpu, vector
from .meta import dsl_loc_tracing
from .numeric import (  # noqa: F401
    BFloat16,
    Boolean,
    Float,
    Float4E2M1FN,
    Float6E2M3FN,
    Float6E3M2FN,
    Float8E4M3,
    Float8E4M3B11FNUZ,
    Float8E4M3FN,
    Float8E4M3FNUZ,
    Float8E5M2,
    Float8E8M0FNU,
    Float16,
    Float32,
    Float64,
    Index,
    Int4,
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    Integer,
    Numeric,
    Uint4,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Uint128,
    _common_numeric_type_for_op,
    _resolve_numeric_type,
    _result_numeric_type_for_op,
    as_numeric,
)
from .primitive import *
from .primitive import _coerce_int_tuple
from .utils import lazy_classattr
from .utils.arith import (
    ArithValue,
    _to_raw,
    element_type,
    fp_to_fp,
    fp_to_int,
    int_to_fp,
    int_to_int,
    resolve_fastmath,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from .._mlir.dialects.arith import FastMathFlags
    from .derived import ThrCopy, ThrMma

__all__ = [
    "NumericOrVectorT",
    # MLIR type helpers
    "Types",
    "T",
    # DSL utilities
    "as_ir_value",
    "as_dsl_value",
    "is_generic_address_space",
    "is_target_address_space",
    # Composite DSL value types
    "Constexpr",
    "IntTuple",
    "Layout",
    "Swizzle",
    "CoordSwizzle",
    "ComposedLayout",
    "Pointer",
    "Tensor",
    "CopyAtom",
    "MmaAtom",
    "Tile",
    "TiledCopy",
    "TiledMma",
    "FastDivmodDivisor",
    "Stream",
    "Tuple3D",
    "Basis",
    "E",
    "SparseElem",
    "sizeof_bits",
    # Vector types
    "Vector",
    "ReductionOp",
    "empty_like",
    "full",
    "full_like",
    "ones_like",
    "zeros_like",
    # Vector aliases
    "VectorAlias",
    "BFloat16x1",
    "BFloat16x2",
    "BFloat16x4",
    "BFloat16x8",
    "BFloat16x16",
    "Float4E2M1FNx2",
    "Float4E2M1FNx4",
    "Float4E2M1FNx8",
    "Float4E2M1FNx16",
    "Float4E2M1FNx32",
    "Float8E4M3x1",
    "Float8E4M3x2",
    "Float8E4M3x4",
    "Float8E4M3x8",
    "Float8E4M3x16",
    "Float8E4M3B11FNUZx1",
    "Float8E4M3B11FNUZx2",
    "Float8E4M3B11FNUZx4",
    "Float8E4M3B11FNUZx8",
    "Float8E4M3B11FNUZx16",
    "Float8E4M3FNx1",
    "Float8E4M3FNx2",
    "Float8E4M3FNx4",
    "Float8E4M3FNx8",
    "Float8E4M3FNx16",
    "Float8E4M3FNUZx1",
    "Float8E4M3FNUZx2",
    "Float8E4M3FNUZx4",
    "Float8E4M3FNUZx8",
    "Float8E4M3FNUZx16",
    "Float8E5M2x1",
    "Float8E5M2x2",
    "Float8E5M2x4",
    "Float8E5M2x8",
    "Float8E5M2x16",
    "Float8E8M0FNUx1",
    "Float8E8M0FNUx2",
    "Float8E8M0FNUx4",
    "Float8E8M0FNUx8",
    "Float8E8M0FNUx16",
    "Float16x1",
    "Float16x2",
    "Float16x4",
    "Float16x8",
    "Float16x16",
    "Float32x1",
    "Float32x2",
    "Float32x4",
    "Float32x8",
    "Float64x1",
    "Float64x2",
    "Float64x4",
    "Int4x2",
    "Int4x4",
    "Int4x8",
    "Int4x16",
    "Int4x32",
    "Int8x1",
    "Int8x2",
    "Int8x4",
    "Int8x8",
    "Int8x16",
    "Int16x1",
    "Int16x2",
    "Int16x4",
    "Int16x8",
    "Int16x16",
    "Int32x1",
    "Int32x2",
    "Int32x4",
    "Int32x8",
    "Int64x1",
    "Int64x2",
    "Int64x4",
    "Int128x1",
    "Uint8x1",
    "Uint8x2",
    "Uint8x4",
    "Uint8x8",
    "Uint8x16",
    "Uint16x1",
    "Uint16x2",
    "Uint16x4",
    "Uint16x8",
    "Uint16x16",
    "Uint32x1",
    "Uint32x2",
    "Uint32x4",
    "Uint32x8",
    "Uint64x1",
    "Uint64x2",
    "Uint64x4",
    "Uint128x1",
]


NumericOrVectorT = TypeVar("NumericOrVectorT", bound="Numeric | Vector")
"""A DSL scalar or vector type kept from argument to result; a scalar keeps its type, a vector its element type and shape."""


def as_ir_value(
    value,
    *,
    keep_static: bool = False,
):
    """Return the ``ir.Value`` of a DSL value (tuples and lists elementwise); ``keep_static=True`` keeps static numbers.

    This is the *canonical* "DSL -> ir.Value" converter. Body code that
    needs to feed an MLIR builder should call this explicitly per argument.

    Behavior summary:
      - ``None``                                    -> ``None``
      - ``ir.Value``                                -> returned unchanged
      - ``Numeric`` holding a Python literal, when
        ``keep_static=True``                        -> its Python payload
        ``keep_static=False``                       -> promoted via ``as_numeric(value).ir_value()``
      - ``bool`` / ``int`` / ``float``, when
        ``keep_static=True``                        -> returned unchanged
        ``keep_static=False``                       -> promoted via ``as_numeric(value).ir_value()``
      - ``tuple`` / ``list``                        -> recursed, shape preserved
      - object with ``__extract_to_ir_values__``    -> single value extracted; multi-value returns a list
      - object with ``ir_value()``                  -> called as a fallback
      - anything else                               -> returned unchanged
    """
    if value is None:
        return None
    if isinstance(value, ir.Value):
        return value
    if keep_static and isinstance(value, (bool, int, float)):
        return value
    if keep_static and isinstance(value, Numeric) and value.is_static():
        return value.value
    if isinstance(value, tuple):
        return tuple(as_ir_value(v, keep_static=keep_static) for v in value)
    if isinstance(value, list):
        return [as_ir_value(v, keep_static=keep_static) for v in value]
    if hasattr(value, "__extract_to_ir_values__"):
        values = value.__extract_to_ir_values__()
        if len(values) == 1:
            return values[0]
        return values
    if isinstance(value, (bool, int, float)):
        return as_numeric(value).ir_value()
    if hasattr(value, "ir_value"):
        return value.ir_value()
    return value


def as_dsl_value(value, exemplar=None):
    """Wrap an ``ir.Value`` as a DSL value of the class ``exemplar`` (or ``exemplar``'s type), else by its MLIR type.

    This is the inverse of :func:`as_ir_value` (``ir.Value -> DslType``).
    ``exemplar`` is an optional *type template* describing how to wrap ``value``:
      - a DslType class                         -> constructed directly via ``exemplar(value)``
      - a DslType instance                      -> ``type(exemplar)(value)``

    Behavior summary (mirrors the branches of :func:`as_ir_value`):
      - ``None``                                    -> ``None``
      - ``tuple`` / ``list``                        -> recursed, shape preserved,
        paired element-wise with ``exemplar`` (a non-sequence ``exemplar`` is
        broadcast to every element)
      - with no usable ``exemplar``: a ``value`` already satisfying the
        ``DslType`` protocol is returned unchanged; a bare scalar ``ir.Value``
        is dispatched by ``value.type`` via ``Numeric.from_ir_type``; any other
        non-``ir.Value`` is returned unchanged.

    Raises ``TypeError`` when a bare ``ir.Value`` cannot be wrapped into any DSL
    value.
    """
    if value is None:
        return None
    if isinstance(value, (tuple, list)):
        exemplars = exemplar if isinstance(exemplar, (tuple, list)) else [exemplar] * len(value)
        return type(value)(as_dsl_value(v, ex) for v, ex in zip(value, exemplars))

    if exemplar is not None and isinstance(value, ir.Value):
        if isclass(exemplar):
            return exemplar(value)
        if isinstance(exemplar, Numeric):
            return type(exemplar)(value)
        ctor = getattr(type(exemplar), "__construct_from_ir_values__", None)
        if ctor is not None:
            try:
                return ctor([value], exemplar)
            except Exception:
                raise ValueError(f"failed to construct {type(exemplar)} from {value}")

    from ..compiler.protocol import DslType

    if isinstance(value, DslType):
        return value
    if not isinstance(value, ir.Value):
        return value
    try:
        return Numeric.from_ir_type(value.type)(value)
    except Exception as e:
        raise TypeError(f"as_dsl_value cannot wrap ir.Value of type {value.type!s} into a DSL value") from e


class Types:
    """MLIR types by short name, read from the instance ``T``: ``T.f32`` is ``f32``, ``T.i32x4`` is ``vector<4xi32>``.

    Usage::

        from flydsl.expr.typing import T
        T.f16            # ir.F16Type
        T.i32x4          # vector<4xi32>
        T.vec(8, T.f16)  # vector<8xf16>

    :meta private:
    """

    # ---- Index ----
    @property
    def index(self) -> ir.Type:
        return ir.IndexType.get()

    # ---- Integer scalars & vectors ----
    def vec(self, n: int, elem: ir.Type) -> ir.Type:
        return ir.VectorType.get([int(n)], elem)

    @property
    def i8(self) -> ir.Type:
        return Int8.ir_type

    @property
    def i8x2(self) -> ir.Type:
        return self.vec(2, Int8.ir_type)

    @property
    def i8x4(self) -> ir.Type:
        return self.vec(4, Int8.ir_type)

    @property
    def i8x8(self) -> ir.Type:
        return self.vec(8, Int8.ir_type)

    @property
    def i8x16(self) -> ir.Type:
        return self.vec(16, Int8.ir_type)

    @property
    def i16(self) -> ir.Type:
        return Int16.ir_type

    @property
    def i16x2(self) -> ir.Type:
        return self.vec(2, Int16.ir_type)

    @property
    def i16x4(self) -> ir.Type:
        return self.vec(4, Int16.ir_type)

    @property
    def i16x8(self) -> ir.Type:
        return self.vec(8, Int16.ir_type)

    @property
    def i32(self) -> ir.Type:
        return Int32.ir_type

    @property
    def i32x2(self) -> ir.Type:
        return self.vec(2, Int32.ir_type)

    @property
    def i32x4(self) -> ir.Type:
        return self.vec(4, Int32.ir_type)

    @property
    def i64(self) -> ir.Type:
        return Int64.ir_type

    @property
    def i64x2(self) -> ir.Type:
        return self.vec(2, Int64.ir_type)

    @property
    def i128(self) -> ir.Type:
        return Int128.ir_type

    # ---- Float scalars & vectors ----
    @property
    def f16(self) -> ir.Type:
        return Float16.ir_type

    @property
    def f16x2(self) -> ir.Type:
        return self.vec(2, Float16.ir_type)

    @property
    def f16x4(self) -> ir.Type:
        return self.vec(4, Float16.ir_type)

    @property
    def f16x8(self) -> ir.Type:
        return self.vec(8, Float16.ir_type)

    @property
    def bf16(self) -> ir.Type:
        return BFloat16.ir_type

    @property
    def bf16x2(self) -> ir.Type:
        return self.vec(2, BFloat16.ir_type)

    @property
    def bf16x4(self) -> ir.Type:
        return self.vec(4, BFloat16.ir_type)

    @property
    def bf16x8(self) -> ir.Type:
        return self.vec(8, BFloat16.ir_type)

    @property
    def f32(self) -> ir.Type:
        return Float32.ir_type

    @property
    def f32x2(self) -> ir.Type:
        return self.vec(2, Float32.ir_type)

    @property
    def f32x4(self) -> ir.Type:
        return self.vec(4, Float32.ir_type)

    @property
    def f64(self) -> ir.Type:
        return Float64.ir_type


T: Types = Types()
""":meta private:"""


def address_space_from_attr(address_space):
    """Normalize core Fly address spaces while preserving target-specific attrs."""
    if isinstance(address_space, AddressSpace):
        return address_space
    if isinstance(address_space, int):
        try:
            return AddressSpace(address_space)
        except ValueError as exc:
            valid = ", ".join(f"{int(candidate)} ({candidate})" for candidate in AddressSpace)
            raise ValueError(f"unknown Fly address space integer {address_space}; expected one of: {valid}") from exc

    text = str(address_space)
    for candidate in AddressSpace:
        if text == str(candidate) or text == f"#fly<address_space {candidate}>":
            return candidate
    return address_space


def is_generic_address_space(
    address_space: AddressSpace | int | ir.Attribute,
    expected: AddressSpace,
) -> bool:
    """Whether ``address_space`` (an ``AddressSpace``, int or attribute) is the core address space ``expected``.

    :meta private:
    """
    if not isinstance(expected, AddressSpace):
        raise TypeError(f"expected must be an AddressSpace enum, got {type(expected).__name__}")
    return address_space_from_attr(address_space) == expected


def is_target_address_space(
    address_space: AddressSpace | int | ir.Attribute,
    expected: ir.Attribute,
) -> bool:
    """Whether ``address_space`` is the target-specific address space attribute ``expected``; never for a core space.

    :meta private:
    """
    if isinstance(expected, AddressSpace):
        raise TypeError("expected must be a target-specific address-space attribute; use is_generic_address_space")

    exp = address_space_from_attr(expected)
    actual = address_space_from_attr(address_space)
    if isinstance(actual, AddressSpace):
        return False
    return str(actual) == str(exp)


class Constexpr:
    """Type of a compile-time Python parameter or struct field, e.g. ``Constexpr[int]``; each value compiles separately.

    ``Constexpr[T]`` takes ``int``, ``bool``, ``float``, ``str``, ``tuple`` (of those, nested) or ``Callable`` (a
    lambda without free variables or globals). The value is part of the JIT cache key.
    """

    _annotation_cache: dict = {}
    _value_cache: dict = {}

    value_type: type | None = None
    """:meta private:"""
    value = None
    """:meta private:"""
    is_specialized: bool = False
    """:meta private:"""

    @staticmethod
    def _type_name(param) -> str:
        if Constexpr._is_callable_annotation(param):
            return "Callable"
        return getattr(param, "__name__", repr(param))

    @staticmethod
    def _is_callable_annotation(param) -> bool:
        if param is Callable or param is AbcCallable:
            return True
        return get_origin(param) is AbcCallable

    @staticmethod
    def _is_tuple_annotation(param) -> bool:
        return param is tuple or get_origin(param) is tuple

    @staticmethod
    def _is_supported_annotation(param) -> bool:
        return param in (int, bool, float, str, SparseElem) or Constexpr._is_tuple_annotation(param)

    @staticmethod
    def _scalar_cache_signature(value):
        if type(value) is bool:
            return (bool, value)
        if type(value) is int:
            return (int, value)
        if type(value) is float:
            return (float, value)
        if type(value) is str:
            return (str, value)
        return None

    @staticmethod
    def _tuple_cache_signature(value):
        return ("tuple", tuple(Constexpr.value_signature(item) for item in value))

    @staticmethod
    def _lambda_cache_signature(value):
        if not isinstance(value, types.FunctionType) or value.__name__ != "<lambda>":
            return None
        if value.__code__.co_freevars or value.__closure__:
            raise TypeError("Constexpr lambda values must not capture free variables")
        global_refs = [name for name in value.__code__.co_names if name in value.__globals__]
        if global_refs:
            raise TypeError(f"Constexpr lambda values must not reference globals: {global_refs}")
        defaults = value.__defaults__ or ()
        kwdefaults = value.__kwdefaults__ or {}
        if kwdefaults:
            raise TypeError("Constexpr lambda values must not use keyword-only defaults")
        return (
            "lambda",
            value.__code__.co_argcount,
            value.__code__.co_posonlyargcount,
            value.__code__.co_kwonlyargcount,
            value.__code__.co_nlocals,
            value.__code__.co_stacksize,
            value.__code__.co_flags,
            value.__code__.co_code,
            tuple(Constexpr._lambda_const_cache_signature(item) for item in value.__code__.co_consts),
            value.__code__.co_names,
            value.__code__.co_varnames,
            tuple(Constexpr.value_signature(item) for item in defaults),
        )

    @staticmethod
    def _lambda_const_cache_signature(value):
        if value is None:
            return (type(None), None)
        return Constexpr.value_signature(value)

    @staticmethod
    def value_signature(value):
        """Return the hashable cache signature of a constexpr value.

        :meta private:
        """
        scalar_sig = Constexpr._scalar_cache_signature(value)
        if scalar_sig is not None:
            return scalar_sig
        if isinstance(value, tuple):
            return Constexpr._tuple_cache_signature(value)
        if isinstance(value, SparseElem):
            return ("SparseElem", value.sparsity, value.raw_type.__module__, value.raw_type.__qualname__)
        lambda_sig = Constexpr._lambda_cache_signature(value)
        if lambda_sig is not None:
            return lambda_sig
        raise TypeError(
            "Constexpr values support only int, bool, float, str, tuples of those scalar values, "
            "and lambdas without free variables"
        )

    def __class_getitem__(cls, param):
        if cls is not Constexpr:
            raise TypeError(f"{cls.__name__} cannot be re-parametrized")
        if not Constexpr._is_supported_annotation(param) and not Constexpr._is_callable_annotation(param):
            raise TypeError(
                "Constexpr[...] supports only int, bool, float, str, tuple, or Callable annotations; " f"got {param!r}"
            )
        cached = Constexpr._annotation_cache.get(param)
        if cached is not None:
            return cached
        result = type(
            f"Constexpr[{Constexpr._type_name(param)}]",
            (Constexpr,),
            {
                "__origin__": Constexpr,
                "__args__": (param,),
                "value_type": param,
                "value": None,
                "is_specialized": False,
            },
        )
        Constexpr._annotation_cache[param] = result
        return result

    @classmethod
    def _specialize(cls, value):
        cache_key = Constexpr.value_signature(value)
        cached = Constexpr._value_cache.get(cache_key)
        if cached is not None:
            return cached
        result = type(
            f"Constexpr[{value!r}]",
            (Constexpr,),
            {
                "__origin__": Constexpr,
                "__args__": (type(value),),
                "value_type": type(value),
                "value": value,
                "is_specialized": True,
            },
        )
        Constexpr._value_cache[cache_key] = result
        return result

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        if values:
            raise ValueError(f"{cls.__name__} expects 0 ir.Values, got {len(values)}")
        if not cls.is_specialized:
            raise TypeError(
                f"{cls.__name__} must be value-specialized (e.g. Constexpr[42]) "
                f"before reconstruction; the surrounding type did not bind a value."
            )
        return cls.value

    @classmethod
    def __extract_to_ir_values__(cls):
        return []

    @classmethod
    def __get_ir_types__(cls):
        return []

    def __c_abi_spec__(self):
        return []

    @classmethod
    def __coerce__(cls, value):
        inner = cls.value_type
        if inner is not None:
            if Constexpr._is_callable_annotation(inner):
                lambda_sig = Constexpr._lambda_cache_signature(value)
                if lambda_sig is None:
                    raise TypeError(f"expects lambda without free variables, got {type(value).__name__}")
            elif Constexpr._is_tuple_annotation(inner):
                if not isinstance(value, tuple):
                    raise TypeError(f"expects tuple, got {type(value).__name__}")
                Constexpr.value_signature(value)
            elif inner in (int, bool, float, str):
                if type(value) is not inner:
                    raise TypeError(f"expects {inner.__name__}, got {type(value).__name__}")
                Constexpr.value_signature(value)
            elif not isinstance(value, inner):
                raise TypeError(f"expects {getattr(inner, '__name__', repr(inner))}, got {type(value).__name__}")
            else:
                Constexpr.value_signature(value)
        return value

    @classmethod
    def __specialize_for_value__(cls, value):
        if cls.is_specialized:
            return cls
        return Constexpr._specialize(value)

    @staticmethod
    def is_constexpr_annotation(annotation) -> bool:
        """Whether ``annotation`` is ``Constexpr`` or a ``Constexpr[...]`` type.

        :meta private:
        """
        if annotation is Constexpr:
            return True
        return isinstance(annotation, type) and issubclass(annotation, Constexpr)


class BuiltinDslType(ir.Value):
    """Base class of the DSL values that wrap one MLIR value of a Fly type, such as ``Layout`` and ``Tensor``."""

    def __init__(self, value: ir.Value) -> None:
        """Wrap ``value``, an MLIR value of this class's type; functions return these values already wrapped.

        :meta private:
        """
        super().__init__(value)

    def __str__(self):
        type_str = self.type.__str__()
        return f"{type(self).__name__}{type_str[type_str.find('<') : type_str.rfind('>') + 1]}"

    def __repr__(self):
        return f"{type(self).__name__}<{super().__str__()}>"

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        return cls(values[0])

    def __extract_to_ir_values__(self):
        return [self]


@ir.register_value_caster(IntTupleType.static_typeid, replace=True)
class IntTuple(BuiltinDslType):
    """A nested tuple of integers (a shape, stride or coordinate); each leaf is a static int or a dynamic value."""

    @property
    def rank(self) -> int:
        """Number of top-level modes; 1 for a leaf."""
        return self.type.rank

    @property
    def depth(self) -> int:
        """Nesting depth, 0 for a leaf, 1 for a flat tuple, one more per level of nesting."""
        return self.type.depth

    @property
    def is_leaf(self) -> bool:
        """Whether this is a single integer rather than a tuple."""
        return self.type.is_leaf

    @property
    def is_static(self) -> bool:
        """Whether every leaf is known at compile time."""
        return self.type.is_static

    @property
    def get_static_leaf_int(self) -> int:
        """The value of a static leaf as a Python int; raises ``ValueError`` for a tuple or a dynamic leaf."""
        if not self.type.is_leaf or not self.type.is_static:
            raise ValueError("IntTuple is not a static leaf")
        return self.type.get_static_leaf_int

    @staticmethod
    def _static_leaf_to_py(ty):
        if ty.is_leaf_basis:
            bt = ty.get_leaf_as_basis
            return Basis(bt.value, list(bt.modes))
        return ty.static_value

    @staticmethod
    def _dynamic_leaf_to_py(ty, value):
        value = as_dsl_value(value)
        if ty.is_leaf_basis:
            return Basis(value, list(ty.get_leaf_as_basis.modes))
        return value

    @staticmethod
    def _static_to_py_value(ty):
        if ty.is_leaf:
            return IntTuple._static_leaf_to_py(ty)
        return tuple(IntTuple._static_to_py_value(ty.at(i)) for i in range_constexpr(ty.rank))

    def _rebuild_py_value(self, leaf_iter):
        if self.is_leaf:
            if self.is_static:
                return IntTuple._static_leaf_to_py(self.type)
            return next(leaf_iter)
        return tuple(get_(self, i)._rebuild_py_value(leaf_iter) for i in range_constexpr(self.rank))

    @dsl_loc_tracing
    def to_py_value(self) -> int | Integer | Basis | tuple:
        """Return the value as Python data: nested tuples of ints (static leaves) and DSL integers (dynamic leaves).

        A leaf returns its value alone; a basis leaf returns a ``Basis``.

        :prefer: ``fx.IntTuple.unpack``; the same value; ``unpack`` is the common name
        """
        if self.is_static:
            return IntTuple._static_to_py_value(self.type)
        leaves = get_leaves(self, dynamic_only=True)
        leaf_iter = iter(leaves)
        return self._rebuild_py_value(leaf_iter)

    @dsl_loc_tracing
    def unpack(self) -> int | Integer | Basis | tuple:
        """Return the value as Python data: nested tuples of ints for static leaves, DSL integers for dynamic ones.

        A leaf returns its value alone and a basis leaf a ``Basis``, e.g. ``m, n = tensor.shape.unpack()``.
        """
        return self.to_py_value()

    @dsl_loc_tracing
    def __getitem__(self, mode: int | Sequence[int]) -> IntTuple:
        if isinstance(mode, int):
            mode = [mode]
        if self.rank <= mode[0]:
            raise IndexError(f"Index {mode[0]} out of range for int tuple with rank {self.rank}")
        return get_(self, mode)


@ir.register_value_caster(TileType.static_typeid, replace=True)
class Tile(BuiltinDslType):
    """A tiler built by ``make_tile``: a tuple whose modes are ints, ``Layout`` values or ``None``."""

    @property
    def rank(self) -> int:
        """Number of top-level modes."""
        return self.type.rank

    @dsl_loc_tracing
    def unpack(self) -> tuple | int | Layout | None:
        """Return the modes as Python data: int modes as ints, layout modes as ``Layout`` values, ``None`` as ``None``.

        Mirrors ``IntTuple.unpack``: nested modes become tuples. A dynamic layout
        mode is rebuilt from the tile's runtime leaves, which follow the modes in order.
        """
        leaves = None

        def dynamic_leaf_count(ty):
            if ty.is_leaf:
                return 0 if ty.is_static else 1
            return sum(dynamic_leaf_count(ty.at(i)) for i in range_constexpr(ty.rank))

        def int_tuple(ty):
            nonlocal leaves
            if ty.is_static:
                return static(ty)
            if leaves is None:
                leaves = iter(fly.GetLeavesOp(self).results)
            return fly.make_int_tuple(ty, [next(leaves) for _ in range_constexpr(dynamic_leaf_count(ty))])

        def to_py_value(ty):
            ty = ty.maybe_downcast()
            if isinstance(ty, LayoutType):
                if ty.is_static:
                    return static(ty)
                return make_layout(int_tuple(IntTupleType(ty.shape)), int_tuple(IntTupleType(ty.stride)))
            if not isinstance(ty, TileType):
                return IntTuple._static_to_py_value(ty)
            if ty.is_leaf:
                return to_py_value(ty.at(0))
            return tuple(to_py_value(ty.at(i)) for i in range_constexpr(ty.rank))

        return to_py_value(self.type)


@ir.register_value_caster(LayoutType.static_typeid, replace=True)
class Layout(BuiltinDslType):
    """A function from coordinates to indices given by a shape and a stride: ``index = sum(coord_i * stride_i)``."""

    @property
    def rank(self) -> int:
        """Number of top-level modes of the shape."""
        return self.type.rank

    @property
    def depth(self) -> int:
        """Nesting depth of the shape, 0 for a single integer, 1 for a flat tuple, one more per level of nesting."""
        return self.type.depth

    @property
    def is_leaf(self) -> bool:
        """Whether the shape is a single integer."""
        return self.type.is_leaf

    @property
    def is_static(self) -> bool:
        """Whether shape and stride are both known at compile time."""
        return self.type.is_static

    @property
    def is_static_shape(self) -> bool:
        """Whether the shape is known at compile time.

        :prefer: the same as ``layout.shape.is_static``
        """
        return self.type.is_static_shape

    @property
    def is_static_stride(self) -> bool:
        """Whether the stride is known at compile time.

        :prefer: the same as ``layout.stride.is_static``
        """
        return self.type.is_static_stride

    @property
    @dsl_loc_tracing
    def shape(self) -> IntTuple:
        """The shape, the extent of each mode."""
        return get_shape(self)

    @property
    @dsl_loc_tracing
    def stride(self) -> IntTuple:
        """The stride, the index step of each mode."""
        return get_stride(self)

    @dsl_loc_tracing
    def __getitem__(self, mode: int | Sequence[int]) -> Layout:
        if isinstance(mode, int):
            mode = [mode]
        if self.rank <= mode[0]:
            raise IndexError(f"Index {mode[0]} out of range for layout with rank {self.rank}")
        return get_(self, mode)

    @dsl_loc_tracing
    def __call__(self, *coord: IntTuple) -> IntTuple | Layout:
        if not isinstance(coord, IntTuple):
            coord = make_int_tuple(coord)

        if has_none(coord):
            return slice(self, coord)
        else:
            return crd2idx(coord, self)

    @dsl_loc_tracing
    def get_hier_coord(self, index: IntTuple) -> IntTuple:
        """Return the coordinate of ``index`` with leaves ``(index // stride_i) % shape_i``, nested like the shape."""
        return idx2crd(index, self)

    @dsl_loc_tracing
    def get_flat_coord(self, index: IntTuple) -> IntTuple:
        """Return one coordinate per top-level mode: that mode's part of ``get_hier_coord(index)`` as a 1-D index.

        The 1-D index within a mode is column-major (the first sub-mode varies fastest).
        """
        return get_flat_coord(index, self)

    @dsl_loc_tracing
    def get_1d_coord(self, index: IntTuple) -> IntTuple:
        """Return ``get_hier_coord(index)`` as one column-major index into the shape."""
        return get_1d_coord(index, self)


@ir.register_value_caster(SwizzleType.static_typeid, replace=True)
class Swizzle(BuiltinDslType):
    """A static index swizzle: ``i ^ ((i >> shift) & (((1 << mask) - 1) << base))`` for ``shift >= 0``."""

    @property
    def is_static(self) -> bool:
        """Always ``True``; a swizzle is known at compile time."""
        return True

    @property
    def mask(self) -> int:
        """Number of bits the swizzle XORs; 0 is the identity."""
        return self.type.mask

    @property
    def base(self) -> int:
        """Number of low bits the swizzle neither reads nor changes."""
        return self.type.base

    @property
    def shift(self) -> int:
        """How far above the changed bits the XORed-in bits lie; negative when they lie below."""
        return self.type.shift


@ir.register_value_caster(CoordSwizzleType.static_typeid, replace=True)
class CoordSwizzle(BuiltinDslType):
    """A static coordinate swizzle: ``col ^= ((row >> base_row) & ((1 << mask) - 1)) << base_col``."""

    @property
    def is_static(self) -> bool:
        """Always ``True``; a swizzle is known at compile time."""
        return True

    @property
    def mask(self) -> int:
        """Number of row bits XORed into the column; 0 is the identity."""
        return self.type.mask

    @property
    def base_row(self) -> int:
        """Lowest bit of the row coordinate that is read."""
        return self.type.base_row

    @property
    def mode_row(self) -> list[int]:
        """Mode path of the row coordinate within the input coordinate."""
        return self.type.mode_row

    @property
    def base_col(self) -> int:
        """Lowest bit of the column coordinate that is changed."""
        return self.type.base_col

    @property
    def mode_col(self) -> list[int]:
        """Mode path of the column coordinate within the input coordinate."""
        return self.type.mode_col


@ir.register_value_caster(ComposedLayoutType.static_typeid, replace=True)
class ComposedLayout(BuiltinDslType):
    """A layout ``inner(offset + outer(coord))``: an outer layout, a constant offset, and an inner layout or swizzle."""

    @property
    def rank(self) -> int:
        """Number of top-level modes of the shape (the outer layout's)."""
        return self.type.rank

    @property
    def depth(self) -> int:
        """Nesting depth of the shape (the outer layout's), 0 for a single integer, 1 for a flat tuple."""
        return self.type.depth

    @property
    def is_leaf(self) -> bool:
        """Whether the shape (the outer layout's) is a single integer."""
        return self.type.is_leaf

    @property
    def is_static(self) -> bool:
        """Whether inner, offset and outer are all known at compile time."""
        return self.type.is_static

    @property
    def is_static_outer(self) -> bool:
        """Whether the outer layout is known at compile time.

        :prefer: the same as ``composed_layout.outer.is_static``
        """
        return self.type.is_static_outer

    @property
    def is_static_inner(self) -> bool:
        """Whether the inner layout or swizzle is known at compile time.

        :prefer: the same as ``composed_layout.inner.is_static``
        """
        return self.type.is_static_inner

    @property
    def is_static_offset(self) -> bool:
        """Whether the offset is known at compile time.

        :prefer: the same as ``composed_layout.offset.is_static``
        """
        return self.type.is_static_offset

    @property
    def shape(self) -> IntTuple:
        """The shape, which is the outer layout's shape."""
        return get_shape(self)

    @property
    def stride(self) -> IntTuple:
        """Always raises ``TypeError``; a composed layout has no single stride."""
        raise TypeError("ComposedLayout doesn't have a meaningful stride")

    @property
    @dsl_loc_tracing
    def inner(self) -> Layout | Swizzle | CoordSwizzle | ComposedLayout:
        """The function applied last, to ``offset + outer(coord)``, a layout or a swizzle."""
        return composed_get_inner(self)

    @property
    @dsl_loc_tracing
    def offset(self) -> IntTuple:
        """The constant added to the outer layout's result."""
        return composed_get_offset(self)

    @property
    @dsl_loc_tracing
    def outer(self) -> Layout | ComposedLayout:
        """The layout applied first, to the coordinate."""
        return composed_get_outer(self)

    @dsl_loc_tracing
    def __getitem__(self, mode: int | Sequence[int]) -> ComposedLayout:
        if isinstance(mode, int):
            mode = [mode]
        if self.rank <= mode[0]:
            raise IndexError(f"Index {mode[0]} out of range for composed layout with rank {self.rank}")
        return get_(self, mode)

    @dsl_loc_tracing
    def __call__(self, *coord: IntTuple) -> IntTuple | ComposedLayout:
        if not isinstance(coord, IntTuple):
            coord = make_int_tuple(coord)

        if has_none(coord):
            return slice(self, coord)
        else:
            return crd2idx(coord, self)


@ir.register_value_caster(PointerType.static_typeid, replace=True)
class Pointer(BuiltinDslType):
    """A typed pointer in an address space; ``ptr + n`` moves it ``n`` elements and ``ptr[i]`` loads element ``i``."""

    _alias_cache = {}

    def __class_getitem__(cls, params):
        """Specialize a storable pointer as ``Pointer[dtype, space, alignment]``.

        ``space`` is Global or Shared; ``alignment`` describes the pointee address
        in bytes and defaults to the element byte width rounded up. Swizzled
        pointers are unsupported. Global/Shared addresses occupy 8/4 storage bytes.
        """
        if cls is not Pointer:
            raise TypeError(f"{cls.__name__} is already specialized; use Pointer[dtype, space, alignment]")
        if not isinstance(params, tuple) or len(params) not in (2, 3):
            raise TypeError("Pointer expects Pointer[dtype, space] or Pointer[dtype, space, alignment]")
        dtype, space = params[:2]
        alignment = params[2] if len(params) == 3 else None
        is_sparse = isinstance(dtype, SparseElem)
        if not is_sparse and (
            not isinstance(dtype, type)
            or not issubclass(dtype, Numeric)
            or dtype._ir_type is None
            or issubclass(dtype, Index)
        ):
            raise TypeError("Pointer dtype must be a concrete fixed-width Numeric type or SparseElem")

        if isinstance(space, bool):
            raise TypeError("Pointer address space must be Global or Shared")
        space = address_space_from_attr(space)
        if space not in (AddressSpace.Global, AddressSpace.Shared):
            raise TypeError("Storable Pointer supports only Global and Shared address spaces")

        raw_bits = dtype.raw_width if is_sparse else dtype.width
        elem_bytes = (raw_bits + 7) // 8
        if alignment is None:
            alignment = elem_bytes
        if isinstance(alignment, bool) or not isinstance(alignment, int):
            raise TypeError("Pointer alignment must be an integer byte count")
        if alignment <= 0 or alignment > 0x7FFFFFFF or alignment % elem_bytes:
            raise ValueError(f"Pointer alignment must be a positive int32 multiple of element byte size {elem_bytes}")

        key = (dtype, space, alignment)
        cached = Pointer._alias_cache.get(key)
        if cached is not None:
            return cached

        pointer_bytes = 8 if space == AddressSpace.Global else 4

        def __init__(self, value):
            if not isinstance(value, Pointer):
                raise TypeError(f"{type(self).__name__} expects a Pointer, got {type(value).__name__}")
            if value.type.element_type != dtype.ir_type or value.address_space != space:
                raise TypeError(
                    f"{type(self).__name__} expects matching element type and address space, got {value.type}"
                )
            if value.type.swizzle.mask != 0:
                raise TypeError(f"{type(self).__name__} does not support swizzled pointers")
            if value.alignment % alignment:
                raise TypeError(f"{type(self).__name__} requires alignment {alignment}, got {value.alignment}")
            target = type(self).ir_type
            if value.type != target:
                # Weaken the alignment promise in the IR type as well as in Python.
                value = recast_iter(target, value)
            Pointer.__init__(self, value)

        def __coerce__(cls, value):
            return value if isinstance(value, cls) else cls(value)

        def __peek_from_ptr__(cls, ptr):
            return ptr_load(ptr, cls)

        def __poke_into_ptr__(cls, ptr, value):
            ptr_store(cls.__coerce__(value), ptr)

        dtype_name = repr(dtype) if is_sparse else dtype.__name__
        suffix = f", {alignment}" if alignment != elem_bytes else ""
        alias = type(
            f"Pointer[{dtype_name}, {space}{suffix}]",
            (Pointer,),
            {
                "__module__": Pointer.__module__,
                "__init__": __init__,
                "__coerce__": classmethod(__coerce__),
                "ir_type": lazy_classattr(lambda: PointerType.get(dtype.ir_type, space, alignment)),
                "element_type": property(lambda self: dtype),
                "__dsl_size_of__": classmethod(lambda cls: pointer_bytes),
                "__dsl_align_of__": classmethod(lambda cls: pointer_bytes),
                "__peek_from_ptr__": classmethod(__peek_from_ptr__),
                "__poke_into_ptr__": classmethod(__poke_into_ptr__),
            },
        )
        Pointer._alias_cache[key] = alias
        return alias

    @property
    def element_type(self) -> type[Numeric] | SparseElem:
        """The element type, the same as ``dtype``.

        :prefer: ``fx.Pointer.dtype``; the same value; ``dtype`` is the common name
        """
        return _element_type_from_ir(self.type.element_type)

    @property
    def dtype(self) -> type[Numeric] | SparseElem:
        """The element type, such as ``Float32`` or ``SparseElem(2, Float16)``."""
        return self.element_type

    @property
    def value_type(self) -> type[Numeric] | SparseElem:
        """The element type, the same as ``dtype``.

        :prefer: ``fx.Pointer.dtype``; the same value; ``dtype`` is the common name
        """
        return self.element_type

    @property
    def address_space(self) -> AddressSpace | ir.Attribute:
        """The address space, an ``AddressSpace`` member or a target-specific attribute."""
        return address_space_from_attr(self.type.address_space)

    @property
    def memspace(self) -> AddressSpace | ir.Attribute:
        """The address space, the same as ``address_space``.

        :prefer: ``fx.Pointer.address_space``; the same value; ``address_space`` is the common name
        """
        return self.address_space

    @property
    def alignment(self) -> int:
        """Known alignment of the address in bytes, a Python int."""
        return self.type.alignment

    @property
    def llvm_ptr(self) -> ir.Value:
        """The same address as an ``!llvm.ptr`` value in the target's numbered address space."""
        return to_llvm_ptr(self)

    @dsl_loc_tracing
    def load(self, dtype: type[Numeric] | type[Vector] = None):
        """Load one value at the pointer: an element, or a scalar or vector of type ``dtype`` such as ``Float32x4``."""
        return ptr_load(self, result_type=dtype)

    @dsl_loc_tracing
    def store(self, value: Numeric | Vector | int | float | bool) -> fly.PtrStoreOp:
        """Store ``value``, a scalar or vector, at the pointer; a Python number is converted to the element type."""
        if isinstance(value, (bool, int, float)):
            elem_ty = self.element_type
            if isinstance(elem_ty, SparseElem):
                raise TypeError(
                    "Pointer.store on a sparse pointer requires a vector value or recast_iter to the raw element type"
                )
            value = elem_ty(value)
        return ptr_store(value, self)

    @dsl_loc_tracing
    def __getitem__(self, offset: Integer) -> Numeric:
        return (self + offset).load()

    @dsl_loc_tracing
    def __setitem__(
        self,
        offset: Integer,
        value: Numeric,
    ) -> None:
        (self + offset).store(value)

    @dsl_loc_tracing
    def __add__(self, offset: Integer) -> Pointer:
        return add_offset(self, offset)

    __radd__ = __add__

    @dsl_loc_tracing
    def __sub__(self, offset: Integer) -> Pointer:
        if isinstance(offset, ir.Value) and not isinstance(offset, ArithValue):
            offset = ArithValue(offset)
        return add_offset(self, -offset)

    @dsl_loc_tracing
    def view(self, layout: Layout | ComposedLayout) -> Tensor:
        """Return a ``Tensor`` that views the memory at the pointer through ``layout``; nothing is copied."""
        return make_view(self, layout)


@ir.register_value_caster(MemRefType.static_typeid, replace=True)
@ir.register_value_caster(CoordTensorType.static_typeid, replace=True)
class Tensor(BuiltinDslType):
    """A layout over an iterator: a ``Pointer`` to memory or registers, or a base coordinate (a coordinate tensor)."""

    @property
    def element_type(self) -> type[Numeric] | SparseElem:
        """The element type, the same as ``dtype``.

        :prefer: ``fx.Tensor.dtype``; the same value; ``dtype`` is the common name
        """
        if isinstance(self.type, CoordTensorType):
            raise TypeError("CoordTensor doesn't have an element type")
        return _element_type_from_ir(self.type.element_type)

    @property
    def dtype(self) -> type[Numeric] | SparseElem:
        """The element type, such as ``Float32`` or ``SparseElem(2, Float16)``; raises ``TypeError`` for a coordinate tensor."""
        return self.element_type

    @property
    def value_type(self) -> type[Numeric] | SparseElem:
        """The element type, the same as ``dtype``.

        :prefer: ``fx.Tensor.dtype``; the same value; ``dtype`` is the common name
        """
        return self.element_type

    @property
    def address_space(self) -> AddressSpace | ir.Attribute:
        """The address space of the memory, an ``AddressSpace`` member or a target-specific attribute."""
        return address_space_from_attr(self.type.address_space)

    @property
    def memspace(self) -> AddressSpace | ir.Attribute:
        """The address space, the same as ``address_space``.

        :prefer: ``fx.Tensor.address_space``; the same value; ``address_space`` is the common name
        """
        return self.address_space

    @property
    def alignment(self) -> int:
        """Known alignment of the base address in bytes, a Python int."""
        return self.type.alignment

    @property
    def leading_dim(self) -> int | tuple[int, ...] | None:
        """The first mode whose stride is statically 1, as an int, a tuple path into nested modes, or ``None``."""
        return self.type.leading_dim

    @property
    def layout(self) -> Layout | ComposedLayout:
        """The layout from coordinates to element offsets; a ``ComposedLayout`` for a swizzled tensor."""
        return get_layout(self)

    @property
    def shape(self) -> IntTuple:
        """The shape of the layout."""
        return self.layout.shape

    @property
    def stride(self) -> IntTuple:
        """The stride of the layout; raises ``TypeError`` for a composed layout."""
        return self.layout.stride

    @property
    def iter(self) -> Pointer | IntTuple:
        """The iterator the layout offsets, a ``Pointer`` or the base coordinate of a coordinate tensor."""
        return get_iter(self)

    @dsl_loc_tracing
    def ref(self, *coord: IntTuple | None) -> Tensor:
        """Return a view at ``coord`` without loading any elements.

        Pass the coordinate as one argument or its modes separately.
        ``t.ref(i, j)`` and ``t.ref((i, j))`` refer to the same element.
        A full coordinate gives an outer layout of ``1:0``. A coordinate
        containing ``None`` preserves the layout returned by ``slice``.
        """
        if not coord:
            raise TypeError("Tensor.ref requires at least one coordinate argument")
        point = coord[0] if len(coord) == 1 else coord
        if point is None:
            return self

        point = _coerce_int_tuple(point)
        view = slice(self, point)
        return view if has_none(point) else coalesce(view)

    @dsl_loc_tracing
    def view(self, layout: Layout | ComposedLayout) -> Tensor:
        """Reuse this tensor's iterator with ``layout`` replacing its entire layout, without copying."""
        if (
            isinstance(layout, ComposedLayout)
            and isinstance(self.type, MemRefType)
            and self.address_space == AddressSpace.Register
        ):
            raise ValueError("Tensor.view does not support ComposedLayout for register tensors")
        old, new = cosize(self), cosize(layout)
        if old.is_static and new.is_static:
            old_size, new_size = old.get_static_leaf_int, new.get_static_leaf_int
            if new_size > old_size:
                raise ValueError(f"Tensor.view layout cosize {new_size} exceeds the original cosize {old_size}")
        return make_view(self.iter, layout)

    @dsl_loc_tracing
    def __getitem__(self, coord: IntTuple) -> Numeric | IntTuple | Tensor:
        if not isinstance(coord, IntTuple):
            coord = make_int_tuple(coord)

        if has_none(coord):
            return slice(self, coord)
        else:
            return memref_load(self, coord)

    @dsl_loc_tracing
    def __setitem__(
        self,
        coord: IntTuple,
        value: Numeric | Vector,
    ) -> None:
        if not isinstance(coord, IntTuple):
            coord = make_int_tuple(coord)

        if has_none(coord):
            self.__getitem__(coord).store(value)
        else:
            memref_store(value, self, coord)

    @dsl_loc_tracing
    def load(self, dtype: type[Numeric] | None = None) -> Vector:
        """Read every element into a ``Vector`` shaped like the tensor, optionally reinterpreting elements as ``dtype``."""
        return memref_load_vec(self, dtype=dtype)

    @dsl_loc_tracing
    def store(self, vector: Vector) -> ir.OpView:
        """Write the elements of ``vector`` to the tensor, the inverse of ``load``."""
        return memref_store_vec(vector, self)

    @dsl_loc_tracing
    def recast(self, new_type: type[Numeric] | SparseElem | ir.Type) -> Tensor:
        """Reinterpret this tensor as holding elements of ``new_type`` over the same physical storage, like ``cute::recast``."""
        from .derived import recast as _recast_tensor

        return _recast_tensor(new_type, self)

    @dsl_loc_tracing
    def fill(self, value: Numeric) -> ir.OpView:
        """Set every element to ``value``, converted to the element type."""
        if isinstance(self.dtype, SparseElem):
            logical_count = size(self).to_py_value()
            if not isinstance(logical_count, int):
                raise TypeError("Tensor.fill requires a static shape")
            if logical_count % self.dtype.sparsity != 0:
                raise ValueError(
                    f"Tensor.fill logical size {logical_count} is not divisible by sparsity {self.dtype.sparsity}"
                )
            filled_vec = full((logical_count // self.dtype.sparsity,), value, self.dtype.raw_type)
            return self.store(filled_vec)
        filled_vec = full(self.shape.to_py_value(), value, self.dtype)
        return self.store(filled_vec)


@ir.register_value_caster(CopyAtomType.static_typeid, replace=True)
class CopyAtom(BuiltinDslType):
    """A copy atom (``make_copy_atom``): one copy operation with (thread, value) layouts for source and destination."""

    @property
    def val_bits(self) -> int:
        """Bits per value that the (thread, value) layouts count in, a Python int."""
        return self.type.val_bits

    @property
    def sparsity(self) -> int:
        """Sparsity factor of the copy atom's element type (1 for dense elements)."""
        return self.type.sparsity

    @property
    def thr_layout(self) -> Layout:
        """Static layout of the threads that perform one atom (``1:1`` for a single thread)."""
        return static(self.type.thr_layout)

    @property
    def thr_id(self) -> Layout:
        """The thread layout, the same as ``thr_layout``.

        :prefer: ``fx.CopyAtom.thr_layout``; the same layout; ``thr_layout`` is the common name
        """
        return self.thr_layout

    @property
    def layout_src_tv(self) -> Layout:
        """Static layout from (thread, value) to the source value's index in one atom, in ``val_bits`` units."""
        return static(self.type.tv_layout_src)

    @property
    def layout_dst_tv(self) -> Layout:
        """Static layout from (thread, value) to the destination value's index in one atom, in ``val_bits`` units."""
        return static(self.type.tv_layout_dst)

    @property
    def layout_ref_tv(self) -> Layout:
        """Static reference (thread, value) layout of one atom; its two mode sizes are the thread and value counts."""
        return static(self.type.tv_layout_ref)

    @overload
    def set_value(self, field: str, value: Numeric | IntTuple) -> CopyAtom: ...
    @overload
    def set_value(self, field: dict[str, Numeric | IntTuple]) -> CopyAtom: ...

    @dsl_loc_tracing
    def set_value(
        self,
        field: str | dict[str, Numeric | IntTuple],
        value: Numeric | IntTuple | None = None,
    ) -> CopyAtom:
        """Return a new atom with state ``field`` set to ``value`` (or each field of a dict); ``self`` is unchanged."""
        if isinstance(field, dict):
            result = self
            for k, v in field.items():
                if not isinstance(v, ir.Value):
                    v = as_ir_value(v)
                result = atom_set_value(result, k, v)
            return result
        if not isinstance(value, ir.Value):
            value = as_ir_value(value)
        return atom_set_value(self, field, value)


@ir.register_value_caster(MmaAtomType.static_typeid, replace=True)
class MmaAtom(BuiltinDslType):
    """An MMA atom (``make_mma_atom``): one matrix multiply-accumulate with (thread, value) layouts for A, B and C."""

    @property
    def thr_layout(self) -> Layout:
        """Static layout of the threads that perform one atom."""
        return static(self.type.thr_layout)

    @property
    def thr_id(self) -> Layout:
        """The thread layout, the same as ``thr_layout``.

        :prefer: ``fx.MmaAtom.thr_layout``; the same layout; ``thr_layout`` is the common name
        """
        return self.thr_layout

    @property
    def shape_mnk(self) -> IntTuple:
        """The static ``(M, N, K)`` shape of one atom."""
        return static(self.type.shape_mnk)

    @property
    def layout_A_tv(self) -> Layout:
        """Static layout from (thread, value) to the column-major index ``m + M * k`` of an A element of the atom."""
        return static(self.type.tv_layout_a)

    @property
    def layout_B_tv(self) -> Layout:
        """Static layout from (thread, value) to the column-major index ``n + N * k`` of a B element of the atom."""
        return static(self.type.tv_layout_b)

    @property
    def layout_C_tv(self) -> Layout:
        """Static layout from (thread, value) to the column-major index ``m + M * n`` of a C element of the atom."""
        return static(self.type.tv_layout_c)

    @overload
    def set_value(self, field: str, value: Numeric | IntTuple) -> MmaAtom: ...
    @overload
    def set_value(self, field: dict[str, Numeric | IntTuple]) -> MmaAtom: ...

    @dsl_loc_tracing
    def set_value(
        self,
        field: str | dict[str, Numeric | IntTuple],
        value: Numeric | IntTuple | None = None,
    ) -> MmaAtom:
        """Return a new atom with state ``field`` set to ``value`` (or each field of a dict); ``self`` is unchanged."""
        if isinstance(field, dict):
            result = self
            for k, v in field.items():
                if not isinstance(v, ir.Value):
                    v = as_ir_value(v)
                result = atom_set_value(result, k, v)
            return result
        if not isinstance(value, ir.Value):
            value = as_ir_value(value)
        return atom_set_value(self, field, value)


@ir.register_value_caster(TiledCopyType.static_typeid, replace=True)
class TiledCopy(BuiltinDslType):
    """A tiled copy (``make_tiled_copy``): a copy atom over threads, mapping (thread, value) into a ``tile_mn`` tile."""

    @overload
    def set_value(self, field: str, value: Numeric | IntTuple) -> TiledCopy: ...
    @overload
    def set_value(self, field: dict[str, Numeric | IntTuple]) -> TiledCopy: ...

    @dsl_loc_tracing
    def set_value(
        self,
        field: str | dict[str, Numeric | IntTuple],
        value: Numeric | IntTuple | None = None,
    ) -> TiledCopy:
        """Return a new tiled copy with ``field`` set to ``value`` (or each field of a dict); ``self`` is unchanged."""
        if isinstance(field, dict):
            result = self
            for k, v in field.items():
                if not isinstance(v, ir.Value):
                    v = as_ir_value(v)
                result = atom_set_value(result, k, v)
            return result
        if not isinstance(value, ir.Value):
            value = as_ir_value(value)
        return atom_set_value(self, field, value)

    @property
    def tile_mn(self) -> Tile:
        """The tile that all threads of the tiled copy cover together, as given to ``make_tiled_copy``."""
        return static(self.type.tile_mn)

    @property
    def layout_tv_tiled(self) -> Layout:
        """The (thread, value) layout given to ``make_tiled_copy``, mapping into the ``tile_mn`` tile."""
        return static(self.type.layout_thr_val)

    @property
    def layout_src_tv_tiled(self) -> Layout:
        """Static layout from (thread, value) to the source element's index in the ``tile_mn`` tile."""
        return static(self.type.tiled_tv_layout_src)

    @property
    def layout_dst_tv_tiled(self) -> Layout:
        """Static layout from (thread, value) to the destination element's index in the ``tile_mn`` tile."""
        return static(self.type.tiled_tv_layout_dst)

    def get_slice(self, thr_idx: Int32) -> ThrCopy:
        """Return the ``ThrCopy`` of thread ``thr_idx``, which partitions source and destination tensors for it."""
        from .derived import ThrCopy

        return ThrCopy(self, thr_idx)

    def thr_slice(self, thr_idx: Int32) -> ThrCopy:
        """:prefer: ``fx.TiledCopy.get_slice``; the same method; ``get_slice`` is the common name"""
        return self.get_slice(thr_idx)


@ir.register_value_caster(TiledMmaType.static_typeid, replace=True)
class TiledMma(BuiltinDslType):
    """An MMA atom tiled over threads and repeated over the M, N and K modes (``make_tiled_mma``)."""

    @overload
    def set_value(self, field: str, value: Numeric | IntTuple) -> TiledMma: ...
    @overload
    def set_value(self, field: dict[str, Numeric | IntTuple]) -> TiledMma: ...

    @dsl_loc_tracing
    def set_value(
        self,
        field: str | dict[str, Numeric | IntTuple],
        value: Numeric | IntTuple | None = None,
    ) -> TiledMma:
        """Return a new tiled MMA with ``field`` set to ``value`` (or each field of a dict); ``self`` is unchanged."""
        if isinstance(field, dict):
            result = self
            for k, v in field.items():
                if not isinstance(v, ir.Value):
                    v = as_ir_value(v)
                result = atom_set_value(result, k, v)
            return result
        if not isinstance(value, ir.Value):
            value = as_ir_value(value)
        return atom_set_value(self, field, value)

    @property
    def mma_atom(self) -> MmaAtomType:
        """The MMA atom's type, an ``MmaAtomType`` (not an ``MmaAtom`` value)."""
        return self.type.mma_atom

    @property
    def atom_layout(self) -> Layout:
        """Static layout of the atoms over the ``(M, N, K)`` modes, as given to ``make_tiled_mma``."""
        return static(self.type.atom_layout)

    @property
    def permutation_mnk(self) -> Tile:
        """The ``(M, N, K)`` permutation tile given to ``make_tiled_mma``, with ``None`` modes when none was given."""
        return static(self.type.permutation)

    @property
    def tile_size_mnk(self) -> IntTuple:
        """The static ``(M, N, K)`` size of the whole tiled MMA."""
        return static(self.type.tile_size_mnk)

    @property
    def thr_layout_vmnk(self) -> Layout:
        """Static layout from (thread within the atom, M, N, K atom coordinate) to the thread index."""
        return static(self.type.thr_layout_vmnk)

    @property
    def tv_layout_A_tiled(self) -> Layout:
        """Static layout from (thread, value) to the column-major index of an A element in the ``M x K`` tile."""
        return static(self.type.tiled_tv_layout_a)

    @property
    def tv_layout_B_tiled(self) -> Layout:
        """Static layout from (thread, value) to the column-major index of a B element in the ``N x K`` tile."""
        return static(self.type.tiled_tv_layout_b)

    @property
    def tv_layout_C_tiled(self) -> Layout:
        """Static layout from (thread, value) to the column-major index of a C element in the ``M x N`` tile."""
        return static(self.type.tiled_tv_layout_c)

    @property
    def tv_layout_E_tiled(self) -> Layout:
        """Static layout from (thread, value) to the column-major index of a sparse metadata E element in the ``M x K`` tile."""
        return static(self.type.tiled_tv_layout_e)

    def get_slice(self, thr_idx: Int32) -> ThrMma:
        """Return the ``ThrMma`` of thread ``thr_idx``, which partitions the A, B and C tensors for it."""
        from .derived import ThrMma

        return ThrMma(self, thr_idx)

    def thr_slice(self, thr_idx: Int32) -> ThrMma:
        """:prefer: ``fx.TiledMma.get_slice``; the same method; ``get_slice`` is the common name"""
        return self.get_slice(thr_idx)

    @dsl_loc_tracing
    def make_fragment_A(
        self,
        a: Tensor,
        *,
        stages: int | None = None,
    ) -> Tensor:
        """Create the per-thread register fragment of A for the ``M x K`` tensor ``a``, with the atom's A element type.

        The static extents of ``a`` must be multiples of ``tile_size_mnk``; ``stages`` appends a mode of that many
        buffers.
        """
        return mma_make_fragment(MmaOperand.A, self, a, stages=stages)

    @dsl_loc_tracing
    def make_fragment_B(
        self,
        b: Tensor,
        *,
        stages: int | None = None,
    ) -> Tensor:
        """Create the per-thread register fragment of B for the ``N x K`` tensor ``b``, with the atom's B element type.

        The static extents of ``b`` must be multiples of ``tile_size_mnk``; ``stages`` appends a mode of that many
        buffers.
        """
        return mma_make_fragment(MmaOperand.B, self, b, stages=stages)

    @dsl_loc_tracing
    def make_fragment_C(
        self,
        c: Tensor,
        *,
        stages: int | None = None,
    ) -> Tensor:
        """Create the per-thread register fragment of C for the ``M x N`` tensor ``c``, with the atom's C element type.

        The static extents of ``c`` must be multiples of ``tile_size_mnk``; ``stages`` appends a mode of that many
        buffers.
        """
        return mma_make_fragment(MmaOperand.C, self, c, stages=stages)

    @dsl_loc_tracing
    def make_fragment_E(
        self,
        e: Tensor,
        *,
        stages: int | None = None,
    ) -> Tensor:
        """Create the per-thread register fragment of sparse metadata E for the ``M x K`` tensor ``e``.

        Uses the sparse MMA atom's ``ValTypeE`` (e.g. ``SparseElem(8, Int8)``) and ``ThrValLayoutE``; raises an error on
        dense MMA atoms that do not define a metadata operand.
        """
        return mma_make_fragment(MmaOperand.E, self, e, stages=stages)


@ir.register_value_caster(FastDivModType.static_typeid, replace=True)
class FastDivmodDivisor(BuiltinDslType):
    """A divisor with precomputed magic numbers, so ``x // d``, ``x % d`` and ``divmod(x, d)`` need no division.

    Dividing by it is then a multiply-high, an add and a shift::

        divisor = fx.FastDivmodDivisor(n)
        q, r = divmod(x, divisor)
        q = x // divisor
        r = x % divisor

    The divisor must be in [1, 2^(width-1)) and the dividend in
    [0, 2^(width-1)), where width is that of the divisor. ``divisor`` reads the
    divisor back, inside a kernel too. As a shape leaf, e.g.
    ``fx.make_shape(divisor, 8)``, it makes the layout algebra divide by it
    the same way.
    """

    def __init__(self, divisor: Int32 | Int64) -> None:
        """Create the divisor from ``divisor``, an ``Int32`` or ``Int64`` in ``[1, 2^(width-1))``.

        This computes the magic numbers once (``make_fast_divmod``): in a
        ``@flyc.jit`` function on the host, which passes the divisor to a kernel
        as one argument; in a kernel on the GPU.
        """
        if not (isinstance(divisor, ir.Value) and isinstance(divisor.type, FastDivModType)):
            divisor = make_fast_divmod(divisor)
        super().__init__(divisor)

    @property
    def width(self) -> int:
        """Bit width of the divisor, 32 or 64; a dividend may be at most this wide."""
        return self.type.divisor_type.width

    @property
    def divisor(self) -> Int32 | Int64:
        """The divisor value, read back as an ``Int32`` or ``Int64``."""
        return fast_divmod_get_divisor(self)

    def _dividend(self, dividend):
        dtype = Int32 if self.width == 32 else Int64
        if isinstance(dividend, ir.Value) and not isinstance(dividend, Numeric):
            dividend = as_dsl_value(dividend)
        dividend = as_numeric(dividend)
        if not isinstance(dividend, Integer) or dividend.width > self.width:
            raise TypeError(
                f"a {self.width}-bit FastDivmodDivisor cannot divide {type(dividend).__name__}; "
                f"pass an integer at most {self.width} bits wide"
            )
        return dividend if type(dividend) is dtype else dividend.to(dtype)

    def __rdivmod__(self, dividend: Integer) -> tuple[Integer, Integer]:
        return fast_divmod(self._dividend(dividend), self)

    def __rfloordiv__(self, dividend: Integer) -> Integer:
        return self.__rdivmod__(dividend)[0]

    def __rmod__(self, dividend: Integer) -> Integer:
        return self.__rdivmod__(dividend)[1]


class Stream:
    """The stream a ``@flyc.jit`` function launches kernels on, declared as ``stream: fx.Stream = fx.Stream(None)``.

    Without such a parameter the kernels launch on the default stream.
    """

    _is_stream_param = True

    def __init__(self, value=None) -> None:
        """Wrap ``value``: ``None`` for the default stream, an ``int`` raw stream handle, or a ``torch.cuda.Stream``.

        Any object with a ``cuda_stream`` attribute is read through it; other values raise ``ValueError`` at launch.
        """
        self.value = value

    def __get_ir_types__(self):
        return [gpu.AsyncTokenType.get()]

    def __cache_signature__(self):
        return (type(self),)

    def __c_abi_spec__(self):
        def fill(a, s):
            raw = a.value if hasattr(a, "_is_stream_param") else a
            if raw is None:
                s.value = 0
            elif isinstance(raw, int):
                s.value = raw
            elif hasattr(raw, "cuda_stream"):
                s.value = raw.cuda_stream
            else:
                raise ValueError(f"invalid stream value: {raw}")

        return [(ctypes.c_void_p, fill)]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        return Stream(values[0])

    def __extract_to_ir_values__(self):
        return [self.value]


class Tuple3D:
    """The three components of a GPU index such as ``fx.thread_idx``: ``.x``, ``.y``, ``.z`` as ``Int32``; iterable."""

    def __init__(self, factory, dtype=Int32):
        """Wrap ``factory``, called with ``"x"``, ``"y"`` or ``"z"``; each component is converted to ``dtype``.

        :meta private:
        """
        self.factory = factory
        self.dtype = dtype

    def __getattr__(self, name):
        if name in ("x", "y", "z"):
            from .meta import capture_user_location

            return self.dtype(self.factory(name, loc=capture_user_location()))
        raise AttributeError(name)

    def __iter__(self) -> Iterator[Int32]:
        return iter((self.x, self.y, self.z))


class Basis:
    """A stride leaf ``value * E<modes>`` that steps along the coordinate mode at path ``modes`` (identity layouts)."""

    def __init__(
        self,
        value: Integer | Basis,
        modes: int | Sequence[int],
    ) -> None:
        """Create ``value * E<modes>``; ``modes`` is a non-negative int or a path of them.

        A ``Basis`` passed as ``value`` contributes its value.
        """
        if isinstance(value, Basis):
            value = value.value
        if isinstance(modes, int):
            modes = [modes]
        modes = list(modes)
        if not modes:
            raise ValueError("Basis requires at least one mode")
        if any(isinstance(m, bool) or not isinstance(m, int) or m < 0 for m in modes):
            raise ValueError(f"Basis modes must be non-negative ints, got {modes!r}")

        self.value = value
        self.modes = modes

    def __mul__(self, other: Fraction | Integer) -> Basis:
        if not isinstance(other, (int, Fraction, Integer)):
            raise TypeError(f"Basis multiplication requires int, Fraction, or Integer, got {type(other)}")
        return Basis(self.value * other, self.modes)

    __rmul__ = __mul__

    def __eq__(self, other):
        if not isinstance(other, Basis):
            return False
        if self.modes != other.modes:
            return False
        return self.value == other.value

    def __hash__(self):
        return hash((self.value, tuple(self.modes)))

    def __repr__(self):
        return f"{self.value}" + "".join(f"E{m}" for m in self.modes)


def E(*mode: int | Sequence[int]) -> Basis | int:
    """Return the unit basis stride ``E<mode...>``, a ``Basis`` with value 1; ``E()`` returns the int 1.

    Examples:
        E()         -> 1       # fall back to scalar
        E(0)        -> 1E0
        E(0, 1)     -> 1E0E1
        E([0, 1])   -> 1E0E1
    """

    if len(mode) == 1 and isinstance(mode[0], (list, tuple)):
        mode = tuple(mode[0])
    if not mode:
        return 1
    if any(isinstance(m, bool) or not isinstance(m, int) or m < 0 for m in mode):
        raise TypeError(f"E modes must be non-negative ints, got {mode!r}")
    return Basis(1, list(mode))


class SparseElem:
    """Sparse element descriptor representing ``sparsity`` logical elements per physical element of ``raw_type``.

    Supports any fixed-width scalar integer or floating-point ``raw_type`` (including ``Float16``,
    ``BFloat16``, ``Float8E4M3FN``, ``Float8E5M2``, ``Float8E4M3FNUZ``, ``Float8E5M2FNUZ``,
    ``Float6E2M3FN``, ``Float4E2M1FN``, ``Float32``, ``Int8``, ``Uint8``, ``Int4``, and ``Uint4``).
    Construct with ``SparseElem(sparsity, raw_type)`` or ``SparseElem[sparsity, raw_type]``, for
    example ``fx.SparseElem(2, fx.Float16)`` for 2:4 structured sparsity. Because MLIR integer
    element types are signless (``i8``, ``i4``), ``SparseElem`` values read back from MLIR types
    (such as ``tensor.dtype``) reconstruct unsigned integer ``raw_type`` as its signless ``Int*``
    counterpart, matching dense ``Uint8`` and ``Uint4``.
    """

    def __init__(self, sparsity: int, raw_type: type[Numeric] | ir.Type) -> None:
        """Create a sparse element descriptor with integer ``sparsity >= 2`` over scalar ``raw_type``."""
        if not isinstance(sparsity, int) or isinstance(sparsity, bool) or sparsity < 2:
            raise ValueError(f"SparseElem requires an integer sparsity >= 2, got {sparsity!r}")
        if isinstance(raw_type, type) and issubclass(raw_type, Numeric):
            if raw_type._ir_type is None or issubclass(raw_type, Index):
                raise TypeError(f"SparseElem requires a concrete fixed-width Numeric type, got {raw_type!r}")
            resolved = raw_type
        elif isinstance(raw_type, ir.Type):
            if isinstance(raw_type, fly.SparseElemType):
                raise TypeError("SparseElem cannot wrap another SparseElemType")
            resolved = Numeric.from_ir_type(raw_type)
            if issubclass(resolved, Index):
                raise TypeError(f"SparseElem requires a concrete fixed-width Numeric type, got {raw_type!r}")
        else:
            raise TypeError(f"SparseElem raw_type must be a Numeric subclass or scalar ir.Type, got {raw_type!r}")
        self._sparsity = sparsity
        self._raw_type = resolved

    def __class_getitem__(cls, params: tuple[int, type[Numeric] | ir.Type]) -> SparseElem:
        """Construct ``SparseElem(sparsity, raw_type)`` using subscript syntax ``SparseElem[sparsity, raw_type]``."""
        if not isinstance(params, tuple) or len(params) != 2:
            raise TypeError("SparseElem expects SparseElem[sparsity, raw_type]")
        sparsity, raw_type = params
        return cls(sparsity, raw_type)

    @property
    def sparsity(self) -> int:
        """Number of logical elements represented by one physical element."""
        return self._sparsity

    @property
    def raw_type(self) -> type[Numeric]:
        """Underlying physical scalar ``Numeric`` type."""
        return self._raw_type

    @property
    def raw_width(self) -> int:
        """Physical storage bit width of one element of ``raw_type``."""
        return self._raw_type.width

    @property
    def width(self) -> int | Fraction:
        """Effective logical bit width ``raw_type.width / sparsity``, matching CuTe ``sizeof_bits<sparse_elem<S, T>>``."""
        raw_bits = self._raw_type.width
        if raw_bits % self._sparsity == 0:
            return raw_bits // self._sparsity
        return Fraction(raw_bits, self._sparsity)

    @property
    def sizeof_bits(self) -> int | Fraction:
        """Effective logical bit width ``raw_type.width / sparsity``, matching CuTe ``sizeof_bits<sparse_elem<S, T>>``."""
        return self.width

    @property
    def ir_type(self) -> ir.Type:
        """MLIR ``!fly.sparse_elem`` type for this descriptor in the active context."""
        return fly.SparseElemType.get(self._sparsity, self._raw_type.ir_type)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SparseElem):
            return self._sparsity == other._sparsity and self._raw_type is other._raw_type
        return NotImplemented

    def __hash__(self) -> int:
        return hash((SparseElem, self._sparsity, self._raw_type))

    def __repr__(self) -> str:
        return f"SparseElem({self._sparsity}, {self._raw_type.__name__})"


def sizeof_bits(dtype: type[Numeric] | SparseElem | ir.Type) -> int | Fraction:
    """Return the effective bit width of ``dtype`` per logical element, matching CuTe ``sizeof_bits_v<T>``."""
    if isinstance(dtype, SparseElem):
        return dtype.width
    if isinstance(dtype, type) and issubclass(dtype, Numeric):
        if dtype._ir_type is None or issubclass(dtype, Index):
            raise TypeError(f"sizeof_bits requires a fixed-width type, got {dtype!r}")
        return dtype.width
    if isinstance(dtype, fly.SparseElemType):
        return dtype.width
    if isinstance(dtype, ir.Type) and hasattr(dtype, "width"):
        return int(dtype.width)
    raise TypeError(f"sizeof_bits expects a Numeric subclass, SparseElem, or scalar ir.Type, got {dtype!r}")


def _element_type_from_ir(ir_ty: ir.Type) -> type[Numeric] | SparseElem:
    if isinstance(ir_ty, fly.SparseElemType):
        return SparseElem(int(ir_ty.sparsity), Numeric.from_ir_type(ir_ty.raw_elem_type))
    return Numeric.from_ir_type(ir_ty)


# ═══════════════════════════════════════════════════════════════════════
# Vector — register vector with value semantics
# ═══════════════════════════════════════════════════════════════════════


class ReductionOp(enum.Enum):
    """A reduction kind: ``ADD``, ``MUL``, ``MAX`` or ``MIN``; ``Vector.reduce`` also takes the lowercase names."""

    ADD = "add"
    MUL = "mul"
    MAX = "max"
    MIN = "min"


_REDUCE_KINDS = {
    "add": (vector.CombiningKind.ADD, vector.CombiningKind.ADD, vector.CombiningKind.ADD),
    "mul": (vector.CombiningKind.MUL, vector.CombiningKind.MUL, vector.CombiningKind.MUL),
    # TODO: Use MAXIMUMF for float "max" to match "min" and the fx.max default. It stays NaN-ignoring because MAXIMUMF
    # has no fused max3 on gfx942: every combine expands to max + cmp + cndmask (an 8-element reduce: 4 -> 21 VALU).
    "max": (vector.CombiningKind.MAXNUMF, vector.CombiningKind.MAXSI, vector.CombiningKind.MAXUI),
    "min": (vector.CombiningKind.MINIMUMF, vector.CombiningKind.MINSI, vector.CombiningKind.MINUI),
}

_VECTOR_OP_METHODS = {
    operator.add: "__add__",
    operator.sub: "__sub__",
    operator.mul: "__mul__",
    operator.truediv: "__truediv__",
    operator.floordiv: "__floordiv__",
    operator.mod: "__mod__",
    operator.pow: "__pow__",
    operator.lshift: "__lshift__",
    operator.rshift: "__rshift__",
    operator.and_: "__and__",
    operator.or_: "__or__",
    operator.xor: "__xor__",
    operator.lt: "__lt__",
    operator.le: "__le__",
    operator.gt: "__gt__",
    operator.ge: "__ge__",
    operator.eq: "__eq__",
    operator.ne: "__ne__",
}

_VECTOR_REVERSE_OP_METHODS = {
    "__add__": "__radd__",
    "__sub__": "__rsub__",
    "__mul__": "__rmul__",
    "__truediv__": "__rtruediv__",
    "__floordiv__": "__rfloordiv__",
    "__mod__": "__rmod__",
    "__pow__": "__rpow__",
    "__lshift__": "__rlshift__",
    "__rshift__": "__rrshift__",
    "__and__": "__rand__",
    "__or__": "__ror__",
    "__xor__": "__rxor__",
}


def _resolve_combining_kind(op, is_float, signed):
    if isinstance(op, vector.CombiningKind):
        return op
    if isinstance(op, ReductionOp):
        key = op.value
    elif isinstance(op, str):
        key = op.lower()
    else:
        raise TypeError(f"reduce op must be str, ReductionOp, or CombiningKind, got {type(op)}")
    triple = _REDUCE_KINDS.get(key)
    if triple is None:
        raise ValueError(f"unknown reduction kind {op!r}; expected one of {list(_REDUCE_KINDS)}")
    return triple[0] if is_float else (triple[1] if signed else triple[2])


@ir.register_value_caster(ir.VectorType.static_typeid, replace=True)
class Vector(ArithValue):
    """A thread-local value vector of one ``Numeric`` type with a static shape; ``Vector[Float32, 4]`` is ``Float32x4``.

    Arithmetic, bitwise and comparison operators apply elementwise; scalar
    operands are broadcast to every element.

    ``Vector[dtype, n]`` is the class named ``<dtype>x<n>`` (``Float32x4``,
    also ``Float32x3`` for counts without a predefined alias); a nested shape
    gives a class named like ``Vector[Float32, (2, 4)]``. Operations return
    plain ``Vector`` objects, so ``isinstance(v, Float32x4)`` holds only for a
    value constructed as that class.
    """

    _alias_cache = {}

    def __class_getitem__(cls, params):
        """Return the vector class ``Vector[dtype, lanes]`` of that element type and static shape (``Float32x4``)."""
        if cls is not Vector:
            raise TypeError(f"{cls.__name__} is already specialized; use Vector[dtype, lanes]")
        if not isinstance(params, tuple) or len(params) != 2:
            raise TypeError("Vector expects Vector[dtype, lanes]")
        return VectorAlias(*params)

    def __init__(
        self,
        value: Vector,
        shape: int | tuple | None = None,
        dtype: type[Numeric] | None = None,
    ) -> None:
        """Wrap the vector ``value``, optionally with a static ``shape`` of equal size and an element ``dtype``.

        ``dtype`` must match the element type; it picks e.g. ``Uint32`` instead of the inferred ``Int32`` for ``i32``.
        """
        if not isinstance(value, ir.Value) and hasattr(value, "ir_value"):
            value = value.ir_value()
        vty = ir.VectorType(value.type)
        if dtype is None:
            dtype = Numeric.from_ir_type(vty.element_type)

        if shape is None:
            # Read off the value's own type: already canonical, static and the right size.
            shape = tuple(vty.shape)
        else:
            shape = self._canonical_shape(shape)
            if not all(isinstance(dim, int) for dim in self._flatten_static(shape)):
                raise ValueError("dynamic vector shape is not supported")
            if self._numel_from_shape(shape) != self._numel_from_shape(tuple(vty.shape)):
                raise ValueError(
                    f"shape {shape} has {self._numel_from_shape(shape)} elements, but value has type {value.type}"
                )
        if dtype.ir_type != vty.element_type:
            raise ValueError(f"dtype {dtype} does not match vector element type {vty.element_type}")
        signed = dtype.signed if isclass(dtype) and issubclass(dtype, Integer) else False
        super().__init__(value, signed)
        self._shape = shape
        self._dtype = dtype

    @classmethod
    def __coerce__(cls, value):
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except Exception as exc:
            raise TypeError(f"expects {cls.__name__}, got {type(value).__name__} ({exc})") from exc

    @property
    def dtype(self) -> type[Numeric]:
        """The element type, such as ``Float32``."""
        return self._dtype

    @property
    def element_type(self) -> type[Numeric]:
        """The element type, the same as ``dtype``.

        :prefer: ``fx.Vector.dtype``; the same value; ``dtype`` is the common name
        """
        return self._dtype

    @property
    def shape(self) -> tuple:
        """The static shape, a tuple of Python ints, nested when the shape nests."""
        return self._shape

    @property
    def numel(self) -> int:
        """Number of elements, the product of the shape."""
        return self._numel_from_shape(self._shape)

    @staticmethod
    def _canonical_shape(shape):
        if isinstance(shape, int):
            return (shape,)
        return tuple(Vector._canonical_shape(dim) if isinstance(dim, (tuple, list)) else dim for dim in shape)

    @staticmethod
    def _flatten_static(value):
        if isinstance(value, (tuple, list)):
            out = []
            for elem in value:
                out.extend(Vector._flatten_static(elem))
            return out
        return [value]

    @staticmethod
    def _slice_shape(shape, coord):
        out = []
        for dim, index in zip(shape, coord, strict=True):
            if isinstance(dim, (tuple, list)):
                if index is None:
                    out.append(tuple(dim))
                    continue
                sub_shape = Vector._slice_shape(tuple(dim), Vector._canonical_shape(index))
                if sub_shape != ():
                    out.append(sub_shape)
            elif index is None:
                out.append(int(dim))
        return tuple(out)

    @staticmethod
    def _flat_static_index(shape, coord) -> int:
        shape = Vector._flatten_static(shape)
        coord = Vector._flatten_static(coord)
        if len(shape) != len(coord):
            raise ValueError(f"coordinate rank {len(coord)} does not match shape rank {len(shape)}")
        idx = 0
        for dim, value in zip(shape, coord, strict=True):
            idx = idx * int(dim) + int(value)
        return idx

    @staticmethod
    def _numel_from_shape(shape) -> int:
        n = 1
        for dim in shape:
            if isinstance(dim, (tuple, list)):
                n *= Vector._numel_from_shape(dim)
            else:
                n *= int(dim)
        return n

    @staticmethod
    def make_type(
        shape: int | tuple,
        dtype: type[Numeric],
    ) -> ir.VectorType:
        """Return the flat MLIR vector type ``vector<numel x dtype>`` of ``shape`` and ``dtype``.

        :prefer: __class_getitem__, Vector[dtype, shape]
        """
        if not isclass(dtype) or not issubclass(dtype, Numeric):
            raise TypeError(f"dtype must be a Numeric type, got {type(dtype)}")
        shape = Vector._canonical_shape(shape)
        return ir.VectorType.get([Vector._numel_from_shape(shape)], dtype.ir_type)

    @staticmethod
    def _infer_broadcast_shape(lhs_shape, rhs_shape):
        if lhs_shape == rhs_shape:
            return lhs_shape
        lhs_flat = Vector._flatten_static(lhs_shape)
        rhs_flat = Vector._flatten_static(rhs_shape)
        if Vector._numel_from_shape(lhs_shape) == 1:
            return rhs_shape
        if Vector._numel_from_shape(rhs_shape) == 1:
            return lhs_shape
        rank = max(len(lhs_flat), len(rhs_flat))
        lhs_dims = [1] * (rank - len(lhs_flat)) + lhs_flat
        rhs_dims = [1] * (rank - len(rhs_flat)) + rhs_flat
        result = []
        for lhs_dim, rhs_dim in zip(lhs_dims, rhs_dims, strict=True):
            if lhs_dim == rhs_dim:
                result.append(lhs_dim)
            elif lhs_dim == 1:
                result.append(rhs_dim)
            elif rhs_dim == 1:
                result.append(lhs_dim)
            else:
                raise ValueError(f"cannot broadcast shapes {lhs_shape} and {rhs_shape}")
        return tuple(result)

    def __str__(self):
        return f"Vector({self.type} o {self._shape}, {self._dtype.__name__})"

    def __repr__(self):
        return self.__str__()

    __hash__ = ArithValue.__hash__

    def __extract_to_ir_values__(self):
        return [self]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        if isinstance(exemplar, cls):
            return cls(values[0], exemplar._shape, exemplar._dtype)
        return cls(values[0])

    def to(
        self,
        dtype: type[Numeric],
        *,
        rounding_mode: arith.RoundingMode | None = None,
    ) -> Vector:
        """Convert each element to ``dtype`` by value. A ``Boolean`` result is true for each nonzero element.

        ``rounding_mode`` applies to a narrowing float-to-float cast.
        """
        if dtype is ir.Value:
            if rounding_mode is not None:
                raise TypeError("rounding_mode is only supported for float-to-float casts")
            return self
        if not isclass(dtype) or not issubclass(dtype, Numeric):
            raise TypeError(f"dtype must be a Numeric type, got {type(dtype)}")
        src_dtype = self._dtype
        if src_dtype is dtype:
            return self
        src_float = getattr(src_dtype, "is_float", False)
        dst_float = getattr(dtype, "is_float", False)
        if rounding_mode is not None:
            if not isinstance(rounding_mode, arith.RoundingMode):
                raise TypeError(f"rounding_mode must be an RoundingMode, got {type(rounding_mode).__name__}")
            if not (src_float and dst_float):
                raise TypeError(
                    f"rounding_mode is only supported for float-to-float casts, "
                    f"got {src_dtype.__name__} -> {dtype.__name__}"
                )
            rounding_mode = rounding_mode if dtype.width <= src_dtype.width else None
        if dtype is Boolean:
            return self != 0
        if src_float and dst_float:
            res = fp_to_fp(self, dtype.ir_type, rounding_mode=rounding_mode)
        elif src_float:
            res = fp_to_int(self, dtype.signed, dtype.ir_type)
        elif dst_float:
            res = int_to_fp(self, src_dtype.signed, dtype.ir_type)
        else:
            res = int_to_int(self, dtype)
        return Vector(res, self._shape, dtype)

    def ir_value(self) -> Vector:
        """Return this vector, which is already an ``ir.Value``."""
        return self

    def with_signedness(self, signed):
        """Return the value as a plain ``ArithValue`` with signedness ``signed``.

        :meta private:
        """
        return ArithValue(self, signed)

    def _wrap_op_result(self, result, shape, dtype):
        # ── TEMPORARY HACK BEGIN (remove together with the Index type) ────
        if isinstance(result, ir.Value):
            actual = result.type.element_type if isinstance(result.type, ir.VectorType) else result.type
            if dtype.ir_type != actual:
                dtype = Numeric.from_ir_type(actual)
        # ── TEMPORARY HACK END ────────────────────────────────────────────
        if isinstance(result, ir.Value) and isinstance(result.type, ir.VectorType):
            return Vector(result, shape, dtype)
        if isinstance(result, Numeric):
            return result
        if isinstance(result, ir.Value):
            return dtype(result)
        return result

    @staticmethod
    def _operand_element_dtype(other):
        if isinstance(other, Vector):
            return other.dtype
        if isinstance(other, Numeric):
            return type(other)
        if isinstance(other, (int, float, bool)):
            return type(as_numeric(other))
        return None

    def _apply_op(self, method_name, op, other, flip=False):
        lhs = self
        rhs = other
        shape = self.shape

        self_dtype = self.dtype
        other_dtype = self._operand_element_dtype(other)
        common_dtype = (
            _common_numeric_type_for_op(self_dtype, other_dtype, op) if other_dtype is not None else self_dtype
        )
        result_dtype = _result_numeric_type_for_op(common_dtype, op)

        if isinstance(other, Vector):
            shape = self._infer_broadcast_shape(self.shape, other.shape)
            lhs = self.broadcast_to(shape)
            rhs = other.broadcast_to(shape)
            if rhs.dtype is not common_dtype:
                rhs = rhs.to(common_dtype)
        elif isinstance(other, Numeric) and type(other) is not common_dtype:
            rhs = other.to(common_dtype)

        if lhs.dtype is not common_dtype:
            lhs = lhs.to(common_dtype)

        method = getattr(ArithValue, method_name)
        if flip:
            if isinstance(rhs, Vector):
                result = method(rhs, lhs)
            else:
                reverse_name = _VECTOR_REVERSE_OP_METHODS.get(method_name, method_name)
                result = getattr(ArithValue, reverse_name)(lhs, rhs)
        else:
            result = method(lhs, rhs)
        return self._wrap_op_result(result, shape, result_dtype)

    def apply_op(self, op, other, flip=False):
        """Apply the binary ``operator`` function ``op`` elementwise; the operators call this.

        :meta private:
        """
        method_name = _VECTOR_OP_METHODS.get(op)
        if method_name is None:
            raise NotImplementedError(f"Vector.apply_op does not support {op}")
        return self._apply_op(method_name, op, other, flip=flip)

    def __add__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.add, other)

    def __radd__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.add, other, flip=True)

    def __sub__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.sub, other)

    def __rsub__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.sub, other, flip=True)

    def __mul__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.mul, other)

    def __rmul__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.mul, other, flip=True)

    def __truediv__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.truediv, other)

    def __rtruediv__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.truediv, other, flip=True)

    def __floordiv__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.floordiv, other)

    def __rfloordiv__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.floordiv, other, flip=True)

    def __mod__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.mod, other)

    def __rmod__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.mod, other, flip=True)

    def __pow__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.pow, other)

    def __rpow__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.pow, other, flip=True)

    def __pos__(self) -> Vector:
        return self

    def __neg__(self) -> Vector:
        result = ArithValue.__neg__(self.with_signedness(getattr(self._dtype, "signed", None)))
        return self._wrap_op_result(result, self._shape, self._dtype)

    def __invert__(self) -> Vector:
        if getattr(self._dtype, "is_float", False):
            raise TypeError(f"bitwise NOT requires an integer element type, got {self._dtype.__name__}")
        result = ArithValue.__invert__(self.with_signedness(getattr(self._dtype, "signed", None)))
        return self._wrap_op_result(result, self._shape, self._dtype)

    def __abs__(self) -> Vector:
        signed = getattr(self._dtype, "signed", None)
        result = abs(self.with_signedness(signed))
        return self._wrap_op_result(result, self._shape, self._dtype)

    def __divmod__(self, other: Vector | Numeric) -> tuple[Vector, Vector]:
        quotient = self.__floordiv__(other)
        if quotient is NotImplemented:
            return NotImplemented
        return (quotient, self.__mod__(other))

    def __rdivmod__(self, other: Vector | Numeric) -> tuple[Vector, Vector]:
        quotient = self.__rfloordiv__(other)
        if quotient is NotImplemented:
            return NotImplemented
        return (quotient, self.__rmod__(other))

    def __lshift__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.lshift, other)

    def __rlshift__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.lshift, other, flip=True)

    def __rshift__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.rshift, other)

    def __rrshift__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.rshift, other, flip=True)

    def __and__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.and_, other)

    def __rand__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.and_, other, flip=True)

    def __or__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.or_, other)

    def __ror__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.or_, other, flip=True)

    def __xor__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.xor, other)

    def __rxor__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.xor, other, flip=True)

    def __lt__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.lt, other)

    def __le__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.le, other)

    def __gt__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.gt, other)

    def __ge__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.ge, other)

    def __eq__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.eq, other)

    def __ne__(self, other: Vector | Numeric) -> Vector:
        return self.apply_op(operator.ne, other)

    @dsl_loc_tracing
    def select(
        self,
        true_value: Vector | Numeric,
        false_value: Vector | Numeric,
    ) -> Vector:
        """Take ``true_value`` where this vector is nonzero, else ``false_value``; scalars broadcast to its shape.

        The result has the common element type of the two branches.
        """
        cond = self.to(Boolean)
        dtypes = [
            dtype
            for dtype in (self._operand_element_dtype(true_value), self._operand_element_dtype(false_value))
            if dtype is not None
        ]
        if not dtypes:
            raise TypeError("Vector.select branches must be Vector, Numeric, or numeric literals")
        common_dtype = dtypes[0]
        for dtype in dtypes[1:]:
            common_dtype = _resolve_numeric_type(common_dtype, dtype)

        def _prepare(value):
            if isinstance(value, Vector):
                vec = value if value.shape == self.shape else value.broadcast_to(self.shape)
                return vec if vec.dtype is common_dtype else vec.to(common_dtype)
            return Vector.filled(self.shape, value, common_dtype)

        result = ArithValue.select(cond, _prepare(true_value), _prepare(false_value))
        return Vector(result, self.shape, common_dtype)

    @dsl_loc_tracing
    def reduce(
        self,
        op: ReductionOp | str | vector.CombiningKind,
        init_val: Numeric | None = None,
        reduction_profile: None = None,
        *,
        fastmath: str | FastMathFlags | None = None,
    ) -> Numeric:
        """Reduce all elements with ``op`` (a ``ReductionOp`` or its lowercase name) to one scalar of the element type.

        ``init_val``, a scalar of the element type, is combined in as well;
        ``reduction_profile`` is ignored. For floats ``"max"`` ignores NaN
        operands while ``"min"`` propagates them.
        """
        is_fp = self._dtype.is_float
        signed = getattr(self._dtype, "signed", True)
        kind = _resolve_combining_kind(op, is_fp, signed)
        et = element_type(self.type)
        kwargs = {}
        fastmath = resolve_fastmath(fastmath)
        if fastmath is not None:
            kwargs["fastmath"] = fastmath
        if init_val is not None:
            if isinstance(init_val, (int, float, bool)):
                init_val = self._dtype(init_val)
            if isinstance(init_val, Numeric):
                init_val = init_val.ir_value()
            kwargs["acc"] = _to_raw(init_val)
        res = vector.reduction(et, kind, self, **kwargs)
        return self._dtype(res)

    @staticmethod
    def _coerce_element(element, dtype: Type[Numeric]):
        if isinstance(element, (int, float, bool)):
            return dtype(element)
        if isinstance(element, Numeric):
            return element.to(dtype)
        if isinstance(element, ir.Value):
            return Numeric.from_ir_type(element.type)(element).to(dtype)
        if hasattr(element, "ir_value"):
            value = element.ir_value()
            return Numeric.from_ir_type(value.type)(value).to(dtype)
        raise ValueError(f"expected numeric vector element, got {type(element)}")

    @dsl_loc_tracing
    def __getitem__(self, idx: Integer | builtins.slice | tuple | None) -> Numeric | Vector:
        if idx is None:
            return self
        if isinstance(idx, int):
            orig_idx = idx
            if idx < 0:
                idx += self.numel
            if not 0 <= idx < self.numel:
                raise IndexError(f"vector index {orig_idx} out of range for numel {self.numel}")
            res = vector.ExtractOp(self, static_position=[idx], dynamic_position=[]).result
            return self._dtype(res)
        if isinstance(idx, (Numeric, ArithValue, ir.Value)):
            dyn_idx = _to_raw(Index(idx))
            res = vector.ExtractOp(
                self,
                static_position=[ir.ShapedType.get_dynamic_size()],
                dynamic_position=[dyn_idx],
            ).result
            return self._dtype(res)
        if isinstance(idx, builtins.slice):  # `slice` here is the layout primitive from .primitive
            # Like an int index, a slice addresses the flat (row-major) element positions.
            if not all(bound is None or isinstance(bound, int) for bound in (idx.start, idx.stop, idx.step)):
                raise TypeError(f"vector slice bounds must be Python ints, got {idx}")
            positions = list(range_constexpr(*idx.indices(self.numel)))
            if not positions:
                raise IndexError(f"vector slice {idx} is empty for numel {self.numel}")
            return self.shuffle(self, positions)
        if isinstance(idx, tuple):
            coord = self._canonical_shape(idx)
            if not any(part is None for part in self._flatten_static(coord)):
                flat_idx = self._flat_static_index(self._shape, coord)
                return self[flat_idx]

            flat_shape = self._flatten_static(self._shape)
            flat_coord = self._flatten_static(coord)
            if len(flat_shape) != len(flat_coord):
                raise ValueError(f"coordinate rank {len(flat_coord)} does not match shape rank {len(flat_shape)}")

            offsets = [0 if c is None else int(c) for c in flat_coord]
            sizes = [int(s) if c is None else 1 for s, c in zip(flat_shape, flat_coord, strict=True)]
            tmp_ty = ir.VectorType.get(list(flat_shape), self._dtype.ir_type)
            tmp = vector.shape_cast(tmp_ty, self)
            res_ty = ir.VectorType.get(sizes, self._dtype.ir_type)
            res = vector.extract_strided_slice(
                res_ty,
                tmp,
                offsets=offsets,
                sizes=sizes,
                strides=[1] * len(flat_shape),
            )
            res_shape = self._slice_shape(self._shape, coord)
            return self._build_result(res, res_shape, row_major=True)
        raise TypeError(f"unsupported index type: {type(idx)}")

    def __len__(self) -> int:
        return self.numel

    def __iter__(self) -> Iterator[Numeric]:
        # Without this, list()/unpacking falls back to the legacy sequence
        # protocol (self[0], self[1], ...), which spins forever because the
        # int branch of __getitem__ used to never raise IndexError (see #793).
        for i in range_constexpr(self.numel):
            yield self[i]

    def _build_result(self, value, shape, *, row_major=False) -> "Vector":
        shape = self._canonical_shape(shape)
        flat_ty = self.make_type(shape, self._dtype)
        flat_value = vector.shape_cast(flat_ty, value)
        return Vector(flat_value, shape, self._dtype)

    def reshape(self, shape: int | tuple) -> Vector:
        """Return the same elements, in the same order, with the static ``shape`` of equal size."""
        shape = self._canonical_shape(shape)
        if self.numel != self._numel_from_shape(shape):
            raise ValueError(f"expected reshaped size to match: {self._shape} -> {shape}")
        return Vector(self, shape, self._dtype)

    @dsl_loc_tracing
    def broadcast_to(self, target_shape: int | tuple) -> Vector:
        """Broadcast to ``target_shape`` by numpy rules: dimensions of size 1 and missing leading dimensions repeat."""
        target_shape = self._canonical_shape(target_shape)
        if self._shape == target_shape:
            return self
        src_flat_shape = self._flatten_static(self._shape)
        target_flat_shape = self._flatten_static(target_shape)
        if self.numel == 1:
            scalar = self[0].ir_value()
            target_ty = self.make_type(target_shape, self._dtype)
            res = vector.broadcast(target_ty, scalar)
            return Vector(res, target_shape, self._dtype)
        if len(src_flat_shape) > len(target_flat_shape):
            raise ValueError(f"cannot broadcast shape {self._shape} to {target_shape}")
        padded_src = [1] * (len(target_flat_shape) - len(src_flat_shape)) + src_flat_shape
        for src_dim, dst_dim in zip(padded_src, target_flat_shape, strict=True):
            if src_dim != dst_dim and src_dim != 1:
                raise ValueError(f"cannot broadcast shape {self._shape} to {target_shape}")
        src_ty = ir.VectorType.get(padded_src, self._dtype.ir_type)
        src = vector.shape_cast(src_ty, self)
        target_ty_nd = ir.VectorType.get(target_flat_shape, self._dtype.ir_type)
        res = vector.broadcast(target_ty_nd, src)
        return self._build_result(res, target_shape, row_major=True)

    @dsl_loc_tracing
    def bitcast(self, dtype: type[Numeric]) -> Vector:
        """Reinterpret the bits as ``dtype`` elements: the total width is kept and the result is flat (1-D)."""
        src_bits = self.numel * self._dtype.width
        dst_count = src_bits // dtype.width
        dst_vec_ty = ir.VectorType.get([dst_count], dtype.ir_type)
        res = vector.BitCastOp(dst_vec_ty, self).result
        return Vector(res, (dst_count,), dtype)

    @dsl_loc_tracing
    def shuffle(
        self,
        other: Vector,
        mask: Sequence[int],
    ) -> Vector:
        """Return a flat vector whose element ``i`` is element ``mask[i]`` of this vector followed by ``other``."""
        other_val = other if not isinstance(other, Vector) else ir.Value(other)
        res = vector.shuffle(self, other_val, mask)
        return Vector(res, (len(mask),), self._dtype)

    @classmethod
    @dsl_loc_tracing
    def from_elements(
        cls,
        elements: Iterable[Numeric],
        dtype: type[Numeric] | None = None,
    ) -> Vector:
        """Build a flat vector from scalars converted to ``dtype``, by default the type of the first element."""
        elements = list(elements)
        if not elements:
            raise ValueError("Vector.from_elements requires at least one element")
        if dtype is None:
            first = elements[0]
            if isinstance(first, Numeric):
                dtype = type(first)
            elif isinstance(first, ir.Value):
                dtype = Numeric.from_ir_type(first.type)
            elif hasattr(first, "ir_value"):
                dtype = Numeric.from_ir_type(first.ir_value().type)
            else:
                dtype = type(Numeric.from_python_value(first))
        vec_ty = cls.make_type(len(elements), dtype)
        raw_elements = [_to_raw(cls._coerce_element(element, dtype)) for element in elements]
        res = vector.from_elements(vec_ty, raw_elements)
        return cls(res, dtype=dtype)

    @classmethod
    @dsl_loc_tracing
    def load(
        cls,
        result_type: ir.VectorType,
        memref: ir.Value,
        indices: Sequence[Integer],
    ) -> Vector:
        """Load a vector of MLIR type ``result_type`` from the MLIR ``memref`` at ``indices`` (``vector.load``).

        :meta private:
        """
        vty = ir.VectorType(result_type)
        dtype = Numeric.from_ir_type(vty.element_type)
        raw_indices = []
        for index in indices:
            if isinstance(index, int):
                index = Index(index)
            elif not isinstance(index, ir.Value) and not hasattr(index, "ir_value"):
                index = Index(index)
            raw_indices.append(_to_raw(index))
        res = vector.LoadOp(result_type, _to_raw(memref), raw_indices).result
        return cls(res, dtype=dtype)

    @dsl_loc_tracing
    def store(
        self,
        memref: ir.Value,
        indices: Sequence[Integer],
        *,
        alignment: int | None = None,
    ) -> ir.OpView:
        """Store this vector into the MLIR ``memref`` at ``indices`` (``vector.store``); ``alignment`` is in bytes.

        :meta private:
        """
        raw_indices = []
        for index in indices:
            if isinstance(index, int):
                index = Index(index)
            elif not isinstance(index, ir.Value) and not hasattr(index, "ir_value"):
                index = Index(index)
            raw_indices.append(_to_raw(index))
        kwargs = {}
        if alignment is not None:
            kwargs["alignment"] = alignment
        return vector.store(_to_raw(self), _to_raw(memref), raw_indices, **kwargs)

    @classmethod
    @dsl_loc_tracing
    def filled(
        cls,
        shape: int | tuple,
        fill_value: Numeric,
        dtype: type[Numeric],
    ) -> Vector:
        """:prefer: ``fx.full``; the same vector; the free function is the common form"""
        shape = cls._canonical_shape(shape)
        n = cls._numel_from_shape(shape)
        if isinstance(fill_value, (int, float, bool)):
            fill_value = dtype(fill_value)
        elif isinstance(fill_value, Numeric):
            fill_value = fill_value.to(dtype)
        else:
            raise ValueError(f"expected numeric fill_value, got {type(fill_value)}")
        vec_ty = cls.make_type(n, dtype)
        val = vector.broadcast(vec_ty, fill_value.ir_value())
        return cls(val, shape, dtype)

    @classmethod
    def filled_like(
        cls,
        template: Vector,
        fill_value: Numeric,
        dtype: type[Numeric] | None = None,
    ) -> Vector:
        """:prefer: ``fx.full_like``; the same vector; the free function is the common form"""
        if dtype is None:
            dtype = template.dtype
        return cls.filled(template.shape, fill_value, dtype)

    @classmethod
    def zeros_like(
        cls,
        template: Vector,
        dtype: type[Numeric] | None = None,
    ) -> Vector:
        """:prefer: ``fx.zeros_like``; the same vector; the free function is the common form"""
        if dtype is None:
            dtype = template.dtype
        return cls.filled(template.shape, 0.0 if dtype.is_float else 0, dtype)


def full(
    shape: int | tuple,
    fill_value: Numeric,
    dtype: type[Numeric],
) -> Vector:
    """Create a vector of static ``shape`` whose every element is ``fill_value`` converted to ``dtype``."""
    return Vector.filled(shape, fill_value, dtype)


def full_like(
    a: Vector,
    fill_value: Numeric,
    dtype: type[Numeric] | None = None,
) -> Vector:
    """Create a vector shaped like ``a`` whose every element is ``fill_value``, of ``dtype`` or ``a``'s element type."""
    return Vector.filled_like(a, fill_value, dtype)


def empty_like(
    a: Vector,
    dtype: type[Numeric] | None = None,
) -> Vector:
    """Create a vector shaped like ``a``, of ``dtype`` or ``a``'s element type, for values set later; it holds zeros.

    :prefer: ``fx.zeros_like``; it also fills zeros, so the name misleads
    """
    return Vector.filled_like(a, 0, dtype)


def ones_like(
    a: Vector,
    dtype: type[Numeric] | None = None,
) -> Vector:
    """Create a vector shaped like ``a`` whose every element is one, of ``dtype`` or ``a``'s element type."""
    return Vector.filled_like(a, 1, dtype)


def zeros_like(
    a: Vector,
    dtype: type[Numeric] | None = None,
) -> Vector:
    """Create a vector shaped like ``a`` whose every element is zero, of ``dtype`` or ``a``'s element type."""
    return Vector.zeros_like(a, dtype)


class Array:
    """Storage type ``Array[dtype, size(, align)]``; its value (``peek()``) indexes elements, ``.view(layout)`` is a ``Tensor``.

    ``Array[dtype, size]`` or ``Array[dtype, size, align]`` holds ``size`` storable
    elements, the base aligned to ``align`` bytes (default: the element's). The
    value of an array (a struct field, or ``Storage[Array[...]].peek()``) wraps a
    pointer to the first element: ``a[i]`` loads element ``i``, ``a[i] = v``
    stores it, ``a.ptr`` is the pointer and ``a.view(layout)`` returns a
    ``Tensor`` over numeric elements.
    """

    _cache: dict[tuple, type] = {}

    class _Base:
        dtype = None
        """The element type."""
        size = None
        """The number of elements."""
        align = None
        """The alignment of the array base in bytes."""

        def __init__(self, ptr_value):
            """Wrap ``ptr_value``, a pointer to the first element.

            :meta private:
            """
            # Non-numeric elements use byte strides. The caller may supply a
            # pointer whose original element is wider.
            self._ptr_value = ptr_value if self._is_numeric else recast_iter(Uint8, ptr_value)

        def __repr__(self):
            cls = type(self)
            name = getattr(cls.dtype, "__name__", repr(cls.dtype))
            suffix = f", {cls.align}" if cls.align != cls._element_align else ""
            return f"Array[{name}, {cls.size}{suffix}]({self._ptr_value})"

        @property
        def ptr(self) -> Pointer:
            """The pointer to the first element; a byte pointer when the elements are not numeric."""
            return self._ptr_value

        @classmethod
        def __construct_from_ir_values__(cls, values, exemplar=None):
            if len(values) != 1:
                raise ValueError(f"{cls.__name__} expects 1 ir.Value, got {len(values)}")
            return cls(values[0])

        def __extract_to_ir_values__(self) -> List[ir.Value]:
            return [self._ptr_value]

        @classmethod
        def __dsl_size_of__(cls) -> int:
            return cls._nbytes

        @classmethod
        def __dsl_align_of__(cls) -> int:
            return cls.align

        @classmethod
        def __peek_from_ptr__(cls, ptr):
            return cls(recast_iter(cls.dtype, ptr) if cls._is_numeric else ptr)

        @classmethod
        def __poke_into_ptr__(cls, ptr, value):
            raise NotImplementedError(f"{cls.__name__} does not support __poke_into_ptr__ yet")

        def _element_ptr(self, offset):
            # IntTuple multiplication retains the stride's divisibility, so a
            # dynamic byte offset does not lose the element's known alignment.
            byte_offset = (
                offset * self._element_size if isinstance(offset, int) else int_tuple_mul(offset, self._element_size)
            )
            return add_offset(self.ptr, byte_offset)

        @dsl_loc_tracing
        def __getitem__(self, offset):
            if self._is_numeric:
                return self.ptr.__getitem__(offset)
            from ..compiler.protocol import peek_from_ptr

            return peek_from_ptr(self.dtype, self._element_ptr(offset))

        @dsl_loc_tracing
        def __setitem__(self, offset, value):
            if self._is_numeric:
                self.ptr.__setitem__(offset, value)
                return
            from ..compiler.protocol import poke_into_ptr

            poke_into_ptr(self.dtype, self._element_ptr(offset), value)

        def view(self, layout: Layout | ComposedLayout) -> Tensor:
            """Return a ``Tensor`` over the elements through ``layout``; numeric or ``SparseElem`` elements only."""
            if not self._is_numeric:
                raise TypeError(
                    "Array.view(layout) requires Numeric elements (or SparseElem); index the array directly"
                )
            return make_view(self._ptr_value, layout)

    def __class_getitem__(cls, params):
        """Return the type of ``size`` ``dtype`` elements, base aligned to ``align`` bytes (default: the element's)."""
        if not isinstance(params, tuple):
            params = (params,)
        if len(params) == 2:
            dtype, size = params
            align = None
        elif len(params) == 3:
            dtype, size, align = params
        else:
            raise TypeError("Array expects Array[dtype, size] or Array[dtype, size, align]")

        from ..compiler.protocol import Storable, dsl_align_of, dsl_size_of

        is_sparse = isinstance(dtype, SparseElem)
        if not is_sparse and (not isinstance(dtype, type) or not issubclass(dtype, Storable)):
            raise TypeError(f"Array element type must implement the Storable protocol or be SparseElem, got {dtype!r}")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise TypeError(f"Array size must be a positive integer, got {size!r}")

        if is_sparse:
            if size % dtype.sparsity != 0:
                raise ValueError(
                    f"Array[{dtype!r}, {size}] logical size {size} must be divisible by sparsity {dtype.sparsity}"
                )
            phys_count = size // dtype.sparsity
            phys_bits = phys_count * dtype.raw_width
            if phys_bits % 8 != 0:
                raise ValueError(
                    f"Array[{dtype!r}, {size}] physical storage ({phys_bits} bits) must be a whole number of bytes"
                )
            is_numeric = True
            elem_byte_size = (dtype.raw_width + 7) // 8
            elem_align = elem_byte_size
            nbytes = max(1, phys_bits // 8)
        else:
            # Keep Numeric's packed layout and typed-pointer access unchanged.
            # The protocol extends element support without redefining that path.
            is_numeric = issubclass(dtype, Numeric)
            elem_byte_size = max(1, dtype.width // 8) if is_numeric else dsl_size_of(dtype)
            elem_align = elem_byte_size if is_numeric else dsl_align_of(dtype)
            nbytes = max(1, dtype.width * size // 8) if is_numeric else elem_byte_size * size
        if align is None:
            align = elem_align
        else:
            if not isinstance(align, int) or isinstance(align, bool) or align <= 0:
                raise TypeError(f"Array align must be a positive integer, got {align!r}")
            if (is_sparse or not is_numeric) and align % elem_align != 0:
                raise ValueError(f"Array align must be a multiple of the element alignment {elem_align}, got {align}")
        if (is_sparse or not is_numeric) and align & (align - 1):
            raise ValueError(f"Array alignment must be a power of two, got {align}")

        cache_key = (dtype, size, align)
        cached = cls._cache.get(cache_key)
        if cached is not None:
            return cached

        name = getattr(dtype, "__name__", repr(dtype))
        suffix = f", {align}" if align != elem_align else ""
        array_type = type(
            f"Array[{name}, {size}{suffix}]",
            (cls._Base,),
            {
                "dtype": dtype,
                "size": size,
                "align": align,
                "_is_numeric": is_numeric,
                "_element_size": elem_byte_size,
                "_element_align": elem_align,
                "_nbytes": nbytes,
            },
        )
        cls._cache[cache_key] = array_type
        return array_type


# ===========================================================================
# Vector aliases
# ===========================================================================


def VectorAlias(
    alias_dtype: Type[Numeric],
    lanes: int | tuple | list,
) -> type[Vector]:
    """Return the same specialized type as ``Vector[alias_dtype, lanes]``.

    ``lanes`` accepts a count or a logical shape, including nested tuples/lists,
    using Vector's shape normalization. Type identity and names retain the full
    logical shape; only the MLIR representation is flattened.

    :prefer: ``fx.Vector``; ``Vector[dtype, lanes]`` returns the same class
    """
    if not isinstance(alias_dtype, type) or not issubclass(alias_dtype, Numeric) or alias_dtype._ir_type is None:
        raise TypeError(f"Vector dtype must be a concrete Numeric type, got {alias_dtype!r}")
    if not isinstance(lanes, (int, tuple, list)):
        raise TypeError(f"Vector lanes must be a positive integer or a nested tuple/list shape, got {lanes!r}")
    expected_shape = Vector._canonical_shape(lanes)

    def _validate_shape(shape):
        if not shape:
            raise TypeError(f"Vector shape must be non-empty at every level, got {lanes!r}")
        for dim in shape:
            if isinstance(dim, tuple):
                _validate_shape(dim)
            elif isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                raise TypeError(f"Vector shape dimensions must be positive integers, got {lanes!r}")

    _validate_shape(expected_shape)
    cache_key = (alias_dtype, expected_shape)
    cached = Vector._alias_cache.get(cache_key)
    if cached is not None:
        return cached
    numel = Vector._numel_from_shape(expected_shape)
    # Keep the established one-dimensional names. Other shapes need their full
    # tuple structure: equal element counts do not imply equal indexing semantics.
    alias_name = (
        f"{alias_dtype.__name__}x{numel}"
        if expected_shape == (numel,)
        else f"Vector[{alias_dtype.__name__}, {expected_shape}]"
    )

    def _payload_bytes():
        if issubclass(alias_dtype, Index):
            raise TypeError("Index vectors are not Storable; use a fixed-width integer element type")
        bits = alias_dtype.width * numel
        if bits % 8:
            raise TypeError(f"{alias_name} is not Storable: total bit width must be a multiple of 8")
        return bits // 8

    def __dsl_align_of__(cls):
        _payload_bytes()
        return max(1, (alias_dtype.width + 7) // 8)

    def __dsl_size_of__(cls):
        return _payload_bytes()

    def __peek_from_ptr__(cls, ptr):
        payload_bytes = _payload_bytes()
        if alias_dtype.is_float and alias_dtype.width < 16:
            # Transport narrow float packed bits through bytes, then recover the dtype.
            bits = ptr_load(ptr, Vector.make_type(payload_bytes, Uint8))
            return cls(bits.bitcast(alias_dtype))
        return ptr_load(ptr, cls)

    def __poke_into_ptr__(cls, ptr, value):
        _payload_bytes()
        value = cls.__coerce__(value)
        if alias_dtype.is_float and alias_dtype.width < 16:
            value = value.bitcast(Uint8)
        ptr_store(value, ptr)

    def __init__(
        self,
        value: Vector | Numeric | Sequence[Numeric],
        shape: int | tuple | None = None,
        dtype: type[Numeric] | None = None,
    ) -> None:
        """Create a vector of this class's type and shape from a vector value, a scalar to broadcast, or elements.

        ``shape`` and ``dtype``, when given, must equal the class's own.
        """
        if shape is not None and Vector._canonical_shape(shape) != expected_shape:
            raise ValueError(f"{type(self).__name__} expects shape {expected_shape}, got {shape}")
        if dtype is not None and dtype is not alias_dtype:
            raise ValueError(f"{type(self).__name__} expects dtype {alias_dtype.__name__}, got {dtype.__name__}")
        if isinstance(value, (int, float, bool, Numeric)):
            value = Vector.filled(expected_shape, value, alias_dtype)
        elif isinstance(value, (list, tuple)):
            value = Vector.from_elements(value, alias_dtype)
        Vector.__init__(self, value, expected_shape, alias_dtype)

    alias_type = type(
        alias_name,
        (Vector,),
        {
            "__module__": Vector.__module__,
            "__init__": __init__,
            "ir_type": lazy_classattr(lambda: Vector.make_type(expected_shape, alias_dtype)),
            "__dsl_size_of__": classmethod(__dsl_size_of__),
            "__dsl_align_of__": classmethod(__dsl_align_of__),
            "__peek_from_ptr__": classmethod(__peek_from_ptr__),
            "__poke_into_ptr__": classmethod(__poke_into_ptr__),
        },
    )
    Vector._alias_cache[cache_key] = alias_type
    return alias_type


Float4E2M1FNx2 = VectorAlias(Float4E2M1FN, 2)
Float4E2M1FNx4 = VectorAlias(Float4E2M1FN, 4)
Float4E2M1FNx8 = VectorAlias(Float4E2M1FN, 8)
Float4E2M1FNx16 = VectorAlias(Float4E2M1FN, 16)
Float4E2M1FNx32 = VectorAlias(Float4E2M1FN, 32)

Float8E4M3x1 = VectorAlias(Float8E4M3, 1)
Float8E4M3x2 = VectorAlias(Float8E4M3, 2)
Float8E4M3x4 = VectorAlias(Float8E4M3, 4)
Float8E4M3x8 = VectorAlias(Float8E4M3, 8)
Float8E4M3x16 = VectorAlias(Float8E4M3, 16)

Float8E4M3B11FNUZx1 = VectorAlias(Float8E4M3B11FNUZ, 1)
Float8E4M3B11FNUZx2 = VectorAlias(Float8E4M3B11FNUZ, 2)
Float8E4M3B11FNUZx4 = VectorAlias(Float8E4M3B11FNUZ, 4)
Float8E4M3B11FNUZx8 = VectorAlias(Float8E4M3B11FNUZ, 8)
Float8E4M3B11FNUZx16 = VectorAlias(Float8E4M3B11FNUZ, 16)

Float8E4M3FNx1 = VectorAlias(Float8E4M3FN, 1)
Float8E4M3FNx2 = VectorAlias(Float8E4M3FN, 2)
Float8E4M3FNx4 = VectorAlias(Float8E4M3FN, 4)
Float8E4M3FNx8 = VectorAlias(Float8E4M3FN, 8)
Float8E4M3FNx16 = VectorAlias(Float8E4M3FN, 16)

Float8E4M3FNUZx1 = VectorAlias(Float8E4M3FNUZ, 1)
Float8E4M3FNUZx2 = VectorAlias(Float8E4M3FNUZ, 2)
Float8E4M3FNUZx4 = VectorAlias(Float8E4M3FNUZ, 4)
Float8E4M3FNUZx8 = VectorAlias(Float8E4M3FNUZ, 8)
Float8E4M3FNUZx16 = VectorAlias(Float8E4M3FNUZ, 16)

Float8E5M2x1 = VectorAlias(Float8E5M2, 1)
Float8E5M2x2 = VectorAlias(Float8E5M2, 2)
Float8E5M2x4 = VectorAlias(Float8E5M2, 4)
Float8E5M2x8 = VectorAlias(Float8E5M2, 8)
Float8E5M2x16 = VectorAlias(Float8E5M2, 16)

Float8E8M0FNUx1 = VectorAlias(Float8E8M0FNU, 1)
Float8E8M0FNUx2 = VectorAlias(Float8E8M0FNU, 2)
Float8E8M0FNUx4 = VectorAlias(Float8E8M0FNU, 4)
Float8E8M0FNUx8 = VectorAlias(Float8E8M0FNU, 8)
Float8E8M0FNUx16 = VectorAlias(Float8E8M0FNU, 16)

BFloat16x1 = VectorAlias(BFloat16, 1)
BFloat16x2 = VectorAlias(BFloat16, 2)
BFloat16x4 = VectorAlias(BFloat16, 4)
BFloat16x8 = VectorAlias(BFloat16, 8)
BFloat16x16 = VectorAlias(BFloat16, 16)

Float16x1 = VectorAlias(Float16, 1)
Float16x2 = VectorAlias(Float16, 2)
Float16x4 = VectorAlias(Float16, 4)
Float16x8 = VectorAlias(Float16, 8)
Float16x16 = VectorAlias(Float16, 16)

Float32x1 = VectorAlias(Float32, 1)
Float32x2 = VectorAlias(Float32, 2)
Float32x4 = VectorAlias(Float32, 4)
Float32x8 = VectorAlias(Float32, 8)
Float64x1 = VectorAlias(Float64, 1)
Float64x2 = VectorAlias(Float64, 2)
Float64x4 = VectorAlias(Float64, 4)

Int4x2 = VectorAlias(Int4, 2)
Int4x4 = VectorAlias(Int4, 4)
Int4x8 = VectorAlias(Int4, 8)
Int4x16 = VectorAlias(Int4, 16)
Int4x32 = VectorAlias(Int4, 32)
Int8x1 = VectorAlias(Int8, 1)
Int8x2 = VectorAlias(Int8, 2)
Int8x4 = VectorAlias(Int8, 4)
Int8x8 = VectorAlias(Int8, 8)
Int8x16 = VectorAlias(Int8, 16)
Int16x1 = VectorAlias(Int16, 1)
Int16x2 = VectorAlias(Int16, 2)
Int16x4 = VectorAlias(Int16, 4)
Int16x8 = VectorAlias(Int16, 8)
Int16x16 = VectorAlias(Int16, 16)

Int32x1 = VectorAlias(Int32, 1)
Int32x2 = VectorAlias(Int32, 2)
Int32x4 = VectorAlias(Int32, 4)
Int32x8 = VectorAlias(Int32, 8)
Int64x1 = VectorAlias(Int64, 1)
Int64x2 = VectorAlias(Int64, 2)
Int64x4 = VectorAlias(Int64, 4)
Int128x1 = VectorAlias(Int128, 1)

Uint8x1 = VectorAlias(Uint8, 1)
Uint8x2 = VectorAlias(Uint8, 2)
Uint8x4 = VectorAlias(Uint8, 4)
Uint8x8 = VectorAlias(Uint8, 8)
Uint8x16 = VectorAlias(Uint8, 16)
Uint16x1 = VectorAlias(Uint16, 1)
Uint16x2 = VectorAlias(Uint16, 2)
Uint16x4 = VectorAlias(Uint16, 4)
Uint16x8 = VectorAlias(Uint16, 8)
Uint16x16 = VectorAlias(Uint16, 16)
Uint32x1 = VectorAlias(Uint32, 1)
Uint32x2 = VectorAlias(Uint32, 2)
Uint32x4 = VectorAlias(Uint32, 4)
Uint32x8 = VectorAlias(Uint32, 8)
Uint64x1 = VectorAlias(Uint64, 1)
Uint64x2 = VectorAlias(Uint64, 2)
Uint64x4 = VectorAlias(Uint64, 4)
Uint128x1 = VectorAlias(Uint128, 1)
