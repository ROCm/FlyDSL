# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

from __future__ import annotations

import builtins
import inspect
from enum import IntEnum
from fractions import Fraction
from functools import wraps
from typing import TYPE_CHECKING, TypeVar, overload

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any, Callable, Iterator, ParamSpec

    from .numeric import Boolean, Int32, Int64, Integer, Numeric
    from .typing import (
        Basis,
        ComposedLayout,
        CoordSwizzle,
        CopyAtom,
        FastDivmodDivisor,
        IntTuple,
        Layout,
        MmaAtom,
        Pointer,
        SparseElem,
        Swizzle,
        Tensor,
        Tile,
        TiledCopy,
        TiledMma,
        Vector,
    )

    _P = ParamSpec("_P")

from .._mlir import ir
from .._mlir._mlir_libs._mlirDialectsFly import _Basis
from .._mlir.dialects import arith as _arith
from .._mlir.dialects import fly
from .._mlir.dialects.fly import AddressSpace, CachePolicy, GemmTraversalOrder, MmaOperand
from .._mlir.extras import types as T
from .enum import AtomicOp, SyncScope
from .meta import dsl_loc_tracing, dsl_wrap_result

__all__ = [
    # Enum Attributes
    "AtomicOp",
    "AddressSpace",
    "CachePolicy",
    "MmaOperand",
    "GemmTraversalOrder",
    # Types
    "IntTupleType",
    "BasisType",
    "TileType",
    "LayoutType",
    "SwizzleType",
    "CoordSwizzleType",
    "ComposedLayoutType",
    "SparseElemType",
    "PointerType",
    "MemRefType",
    "CoordTensorType",
    "CopyAtomType",
    "MmaAtomType",
    "TiledCopyType",
    "TiledMmaType",
    "CopyOpUniversalCopyType",
    "CopyOpUniversalAtomicType",
    "MmaOpUniversalFMAType",
    "FastDivModType",
    "LayoutT",
    # UniversalOps
    "UniversalCopy",
    "UniversalCopy8b",
    "UniversalCopy16b",
    "UniversalCopy32b",
    "UniversalCopy64b",
    "UniversalCopy128b",
    "UniversalAtomic",
    "UniversalAtomicAdd",
    "UniversalAtomicMax",
    "UniversalAtomicMin",
    "UniversalAtomicAnd",
    "UniversalAtomicOr",
    "UniversalAtomicInc",
    "UniversalAtomicDec",
    "UniversalFMA",
    # Constexpr functions
    "const_expr",
    "range_constexpr",
    "range",
    "rank",
    "depth",
    "has_none",
    # DSL functions
    "static",
    "make_int_tuple",
    "make_shape",
    "make_stride",
    "make_coord",
    "make_layout",
    "make_layout_like",
    "make_ordered_layout",
    "make_composed_layout",
    "make_identity_layout",
    "make_view",
    "make_fragment_layout_like",
    "make_fragment_like",
    "get_scalar",
    "get_leaves",
    "make_fast_divmod",
    "fast_divmod",
    "fast_divmod_get_divisor",
    "get_shape",
    "get_stride",
    "get_layout",
    "get_iter",
    "composed_get_inner",
    "composed_get_offset",
    "composed_get_outer",
    "int_tuple_add",
    "int_tuple_sub",
    "int_tuple_mul",
    "int_tuple_div",
    "int_tuple_mod",
    "int_tuple_product",
    "int_tuple_product_each",
    "int_tuple_product_like",
    "shape_div",
    "ceil_div",
    "elem_less",
    "equal",
    "get",
    "get_",
    "take",
    "select",
    "group",
    "append",
    "prepend",
    "slice",
    "dice",
    "size",
    "coprofile",
    "coshape",
    "cosize",
    "crd2idx",
    "idx2crd",
    "get_flat_coord",
    "get_1d_coord",
    "coalesce",
    "composition",
    "complement",
    "right_inverse",
    "left_inverse",
    "logical_divide",
    "zipped_divide",
    "tiled_divide",
    "flat_divide",
    "logical_product",
    "zipped_product",
    "tiled_product",
    "flat_product",
    "blocked_product",
    "raked_product",
    "recast_layout",
    "tile_to_shape",
    "make_mma_atom",
    "make_copy_atom",
    "atom_set_value",
    "copy_atom_call",
    "mma_atom_call",
    "make_tiled_copy",
    "make_tiled_mma",
    "tiled_copy_partition_src",
    "tiled_copy_partition_dst",
    "tiled_copy_retile",
    "tiled_mma_partition",
    "tiled_mma_partition_shape",
    "mma_make_fragment",
    "copy",
    "gemm",
    "make_ptr",
    "get_dyn_shared",
    "inttoptr",
    "ptrtoint",
    "to_llvm_ptr",
    "add_offset",
    "apply_swizzle",
    "ptr_load",
    "ptr_store",
    "recast_iter",
    "memref_alloca",
    "memref_load_vec",
    "memref_store_vec",
    "memref_load",
    "memref_store",
    "printf",
    "assume",
    "make_tile",
]

LayoutT = TypeVar("LayoutT", bound="Layout | ComposedLayout | Tensor")
"""A layout or tensor type kept from argument to result; dividing a ``Tensor`` gives a ``Tensor``, a ``Layout`` a ``Layout``."""


def UniversalCopy(bit_size: int) -> CopyOpUniversalCopyType:
    """Copy op that moves ``bit_size`` bits per atom call with plain loads and stores; pass it to ``make_copy_atom``."""
    return CopyOpUniversalCopyType.get(bit_size)


UniversalCopy8b = lambda: CopyOpUniversalCopyType.get(8)
UniversalCopy16b = lambda: CopyOpUniversalCopyType.get(16)
UniversalCopy32b = lambda: CopyOpUniversalCopyType.get(32)
UniversalCopy64b = lambda: CopyOpUniversalCopyType.get(64)
UniversalCopy128b = lambda: CopyOpUniversalCopyType.get(128)


def UniversalAtomic(
    atomic_op: AtomicOp,
    val_type: type[Numeric],
    syncscope: str = SyncScope.System,
) -> CopyOpUniversalAtomicType:
    """Copy op doing ``dst = atomic_op(dst, src)`` atomically per ``val_type`` element; the old value is not returned.

    ``syncscope`` is the LLVM atomicrmw sync scope string. It defaults to
    ``SyncScope.System``, i.e. the system scope.  Use ``fx.SyncScope`` /
    ``fx.rocdl.SyncScope`` for the target-specific values. The update is a
    monotonic (relaxed) atomic. Floating-point ``val_type`` supports only
    ``AtomicOp.Add``, ``Max`` and ``Min``; ``Inc`` and ``Dec`` wrap like LLVM's
    ``uinc_wrap`` and ``udec_wrap``.
    """
    return CopyOpUniversalAtomicType.get(int(atomic_op), val_type.ir_type, syncscope)


UniversalAtomicAdd = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Add, val_type, syncscope)
UniversalAtomicMax = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Max, val_type, syncscope)
UniversalAtomicMin = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Min, val_type, syncscope)
UniversalAtomicAnd = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.And, val_type, syncscope)
UniversalAtomicOr = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Or, val_type, syncscope)
UniversalAtomicInc = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Inc, val_type, syncscope)
UniversalAtomicDec = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Dec, val_type, syncscope)


def UniversalFMA(ty: type[Numeric]) -> MmaOpUniversalFMAType:
    """MMA op computing ``d = a * b + c`` on one floating-point ``ty`` value per thread, for ``make_mma_atom``."""
    return MmaOpUniversalFMAType.get(ty.ir_type)


# ===----------------------------------------------------------------------=== #
# Internal
# ===----------------------------------------------------------------------=== #


def _is_int_tuple_value(value):
    return isinstance(value, ir.Value) and isinstance(value.type, IntTupleType)


def _expand_int_tuple_leaves(value):
    from .numeric import Int32, Int64, Numeric
    from .typing import Basis

    if _is_int_tuple_value(value):
        return _expand_int_tuple_leaves(value.to_py_value())
    # widen narrow dynamic ints to i32
    if isinstance(value, Numeric):
        if isinstance(value.value, ir.Value) and type(value).width < 32:
            return Int32(value).value
        return _expand_int_tuple_leaves(value.value)
    if isinstance(value, ir.Value) and isinstance(value.type, ir.IntegerType) and value.type.width < 32:
        return Int32(value).value
    if isinstance(value, ir.Value) and isinstance(value.type, ir.IndexType):
        return Int64(value).value
    if isinstance(value, Basis):
        return _Basis(_expand_int_tuple_leaves(value.value), value.modes)
    if isinstance(value, (list, tuple)):
        return tuple(_expand_int_tuple_leaves(v) for v in value)
    return value


def _infer_int_tuple_type(value):
    return fly.infer_int_tuple_type(_expand_int_tuple_leaves(value))


def _infer_variadic_int_tuple_type(values):
    if len(values) == 1 and _is_int_tuple_value(values[0]):
        values = values[0]
    return _infer_int_tuple_type(values)


is_profile_congruent = fly.is_profile_congruent
is_profile_weakly_congruent = fly.is_profile_weakly_congruent


def _check_profile(match_func, lhs, rhs):
    if not match_func(lhs, rhs):
        raise ValueError(f"profile mismatch: {match_func.__name__}({lhs.type}, {rhs.type}) is False")


# ---- IntTuple covariance ----
# Covariance rules (Python value → fly.IntTuple):
#   int             <: fly.IntTuple<int>           (leaf)
#   Numeric         <: fly.IntTuple<Numeric>       (leaf, e.g. Int32(5))
#   tuple(X1, ...)  <: fly.IntTuple<(X1, ...)>     (non-leaf; tuple is constructor)
#   fly.IntTuple    <: fly.IntTuple                (trivial)


def _coerce_int_tuple(v):
    if _is_int_tuple_value(v):
        return v
    return make_int_tuple(v)


def _coerce_int_tuple_permissive(v):
    if isinstance(v, ir.Value):
        return v
    return make_int_tuple(v)


def coerce_int_tuple_args(*arg_names, permissive=False):
    coerce = _coerce_int_tuple_permissive if permissive else _coerce_int_tuple

    def decorator(fn: "Callable[_P, Any]") -> "Callable[_P, Any]":
        sig = inspect.signature(fn)

        @wraps(fn)
        def wrapper(*args: "_P.args", **kwargs: "_P.kwargs"):
            bound = sig.bind_partial(*args, **kwargs)
            for name in arg_names:
                v = bound.arguments.get(name)
                if v is None:
                    continue
                bound.arguments[name] = coerce(v)
            return fn(*bound.args, **bound.kwargs)

        return wrapper

    return decorator


# ===----------------------------------------------------------------------=== #
# Compile-time utility
# ===----------------------------------------------------------------------=== #


def const_expr(x):
    """Mark the ``if``/``while`` condition ``x`` as compile-time: Python evaluates it while tracing; returns ``x``.

    ``if const_expr(N > 64):`` keeps only the taken branch in the kernel; no
    runtime branch is emitted. ``x`` must be a Python value at trace time.
    """
    return x


def range_constexpr(*args: int) -> builtins.range:
    """Python ``range([start,] stop[, step])``: a ``for`` loop over it is unrolled while tracing, one body per index.

    The loop index is a Python int, so the body can branch on it or index a
    Python list; trace time grows with the trip count.
    """
    return builtins.range(*args)


def range(
    *args: Integer,
    unroll: int = -1,
    unroll_full: bool = False,
) -> Iterator[Integer]:
    """Run-time loop ``for i in range([start,] stop[, step])``: the body is traced once; ``i`` has the bounds' common
    type.

    - ``unroll=N``: unroll by ``N`` (``N >= 2``); ``unroll=1`` disables unrolling.
    - ``unroll_full=True``: unroll completely. Needs a trip count that is a
      compile-time constant after lowering, such as Python int bounds.

    Unlike ``range_constexpr``, the body is traced once, so trace time does not
    grow with the trip count. The loop index is a runtime value, so the body
    cannot branch on it with ``const_expr`` or use it to index a Python list.
    """
    raise RuntimeError(
        "fx.range() is only valid as the iterable of a `for` statement in a @flyc.kernel or @flyc.jit "
        "function; use range_constexpr for a static loop that runs while tracing"
    )


def rank(int_or_tuple: IntTuple | Layout | ComposedLayout | Tensor) -> int:
    """Return the number of top-level modes of ``int_or_tuple`` as a Python int; a scalar has rank 1.

    A leaf integer has rank 1; each child of a nested tuple counts as one mode.

    Examples:
        rank(8)              -> 1
        rank((8, 16))        -> 2
        rank((8, (4, 2)))    -> 2   (the nested (4, 2) still counts as one mode)
    """
    if isinstance(int_or_tuple, (int, Fraction)):
        return 1
    if isinstance(int_or_tuple, tuple):
        return len(int_or_tuple)
    return fly.rank(int_or_tuple)


def depth(int_or_tuple: IntTuple | Layout | ComposedLayout | Tensor) -> int:
    """Return how deeply ``int_or_tuple`` nests as a Python int: 0 for a scalar, 1 for a flat tuple.

    A leaf integer has depth 0; a flat tuple has depth 1; each extra level of
    nesting adds one.

    Examples:
        depth(8)             -> 0
        depth((8, 16))       -> 1
        depth((8, (4, 2)))   -> 2
    """
    if isinstance(int_or_tuple, (int, Fraction)):
        return 0
    if isinstance(int_or_tuple, tuple):
        return 1 + max((depth(c) for c in int_or_tuple), default=0)
    return fly.depth(int_or_tuple)


# ===----------------------------------------------------------------------=== #
# Constructors
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def static(result_type: ir.Type) -> IntTuple | Layout | ComposedLayout | Swizzle | CoordSwizzle | Tile:
    """Materialize the fully static value ``result_type`` encodes as its DSL value (``Layout``, ``Swizzle``, ``Tile``, ...).

    Used for fully known compile-time objects: static tuples, tiles, swizzles, layout, etc.
    All information lives in the type, so no runtime operands are needed.

    Examples:
        static(IntTupleType.get((4, 8)))          -> a static (4, 8) tuple
        static(SwizzleType.get(3, 3, 3))          -> a static swizzle descriptor
    """
    return fly.static(result_type)


@dsl_loc_tracing
def make_int_tuple(elems: IntTuple) -> IntTuple:
    """Build an ``IntTuple`` from the nested ``elems``: Python ints become static leaves, ``Integer`` values dynamic ones.

    A scalar gives a leaf, ``(8,)`` a rank-1 tuple.

    Examples:
        make_int_tuple((4, 8))           -> static tuple (4, 8)
        make_int_tuple((m, 8))           -> (m, 8) where m is a runtime int
    """
    IntTupleTy, dyncElems = _infer_int_tuple_type(elems)
    return fly.make_int_tuple(IntTupleTy, dyncElems)


@dsl_loc_tracing
def make_shape(*shape: IntTuple) -> IntTuple:
    """Build a shape ``IntTuple`` with one mode per argument, so ``make_shape(8)`` is the rank-1 tuple ``(8,)``.

    Supports nested shapes for hierarchical tiling. A single ``IntTuple``
    argument is used as the whole shape.

    Examples:
        make_shape(8, 16)          -> (8, 16)
        make_shape(9, (4, 8))      -> (9, (4, 8))  (second mode is sub-structured)
    """
    IntTupleTy, dyncElems = _infer_variadic_int_tuple_type(shape)
    return fly.make_shape(IntTupleTy, dyncElems)


@dsl_loc_tracing
def make_stride(*stride: IntTuple) -> IntTuple:
    """Build a stride ``IntTuple`` with one mode per argument: the step, in elements, along each mode of a shape.

    Nested structure must mirror the shape it will be paired with.

    Examples:
        make_stride(1, 8)                  -> column-major stride for (8, 16)
        make_stride(16, 1)                 -> row-major stride for (8, 16)
    """
    IntTupleTy, dyncElems = _infer_variadic_int_tuple_type(stride)
    return fly.make_stride(IntTupleTy, dyncElems)


@dsl_loc_tracing
def make_coord(*coord: IntTuple) -> IntTuple:
    """Build a coordinate ``IntTuple`` with one mode per argument; a ``None`` mode selects the whole mode when slicing.

    Use `None` in a mode to mean "all positions of that mode" (a free axis).

    Examples:
        make_coord(3, 5)           -> point coordinate (row 3, col 5)
        make_coord(None, bid)      -> (:, bid)  keep first axis free, pick second
    """
    IntTupleTy, dyncElems = _infer_variadic_int_tuple_type(coord)
    return fly.make_coord(IntTupleTy, dyncElems)


@dsl_loc_tracing
def make_layout(
    shape: IntTuple,
    stride: IntTuple,
) -> Layout:
    """Build the layout ``shape:stride``, mapping a coordinate to ``sum(coord_i * stride_i)``; the two must be congruent.

    Accepts Python tuples directly (auto-converted). The mapping is:
    `index = sum(coord_i * stride_i)`.

    Examples:
        make_layout((4, 8), (1, 4))      -> ((4, 8), (1, 4))
        make_layout((4, 8), (8, 1))      -> ((4, 8), (8, 1))
    """
    if not _is_int_tuple_value(shape):
        shape = make_int_tuple(shape)
    if not _is_int_tuple_value(stride):
        stride = make_int_tuple(stride)
    _check_profile(is_profile_congruent, shape, stride)
    return fly.make_layout(shape, stride=stride)


@dsl_loc_tracing
def make_layout_like(ref: Layout) -> Layout:
    """Return a compact layout with ``ref``'s shape and stride order; stride-0 (broadcast) modes stay 0.

    Examples:
        make_layout_like(make_layout((4, 8), (2, 16)))   -> (4,8):(1,4)
        make_layout_like(make_layout((4, 8), (8, 1)))    -> (4,8):(8,1)
    """
    return fly.make_layout_like(ref)


@dsl_loc_tracing
def make_ordered_layout(
    shape: IntTuple,
    order: IntTuple,
) -> Layout:
    """Build a compact layout of ``shape`` whose stride order is ``order``: the mode with the smallest entry gets stride 1.

    `order[i]` says where mode *i* sits when ranking strides from fastest
    (smallest value) to slowest. Lower means more contiguous.

    Examples:
        make_ordered_layout((M, N), (0, 1))  # column-major: M iterates fastest
        make_ordered_layout((M, N), (1, 0))  # row-major:    N iterates fastest
    """
    if not _is_int_tuple_value(shape):
        shape = make_int_tuple(shape)
    if not _is_int_tuple_value(order):
        order = make_int_tuple(order)
    _check_profile(is_profile_weakly_congruent, order, shape)
    return fly.make_ordered_layout(shape, order)


@overload
def make_composed_layout(
    inner: Layout | ComposedLayout | Swizzle, offset: IntTuple, outer: Layout | ComposedLayout
) -> ComposedLayout: ...
@overload
def make_composed_layout(
    inner: Layout | ComposedLayout | Swizzle, outer: Layout | ComposedLayout
) -> ComposedLayout: ...
@dsl_loc_tracing
def make_composed_layout(
    inner: Layout | ComposedLayout | Swizzle,
    offset_or_outer: IntTuple | Layout | ComposedLayout,
    outer: Layout | ComposedLayout | None = None,
) -> ComposedLayout:
    """Compose ``inner`` (a swizzle or layout) after ``outer``: coordinate ``c`` maps to ``inner(offset + outer(c))``.

    Called as ``(inner, outer)`` or ``(inner, offset, outer)``; the constant
    ``offset`` is added after the outer mapping and defaults to zero. The outer
    mapping may itself be a composed layout, allowing composition chains.

    Examples:
        make_composed_layout(swizzle, layout)           # no offset
        make_composed_layout(swizzle, 16, layout)       # with offset = 16
    """
    if outer is None:
        outer = offset_or_outer
        offset = coprofile(outer)
    else:
        offset = offset_or_outer
        if not _is_int_tuple_value(offset):
            offset = make_int_tuple(offset)
    return fly.make_composed_layout(inner, offset, outer)


@dsl_loc_tracing
def make_identity_layout(shape: IntTuple) -> Layout:
    """Build the layout of ``shape`` that maps each coordinate to itself (basis strides ``1E0, 1E1, ...``).

    A view over it (``make_view((0, 0), identity)``) has coordinates as its
    elements. The result keeps *shape* and uses basis-tuple strides derived
    from that shape's profile (e.g. `(4, 8) -> (1E0, 1E1)`), so coordinates
    stay symbolic instead of being collapsed to one flat linear address.

    Examples:
        make_identity_layout((4, 8))   -> ((4, 8), (1E0, 1E1))
    """
    if not _is_int_tuple_value(shape):
        shape = make_int_tuple(shape)
    return fly.make_identity_layout(shape)


@dsl_loc_tracing
@coerce_int_tuple_args("iter", permissive=True)
def make_view(
    iter: Pointer | IntTuple,
    layout: Layout | ComposedLayout,
) -> Tensor:
    """Return a tensor of ``layout`` over ``iter``: memory for a ``Pointer``, coordinates for an integer tuple ``iter``.

    A coordinate tensor's element at ``c`` is the coordinate ``iter + layout(c)``;
    with an identity layout, partitioning it gives each thread its coordinates.
    """
    return fly.make_view(iter, layout)


@dsl_loc_tracing
def make_fragment_layout_like(tensor: Tensor | Layout) -> Layout:
    """Return a compact layout of ``tensor``'s shape for a register fragment: mode 0 first, the rest in stride order.

    Mode 0 becomes column-major with stride 1; the other modes follow it in the
    stride order they have in ``tensor``.
    """
    return fly.make_fragment_layout_like(tensor)


@dsl_loc_tracing
def make_fragment_like(
    tensor: Tensor | Layout,
    dtype: type[Numeric] | SparseElem | None = None,
) -> Tensor:
    """Allocate a register tensor with ``tensor``'s ``make_fragment_layout_like`` layout and ``dtype`` (default its own).

    ``dtype`` is required when ``tensor`` is a ``Layout``.
    """
    if hasattr(dtype, "ir_type"):
        dtype = dtype.ir_type
    return fly.make_fragment_like(tensor, dtype=dtype)


# ===----------------------------------------------------------------------=== #
# Extractors
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
@dsl_wrap_result
def get_scalar(int_tuple: IntTuple) -> int | Integer | Basis:
    """Return the value of the leaf ``int_tuple``: a Python int if static, an ``Int32``/``Int64`` if dynamic.

    The input must be a leaf, not a tuple (``make_coord(tid)`` is the rank-1
    tuple ``(tid,)``). A basis leaf gives a ``Basis``; a non-``IntTuple`` input
    is returned as is.

    Examples:
        get_scalar(make_int_tuple(tid)) -> Int32(tid)
        get_scalar(make_int_tuple(5)) -> 5
    """
    from .typing import IntTuple

    if not _is_int_tuple_value(int_tuple):
        return int_tuple
    leaf_ty = int_tuple.type
    if leaf_ty.is_leaf and leaf_ty.is_static:
        return IntTuple._static_leaf_to_py(leaf_ty)
    return IntTuple._dynamic_leaf_to_py(leaf_ty, fly.get_scalar(int_tuple))


@dsl_loc_tracing
@dsl_wrap_result
def get_leaves(
    input: IntTuple,
    dynamic_only: bool = False,
) -> tuple[int | Integer | Basis | None, ...]:
    """Return the leaves of ``input`` in order as a flat tuple: Python ints if static, ``Integer`` values if dynamic.

    Set *dynamic_only=True* to keep only runtime values and drop static
    constants - handy when you need the inputs that were passed at call time.
    fly.get_leaves extracts the runtime values; static leaves are read off the
    type, with a ``*`` leaf as ``None``.

    Examples:
        get_leaves(make_coord(tid, 0)) -> (Int32(tid), 0)
        get_leaves(make_coord(tid, 0), dynamic_only=True) -> (Int32(tid),) # 0 is static, dropped
        get_leaves(make_coord(None, tid)) -> (None, Int32(tid))
    """
    from .typing import IntTuple

    def _walk_int_tuple_leaves(ty):
        if ty.is_leaf:
            yield ty
            return
        for i in range_constexpr(ty.rank):
            yield from _walk_int_tuple_leaves(ty.at(i))

    ty = IntTupleType(input.type)
    res_lists = fly.GetLeavesOp(input)
    dyn_iter = iter(res_lists.results)
    out = []
    for leaf_ty in _walk_int_tuple_leaves(ty):
        if leaf_ty.is_static:
            if not dynamic_only:
                out.append(IntTuple._static_leaf_to_py(leaf_ty))
        else:
            out.append(IntTuple._dynamic_leaf_to_py(leaf_ty, next(dyn_iter)))
    return tuple(out)


@dsl_loc_tracing
def get_shape(layout: Layout | ComposedLayout | Tensor) -> IntTuple:
    """Return the shape of ``layout``, or of a tensor's layout.

    :prefer: ``fx.Layout.shape``, ``fx.Tensor.shape``, ``fx.ComposedLayout.shape``; the property gives the same shape
    """
    return fly.get_shape(layout)


@dsl_loc_tracing
def get_stride(layout: Layout | Tensor) -> IntTuple:
    """Return the stride of ``layout``, or of a tensor's layout; a composed layout has none.

    :prefer: ``fx.Layout.stride``, ``fx.Tensor.stride``; the property gives the same stride
    """
    return fly.get_stride(layout)


@dsl_loc_tracing
def get_layout(memref: Tensor) -> Layout | ComposedLayout:
    """Return the layout of the tensor ``memref``.

    :prefer: ``fx.Tensor.layout``; the property gives the same layout
    """
    return fly.get_layout(memref)


@dsl_loc_tracing
def get_iter(memref: Tensor) -> Pointer | IntTuple:
    """Return the iterator of the tensor ``memref``: its base ``Pointer``, or a coordinate tensor's base coordinate.

    :prefer: ``fx.Tensor.iter``; the property gives the same iterator
    """
    return fly.get_iter(memref)


@dsl_loc_tracing
def composed_get_inner(input: ComposedLayout) -> Layout | ComposedLayout | Swizzle:
    """Return the inner function (applied last) of the composed layout ``input``, such as its swizzle.

    :prefer: ``fx.ComposedLayout.inner``; the property gives the same function
    """
    return fly.composed_get_inner(input)


@dsl_loc_tracing
def composed_get_offset(input: ComposedLayout) -> IntTuple:
    """Return the offset that the composed layout ``input`` adds between its outer and inner functions.

    :prefer: ``fx.ComposedLayout.offset``; the property gives the same offset
    """
    return fly.composed_get_offset(input)


@dsl_loc_tracing
def composed_get_outer(input: ComposedLayout) -> Layout | ComposedLayout:
    """Return the outer layout (applied first) of the composed layout ``input``.

    :prefer: ``fx.ComposedLayout.outer``; the property gives the same layout
    """
    return fly.composed_get_outer(input)


# ===----------------------------------------------------------------------=== #
# IntTuple operations
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_add(
    lhs: IntTuple,
    rhs: IntTuple,
) -> IntTuple:
    """Element-wise sum of two int tuples, the shorter padded with ``0``; works when both are Python tuples.

    ``a + b`` does the same when ``a`` or ``b`` is an ``IntTuple``; on two Python tuples ``+`` concatenates them.
    """
    return fly.int_tuple_add(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_sub(
    lhs: IntTuple,
    rhs: IntTuple,
) -> IntTuple:
    """Element-wise difference of two int tuples, the shorter padded with ``0``; works when both are Python tuples.

    ``a - b`` does the same when ``a`` or ``b`` is an ``IntTuple``.
    """
    return fly.int_tuple_sub(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_mul(
    lhs: IntTuple,
    rhs: IntTuple,
) -> IntTuple:
    """Element-wise product of two int tuples, the shorter padded with ``1``; works when both are Python tuples.

    ``a * b`` does the same when ``a`` or ``b`` is an ``IntTuple``; ``*`` of a Python tuple by an int repeats it.
    """
    return fly.int_tuple_mul(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_div(
    lhs: IntTuple,
    rhs: IntTuple,
) -> IntTuple:
    """Element-wise quotient of two int tuples, a shorter ``rhs`` padded with ``1``; works when both are Python tuples.

    Integer division; ``a // b`` does the same when ``a`` or ``b`` is an ``IntTuple``.
    """
    return fly.int_tuple_div(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_mod(
    lhs: IntTuple,
    rhs: IntTuple,
) -> IntTuple:
    """Element-wise remainder of two int tuples with the same profile; works when both are Python tuples.

    ``a % b`` does the same when ``a`` or ``b`` is an ``IntTuple``.
    """
    return fly.int_tuple_mod(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple")
def int_tuple_product(int_tuple: IntTuple) -> IntTuple:
    """Return the product of all leaves of ``int_tuple`` as a scalar ``IntTuple``: ``((2, 4), 3)`` gives ``24``."""
    return fly.int_tuple_product(int_tuple)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple")
def int_tuple_product_each(int_tuple: IntTuple) -> IntTuple:
    """Return the product of each top-level mode of ``int_tuple``: ``((2, 4), 3)`` gives ``(8, 3)``."""
    return fly.int_tuple_product_each(int_tuple)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_product_like(
    lhs: IntTuple,
    rhs: IntTuple,
) -> IntTuple:
    """Multiply the leaves of ``lhs`` under each leaf of the profile ``rhs``: ``((2, 4), 3)`` like ``(1, 1)`` is ``(8, 3)``."""
    return fly.int_tuple_product_like(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def shape_div(
    lhs: IntTuple,
    rhs: IntTuple,
) -> IntTuple:
    """Divide the shape ``lhs`` by ``rhs`` mode by mode; a scalar ``rhs`` is used up from the left: ``(8, 6) / 4 = (2, 6)``.

    A mode smaller than what is left of the divisor becomes 1:
    ``shape_div((2, 6), 4)`` is ``(1, 3)``.
    """
    return fly.shape_div(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def ceil_div(
    lhs: IntTuple,
    rhs: IntTuple,
) -> IntTuple:
    """Divide ``lhs`` by ``rhs`` mode by mode, rounding up; a scalar ``rhs`` is used up from the left like ``shape_div``."""
    return fly.ceil_div(lhs, rhs)


@dsl_loc_tracing
@dsl_wrap_result
@coerce_int_tuple_args("lhs", "rhs")
def elem_less(
    lhs: IntTuple,
    rhs: IntTuple,
) -> Boolean:
    """Return whether every element of ``lhs`` is less than the matching element of ``rhs``, as a ``Boolean``.

    The usual bounds check: ``elem_less(coord, shape)``.
    """
    return fly.elem_less(lhs, rhs)


@dsl_loc_tracing
@dsl_wrap_result
@coerce_int_tuple_args("lhs", "rhs")
def equal(
    lhs: IntTuple,
    rhs: IntTuple,
) -> Boolean:
    """Return whether ``lhs`` and ``rhs`` are equal element by element, as a ``Boolean``."""
    return fly.equal(lhs, rhs)


# ===----------------------------------------------------------------------=== #
# IntTuple operations
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def get(
    int_tuple: IntTuple,
    mode: int,
) -> ir.Value | int | Integer | Basis | None:
    """Return leaf ``mode`` of ``int_tuple`` as a scalar: an ``index``-typed value for an ``IntTuple``, else the element.

    The mode must be a leaf. ``get_`` returns the mode as an ``IntTuple``
    instead, and ``get_scalar(int_tuple[mode])`` as a DSL integer.

    :meta private:
    """
    if isinstance(int_tuple, (list, tuple)):
        return int_tuple[mode]
    selected = fly.select(int_tuple, indices=[mode])
    result = fly.get_scalar(selected)
    if isinstance(result, ir.Value) and not isinstance(result.type, ir.IndexType):
        result = _arith.IndexCastOp(T.index(), result).result
    return result


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def get_(
    int_tuple: IntTuple | LayoutT,
    mode: int | list[int],
) -> IntTuple | LayoutT:
    """Return mode ``mode`` of ``int_tuple``, or the nested mode at the index path ``mode`` when it is a list.

    A layout or tensor gives a layout or tensor of that mode.
    """
    if isinstance(mode, int):
        mode = [mode]
    return fly.get(int_tuple, mode)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def take(
    int_tuple: IntTuple | LayoutT,
    begin: int,
    end: int,
) -> IntTuple | LayoutT:
    """Return modes ``[begin, end)`` of ``int_tuple``; a single mode comes back unwrapped."""
    return fly.take(int_tuple, begin=begin, end=end)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def select(
    int_tuple: IntTuple | LayoutT,
    indices: Sequence[int],
) -> IntTuple | LayoutT:
    """Return the modes of ``int_tuple`` at ``indices``, in that order: ``select(t, [2, 0])`` is ``(t[2], t[0])``."""
    return fly.select(int_tuple, indices=indices)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def group(
    int_tuple: IntTuple | LayoutT,
    begin: int,
    end: int,
) -> IntTuple | LayoutT:
    """Merge modes ``[begin, end)`` of ``int_tuple`` into one nested mode: ``group((8, 6, 4), 1, 3)`` is ``(8, (6, 4))``."""
    return fly.group(int_tuple, begin=begin, end=end)


@dsl_loc_tracing
@coerce_int_tuple_args("base", "elem", permissive=True)
def append(
    base: IntTuple | Layout | ComposedLayout,
    elem: IntTuple | Layout,
    *,
    n: int | None = None,
) -> IntTuple | Layout | ComposedLayout:
    """Add ``elem`` as the last mode of ``base`` (a scalar counts as rank 1); with ``n``, repeat it up to rank ``n``."""
    return fly.append(base, elem, n=n)


@dsl_loc_tracing
@coerce_int_tuple_args("base", "elem", permissive=True)
def prepend(
    base: IntTuple | Layout | ComposedLayout,
    elem: IntTuple | Layout,
    *,
    n: int | None = None,
) -> IntTuple | Layout | ComposedLayout:
    """Add ``elem`` as the first mode of ``base`` (a scalar counts as rank 1); with ``n``, repeat it up to rank ``n``."""
    return fly.prepend(base, elem, n=n)


@dsl_loc_tracing
def slice(
    src: IntTuple | LayoutT,
    coord: IntTuple,
) -> IntTuple | LayoutT:
    """Keep the modes of ``src`` where ``coord`` is ``None`` and drop the fixed ones; a sliced tensor starts at ``coord``.

    A None in coord means "all of this axis"; a fixed integer picks that index
    and the mode disappears from the result. A layout or tensor keeps the
    offset of the fixed coordinate (in its pointer, or as a composed layout's offset).

    Examples:
        slice(make_int_tuple((4, 8, 16)), (None, 3, None))   -> (4, 16)   # mode 1 fixed, dropped
        slice(layout, make_coord(None, bid)) -> sub-layout for column `bid`
    """
    if not _is_int_tuple_value(coord):
        coord = make_int_tuple(coord)
    _check_profile(is_profile_weakly_congruent, coord, src)
    return fly.slice(src, coord)


@dsl_loc_tracing
def dice(
    src: IntTuple | Layout,
    coord: IntTuple,
) -> IntTuple | Layout:
    """Keep the modes of ``src`` where ``coord`` is fixed and drop the ``None`` ones, the complement of ``slice``.

    Useful for extracting the per-tile / per-thread coordinate from a partitioned layout.

    Examples:
        dice(make_int_tuple((4, 8, 16)), (None, 3, None))    -> 8
        dice(layout, make_coord(tid, None)) -> the thread-only part
    """
    if not _is_int_tuple_value(coord):
        coord = make_int_tuple(coord)
    _check_profile(is_profile_weakly_congruent, coord, src)
    return fly.dice(src, coord)


# ===----------------------------------------------------------------------=== #
# LayoutLike operations
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def size(int_tuple: IntTuple | Layout | ComposedLayout | Tensor) -> IntTuple:
    """Return the number of elements: the product of the shape ``int_tuple``, or of a layout's or tensor's shape."""
    return fly.size(int_tuple)


@dsl_loc_tracing
def coprofile(layout: Layout | ComposedLayout | Tensor) -> IntTuple:
    """Return ``layout``'s codomain profile with zero leaves: ``0`` for integer strides, ``(0, 0)`` for strides ``1E0, 1E1``."""
    return fly.coprofile(layout)


@dsl_loc_tracing
def coshape(layout: Layout | ComposedLayout | Tensor) -> IntTuple:
    """Return the extent of ``layout``'s codomain: ``cosize`` for integer strides, one extent per basis mode otherwise."""
    return fly.coshape(layout)


@dsl_loc_tracing
def cosize(layout: Layout | ComposedLayout | Tensor) -> IntTuple:
    """Return the size of ``layout``'s codomain, its largest offset plus one: ``(4, 8):(2, 16)`` gives ``119``."""
    return fly.cosize(layout)


@dsl_loc_tracing
def crd2idx(
    crd: IntTuple,
    layout: Layout | ComposedLayout,
) -> IntTuple:
    """Map the coordinate ``crd`` to its offset through ``layout``, ``sum(crd_i * stride_i)`` for a plain layout.

    ``crd`` may be hierarchical, flat or a 1-D index. For flat layouts this
    reduces to the familiar `sum(coord_i * stride_i)`.
    Nested / composed layouts recurse through sub-layouts, apply offsets, and may
    apply swizzles, so the general case is richer than a single multiply-add.
    With basis strides (an identity layout) the result is a coordinate tuple.

    Examples:
        crd2idx((1, 2), make_layout((4, 8), (1, 4)))   -> 9
        crd2idx(7, make_layout((4, 8), (1, 4)))        -> 7
    """
    if not _is_int_tuple_value(crd):
        crd = make_int_tuple(crd)
    _check_profile(is_profile_weakly_congruent, crd, layout)
    return fly.crd2idx(crd, layout)


@dsl_loc_tracing
def idx2crd(
    index: IntTuple,
    layout: Layout,
) -> IntTuple:
    """Map the offset ``index`` to its ``layout`` coordinate: ``index // stride_i % shape_i`` per leaf, nested like the shape.

    This is the inverse of `crd2idx` for non-composed layouts; the result keeps
    the same nested structure as the layout's shape. Composed layouts / swizzles
    are not accepted here.

    Examples:
        idx2crd(9, make_layout((4, 8), (1, 4)))        -> (1, 2)
        idx2crd(5, make_layout((4, 8), (8, 1)))        -> (0, 5)

    :prefer: ``fx.Layout.get_hier_coord``; the member form of the same operation
    """
    if not _is_int_tuple_value(index):
        index = make_int_tuple(index)
    return fly.idx2crd(index, layout)


@dsl_loc_tracing
def get_flat_coord(
    index: IntTuple,
    layout: Layout,
) -> IntTuple:
    """Like ``idx2crd``, but each top-level mode's coordinate is linearized, giving one integer per mode of ``layout``.

    A nested mode's coordinate becomes its column-major index within that mode,
    so the result is a flat tuple of length ``rank(layout)``.

    Examples:
        get_flat_coord(9, make_layout((4, 8), (1, 4)))            -> (1, 2)
        get_flat_coord(3, make_layout(((2, 2), 4), ((1, 2), 4)))  -> (3, 0)    # idx2crd gives ((1, 1), 0)

    :prefer: ``fx.Layout.get_flat_coord``; the member form of the same operation
    """
    if not _is_int_tuple_value(index):
        index = make_int_tuple(index)
    return fly.get_flat_coord(index, layout)


@dsl_loc_tracing
def get_1d_coord(
    index: IntTuple,
    layout: Layout,
) -> IntTuple:
    """Like ``idx2crd``, but the whole coordinate is linearized column-major into one integer in ``[0, size(layout))``.

    Examples:
        get_1d_coord(9, make_layout((4, 8), (1, 4)))   -> 9
        get_1d_coord(5, make_layout((4, 8), (8, 1)))   -> 20

    :prefer: ``fx.Layout.get_1d_coord``; the member form of the same operation
    """
    if not _is_int_tuple_value(index):
        index = make_int_tuple(index)
    return fly.get_1d_coord(index, layout)


@dsl_loc_tracing
@coerce_int_tuple_args("pattern")
def coalesce(
    layout: LayoutT,
    pattern: IntTuple | None = None,
) -> LayoutT:
    """Merge ``layout``'s modes into the fewest with the same mapping; with the profile ``pattern``, within each of its modes.

    Examples:
        coalesce(make_layout((4, 8, 2), (1, 4, 32)))                -> 64:1
        coalesce(make_layout(((2, 2), 8), ((1, 2), 4)), (1, 1))     -> (4,8):(1,4)
    """
    return fly.coalesce(layout, pattern=pattern)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def composition(
    layout: LayoutT,
    tiler: Layout | Tile,
) -> LayoutT:
    """Compose ``layout`` with ``tiler``: the result maps ``c`` to ``layout(tiler(c))``; a ``Tile`` applies per mode.

    Example:
        composition(make_layout((32, 64), (64, 1)), make_layout((4, 8), (8, 1)))   -> (4,8):(512,64)
    """
    return fly.composition(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("codomain_size")
def complement(
    layout: Layout,
    codomain_size: IntTuple | None = None,
) -> Layout:
    """Return the layout of the offsets ``layout`` misses: ``(layout, result)`` is one-to-one and covers ``[0, codomain_size)``.

    ``codomain_size`` defaults to ``cosize(layout)``.

    Example:
        complement(make_layout((4, 2), (1, 16)), 64)   -> (4,2):(4,32)
    """
    return fly.complement(layout, codomain_size=codomain_size)


@dsl_loc_tracing
def right_inverse(layout: Layout) -> Layout:
    """Return the layout ``r`` with ``layout(r(i)) == i`` for every ``i`` in ``[0, size(r))``, as large as possible.

    Example:
        right_inverse(make_layout(((4, 16), 8), ((128, 1), 16)))   -> (128,4):(4,1)
    """
    return fly.right_inverse(layout)


@dsl_loc_tracing
def left_inverse(layout: Layout) -> Layout:
    """Return the layout ``r`` with ``r(layout(i)) == i`` for every ``i`` in ``[0, size(layout))``.

    Example:
        left_inverse(make_layout((4, 8), (8, 1)))   -> (8,4):(4,1)
    """
    return fly.left_inverse(layout)


@dsl_loc_tracing
def logical_divide(
    layout: LayoutT,
    divisor: Layout | Tile,
) -> LayoutT:
    """Split ``layout`` by ``divisor`` into ``(tile, rest)`` per mode: ``(M, N) / (TM, TN)`` is ``((TM, M/TM), (TN, N/TN))``.

    The rest rounds up when a mode does not divide evenly. A ``Layout``
    divisor divides the whole layout as one mode: ``32:1 / 8:1`` gives
    ``(8, 4):(1, 8)``.
    """
    if not isinstance(divisor, ir.Value):
        divisor = make_tile(*divisor)
    return fly.logical_divide(layout, divisor)


@dsl_loc_tracing
def zipped_divide(
    layout: LayoutT,
    divisor: Layout | Tile,
) -> LayoutT:
    """Divide ``layout`` by ``divisor`` into ``((tiles), (rests))``: ``(M, N) / (TM, TN)`` is ``((TM, TN), (M/TM, N/TN))``.

    Index the result with ``[None, (bm, bn)]`` to take one tile.
    """
    if not isinstance(divisor, ir.Value):
        divisor = make_tile(*divisor)
    return fly.zipped_divide(layout, divisor)


@dsl_loc_tracing
def tiled_divide(
    layout: LayoutT,
    divisor: Layout | Tile,
) -> LayoutT:
    """Divide ``layout`` by ``divisor`` into ``((tiles), rests...)``: ``(M, N) / (TM, TN)`` is ``((TM, TN), M/TM, N/TN)``."""
    if not isinstance(divisor, ir.Value):
        divisor = make_tile(*divisor)
    return fly.tiled_divide(layout, divisor)


@dsl_loc_tracing
def flat_divide(
    layout: LayoutT,
    divisor: Layout | Tile,
) -> LayoutT:
    """Divide ``layout`` by ``divisor`` into ``(tiles..., rests...)``: ``(M, N) / (TM, TN)`` is ``(TM, TN, M/TM, N/TN)``."""
    if not isinstance(divisor, ir.Value):
        divisor = make_tile(*divisor)
    return fly.flat_divide(layout, divisor)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def logical_product(
    layout: Layout | ComposedLayout,
    tiler: Layout,
) -> Layout | ComposedLayout:
    """Repeat ``layout`` per element of ``tiler`` as ``(layout, tiler')``, the copies in offsets that ``layout`` leaves free.

    ``tiler'`` is ``tiler`` composed with the complement of ``layout``.

    Example:
        logical_product(make_layout((2, 2), (1, 2)), make_layout((4, 8), (1, 4)))   -> ((2,2),(4,8)):((1,2),(4,16))
    """
    return fly.logical_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def zipped_product(
    layout: Layout | ComposedLayout,
    tiler: Layout,
) -> Layout | ComposedLayout:
    """Repeat ``layout`` per element of ``tiler`` as ``(layout, tiler')``; the same result as ``logical_product``."""
    return fly.zipped_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def tiled_product(
    layout: Layout | ComposedLayout,
    tiler: Layout,
) -> Layout | ComposedLayout:
    """Repeat ``layout`` per element of ``tiler`` like ``logical_product``, as ``(layout, tiler' modes...)``."""
    return fly.tiled_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def flat_product(
    layout: Layout | ComposedLayout,
    tiler: Layout,
) -> Layout | ComposedLayout:
    """Repeat ``layout`` per element of ``tiler`` like ``logical_product``, as ``(layout modes..., tiler' modes...)``."""
    return fly.flat_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def blocked_product(
    layout: Layout | ComposedLayout,
    tiler: Layout,
) -> Layout | ComposedLayout:
    """Repeat the block ``layout`` by ``tiler`` mode by mode: mode ``i`` becomes ``(layout_i, tiler_i)``, blocks contiguous.

    Example:
        blocked_product(make_layout((2, 2), (1, 2)), make_layout((4, 8), (1, 4)))   -> ((2,4),(2,8)):((1,4),(2,16))
    """
    return fly.blocked_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def raked_product(
    layout: Layout | ComposedLayout,
    tiler: Layout,
) -> Layout | ComposedLayout:
    """Interleave copies of ``layout`` by ``tiler`` mode by mode: mode ``i`` becomes ``(tiler_i, layout_i)``.

    Walking a mode visits one element of every copy before the next element
    of ``layout``.

    Example:
        raked_product(make_layout((2, 2), (1, 2)), make_layout((4, 8), (1, 4)))   -> ((4,2),(8,2)):((4,1),(16,2))
    """
    return fly.raked_product(layout, tiler)


@dsl_loc_tracing
def recast_layout(
    layout: Layout | ComposedLayout,
    old_type_bits: int | type[Numeric] | SparseElem | ir.Type,
    new_type_bits: int | type[Numeric] | SparseElem | ir.Type,
) -> Layout | ComposedLayout:
    """Re-express ``layout`` in elements of ``new_type_bits`` instead of ``old_type_bits`` over the same bytes.

    A width is a bit count, a scalar type (``fx.Float16`` is 16 bits), or a ``SparseElem``
    (whose effective bit width is ``raw_type.width / sparsity``). Halving the width doubles the
    unit-stride mode: ``recast_layout((4, 8):(1, 4), 32, 16)`` is ``(8, 8):(1, 8)``.
    """
    from .numeric import Numeric
    from .typing import SparseElem

    def _to_bits_and_sparsity(v) -> tuple[int, int]:
        if isinstance(v, int) and not isinstance(v, bool):
            return v, 1
        if isinstance(v, SparseElem):
            return v.raw_width, v.sparsity
        if isinstance(v, type) and issubclass(v, Numeric):
            return v.width, 1
        if isinstance(v, fly.SparseElemType):
            return int(v.raw_width), int(v.sparsity)
        if isinstance(v, ir.Type):
            if hasattr(v, "width"):
                return int(v.width), 1
            raise TypeError(f"recast_layout only supports int/type-with-width, got type {v}")
        raise TypeError(f"recast_layout takes a bit count, scalar type, or SparseElem, got {type(v)}")

    old_bits, old_sparsity = _to_bits_and_sparsity(old_type_bits)
    new_bits, new_sparsity = _to_bits_and_sparsity(new_type_bits)
    if old_sparsity == 1 and new_sparsity == 1:
        return fly.recast_layout(new_type_bits=new_bits, old_type_bits=old_bits, src=layout)
    return fly.recast_layout(
        new_type_bits=new_bits,
        old_type_bits=old_bits,
        src=layout,
        new_sparsity=new_sparsity,
        old_sparsity=old_sparsity,
    )


@dsl_loc_tracing
@coerce_int_tuple_args("trg_shape", "ord_shape")
def tile_to_shape(
    block: Layout | ComposedLayout,
    trg_shape: IntTuple,
    ord_shape: IntTuple,
) -> Layout | ComposedLayout:
    """Repeat ``block`` to fill ``trg_shape``, ordering the repeats like ``make_ordered_layout(..., ord_shape)``.

    Each mode becomes ``(block mode, repeats)``.

    Example:
        tile_to_shape(make_layout((2, 2), (1, 2)), (4, 8), (1, 0))   -> ((2,2),(2,4)):((1,16),(2,4))
    """
    return fly.tile_to_shape(block, trg_shape, ord_shape)


# ===----------------------------------------------------------------------=== #
# Atom and Tiled Mma/Copy ops
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def make_mma_atom(mma_op_type: ir.Type) -> MmaAtom:
    """Create an MMA atom from the MMA op ``mma_op_type``, such as ``UniversalFMA(Float32)``."""
    mma_atom_ty = MmaAtomType.get(mma_op=mma_op_type)
    return fly.make_mma_atom(mma_atom_ty)


@dsl_loc_tracing
def make_copy_atom(
    copy_op_type: ir.Type,
    elem_type: type[Numeric] | SparseElem | ir.Type | int,
) -> CopyAtom:
    """Create a copy atom from ``copy_op_type`` for ``elem_type`` (DSL type, ``SparseElem``, ``ir.Type`` or bit width)."""
    from .numeric import NumericMeta
    from .typing import SparseElem

    sparsity = 1
    if isinstance(elem_type, SparseElem):
        val_bits = elem_type.raw_width
        sparsity = elem_type.sparsity
    elif isinstance(elem_type, fly.SparseElemType):
        val_bits = int(elem_type.raw_width)
        sparsity = int(elem_type.sparsity)
    elif isinstance(elem_type, NumericMeta):
        val_bits = elem_type.width
    elif isinstance(elem_type, ir.Type):
        if hasattr(elem_type, "width"):
            val_bits = int(elem_type.width)
        else:
            raise TypeError(f"make_copy_atom: elem_type must have a width, got {elem_type}")
    elif isinstance(elem_type, int) and not isinstance(elem_type, bool):
        val_bits = elem_type
    else:
        raise TypeError(
            f"make_copy_atom: elem_type must be NumericType, SparseElem, ir.Type, or int, got {type(elem_type)}"
        )
    copy_atom_ty = CopyAtomType.get(copy_op=copy_op_type, val_bits=val_bits, sparsity=sparsity)
    if sparsity == 1:
        return fly.make_copy_atom(copy_atom_ty, [], val_bits=val_bits)
    return fly.make_copy_atom(copy_atom_ty, [], val_bits=val_bits, sparsity=sparsity)


@dsl_loc_tracing
def atom_set_value(
    atom: CopyAtom | MmaAtom | TiledCopy | TiledMma,
    field: str,
    value: Numeric | IntTuple,
) -> CopyAtom | MmaAtom | TiledCopy | TiledMma:
    """Return ``atom`` with its state field ``field`` set to ``value``; ``atom`` itself is unchanged.

    The fields depend on the atom's op. ``atom.set_value(field, value)`` and
    ``atom.set_value({field: value, ...})`` do the same.

    :prefer: ``fx.CopyAtom.set_value``, ``fx.TiledCopy.set_value``, ``fx.TiledMma.set_value``;
        the member form of the same operation
    """
    from .typing import as_ir_value

    if isinstance(field, IntEnum):
        field = str(field)
    return fly.atom_set_value(atom, field, as_ir_value(value))


@dsl_loc_tracing
def copy_atom_call(
    copy_atom: CopyAtom,
    src: Tensor,
    dst: Tensor,
    *,
    pred: Tensor | None = None,
) -> fly.CopyAtomCall:
    """Run ``copy_atom`` once, copying ``src`` to ``dst`` (one atom's values each); a ``Boolean`` tensor ``pred`` masks it.

    :prefer: ``fx.copy``; ``fx.copy`` also covers a single atom call
    """
    return fly.copy_atom_call(copy_atom, src, dst, pred=pred)


@dsl_loc_tracing
def mma_atom_call(
    mma_atom: MmaAtom,
    d: Tensor,
    a: Tensor | Sequence[Tensor],
    b: Tensor | Sequence[Tensor],
    c: Tensor,
    **kwargs: Numeric | IntTuple,
) -> fly.MmaAtomCall:
    """Run ``mma_atom`` once, ``d = a * b + c`` on one atom's fragments; keyword arguments set atom state for this call.

    Apply one MMA atom to a Tensor or list/tuple of Tensors, with optional atom state.

    :prefer: ``fx.gemm``; ``fx.gemm`` also covers a single atom call
    """
    return fly.mma_atom_call(
        mma_atom if not kwargs else mma_atom.set_value(kwargs),
        d,
        a if isinstance(a, (list, tuple)) else [a],
        b if isinstance(b, (list, tuple)) else [b],
        c,
    )


@dsl_loc_tracing
def make_tiled_copy(
    copy_atom: CopyAtom,
    layout_thr_val: Layout,
    tile_mn: Tile,
) -> TiledCopy:
    """Tile ``copy_atom`` over threads: ``layout_thr_val`` maps (thread, value) to positions in the ``tile_mn`` tile moved.

    ``make_tiled_copy_tv(atom, thr_layout, val_layout)`` builds both from a
    thread layout and a per-thread value layout.
    """
    if not isinstance(tile_mn, ir.Value):
        tile_mn = make_tile(*tile_mn)
    return fly.make_tiled_copy(copy_atom, layout_thr_val, tile_mn)


@dsl_loc_tracing
def make_tiled_mma(
    mma_atom: MmaAtom,
    atom_layout: Layout,
    permutation: Tile | None = None,
) -> TiledMma:
    """Tile ``mma_atom`` over the (M, N, K) layout of atoms ``atom_layout``; ``permutation`` is an optional (M, N, K) tiler.

    ``atom_layout`` gives how many atoms (each run by its own threads) cover
    each of M, N and K, e.g. ``make_layout((2, 2, 1), (1, 2, 0))``.
    """
    if permutation is not None and not isinstance(permutation, ir.Value):
        permutation = make_tile(*permutation)
    return fly.make_tiled_mma(mma_atom, atom_layout, permutation=permutation)


@dsl_loc_tracing
@coerce_int_tuple_args("thr_int_tuple")
def tiled_copy_partition_src(
    tiled_copy: TiledCopy,
    src: Tensor,
    thr_int_tuple: IntTuple,
) -> Tensor:
    """Return the part of ``src`` that thread ``thr_int_tuple`` copies from, shaped ``(atom values, rest...)``.

    ``tiled_copy.get_slice(thr).partition_S(src)`` does the same.

    :prefer: ``fx.ThrCopy.partition_S``; ``tiled_copy.get_slice(thr).partition_S(src)`` is the same
    """
    return fly.tiled_copy_partition_src(tiled_copy, src, thr_int_tuple)


@dsl_loc_tracing
@coerce_int_tuple_args("thr_int_tuple")
def tiled_copy_partition_dst(
    tiled_copy: TiledCopy,
    dst: Tensor,
    thr_int_tuple: IntTuple,
) -> Tensor:
    """Return the part of ``dst`` that thread ``thr_int_tuple`` copies to, shaped ``(atom values, rest...)``.

    ``tiled_copy.get_slice(thr).partition_D(dst)`` does the same.

    :prefer: ``fx.ThrCopy.partition_D``; ``tiled_copy.get_slice(thr).partition_D(dst)`` is the same
    """
    return fly.tiled_copy_partition_dst(tiled_copy, dst, thr_int_tuple)


@dsl_loc_tracing
def tiled_copy_retile(
    tiled_copy: TiledCopy,
    t: Tensor,
) -> Tensor:
    """Return the thread-local tensor ``t`` (e.g. an MMA fragment) viewed in ``tiled_copy``'s per-thread value layout.

    The result can be a source or destination of ``copy`` with ``tiled_copy``;
    ``tiled_copy.get_slice(thr).retile(t)`` does the same.

    :prefer: ``fx.ThrCopy.retile``; the member of a thread slice does the same retile
    """
    return fly.tiled_copy_retile(tiled_copy, t)


@dsl_loc_tracing
@coerce_int_tuple_args("coord")
def tiled_mma_partition(
    operand_id: MmaOperand,
    tiled_mma: TiledMma,
    t: Tensor,
    coord: IntTuple,
) -> Tensor:
    """Return the part of the ``operand_id`` tile ``t`` that thread ``coord`` holds under ``tiled_mma``.

    ``tiled_mma.get_slice(thr).partition_A(a)`` (and ``_B``, ``_C``) do the same.

    :prefer: ``fx.ThrMma.partition_A``, ``fx.ThrMma.partition_B``, ``fx.ThrMma.partition_C``;
        the members of ``tiled_mma.get_slice(thr)`` name the operand
    """
    return fly.tiled_mma_partition(operand_id, tiled_mma, t, coord)


@dsl_loc_tracing
@coerce_int_tuple_args("shape")
def tiled_mma_partition_shape(
    operand_id: MmaOperand,
    tiled_mma: TiledMma,
    shape: IntTuple,
) -> IntTuple:
    """Return the shape of one thread's part of an ``operand_id`` tile of ``shape`` under ``tiled_mma``."""
    return fly.tiled_mma_partition_shape(operand_id, tiled_mma, shape)


@dsl_loc_tracing
def mma_make_fragment(
    operand_id: MmaOperand,
    tiled_mma: TiledMma,
    input: Tensor,
    *,
    stages: int | None = None,
) -> Tensor:
    """Allocate the register fragment one thread holds of the ``operand_id`` tile ``input``; ``stages`` adds a mode of buffers.

    ``tiled_mma.make_fragment_A(a)`` (and ``_B``, ``_C``) do the same.

    :prefer: ``fx.TiledMma.make_fragment_A``, ``fx.TiledMma.make_fragment_B``, ``fx.TiledMma.make_fragment_C``;
        the members name the operand instead of passing it
    """
    return fly.mma_make_fragment(operand_id, tiled_mma, input, stages=stages)


@dsl_loc_tracing
def copy(
    copy_atom: CopyAtom | TiledCopy,
    src: Tensor,
    dst: Tensor,
    *,
    pred: Tensor | None = None,
    **kwargs: Numeric | IntTuple,
) -> fly.CopyOp:
    """Copy ``src`` to ``dst``, one ``copy_atom`` call per atom-sized slice, unrolled; keyword arguments set atom state.

    ``src`` and ``dst`` are partitioned tensors of shape ``(atom values,
    rest...)``; ``pred``, a ``Boolean`` tensor, masks each atom call. Keyword
    arguments set atom state for this call only (``atom.set_value``).
    """
    return fly.copy(copy_atom.set_value(kwargs) if kwargs else copy_atom, src, dst, pred=pred)


@dsl_loc_tracing
def gemm(
    mma_atom: MmaAtom | TiledMma,
    d: Tensor,
    a: Tensor | Sequence[Tensor],
    b: Tensor | Sequence[Tensor],
    c: Tensor,
    *,
    traversal_order: GemmTraversalOrder | None = None,
    traversal_layout: Layout | None = None,
    atom_callback: Callable[[MmaAtom, tuple[int, int, int]], MmaAtom] | None = None,
    **kwargs: Numeric | IntTuple,
) -> fly.GemmOp | None:
    """Compute ``d = a * b + c`` on register fragments, one ``mma_atom`` call per (m, n, k) tile; keywords set atom state.

    Multiply register tiles, fully unrolling their static M/N/K dimensions.
    ``traversal_order`` (``GemmTraversalOrder``) or ``traversal_layout`` sets
    the order of the tile calls. Keyword arguments set atom state.

    ``a`` and ``b`` accept a Tensor or a nonempty list/tuple of Tensors whose first value is the
    primary tensor. Auxiliary Tensors are sliced at the same tile coordinate.
    For scaled MMA, use ``gemm(mma, d, [a, scale_a], [b, scale_b], c)``. Scale
    fragments have shape ``(1, M[, K])`` for A and ``(1, N[, K])`` for B.

    With ``atom_callback``, Python expands the GEMM and calls ``atom_callback(atom, (m, n, k))`` for
    each atom call. It receives the original MMA atom (including updated state) and static integer
    tile coordinates, and must return the MmaAtom for that call.
    """
    from .typing import MmaAtom, TiledMma
    from .utils.expand_ops import _gemm_tile_coords

    if traversal_order is not None and traversal_layout is not None:
        raise ValueError("Only one of 'traversal_order' or 'traversal_layout' can be specified, not both")
    mma_atom = mma_atom if not kwargs else mma_atom.set_value(kwargs)
    a = a if isinstance(a, (list, tuple)) else [a]
    b = b if isinstance(b, (list, tuple)) else [b]
    ranks = tuple(rank(tensor.shape) for tensor in (d, a[0], b[0], c))

    if ranks not in ((1, 1, 1, 1), (3, 2, 2, 3), (3, 3, 3, 3)):
        raise ValueError("GEMM requires rank-1 fragments or rank-2/3 A/B with rank-3 C/D")

    if ranks[0] == 3:

        def extent(tensor, mode):
            return size(tensor.shape[mode]).get_static_leaf_int

        m, n = extent(d, 1), extent(d, 2)
        if (m, n) != (extent(a[0], 1), extent(b[0], 1)) or (m, n) != (extent(c, 1), extent(c, 2)):
            raise ValueError("GEMM M/N tile dimensions must match")
        bounds = (m, n)
        if ranks[1] == 3:
            k = extent(a[0], 2)
            if k != extent(b[0], 2):
                raise ValueError("GEMM K tile dimensions must match")
            bounds += (k,)

    if atom_callback is None:
        return fly.gemm(mma_atom, d, a, b, c, traversal_order=traversal_order, traversal_layout=traversal_layout)

    atom = fly.get_mma_atom(mma_atom) if isinstance(mma_atom, TiledMma) else mma_atom

    def emit(d_tile, a_tiles, b_tiles, c_tile, mnk):
        tmp_atom = atom_callback(atom, mnk)
        if not isinstance(tmp_atom, MmaAtom):
            raise TypeError("atom_callback must return an MmaAtom")
        fly.mma_atom_call(tmp_atom, d_tile, a_tiles, b_tiles, c_tile)

    if ranks[0] == 1:
        emit(d, a, b, c, (0, 0, 0))
        return

    def slice_group(group, coord):
        return [slice(value, coord) for value in group]

    visited = set()
    for coord in _gemm_tile_coords(bounds, traversal_order, traversal_layout):
        mt, nt = coord[:2]
        kt = coord[2] if len(coord) == 3 else 0
        a_coord = (None, mt) + coord[2:]
        b_coord = (None, nt) + coord[2:]
        c_coord = (None, mt, nt)
        c_source = d if (mt, nt) in visited else c
        visited.add((mt, nt))
        emit(
            slice(d, c_coord), slice_group(a, a_coord), slice_group(b, b_coord), slice(c_source, c_coord), (mt, nt, kt)
        )


# ===----------------------------------------------------------------------=== #
# MemRef and Ptr operations
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def make_ptr(
    result_type: PointerType,
    args: list[ir.Value],
    *,
    dict_attrs: ir.DictAttr | None = None,
) -> Pointer:
    """Create a pointer of type ``result_type`` from the raw operands ``args`` that its address space takes.

    Low-level: which operands an address space takes is defined by the
    target. ``dict_attrs`` attaches extra op attributes, such as an allocation size.

    :meta private:
    """
    result = fly.make_ptr(result_type, args)
    if dict_attrs is not None:
        result.owner.attributes["dictAttrs"] = dict_attrs
    return result


@dsl_loc_tracing
def get_dyn_shared(dtype: type[Numeric] | SparseElem | None = None) -> Pointer:
    """Return a pointer to the start of the kernel's dynamic shared memory, to ``dtype`` elements (default bytes).

    ``SharedAllocator(static=False)`` hands out offsets into this same block.

    Examples:
        smem_base = get_dyn_shared()
        sA = make_view(recast_iter(fx.Float32, smem_base), sA_layout)
    """
    raw_ptr = fly.get_dyn_shared()
    if dtype is None:
        return raw_ptr
    return recast_iter(dtype, raw_ptr)


@dsl_loc_tracing
def inttoptr(
    result_type: PointerType,
    src: Int32 | Int64,
) -> Pointer:
    """Interpret the integer address ``src`` as a pointer of type ``result_type``; not for the register address space.

    Requirement: ptr.address_space != Register
    """
    from .typing import as_ir_value, is_generic_address_space

    if is_generic_address_space(result_type.address_space, AddressSpace.Register):
        raise ValueError("inttoptr is not supported for register address space")
    return fly.inttoptr(result_type, as_ir_value(src))


@dsl_loc_tracing
@dsl_wrap_result
def ptrtoint(ptr: Pointer) -> Int32 | Int64:
    """Return the integer address of ``ptr``, as wide as pointers of its address space; not for the register space.

    Requirement: ptr.address_space != Register

    Examples:
        addr = ptrtoint(global_ptr)
    """
    from .typing import is_generic_address_space

    if is_generic_address_space(ptr.address_space, AddressSpace.Register):
        raise ValueError("ptrtoint is not supported for register address space")
    return fly.ptrtoint(ptr)


@dsl_loc_tracing
def to_llvm_ptr(ptr: Pointer) -> ir.Value:
    """Return ``ptr`` as a raw ``!llvm.ptr`` value, for passing to LLVM-level ops.

    The active compile backend maps the pointer's semantic address space to the
    explicit LLVM address-space number. ``pointer.llvm_ptr`` does the same.
    """
    from ..compiler.backends import resolve_llvm_address_space

    llvm_address_space = resolve_llvm_address_space(ptr.address_space)
    return fly.to_llvm_ptr(ptr, llvm_address_space)


@dsl_loc_tracing
@coerce_int_tuple_args("ptr", permissive=True)
def add_offset(
    ptr: Pointer | IntTuple,
    offset: IntTuple,
) -> Pointer | IntTuple:
    """Return ``ptr`` advanced by ``offset`` elements (not bytes); an ``IntTuple`` iterator is added to element-wise.

    Examples:
        ptr2 = add_offset(ptr, 16)            # move forward 16 elements
        ptr2 = add_offset(ptr, tile_id * BM)  # runtime offset

    :prefer: Pointer arithmetic op, ptr + offset
    """
    if not _is_int_tuple_value(offset):
        offset = make_int_tuple(offset)
    return fly.add_offset(ptr, offset)


@dsl_loc_tracing
def apply_swizzle(
    ptr: Pointer,
    swizzle: Swizzle,
) -> Pointer:
    """Return ``ptr`` with ``swizzle`` in its type, so every address computed from it is swizzled."""
    return fly.apply_swizzle(ptr, swizzle)


@dsl_loc_tracing
def ptr_load(
    ptr: Pointer,
    result_type: type[Numeric] | type[Vector] | None = None,
) -> Numeric | Vector:
    """Load one value of ``result_type`` (a scalar or vector type; default the element type) from ``ptr``.

    Examples:
        v = ptr_load(ptr)

    :prefer: ``fx.Pointer.load``; the member form of the same operation
    """
    from .typing import SparseElem, as_dsl_value

    if result_type is None:
        result_type = ptr.element_type
        if isinstance(result_type, SparseElem):
            raise TypeError(
                "ptr_load on a sparse pointer requires an explicit result_type or recast_iter to the raw element type"
            )
    ir_result_type = result_type if isinstance(result_type, ir.Type) else result_type.ir_type
    return as_dsl_value(fly.ptr_load(ir_result_type, ptr), result_type)


@dsl_loc_tracing
def ptr_store(
    value: Numeric | Vector,
    ptr: Pointer,
) -> fly.PtrStoreOp:
    """Store ``value`` at ``ptr``; a Python number is converted to the pointer's element type first.

    Types must match the pointer's element type.

    Examples:
        ptr_store(val, ptr)

    :prefer: ``fx.Pointer.store``; the member form of the same operation
    """
    from .numeric import Numeric
    from .typing import SparseElem

    if isinstance(value, Numeric):
        value = value.ir_value()
    elif not isinstance(value, ir.Value):
        elem_ty = ptr.element_type
        if isinstance(elem_ty, SparseElem):
            raise TypeError(
                "ptr_store on a sparse pointer requires a vector value or recast_iter to the raw element type"
            )
        value = elem_ty(value).ir_value()
    if isinstance(ptr.element_type, SparseElem) and not isinstance(value.type, ir.VectorType):
        raise TypeError("ptr_store on a sparse pointer requires a vector value or recast_iter to the raw element type")
    return fly.ptr_store(value, ptr)


@dsl_loc_tracing
def recast_iter(
    result_type: type[Numeric] | SparseElem | PointerType | ir.Type,
    src: Pointer,
) -> Pointer:
    """Return the pointer ``src`` reinterpreted as pointing to ``result_type`` at the same address, like ``reinterpret_cast``.

    A DSL scalar type, ``SparseElem``, or scalar ``ir.Type`` keeps ``src``'s address space, alignment, and swizzle.

    Examples:
        smem_f32 = recast_iter(fx.Float32, get_dyn_shared())
    """
    from .numeric import Numeric
    from .typing import SparseElem

    swizzle = src.type.swizzle

    def _target_align(elem_ir_ty: ir.Type) -> int | None:
        raw_ty = elem_ir_ty.raw_elem_type if isinstance(elem_ir_ty, fly.SparseElemType) else elem_ir_ty
        elem_bytes = (int(raw_ty.width) + 7) // 8 if hasattr(raw_ty, "width") else 1
        if src.memspace == AddressSpace.Register and src.alignment % elem_bytes != 0:
            return None
        return src.alignment

    if isinstance(result_type, SparseElem):
        elem_ir = result_type.ir_type
        result_type = PointerType.get(elem_ir, src.memspace, _target_align(elem_ir), swizzle)
    elif isinstance(result_type, ir.Type) and not isinstance(result_type, PointerType):
        result_type = PointerType.get(result_type, src.memspace, _target_align(result_type), swizzle)
    elif isinstance(result_type, type):
        if issubclass(result_type, Numeric):
            result_type = result_type.ir_type
        else:
            raise TypeError(
                f"result_type must be a Numeric subclass, SparseElem, or fly Pointer, got unsupported class {result_type!r}"
            )
        result_type = PointerType.get(result_type, src.memspace, _target_align(result_type), swizzle)
    return fly.recast_iter(result_type, src)


@dsl_loc_tracing
def memref_alloca(memref_type, layout):
    """Allocate a tensor of the register memref type ``memref_type`` with ``layout``.

    :prefer: ``fx.make_rmem_tensor``; ``make_rmem_tensor`` wraps it and returns a ``Tensor``
    """
    return fly.memref_alloca(memref_type, layout)


@dsl_loc_tracing
def memref_load_vec(memref: Tensor, dtype: type[Numeric] | None = None) -> Vector:
    """Load all elements of the tensor ``memref`` into a ``Vector``, in the column-major order of its shape.

    :prefer: ``fx.Tensor.load``; the member form of the same operation
    """
    from .numeric import Numeric
    from .typing import SparseElem, Vector

    if dtype is not None and (not isinstance(dtype, type) or not issubclass(dtype, Numeric)):
        raise TypeError(f"memref_load_vec dtype must be a Numeric subclass or None, got {dtype!r}")

    # A CoordTensor has no element type, so let Vector infer the dtype from the IR result type.
    raw_vec = fly.memref_load_vec(memref)
    if isinstance(memref.type, CoordTensorType):
        resolved_dtype = dtype
        shape = memref.shape.unpack()
    elif isinstance(memref.dtype, SparseElem):
        resolved_dtype = dtype if dtype is not None else memref.dtype.raw_type
        shape = tuple(ir.VectorType(raw_vec.type).shape)
    else:
        resolved_dtype = dtype if dtype is not None else memref.dtype
        shape = memref.shape.unpack()
    return Vector(raw_vec, shape, resolved_dtype)


@dsl_loc_tracing
def memref_store_vec(
    vector: Vector,
    memref: Tensor,
) -> fly.MemRefStoreVecOp:
    """Store ``vector`` in ``memref`` in column-major order.

    Elements are converted to ``memref.dtype`` unless the destination type is ``Boolean``.

    :prefer: ``fx.Tensor.store``; the member form of the same operation
    """
    from .numeric import Boolean
    from .typing import SparseElem, Vector

    if isinstance(vector, Vector):
        dtype = memref.dtype
        if isinstance(dtype, SparseElem):
            dtype = dtype.raw_type
        # Skip implicit casts to Boolean until scalar and vector accesses agree on the storage layout.
        # An i1 vector store can pack bits even when scalar accesses expect one byte per element.
        if dtype is not Boolean:
            vector = vector.to(dtype)
    return fly.memref_store_vec(vector, memref)


@dsl_loc_tracing
@dsl_wrap_result
def memref_load(
    memref: Tensor,
    indices: IntTuple,
) -> Numeric | IntTuple:
    """Load the element of ``memref`` at the coordinate ``indices``; a coordinate tensor gives an ``IntTuple`` coordinate.

    :prefer: ``fx.Tensor.__getitem__``; ``tensor[coord]`` is the same load
    """
    from .typing import SparseElem

    if not isinstance(memref.type, CoordTensorType) and isinstance(memref.dtype, SparseElem):
        raise TypeError(
            "memref_load does not support scalar loads on sparse tensors; use load() for a vector or recast_iter"
        )
    if isinstance(indices, ir.Value):
        if not _is_int_tuple_value(indices):
            indices = make_int_tuple(indices)
        return fly.memref_load(memref, indices)

    indices = make_int_tuple(indices)
    _check_profile(is_profile_weakly_congruent, indices, memref)
    return fly.memref_load(memref, indices)


@dsl_loc_tracing
def memref_store(
    value: Numeric,
    memref: Tensor,
    indices: IntTuple,
) -> fly.MemRefStoreOp:
    """Convert ``value`` to the element type of ``memref`` and store it at ``indices``.

    :prefer: ``fx.Tensor.__setitem__``; ``tensor[coord] = value`` is the same store
    """
    from .typing import SparseElem

    if isinstance(memref.dtype, SparseElem):
        raise TypeError(
            "memref_store does not support scalar stores on sparse tensors; use store() with a vector or recast_iter"
        )
    value = memref.dtype(value).ir_value()
    if isinstance(indices, ir.Value):
        if not _is_int_tuple_value(indices):
            indices = make_int_tuple(indices)
        return fly.memref_store(value, memref, indices)
    indices = make_int_tuple(indices)
    _check_profile(is_profile_weakly_congruent, indices, memref)
    return fly.memref_store(value, memref, indices)


# ===----------------------------------------------------------------------=== #
# Fast division
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def make_fast_divmod(divisor):
    """Precompute the fast division by ``divisor``, an Int32 or Int64 in [1, 2^(width-1)).

    This is the only place the magic numbers are computed: on the host in a
    ``@flyc.jit`` function, which passes the result to the kernels it launches,
    or on the GPU in a kernel. ``FastDivmodDivisor`` wraps the result.

    :prefer: ``fx.FastDivmodDivisor``; ``FastDivmodDivisor(n)`` calls it and keeps the divisor
    """
    from .typing import as_ir_value

    return fly.make_fast_divmod(as_ir_value(divisor))


@dsl_loc_tracing
@dsl_wrap_result
def fast_divmod(
    dividend: Int32 | Int64,
    divisor: FastDivmodDivisor,
) -> tuple[Int32, Int32] | tuple[Int64, Int64]:
    """Return ``(dividend // divisor, dividend % divisor)``, dividing by the precomputed ``FastDivmodDivisor``.

    ``dividend`` is as wide as the divisor and in [0, 2^(width-1)).
    ``divmod(dividend, divisor)``, ``//`` and ``%`` on a ``FastDivmodDivisor``
    do the same and convert a narrower dividend first.
    """
    from .typing import as_ir_value

    quotient, remainder = fly.fast_divmod(as_ir_value(dividend), divisor)
    return quotient, remainder


@dsl_loc_tracing
@dsl_wrap_result
def fast_divmod_get_divisor(divisor: FastDivmodDivisor) -> Int32 | Int64:
    """Return the integer divisor that the ``FastDivmodDivisor`` ``divisor`` was made from, as wide as it."""
    return fly.fast_divmod_get_divisor(divisor)


# ===----------------------------------------------------------------------=== #
# Utility ops
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def printf(
    *args: str | Numeric | Vector | IntTuple | Layout | ComposedLayout | Tensor,
    format_str: str = "",
) -> fly.PrintOp:
    """Print from every thread that runs it, filling each ``{}`` of the leading format string with the next of ``args``.

    The format string is the first argument when it is a ``str``, else
    ``format_str``. Python values (and type names) are written into it while
    tracing; DSL values are printed at run time.

    Example:
        fx.printf("tid={} x={}", fx.thread_idx.x, x)
    """

    def _convert_printf_value(val):
        if isinstance(val, ir.Value):
            return (False, val)
        elif isinstance(val, type):
            return (True, val.__name__)
        elif isinstance(val, str):
            return (True, val)
        elif isinstance(val, bool):
            return (True, val)
        elif isinstance(val, int):
            return (True, val)
        elif isinstance(val, float):
            return (True, val)
        elif hasattr(val, "__extract_to_ir_values__"):
            ir_values = val.__extract_to_ir_values__()
            if len(ir_values) == 1:
                return (False, ir_values[0])
            raise ValueError(f"Cannot use multi-value type in printf: {type(val)}")
        elif hasattr(val, "value") and isinstance(val.value, ir.Value):
            return (False, val.value)
        else:
            raise ValueError(f"Cannot convert {type(val)} to MLIR Value for printf")

    if len(args) > 0 and isinstance(args[0], str):
        format_str = args[0]
        raw_values = list(args[1:])
    else:
        raw_values = list(args)

    converted = [_convert_printf_value(v) for v in raw_values]

    final_format = format_str
    ir_values = []
    placeholder_idx = 0
    result_parts = []
    i = 0
    while i < len(final_format):
        if i + 1 < len(final_format) and final_format[i : i + 2] == "{}":
            if placeholder_idx < len(converted):
                is_static, val = converted[placeholder_idx]
                if is_static:
                    result_parts.append(str(val))
                else:
                    result_parts.append("{}")
                    ir_values.append(val)
                placeholder_idx += 1
            else:
                result_parts.append("{}")
            i += 2
        else:
            result_parts.append(final_format[i])
            i += 1

    final_format = "".join(result_parts)
    return fly.print_(final_format, ir_values)


@dsl_loc_tracing
def assume(result_type, dst, src):
    """Work in progress; unsupported for now.

    :meta private:
    """
    return fly.assume(result_type, dst, src)


@dsl_loc_tracing
def make_tile(*args: int | Layout | None | tuple) -> Tile:
    """Build a ``Tile``, one tiler per argument: an int ``n`` (the layout ``n:1``), a ``Layout``, ``None`` or a nested tuple.

    Divides and ``make_tiled_copy`` also take the plain tuple and build the tile.
    """
    from .typing import Layout

    # Dynamic leaves of the layout modes, in the order fly.make_tile takes them.
    dyncElems = []

    def _resolve(m):
        if isinstance(m, int) or m is None:
            return m
        if isinstance(m, tuple):
            return tuple(_resolve(e) for e in m)
        if isinstance(m, Layout):
            if not m.is_static:
                dyncElems.extend(fly.GetLeavesOp(m).results)
            return m.type
        raise ValueError(f"make_tile: expected int, None, tuple, or Layout, got {type(m)}")

    resolved = [_resolve(m) for m in args]
    tile_type = TileType.get(resolved)
    if not dyncElems:
        return static(tile_type)
    return fly.make_tile(tile_type, dyncElems)


# The Fly dialect's MLIR types, re-exported unchanged: the assignment gives each one an attribute docstring, which the
# binding class cannot carry. A DSL value's type is one of these; ``fx.static(T.get(...))`` materializes a static one.

#
# Private
#


SwizzleType = fly.SwizzleType
"""MLIR type of a static ``Swizzle``; ``fx.static(SwizzleType.get(mask, base, shift))`` makes the swizzle value."""

CoordSwizzleType = fly.CoordSwizzleType
"""it support static op"""

PointerType = fly.PointerType
"""MLIR type of a ``Pointer``, made by ``PointerType.get(elem_ty, address_space=None, alignment=None)`` with alignment in bytes."""

#
# Public
#

IntTupleType = fly.IntTupleType
""":meta private:"""

BasisType = fly.BasisType
""":meta private:"""

TileType = fly.TileType
""":meta private:"""

LayoutType = fly.LayoutType
""":meta private:"""

ComposedLayoutType = fly.ComposedLayoutType
""":meta private:"""

SparseElemType = fly.SparseElemType
""":meta private:"""

MemRefType = fly.MemRefType
""":meta private:"""

CoordTensorType = fly.CoordTensorType
""":meta private:"""

CopyAtomType = fly.CopyAtomType
""":meta private:"""

MmaAtomType = fly.MmaAtomType
""":meta private:"""

TiledCopyType = fly.TiledCopyType
""":meta private:"""

TiledMmaType = fly.TiledMmaType
""":meta private:"""

CopyOpUniversalCopyType = fly.CopyOpUniversalCopyType
""":meta private:"""

CopyOpUniversalAtomicType = fly.CopyOpUniversalAtomicType
""":meta private:"""

MmaOpUniversalFMAType = fly.MmaOpUniversalFMAType
""":meta private:"""

FastDivModType = fly.FastDivModType
""":meta private:"""

has_none = fly.has_none
""":meta private:"""
