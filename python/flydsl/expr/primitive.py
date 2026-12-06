# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

import builtins
import inspect
from enum import IntEnum
from fractions import Fraction
from functools import wraps
from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from typing import Any, Callable, Iterator, ParamSpec

    _P = ParamSpec("_P")

from .._mlir import ir
from .._mlir._mlir_libs._mlirDialectsFly import _Basis
from .._mlir.dialects import arith as _arith
from .._mlir.dialects import fly
from .._mlir.dialects.fly import (
    AddressSpace,
    BasisType,
    CachePolicy,
    ComposedLayoutType,
    CoordSwizzleType,
    CoordTensorType,
    CopyAtomType,
    CopyOpUniversalAtomicType,
    CopyOpUniversalCopyType,
    FastDivModType,
    GemmTraversalOrder,
    IntTupleType,
    LayoutType,
    MemRefType,
    MmaAtomType,
    MmaOperand,
    MmaOpUniversalFMAType,
    PointerType,
    SwizzleType,
    TiledCopyType,
    TiledMmaType,
    TileType,
    #
    has_none,
)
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


UniversalCopy = lambda bit_size: CopyOpUniversalCopyType.get(bit_size)
UniversalCopy8b = lambda: CopyOpUniversalCopyType.get(8)
UniversalCopy16b = lambda: CopyOpUniversalCopyType.get(16)
UniversalCopy32b = lambda: CopyOpUniversalCopyType.get(32)
UniversalCopy64b = lambda: CopyOpUniversalCopyType.get(64)
UniversalCopy128b = lambda: CopyOpUniversalCopyType.get(128)


def UniversalAtomic(atomic_op, val_type, syncscope=SyncScope.System):
    """Create a target-neutral atomic copy atom.

    ``syncscope`` is the LLVM atomicrmw sync scope string. It defaults to
    ``SyncScope.System``, i.e. the system scope.  Use ``fx.SyncScope`` /
    ``fx.rocdl.SyncScope`` for the target-specific values.
    """
    return CopyOpUniversalAtomicType.get(int(atomic_op), val_type.ir_type, syncscope)


UniversalAtomicAdd = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Add, val_type, syncscope)
UniversalAtomicMax = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Max, val_type, syncscope)
UniversalAtomicMin = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Min, val_type, syncscope)
UniversalAtomicAnd = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.And, val_type, syncscope)
UniversalAtomicOr = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Or, val_type, syncscope)
UniversalAtomicInc = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Inc, val_type, syncscope)
UniversalAtomicDec = lambda val_type, syncscope=SyncScope.System: UniversalAtomic(AtomicOp.Dec, val_type, syncscope)

UniversalFMA = lambda ty: MmaOpUniversalFMAType.get(ty.ir_type)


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
        def wrapper(*args: "_P.args", **kwargs: "_P.kwargs") -> "Any":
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
    return x


def range_constexpr(*args):
    return builtins.range(*args)


def range(*args, unroll=-1, unroll_full=False) -> "Iterator[Any]":
    """Runtime loop over ``range([start,] stop[, step])``.

    Write it as the iterable of a ``for`` statement in a ``@flyc.kernel`` or
    ``@flyc.jit`` function.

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


def rank(int_or_tuple):
    """Number of top-level elements of a tuple / layout.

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


def depth(int_or_tuple):
    """How deeply the tuple is nested.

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
def static(result_type):
    """Materialize a value whose entire content is encoded in *result_type*.

    Used for fully known compile-time objects: static tuples, tiles, swizzles, layout, etc.
    All information lives in the type, so no runtime operands are needed.

    Examples:
        static(IntTupleType.get((4, 8)))          -> a static (4, 8) tuple
        static(SwizzleType.get(3, 3, 3))          -> a static swizzle descriptor
    """
    return fly.static(result_type)


@dsl_loc_tracing
def make_int_tuple(elems):
    """Build a (possibly nested) integer tuple from Python ints or runtime values.

    Integers become static entries; `ir.Value` operands become dynamic entries.

    Examples:
        make_int_tuple((4, 8))           -> static tuple (4, 8)
        make_int_tuple((m, 8))           -> (m, 8) where m is a runtime int
    """
    IntTupleTy, dyncElems = _infer_int_tuple_type(elems)
    return fly.make_int_tuple(IntTupleTy, dyncElems)


@dsl_loc_tracing
def make_shape(*shape):
    """Build a shape tuple describing the extent of each mode.

    Supports nested shapes for hierarchical tiling.

    Examples:
        make_shape(8, 16)          -> (8, 16)
        make_shape(9, (4, 8))      -> (9, (4, 8))  (second mode is sub-structured)
    """
    IntTupleTy, dyncElems = _infer_variadic_int_tuple_type(shape)
    return fly.make_shape(IntTupleTy, dyncElems)


@dsl_loc_tracing
def make_stride(*stride):
    """Build a stride tuple: the step (in elements) when moving along each mode.

    Nested structure must mirror the shape it will be paired with.

    Examples:
        make_stride(1, 8)                  -> column-major stride for (8, 16)
        make_stride(16, 1)                 -> row-major stride for (8, 16)
    """
    IntTupleTy, dyncElems = _infer_variadic_int_tuple_type(stride)
    return fly.make_stride(IntTupleTy, dyncElems)


@dsl_loc_tracing
def make_coord(*coord):
    """Build a coordinate used for indexing / slicing a layout.

    Use `None` in a mode to mean "all positions of that mode" (a free axis).

    Examples:
        make_coord(3, 5)           -> point coordinate (row 3, col 5)
        make_coord(None, bid)      -> (:, bid)  keep first axis free, pick second
    """
    IntTupleTy, dyncElems = _infer_variadic_int_tuple_type(coord)
    return fly.make_coord(IntTupleTy, dyncElems)


@dsl_loc_tracing
def make_layout(shape, stride):
    """Pair a *shape* with a *stride* to describe how logical coords map to memory.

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
def make_layout_like(ref):
    return fly.make_layout_like(ref)


@dsl_loc_tracing
def make_ordered_layout(shape, order):
    """Build a compact layout whose stride order matches *order*.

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
def make_composed_layout(inner, offset, outer): ...
@overload
def make_composed_layout(inner, outer): ...
@dsl_loc_tracing
def make_composed_layout(inner, offset_or_outer, outer=None):
    """Stack two layouts: a coord is first mapped by *outer*, then by *inner*.

    An optional constant *offset* is added after the outer mapping. The outer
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
def make_identity_layout(shape):
    """Build the identity layout in FlyDSL's layout-algebra sense.

    The result keeps *shape* and uses basis-tuple strides derived from that
    shape's profile (e.g. `(4, 8) -> (1E0, 1E1)`), so coordinates stay symbolic
    instead of being collapsed to one flat linear address.

    Examples:
        make_identity_layout((4, 8))   -> ((4, 8), (1E0, 1E1))
    """
    if not _is_int_tuple_value(shape):
        shape = make_int_tuple(shape)
    return fly.make_identity_layout(shape)


@dsl_loc_tracing
@coerce_int_tuple_args("iter", permissive=True)
def make_view(iter, layout):
    return fly.make_view(iter, layout)


@dsl_loc_tracing
def make_fragment_layout_like(tensor):
    return fly.make_fragment_layout_like(tensor)


@dsl_loc_tracing
def make_fragment_like(tensor, dtype=None):
    if hasattr(dtype, "ir_type"):
        dtype = dtype.ir_type
    return fly.make_fragment_like(tensor, dtype=dtype)


# ===----------------------------------------------------------------------=== #
# Extractors
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
@dsl_wrap_result
def get_scalar(int_tuple):
    """Unwrap a rank-1, single-element tuple back to a plain scalar value.

    Fails if the input has more than one leaf - use this only when you know
    the tuple is a trivial wrapper.

    Examples:
        get_scalar(make_coord(tid)) -> Int32(tid)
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
def get_leaves(input, dynamic_only=False):
    """Flatten an IntTuple into a flat sequence of leaf values.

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
def get_shape(layout):
    return fly.get_shape(layout)


@dsl_loc_tracing
def get_stride(layout):
    return fly.get_stride(layout)


@dsl_loc_tracing
def get_layout(memref):
    return fly.get_layout(memref)


@dsl_loc_tracing
def get_iter(memref):
    return fly.get_iter(memref)


@dsl_loc_tracing
def composed_get_inner(input):
    return fly.composed_get_inner(input)


@dsl_loc_tracing
def composed_get_offset(input):
    return fly.composed_get_offset(input)


@dsl_loc_tracing
def composed_get_outer(input):
    return fly.composed_get_outer(input)


# ===----------------------------------------------------------------------=== #
# IntTuple operations
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_add(lhs, rhs):
    return fly.int_tuple_add(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_sub(lhs, rhs):
    return fly.int_tuple_sub(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_mul(lhs, rhs):
    return fly.int_tuple_mul(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_div(lhs, rhs):
    return fly.int_tuple_div(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_mod(lhs, rhs):
    return fly.int_tuple_mod(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple")
def int_tuple_product(int_tuple):
    return fly.int_tuple_product(int_tuple)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple")
def int_tuple_product_each(int_tuple):
    return fly.int_tuple_product_each(int_tuple)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def int_tuple_product_like(lhs, rhs):
    return fly.int_tuple_product_like(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def shape_div(lhs, rhs):
    return fly.shape_div(lhs, rhs)


@dsl_loc_tracing
@coerce_int_tuple_args("lhs", "rhs")
def ceil_div(lhs, rhs):
    return fly.ceil_div(lhs, rhs)


@dsl_loc_tracing
@dsl_wrap_result
@coerce_int_tuple_args("lhs", "rhs")
def elem_less(lhs, rhs):
    return fly.elem_less(lhs, rhs)


@dsl_loc_tracing
@dsl_wrap_result
@coerce_int_tuple_args("lhs", "rhs")
def equal(lhs, rhs):
    return fly.equal(lhs, rhs)


# ===----------------------------------------------------------------------=== #
# IntTupleLike operations
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def get(int_tuple, mode):
    if isinstance(int_tuple, (list, tuple)):
        return int_tuple[mode]
    selected = fly.select(int_tuple, indices=[mode])
    result = fly.get_scalar(selected)
    if isinstance(result, ir.Value) and not isinstance(result.type, ir.IndexType):
        result = _arith.IndexCastOp(T.index(), result).result
    return result


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def get_(int_tuple, mode):
    if isinstance(mode, int):
        mode = [mode]
    return fly.get(int_tuple, mode)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def take(int_tuple, begin: int, end: int):
    return fly.take(int_tuple, begin=begin, end=end)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def select(int_tuple, indices):
    return fly.select(int_tuple, indices=indices)


@dsl_loc_tracing
@coerce_int_tuple_args("int_tuple", permissive=True)
def group(int_tuple, begin: int, end: int):
    return fly.group(int_tuple, begin=begin, end=end)


@dsl_loc_tracing
@coerce_int_tuple_args("base", "elem", permissive=True)
def append(base, elem, *, n: int | None = None):
    return fly.append(base, elem, n=n)


@dsl_loc_tracing
@coerce_int_tuple_args("base", "elem", permissive=True)
def prepend(base, elem, *, n: int | None = None):
    return fly.prepend(base, elem, n=n)


@dsl_loc_tracing
def slice(src, coord):
    """Keep the modes where *coord* has `None` (wildcard), drop the rest.

    A None in coord means "all of this axis"; a fixed integer picks that index
    and the mode disappears from the result.

    Examples:
        slice((4, 8, 16), (None, 3, None))   -> (4, 16)   # mode 1 fixed, dropped
        slice(layout, make_coord(None, bid)) -> sub-layout for column `bid`
    """
    if not _is_int_tuple_value(coord):
        coord = make_int_tuple(coord)
    _check_profile(is_profile_weakly_congruent, coord, src)
    return fly.slice(src, coord)


@dsl_loc_tracing
def dice(src, coord):
    """Complement of `slice`: keep the *fixed* modes, drop the `None` (wildcard) ones.

    Useful for extracting the per-tile / per-thread coordinate from a partitioned layout.

    Examples:
        dice((4, 8, 16), (None, 3, None))    -> (8,)
        dice(coord_tensor, make_coord(tid, None)) -> the thread-only part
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
def size(int_tuple):
    return fly.size(int_tuple)


@dsl_loc_tracing
def coprofile(layout):
    return fly.coprofile(layout)


@dsl_loc_tracing
def coshape(layout):
    return fly.coshape(layout)


@dsl_loc_tracing
def cosize(layout):
    return fly.cosize(layout)


@dsl_loc_tracing
def crd2idx(crd, layout):
    """Map a coordinate tuple to an index through *layout*.

    For flat layouts this reduces to the familiar `sum(coord_i * stride_i)`.
    Nested / composed layouts recurse through sub-layouts, apply offsets, and may
    apply swizzles, so the general case is richer than a single multiply-add.

    Examples:
        crd2idx((1, 2), make_layout((4, 8), (1, 4)))   -> 9
        crd2idx(7, make_layout((4, 8), (1, 4)))        -> 7
    """
    if not _is_int_tuple_value(crd):
        crd = make_int_tuple(crd)
    _check_profile(is_profile_weakly_congruent, crd, layout)
    return fly.crd2idx(crd, layout)


@dsl_loc_tracing
def idx2crd(index, layout):
    """Map an index back to a coordinate tuple for a plain `Layout`.

    This is the inverse of `crd2idx` for non-composed layouts; the result keeps
    the same nested structure as the layout's shape. Composed layouts / swizzles
    are not accepted here.

    Examples:
        idx2crd(9, make_layout((4, 8), (1, 4)))        -> (1, 2)
        idx2crd(5, make_layout((4, 8), (8, 1)))        -> (0, 5)
    """
    if not _is_int_tuple_value(index):
        index = make_int_tuple(index)
    return fly.idx2crd(index, layout)


@dsl_loc_tracing
def get_flat_coord(index, layout):
    """Map an index to a *fully flattened* coordinate, ignoring nested grouping.

    Unlike `idx2crd`, the result is always a flat tuple of length `rank` of
    shape's flattened form - convenient when you want per-axis coordinates.

    Examples:
        get_flat_coord(9, make_layout((4, 8), (1, 4)))            -> (1, 2)
        get_flat_coord(3, make_layout(((2, 2), 4), ((1, 2), 4)))  -> (1, 1, 0)
    """
    if not _is_int_tuple_value(index):
        index = make_int_tuple(index)
    return fly.get_flat_coord(index, layout)


@dsl_loc_tracing
def get_1d_coord(index, layout):
    """Map an index to a single 1-D coordinate in the layout's shape space.

    Examples:
        get_1d_coord(9, make_layout((4, 8), (1, 4)))   -> 9
        get_1d_coord(5, make_layout((4, 8), (8, 1)))   -> 20
    """
    if not _is_int_tuple_value(index):
        index = make_int_tuple(index)
    return fly.get_1d_coord(index, layout)


@dsl_loc_tracing
@coerce_int_tuple_args("pattern")
def coalesce(layout, pattern=None):
    return fly.coalesce(layout, pattern=pattern)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def composition(layout, tiler):
    return fly.composition(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("codomain_size")
def complement(layout, codomain_size=None):
    return fly.complement(layout, codomain_size=codomain_size)


@dsl_loc_tracing
def right_inverse(layout):
    return fly.right_inverse(layout)


@dsl_loc_tracing
def left_inverse(layout):
    return fly.left_inverse(layout)


@dsl_loc_tracing
def logical_divide(layout, divisor):
    if not isinstance(divisor, ir.Value):
        divisor = make_tile(*divisor)
    return fly.logical_divide(layout, divisor)


@dsl_loc_tracing
def zipped_divide(layout, divisor):
    if not isinstance(divisor, ir.Value):
        divisor = make_tile(*divisor)
    return fly.zipped_divide(layout, divisor)


@dsl_loc_tracing
def tiled_divide(layout, divisor):
    if not isinstance(divisor, ir.Value):
        divisor = make_tile(*divisor)
    return fly.tiled_divide(layout, divisor)


@dsl_loc_tracing
def flat_divide(layout, divisor):
    if not isinstance(divisor, ir.Value):
        divisor = make_tile(*divisor)
    return fly.flat_divide(layout, divisor)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def logical_product(layout, tiler):
    return fly.logical_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def zipped_product(layout, tiler):
    return fly.zipped_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def tiled_product(layout, tiler):
    return fly.tiled_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def flat_product(layout, tiler):
    return fly.flat_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def blocked_product(layout, tiler):
    return fly.blocked_product(layout, tiler)


@dsl_loc_tracing
@coerce_int_tuple_args("tiler", permissive=True)
def raked_product(layout, tiler):
    return fly.raked_product(layout, tiler)


@dsl_loc_tracing
def recast_layout(layout, old_type_bits, new_type_bits):
    def _to_static_bits(v):
        if isinstance(v, int):
            return v
        if isinstance(v, ir.Type):
            if hasattr(v, "width"):
                return int(v.width)
            raise TypeError(f"recast_layout only supports int/type-with-width, got type {v}")
        raise TypeError(f"recast_layout only supports int/Type, got {type(v)}")

    old_type_bits = _to_static_bits(old_type_bits)
    new_type_bits = _to_static_bits(new_type_bits)
    return fly.recast_layout(new_type_bits=new_type_bits, old_type_bits=old_type_bits, src=layout)


@dsl_loc_tracing
@coerce_int_tuple_args("trg_shape", "ord_shape")
def tile_to_shape(block, trg_shape, ord_shape):
    return fly.tile_to_shape(block, trg_shape, ord_shape)


# ===----------------------------------------------------------------------=== #
# Atom and Tiled Mma/Copy ops
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def make_mma_atom(mma_op_type):
    mma_atom_ty = MmaAtomType.get(mma_op=mma_op_type)
    return fly.make_mma_atom(mma_atom_ty)


@dsl_loc_tracing
def make_copy_atom(copy_op_type, elem_type):
    from .numeric import NumericMeta

    if isinstance(elem_type, NumericMeta):
        val_bits = elem_type.width
    elif isinstance(elem_type, ir.Type):
        if hasattr(elem_type, "width"):
            val_bits = int(elem_type.width)
        else:
            raise TypeError(f"make_copy_atom: elem_type must have a width, got {elem_type}")
    elif isinstance(elem_type, int):
        val_bits = elem_type
    else:
        raise TypeError(f"make_copy_atom: elem_type must be NumericType, ir.Type, or int, got {type(elem_type)}")
    copy_atom_ty = CopyAtomType.get(copy_op=copy_op_type, val_bits=val_bits)
    return fly.make_copy_atom(copy_atom_ty, [], val_bits=val_bits)


@dsl_loc_tracing
def atom_set_value(atom, field, value):
    from .typing import as_ir_value

    if isinstance(field, IntEnum):
        field = str(field)
    return fly.atom_set_value(atom, field, as_ir_value(value))


@dsl_loc_tracing
def copy_atom_call(copy_atom, src, dst, *, pred=None):
    return fly.copy_atom_call(copy_atom, src, dst, pred=pred)


@dsl_loc_tracing
def mma_atom_call(mma_atom, d, a, b, c, **kwargs):
    """Apply one MMA atom to a Tensor or list/tuple of Tensors, with optional atom state."""
    return fly.mma_atom_call(
        mma_atom if not kwargs else mma_atom.set_value(kwargs),
        d,
        a if isinstance(a, (list, tuple)) else [a],
        b if isinstance(b, (list, tuple)) else [b],
        c,
    )


@dsl_loc_tracing
def make_tiled_copy(copy_atom, layout_thr_val, tile_mn):
    if not isinstance(tile_mn, ir.Value):
        tile_mn = make_tile(*tile_mn)
    return fly.make_tiled_copy(copy_atom, layout_thr_val, tile_mn)


@dsl_loc_tracing
def make_tiled_mma(mma_atom, atom_layout, permutation=None):
    if permutation is not None and not isinstance(permutation, ir.Value):
        permutation = make_tile(*permutation)
    return fly.make_tiled_mma(mma_atom, atom_layout, permutation=permutation)


@dsl_loc_tracing
@coerce_int_tuple_args("thr_int_tuple")
def tiled_copy_partition_src(tiled_copy, src, thr_int_tuple):
    return fly.tiled_copy_partition_src(tiled_copy, src, thr_int_tuple)


@dsl_loc_tracing
@coerce_int_tuple_args("thr_int_tuple")
def tiled_copy_partition_dst(tiled_copy, dst, thr_int_tuple):
    return fly.tiled_copy_partition_dst(tiled_copy, dst, thr_int_tuple)


@dsl_loc_tracing
def tiled_copy_retile(tiled_copy, t):
    return fly.tiled_copy_retile(tiled_copy, t)


@dsl_loc_tracing
@coerce_int_tuple_args("coord")
def tiled_mma_partition(operand_id, tiled_mma, t, coord):
    return fly.tiled_mma_partition(operand_id, tiled_mma, t, coord)


@dsl_loc_tracing
@coerce_int_tuple_args("shape")
def tiled_mma_partition_shape(operand_id, tiled_mma, shape):
    return fly.tiled_mma_partition_shape(operand_id, tiled_mma, shape)


@dsl_loc_tracing
def mma_make_fragment(operand_id, tiled_mma, input, *, stages=None):
    return fly.mma_make_fragment(operand_id, tiled_mma, input, stages=stages)


@dsl_loc_tracing
def copy(copy_atom, src, dst, *, pred=None, **kwargs):
    return fly.copy(copy_atom.set_value(kwargs) if kwargs else copy_atom, src, dst, pred=pred)


def _static_count(int_tuple_type):
    """The product of the leaves of a shape type, or ``None`` if one of them is not static."""
    if not int_tuple_type.is_static:
        return None
    if int_tuple_type.is_leaf:
        return int_tuple_type.get_static_leaf_int
    count = 1
    for i in builtins.range(int_tuple_type.rank):
        count *= _static_count(int_tuple_type.at(i))
    return count


@dsl_loc_tracing
def gemm(
    mma_atom,
    d,
    a,
    b,
    c,
    *,
    traversal_order=None,
    traversal_layout=None,
    atom_callback=None,
    **kwargs,
):
    """Multiply register tiles, fully unrolling their static M/N/K dimensions.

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
        got = ", ".join(
            f"{name} rank {r} {getattr(tensor, 'layout', tensor.shape)}"
            for name, r, tensor in zip("DABC", ranks, (d, a[0], b[0], c))
        )
        tiled = (
            "pass A and B both of rank 2 or both of rank 3, with C and D of rank 3, "
            "as thr_mma.make_fragment_A/B/C make them"
        )
        # One atom: most often a slice keeps two modes where the atom takes one. A tuple index is
        # right only when the part it drops has one element; coalescing keeps every element.
        off = " and ".join(name for name, r in zip("DABC", ranks) if r != 1)
        one_atom = (
            f"make {off} rank 1: view a slice whose modes are contiguous as one mode, such as a B slice "
            "`(16,2):(1,16)`, which becomes `32:1`: `fx.make_view(fx.get_iter(b), fx.coalesce(b.layout))`; "
            "when the part to drop has one element, as in a C slice `(4,1):(1,0)`, a tuple index also works: "
            "`frag_C[(None, 0), m, n]`"
        )
        if 1 not in ranks:
            cure = tiled
        elif max(ranks) < 3:
            cure = f"for one atom, {one_atom}"
        else:
            # Ranks 1 and 3 mixed: either a whole operand or a slice was meant.
            cure = f"for the whole tile, {tiled}; for one atom, {one_atom}"
        raise ValueError(f"GEMM requires rank-1 fragments or rank-2/3 A/B with rank-3 C/D, got {got}. fix: {cure}")

    if ranks[0] == 1 and isinstance(mma_atom, MmaAtom):
        # Otherwise the lowering of the atom call fails as a legalization that names neither the call nor C.
        values = _static_count(mma_atom.type.tv_layout_c.shape.at(1))
        for name, tensor in (("D", d), ("C", c)):
            count = _static_count(size(tensor.shape).type)
            if values and count and count != values:
                raise ValueError(
                    f"GEMM of one atom: {name} has {count} values, but the atom's accumulator holds {values} per "
                    "thread. fix: pass the whole accumulator of one atom, made rank 1: "
                    "`fx.make_view(fx.get_iter(acc), fx.coalesce(acc.layout))` of `acc = frag_C[None, m, n]`"
                )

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
def make_ptr(result_type, args, *, dict_attrs=None):
    result = fly.make_ptr(result_type, args)
    if dict_attrs is not None:
        result.owner.attributes["dictAttrs"] = dict_attrs
    return result


@dsl_loc_tracing
def get_dyn_shared(dtype=None):
    """Return a pointer to the start of the kernel's dynamic shared-memory buffer.

    Examples:
        smem_base = get_dyn_shared()
        sA = make_view(recast_iter(fx.Float32, smem_base), sA_layout)
    """
    raw_ptr = fly.get_dyn_shared()
    if dtype is None:
        return raw_ptr
    return recast_iter(dtype, raw_ptr)


@dsl_loc_tracing
def inttoptr(result_type, src):
    """Interpret an integer address *src* as a pointer of *result_type*.

    Requirement: ptr.address_space != Register
    """
    from .typing import as_ir_value, is_generic_address_space

    if is_generic_address_space(result_type.address_space, AddressSpace.Register):
        raise ValueError("inttoptr is not supported for register address space")
    return fly.inttoptr(result_type, as_ir_value(src))


@dsl_loc_tracing
@dsl_wrap_result
def ptrtoint(ptr):
    """Get the raw integer address underlying *ptr*.

    Requirement: ptr.address_space != Register

    Examples:
        addr = ptrtoint(global_ptr)
    """
    from .typing import is_generic_address_space

    if is_generic_address_space(ptr.address_space, AddressSpace.Register):
        raise ValueError("ptrtoint is not supported for register address space")
    return fly.ptrtoint(ptr)


@dsl_loc_tracing
def to_llvm_ptr(ptr):
    """Expose a ``fly.ptr`` as an ``!llvm.ptr``.

    The active compile backend maps the pointer's semantic address space to the
    explicit LLVM address-space number.
    """
    from ..compiler.backends import resolve_llvm_address_space

    llvm_address_space = resolve_llvm_address_space(ptr.address_space)
    return fly.to_llvm_ptr(ptr, llvm_address_space)


@dsl_loc_tracing
def add_offset(ptr, offset):
    """Shift *ptr* by *offset* elements

    Examples:
        ptr2 = add_offset(ptr, 16)            # move forward 16 elements
        ptr2 = add_offset(ptr, tile_id * BM)  # runtime offset
    """
    if not _is_int_tuple_value(offset):
        offset = make_int_tuple(offset)
    return fly.add_offset(ptr, offset)


@dsl_loc_tracing
def apply_swizzle(ptr, swizzle):
    return fly.apply_swizzle(ptr, swizzle)


@dsl_loc_tracing
def ptr_load(ptr, result_type=None):
    """Load one value (scalar or vector) from *ptr*; dtype defaults to ptr's element type.

    Examples:
        v = ptr_load(ptr)
    """
    from .typing import as_dsl_value

    if result_type is None:
        result_type = ptr.element_type
    ir_result_type = result_type if isinstance(result_type, ir.Type) else result_type.ir_type
    return as_dsl_value(fly.ptr_load(ir_result_type, ptr), result_type)


@dsl_loc_tracing
def ptr_store(value, ptr):
    """Store *value* into *ptr*. Types must match the pointer's element type.

    Examples:
        ptr_store(val, ptr)
    """
    from .numeric import Numeric

    if isinstance(value, Numeric):
        value = value.ir_value()
    elif not isinstance(value, ir.Value):
        value = ptr.element_type(value).ir_value()
    return fly.ptr_store(value, ptr)


@dsl_loc_tracing
def recast_iter(result_type, src):
    """Reinterpret a pointer / iterator as another element type (like `reinterpret_cast`).

    Examples:
        smem_f32 = recast_iter(fx.Float32, get_dyn_shared())
    """
    from .numeric import Numeric

    if isinstance(result_type, type):
        if issubclass(result_type, Numeric):
            result_type = result_type.ir_type
        else:
            raise TypeError(
                f"result_type must be a Numeric subclass or a fly Pointer, got unsupported class {result_type!r}"
            )
        result_type = PointerType.get(result_type, src.memspace, src.alignment)
    return fly.recast_iter(result_type, src)


@dsl_loc_tracing
def memref_alloca(memref_type, layout):
    return fly.memref_alloca(memref_type, layout)


@dsl_loc_tracing
def memref_load_vec(memref):
    from .typing import Vector

    # A CoordTensor has no element type, so let Vector infer the dtype from the IR result type.
    dtype = None if isinstance(memref.type, CoordTensorType) else memref.dtype
    return Vector(fly.memref_load_vec(memref), memref.shape.unpack(), dtype)


@dsl_loc_tracing
def memref_store_vec(vector, memref):
    return fly.memref_store_vec(vector, memref)


@dsl_loc_tracing
@dsl_wrap_result
def memref_load(memref, indices):
    if isinstance(indices, ir.Value):
        if not _is_int_tuple_value(indices):
            indices = make_int_tuple(indices)
        return fly.memref_load(memref, indices)

    indices = make_int_tuple(indices)
    _check_profile(is_profile_weakly_congruent, indices, memref)
    return fly.memref_load(memref, indices)


@dsl_loc_tracing
def memref_store(value, memref, indices):
    from .typing import as_ir_value

    value = as_ir_value(value)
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
    """
    from .typing import as_ir_value

    return fly.make_fast_divmod(as_ir_value(divisor))


@dsl_loc_tracing
@dsl_wrap_result
def fast_divmod(dividend, divisor):
    """The quotient and remainder of ``dividend`` by the fast-divmod ``divisor``.

    ``dividend`` is as wide as the divisor and in [0, 2^(width-1)).
    """
    from .typing import as_ir_value

    quotient, remainder = fly.fast_divmod(as_ir_value(dividend), divisor)
    return quotient, remainder


@dsl_loc_tracing
@dsl_wrap_result
def fast_divmod_get_divisor(divisor):
    """The divisor the fast-divmod ``divisor`` was made of."""
    return fly.fast_divmod_get_divisor(divisor)


# ===----------------------------------------------------------------------=== #
# Utility ops
# ===----------------------------------------------------------------------=== #


@dsl_loc_tracing
def printf(*args, format_str=""):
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
    """
    WIP, unsupported for now
    """
    return fly.assume(result_type, dst, src)


@dsl_loc_tracing
def make_tile(*args):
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
