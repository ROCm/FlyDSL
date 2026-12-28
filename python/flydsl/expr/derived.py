# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

from __future__ import annotations

from typing import TYPE_CHECKING

from .._mlir import ir
from .._mlir.dialects import fly
from .._mlir.dialects._fly_enum_gen import MmaOperand
from .meta import dsl_loc_tracing
from .numeric import Numeric
from .primitive import *
from .typing import IntTuple, Layout, SparseElem, Tensor, TiledCopy, TiledMma, sizeof_bits

if TYPE_CHECKING:
    from .numeric import Int32
    from .typing import CopyAtom, IntTuple, Pointer

__all__ = [
    # Tiled Operation
    "ThrCopy",
    "ThrMma",
    "make_rmem_tensor",
    "make_layout_tv",
    "make_tiled_copy_tv",
    "make_tiled_copy",
    "make_tiled_copy_A",
    "make_tiled_copy_B",
    "make_tiled_copy_C",
    "make_tiled_copy_E",
    "make_sparse_ptr",
    "recast",
    "gather",
    "scatter",
]


class ThrCopy(TiledCopy):
    """One thread's slice of a ``TiledCopy``, which cuts tensors into the parts that thread copies.

    Obtained via ``TiledCopy.get_slice(thr_idx)``. Provides ``partition_S``,
    ``partition_D``, and ``retile`` methods for tensor partitioning.
    """

    def __init__(
        self,
        tiled_copy: TiledCopy,
        thr_idx: Int32,
    ):
        """:meta private:"""
        super().__init__(tiled_copy)
        self.tiled_copy = tiled_copy
        self._thr_idx = thr_idx
        self._thr_idx_int = make_int_tuple(self.thr_idx)

    @property
    def thr_idx(self) -> Int32:
        """The thread index this slice was made for, as passed to ``get_slice``."""
        return self._thr_idx

    @dsl_loc_tracing
    def partition_S(self, src: Tensor) -> Tensor:
        """Return the view of ``src`` this thread reads, as ``(CopyV, CopyM, CopyN, ...)``: values per tile, tile counts.

        ``src`` is divided into tiles of the copy's ``tile_mn``; ``CopyV`` holds
        this thread's values within one tile and the remaining modes count the
        tiles along each mode of ``src``. Pass the result as the source of
        ``fx.copy``.
        """
        return tiled_copy_partition_src(self, src, self._thr_idx_int)

    @dsl_loc_tracing
    def partition_D(self, dst: Tensor) -> Tensor:
        """Return the view of ``dst`` this thread writes, as ``(CopyV, CopyM, CopyN, ...)``: values per tile, tile counts.

        The destination counterpart of ``partition_S``; it uses the copy atom's
        destination value layout.
        """
        return tiled_copy_partition_dst(self, dst, self._thr_idx_int)

    @dsl_loc_tracing
    def retile(self, t: Tensor) -> Tensor:
        """Return this thread's fragment ``t`` (e.g. from ``make_fragment_A``) viewed as ``(CopyV, CopyM, CopyN, ...)``.

        The result is a view of the same data, shaped like ``partition_S`` /
        ``partition_D``, so it can be the other operand of ``fx.copy``.
        """
        return tiled_copy_retile(self, t)


class ThrMma(TiledMma):
    """One thread's slice of a ``TiledMma``, which cuts the A, B and C tensors into the parts that thread holds.

    Obtained via ``TiledMma.get_slice(thr_idx)``. Provides ``partition_A``,
    ``partition_B``, and ``partition_C`` methods.
    """

    def __init__(
        self,
        tiled_mma: TiledMma,
        thr_idx: Int32,
    ):
        """:meta private:"""
        super().__init__(tiled_mma)
        self.tiled_mma = tiled_mma
        self._thr_idx = thr_idx
        self._thr_idx_int = make_int_tuple(self.thr_idx)

    @property
    def thr_idx(self) -> Int32:
        """The thread index this slice was made for, as passed to ``get_slice``."""
        return self._thr_idx

    @dsl_loc_tracing
    def partition_A(self, a: Tensor) -> Tensor:
        """Return the view of the ``(M, K)`` tensor ``a`` this thread holds, as ``(MmaV, MmaM, MmaK)``.

        ``MmaV`` holds this thread's values within one MMA tile; ``MmaM`` and
        ``MmaK`` count the tiles along M and K. To allocate register operands
        for ``fx.gemm``, call ``make_fragment_A`` on the unpartitioned tile
        instead.
        """
        return tiled_mma_partition(MmaOperand.A, self.tiled_mma, a, self._thr_idx_int)

    @dsl_loc_tracing
    def partition_B(self, b: Tensor) -> Tensor:
        """Return the view of the ``(N, K)`` tensor ``b`` this thread holds, as ``(MmaV, MmaN, MmaK)``."""
        return tiled_mma_partition(MmaOperand.B, self.tiled_mma, b, self._thr_idx_int)

    @dsl_loc_tracing
    def partition_C(self, c: Tensor) -> Tensor:
        """Return the view of the ``(M, N)`` tensor ``c`` this thread holds, as ``(MmaV, MmaM, MmaN)``."""
        return tiled_mma_partition(MmaOperand.C, self.tiled_mma, c, self._thr_idx_int)

    @dsl_loc_tracing
    def partition_E(self, e: Tensor) -> Tensor:
        """Return the view of the ``(M, K)`` sparse metadata tensor ``e`` this thread holds, as ``(MmaV, MmaM, MmaK)``."""
        return tiled_mma_partition(MmaOperand.E, self.tiled_mma, e, self._thr_idx_int)


@dsl_loc_tracing
def make_rmem_tensor(
    shape_or_layout: IntTuple | Layout,
    dtype: type[Numeric] | SparseElem,
) -> Tensor:
    """Allocate an uninitialized per-thread register tensor of ``dtype``; a shape gets a compact column-major layout.

    If shape_or_layout is a shape, it is converted to a layout with column-major ordering.

    Examples:
        tensor = make_rmem_tensor(8, fx.Float32)
        tensor = make_rmem_tensor(make_layout(4, 1), fx.Float16)
    """
    if not (isinstance(dtype, SparseElem) or (isinstance(dtype, type) and issubclass(dtype, Numeric))):
        raise TypeError(f"dtype must be a Numeric subclass or SparseElem, but got {dtype!r}")

    if not isinstance(shape_or_layout, Layout):
        layout = make_ordered_layout(shape_or_layout, 0)
    else:
        layout = shape_or_layout

    tensorTy = fly.MemRefType.get(dtype.ir_type, layout.type, fly.AddressSpace.Register)
    return memref_alloca(tensorTy, layout=layout)


@dsl_loc_tracing
def make_layout_tv(
    thr_layout: Layout,
    val_layout: Layout,
) -> tuple[tuple[int, ...], Layout]:
    """Give each ``thr_layout`` thread a ``val_layout`` block; return the tile shape and the (thread, value) -> index layout.

    Both layouts must be static. ``thr_layout`` maps a thread's position in the
    thread grid to its thread index and ``val_layout`` maps a value's position
    in a thread's block to its value index; each thread's values form one
    contiguous block of the tile.

    Computes the raked product of *thr_layout* and *val_layout*, then
    derives a TV mapping via ``composition(right_inverse(layout_mn), ...)``.

    Returns:
        Tuple of (tiler_mn, layout_tv): ``tiler_mn`` is the tile shape as a
        tuple of Python ints, one per mode (thread shape times value shape);
        ``layout_tv`` maps ``(thread, value)`` to the column-major index of its
        coordinate in that tile. ``fx.make_tiled_copy(atom, layout_tv,
        tiler_mn)`` builds the matching tiled copy.

    Example:
        ``thr_layout = (4,8):(8,1)`` and ``val_layout = (2,4):(4,1)`` give
        ``tiler_mn == (8, 32)``; thread 1 holds rows 0-1, columns 4-7.
    """
    if not thr_layout.is_static:
        raise ValueError("thr_layout is not static")
    if not val_layout.is_static:
        raise ValueError("val_layout is not static")

    layout_mn = raked_product(thr_layout, val_layout)
    thr_size = size(thr_layout).to_py_value()
    val_size = size(val_layout).to_py_value()
    tmp = make_layout((thr_size, val_size), (1, thr_size))

    layout_tv = composition(right_inverse(layout_mn), tmp)

    tiler_mn = int_tuple_product_each(get_shape(layout_mn)).to_py_value()
    return (tiler_mn, layout_tv)


@dsl_loc_tracing
def make_tiled_copy_tv(
    atom: CopyAtom,
    thr_layout: Layout,
    val_layout: Layout,
) -> TiledCopy:
    """Create a ``TiledCopy`` of ``atom`` in which each thread of ``thr_layout`` copies a ``val_layout`` block.

    The thread-value layout and tile come from ``make_layout_tv(thr_layout,
    val_layout)``; both layouts must be static.
    """
    tiler_mn, layout_tv = make_layout_tv(thr_layout, val_layout)
    return make_tiled_copy(atom, layout_tv, tiler_mn)


@dsl_loc_tracing
def make_tiled_copy_A(
    copy_atom: CopyAtom,
    tiled_mma: TiledMma,
) -> TiledCopy:
    """Create a ``TiledCopy`` of ``copy_atom`` in which each thread copies the operand-A values it holds in ``tiled_mma``.

    The copy uses ``tiled_mma``'s operand-A thread-value layout over the
    ``(M, K)`` tile of ``tiled_mma.tile_size_mnk``. Partition the memory side
    with ``partition_S`` / ``partition_D`` and pass the register fragment
    (from ``make_fragment_A``) through ``retile``.
    """
    layout_tv = tiled_mma.tv_layout_A_tiled
    tile_size = tiled_mma.tile_size_mnk
    tile_mn = make_tile(
        make_layout(tile_size[0], 1),
        make_layout(tile_size[2], 1),
    )
    return make_tiled_copy(copy_atom, layout_tv, tile_mn)


@dsl_loc_tracing
def make_tiled_copy_B(
    copy_atom: CopyAtom,
    tiled_mma: TiledMma,
) -> TiledCopy:
    """Create a ``TiledCopy`` of ``copy_atom`` in which each thread copies the operand-B values it holds in ``tiled_mma``.

    The copy uses ``tiled_mma``'s operand-B thread-value layout over the
    ``(N, K)`` tile of ``tiled_mma.tile_size_mnk``. Partition the memory side
    with ``partition_S`` / ``partition_D`` and pass the register fragment
    (from ``make_fragment_B``) through ``retile``.
    """
    layout_tv = tiled_mma.tv_layout_B_tiled
    tile_size = tiled_mma.tile_size_mnk
    tile_mn = make_tile(
        make_layout(tile_size[1], 1),
        make_layout(tile_size[2], 1),
    )
    return make_tiled_copy(copy_atom, layout_tv, tile_mn)


@dsl_loc_tracing
def make_tiled_copy_C(
    copy_atom: CopyAtom,
    tiled_mma: TiledMma,
) -> TiledCopy:
    """Create a ``TiledCopy`` of ``copy_atom`` in which each thread copies the operand-C values it holds in ``tiled_mma``.

    The copy uses ``tiled_mma``'s operand-C thread-value layout over the
    ``(M, N)`` tile of ``tiled_mma.tile_size_mnk``. Partition the memory side
    with ``partition_S`` / ``partition_D`` and pass the register fragment
    (from ``make_fragment_C``) through ``retile``.
    """
    layout_tv = tiled_mma.tv_layout_C_tiled
    tile_size = tiled_mma.tile_size_mnk
    tile_mn = make_tile(
        make_layout(tile_size[0], 1),
        make_layout(tile_size[1], 1),
    )
    return make_tiled_copy(copy_atom, layout_tv, tile_mn)


@dsl_loc_tracing
def make_tiled_copy_E(
    copy_atom: CopyAtom,
    tiled_mma: TiledMma,
) -> TiledCopy:
    """Create a ``TiledCopy`` of ``copy_atom`` in which each thread copies the sparse metadata E values of ``tiled_mma``.

    Uses ``tiled_mma.tv_layout_E_tiled`` over the ``(M, K)`` tile of ``tiled_mma.tile_size_mnk``, matching CUTLASS
    ``get_layoutE_TV`` so targets whose metadata layout differs from ``tv_layout_A_tiled`` (such as ``gfx1250``) still
    partition and copy ``E`` accurately.
    """
    layout_tv = tiled_mma.tv_layout_E_tiled
    tile_size = tiled_mma.tile_size_mnk
    tile_mn = make_tile(
        make_layout(tile_size[0], 1),
        make_layout(tile_size[2], 1),
    )
    return make_tiled_copy(copy_atom, layout_tv, tile_mn)


@dsl_loc_tracing
def make_sparse_ptr(
    sparsity: int,
    ptr: Pointer,
) -> Pointer:
    """Wrap ``ptr`` as a ``SparseElem(sparsity, ptr.dtype)`` pointer; ``sparsity == 1`` returns ``ptr`` unchanged."""
    if not isinstance(sparsity, int) or isinstance(sparsity, bool) or sparsity < 1:
        raise ValueError(f"make_sparse_ptr requires an integer sparsity >= 1, got {sparsity!r}")
    if sparsity == 1:
        return ptr
    if isinstance(ptr.element_type, SparseElem):
        raise TypeError(f"make_sparse_ptr expects a non-sparse pointer, got element type {ptr.element_type!r}")
    return recast_iter(SparseElem(sparsity, ptr.element_type), ptr)


def _has_static_negative_stride(stride_ty: IntTupleType) -> bool:
    if stride_ty.is_leaf:
        return stride_ty.is_static and IntTuple._static_leaf_to_py(stride_ty) < 0
    return any(_has_static_negative_stride(stride_ty.at(i)) for i in range_constexpr(stride_ty.rank))


def _int_tuple_static_leaves(ty: IntTupleType) -> list[int | None]:
    if ty.is_leaf:
        return [IntTuple._static_leaf_to_py(ty) if ty.is_static else None]
    leaves: list[int | None] = []
    for i in range_constexpr(ty.rank):
        leaves.extend(_int_tuple_static_leaves(ty.at(i)))
    return leaves


@dsl_loc_tracing
def recast(
    new_type: type[Numeric] | SparseElem | ir.Type,
    tensor: Tensor,
) -> Tensor:
    """Reinterpret ``tensor`` as holding elements of ``new_type`` over the same storage.

    For static negative-stride layouts, follows ``recast_layout``'s ``upcast(N)`` then ``downcast(M)``
    decomposition (``sizeof_bits(new_type) / sizeof_bits(old_type) == N / M``): upcast shifts the
    source pointer by ``(min(s, N // abs(d)) - 1) * d`` per sub-packed negative-stride leaf before
    ``recast_iter``, and downcast shifts the recasted pointer by ``+(M - 1)`` for an expanded
    ``d == -1`` leaf after ``recast_iter``, preserving the exact byte footprint on round-trips.
    """
    from fractions import Fraction

    if isinstance(tensor.type, CoordTensorType):
        raise TypeError("recast requires a memory-backed Tensor, not a CoordTensor")
    old_type = tensor.dtype
    old_layout = tensor.layout
    new_layout = recast_layout(old_layout, old_type, new_type)
    ptr = tensor.iter
    old_bits = sizeof_bits(old_type)
    new_bits = sizeof_bits(new_type)
    ratio = Fraction(new_bits, old_bits)
    n_up, m_down = ratio.numerator, ratio.denominator
    offset_new = 0
    if n_up != 1 or m_down != 1:
        layout_ty = old_layout.type
        is_composed = isinstance(layout_ty, fly.ComposedLayoutType)
        outer_ty = layout_ty
        while isinstance(outer_ty, fly.ComposedLayoutType):
            outer_ty = outer_ty.outer
        if isinstance(outer_ty, fly.LayoutType):
            stride_ty = IntTupleType(outer_ty.stride)
            if _has_static_negative_stride(stride_ty):
                mid_shapes = _int_tuple_static_leaves(IntTupleType(outer_ty.shape))
                mid_strides = _int_tuple_static_leaves(stride_ty)
                if n_up > 1:
                    offset_old = 0
                    next_shapes: list[int | None] = []
                    next_strides: list[int | None] = []
                    for s_old, d_old in zip(mid_shapes, mid_strides):
                        if not isinstance(d_old, int) or d_old == 0:
                            next_shapes.append(s_old)
                            next_strides.append(d_old)
                            continue
                        abs_d = abs(d_old)
                        pack = (n_up + abs_d - 1) // abs_d
                        next_shapes.append(None if s_old is None else (s_old + pack - 1) // pack)
                        next_strides.append((1 if d_old > 0 else -1) * ((abs_d + n_up - 1) // n_up))
                        if d_old < 0 and abs_d < n_up:
                            if is_composed:
                                raise ValueError(
                                    "recast with sub-packed negative strides is not supported on ComposedLayout"
                                )
                            if m_down != 1:
                                raise ValueError(
                                    "recast with negative sub-packed strides requires "
                                    + (
                                        "new_type bit width to be an integer multiple of old_type bit width"
                                        if old_bits < new_bits
                                        else "old_type bit width to be an integer multiple of new_type bit width"
                                    )
                                )
                            if s_old is None:
                                raise ValueError("recast with sub-packed negative strides requires a static leaf shape")
                            packed = min(s_old, pack)
                            if packed > 1:
                                offset_old += (packed - 1) * d_old
                    if offset_old != 0:
                        old_sparsity = int(old_type.sparsity) if isinstance(old_type, SparseElem) else 1
                        if old_sparsity > 1 and offset_old % old_sparsity != 0:
                            raise ValueError(
                                f"recast with negative-stride base offset {offset_old} is not aligned to "
                                f"old_type.sparsity ({old_sparsity}); the negative-stride logical "
                                "footprint does not start on a physical sparse packet boundary"
                            )
                        ptr = add_offset(ptr, offset_old)
                    mid_shapes, mid_strides = next_shapes, next_strides
                if m_down > 1:
                    has_non_unit = any(d in (1, -1) and s != 1 for s, d in zip(mid_shapes, mid_strides))
                    last_unit_idx = max((i for i, d in enumerate(mid_strides) if d in (1, -1)), default=-1)
                    expanded_neg = [
                        i
                        for i, (s, d) in enumerate(zip(mid_shapes, mid_strides))
                        if d == -1 and (s != 1 if has_non_unit else i == last_unit_idx)
                    ]
                    if expanded_neg:
                        if is_composed:
                            raise ValueError(
                                "recast with sub-packed negative strides is not supported on ComposedLayout"
                            )
                        if len(expanded_neg) > 1:
                            raise ValueError("recast with multiple negative unit-stride modes is not supported")
                        offset_new = m_down - 1
                        new_sparsity = (
                            int(new_type.sparsity) if isinstance(new_type, (SparseElem, fly.SparseElemType)) else 1
                        )
                        if new_sparsity > 1 and offset_new % new_sparsity != 0:
                            raise ValueError(
                                f"recast with negative-stride base offset {offset_new} is not aligned to "
                                f"new_type.sparsity ({new_sparsity}); the downcast logical footprint does not "
                                "start on a physical sparse packet boundary"
                            )
    new_iter = recast_iter(new_type, ptr)
    if offset_new != 0:
        new_iter = add_offset(new_iter, offset_new)
    return make_view(new_iter, new_layout)


def _gather_scatter_expand(offset_tensor, operand, pred):
    offset_rank = rank(offset_tensor)
    if offset_rank < 1:
        raise ValueError("offset_tensor must have at least the TV mode")
    if pred is not None:
        pred = make_view(get_iter(pred), prepend(get_layout(pred), make_layout(1, 0)))

    tv = offset_tensor.shape[0].unpack()
    if offset_rank == 1:
        for v in range_constexpr(tv):
            operand_v = operand[None, v]
            pred_v = None if pred is None else pred[None, v]
            yield offset_tensor[v], operand_v, pred_v
        return

    offset_tensor = group(offset_tensor, 1, offset_rank)
    operand = group(operand, 1, rank(operand))
    if pred is not None:
        pred = group(pred, 2, rank(pred))

    rest = size(offset_tensor.shape[1]).unpack()

    for v in range_constexpr(tv):
        for i in range_constexpr(rest):
            operand_v = operand[(None, v), i]
            pred_v = None if pred is None else pred[None, v, i]
            yield offset_tensor[v, i], operand_v, pred_v


@dsl_loc_tracing
def gather(
    copy_atom: CopyAtom,
    base_iter: Pointer,
    offset_tensor: Tensor,
    dst_tensor: Tensor,
    *,
    pred: Tensor | None = None,
) -> None:
    """Indexed load: for each offset ``o`` in ``offset_tensor``, copy from ``base_iter + o`` into its ``dst_tensor`` slice.

    Offsets count elements of ``base_iter``. Each offset drives one
    ``copy_atom`` copy; ``pred`` predicates each copy as in ``fx.copy``.

    Layout contract:

    .. code-block:: text

        copy_atom src value layout : copy_atom.layout_src_tv[1]
        dst_tensor                 : ((AtomV, TV), Rest...)
        offset_tensor              : (TV, Rest...)
        pred                       : (TV, Rest...)  optional

    For each ``(v, rest)`` instance, ``offset_tensor[v, rest]`` advances
    ``base_iter``. The reconstructed source view uses the copy atom's source
    value layout, while ``dst_tensor[(None, v), rest]`` supplies the matching
    destination ``(AtomV,)`` slice.
    """
    src_layout = copy_atom.layout_src_tv[1]
    for off, dst_v, pred_v in _gather_scatter_expand(offset_tensor, dst_tensor, pred):
        src_v = make_view(base_iter + off, src_layout)
        copy(copy_atom, src_v, dst_v, pred=pred_v)


@dsl_loc_tracing
def scatter(
    copy_atom: CopyAtom,
    src_tensor: Tensor,
    base_iter: Pointer,
    offset_tensor: Tensor,
    *,
    pred: Tensor | None = None,
) -> None:
    """Indexed store: for each offset ``o`` in ``offset_tensor``, copy its ``src_tensor`` slice to ``base_iter + o``.

    Offsets count elements of ``base_iter``. Each offset drives one
    ``copy_atom`` copy; ``pred`` predicates each copy as in ``fx.copy``.

    Layout contract:

    .. code-block:: text

        src_tensor                 : ((AtomV, TV), Rest...)
        copy_atom dst value layout : copy_atom.layout_dst_tv[1]
        offset_tensor              : (TV, Rest...)
        pred                       : (TV, Rest...)  optional

    For each ``(v, rest)`` instance, ``src_tensor[(None, v), rest]`` supplies
    the source ``(AtomV,)`` slice. The reconstructed destination view uses the copy
    atom's destination value layout at ``base_iter + offset_tensor[v, rest]``.
    """
    dst_layout = copy_atom.layout_dst_tv[1]
    for off, src_v, pred_v in _gather_scatter_expand(offset_tensor, src_tensor, pred):
        dst_v = make_view(base_iter + off, dst_layout)
        copy(copy_atom, src_v, dst_v, pred=pred_v)
