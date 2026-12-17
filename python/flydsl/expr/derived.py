# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

from __future__ import annotations

from typing import TYPE_CHECKING

from .._mlir.dialects import fly
from .._mlir.dialects._fly_enum_gen import MmaOperand
from .meta import dsl_loc_tracing
from .numeric import Integer, Numeric
from .primitive import *
from .typing import Layout, Tensor, TiledCopy, TiledMma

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
def make_rmem_tensor(
    shape_or_layout: IntTuple | Layout,
    dtype: type[Numeric],
) -> Tensor:
    """Allocate an uninitialized per-thread register tensor of ``dtype``; a shape gets a compact column-major layout.

    If shape_or_layout is a shape, it is converted to a layout with column-major ordering.

    Examples:
        tensor = make_rmem_tensor(8, fx.Float32)
        tensor = make_rmem_tensor(make_layout(4, 1), fx.Float16)
    """
    if not (isinstance(dtype, type) and issubclass(dtype, Numeric)):
        raise TypeError(f"dtype must be a Numeric subclass, but got {dtype!r}")

    if not isinstance(shape_or_layout, Layout):
        layout = make_ordered_layout(shape_or_layout, 0)
    else:
        layout = shape_or_layout

    tensorTy = fly.MemRefType.get(dtype.ir_type, layout.type, fly.AddressSpace.Register)
    tensor = memref_alloca(tensorTy, layout=layout)
    # The MLIR integer element type is signless. Keep the declared DSL dtype
    # on the register fragment so loads retain unsigned element types.
    if issubclass(dtype, Integer) and not dtype.signed:
        tensor._dtype = dtype
    return tensor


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
