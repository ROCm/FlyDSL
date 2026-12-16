# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Thread and block indices, workgroup synchronization, cross-lane shuffles and the shared memory allocator.

Usage::

    import flydsl.expr as fx

    tid = fx.thread_idx.x
    bid = fx.block_idx.x
    fx.gpu.barrier()
"""

from __future__ import annotations

from typing import Literal

from .._mlir import ir
from .._mlir.dialects import gpu
from .._mlir.dialects._fly_enum_gen import AddressSpace
from ..compiler.backends import current_target
from ..compiler.protocol import dsl_align_of, dsl_size_of
from .math import dsl_math_wrap_result
from .meta import dsl_loc_tracing, tracing_option
from .numeric import Int32, Numeric, NumericT, Uint8
from .primitive import get_dyn_shared, make_ptr
from .struct import (
    Arena,
    CompositeKind,
    Empty,
    Storable,
    Storage,
    _effective_field_defs,
    _is_constexpr_type,
    is_composite_type,
    is_struct_type,
)
from .typing import Array, Pointer, PointerType, Tuple3D, as_ir_value

__all__ = [
    "thread_idx",
    "lane_id",
    "block_idx",
    "block_dim",
    "grid_dim",
    "barrier",
    "shuffle_xor",
    "shuffle_up",
    "shuffle_down",
    "shuffle_idx",
    "known_block_size",
    "num_warp_threads",
    "SharedAllocator",
]


@dsl_loc_tracing
def thread_id(*args, **kwargs):
    """:prefer: ``fx.thread_idx``; this returns a raw ``index``; ``thread_idx.x`` gives an ``Int32``"""
    return gpu.thread_id(*args, **kwargs)


@dsl_loc_tracing
def block_id(*args, **kwargs):
    """:prefer: ``fx.block_idx``; this returns a raw ``index``; ``block_idx.x`` gives an ``Int32``"""
    return gpu.block_id(*args, **kwargs)


@dsl_loc_tracing
def lane_id() -> Int32:
    """Index of the calling thread within its warp, an ``Int32`` in ``[0, num_warp_threads())``."""
    return Int32(gpu.lane_id())


@dsl_loc_tracing
def barrier(
    *,
    scope: gpu.BarrierScope | None = None,
    address_spaces: ir.ArrayAttr | None = None,
    named_barrier: ir.Value | None = None,
) -> gpu.BarrierOp:
    """Wait until every thread of the workgroup arrives; memory accesses made before it become visible to all of them.

    ``scope`` (``gpu.BarrierScope``: workgroup, subgroup, cluster) sets which threads synchronize, workgroup by
    default. ``address_spaces`` limits the accesses that must complete to those address spaces. ``named_barrier``
    waits on a named barrier handle instead; it requires workgroup scope.
    """
    return gpu.barrier(scope=scope, address_spaces=address_spaces, named_barrier=named_barrier)


@dsl_loc_tracing
@dsl_math_wrap_result(preserve_numeric_type=True)
def shuffle(
    value: NumericT,
    offset: Int32,
    width: Int32,
    mode: Literal["xor", "up", "down", "idx"] = "xor",
) -> NumericT:
    """Give lane ``k`` the ``value`` of lane ``k ^ offset``, ``k - offset``, ``k + offset`` or ``offset`` by ``mode``.

    ``mode`` is ``"xor"``, ``"up"``, ``"down"`` or ``"idx"`` in that order. ``width`` is the number of participating
    lanes and must be uniform across the subgroup.
    """
    if mode not in ("xor", "up", "down", "idx"):
        raise ValueError(f"invalid shuffle mode {mode!r}; expected one of (xor, up, down, idx)")

    return gpu.ShuffleOp(
        as_ir_value(value),
        Int32(offset).ir_value(),
        Int32(width).ir_value(),
        mode=mode,
    ).shuffleResult


def shuffle_xor(
    value: NumericT,
    offset: Int32,
    width: Int32,
) -> NumericT:
    """Give each lane ``k`` the ``value`` of lane ``k ^ offset``; ``width`` is the number of participating lanes."""
    return shuffle(value, offset, width, mode="xor")


def shuffle_up(
    value: NumericT,
    offset: Int32,
    width: Int32,
) -> NumericT:
    """Give each lane ``k`` the ``value`` of lane ``k - offset``; ``width`` is the number of participating lanes."""
    return shuffle(value, offset, width, mode="up")


def shuffle_down(
    value: NumericT,
    offset: Int32,
    width: Int32,
) -> NumericT:
    """Give each lane ``k`` the ``value`` of lane ``k + offset``; ``width`` is the number of participating lanes."""
    return shuffle(value, offset, width, mode="down")


def shuffle_idx(
    value: NumericT,
    lane: Int32,
    width: Int32,
) -> NumericT:
    """Give every lane the ``value`` of lane ``lane``; ``width`` is the number of participating lanes."""
    return shuffle(value, lane, width, mode="idx")


def known_block_size() -> tuple[int, int, int]:
    """Return the block dimensions of the kernel being traced as an ``(x, y, z)`` tuple of Python ints.

    The size comes from static ``block`` launch dimensions or ``@flyc.kernel(known_block_size=...)``;
    raises ``RuntimeError`` when neither is in scope.
    """
    size = tracing_option("known_block_size")
    if size is None:
        raise RuntimeError("no compile-time block size is in scope.")
    return size


def num_warp_threads() -> int:
    """Return the number of lanes per warp of the compile target, as a Python int."""
    return current_target().warp_size


thread_idx: Tuple3D = Tuple3D(gpu.thread_id)
"""Index of the calling thread within its workgroup; ``thread_idx.x``, ``.y``, ``.z`` are ``Int32``."""

block_idx: Tuple3D = Tuple3D(gpu.block_id)
"""Index of the calling workgroup within the grid; ``block_idx.x``, ``.y``, ``.z`` are ``Int32``."""

block_dim: Tuple3D = Tuple3D(gpu.block_dim)
"""Number of threads per workgroup; ``block_dim.x``, ``.y``, ``.z`` are ``Int32``."""

grid_dim: Tuple3D = Tuple3D(gpu.grid_dim)
"""Number of workgroups in the grid; ``grid_dim.x``, ``.y``, ``.z`` are ``Int32``."""


_int = int


def smem_space(int=False):
    """Return the workgroup (shared memory) address space as an MLIR attribute, or as an int with ``int=True``.

    :meta private:
    """
    a = gpu.AddressSpace.Workgroup
    if int:
        return _int(a)
    return ir.Attribute.parse(f"#gpu.address_space<{a}>")


lds_space = smem_space


class SharedAllocator(Arena):
    """Allocator that places storage in the workgroup's shared memory; create at most one per kernel."""

    def __init__(
        self,
        base_alignment: int = Arena.DEFAULT_BASE_ALIGNMENT,
        *,
        static: bool = True,
    ) -> None:
        """Create the allocator; ``static=False`` places all allocations at offsets in one dynamic shared memory block.

        ``static=True`` (default): each ``allocate(T)`` emits a separate
        ``fly.make_ptr`` per logical leaf / union. Like `__shared__` in C/C++.

        ``static=False``: ``allocate(T)`` hands out compile-time offsets into a
        single ``fly.get_dyn_shared`` base pointer, and all sub-pointers GEP off
        the same shared memory global. Like `extern __shared__` in C/C++.
        """
        super().__init__(base_alignment=base_alignment)

        from ..compiler.kernel_function import KernelFunction

        kf = KernelFunction.get_current()
        if kf is None:
            raise RuntimeError("SharedAllocator can only be created inside a @kernel function")
        kf.register_shared_allocator(self)
        self._static = bool(static)
        self._base = None if self._static else get_dyn_shared()

    @property
    def is_static(self) -> bool:
        """Whether every allocation is a separate static shared memory object (``static=True``)."""
        return self._static

    @property
    def base_ptr(self) -> Pointer:
        """The dynamic shared memory base that allocations offset from; raises ``RuntimeError`` when static."""
        if self._static:
            raise RuntimeError(
                "SharedAllocator(static=True) has no shared base pointer — each leaf "
                "sub-buffer is an independent `@__shared_alloc_<id>` symbol."
            )
        return self._base

    @dsl_loc_tracing
    def allocate(
        self,
        storable_or_int: type[Storable] | int,
        alignment: int | None = None,
    ) -> Storage:
        """Reserve shared memory for a storable type, or a number of bytes, and return a ``Storage`` view of it.

        ``alignment`` sets the start alignment of this allocation only: for a type it can only raise the type's own
        alignment, for a byte count it replaces ``base_alignment`` (and may lower it).
        """
        if isinstance(storable_or_int, Numeric) and not isinstance(storable_or_int.value, ir.Value):
            storable_or_int = int(storable_or_int.value)
        if not self._static:
            return super().allocate(storable_or_int, alignment)
        return self._allocate_static(storable_or_int, alignment)

    def _allocate_static(self, storable_or_int, alignment):
        if isinstance(storable_or_int, int):
            nbytes = storable_or_int
            if nbytes <= 0:
                raise ValueError(f"allocate size must be > 0, got {nbytes}")
            align = alignment if alignment is not None else self._base_alignment
            self._bump(nbytes, align)
            leaf_type = Array[Uint8, nbytes]
            ptr = self._allocate_static_shared(nbytes, align)
            return Storage[leaf_type](ptr)
        else:
            storable = storable_or_int
            nbytes = dsl_size_of(storable)
            align = dsl_align_of(storable) if alignment is None else max(dsl_align_of(storable), alignment)
            self._bump(nbytes, align)
            return self._build_static_tree(storable)

    def _build_static_tree(self, type_spec):
        """Recursively build a Storage tree over per-leaf `make_ptr` ops.

        - struct  → recurse into each field; each field emits its own `make_ptr`
                    and therefore lowers to its own LDS global.
        - union   → ONE `make_ptr` shared by all variants (size=max, align=max).
                    Variants are reached from that base pointer at offset 0.
        - leaf    → single `make_ptr`.
        """

        if type_spec is Empty:
            return Storage[Empty](None)
        if is_composite_type(type_spec) and type_spec.__dsl_composite_kind__ == CompositeKind.Sum:
            nbytes = dsl_size_of(type_spec)
            align = dsl_align_of(type_spec)
            return Storage[type_spec](self._allocate_static_shared(nbytes, align))
        elif is_struct_type(type_spec):
            prebuilt = {}
            for name, field_ty in _effective_field_defs(type_spec):
                if _is_constexpr_type(field_ty):
                    continue
                prebuilt[name] = self._build_static_tree(field_ty)
            return Storage[type_spec](None, prebuilt=prebuilt)
        else:
            nbytes = dsl_size_of(type_spec)
            align = dsl_align_of(type_spec)
            ptr = self._allocate_static_shared(nbytes, align)
            return Storage[type_spec](ptr)

    def _allocate_static_shared(self, nbytes: int, align: int):
        ptr_ty = PointerType.get(
            elem_ty=Uint8.ir_type,
            address_space=AddressSpace.Shared,
            alignment=align,
        )
        i64 = ir.IntegerType.get_signless(64)
        dict_attrs = ir.DictAttr.get(
            {
                "allocBytes": ir.IntegerAttr.get(i64, nbytes),
                "allocAlign": ir.IntegerAttr.get(i64, align),
            }
        )
        return make_ptr(ptr_ty, [], dict_attrs=dict_attrs)
