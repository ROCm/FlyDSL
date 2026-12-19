# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from abc import ABC, abstractmethod
from itertools import product

import numpy as np
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.compiler import JitArgumentRegistry
from flydsl.compiler.protocol import cache_signature, extract_to_ir_values
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from kernels.common import buffer_ops

_BUF_COPY_ATOM = {
    16: fx.rocdl.BufferCopy128b,
    8: fx.rocdl.BufferCopy64b,
}
BUF_VIEW_MAX_ELEMS = 0xFFFFFFFF


def ptr_buf_tensor(ptr, elem, *, unit_elems, num_records_bytes):
    """Buffer tensor with a runtime byte bound and vector-unit indexing."""
    layout = fx.make_layout((BUF_VIEW_MAX_ELEMS, unit_elems), (unit_elems, 1))
    typed_ptr = fx.PointerType.get(
        elem.ir_type,
        address_space=fx.AddressSpace.Global,
        alignment=unit_elems * (elem.width // 8),
    )
    view = fx.make_view(fx.recast_iter(typed_ptr, ptr), layout)
    return fx.rocdl.make_buffer_tensor(view, num_records_bytes=num_records_bytes)


def _buf_copy_atom(elem, unit_elems, cache_modifier):
    unit_bytes = unit_elems * (elem.width // 8)
    return fx.make_copy_atom(_BUF_COPY_ATOM[unit_bytes](cache_modifier), elem)


def buf_copy_load(buffer, index, elem, unit_elems, *, cache_modifier=0):
    """Load one 8- or 16-byte unit from a bounded buffer tensor."""
    fragment = fx.make_rmem_tensor(unit_elems, elem)
    fx.copy(_buf_copy_atom(elem, unit_elems, cache_modifier), fx.slice(buffer, (index, None)), fragment)
    return fragment.load()


def buf_copy_store(buffer, index, value, elem, unit_elems, *, cache_modifier=0):
    """Store one 8- or 16-byte unit into a bounded buffer tensor."""
    fragment = fx.make_rmem_tensor(unit_elems, elem)
    fragment.store(Vec(value))
    fx.copy(_buf_copy_atom(elem, unit_elems, cache_modifier), fragment, fx.slice(buffer, (index, None)))


def _arg_signatures(args):
    """``cache_signature`` of each runtime argument; a caller keys ``Constexpr`` values itself."""
    signatures = []
    for value in args:
        adapter, _ = JitArgumentRegistry.get(type(value))
        signatures.append(cache_signature(adapter(value) if adapter else value))
    return tuple(signatures)


def _run_compiled(exe, *args, specialization_key=None):
    """First call: ``flyc.compile(exe, *args)`` compiles **and** executes the kernel.
    Subsequent calls: fast dispatch via the cached ``CompiledFunction``.

    A ``specialization_key`` keeps one ``CompiledFunction`` per key, for a launcher
    whose arguments specialize differently from call to call (``_arg_signatures``).

    A failed cold compile can leave an MLIR ``Context`` open on the stack; unwind
    it before re-raising so the next attempt starts clean.
    """
    if specialization_key is None:
        cf = getattr(exe, "_cf", None)
    else:
        cf = getattr(exe, "_cf_by_specialization", {}).get(specialization_key)
    if cf is not None:
        cf(*args)
        return
    try:
        cf = flyc.compile(exe, *args)
    except Exception:
        try:
            while ir.Context.current is not None:
                ir.Context.current.__exit__(None, None, None)
        except Exception:
            pass
        raise
    if specialization_key is None:
        exe._cf = cf
    else:
        if not hasattr(exe, "_cf_by_specialization"):
            exe._cf_by_specialization = {}
        exe._cf_by_specialization[specialization_key] = cf


def _preload_compiled(exe, *args):
    """Compile ``exe`` for ``args`` without dispatching its GPU kernels; returns ``None``.

    ``_compile_only`` skips execution for this call alone. Setting the
    process-wide ``COMPILE_ONLY`` flag instead would also suppress launches made
    concurrently by other threads. The first real launch reuses the in-memory
    compile cache.
    """
    return exe._compile_only(*args)


def _to_raw(v):
    """Convert ArithValue / Numeric (Int32, Boolean, …) to raw ir.Value."""
    if isinstance(v, ir.Value):
        return v
    if hasattr(v, "ir_value"):
        return _to_raw(v.ir_value())
    return ir.Value._CAPICreate(v._CAPIPtr)


def get_dtype_str(dtype):
    if dtype == torch.float:
        return "f32"
    elif dtype == torch.half:
        return "f16"
    elif dtype == torch.bfloat16:
        return "bf16"


def ptr_rsrc(ptr, num_records_bytes=None):
    """Buffer resource over an fx pointer, with an optional byte OOB bound."""
    return buffer_ops.create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(ptr)), num_records_bytes=num_records_bytes)


def buf_base_i64(base):
    """Address of an fx pointer, tensor/memref, or integer byte address."""
    raw = extract_to_ir_values(base)[0]
    if str(raw.type).startswith(("!fly.ptr", "!llvm.ptr")):
        return fx.Int64(fx.ptrtoint(base))
    if isinstance(raw.type, (ir.IntegerType, ir.IndexType)):
        return fx.Int64(base)
    aligned = fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr<1>"), raw)
    return fx.Int64(llvm.PtrToIntOp(T.i64, aligned).result)


class TensorView:
    def __init__(self, dtype, shape, stride, base_offset, load_impl, store_impl):
        self.dtype = dtype
        self.shape = shape
        if stride is None:
            self.stride = tuple(
                (
                    np.cumprod(shape[::-1])[::-1].tolist()
                    + [
                        1,
                    ]
                )[1:]
            )
        else:
            self.stride = stride
        self.base_offset = base_offset
        self.load_impl = load_impl
        self.store_impl = store_impl

    def _linear_offset(self, idxs):
        slice_shape = []
        slice_stride = []
        d_offset = self.base_offset
        for i in range_constexpr(len(idxs)):
            md_id = idxs[i]
            if md_id is None:
                slice_shape.append(self.shape[i])
                slice_stride.append(self.stride[i])
            elif isinstance(md_id, int):
                d_offset = d_offset + md_id * self.stride[i]
            else:
                d_offset = d_offset + md_id * self.stride[i]
        if len(slice_shape) > 0:
            return d_offset, tuple(slice_shape), tuple(slice_stride)
        else:
            return (d_offset,)

    def _lazy_init(self):
        pass

    def __repr__(self):
        return f"TensorView(offset={self.base_offset}, shape={self.shape}, stride={self.stride}, dtype={self.dtype})"

    def __getitem__(self, idxs):
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        offset = self._linear_offset(idxs)
        if len(offset) == 1:
            return self.load_impl(offset[0])
        else:
            return TensorView(
                self.dtype,
                offset[1],
                offset[2],
                offset[0],
                self.load_impl,
                self.store_impl,
            )

    def __setitem__(self, idxs, value):
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        offset = self._linear_offset(idxs)
        assert len(offset) == 1
        self.store_impl(offset[0], value)

    def vec_load(self, idxs, vec_size):
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        offset = self._linear_offset(idxs)
        assert len(offset) == 1
        return self.load_impl(offset[0], vec_size=vec_size)

    def vec_store(self, idxs, value, vec_size):
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        offset = self._linear_offset(idxs)
        assert len(offset) == 1
        self.store_impl(offset[0], value, vec_size=vec_size)

    def linear_offset(self, idxs):
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        offset = self._linear_offset(idxs)
        assert len(offset) == 1
        return offset[0]

    def local_tile(self, tile_shape, tile_idxs):
        d_offset = self.base_offset
        stride = []
        for i in range_constexpr(len(tile_idxs)):
            d_offset = d_offset + tile_idxs[i] * tile_shape[i] * self.stride[i]
            stride.append(self.stride[i])
        return TensorView(
            self.dtype,
            tile_shape,
            tuple(stride),
            d_offset,
            self.load_impl,
            self.store_impl,
        )

    def copy_(self, src_tensor, thread_layout, value_layout, thread_idxs, vec_size):
        src_tensor._lazy_init()
        ndim = len(thread_layout)
        src_offset = src_tensor.base_offset
        dst_offset = self.base_offset
        for d in range_constexpr(ndim):
            src_offset = src_offset + thread_idxs[d] * value_layout[d] * src_tensor.stride[d]
            dst_offset = dst_offset + thread_idxs[d] * value_layout[d] * self.stride[d]
        value_layout_v = value_layout[:-1] + (value_layout[-1] // vec_size,)
        coords = tuple(product(*(range_constexpr(s) for s in value_layout_v)))
        for coord in coords:
            src_vec_offset = src_offset
            dst_vec_offset = dst_offset
            for d in range_constexpr(len(coord)):
                if d == len(coord) - 1:
                    src_vec_offset = src_vec_offset + coord[d] * src_tensor.stride[d] * vec_size
                    dst_vec_offset = dst_vec_offset + coord[d] * self.stride[d] * vec_size
                else:
                    src_vec_offset = src_vec_offset + coord[d] * src_tensor.stride[d]
                    dst_vec_offset = dst_vec_offset + coord[d] * self.stride[d]
            value = src_tensor.load_impl(src_vec_offset, vec_size=vec_size)
            self.store_impl(dst_vec_offset, value, vec_size=vec_size)


class TensorBase(ABC):
    def __init__(self, dtype, shape, stride=None, base_offset=0):
        self.tensor_view = None
        self.dtype = dtype
        self.shape = shape
        self.stride = stride
        self.base_offset = base_offset

    @abstractmethod
    def load(self, offset):
        return None

    @abstractmethod
    def store(self, offset, value):
        pass

    def _lazy_init(self):
        if self.tensor_view is None:
            self.tensor_view = TensorView(
                self.dtype,
                self.shape,
                self.stride,
                self.base_offset,
                self.load,
                self.store,
            )
            self.stride = self.tensor_view.stride
            self.load_impl = self.tensor_view.load_impl
            self.store_impl = self.tensor_view.store_impl

    def __repr__(self):
        self._lazy_init()
        return self.tensor_view.__repr__()

    def __getitem__(self, idxs):
        self._lazy_init()
        return self.tensor_view[idxs]

    def __setitem__(self, idxs, value):
        self._lazy_init()
        self.tensor_view[idxs] = value

    def vec_load(self, idxs, vec_size):
        self._lazy_init()
        return self.tensor_view.vec_load(idxs, vec_size)

    def vec_store(self, idxs, value, vec_size):
        self._lazy_init()
        self.tensor_view.vec_store(idxs, value, vec_size)

    def linear_offset(self, idxs):
        self._lazy_init()
        return self.tensor_view.linear_offset(idxs)

    def local_tile(self, tile_shape, tile_idxs):
        self._lazy_init()
        return self.tensor_view.local_tile(tile_shape, tile_idxs)

    def copy_(self, src_tensor, thread_layout, value_layout, thread_idxs, vec_size):
        self._lazy_init()
        self.tensor_view.copy_(src_tensor, thread_layout, value_layout, thread_idxs, vec_size)


class TorchTensor(TensorBase):
    def __init__(self, torch_tensor, dtype, shape, stride=None, base_offset=0):
        super().__init__(dtype, shape, stride, base_offset)
        self.torch_tensor = torch_tensor

    def load(self, offset, vec_size=1):
        return self.torch_tensor.view(-1)[offset : offset + vec_size]

    def store(self, offset, value, vec_size=1):
        self.torch_tensor.view(-1)[offset : offset + vec_size] = value


class GTensor(TensorBase):
    def __init__(
        self,
        memref,
        dtype,
        shape,
        stride=None,
        base_offset=0,
        cache_modifier=0,
        static_bytes_offset_i64=None,
    ):
        super().__init__(dtype, shape, stride, base_offset)
        if static_bytes_offset_i64 is None:
            self.rsrc = buffer_ops.create_buffer_resource(memref, max_size=True)
        else:
            array_base_i64 = buf_base_i64(memref) + fx.Int64(static_bytes_offset_i64)
            self.rsrc = buffer_ops.create_buffer_resource_from_addr(array_base_i64)
        self.cache_modifier = cache_modifier

    def load(self, offset, vec_size=1):
        return buffer_ops.buffer_load(self.rsrc, offset, vec_width=vec_size, dtype=self.dtype)

    def store(self, offset, value, vec_size=1):
        buffer_ops.buffer_store(value, self.rsrc, offset, cache_modifier=self.cache_modifier)


class STensor(TensorBase):
    def __init__(self, memptr, dtype, shape, stride=None, base_offset=0):
        super().__init__(dtype, shape, stride, base_offset)
        self.memptr = memptr.get()

    def load(self, offset, vec_size=1):
        vec_t = T.vec(vec_size, self.dtype)
        x = fx.Vector.load(vec_t, self.memptr, [offset])
        if vec_size > 1:
            return x
        else:
            x = x[0]
            return x

    def store(self, offset, value, vec_size=1):
        if vec_size > 1:
            fx.Vector(value).store(self.memptr, [offset], alignment=16)
        else:
            vec = fx.Vector.from_elements([value], fx.Numeric.from_ir_type(self.dtype))
            vec.store(self.memptr, [offset], alignment=16)
