# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Second-stage kernel for split-K conv3d: combine the per-split partial sums into y.

When the conv output is small, the implicit-GEMM kernel (``conv3d_implicit_gfx950``)
has too few output tiles to fill the GPU, so ``conv3d_implicit`` splits its
reduction axis (C * KT * KH * KW) into ``splitk`` chunks and runs one block per
chunk. Each split writes its fp32 partial result, already in the final NCDHW or
NDHWC order, into its own slice of a ``(splitk, *y.shape)`` workspace.

This module provides the follow-up elementwise kernel, launched by
``conv3d_implicit`` right after the GEMM: for every output element it sums the
``splitk`` partials, adds the bias, casts to bf16 and stores into y. Because each
split owns a separate slice, the workspace needs no zeroing and no atomics.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr

from .conv3d_gfx950_utils import (
    BF16_BYTES,
    CONV_COMPILE_HINTS,
    OOB_SENTINEL_ELEM,
    SPLITK_OOB_ELEM,
    _as_stream,
    flat_buffer_view,
)

# Small blocks and four outputs a thread: y is often small (that is when K gets
# split), and every split's load should still have a CU of its own to wait on.
RED_THREADS = 64
# Outputs per thread: one 16-byte fp32 load per split, one 8-byte bf16 store.
RED_VEC = 4


@functools.lru_cache(maxsize=256)
def compile_splitk_reduce(splitk, k, out_ndhwc, has_bias, y_elems, dhw):
    """Reduce a ``(splitk, y_elems)`` fp32 workspace into bf16 y.

    ``y_elems`` and ``dhw`` are runtime operands; ``dhw`` locates an element's
    channel in NCDHW, where it is ``(i // dhw) % k`` (NDHWC: ``i % k``).
    """
    per_block = RED_VEC * RED_THREADS
    elem_ty = fx.BFloat16

    @flyc.kernel(known_block_size=[RED_THREADS, 1, 1])
    def splitk_reduce_kernel(y: fx.Tensor, ws: fx.Tensor, bias: fx.Tensor, n_elems: fx.Int32, dhw_rt: fx.Int32):
        ws_div = flat_buffer_view(fx.get_iter(ws), n_elems * splitk, n_elems * (splitk * 4))
        y_div = flat_buffer_view(fx.get_iter(y), n_elems, n_elems * BF16_BYTES)
        ws_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        ws_vec_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        ws_reg = fx.make_rmem_tensor(1, fx.Float32)
        # One register per split, so every split's load is in flight before the sum.
        ws_vec_regs = [fx.make_rmem_tensor(RED_VEC, fx.Float32) for _ in range_constexpr(splitk)]
        y_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), elem_ty)
        y_vec_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), elem_ty)
        y_reg = fx.make_rmem_tensor(1, elem_ty)
        y_vec_reg = fx.make_rmem_tensor(RED_VEC, elem_ty)

        i0 = (fx.Int32(gpu.block_id("x")) * RED_THREADS + fx.Int32(gpu.thread_id("x"))) * RED_VEC

        def with_bias(vals):
            if const_expr(not has_bias):
                return vals
            b_div = flat_buffer_view(fx.get_iter(bias), k, k * 4)
            b_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            b_reg = fx.make_rmem_tensor(1, fx.Float32)
            out = []
            for j in range_constexpr(RED_VEC):
                i = i0 + j
                ch = (i % k) if const_expr(out_ndhwc) else ((i // dhw_rt) % k)
                fx.copy(b_atom, fx.slice(b_div, (None, ch)), b_reg)
                out.append(vals[j] + fx.Float32(fx.memref_load_vec(b_reg)[0]))
            return out

        if i0 + RED_VEC <= n_elems:
            for s in range_constexpr(splitk):
                fx.copy(ws_vec_atom, fx.slice(ws_div, (None, n_elems * s + i0)), ws_vec_regs[s])
            acc = [fx.Float32(0.0) for _ in range_constexpr(RED_VEC)]
            for s in range_constexpr(splitk):
                v = fx.memref_load_vec(ws_vec_regs[s])
                for e in range_constexpr(RED_VEC):
                    acc[e] = acc[e] + v[e]
            outs = [a.to(elem_ty) for a in with_bias(acc)]
            fx.memref_store_vec(fx.Vector.from_elements(outs, dtype=elem_ty), y_vec_reg)
            fx.copy(y_vec_atom, y_vec_reg, fx.slice(y_div, (None, i0)))
        else:
            # The ragged end of y: element by element, masked.
            acc = [fx.Float32(0.0) for _ in range_constexpr(RED_VEC)]
            for j in range_constexpr(RED_VEC):
                live = i0 + j < n_elems
                for s in range_constexpr(splitk):
                    off = live.select(n_elems * s + i0 + j, fx.Int32(SPLITK_OOB_ELEM))
                    fx.copy(ws_atom, fx.slice(ws_div, (None, off)), ws_reg)
                    acc[j] = acc[j] + fx.Float32(fx.memref_load_vec(ws_reg)[0])
            outs = with_bias(acc)
            for j in range_constexpr(RED_VEC):
                live = i0 + j < n_elems
                fx.memref_store_vec(fx.full(1, outs[j].to(elem_ty), elem_ty), y_reg)
                fx.copy(y_atom, y_reg, fx.slice(y_div, (None, live.select(i0 + j, fx.Int32(OOB_SENTINEL_ELEM)))))

    @flyc.jit
    def launch_splitk_reduce(
        y: fx.Tensor,
        ws: fx.Tensor,
        bias: fx.Tensor,
        n_elems: fx.Int32,
        dhw_rt: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        splitk_reduce_kernel(y, ws, bias, n_elems, dhw_rt).launch(
            grid=((n_elems + (per_block - 1)) // per_block, 1, 1),
            block=(RED_THREADS, 1, 1),
            stream=stream,
        )

    def _launch(y, ws, bias, stream=None):
        with CompilationContext.compile_hints(CONV_COMPILE_HINTS):
            return launch_splitk_reduce(y, ws, bias, y_elems, dhw, stream=_as_stream(stream))

    def _compile(y, ws, bias, stream=None):
        with CompilationContext.compile_hints(CONV_COMPILE_HINTS):
            return flyc.compile(launch_splitk_reduce, y, ws, bias, y_elems, dhw, _as_stream(stream))

    _launch.compile = _compile
    # Reachable from the object because the steady-state path calls the
    # compiled function directly; see ``conv3d_implicit._dispatch``.
    _launch.extra_args = (y_elems, dhw)
    return _launch
