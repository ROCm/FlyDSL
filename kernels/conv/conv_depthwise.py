# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Direct depthwise conv (C/groups == 1), bf16 in/out, fp32 accumulate.

A depthwise filter has one input channel per group, so the implicit GEMM would
pad it to the 8-wide gather vector and run an N=K/groups GEMM per group: nearly
all of its MFMA work and most of its input traffic is padding. This is a plain
stencil instead. Each thread owns ``DW_VEC`` consecutive outputs of one output
row, loads the input window they share once per filter row, and accumulates
from registers. Element strides are compile-time constants, so either layout
(NCDHW or NDHWC) is read and written in place.

Dispatch lives in ``conv3d_implicit.py``.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr

from .conv3d_gfx950_utils import (
    BF16_BYTES,
    CONV_COMPILE_HINTS,
    OOB_SENTINEL_BYTES,
    OOB_SENTINEL_ELEM,
    _as_stream,
    flat_buffer_view,
)

DW_THREADS = 256
DW_VEC = 8

# Unrolled filter taps per thread. Past this the trace (and the register file)
# grows with the filter; such a filter is no longer depthwise-shaped work anyway.
DW_MAX_TAPS = 343


def depthwise_supported(x_elems, y_elems, taps):
    """Whether the direct kernel addresses this problem through one buffer descriptor."""
    return (
        x_elems * BF16_BYTES < OOB_SENTINEL_BYTES and y_elems * BF16_BYTES < OOB_SENTINEL_BYTES and taps <= DW_MAX_TAPS
    )


@functools.lru_cache(maxsize=256)
def compile_conv_depthwise(
    n, k, mult, d, h, w, do, ho, wo, kt, kh, kw, stride, pad, dil, x_strides, y_strides, has_bias
):
    """Depthwise conv over (N, C, D, H, W) addressed by ``x_strides`` / ``y_strides``.

    ``mult`` is K / groups: output channel ``ko`` reads input channel ``ko // mult``.
    ``stride``, ``pad`` and ``dil`` are (t, h, w) triples.
    """
    st, sh, sw = stride
    pt, ph, pw = pad
    dt, dh, dw = dil
    sxn, sxc, sxd, sxh, sxw = x_strides
    syn, syc, syd, syh, syw = y_strides
    taps = kt * kh * kw
    # Contiguous tensors can have arbitrary strides on singleton dimensions.
    x_elems = n * (k // mult) * d * h * w
    y_elems = n * k * do * ho * wo

    segs = (wo + DW_VEC - 1) // DW_VEC
    rows = n * k * do * ho
    total = rows * segs
    grid_x = (total + DW_THREADS - 1) // DW_THREADS
    # Input elements one thread's DW_VEC outputs read per filter row.
    span = (DW_VEC - 1) * sw + (kw - 1) * dw + 1

    # Interior windows and full output runs move as 16-byte vectors; only
    # unit-stride W (NCDHW) has them contiguous.
    vec_in = sxw == 1
    vec_out = syw == 1
    chunks = (span + DW_VEC - 1) // DW_VEC

    elem_ty = fx.BFloat16

    @flyc.kernel(known_block_size=[DW_THREADS, 1, 1])
    def conv_depthwise_kernel(y: fx.Tensor, x: fx.Tensor, weight: fx.Tensor, bias: fx.Tensor):
        x_div = flat_buffer_view(fx.get_iter(x), x_elems, x_elems * BF16_BYTES)
        w_div = flat_buffer_view(fx.get_iter(weight), k * taps, k * taps * BF16_BYTES)
        y_div = flat_buffer_view(fx.get_iter(y), y_elems, y_elems * BF16_BYTES)
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), elem_ty)
        vec_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_ty)
        reg = fx.make_rmem_tensor(1, elem_ty)
        win_regs = [fx.make_rmem_tensor(DW_VEC, elem_ty) for _ in range_constexpr(chunks)]
        out_reg = fx.make_rmem_tensor(DW_VEC, elem_ty)
        sentinel = fx.Int32(OOB_SENTINEL_ELEM)

        def load(view, off):
            fx.copy(atom, fx.slice(view, (None, off)), reg)
            return fx.memref_load_vec(reg)[0]

        def store(off, value):
            fx.memref_store_vec(fx.full(1, value, elem_ty), reg)
            fx.copy(atom, reg, fx.slice(y_div, (None, off)))

        gid = fx.Int32(gpu.block_id("x")) * DW_THREADS + fx.Int32(gpu.thread_id("x"))
        seg = gid % segs
        row = gid // segs
        live = row < rows
        oh = row % ho
        rest = row // ho
        od = rest % do
        rest = rest // do
        ko = rest % k
        nb = rest // k

        wts = [load(w_div, ko * taps + t).to(fx.Float32) for t in range_constexpr(taps)]
        acc = [fx.Float32(0.0) for _ in range_constexpr(DW_VEC)]

        ow0 = seg * DW_VEC
        iw0 = ow0 * sw - pw
        x_base = nb * sxn + (ko // mult) * sxc
        for a in range_constexpr(kt):
            id_ = od * st + (a * dt - pt)
            ok_d = live & (id_ >= 0) & (id_ < d)
            for b in range_constexpr(kh):
                ih = oh * sh + (b * dh - ph)
                ok = ok_d & (ih >= 0) & (ih < h)
                row_base = x_base + id_ * sxd + ih * sxh

                def masked(j):
                    iw = iw0 + j
                    valid = ok & (iw >= 0) & (iw < w)
                    return load(x_div, valid.select(row_base + iw * sxw, sentinel))

                if const_expr(vec_in):
                    # Whole vectors, masked per element afterwards: a vector that
                    # straddles a row edge still reads memory inside x. Only one
                    # that leaves x itself (its first or last row) would come back
                    # zeroed whole, and that one takes the scalar path.
                    start = row_base + iw0
                    if (start >= 0) & (start + chunks * DW_VEC <= x_elems):
                        for q in range_constexpr(chunks):
                            fx.copy(vec_atom, fx.slice(x_div, (None, start + q * DW_VEC)), win_regs[q])
                    else:
                        for q in range_constexpr(chunks):
                            vals = [
                                masked(q * DW_VEC + e) if const_expr(q * DW_VEC + e < span) else fx.BFloat16(0.0)
                                for e in range_constexpr(DW_VEC)
                            ]
                            fx.memref_store_vec(fx.Vector.from_elements(vals, dtype=elem_ty), win_regs[q])
                    win = []
                    for q in range_constexpr(chunks):
                        vq = fx.memref_load_vec(win_regs[q])
                        for e in range_constexpr(min(DW_VEC, span - q * DW_VEC)):
                            iw = iw0 + (q * DW_VEC + e)
                            valid = ok & (iw >= 0) & (iw < w)
                            win.append(valid.select(vq[e].to(fx.Float32), fx.Float32(0.0)))
                else:
                    win = [masked(j).to(fx.Float32) for j in range_constexpr(span)]
                for c in range_constexpr(kw):
                    wv = wts[(a * kh + b) * kw + c]
                    for v in range_constexpr(DW_VEC):
                        acc[v] = acc[v] + win[v * sw + c * dw] * wv

        if const_expr(has_bias):
            b_div = flat_buffer_view(fx.get_iter(bias), k, k * 4)
            b_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            b_reg = fx.make_rmem_tensor(1, fx.Float32)
            fx.copy(b_atom, fx.slice(b_div, (None, ko)), b_reg)
            bv = fx.Float32(fx.memref_load_vec(b_reg)[0])
            acc = [a_ + bv for a_ in acc]

        outs = [a_.to(elem_ty) for a_ in acc]
        y_base = nb * syn + ko * syc + od * syd + oh * syh

        def store_masked():
            for v in range_constexpr(DW_VEC):
                ow = ow0 + v
                store((live & (ow < wo)).select(y_base + ow * syw, sentinel), outs[v])

        if const_expr(vec_out):
            if live & (ow0 + DW_VEC <= wo):
                fx.memref_store_vec(fx.Vector.from_elements(outs, dtype=elem_ty), out_reg)
                fx.copy(vec_atom, out_reg, fx.slice(y_div, (None, y_base + ow0)))
            else:
                store_masked()
        else:
            store_masked()

    @flyc.jit
    def launch_depthwise(
        y: fx.Tensor,
        x: fx.Tensor,
        weight: fx.Tensor,
        bias: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        conv_depthwise_kernel(y, x, weight, bias).launch(
            grid=(grid_x, 1, 1),
            block=(DW_THREADS, 1, 1),
            stream=stream,
        )

    def _launch(y, x, weight, bias, stream=None):
        with CompilationContext.compile_hints(CONV_COMPILE_HINTS):
            return launch_depthwise(y, x, weight, bias, stream=_as_stream(stream))

    def _compile(y, x, weight, bias, stream=None):
        with CompilationContext.compile_hints(CONV_COMPILE_HINTS):
            return flyc.compile(launch_depthwise, y, x, weight, bias, _as_stream(stream))

    _launch.compile = _compile
    _launch.extra_args = ()
    return _launch
