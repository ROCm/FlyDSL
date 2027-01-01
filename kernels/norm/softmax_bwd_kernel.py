# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Softmax backward kernel builder using the @flyc.kernel API.

dx_i = y_i * (dy_i - sum_j(dy_j * y_j))

One block per row, fp32 dot accumulation. Two passes: the first accumulates the
row dot product, the second applies the elementwise correction.

Unlike the forward kernel, backward needs *two* operands live across the block
reduction. They are register-buffered in their native storage dtype (using
hardware ``dot2`` on 16-bit dtypes where available so Pass 1 does not widen to
fp32 and trigger cross-barrier CSE spills). Rows that exceed the 128-VGPR
residency budget re-load one or both operands in the second pass instead.

Two paths:
  - Fast path (N % tile_cols == 0): 128-bit vectorised access.
  - Generic path (arbitrary N): scalar access with masking.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr.rocdl.experimental.inst import cdna3 as _cdna3
from flydsl.expr.rocdl.experimental.inst import cdna4 as _cdna4
from flydsl.expr.typing import ReductionOp, full
from flydsl.runtime.device import get_rocm_arch
from kernels.common.kernels_common import dtype_to_elem_type, get_warp_size

KERNEL_NAME = "softmax_bwd_kernel"

BLOCK_THREADS = 256
WIDE_BLOCK_THREADS = 512
WARP_SIZE = get_warp_size()

# Keep resident operand buffers within 128 VGPRs/thread so <=512 threads/block
# (<=2 waves/SIMD on CDNA) stay under 256 VGPRs/wave with zero scratch spills.
MAX_PACKED_BOTH_TILES = 16
MAX_UNPACKED_BOTH_TILES = 8

# CDNA4 LLC is 256 MiB: stream loads (nt) past 1.125x LLC, and always stream write-only DX.
_LLC_BYTES = 256 * 1024 * 1024
_NT_READ_MIN_BYTES = _LLC_BYTES * 9 // 8


def _select_block_threads(N: int, dtype_str: str) -> int:
    vec_width = 128 // (32 if dtype_str == "f32" else 16)
    # 512 threads halves per-thread tiles while staying at <=2 waves/SIMD (256 VGPRs/wave).
    if N >= 8192 and N % (WIDE_BLOCK_THREADS * vec_width) == 0:
        return WIDE_BLOCK_THREADS
    return BLOCK_THREADS


def _dot2_flags(dtype_str: str, arch: str) -> tuple[bool, bool]:
    chip = arch.split("-", 1)[0]
    use_dot2_bf16 = dtype_str == "bf16" and chip in _cdna4.V_DOT2_F32_BF16.arches
    use_dot2_f16 = dtype_str == "f16" and chip in _cdna3.V_DOT2_F32_F16.arches
    return use_dot2_bf16, use_dot2_f16


def softmax_bwd_buffered_operands(N: int, dtype_str: str, arch: str | None = None) -> int:
    """How many of (DY, Y) stay register-resident across the block reduction.

    2 -> ideal 3-unit traffic; 1 -> DY re-read (4 units); 0 -> both re-read
    (5 units), which is also what the generic scalar path does.

    Exposed so the dispatch thresholds can be asserted without a GPU, mirroring
    ``is_rmsnorm_bwd_two_stage_vec_config`` in ``rmsnorm_bwd_kernel.py``.
    """
    vec_width = 128 // (32 if dtype_str == "f32" else 16)
    block_threads = _select_block_threads(N, dtype_str)
    tile_cols = block_threads * vec_width
    if N < tile_cols or N % tile_cols != 0:
        return 0
    if arch is None:
        try:
            arch = str(get_rocm_arch())
        except RuntimeError:
            arch = ""
    use_dot2_bf16, use_dot2_f16 = _dot2_flags(dtype_str, arch)
    # Packed 4-VGPR tiles (dot2 16-bit or f32) fit 16 both-resident tiles; non-dot2
    # 16-bit tiles widen to 8 VGPRs via cross-barrier CSE, halving the cap to 8.
    max_both_tiles = (
        MAX_PACKED_BOTH_TILES if (use_dot2_bf16 or use_dot2_f16 or dtype_str == "f32") else MAX_UNPACKED_BOTH_TILES
    )
    num_tiles = N // tile_cols
    if num_tiles <= max_both_tiles:
        return 2
    if num_tiles <= 2 * max_both_tiles:
        return 1
    return 0


def build_softmax_bwd_module(N: int, dtype_str: str = "f32", _force_in_nt: bool | None = None):
    elem_bits = 32 if dtype_str == "f32" else 16
    # BufferCopy128b moves one 128-bit transaction per lane, so the register
    # vector width must satisfy vec_width * elem_bits == 128 (8 for 16-bit, 4 for f32).
    vec_width = 128 // elem_bits
    arch = str(get_rocm_arch())
    is_gfx95 = arch.startswith("gfx95")
    use_dot2_bf16, use_dot2_f16 = _dot2_flags(dtype_str, arch)
    block_threads = _select_block_threads(N, dtype_str)
    tile_cols = block_threads * vec_width
    is_fast_path = N >= tile_cols and N % tile_cols == 0

    # Runtime m_in dispatch for input NT streaming on gfx95x vectorized paths.
    if is_gfx95 and is_fast_path and _force_in_nt is None:
        cached_in_launch = build_softmax_bwd_module(N, dtype_str, _force_in_nt=False)
        stream_in_launch = build_softmax_bwd_module(N, dtype_str, _force_in_nt=True)
        elem_bytes = elem_bits // 8
        nt_in_min_rows = _NT_READ_MIN_BYTES // (2 * N * elem_bytes)

        @flyc.jit
        def launch_softmax_bwd(
            DY: fx.Tensor,
            Y: fx.Tensor,
            DX: fx.Tensor,
            m_in: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            def _launch_stream():
                stream_in_launch(DY, Y, DX, m_in, stream)

            def _launch_cached():
                cached_in_launch(DY, Y, DX, m_in, stream)

            @flyc.jit
            def _dispatch():
                if m_in > fx.Int32(nt_in_min_rows):
                    _launch_stream()
                else:
                    _launch_cached()

            _dispatch()

        return launch_softmax_bwd

    in_cache_mod = 2 if (is_gfx95 and bool(_force_in_nt)) else 0
    out_cache_mod = 2 if (is_gfx95 and is_fast_path) else 0
    buffered = softmax_bwd_buffered_operands(N, dtype_str, arch=arch)
    _kernel_kwargs = {} if block_threads <= 256 else {"known_block_size": [block_threads, 1, 1]}

    BlockReduce = fx.coop.BlockReduce[fx.Float32, block_threads]
    SharedStorage = BlockReduce.SharedStorage

    @flyc.kernel(**_kernel_kwargs)
    def softmax_bwd_kernel(
        DY: fx.Tensor,
        Y: fx.Tensor,
        DX: fx.Tensor,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        elem_dtype = dtype_to_elem_type(dtype_str)
        fm_fast = arith.FastMathFlags.fast

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        c_zero_f = fx.Float32(0.0)

        # ── wave / block reduction (sum only) ─────────────────────────────

        def block_reduce_add(val):
            with fx.fastmath(fm_fast):
                return BlockReduce(val, fx.ReductionOp.ADD, storage=lds)

        DY_buf = fx.rocdl.make_buffer_tensor(DY)
        Y_buf = fx.rocdl.make_buffer_tensor(Y)
        DX_buf = fx.rocdl.make_buffer_tensor(DX)

        row_dy = fx.slice(DY_buf, (bid, None))
        row_y = fx.slice(Y_buf, (bid, None))
        row_dx = fx.slice(DX_buf, (bid, None))

        # ==================================================================
        # Fast path: N is a multiple of tile_cols
        # ==================================================================
        if const_expr(N >= tile_cols and N % tile_cols == 0):
            num_tiles = N // tile_cols
            # Three tiers by row width. Ideal traffic is 3 units (read Y, read
            # DY, write DX); each operand dropped from registers adds one more.
            #   both buffered  -> 3 units
            #   Y only         -> 4 units (DY re-read)
            #   neither        -> 5 units
            # Y alone at twice the cap costs the same registers as both operands
            # at the cap, so the middle tier is free in occupancy terms.
            buffer_dy = buffered == 2
            buffer_y = buffered >= 1

            dy_div = fx.logical_divide(row_dy, fx.make_layout(vec_width, 1))
            y_div = fx.logical_divide(row_y, fx.make_layout(vec_width, 1))
            dx_div = fx.logical_divide(row_dx, fx.make_layout(vec_width, 1))

            in_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(in_cache_mod), elem_bits)
            out_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(out_cache_mod), elem_bits)

            def _load_vec(div_tensor, idx):
                r = fx.make_rmem_tensor(vec_width, elem_dtype)
                fx.copy(in_copy_atom, fx.slice(div_tensor, (None, idx)), r)
                return fx.memref_load_vec(r)

            def _store_vec(val, div_tensor, idx):
                r = fx.make_rmem_tensor(vec_width, elem_dtype)
                fx.memref_store_vec(val, r)
                fx.copy(out_copy_atom, r, fx.slice(div_tensor, (None, idx)))

            def _accum_dot2(dot_op, dv, yv, acc0, acc1, acc2, acc3):
                return (
                    dot_op(dv.shuffle(dv, [0, 1]), yv.shuffle(yv, [0, 1]), acc0),
                    dot_op(dv.shuffle(dv, [2, 3]), yv.shuffle(yv, [2, 3]), acc1),
                    dot_op(dv.shuffle(dv, [4, 5]), yv.shuffle(yv, [4, 5]), acc2),
                    dot_op(dv.shuffle(dv, [6, 7]), yv.shuffle(yv, [6, 7]), acc3),
                )

            # 1. Load both operands and accumulate the row dot product in fp32.
            #    Hardware dot2 avoids fp32 widening in Pass 1 so CSE does not
            #    keep 8-VGPR fp32 copies live across BlockReduce.
            dy_buffer = []
            y_buffer = []
            use_dot2 = use_dot2_bf16 or use_dot2_f16

            if const_expr(buffer_dy):
                for tile_i in range_constexpr(num_tiles):
                    idx = tid + tile_i * block_threads
                    dy_buffer.append(_load_vec(dy_div, idx))
                    y_buffer.append(_load_vec(y_div, idx))
                if const_expr(use_dot2):
                    dot_op = _cdna4.V_DOT2_F32_BF16 if use_dot2_bf16 else _cdna3.V_DOT2_F32_F16
                    acc0 = acc1 = acc2 = acc3 = c_zero_f
                    for tile_i in range_constexpr(num_tiles):
                        acc0, acc1, acc2, acc3 = _accum_dot2(
                            dot_op, dy_buffer[tile_i], y_buffer[tile_i], acc0, acc1, acc2, acc3
                        )
                    thread_dot = (acc0 + acc1) + (acc2 + acc3)
                else:
                    thread_dot = c_zero_f
                    for tile_i in range_constexpr(num_tiles):
                        prod = dy_buffer[tile_i].to(fx.Float32) * y_buffer[tile_i].to(fx.Float32)
                        thread_dot = thread_dot + prod.reduce(ReductionOp.ADD, fastmath=fm_fast)
            else:
                if const_expr(use_dot2):
                    dot_op = _cdna4.V_DOT2_F32_BF16 if use_dot2_bf16 else _cdna3.V_DOT2_F32_F16
                    acc0 = acc1 = acc2 = acc3 = c_zero_f
                    for tile_i in range_constexpr(num_tiles):
                        idx = tid + tile_i * block_threads
                        dy_vec = _load_vec(dy_div, idx)
                        y_vec = _load_vec(y_div, idx)
                        if const_expr(buffer_y):
                            y_buffer.append(y_vec)
                        acc0, acc1, acc2, acc3 = _accum_dot2(dot_op, dy_vec, y_vec, acc0, acc1, acc2, acc3)
                    thread_dot = (acc0 + acc1) + (acc2 + acc3)
                else:
                    thread_dot = c_zero_f
                    for tile_i in range_constexpr(num_tiles):
                        idx = tid + tile_i * block_threads
                        dy_vec = _load_vec(dy_div, idx)
                        y_vec = _load_vec(y_div, idx)
                        if const_expr(buffer_y):
                            y_buffer.append(y_vec)
                        prod = dy_vec.to(fx.Float32) * y_vec.to(fx.Float32)
                        thread_dot = thread_dot + prod.reduce(ReductionOp.ADD, fastmath=fm_fast)

            dot = block_reduce_add(thread_dot)

            # 2. Apply dx = y * (dy - dot)
            for tile_i in range_constexpr(num_tiles):
                idx = tid + tile_i * block_threads
                if const_expr(buffer_dy):
                    dy_f = dy_buffer[tile_i].to(fx.Float32)
                else:
                    dy_f = _load_vec(dy_div, idx).to(fx.Float32)
                if const_expr(buffer_y):
                    y_f = y_buffer[tile_i].to(fx.Float32)
                else:
                    y_f = _load_vec(y_div, idx).to(fx.Float32)

                dx_vec = y_f * (dy_f - dot)
                out_e = dx_vec if dtype_str == "f32" else dx_vec.to(elem_dtype)
                _store_vec(out_e, dx_div, idx)

        else:
            # ==============================================================
            # Generic path: scalar for arbitrary N
            # ==============================================================
            copy_atom_s = fx.make_copy_atom(
                fx.rocdl.BufferCopy16b() if elem_bits <= 16 else fx.rocdl.BufferCopy32b(),
                elem_bits,
            )

            dy_div = fx.logical_divide(row_dy, fx.make_layout(1, 1))
            y_div = fx.logical_divide(row_y, fx.make_layout(1, 1))
            dx_div = fx.logical_divide(row_dx, fx.make_layout(1, 1))

            def _load_scalar(divided, index):
                view = fx.slice(divided, (None, index))
                r = fx.make_rmem_tensor(1, elem_dtype)
                fx.copy(copy_atom_s, view, r)
                return fx.memref_load_vec(r)[0]

            def _store_scalar(divided, index, val):
                r = fx.make_rmem_tensor(1, elem_dtype)
                ts = full(1, elem_dtype(val), elem_dtype)
                fx.memref_store_vec(ts, r)
                view = fx.slice(divided, (None, index))
                fx.copy(copy_atom_s, r, view)

            # 1. Load + dot. Out-of-range lanes contribute the additive
            #    identity so the reduction stays correct on the tail.
            row_buffer = []
            thread_dot = c_zero_f

            for base in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base
                is_valid = idx < N
                idx_safe = is_valid.select(idx, 0)

                dy_e = _load_scalar(dy_div, idx_safe)
                y_e = _load_scalar(y_div, idx_safe)
                dy_f = dy_e if dtype_str == "f32" else dy_e.to(fx.Float32)
                y_f = y_e if dtype_str == "f32" else y_e.to(fx.Float32)

                row_buffer.append((dy_f, y_f))
                thread_dot = thread_dot + is_valid.select(dy_f * y_f, c_zero_f)

            dot = block_reduce_add(thread_dot)

            # 2. Apply dx = y * (dy - dot)
            buf_idx = 0
            for base in range_constexpr(0, N, BLOCK_THREADS):
                idx = tid + base
                dy_f, y_f = row_buffer[buf_idx]
                buf_idx += 1
                if idx < N:
                    dx_val = y_f * (dy_f - dot)
                    out_e = dx_val if dtype_str == "f32" else dx_val.to(elem_dtype)
                    _store_scalar(dx_div, idx, out_e)

    @flyc.jit
    def launch_softmax_bwd(
        DY: fx.Tensor,
        Y: fx.Tensor,
        DX: fx.Tensor,
        m_in: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        launcher = softmax_bwd_kernel(DY, Y, DX)
        launcher.launch(
            grid=(m_in, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch_softmax_bwd
