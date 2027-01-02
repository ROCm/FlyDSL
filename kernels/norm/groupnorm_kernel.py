# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""GroupNorm (+ optional fused SiLU) kernel builder using the @flyc.kernel API.

GroupNorm(x)_{n, s, c} = ((x_{n, s, c} - mean_{n, g}) / sqrt(var_{n, g} + eps)) * gamma_c + beta_c
with g = c // (C // num_groups), optionally followed by SiLU(y) = y / (1 + exp(-y)).

Supports both channels-last (NDHWC / NHWC / NWC / channels_last, contiguous [N, HW, C])
and channels-first (NCDHW / NCHW / NCW / channels_first, contiguous [N, C, HW] as well
as zero-copy PyTorch memory_format=torch.channels_last / channels_last_3d tensors).
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, full
from flydsl.runtime.device import SMEM_CAPACITY_MAP, check_smem_capacity, get_rocm_arch, get_warp_size
from kernels.common.kernels_common import dtype_to_elem_type
from kernels.norm.rmsnorm_common import (
    EPS,
    load_vec,
    load_weight_vec,
    store_vec,
    to_elem_scalar,
    to_elem_vec,
    weight_vec_width,
)

try:
    import torch
except ImportError:
    torch = None

KERNEL_NAME = "groupnorm"

DEFAULT_BLOCK_THREADS = 256
MAX_VEC_BLOCK_THREADS = 512
_MAX_VIEW_ELEMS = 0x7FFFFFFF
_MAX_SPLIT_BYTES = 256 * 1024 * 1024
_MIN_SPLIT_BYTES = 64 * 1024
_SINGLE_LAUNCH_MAX_BYTES = 64 * 1024
_SINGLE_LAUNCH_L2_BLOCK_BYTES = 256 * 1024

_CHANNELS_LAST_LAYOUTS = ("NDHWC", "NHWC", "NWC", "CHANNELS_LAST")
_CHANNELS_FIRST_LAYOUTS = ("NCDHW", "NCHW", "NCW", "CHANNELS_FIRST")
_LAYOUT_EXPECTED_NDIM = {
    "NDHWC": 5,
    "NCDHW": 5,
    "NHWC": 4,
    "NCHW": 4,
    "NWC": 3,
    "NCW": 3,
}


@fx.struct
class WelfordState:
    mean: fx.Float32
    m2: fx.Float32
    count: fx.Float32


def _normalize_dtype_str(dtype_str: str) -> str:
    d = (dtype_str or "").strip().lower()
    if d in ("f32", "fp32"):
        return "f32"
    if d in ("f16", "fp16"):
        return "f16"
    if d == "bf16":
        return "bf16"
    raise ValueError(f"unsupported dtype_str: {dtype_str!r} (expected 'bf16', 'f16', or 'f32')")


def normalize_groupnorm_act(act: str | None) -> str:
    if act is None:
        return "none"
    a = act.strip().lower()
    if a in ("none", "identity", ""):
        return "none"
    if a in ("silu", "swish"):
        return "silu"
    raise ValueError(f"unsupported GroupNorm activation {act!r}; expected 'none' or 'silu' ('swish')")


def parse_groupnorm_layout(layout: str, ndim: int | None = None) -> bool:
    """Validate ``layout`` (and optional tensor rank) and return ``channels_last``."""
    if not isinstance(layout, str):
        raise ValueError(f"layout must be a string, got {layout!r}")
    norm = layout.strip().upper()
    if norm not in _CHANNELS_LAST_LAYOUTS and norm not in _CHANNELS_FIRST_LAYOUTS:
        valid = ("NCDHW", "NDHWC", "NCHW", "NHWC", "NCW", "NWC", "channels_first", "channels_last")
        raise ValueError(f"unsupported layout {layout!r}; expected one of {valid}")
    if ndim is not None:
        if ndim < 2:
            raise ValueError(f"GroupNorm expects input with at least 2 dimensions, got {ndim}D")
        expected_ndim = _LAYOUT_EXPECTED_NDIM.get(norm)
        if expected_ndim is not None and ndim != expected_ndim:
            raise ValueError(f"layout={layout!r} requires a {expected_ndim}D tensor, got {ndim}D")
    return norm in _CHANNELS_LAST_LAYOUTS


def _resolve_groupnorm_weight_dtype(dtype_str: str, weight_dtype_str: str | None = None) -> str:
    weight_dtype_str = dtype_str if weight_dtype_str is None else weight_dtype_str
    supported = dtype_str in ("f16", "bf16", "f32") and (
        weight_dtype_str == dtype_str or (dtype_str in ("f16", "bf16") and weight_dtype_str == "f32")
    )
    if not supported:
        raise ValueError(
            "GroupNorm supports matching activation/weight dtypes or "
            f"FP16/BF16 activations with FP32 weights, got {dtype_str}/{weight_dtype_str}"
        )
    return weight_dtype_str


def _align16(n_bytes: int) -> int:
    return ((n_bytes + 15) // 16) * 16


def _nhwc_shared_storage_bytes(block_threads: int, vec_width: int, c_vecs: int, num_groups: int) -> int:
    lds_elems = block_threads * vec_width
    pixels_per_step = block_threads // c_vecs
    return 2 * _align16(lds_elems * 4) + _align16(pixels_per_step * 4) + 2 * _align16(num_groups * 4)


def choose_nhwc_block_threads(
    C: int,
    dtype_str: str,
    warp_size: int | None = None,
    *,
    num_groups: int | None = None,
    smem_capacity: int | None = None,
) -> tuple[bool, int]:
    """Return ``(use_vec_nhwc, block_threads)`` for channels-last GroupNorm."""
    dtype_str = _normalize_dtype_str(dtype_str)
    elem_bytes = 4 if dtype_str == "f32" else 2
    vec_width = 16 // elem_bytes
    if warp_size is None:
        warp_size = get_warp_size()
    if smem_capacity is None:
        smem_capacity = SMEM_CAPACITY_MAP.get(get_rocm_arch(), 65536)
    if C <= 0 or C % vec_width != 0:
        return False, DEFAULT_BLOCK_THREADS
    g_eff = C if num_groups is None else int(num_groups)
    c_vecs = C // vec_width
    lcm_threads = math.lcm(c_vecs, warp_size)
    if lcm_threads > MAX_VEC_BLOCK_THREADS:
        return False, DEFAULT_BLOCK_THREADS
    mult = max(1, DEFAULT_BLOCK_THREADS // lcm_threads)
    block_threads = lcm_threads * mult
    if block_threads > MAX_VEC_BLOCK_THREADS:
        block_threads = lcm_threads
    while (
        block_threads > lcm_threads
        and _nhwc_shared_storage_bytes(block_threads, vec_width, c_vecs, g_eff) > smem_capacity
    ):
        block_threads -= lcm_threads
    if _nhwc_shared_storage_bytes(block_threads, vec_width, c_vecs, g_eff) > smem_capacity:
        return False, DEFAULT_BLOCK_THREADS
    return True, block_threads


def select_groupnorm_splits(
    N: int,
    HW: int,
    C: int,
    num_groups: int,
    dtype_str: str,
    *,
    channels_last: bool,
    num_cus: int = 256,
    warp_size: int | None = None,
    smem_capacity: int | None = None,
) -> int:
    """Choose the spatial split factor ``s_splits`` (``1`` uses the single-launch kernel)."""
    if N <= 0 or HW <= 1:
        return 1
    dtype_str = _normalize_dtype_str(dtype_str)
    elem_bytes = 4 if dtype_str == "f32" else 2
    use_vec_nhwc, _ = (
        choose_nhwc_block_threads(
            C,
            dtype_str,
            warp_size=warp_size,
            num_groups=num_groups,
            smem_capacity=smem_capacity,
        )
        if channels_last
        else (False, 256)
    )

    batch_item_bytes = HW * C * elem_bytes
    min_splits_mubuf = max(1, (batch_item_bytes + _MAX_SPLIT_BYTES - 1) // _MAX_SPLIT_BYTES)

    total_bytes = N * batch_item_bytes
    base_blocks = N if (channels_last and use_vec_nhwc) else (N * num_groups)
    bytes_per_base = batch_item_bytes if (channels_last and use_vec_nhwc) else (HW * (C // num_groups) * elem_bytes)

    if min_splits_mubuf == 1:
        if total_bytes <= _SINGLE_LAUNCH_MAX_BYTES:
            return 1
        if base_blocks >= num_cus * 2 and bytes_per_base <= _SINGLE_LAUNCH_L2_BLOCK_BYTES:
            return 1

    target_blocks = max(64, num_cus * 2)
    max_occ_cap = 512 if (channels_last and use_vec_nhwc) else 64
    occ_splits = min(max_occ_cap, max(1, (target_blocks + base_blocks - 1) // base_blocks))
    max_useful_splits = max(1, min(HW, bytes_per_base // _MIN_SPLIT_BYTES))
    return int(max(min_splits_mubuf, min(occ_splits, max_useful_splits)))


def _welford_merge_scalars(mean_a, m2_a, cnt_a, mean_b, m2_b, cnt_b):
    c_zero = fx.Float32(0.0)
    c_one = fx.Float32(1.0)
    a_empty = cnt_a <= c_zero
    b_empty = cnt_b <= c_zero
    cnt = cnt_a + cnt_b
    safe_cnt = (a_empty | b_empty).select(c_one, cnt)
    inv_cnt = c_one / safe_cnt
    delta = mean_b - mean_a
    merged_mean = mean_a + delta * (cnt_b * inv_cnt)
    merged_m2 = m2_a + m2_b + (delta * delta) * ((cnt_a * inv_cnt) * cnt_b)
    out_mean = a_empty.select(mean_b, b_empty.select(mean_a, merged_mean))
    out_m2 = a_empty.select(m2_b, b_empty.select(m2_a, merged_m2))
    out_cnt = a_empty.select(cnt_b, b_empty.select(cnt_a, cnt))
    return out_mean, out_m2, out_cnt


def _welford_combine(a, b):
    mean, m2, cnt = _welford_merge_scalars(a.mean, a.m2, a.count, b.mean, b.m2, b.count)
    return WelfordState(mean=mean, m2=m2, count=cnt)


_welford_combine.commutative = True


def build_groupnorm_module(
    C: int,
    num_groups: int,
    dtype_str: str,
    *,
    layout: str = "NDHWC",
    act: str = "none",
    has_weight: bool = True,
    has_bias: bool = True,
    weight_dtype_str: str | None = None,
    store_stats: bool = False,
    arch: str | None = None,
):
    """Build compiled single-launch and two-stage spatial-split GroupNorm launchers.

    ``C`` and ``num_groups`` are compile-time constants; batch size ``n_in``,
    spatial volume ``hw_in`` (product of D/H/W extents), and ``eps_val`` are runtime
    arguments so one compiled module serves arbitrary batch sizes, resolutions, and epsilons.
    """
    if C <= 0:
        raise ValueError(f"C must be > 0, got {C}")
    if num_groups <= 0 or C % num_groups != 0:
        raise ValueError(f"C={C} must be divisible by positive num_groups={num_groups}")

    channels_last = parse_groupnorm_layout(layout)
    dtype_str = _normalize_dtype_str(dtype_str)
    norm_w_dtype = None if weight_dtype_str is None else _normalize_dtype_str(weight_dtype_str)
    weight_dtype_str = _resolve_groupnorm_weight_dtype(dtype_str, norm_w_dtype)
    act = normalize_groupnorm_act(act)
    has_weight = bool(has_weight)
    has_bias = bool(has_bias)
    store_stats = bool(store_stats)
    use_silu = act == "silu"

    arch = (arch or get_rocm_arch()).lower()
    use_hw_cvt_bf16 = arch.startswith("gfx95")
    warp_size = get_warp_size(arch)
    smem_capacity = SMEM_CAPACITY_MAP.get(arch, 65536)

    G = int(num_groups)
    D = C // G
    is_f32 = dtype_str == "f32"
    elem_bytes = 4 if is_f32 else 2
    elem_bits = elem_bytes * 8
    vec_width = 16 // elem_bytes
    inv_vec_width = 1.0 / float(vec_width)
    vec_width_f = float(vec_width)
    d_float = float(D)

    weight_is_f32 = weight_dtype_str == "f32"
    weight_elem_bytes = 4 if weight_is_f32 else 2
    weight_elem_bits = weight_elem_bytes * 8
    affine_bytes = C * weight_elem_bytes
    if affine_bytes > 0x7FFFFFFF:
        raise ValueError(f"affine parameter bytes {affine_bytes} exceed 2 GiB MUBUF descriptor bound")
    w_vec_w = 4 if is_f32 else weight_vec_width(weight_dtype_str)

    use_vec_nhwc, block_threads = (
        choose_nhwc_block_threads(
            C,
            dtype_str,
            warp_size=warp_size,
            num_groups=G,
            smem_capacity=smem_capacity,
        )
        if channels_last
        else (False, DEFAULT_BLOCK_THREADS)
    )
    if use_vec_nhwc:
        check_smem_capacity(_nhwc_shared_storage_bytes(block_threads, vec_width, C // vec_width, G), arch)
    flat_wg_attr = {"rocdl.flat_work_group_size": f"{block_threads},{block_threads}"}

    fm_fast = arith.FastMathFlags.fast
    fm_silu = arith.FastMathFlags.afn | arith.FastMathFlags.arcp | arith.FastMathFlags.contract

    def _store_scalar(div1_tensor, is_f32_store: bool, s_dtype, index, val):
        if const_expr(is_f32_store):
            copy_atom_s = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
        else:
            copy_atom_s = fx.make_copy_atom(
                fx.rocdl.BufferCopy16b() if elem_bits <= 16 else fx.rocdl.BufferCopy32b(),
                elem_bits,
            )
        r = fx.make_rmem_tensor(1, s_dtype)
        fx.memref_store_vec(full(1, s_dtype(val), s_dtype), r)
        fx.copy(copy_atom_s, r, fx.slice(div1_tensor, (None, index)))

    def _make_div1_buf(ptr, num_records_bytes):
        buf = fx.rocdl.make_buffer_tensor(
            ptr.view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
            max_size=False,
            num_records_bytes=num_records_bytes,
        )
        return fx.logical_divide(buf, fx.make_layout(1, 1))

    def _apply_act(y):
        if const_expr(use_silu):
            c_one = fx.Float32(1.0)
            denom = fmath.exp(y * fx.Float32(-1.0), fastmath=fm_silu) + c_one
            with fx.fastmath(fm_silu):
                return y / denom
        return y

    def _f32_vec_to_elem(y_vec, elem_dtype):
        if const_expr(is_f32):
            return y_vec
        return to_elem_vec(dtype_str, elem_dtype, use_hw_cvt_bf16, y_vec)

    def _split_bounds(hw_i64, split_id_i32, s_splits_i32):
        s_splits_i64 = fx.Int64(s_splits_i32)
        split_i64 = fx.Int64(split_id_i32)
        raw_pps = (hw_i64 + s_splits_i64 - fx.Int64(1)) // s_splits_i64
        if const_expr(not channels_last):
            vw_i64 = fx.Int64(vec_width)
            pps = ((raw_pps + vw_i64 - fx.Int64(1)) // vw_i64) * vw_i64
        else:
            pps = raw_pps
        s_start = split_i64 * pps
        s_end_cand = s_start + pps
        s_end = (s_start < hw_i64).select((s_end_cand < hw_i64).select(s_end_cand, hw_i64), s_start)
        tile_pixels_i64 = s_end - s_start
        return s_start, tile_pixels_i64, fx.Int32(tile_pixels_i64)

    # =========================================================================
    # Path A: Vectorized Channels-Last [N, HW, C] (C % vec_width == 0)
    # =========================================================================
    if use_vec_nhwc:
        c_vecs = C // vec_width
        pixels_per_step = block_threads // c_vecs
        lds_elems = block_threads * vec_width

        @fx.struct
        class NHWCSharedStorage:
            s_mean: fx.Array[fx.Float32, lds_elems, 16]
            s_m2: fx.Array[fx.Float32, lds_elems, 16]
            s_cnt: fx.Array[fx.Float32, pixels_per_step, 16]
            s_group_mean: fx.Array[fx.Float32, G, 16]
            s_group_rstd: fx.Array[fx.Float32, G, 16]

        @flyc.jit
        def _nhwc_tile_welford_to_lds(Input, n_i32, hw_i64, s_start_i64, tile_pixels_i64, tile_pixels, tid, lds):
            elem_dtype = dtype_to_elem_type(dtype_str)
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)

            p_row = tid // c_vecs
            col_vec = tid % c_vecs

            base_elem_i64 = (fx.Int64(n_i32) * hw_i64 + s_start_i64) * fx.Int64(C)
            tile_bytes_i64 = tile_pixels_i64 * fx.Int64(C * elem_bytes)
            in_buf = fx.rocdl.make_buffer_tensor(
                (Input + base_elem_i64).view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
                max_size=False,
                num_records_bytes=tile_bytes_i64,
            )
            in_div = fx.logical_divide(in_buf, fx.make_layout(vec_width, 1))
            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)

            w_s1 = full(vec_width, c_zero_f, fx.Float32)
            w_s2 = full(vec_width, c_zero_f, fx.Float32)

            num_full_steps = tile_pixels // fx.Int32(pixels_per_step)
            has_first = p_row < tile_pixels
            oob_vec = tile_pixels * fx.Int32(c_vecs)
            first_vec_idx = has_first.select(p_row * fx.Int32(c_vecs) + col_vec, oob_vec)
            x0_e = load_vec(copy_atom, vec_width, elem_dtype, in_div, first_vec_idx)
            anchor_vec = x0_e if const_expr(is_f32) else x0_e.to(fx.Float32)

            rem_full = (num_full_steps > fx.Int32(1)).select(num_full_steps - fx.Int32(1), fx.Int32(0))
            unroll4_iters = rem_full // fx.Int32(4)
            for u_it in range(0, unroll4_iters):
                base_step = fx.Int32(1) + u_it * fx.Int32(4)
                xs = []
                for u in range_constexpr(4):
                    p_u = (base_step + fx.Int32(u)) * fx.Int32(pixels_per_step) + p_row
                    xs.append(load_vec(copy_atom, vec_width, elem_dtype, in_div, p_u * fx.Int32(c_vecs) + col_vec))
                for u in range_constexpr(4):
                    xu = xs[u] if const_expr(is_f32) else xs[u].to(fx.Float32)
                    du = xu - anchor_vec
                    w_s1 = w_s1 + du
                    w_s2 = w_s2 + du * du

            for step in range(fx.Int32(1) + unroll4_iters * fx.Int32(4), num_full_steps):
                p = step * fx.Int32(pixels_per_step) + p_row
                vec_idx = p * fx.Int32(c_vecs) + col_vec
                x_e = load_vec(copy_atom, vec_width, elem_dtype, in_div, vec_idx)
                x = x_e if const_expr(is_f32) else x_e.to(fx.Float32)
                d = x - anchor_vec
                w_s1 = w_s1 + d
                w_s2 = w_s2 + d * d

            tail_p = num_full_steps * fx.Int32(pixels_per_step) + p_row
            in_tail = (num_full_steps > fx.Int32(0)) & (tail_p < tile_pixels)
            tail_vec_idx = in_tail.select(tail_p * fx.Int32(c_vecs) + col_vec, oob_vec)
            x_tail_e = load_vec(copy_atom, vec_width, elem_dtype, in_div, tail_vec_idx)
            x_tail = x_tail_e if const_expr(is_f32) else x_tail_e.to(fx.Float32)
            d_tail = x_tail - anchor_vec
            w_s1 = in_tail.select(w_s1 + d_tail, w_s1)
            w_s2 = in_tail.select(w_s2 + d_tail * d_tail, w_s2)

            base_cnt = (num_full_steps > fx.Int32(0)).select(
                num_full_steps.to(fx.Float32),
                has_first.select(c_one_f, c_zero_f),
            )
            w_cnt = base_cnt + in_tail.select(c_one_f, c_zero_f)
            has_cnt = w_cnt > c_zero_f
            safe_w_cnt = has_cnt.select(w_cnt, c_one_f)
            mean_shift = w_s1 * (c_one_f / safe_w_cnt)
            zero_vec = full(vec_width, c_zero_f, fx.Float32)
            w_mean = has_cnt.select(anchor_vec + mean_shift, zero_vec)
            w_m2 = has_cnt.select(w_s2 - w_s1 * mean_shift, zero_vec)

            s_mean_v = lds.s_mean.view(fx.make_layout(lds_elems, 1))
            s_m2_v = lds.s_m2.view(fx.make_layout(lds_elems, 1))
            s_cnt_v = lds.s_cnt.view(fx.make_layout(pixels_per_step, 1))

            base_slot = tid * fx.Int32(vec_width)
            for k in range_constexpr(vec_width):
                fx.memref_store(w_mean[k], s_mean_v, base_slot + fx.Int32(k))
                fx.memref_store(w_m2[k], s_m2_v, base_slot + fx.Int32(k))
            if col_vec == fx.Int32(0):
                fx.memref_store(w_cnt, s_cnt_v, p_row)
            gpu.barrier()

            # Step A: fold pixels_per_step rows per channel c in [0, C) using anchored parallel variance.
            for c in range(tid, C, block_threads):
                anchor_c = fx.memref_load(s_mean_v, c)
                c_m2 = fx.memref_load(s_m2_v, c)
                c_cnt = fx.memref_load(s_cnt_v, fx.Int32(0))
                c_s1 = c_zero_f
                if const_expr(pixels_per_step > 1):
                    for p_i in range(1, pixels_per_step):
                        slot = p_i * fx.Int32(C) + c
                        b_mean = fx.memref_load(s_mean_v, slot)
                        b_m2 = fx.memref_load(s_m2_v, slot)
                        b_cnt = fx.memref_load(s_cnt_v, p_i)
                        dm = b_mean - anchor_c
                        c_s1 = c_s1 + b_cnt * dm
                        c_m2 = c_m2 + b_m2 + b_cnt * (dm * dm)
                        c_cnt = c_cnt + b_cnt
                safe_cc = (c_cnt > c_zero_f).select(c_cnt, c_one_f)
                c_shift = c_s1 / safe_cc
                c_mean = (c_cnt > c_zero_f).select(anchor_c + c_shift, c_zero_f)
                c_m2_out = (c_cnt > c_zero_f).select(c_m2 - c_s1 * c_shift, c_zero_f)
                fx.memref_store(c_mean, s_mean_v, c)
                fx.memref_store(c_m2_out, s_m2_v, c)
            gpu.barrier()

        @flyc.jit
        def _nhwc_channel_lds_to_group(g_idx, tile_pixels_f32, s_mean_v, s_m2_v):
            c_zero_f = fx.Float32(0.0)
            c0 = g_idx * fx.Int32(D)
            anchor_g = fx.memref_load(s_mean_v, c0)
            g_m2 = fx.memref_load(s_m2_v, c0)
            g_s1 = c_zero_f
            if const_expr(D > 1):
                for d_i in range(1, D):
                    cd = c0 + d_i
                    b_mean = fx.memref_load(s_mean_v, cd)
                    b_m2 = fx.memref_load(s_m2_v, cd)
                    dm = b_mean - anchor_g
                    g_s1 = g_s1 + tile_pixels_f32 * dm
                    g_m2 = g_m2 + b_m2 + tile_pixels_f32 * (dm * dm)
            g_cnt = tile_pixels_f32 * fx.Float32(d_float)
            has_g = g_cnt > c_zero_f
            safe_g = has_g.select(g_cnt, fx.Float32(1.0))
            g_shift = g_s1 / safe_g
            out_mean = has_g.select(anchor_g + g_shift, c_zero_f)
            out_m2 = has_g.select(g_m2 - g_s1 * g_shift, c_zero_f)
            return out_mean, out_m2, g_cnt

        @flyc.jit
        def _nhwc_apply_tile(
            Input, Gamma, Beta, Output, n_i32, hw_i64, s_start_i64, tile_pixels_i64, tile_pixels, tid, lds
        ):
            elem_dtype = dtype_to_elem_type(dtype_str)
            weight_elem_dtype = dtype_to_elem_type(weight_dtype_str)
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)

            p_row = tid // c_vecs
            col_vec = tid % c_vecs

            s_gmean_v = lds.s_group_mean.view(fx.make_layout(G, 1))
            s_grstd_v = lds.s_group_rstd.view(fx.make_layout(G, 1))

            if const_expr(D % vec_width == 0):
                vecs_per_group = D // vec_width
                g_id = col_vec // vecs_per_group
                mean_vec = full(vec_width, fx.memref_load(s_gmean_v, g_id), fx.Float32)
                rstd_vec = full(vec_width, fx.memref_load(s_grstd_v, g_id), fx.Float32)
            else:
                m_elems = []
                r_elems = []
                for k in range_constexpr(vec_width):
                    gk = (col_vec * fx.Int32(vec_width) + fx.Int32(k)) // fx.Int32(D)
                    m_elems.append(fx.memref_load(s_gmean_v, gk))
                    r_elems.append(fx.memref_load(s_grstd_v, gk))
                mean_vec = fx.Vector.from_elements(m_elems, fx.Float32)
                rstd_vec = fx.Vector.from_elements(r_elems, fx.Float32)

            weight_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), weight_elem_bits)
            if const_expr(has_weight):
                Gamma_buf = fx.rocdl.make_buffer_tensor(
                    Gamma.view(fx.make_layout(C, 1)), max_size=False, num_records_bytes=affine_bytes
                )
                gamma_div = fx.logical_divide(Gamma_buf, fx.make_layout(w_vec_w, 1))
                if const_expr(is_f32):
                    gamma_vec = load_vec(weight_atom, 4, fx.Float32, gamma_div, col_vec)
                else:
                    gamma_vec = load_weight_vec(weight_atom, weight_dtype_str, weight_elem_dtype, gamma_div, col_vec)
            else:
                gamma_vec = full(vec_width, c_one_f, fx.Float32)

            if const_expr(has_bias):
                Beta_buf = fx.rocdl.make_buffer_tensor(
                    Beta.view(fx.make_layout(C, 1)), max_size=False, num_records_bytes=affine_bytes
                )
                beta_div = fx.logical_divide(Beta_buf, fx.make_layout(w_vec_w, 1))
                if const_expr(is_f32):
                    beta_vec = load_vec(weight_atom, 4, fx.Float32, beta_div, col_vec)
                else:
                    beta_vec = load_weight_vec(weight_atom, weight_dtype_str, weight_elem_dtype, beta_div, col_vec)
            else:
                beta_vec = full(vec_width, c_zero_f, fx.Float32)

            scale_vec = rstd_vec * gamma_vec

            base_elem_i64 = (fx.Int64(n_i32) * hw_i64 + s_start_i64) * fx.Int64(C)
            tile_bytes_i64 = tile_pixels_i64 * fx.Int64(C * elem_bytes)
            in_buf = fx.rocdl.make_buffer_tensor(
                (Input + base_elem_i64).view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
                max_size=False,
                num_records_bytes=tile_bytes_i64,
            )
            out_buf = fx.rocdl.make_buffer_tensor(
                (Output + base_elem_i64).view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
                max_size=False,
                num_records_bytes=tile_bytes_i64,
            )
            in_div = fx.logical_divide(in_buf, fx.make_layout(vec_width, 1))
            out_div = fx.logical_divide(out_buf, fx.make_layout(vec_width, 1))
            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)

            num_full_steps = tile_pixels // fx.Int32(pixels_per_step)
            unroll4_apply = num_full_steps // fx.Int32(4)
            for u_it in range(0, unroll4_apply):
                base_step = u_it * fx.Int32(4)
                xs = []
                v_idxs = []
                for u in range_constexpr(4):
                    p_u = (base_step + fx.Int32(u)) * fx.Int32(pixels_per_step) + p_row
                    vi = p_u * fx.Int32(c_vecs) + col_vec
                    v_idxs.append(vi)
                    xs.append(load_vec(copy_atom, vec_width, elem_dtype, in_div, vi))
                for u in range_constexpr(4):
                    xu = xs[u] if const_expr(is_f32) else xs[u].to(fx.Float32)
                    yu = _apply_act((xu - mean_vec) * scale_vec + beta_vec)
                    store_vec(copy_atom, vec_width, elem_dtype, _f32_vec_to_elem(yu, elem_dtype), out_div, v_idxs[u])

            for step in range(unroll4_apply * fx.Int32(4), num_full_steps):
                p = step * fx.Int32(pixels_per_step) + p_row
                vec_idx = p * fx.Int32(c_vecs) + col_vec
                x_e = load_vec(copy_atom, vec_width, elem_dtype, in_div, vec_idx)
                x = x_e if const_expr(is_f32) else x_e.to(fx.Float32)
                y = _apply_act((x - mean_vec) * scale_vec + beta_vec)
                store_vec(copy_atom, vec_width, elem_dtype, _f32_vec_to_elem(y, elem_dtype), out_div, vec_idx)

            tail_p = num_full_steps * fx.Int32(pixels_per_step) + p_row
            if tail_p < tile_pixels:
                tail_vec_idx = tail_p * fx.Int32(c_vecs) + col_vec
                x_e = load_vec(copy_atom, vec_width, elem_dtype, in_div, tail_vec_idx)
                x = x_e if const_expr(is_f32) else x_e.to(fx.Float32)
                y = _apply_act((x - mean_vec) * scale_vec + beta_vec)
                store_vec(copy_atom, vec_width, elem_dtype, _f32_vec_to_elem(y, elem_dtype), out_div, tail_vec_idx)

        @flyc.kernel(known_block_size=[block_threads, 1, 1])
        def groupnorm_single_kernel(
            Input: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            Output: fx.Pointer,
            Mean: fx.Pointer,
            Rstd: fx.Pointer,
            n_in: fx.Int32,
            hw_in: fx.Int64,
            eps_val: fx.Float32,
        ):
            n_i32 = fx.block_idx.x
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(NHWCSharedStorage).peek()

            tile_pixels = fx.Int32(hw_in)
            _nhwc_tile_welford_to_lds(Input, n_i32, hw_in, fx.Int64(0), hw_in, tile_pixels, tid, lds)

            s_mean_v = lds.s_mean.view(fx.make_layout(lds_elems, 1))
            s_m2_v = lds.s_m2.view(fx.make_layout(lds_elems, 1))
            s_gmean_v = lds.s_group_mean.view(fx.make_layout(G, 1))
            s_grstd_v = lds.s_group_rstd.view(fx.make_layout(G, 1))

            tile_pixels_f = tile_pixels.to(fx.Float32)
            inv_group_elems = fx.Float32(1.0) / (tile_pixels_f * fx.Float32(d_float))
            if const_expr(store_stats):
                stats_bytes = fx.Int64(n_in) * fx.Int64(G * 4)
                mean_div1 = _make_div1_buf(Mean, stats_bytes)
                rstd_div1 = _make_div1_buf(Rstd, stats_bytes)

            for g in range(tid, G, block_threads):
                g_mean, g_m2, _ = _nhwc_channel_lds_to_group(g, tile_pixels_f, s_mean_v, s_m2_v)
                var = g_m2 * inv_group_elems
                var = (var < fx.Float32(0.0)).select(fx.Float32(0.0), var)
                g_rstd = fmath.rsqrt(var + eps_val, fastmath=fm_fast)
                fx.memref_store(g_mean, s_gmean_v, g)
                fx.memref_store(g_rstd, s_grstd_v, g)
                if const_expr(store_stats):
                    stat_idx = n_i32 * fx.Int32(G) + g
                    _store_scalar(mean_div1, True, fx.Float32, stat_idx, g_mean)
                    _store_scalar(rstd_div1, True, fx.Float32, stat_idx, g_rstd)
            gpu.barrier()

            _nhwc_apply_tile(Input, Gamma, Beta, Output, n_i32, hw_in, fx.Int64(0), hw_in, tile_pixels, tid, lds)

        @flyc.kernel(known_block_size=[block_threads, 1, 1])
        def groupnorm_stats_kernel(
            Input: fx.Pointer,
            Partials: fx.Pointer,
            n_in: fx.Int32,
            hw_in: fx.Int64,
            s_splits: fx.Int32,
        ):
            split_id = fx.block_idx.x
            n_i32 = fx.block_idx.y
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(NHWCSharedStorage).peek()

            s_start_i64, tile_pixels_i64, tile_pixels = _split_bounds(hw_in, split_id, s_splits)
            _nhwc_tile_welford_to_lds(Input, n_i32, hw_in, s_start_i64, tile_pixels_i64, tile_pixels, tid, lds)

            s_mean_v = lds.s_mean.view(fx.make_layout(lds_elems, 1))
            s_m2_v = lds.s_m2.view(fx.make_layout(lds_elems, 1))
            tile_pixels_f = tile_pixels.to(fx.Float32)

            part_bytes = fx.Int64(n_in) * fx.Int64(s_splits) * fx.Int64(G * 4 * 4)
            part_div1 = _make_div1_buf(Partials, part_bytes)
            part_base = (n_i32 * s_splits + split_id) * fx.Int32(G * 4)

            for g in range(tid, G, block_threads):
                g_mean, g_m2, g_cnt = _nhwc_channel_lds_to_group(g, tile_pixels_f, s_mean_v, s_m2_v)
                out_off = part_base + g * fx.Int32(4)
                _store_scalar(part_div1, True, fx.Float32, out_off, g_mean)
                _store_scalar(part_div1, True, fx.Float32, out_off + fx.Int32(1), g_m2)
                _store_scalar(part_div1, True, fx.Float32, out_off + fx.Int32(2), g_cnt)

        @flyc.kernel(known_block_size=[block_threads, 1, 1])
        def groupnorm_apply_kernel(
            Input: fx.Pointer,
            Partials: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            Output: fx.Pointer,
            Mean: fx.Pointer,
            Rstd: fx.Pointer,
            n_in: fx.Int32,
            hw_in: fx.Int64,
            s_splits: fx.Int32,
            eps_val: fx.Float32,
        ):
            split_id = fx.block_idx.x
            n_i32 = fx.block_idx.y
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(NHWCSharedStorage).peek()

            part_bytes = fx.Int64(n_in) * fx.Int64(s_splits) * fx.Int64(G * 4 * 4)
            part_buf = fx.rocdl.make_buffer_tensor(
                Partials.view(fx.make_layout(_MAX_VIEW_ELEMS, 1)), max_size=False, num_records_bytes=part_bytes
            )
            s_gmean_v = lds.s_group_mean.view(fx.make_layout(G, 1))
            s_grstd_v = lds.s_group_rstd.view(fx.make_layout(G, 1))

            if const_expr(store_stats):
                stats_bytes = fx.Int64(n_in) * fx.Int64(G * 4)
                mean_div1 = _make_div1_buf(Mean, stats_bytes)
                rstd_div1 = _make_div1_buf(Rstd, stats_bytes)

            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)
            n_part_base = n_i32 * s_splits * fx.Int32(G * 4)
            workers_per_g = max(1, min(16, block_threads // G))

            if const_expr(workers_per_g > 1):
                active_t = G * workers_per_g
                s_mean_v = lds.s_mean.view(fx.make_layout(lds_elems, 1))
                s_m2_v = lds.s_m2.view(fx.make_layout(lds_elems, 1))
                if tid < fx.Int32(active_t):
                    g_w = tid // fx.Int32(workers_per_g)
                    w_id = tid % fx.Int32(workers_per_g)
                    has_w0 = w_id < s_splits
                    off0 = has_w0.select(n_part_base + (w_id * fx.Int32(G) + g_w) * fx.Int32(4), fx.Int32(0))
                    anchor_w = has_w0.select(part_buf[off0], c_zero_f)
                    w_m2_acc = has_w0.select(part_buf[off0 + fx.Int32(1)], c_zero_f)
                    w_cnt_acc = has_w0.select(part_buf[off0 + fx.Int32(2)], c_zero_f)
                    w_s1_acc = c_zero_f
                    for sid in range(w_id + fx.Int32(workers_per_g), s_splits, workers_per_g):
                        off = n_part_base + (sid * fx.Int32(G) + g_w) * fx.Int32(4)
                        b_mean = part_buf[off]
                        b_m2 = part_buf[off + fx.Int32(1)]
                        b_cnt = part_buf[off + fx.Int32(2)]
                        dm = b_mean - anchor_w
                        w_s1_acc = w_s1_acc + b_cnt * dm
                        w_m2_acc = w_m2_acc + b_m2 + b_cnt * (dm * dm)
                        w_cnt_acc = w_cnt_acc + b_cnt
                    has_wc = w_cnt_acc > c_zero_f
                    safe_wc = has_wc.select(w_cnt_acc, c_one_f)
                    w_sh = w_s1_acc / safe_wc
                    fx.memref_store(has_wc.select(anchor_w + w_sh, c_zero_f), s_mean_v, tid)
                    fx.memref_store(has_wc.select(w_m2_acc - w_s1_acc * w_sh, c_zero_f), s_m2_v, tid)
                    fx.memref_store(w_cnt_acc, s_mean_v, fx.Int32(active_t) + tid)
                gpu.barrier()

                if tid < fx.Int32(G):
                    g = tid
                    base_w = g * fx.Int32(workers_per_g)
                    anchor_m = fx.memref_load(s_mean_v, base_w)
                    acc_m2 = fx.memref_load(s_m2_v, base_w)
                    acc_cnt = fx.memref_load(s_mean_v, fx.Int32(active_t) + base_w)
                    acc_s1 = c_zero_f
                    for wi in range(1, workers_per_g):
                        slot = base_w + wi
                        b_mean = fx.memref_load(s_mean_v, slot)
                        b_m2 = fx.memref_load(s_m2_v, slot)
                        b_cnt = fx.memref_load(s_mean_v, fx.Int32(active_t) + slot)
                        dm = b_mean - anchor_m
                        acc_s1 = acc_s1 + b_cnt * dm
                        acc_m2 = acc_m2 + b_m2 + b_cnt * (dm * dm)
                        acc_cnt = acc_cnt + b_cnt
                    safe_cnt = (acc_cnt > c_zero_f).select(acc_cnt, c_one_f)
                    inv_cnt = c_one_f / safe_cnt
                    m_shift = acc_s1 * inv_cnt
                    acc_mean = anchor_m + m_shift
                    final_m2 = acc_m2 - acc_s1 * m_shift
                    var = final_m2 * inv_cnt
                    var = (var < c_zero_f).select(c_zero_f, var)
                    g_rstd = fmath.rsqrt(var + eps_val, fastmath=fm_fast)
                    fx.memref_store(acc_mean, s_gmean_v, g)
                    fx.memref_store(g_rstd, s_grstd_v, g)
                    if const_expr(store_stats):
                        if split_id == fx.Int32(0):
                            stat_idx = n_i32 * fx.Int32(G) + g
                            _store_scalar(mean_div1, True, fx.Float32, stat_idx, acc_mean)
                            _store_scalar(rstd_div1, True, fx.Float32, stat_idx, g_rstd)
            else:
                for g in range(tid, G, block_threads):
                    off0 = n_part_base + g * fx.Int32(4)
                    anchor_m = part_buf[off0]
                    acc_m2 = part_buf[off0 + fx.Int32(1)]
                    acc_cnt = part_buf[off0 + fx.Int32(2)]
                    acc_s1 = c_zero_f
                    for sid in range(1, s_splits):
                        off = n_part_base + (sid * fx.Int32(G) + g) * fx.Int32(4)
                        b_mean = part_buf[off]
                        b_m2 = part_buf[off + fx.Int32(1)]
                        b_cnt = part_buf[off + fx.Int32(2)]
                        dm = b_mean - anchor_m
                        acc_s1 = acc_s1 + b_cnt * dm
                        acc_m2 = acc_m2 + b_m2 + b_cnt * (dm * dm)
                        acc_cnt = acc_cnt + b_cnt
                    safe_cnt = (acc_cnt > c_zero_f).select(acc_cnt, c_one_f)
                    inv_cnt = c_one_f / safe_cnt
                    m_shift = acc_s1 * inv_cnt
                    acc_mean = anchor_m + m_shift
                    final_m2 = acc_m2 - acc_s1 * m_shift
                    var = final_m2 * inv_cnt
                    var = (var < c_zero_f).select(c_zero_f, var)
                    g_rstd = fmath.rsqrt(var + eps_val, fastmath=fm_fast)
                    fx.memref_store(acc_mean, s_gmean_v, g)
                    fx.memref_store(g_rstd, s_grstd_v, g)
                    if const_expr(store_stats):
                        if split_id == fx.Int32(0):
                            stat_idx = n_i32 * fx.Int32(G) + g
                            _store_scalar(mean_div1, True, fx.Float32, stat_idx, acc_mean)
                            _store_scalar(rstd_div1, True, fx.Float32, stat_idx, g_rstd)
            gpu.barrier()

            s_start_i64, tile_pixels_i64, tile_pixels = _split_bounds(hw_in, split_id, s_splits)
            _nhwc_apply_tile(
                Input, Gamma, Beta, Output, n_i32, hw_in, s_start_i64, tile_pixels_i64, tile_pixels, tid, lds
            )

    # =========================================================================
    # Path B: Channels-First [N, C, HW] and Generic Arbitrary-C Channels-Last
    # =========================================================================
    else:
        BlockReduceWelford = fx.coop.BlockReduce[WelfordState, block_threads]
        RedStorage = BlockReduceWelford.SharedStorage

        @fx.struct
        class GroupSharedStorage:
            red: RedStorage

        @flyc.jit
        def _group_tile_welford(Input, ng_i32, hw_i64, s_start_i64, tile_pixels_i64, tile_pixels, tid, lds):
            elem_dtype = dtype_to_elem_type(dtype_str)
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)
            n_i32 = ng_i32 // fx.Int32(G)
            g_i32 = ng_i32 % fx.Int32(G)

            w_mean = c_zero_f
            w_m2 = c_zero_f
            w_cnt = c_zero_f

            if const_expr(not channels_last):
                copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
                plane_bytes_i64 = tile_pixels_i64 * fx.Int64(elem_bytes)
                tile_vecs = tile_pixels // fx.Int32(vec_width)
                tail_start = tile_vecs * fx.Int32(vec_width)
                c_base_i64 = fx.Int64(n_i32) * fx.Int64(C) + fx.Int64(g_i32 * fx.Int32(D))

                for d in range(0, D):
                    plane_base_i64 = (c_base_i64 + fx.Int64(d)) * hw_i64 + s_start_i64
                    plane_buf = fx.rocdl.make_buffer_tensor(
                        (Input + plane_base_i64).view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
                        max_size=False,
                        num_records_bytes=plane_bytes_i64,
                    )
                    plane_div = fx.logical_divide(plane_buf, fx.make_layout(vec_width, 1))
                    for vec_idx in range(tid, tile_vecs, block_threads):
                        x_e = load_vec(copy_atom, vec_width, elem_dtype, plane_div, vec_idx)
                        x = x_e if const_expr(is_f32) else x_e.to(fx.Float32)
                        v_mean = x.reduce(ReductionOp.ADD, fastmath=fm_fast) * fx.Float32(inv_vec_width)
                        diff = x - v_mean
                        v_m2 = (diff * diff).reduce(ReductionOp.ADD, fastmath=fm_fast)
                        w_mean, w_m2, w_cnt = _welford_merge_scalars(
                            w_mean, w_m2, w_cnt, v_mean, v_m2, fx.Float32(vec_width_f)
                        )
                    tail_idx = tail_start + tid
                    if tail_idx < tile_pixels:
                        x_s = plane_buf[tail_idx]
                        xf = x_s if const_expr(is_f32) else x_s.to(fx.Float32)
                        w_mean, w_m2, w_cnt = _welford_merge_scalars(w_mean, w_m2, w_cnt, xf, c_zero_f, c_one_f)
            else:
                base_elem_i64 = (fx.Int64(n_i32) * hw_i64 + s_start_i64) * fx.Int64(C)
                tile_bytes_i64 = tile_pixels_i64 * fx.Int64(C * elem_bytes)
                in_buf = fx.rocdl.make_buffer_tensor(
                    (Input + base_elem_i64).view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
                    max_size=False,
                    num_records_bytes=tile_bytes_i64,
                )
                total_group_elems = tile_pixels * fx.Int32(D)
                g_col_base = g_i32 * fx.Int32(D)
                for idx in range(tid, total_group_elems, block_threads):
                    p = idx // fx.Int32(D)
                    d = idx % fx.Int32(D)
                    x_s = in_buf[p * fx.Int32(C) + g_col_base + d]
                    xf = x_s if const_expr(is_f32) else x_s.to(fx.Float32)
                    w_cnt = w_cnt + c_one_f
                    inv_c = c_one_f / w_cnt
                    delta = xf - w_mean
                    w_mean = w_mean + delta * inv_c
                    w_m2 = w_m2 + delta * (xf - w_mean)

            return BlockReduceWelford(
                WelfordState(mean=w_mean, m2=w_m2, count=w_cnt), _welford_combine, storage=lds.red
            )

        @flyc.jit
        def _group_apply_tile(
            Input,
            Gamma,
            Beta,
            Output,
            ng_i32,
            hw_i64,
            s_start_i64,
            tile_pixels_i64,
            tile_pixels,
            g_mean,
            g_rstd,
            tid,
        ):
            elem_dtype = dtype_to_elem_type(dtype_str)
            c_zero_f = fx.Float32(0.0)
            c_one_f = fx.Float32(1.0)
            n_i32 = ng_i32 // fx.Int32(G)
            g_i32 = ng_i32 % fx.Int32(G)

            if const_expr(has_weight):
                Gamma_buf = fx.rocdl.make_buffer_tensor(
                    Gamma.view(fx.make_layout(C, 1)), max_size=False, num_records_bytes=affine_bytes
                )
            if const_expr(has_bias):
                Beta_buf = fx.rocdl.make_buffer_tensor(
                    Beta.view(fx.make_layout(C, 1)), max_size=False, num_records_bytes=affine_bytes
                )

            if const_expr(not channels_last):
                copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
                plane_bytes_i64 = tile_pixels_i64 * fx.Int64(elem_bytes)
                tile_vecs = tile_pixels // fx.Int32(vec_width)
                tail_start = tile_vecs * fx.Int32(vec_width)
                c_base = g_i32 * fx.Int32(D)
                c_base_i64 = fx.Int64(n_i32) * fx.Int64(C) + fx.Int64(c_base)

                for d in range(0, D):
                    c_idx = c_base + d
                    if const_expr(has_weight):
                        ge = Gamma_buf[c_idx]
                        gf = ge if const_expr(weight_is_f32) else ge.to(fx.Float32)
                    else:
                        gf = c_one_f
                    if const_expr(has_bias):
                        be = Beta_buf[c_idx]
                        bf = be if const_expr(weight_is_f32) else be.to(fx.Float32)
                    else:
                        bf = c_zero_f

                    scale_d = g_rstd * gf

                    plane_base_i64 = (c_base_i64 + fx.Int64(d)) * hw_i64 + s_start_i64
                    in_plane = fx.rocdl.make_buffer_tensor(
                        (Input + plane_base_i64).view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
                        max_size=False,
                        num_records_bytes=plane_bytes_i64,
                    )
                    out_plane = fx.rocdl.make_buffer_tensor(
                        (Output + plane_base_i64).view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
                        max_size=False,
                        num_records_bytes=plane_bytes_i64,
                    )
                    in_div = fx.logical_divide(in_plane, fx.make_layout(vec_width, 1))
                    out_div = fx.logical_divide(out_plane, fx.make_layout(vec_width, 1))
                    out_div1 = fx.logical_divide(out_plane, fx.make_layout(1, 1))

                    for vec_idx in range(tid, tile_vecs, block_threads):
                        x_e = load_vec(copy_atom, vec_width, elem_dtype, in_div, vec_idx)
                        x = x_e if const_expr(is_f32) else x_e.to(fx.Float32)
                        y = _apply_act((x - g_mean) * scale_d + bf)
                        store_vec(copy_atom, vec_width, elem_dtype, _f32_vec_to_elem(y, elem_dtype), out_div, vec_idx)

                    tail_idx = tail_start + tid
                    if tail_idx < tile_pixels:
                        x_s = in_plane[tail_idx]
                        xf = x_s if const_expr(is_f32) else x_s.to(fx.Float32)
                        yf = _apply_act((xf - g_mean) * scale_d + bf)
                        _store_scalar(out_div1, False, elem_dtype, tail_idx, to_elem_scalar(dtype_str, elem_dtype, yf))
            else:
                base_elem_i64 = (fx.Int64(n_i32) * hw_i64 + s_start_i64) * fx.Int64(C)
                tile_bytes_i64 = tile_pixels_i64 * fx.Int64(C * elem_bytes)
                in_buf = fx.rocdl.make_buffer_tensor(
                    (Input + base_elem_i64).view(fx.make_layout(_MAX_VIEW_ELEMS, 1)),
                    max_size=False,
                    num_records_bytes=tile_bytes_i64,
                )
                out_div1 = _make_div1_buf(Output + base_elem_i64, tile_bytes_i64)
                total_group_elems = tile_pixels * fx.Int32(D)
                g_col_base = g_i32 * fx.Int32(D)
                for idx in range(tid, total_group_elems, block_threads):
                    p = idx // fx.Int32(D)
                    d = idx % fx.Int32(D)
                    c_idx = g_col_base + d
                    if const_expr(has_weight):
                        ge = Gamma_buf[c_idx]
                        gf = ge if const_expr(weight_is_f32) else ge.to(fx.Float32)
                    else:
                        gf = c_one_f
                    if const_expr(has_bias):
                        be = Beta_buf[c_idx]
                        bf = be if const_expr(weight_is_f32) else be.to(fx.Float32)
                    else:
                        bf = c_zero_f
                    off = p * fx.Int32(C) + c_idx
                    x_s = in_buf[off]
                    xf = x_s if const_expr(is_f32) else x_s.to(fx.Float32)
                    yf = _apply_act(((xf - g_mean) * g_rstd) * gf + bf)
                    _store_scalar(out_div1, False, elem_dtype, off, to_elem_scalar(dtype_str, elem_dtype, yf))

        @flyc.kernel(known_block_size=[block_threads, 1, 1])
        def groupnorm_single_kernel(
            Input: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            Output: fx.Pointer,
            Mean: fx.Pointer,
            Rstd: fx.Pointer,
            n_in: fx.Int32,
            hw_in: fx.Int64,
            eps_val: fx.Float32,
        ):
            ng_i32 = fx.block_idx.x
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(GroupSharedStorage).peek()

            tile_pixels = fx.Int32(hw_in)
            total = _group_tile_welford(Input, ng_i32, hw_in, fx.Int64(0), hw_in, tile_pixels, tid, lds)
            c_zero_f = fx.Float32(0.0)
            safe_cnt = (total.count > c_zero_f).select(total.count, fx.Float32(1.0))
            var = total.m2 / safe_cnt
            var = (var < c_zero_f).select(c_zero_f, var)
            g_mean = total.mean
            g_rstd = fmath.rsqrt(var + eps_val, fastmath=fm_fast)

            if const_expr(store_stats):
                if tid == fx.Int32(0):
                    stats_bytes = fx.Int64(n_in) * fx.Int64(G * 4)
                    mean_div1 = _make_div1_buf(Mean, stats_bytes)
                    rstd_div1 = _make_div1_buf(Rstd, stats_bytes)
                    _store_scalar(mean_div1, True, fx.Float32, ng_i32, g_mean)
                    _store_scalar(rstd_div1, True, fx.Float32, ng_i32, g_rstd)

            _group_apply_tile(
                Input, Gamma, Beta, Output, ng_i32, hw_in, fx.Int64(0), hw_in, tile_pixels, g_mean, g_rstd, tid
            )

        @flyc.kernel(known_block_size=[block_threads, 1, 1])
        def groupnorm_stats_kernel(
            Input: fx.Pointer,
            Partials: fx.Pointer,
            n_in: fx.Int32,
            hw_in: fx.Int64,
            s_splits: fx.Int32,
        ):
            split_id = fx.block_idx.x
            ng_i32 = fx.block_idx.y
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(GroupSharedStorage).peek()

            s_start_i64, tile_pixels_i64, tile_pixels = _split_bounds(hw_in, split_id, s_splits)
            total = _group_tile_welford(Input, ng_i32, hw_in, s_start_i64, tile_pixels_i64, tile_pixels, tid, lds)

            if tid == fx.Int32(0):
                part_bytes = fx.Int64(n_in) * fx.Int64(G) * fx.Int64(s_splits) * fx.Int64(16)
                part_div1 = _make_div1_buf(Partials, part_bytes)
                out_off = (ng_i32 * s_splits + split_id) * fx.Int32(4)
                _store_scalar(part_div1, True, fx.Float32, out_off, total.mean)
                _store_scalar(part_div1, True, fx.Float32, out_off + fx.Int32(1), total.m2)
                _store_scalar(part_div1, True, fx.Float32, out_off + fx.Int32(2), total.count)

        @flyc.kernel(known_block_size=[block_threads, 1, 1])
        def groupnorm_apply_kernel(
            Input: fx.Pointer,
            Partials: fx.Pointer,
            Gamma: fx.Pointer,
            Beta: fx.Pointer,
            Output: fx.Pointer,
            Mean: fx.Pointer,
            Rstd: fx.Pointer,
            n_in: fx.Int32,
            hw_in: fx.Int64,
            s_splits: fx.Int32,
            eps_val: fx.Float32,
        ):
            split_id = fx.block_idx.x
            ng_i32 = fx.block_idx.y
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(GroupSharedStorage).peek()

            part_bytes = fx.Int64(n_in) * fx.Int64(G) * fx.Int64(s_splits) * fx.Int64(16)
            part_buf = fx.rocdl.make_buffer_tensor(
                Partials.view(fx.make_layout(_MAX_VIEW_ELEMS, 1)), max_size=False, num_records_bytes=part_bytes
            )
            c_zero_f = fx.Float32(0.0)
            acc_mean = c_zero_f
            acc_m2 = c_zero_f
            acc_cnt = c_zero_f
            ng_base = ng_i32 * s_splits * fx.Int32(4)
            for sid in range(tid, s_splits, block_threads):
                off = ng_base + sid * fx.Int32(4)
                b_mean = part_buf[off]
                b_m2 = part_buf[off + fx.Int32(1)]
                b_cnt = part_buf[off + fx.Int32(2)]
                acc_mean, acc_m2, acc_cnt = _welford_merge_scalars(acc_mean, acc_m2, acc_cnt, b_mean, b_m2, b_cnt)

            w_tot = BlockReduceWelford(
                WelfordState(mean=acc_mean, m2=acc_m2, count=acc_cnt), _welford_combine, storage=lds.red
            )
            safe_cnt = (w_tot.count > c_zero_f).select(w_tot.count, fx.Float32(1.0))
            var = w_tot.m2 / safe_cnt
            var = (var < c_zero_f).select(c_zero_f, var)
            g_mean = w_tot.mean
            g_rstd = fmath.rsqrt(var + eps_val, fastmath=fm_fast)

            if const_expr(store_stats):
                if (split_id == fx.Int32(0)) & (tid == fx.Int32(0)):
                    stats_bytes = fx.Int64(n_in) * fx.Int64(G * 4)
                    mean_div1 = _make_div1_buf(Mean, stats_bytes)
                    rstd_div1 = _make_div1_buf(Rstd, stats_bytes)
                    _store_scalar(mean_div1, True, fx.Float32, ng_i32, g_mean)
                    _store_scalar(rstd_div1, True, fx.Float32, ng_i32, g_rstd)

            s_start_i64, tile_pixels_i64, tile_pixels = _split_bounds(hw_in, split_id, s_splits)
            _group_apply_tile(
                Input,
                Gamma,
                Beta,
                Output,
                ng_i32,
                hw_in,
                s_start_i64,
                tile_pixels_i64,
                tile_pixels,
                g_mean,
                g_rstd,
                tid,
            )

    @flyc.jit
    def launch_single(
        Input: fx.Pointer,
        Gamma: fx.Pointer,
        Beta: fx.Pointer,
        Output: fx.Pointer,
        Mean: fx.Pointer,
        Rstd: fx.Pointer,
        n_in: fx.Int32,
        hw_in: fx.Int64,
        eps_val: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_x = n_in if const_expr(use_vec_nhwc) else (n_in * fx.Int32(G))
        groupnorm_single_kernel(
            Input, Gamma, Beta, Output, Mean, Rstd, n_in, hw_in, eps_val, value_attrs=flat_wg_attr
        ).launch(grid=(grid_x, 1, 1), block=(block_threads, 1, 1), stream=stream)

    @flyc.jit
    def launch_stats(
        Input: fx.Pointer,
        Partials: fx.Pointer,
        n_in: fx.Int32,
        hw_in: fx.Int64,
        s_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_y = n_in if const_expr(use_vec_nhwc) else (n_in * fx.Int32(G))
        groupnorm_stats_kernel(Input, Partials, n_in, hw_in, s_splits, value_attrs=flat_wg_attr).launch(
            grid=(s_splits, grid_y, 1), block=(block_threads, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_apply(
        Input: fx.Pointer,
        Partials: fx.Pointer,
        Gamma: fx.Pointer,
        Beta: fx.Pointer,
        Output: fx.Pointer,
        Mean: fx.Pointer,
        Rstd: fx.Pointer,
        n_in: fx.Int32,
        hw_in: fx.Int64,
        s_splits: fx.Int32,
        eps_val: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        grid_y = n_in if const_expr(use_vec_nhwc) else (n_in * fx.Int32(G))
        groupnorm_apply_kernel(
            Input, Partials, Gamma, Beta, Output, Mean, Rstd, n_in, hw_in, s_splits, eps_val, value_attrs=flat_wg_attr
        ).launch(grid=(s_splits, grid_y, 1), block=(block_threads, 1, 1), stream=stream)

    arch_tag = arch.replace("-", "_")
    layout_tag = "nhwc" if channels_last else "ncdhw"
    wb_tag = f"w{int(has_weight)}b{int(has_bias)}s{int(store_stats)}"
    suffix = f"_C{C}_G{G}_{dtype_str}_w{weight_dtype_str}_{layout_tag}_{act}_t{block_threads}_{wb_tag}_{arch_tag}"
    launch_single.func.__name__ = f"launch_gn_single{suffix}"
    launch_stats.func.__name__ = f"launch_gn_stats{suffix}"
    launch_apply.func.__name__ = f"launch_gn_apply{suffix}"

    return {
        "launch_single": launch_single,
        "launch_stats": launch_stats,
        "launch_apply": launch_apply,
        "block_threads": block_threads,
        "is_vectorized": bool(use_vec_nhwc or (not channels_last)),
        "use_vec_nhwc": use_vec_nhwc,
        "channels_last": channels_last,
    }


if torch is not None:
    from kernels.common.tensor_shim import _run_compiled
    from kernels.norm.rmsnorm_common import torch_dtype_to_str

    _MODULE_CACHE: dict = {}
    _DEVICE_PROPS_CACHE: dict = {}

    def _get_device_props(device: "torch.device") -> tuple[str, int]:
        props = _DEVICE_PROPS_CACHE.get(device)
        if props is None:
            p = torch.cuda.get_device_properties(device)
            arch = str(getattr(p, "gcnArchName", "") or "").split(":", 1)[0].lower() or get_rocm_arch()
            props = (arch, int(p.multi_processor_count))
            _DEVICE_PROPS_CACHE[device] = props
        return props

    def _get_groupnorm_module(
        C: int,
        num_groups: int,
        dtype_str: str,
        weight_dtype_str: str,
        channels_last: bool,
        act: str,
        has_weight: bool,
        has_bias: bool,
        store_stats: bool,
        arch: str,
    ) -> dict:
        key = (
            C,
            num_groups,
            dtype_str,
            weight_dtype_str,
            channels_last,
            act,
            has_weight,
            has_bias,
            store_stats,
            arch,
        )
        mod = _MODULE_CACHE.get(key)
        if mod is None:
            layout_name = "channels_last" if channels_last else "channels_first"
            mod = build_groupnorm_module(
                C,
                num_groups,
                dtype_str,
                layout=layout_name,
                act=act,
                has_weight=has_weight,
                has_bias=has_bias,
                weight_dtype_str=weight_dtype_str,
                store_stats=store_stats,
                arch=arch,
            )
            _MODULE_CACHE[key] = mod
        return mod

    def _detect_pytorch_channels_last_memory_format(x: "torch.Tensor", explicit_channels_last: bool):
        if explicit_channels_last or x.is_contiguous():
            return None
        if x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last):
            return torch.channels_last
        if x.ndim == 5 and x.is_contiguous(memory_format=torch.channels_last_3d):
            return torch.channels_last_3d
        return None

    def groupnorm_fwd(
        x: "torch.Tensor",
        num_groups: int,
        weight: "torch.Tensor | None" = None,
        bias: "torch.Tensor | None" = None,
        eps: float = EPS,
        *,
        layout: str = "channels_first",
        act: str = "none",
        store_stats: bool = False,
        out: "torch.Tensor | None" = None,
        stream: "torch.cuda.Stream | None" = None,
    ):
        """Forward GroupNorm (+ optional fused SiLU). Returns ``(out, mean, rstd)``."""
        if not isinstance(x, torch.Tensor) or not x.is_cuda:
            raise ValueError(f"x must be a CUDA tensor, got {getattr(x, 'device', type(x))}")
        explicit_cl = parse_groupnorm_layout(layout, ndim=x.ndim)
        act_norm = normalize_groupnorm_act(act)
        if eps < 0.0:
            raise ValueError(f"eps must be >= 0, got {eps}")
        if not isinstance(num_groups, int) or isinstance(num_groups, bool) or num_groups <= 0:
            raise ValueError(f"num_groups must be a positive integer, got {num_groups!r}")

        N = int(x.shape[0])
        C = int(x.shape[-1]) if explicit_cl else int(x.shape[1])
        spatial_dims = x.shape[1:-1] if explicit_cl else x.shape[2:]
        if C <= 0 or C % num_groups != 0:
            raise ValueError(f"channels C={C} must be positive and divisible by num_groups={num_groups}")

        HW = 1
        for dim_s in spatial_dims:
            HW *= int(dim_s)
        if N > 0 and HW <= 0:
            raise ValueError(f"spatial volume must be > 0 when N={N} > 0, got shape {tuple(x.shape)}")

        dtype_str = torch_dtype_to_str(x.dtype)
        device = x.device
        if stream is not None and getattr(stream, "device", device) != device:
            raise ValueError(f"stream device {stream.device} does not match input device {device}")

        has_weight = weight is not None
        has_bias = bias is not None
        w_dtype_candidates = []
        if has_weight:
            if not weight.is_cuda or weight.device != device:
                raise ValueError(f"weight must be on {device}, got {weight.device}")
            if weight.ndim != 1 or int(weight.numel()) != C:
                raise ValueError(f"weight must be 1D of length {C}, got shape {tuple(weight.shape)}")
            w_dtype_candidates.append(torch_dtype_to_str(weight.dtype))
        if has_bias:
            if not bias.is_cuda or bias.device != device:
                raise ValueError(f"bias must be on {device}, got {bias.device}")
            if bias.ndim != 1 or int(bias.numel()) != C:
                raise ValueError(f"bias must be 1D of length {C}, got shape {tuple(bias.shape)}")
            w_dtype_candidates.append(torch_dtype_to_str(bias.dtype))

        if len(w_dtype_candidates) == 2 and w_dtype_candidates[0] != w_dtype_candidates[1]:
            raise ValueError(f"weight dtype ({weight.dtype}) and bias dtype ({bias.dtype}) must match")
        raw_w_dtype = w_dtype_candidates[0] if w_dtype_candidates else dtype_str
        weight_dtype_str = _resolve_groupnorm_weight_dtype(dtype_str, raw_w_dtype)

        if out is not None:
            if out.shape != x.shape or out.dtype != x.dtype or out.device != device:
                raise ValueError(
                    f"out (shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}) "
                    f"must match x (shape={tuple(x.shape)}, dtype={x.dtype}, device={device})"
                )

        if N == 0:
            with torch.cuda.device(device):
                launch_stream = torch.cuda.current_stream(device) if stream is None else stream
                with torch.cuda.stream(launch_stream):
                    if out is None:
                        out = torch.empty_like(x)
                    mean = torch.empty((0, num_groups), device=device, dtype=torch.float32) if store_stats else None
                    rstd = torch.empty((0, num_groups), device=device, dtype=torch.float32) if store_stats else None
            return out, mean, rstd

        # Detect PyTorch memory_format=channels_last[_3d] on NCHW/NCDHW tensors so they
        # run directly on the channels-last GPU kernel without a permute+copy.
        cl_mem_fmt = _detect_pytorch_channels_last_memory_format(x, explicit_cl)
        if cl_mem_fmt is not None and (out is None or out.is_contiguous(memory_format=cl_mem_fmt)):
            run_channels_last = True
        else:
            run_channels_last = explicit_cl
            cl_mem_fmt = None

        with torch.cuda.device(device):
            launch_stream = torch.cuda.current_stream(device) if stream is None else stream
            with torch.cuda.stream(launch_stream):
                if cl_mem_fmt is not None:
                    perm = (0, 2, 3, 1) if x.ndim == 4 else (0, 2, 3, 4, 1)
                    x_work = x.permute(perm)
                    if out is None:
                        out = torch.empty_like(x, memory_format=cl_mem_fmt)
                    out_work = out.permute(perm)
                else:
                    x_work = x if x.is_contiguous() else x.contiguous()
                    if out is None:
                        out = torch.empty(x.shape, dtype=x.dtype, device=device)
                        out_work = out
                    elif out.is_contiguous():
                        out_work = out
                    else:
                        raise ValueError(
                            "preallocated out tensor must be contiguous (or match x's channels_last format)"
                        )

                w_work = (weight if weight.is_contiguous() else weight.contiguous()) if has_weight else None
                b_work = (bias if bias.is_contiguous() else bias.contiguous()) if has_bias else None

                mean = torch.empty((N, num_groups), device=device, dtype=torch.float32) if store_stats else None
                rstd = torch.empty((N, num_groups), device=device, dtype=torch.float32) if store_stats else None

                arch, num_cus = _get_device_props(device)
                mod = _get_groupnorm_module(
                    C,
                    num_groups,
                    dtype_str,
                    weight_dtype_str,
                    run_channels_last,
                    act_norm,
                    has_weight,
                    has_bias,
                    store_stats,
                    arch,
                )

                s_splits = select_groupnorm_splits(
                    N,
                    HW,
                    C,
                    num_groups,
                    dtype_str,
                    channels_last=run_channels_last,
                    num_cus=num_cus,
                    warp_size=get_warp_size(arch),
                    smem_capacity=SMEM_CAPACITY_MAP.get(arch, 65536),
                )

                elem_dtype = dtype_to_elem_type(dtype_str)
                weight_elem_dtype = dtype_to_elem_type(weight_dtype_str)

                in_ptr = flyc.from_c_void_p(elem_dtype, x_work.data_ptr())
                out_ptr = flyc.from_c_void_p(elem_dtype, out_work.data_ptr())
                w_ptr = flyc.from_c_void_p(weight_elem_dtype, w_work.data_ptr() if has_weight else x_work.data_ptr())
                b_ptr = flyc.from_c_void_p(weight_elem_dtype, b_work.data_ptr() if has_bias else x_work.data_ptr())
                mean_ptr = flyc.from_c_void_p(fx.Float32, mean.data_ptr() if store_stats else x_work.data_ptr())
                rstd_ptr = flyc.from_c_void_p(fx.Float32, rstd.data_ptr() if store_stats else x_work.data_ptr())
                eps_f = float(eps)

                if s_splits == 1:
                    _run_compiled(
                        mod["launch_single"],
                        in_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        mean_ptr,
                        rstd_ptr,
                        N,
                        HW,
                        eps_f,
                        launch_stream,
                    )
                else:
                    partials = torch.empty((N * s_splits * num_groups * 4,), device=device, dtype=torch.float32)
                    part_ptr = flyc.from_c_void_p(fx.Float32, partials.data_ptr())
                    _run_compiled(
                        mod["launch_stats"],
                        in_ptr,
                        part_ptr,
                        N,
                        HW,
                        s_splits,
                        launch_stream,
                    )
                    _run_compiled(
                        mod["launch_apply"],
                        in_ptr,
                        part_ptr,
                        w_ptr,
                        b_ptr,
                        out_ptr,
                        mean_ptr,
                        rstd_ptr,
                        N,
                        HW,
                        s_splits,
                        eps_f,
                        launch_stream,
                    )

        return out, mean, rstd

    def groupnorm(
        x: "torch.Tensor",
        num_groups: int,
        weight: "torch.Tensor | None" = None,
        bias: "torch.Tensor | None" = None,
        eps: float = EPS,
        *,
        layout: str = "channels_first",
        act: str = "none",
        out: "torch.Tensor | None" = None,
        stream: "torch.cuda.Stream | None" = None,
    ) -> "torch.Tensor":
        """Public GroupNorm (+ optional fused SiLU) entry point."""
        y, _, _ = groupnorm_fwd(
            x,
            num_groups,
            weight=weight,
            bias=bias,
            eps=eps,
            layout=layout,
            act=act,
            store_stats=False,
            out=out,
            stream=stream,
        )
        return y


__all__ = [
    "KERNEL_NAME",
    "build_groupnorm_module",
    "groupnorm",
    "groupnorm_fwd",
]
