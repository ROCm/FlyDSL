# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Preshuffle GEMM (layout API): f16/bf16/fp8/int8, ping-pong scf.for loop with scheduler hints.

Region form of ``kernels/gemm/preshuffle_gemm.py``: on gfx950 with ``use_async_copy=True`` and fp8 input (the
16x16x128 scaled MFMA), each pipeline stage of the K loop, unrolled while tracing, is one ``mode="manual"`` region
whose order is the schedule table below, so the instruction order is the one written here, without the scheduler
hints of the original; the other paths keep the hints. The helpers come from ``kernels/`` unchanged.
"""

from typing import Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, math, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float8E4M3FN, Float8E4M3FNUZ, Float16, Float32, Int8, Int32
from flydsl.expr.typing import Vector as Vec
from flydsl.runtime.device import get_rocm_arch
from kernels.common.mma.mfma_preshuffle_pipeline import xcd_remap_bx_by

# (dsrd_preload, dvmem_preload) per (tile_m, tile_n, tile_k).
_TILE_PRELOAD_TABLE = {
    # ── 2-wave tile_n = 32 ──
    (16, 32, 512): (4, 4),
    (16, 32, 1024): (4, 4),
    (32, 32, 512): (4, 4),
    (32, 32, 1024): (4, 4),
    # ── tile_m = 16 ──
    (16, 64, 256): (2, 2),
    (16, 64, 512): (4, 4),
    (16, 128, 256): (2, 2),
    (16, 128, 512): (2, 2),
    (16, 192, 256): (2, 2),
    (16, 256, 256): (2, 2),
    (16, 256, 512): (2, 2),
    (16, 512, 256): (2, 2),
    # ── tile_m = 32 ──
    (32, 64, 128): (6, 6),
    (32, 64, 256): (6, 6),
    (32, 64, 512): (2, 2),
    (32, 128, 128): (6, 6),
    (32, 128, 256): (6, 6),
    (32, 192, 128): (6, 6),
    (32, 192, 256): (6, 6),
    (32, 256, 128): (6, 6),
    (32, 256, 256): (6, 6),
    # ── tile_m = 48 ──
    (48, 64, 128): (8, 8),
    (48, 64, 256): (2, 2),
    (48, 128, 256): (6, 6),
    (48, 192, 256): (6, 6),
    (48, 256, 256): (6, 6),
    # ── tile_m = 64 ──
    (64, 64, 128): (4, 4),
    (64, 64, 256): (4, 4),
    (64, 128, 128): (8, 8),
    (64, 128, 256): (8, 8),
    (64, 192, 128): (8, 8),
    (64, 192, 256): (8, 8),
    (64, 256, 64): (8, 8),
    (64, 256, 128): (8, 8),
    (64, 256, 256): (8, 8),
    # ── tile_m = 80 ──
    (80, 64, 256): (4, 4),
    (80, 128, 256): (8, 8),
    (80, 192, 256): (8, 8),
    (80, 256, 256): (8, 8),
    # ── tile_m = 96 ──
    (96, 64, 128): (6, 6),
    (96, 64, 256): (6, 6),
    (96, 128, 128): (8, 8),
    (96, 128, 256): (6, 6),
    (96, 192, 128): (8, 8),
    (96, 192, 256): (8, 8),
    (96, 256, 128): (8, 8),
    (96, 256, 256): (8, 8),
    # ── tile_m = 112 ──
    (112, 64, 256): (8, 8),
    (112, 128, 256): (4, 4),
    (112, 192, 256): (8, 8),
    (112, 256, 256): (8, 8),
    # ── tile_m = 128 ──
    (128, 64, 128): (6, 6),
    (128, 64, 256): (8, 8),
    (128, 128, 64): (4, 4),
    (128, 128, 128): (8, 8),
    (128, 128, 256): (4, 4),
    (128, 192, 128): (8, 8),
    (128, 192, 256): (8, 8),
    (128, 256, 128): (6, 6),
    (128, 256, 256): (4, 4),
    # ── tile_m = 160 ──
    (160, 192, 128): (8, 8),
    # ── tile_m = 192 ──
    (192, 64, 128): (6, 6),
    (192, 128, 128): (6, 6),
    # ── tile_m = 224 ──
    (224, 64, 128): (4, 4),
    (224, 128, 128): (6, 6),
    (224, 192, 128): (6, 6),
    # ── tile_m = 256 ──
    (256, 64, 128): (4, 4),
    (256, 128, 128): (6, 6),
    (256, 192, 128): (6, 6),
    (256, 256, 128): (4, 4),
}

_TILE_PRELOAD_DEFAULT = (0, 0)

# ── Manual-region schedule of one pipeline stage of the async-copy path ──
#   D(i)       buffer_load ... lds: A atom i of the next K tile -> LDS (write stage); M0 written right after D(i-1)
#   LB(j)      buffer_load:  B atom j of the next K tile -> the other B fragment; j = h + 2 * (n + num_acc_n * k)
#   R(m,kb)    ds_read_b128: A atom of row block m, kb = 2 * k + h (h: the two 16-byte halves of one MFMA operand)
#   M(m,n,k)   MFMA:         C[m,n] += A[m,k] * B[n,k]
#   WAIT       s_waitcnt(num_b_loads): every D done (the B loads are the newer ones); in front of BAR
#   BAR        s_barrier
# A table starts from the order the scheduler hints of the original give for that tile (its code object read with
# ``tools/asm2region.py --steps``, the loads into LDS renamed D); a tile without a table gets _default_schedule.
_SCHEDULE_TEXT = {
    # (tile_m, tile_n, tile_k): one stage
    (64, 64, 256): (
        "D(0) D(1) D(2) D(3) LB(0) LB(1) LB(2) LB(3) R(0,0) R(0,1) R(1,0) R(1,1) M(0,0,0) R(2,0) "
        "R(2,1) M(1,0,0) R(3,0) M(2,0,0) R(3,1) R(0,2) M(3,0,0) R(0,3) M(0,0,1) R(1,2) R(1,3) M(1,0,1) "
        "R(2,2) R(3,2) R(3,3) M(3,0,1) R(2,3) M(2,0,1) WAIT BAR"
    ),
    (32, 64, 512): (
        "D(0) D(1) D(2) D(3) LB(0) LB(1) R(0,0) R(0,1) M(0,0,0) R(1,0) R(1,1) LB(2) LB(3) M(1,0,0) "
        "R(0,2) R(0,3) LB(4) M(0,0,1) R(1,2) R(1,3) LB(5) M(1,0,1) R(0,4) LB(6) R(1,4) R(1,5) M(1,0,2) "
        "R(0,5) M(0,0,2) R(0,6) R(0,7) M(0,0,3) LB(7) R(1,6) R(1,7) M(1,0,3) WAIT BAR"
    ),
}


def _parse_schedule(text):
    steps = []
    for word in text.split():
        name, _, rest = word.partition("(")
        steps.append((name,) + tuple(int(x) for x in rest.rstrip(")").split(",") if x))
    return tuple(steps)


def _default_schedule(num_dma, num_b, m_repeat, num_acc_n, k_iters, a_atoms, ahead=2):
    """All loads first, then the A reads ``ahead`` MFMA operands ahead of their MFMAs."""
    words = [f"D({i})" for i in range(num_dma)] + [f"LB({j})" for j in range(num_b)]
    ops = [(m, k) for k in range(k_iters) for m in range(m_repeat)]
    read = 0
    for idx, (m, k) in enumerate(ops):
        while read < len(ops) and read <= idx + ahead - 1:
            rm, rk = ops[read]
            words += [f"R({rm},{rk * a_atoms + h})" for h in range(a_atoms)]
            read += 1
        words += [f"M({m},{n},{k})" for n in range(num_acc_n)]
    return " ".join(words + ["WAIT", "BAR"])


def _check_schedule(steps, num_dma, num_b, m_repeat, num_acc_n, k_iters, a_atoms, own_text=True):
    """Refuse a table that breaks the data flow of one stage, before anything is traced. ``own_text``: the tile has
    its text in _SCHEDULE_TEXT; otherwise the steps are those of _default_schedule, which has no words to edit."""

    def _refuse(why, cure="reorder the words of this tile's text in _SCHEDULE_TEXT"):
        if not own_text:
            cure = "give this tile its own text in _SCHEDULE_TEXT"
        raise ValueError(f"preshuffle_gemm_region: the schedule of one stage {why}. fix: {cure}")

    count, read, k_of, seen = {}, set(), {}, []
    for step in steps:
        name = step[0]
        count[name] = count.get(name, 0) + 1
        if name == "R":
            read.add(step[1:])
        elif name == "M":
            m, n, k = step[1:]
            for h in range(a_atoms):
                if (m, k * a_atoms + h) not in read:
                    _refuse(f"has M({m},{n},{k}) before its A atom R({m},{k * a_atoms + h})")
            if k_of.get((m, n), 0) != k:
                _refuse(f"has M({m},{n},{k}) with the K atoms of C[{m},{n}] out of order")
            k_of[(m, n)] = k + 1
        elif name == "LB":
            # WAIT counts the B loads as the newer ones: a B load in front of a load into LDS is not covered.
            if count.get("D", 0) != num_dma:
                _refuse("has a B load before the last load into LDS")
        elif name == "WAIT":
            if count.get("D", 0) != num_dma or count.get("LB", 0) != num_b:
                _refuse("has WAIT before the last load")
        elif name == "BAR":
            if not seen or seen[-1] != "WAIT":
                _refuse("has BAR without WAIT right in front of it")
        seen.append(name)
    want = {
        "D": num_dma,
        "LB": num_b,
        "R": m_repeat * k_iters * a_atoms,
        "M": m_repeat * num_acc_n * k_iters,
        "WAIT": 1,
        "BAR": 1,
    }
    if count != want:
        _refuse(f"has the step counts {count}, not {want}", f"add or drop words so that the counts are {want}")
    if steps[-1] != ("BAR",):
        _refuse("does not end with BAR")
    return steps


def _get_preload(tile_m, tile_n, tile_k):
    """Look up (dsrd_preload, dvmem_preload) from the tile table."""
    return _TILE_PRELOAD_TABLE.get((int(tile_m), int(tile_n), int(tile_k)), _TILE_PRELOAD_DEFAULT)


def compile_preshuffle_gemm(
    *,
    N: int,
    K: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    in_dtype: str = "fp8",
    out_dtype: str = "bf16",
    epilogue: str = "none",  # "none", "bias", "bias_relu", "bias_silu", "bias_gelu"
    waves_per_eu: Optional[int] = None,
    enable_scheduler: bool = True,
    use_async_copy: bool = False,
    xcd_swizzle: int = 0,
    lds_stage: int = 2,
    preload: Optional[tuple[int, int]] = None,
    lock="digest",
):
    """Compile preshuffle GEMM (fp8/int8/fp16/bf16).
    Signature: fn(C, A, B, scale_a, scale_b, bias, M, N, stream). bias is the fused
    epilogue bias (per-N, out_dtype); unused when epilogue == "none".
    ``lock`` is the ``lock=`` of the regions of the K loop; every configuration keeps its own entries in the lock.
    """
    if in_dtype not in ("fp8", "int8", "fp16", "bf16"):
        raise ValueError(f"in_dtype must be fp8/int8/fp16/bf16, got {in_dtype!r}")
    if tile_m <= 0 or tile_m % 16 != 0:
        raise ValueError(f"tile_m must be a positive multiple of 16, got tile_m={tile_m}")
    if tile_n <= 0:
        raise ValueError(f"tile_n must be positive, got tile_n={tile_n}")
    if tile_k <= 0 or K % tile_k != 0:
        raise ValueError(f"tile_k must be a positive divisor of K; got tile_k={tile_k}, K={K}")
    if N % tile_n != 0:
        raise ValueError(f"N must be divisible by tile_n; got N={N}, tile_n={tile_n}")
    if epilogue not in ("none", "bias", "bias_relu", "bias_silu", "bias_gelu"):
        raise ValueError(f"epilogue must be none/bias/bias_relu/bias_silu/bias_gelu, got {epilogue!r}")
    if lds_stage not in (1, 2):
        raise ValueError(f"lds_stage must be 1 or 2, got {lds_stage}")
    if tile_n != 32 and tile_n % 64 != 0:
        raise ValueError(f"tile_n must be 32 or a multiple of 64, got tile_n={tile_n}")
    _has_epilogue = epilogue != "none"
    _has_bias = epilogue in ("bias", "bias_relu", "bias_silu", "bias_gelu")
    _has_relu = epilogue == "bias_relu"
    _has_silu = epilogue == "bias_silu"
    _has_gelu = epilogue == "bias_gelu"

    is_fp8 = in_dtype == "fp8"
    is_int8 = in_dtype == "int8"
    is_f16 = in_dtype == "fp16"
    is_bf16 = in_dtype == "bf16"
    is_f16_or_bf16 = is_f16 or is_bf16
    is_8bit = is_fp8 or is_int8
    elem_bytes = 1 if is_8bit else 2

    gpu_arch = get_rocm_arch()
    is_gfx942 = str(gpu_arch).startswith("gfx942")
    is_gfx950 = str(gpu_arch).startswith("gfx950")
    if tile_n == 32 and not is_gfx950:
        raise ValueError(f"tile_n=32 two-wave path requires gfx950, got {gpu_arch}")
    if use_async_copy and not is_gfx950:
        # buffer_load_lds only lowers on gfx950; without this the failure surfaces much
        # later as an unactionable legalization error.
        raise ValueError(f"use_async_copy requires gfx950, got {gpu_arch}")

    use_mfma_scale_128 = is_fp8 and is_gfx950 and (tile_k % 128 == 0)
    use_mfma_k32 = is_f16_or_bf16 and is_gfx950

    if is_f16_or_bf16:
        layout_elem = Float16 if is_f16 else BFloat16
    elif is_int8:
        layout_elem = Int8
    else:
        layout_elem = Float8E4M3FN if is_gfx950 else Float8E4M3FNUZ
    out_elem_cls = BFloat16 if out_dtype == "bf16" else Float16

    # Tile geometry (tile_K_perm = K-elements grouped per MMA k-step)
    tile_K_perm = 128 if use_mfma_scale_128 else (64 if is_8bit else 32)
    if tile_k % tile_K_perm != 0:
        raise ValueError(f"tile_k must be divisible by the {tile_K_perm}-element MMA step; " f"got tile_k={tile_k}")
    k_iters = tile_k // tile_K_perm
    num_tiles = K // tile_k
    m_repeat = tile_m // 16
    is_two_wave = tile_n == 32
    num_waves = 2 if is_two_wave else 4
    n_per_wave = tile_n // num_waves
    num_acc_n = n_per_wave // 16
    acc_size = m_repeat * num_acc_n * 4

    total_threads = num_waves * 64
    a_load_bytes = 16
    bytes_per_thread_a = (tile_m * tile_k * elem_bytes) // total_threads
    num_a_loads = bytes_per_thread_a // a_load_bytes
    # The A tile is copied by total_threads threads in a_load_bytes chunks, and both
    # divisions above truncate. Any remainder leaves the tail of the tile unfetched and
    # the kernel then computes on stale LDS, so check the exact condition on the tile
    # size itself rather than on either truncated intermediate.
    a_tile_bytes = tile_m * tile_k * elem_bytes
    a_copy_granularity = total_threads * a_load_bytes
    if a_tile_bytes % a_copy_granularity != 0:
        raise ValueError(
            f"tile_m * tile_k * elem_bytes must be a multiple of {a_copy_granularity} "
            f"(total_threads * a_load_bytes); got tile_m={tile_m}, tile_k={tile_k}, "
            f"elem_bytes={elem_bytes} -> {a_tile_bytes} bytes, leaving "
            f"{a_tile_bytes % a_copy_granularity} bytes of the A tile unloaded"
        )
    val_per_thr = a_load_bytes // elem_bytes
    thrs_k = tile_k // val_per_thr
    if thrs_k <= 0 or total_threads % thrs_k != 0:
        raise ValueError(f"tile_k={tile_k} gives thrs_k={thrs_k}, which must divide " f"total_threads={total_threads}")
    thrs_m = total_threads // thrs_k
    if tile_m % thrs_m != 0:
        raise ValueError(f"tile_m={tile_m} must be divisible by thrs_m={thrs_m}")
    num_b_loads = (tile_n * tile_k * elem_bytes) // total_threads // 16
    num_ds_load = (tile_m * tile_k * elem_bytes) // 64 // 16  # A LDS reads per wave
    num_gmem_loads = num_a_loads + num_b_loads
    if preload is not None:
        if len(preload) != 2 or any(not isinstance(v, int) or v < 0 for v in preload):
            raise ValueError(f"preload must be a pair of non-negative ints, got {preload!r}")
        dsrd_preload, dvmem_preload = (int(v) for v in preload)
    elif is_8bit and is_gfx950:
        dsrd_preload, dvmem_preload = _get_preload(tile_m, tile_n, tile_k)
    else:
        # _TILE_PRELOAD_TABLE only covers 8-bit tiles, so other dtypes emit no
        # sched_vmem/sched_dsrd hints unless the caller supplies them via preload=.
        dsrd_preload, dvmem_preload = (0, 0)

    a_lds_elems = tile_m * tile_k

    @fx.struct
    class SharedStorage:
        a0: fx.Array[layout_elem, a_lds_elems, 16]
        if lds_stage == 2:
            a1: fx.Array[layout_elem, a_lds_elems, 16]

    # ── Kernel ────────────────────────────────────────────────────────
    @flyc.kernel
    def kernel_gemm(
        arg_c: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        arg_bias: fx.Tensor,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        tiled_mma_arg: fx.TiledMma,
        tiled_copy_g2s: fx.TiledCopy,
    ):
        tid = fx.thread_idx.x
        bid_x, bid_y, _ = fx.block_idx

        if const_expr(xcd_swizzle > 0):
            _bx, _by = xcd_remap_bx_by(
                gpu.block_id("x"),
                gpu.block_id("y"),
                i32_m,
                tile_m=tile_m,
                tile_n=tile_n,
                N=N,
                xcd_swizzle=xcd_swizzle,
            )
            bid_x, bid_y = _bx, _by

        if const_expr(use_mfma_scale_128):
            _scale_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, layout_elem))
            if const_expr(is_two_wave):
                wave_layout = fx.make_layout((1, 2, 1), (0, 1, 0))
            else:
                wave_layout = fx.make_layout((1, 4, 1), (0, 1, 0))
            tiled_mma = fx.make_tiled_mma(
                _scale_atom,
                wave_layout,
                fx.make_tile(None, None, fx.make_layout((32, 4), (1, 32))),
            )
        else:
            tiled_mma = tiled_mma_arg

        # Bound A (read) and C (store) to the actual M extent so blocks covering
        # rows past M (ragged M) drop their OOB loads/stores at the descriptor
        # instead of faulting / writing past the allocation. B and scales are
        # exact-multiple in N and stay max_size.
        gA = fx.rocdl.make_buffer_tensor(
            arg_a, max_size=False, num_records_bytes=fx.Int64(i32_m) * fx.Int64(K) * fx.Int64(elem_bytes)
        )
        gB = fx.rocdl.make_buffer_tensor(arg_b)
        gC = fx.rocdl.make_buffer_tensor(arg_c, max_size=False, num_records_bytes=fx.Int64(i32_m) * fx.Int64(N) * 2)

        tA = fx.flat_divide(gA, fx.make_tile(tile_m, tile_k))[None, None, bid_x, None]
        tB = fx.flat_divide(gB, fx.make_tile(tile_n, tile_k))[None, None, bid_y, None]
        tC = fx.flat_divide(gC, fx.make_tile(tile_m, tile_n))[None, None, bid_x, bid_y]

        buf_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), layout_elem)
        uni_copy = fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem)

        # Per-thread slices
        thr_mma = tiled_mma.thr_slice(tid)
        thr_g2s = tiled_copy_g2s.get_slice(tid)
        thr_s2r = fx.make_tiled_copy_A(buf_copy, tiled_mma).get_slice(tid)
        thr_g2r_B = fx.make_tiled_copy_B(buf_copy, tiled_mma).get_slice(tid)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        # dma_a_to_lds writes A with k_swz derived from k_blocks16, so whenever the DMA
        # is used the LDS view must be swizzled the same way or the reader unswizzles at
        # a different width. The sync path writes through this same view and is
        # self-consistent under any swizzle, and measurably prefers the fixed one
        # (bf16 tile_k=256: 1011 TF/s fixed vs 417 derived), so it keeps Swizzle<3,3,3>.
        if const_expr(is_8bit or use_async_copy):
            k_blocks16 = (tile_k * elem_bytes) // 16
            if k_blocks16 <= 0 or (k_blocks16 & (k_blocks16 - 1)) != 0:
                raise ValueError(
                    f"Unsupported tile_k for LDS swizzle: tile_k={tile_k}, elem_bytes={elem_bytes} "
                    f"(k_blocks16={k_blocks16}); expected tile_k*elem_bytes to be a positive multiple "
                    "of 16 with (tile_k*elem_bytes/16) a power of two."
                )
            swz_bits = k_blocks16.bit_length() - 1  # log2
            # base = log2(elements per 16B): 4 for 8-bit, 3 for f16/bf16
            swz_base = (16 // elem_bytes).bit_length() - 1
            swz = fx.SwizzleType.get(swz_bits, swz_base, swz_bits)
        else:
            swz = fx.SwizzleType.get(3, 3, 3)

        def _make_sA(arr):
            return fx.make_view(
                arr.ptr,
                fx.make_composed_layout(
                    fx.static(swz),
                    fx.make_ordered_layout((tile_m, tile_k), (1, 0)),
                ),
            )

        if const_expr(lds_stage == 1):
            sA_stages = [_make_sA(lds.a0)]
        else:
            sA_stages = [_make_sA(lds.a0), _make_sA(lds.a1)]

        # Partitions
        pA_g = thr_g2s.partition_S(tA)
        pA_s_stages = [thr_g2s.partition_D(s) for s in sA_stages]
        pA_s2r_stages = [thr_s2r.partition_S(s) for s in sA_stages]
        pB_g = thr_g2r_B.partition_S(tB)

        # Fragments — 2 separate B fragments (split double buffer for VGPR lifetime)
        frag_copy_A = fx.make_fragment_like(pA_s_stages[0][None, None, None])
        frag_A = thr_mma.make_fragment_A(sA_stages[0])
        frag_B_single_layout = thr_mma.partition_B(tB).layout(None, None, None, 0)
        frag_B_stages = [fx.make_fragment_like(frag_B_single_layout, layout_elem.ir_type) for _ in range(2)]
        frag_C = thr_mma.make_fragment_C(tC)
        frag_A_retile = thr_s2r.retile(frag_A)
        frag_B_retile_stages = [thr_g2r_B.retile(b) for b in frag_B_stages]
        buf_copy_out = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), out_elem_cls)
        thr_r2g_C = fx.make_tiled_copy_C(buf_copy_out, tiled_mma).get_slice(tid)
        pC_g = thr_r2g_C.partition_S(tC)
        frag_C_out = fx.make_fragment_like(frag_C, out_elem_cls.ir_type)
        frag_C_retile = thr_r2g_C.retile(frag_C_out)

        # ── Async gmem->LDS DMA (buffer_load_lds) for the A tile ──
        if const_expr(use_async_copy):
            dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
            # Bound to the real M extent (like the sync gA) so ragged-M blocks DMA-read
            # OOB rows as 0 instead of faulting past the allocation.
            gA_flat = fx.rocdl.make_buffer_tensor(
                # Byte-typed on both sides: the DMA is a raw 128b byte move and the
                # index math below is already expressed in bytes. With an element-typed
                # global view the copy only legalizes -- and only indexes correctly --
                # when elem_bytes == 1, which is what restricted this path to 8-bit.
                fx.Tensor(
                    fx.make_view(
                        fx.recast_iter(Int8, fx.get_iter(arg_a)),
                        fx.make_layout(65536 * K * elem_bytes, 1),
                    )
                ),
                max_size=False,
                num_records_bytes=fx.Int64(i32_m) * fx.Int64(K) * fx.Int64(elem_bytes),
            )
            gA_div = fx.logical_divide(gA_flat, fx.make_layout(1, 1))
            sA_i8_ptr = [fx.recast_iter(Int8, lds.a0.ptr)]
            if const_expr(lds_stage == 2):
                sA_i8_ptr.append(fx.recast_iter(Int8, lds.a1.ptr))
            bx_m = bid_x * tile_m
            wave_id = tid // 64
            step_bytes = total_threads * a_load_bytes
            wave_stride_bytes = 64 * a_load_bytes
            k_blocks16_dma = (tile_k * elem_bytes) // 16
            elems_per_16b = 16 // elem_bytes

            def dma_a_to_lds(k_tile_val, stage):
                wave_off = rocdl.readfirstlane(fx.Int32.ir_type, wave_id * wave_stride_bytes)
                lds_ptr = fx.add_offset(sA_i8_ptr[stage], wave_off)
                base_k = k_tile_val * tile_k
                for i in range_constexpr(num_a_loads):
                    if const_expr(i > 0):
                        lds_ptr = fx.add_offset(lds_ptr, step_bytes)
                    pos_bytes = i * total_threads * a_load_bytes + tid * a_load_bytes
                    elem_idx = pos_bytes // elem_bytes
                    m = elem_idx // tile_k
                    k = elem_idx % tile_k
                    k_swz = k ^ ((m % k_blocks16_dma) * elems_per_16b)
                    gmem_byte = ((bx_m + m) * K + base_k + k_swz) * elem_bytes
                    dst = fx.make_view(lds_ptr, fx.make_layout(1, 1))
                    src = fx.slice(gA_div, (None, fx.Int32(gmem_byte)))
                    fx.copy(dma_atom, src, dst)

        use_region = use_async_copy and use_mfma_scale_128
        if const_expr(use_region):
            a_atoms = 2  # one 16x16x128 fp8 MFMA operand = 32 bytes per lane = two 16-byte LDS reads
            sched = _SCHEDULE_TEXT.get((tile_m, tile_n, tile_k))
            own_text = sched is not None
            if const_expr(not own_text):
                sched = _default_schedule(num_a_loads, num_b_loads, m_repeat, num_acc_n, k_iters, a_atoms)
            SCHEDULE = _check_schedule(
                _parse_schedule(sched), num_a_loads, num_b_loads, m_repeat, num_acc_n, k_iters, a_atoms, own_text
            )
            # Hoisted by hand in front of every region: the wave's LDS offset, the per-thread part of the global
            # address of each A atom, and every one-atom view a step uses.
            r_wave_off = rocdl.readfirstlane(fx.Int32.ir_type, wave_id * wave_stride_bytes)
            r_dma_dst = {}
            for st in range_constexpr(lds_stage):
                r_lds_ptr = fx.add_offset(sA_i8_ptr[st], r_wave_off)
                for i in range_constexpr(num_a_loads):
                    if const_expr(i > 0):
                        r_lds_ptr = fx.add_offset(r_lds_ptr, step_bytes)
                    r_dma_dst[st, i] = fx.make_view(r_lds_ptr, fx.make_layout(1, 1))
            r_thr_off = []
            for i in range_constexpr(num_a_loads):
                pos_bytes = i * total_threads * a_load_bytes + tid * a_load_bytes
                elem_idx = pos_bytes // elem_bytes
                m_row = elem_idx // tile_k
                k_col = elem_idx % tile_k
                k_swz = k_col ^ ((m_row % k_blocks16_dma) * elems_per_16b)
                r_thr_off.append(((bx_m + m_row) * K + k_swz) * elem_bytes)
            r_view = {}
            for st in range_constexpr(lds_stage):
                for m in range_constexpr(m_repeat):
                    for kb in range_constexpr(k_iters * a_atoms):
                        r_view["rd_src", st, m, kb] = pA_s2r_stages[st][(None, kb % a_atoms), m, kb // a_atoms]
            for m in range_constexpr(m_repeat):
                for kb in range_constexpr(k_iters * a_atoms):
                    r_view["rd_dst", m, kb] = frag_A_retile[(None, kb % a_atoms), m, kb // a_atoms]
                for k in range_constexpr(k_iters):
                    r_view["A", m, k] = frag_A[None, m, k]
                for n in range_constexpr(num_acc_n):
                    r_view["C", m, n] = frag_C[(None, 0), m, n]
            for st in range_constexpr(2):
                for n in range_constexpr(num_acc_n):
                    for k in range_constexpr(k_iters):
                        # (16,2) -> 32: fx.gemm on one atom wants rank-1 fragments
                        b_one = frag_B_stages[st][None, n, k]
                        r_view["B", st, n, k] = fx.make_view(fx.get_iter(b_one), fx.coalesce(b_one.layout))
                for j in range_constexpr(num_b_loads):
                    h, n, k = j % a_atoms, (j // a_atoms) % num_acc_n, j // (a_atoms * num_acc_n)
                    r_view["ldB_dst", st, j] = frag_B_retile_stages[st][(None, h), n, k]

            def region_stage(read_stage, next_k):
                """One pipeline stage as a manual region, one call per step of SCHEDULE. next_k: a Python int or
                None (the last stage: no loads)."""
                write_stage = read_stage ^ 1
                loads = next_k is not None
                with fx.region("hot", mode="manual", lock=lock):
                    st = {}
                    if const_expr(loads):
                        pB_next = pB_g[None, None, None, fx.Int32(next_k)]
                        tile_bytes = next_k * tile_k * elem_bytes
                        st["m0"] = fx.rocdl.write_m0(r_dma_dst[write_stage, 0])
                        st["src"] = fx.slice(gA_div, (None, fx.Int32(r_thr_off[0] + tile_bytes)))
                    for step in range_constexpr(len(SCHEDULE)):
                        name, *idx = SCHEDULE[step]
                        if const_expr(name == "D"):
                            if const_expr(loads):
                                i = idx[0]
                                fx.copy(dma_atom, st["src"], r_dma_dst[write_stage, i], m0=st["m0"])
                                if const_expr(i + 1 < num_a_loads):
                                    # M0 is read when the load issues: the next one is written right behind it,
                                    # and the next global address fills its wait state.
                                    st["m0"] = fx.rocdl.write_m0(r_dma_dst[write_stage, i + 1])
                                    st["src"] = fx.slice(gA_div, (None, fx.Int32(r_thr_off[i + 1] + tile_bytes)))
                        elif const_expr(name == "LB"):
                            if const_expr(loads):
                                j = idx[0]
                                h, n, k = j % a_atoms, (j // a_atoms) % num_acc_n, j // (a_atoms * num_acc_n)
                                fx.copy(buf_copy, pB_next[(None, h), n, k], r_view["ldB_dst", write_stage, j])
                        elif const_expr(name == "R"):
                            m, kb = idx
                            fx.copy(uni_copy, r_view["rd_src", read_stage, m, kb], r_view["rd_dst", m, kb])
                        elif const_expr(name == "M"):
                            m, n, k = idx
                            c = r_view["C", m, n]
                            fx.gemm(tiled_mma, c, r_view["A", m, k], r_view["B", read_stage, n, k], c)
                        elif const_expr(name == "WAIT"):
                            if const_expr(loads):
                                rocdl.s_waitcnt(num_b_loads)
                        else:
                            gpu.barrier()

        # ── Scheduling hints (ported from old pipeline) ───────────
        def build_scheduler(numer: int, denom: int):
            if const_expr(denom <= 0):
                return []
            if const_expr(numer <= 0):
                return [0] * denom
            out = []
            prev = 0
            for i in range_constexpr(denom):
                cur = ((i + 1) * numer + (denom - 1)) // denom
                out.append(cur - prev)
                prev = cur
            return out

        def hot_loop_scheduler():
            mfma_group = num_acc_n

            if const_expr(is_gfx942):
                mfma_total = (k_iters * 2) * m_repeat * mfma_group
                mfma_per_iter = 2 * mfma_group
                sche_iters = 0 if mfma_per_iter == 0 else (mfma_total // mfma_per_iter)

                rocdl.sched_dsrd(2)
                rocdl.sched_mfma(1)
                if const_expr(tile_m == 16):
                    rocdl.sched_vmem(1)
                rocdl.sched_mfma(1)
                if const_expr(tile_m == 16):
                    rocdl.sched_vmem(1)

                if const_expr(num_acc_n < 4):
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                    if const_expr(tile_m == 16):
                        rocdl.sched_vmem(1)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                    if const_expr(tile_m == 16):
                        rocdl.sched_vmem(1)
                    rocdl.sched_mfma(1)

                dswr_tail = num_a_loads
                dstr_advance = 2
                if const_expr(dswr_tail > sche_iters):
                    dswr_tail = sche_iters
                dswr_start = max(sche_iters - dswr_tail - dstr_advance, 0)

                for sche_i in range_constexpr(sche_iters):
                    rocdl.sched_vmem(1)
                    rocdl.sched_mfma(mfma_group)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(mfma_group)
                    if const_expr(sche_i >= dswr_start - 1):
                        rocdl.sched_dswr(1)
            else:
                if const_expr(use_mfma_scale_128):
                    element_k_per_mfma = 128
                else:
                    element_k_per_mfma = 32
                num_mfma_per_tile_k = tile_k // element_k_per_mfma
                mfma_total = num_mfma_per_tile_k * m_repeat * mfma_group
                dswr_tail = num_a_loads
                dstr_advance = 2
                if const_expr(dswr_tail > mfma_total):
                    dswr_tail = mfma_total
                dsrd_preload_eff = min(int(dsrd_preload), num_ds_load)
                dvmem_preload_eff = min(int(dvmem_preload), num_gmem_loads)
                vmem_remaining = num_gmem_loads - dvmem_preload_eff
                dsrd_remaining = num_ds_load - dsrd_preload_eff
                if const_expr(vmem_remaining > 0 and vmem_remaining < mfma_total):
                    vmem_schedule = build_scheduler(vmem_remaining, vmem_remaining) + [0] * (
                        mfma_total - vmem_remaining
                    )
                else:
                    vmem_schedule = build_scheduler(vmem_remaining, mfma_total)
                dsrd_schedule = build_scheduler(dsrd_remaining, mfma_total)
                dswr_start = max(mfma_total - dswr_tail - dstr_advance, 0)
                last_dsrd_mfma_idx = -1
                for sched_idx in range_constexpr(mfma_total):
                    if const_expr(dsrd_schedule[sched_idx]):
                        last_dsrd_mfma_idx = sched_idx
                dswr_start = max(dswr_start, last_dsrd_mfma_idx + 1)
                idx_ds_read = dsrd_preload_eff
                idx_gmem_load = dvmem_preload_eff
                idx_ds_write = 0
                if const_expr(dvmem_preload_eff):
                    rocdl.sched_vmem(dvmem_preload_eff)
                if const_expr(dsrd_preload_eff):
                    rocdl.sched_dsrd(dsrd_preload_eff)
                for mfma_idx in range_constexpr(mfma_total):
                    rocdl.sched_mfma(1)
                    n_dsrd = dsrd_schedule[mfma_idx]
                    if const_expr(n_dsrd and (idx_ds_read < num_ds_load)):
                        if const_expr(idx_ds_read + n_dsrd > num_ds_load):
                            n_dsrd = num_ds_load - idx_ds_read
                        if const_expr(n_dsrd):
                            rocdl.sched_dsrd(n_dsrd)
                            idx_ds_read += n_dsrd
                    n_vmem = vmem_schedule[mfma_idx]
                    if const_expr(n_vmem and (idx_gmem_load < num_gmem_loads)):
                        if const_expr(idx_gmem_load + n_vmem > num_gmem_loads):
                            n_vmem = num_gmem_loads - idx_gmem_load
                        if const_expr(n_vmem):
                            rocdl.sched_vmem(n_vmem)
                            idx_gmem_load += n_vmem
                    if const_expr((not use_async_copy) and (idx_ds_write < dswr_tail) and (mfma_idx >= dswr_start)):
                        rocdl.sched_dswr(1)
                        idx_ds_write += 1
                if const_expr((not use_async_copy) and idx_ds_write < num_a_loads):
                    rocdl.sched_dswr(num_a_loads - idx_ds_write)

            rocdl.sched_barrier(0)

        # ── Pipeline stage (double-buffered B via split fragments) ─
        def mma_kloop(a_stage, cur_frag_B):
            # Issue the A-fragment LDS reads per k-step. Semantically this is the same as
            # one whole-tile copy, but the single copy leaves the scheduler no room to
            # interleave the reads with the MFMAs that consume them, which costs 3.3x on
            # bf16 tile_k=256 (see the commit message for the measurement).
            for ki in range_constexpr(k_iters):
                fx.copy(uni_copy, pA_s2r_stages[a_stage][None, None, ki], frag_A_retile[None, None, ki])
                k_coord = ki if (use_mfma_scale_128 or use_mfma_k32) else (None, ki)
                fx.gemm(tiled_mma, frag_C, frag_A[None, None, k_coord], cur_frag_B[None, None, k_coord], frag_C)

        def pipeline_2stage(read_stage, next_k_val=None, read_next=True):
            write_stage = read_stage ^ 1
            a_read = read_stage
            a_write = write_stage
            cur_frag_B = frag_B_stages[read_stage]
            do_next = read_next and next_k_val is not None
            if const_expr(use_async_copy):
                if const_expr(do_next):
                    dma_a_to_lds(next_k_val, a_write)
                    # The s_waitcnt(num_b_loads) below relies on the A DMA issuing before
                    # the B loads; without this fence the scheduler hoists B above the DMA
                    # and the wait degrades to vmcnt(0).
                    rocdl.sched_barrier(0)
                    fx.copy(buf_copy, pB_g[None, None, None, next_k_val], frag_B_retile_stages[write_stage])
                mma_kloop(a_read, cur_frag_B)
                if const_expr(enable_scheduler):
                    hot_loop_scheduler()
                if const_expr(do_next):
                    rocdl.s_waitcnt(num_b_loads)
                gpu.barrier()
                return
            if const_expr(do_next):
                fx.copy(buf_copy, pA_g[None, None, None, next_k_val], frag_copy_A)
                fx.copy(buf_copy, pB_g[None, None, None, next_k_val], frag_B_retile_stages[write_stage])
            mma_kloop(a_read, cur_frag_B)
            if const_expr(do_next):
                fx.copy(uni_copy, frag_copy_A, pA_s_stages[a_write][None, None, None])
            if const_expr(enable_scheduler):
                hot_loop_scheduler()
            if const_expr(do_next):
                gpu.barrier()

        # ── Prologue ──────────────────────────────────────────────
        acc_zero = fx.full(acc_size, 0, Int32) if const_expr(is_int8) else fx.full(acc_size, 0.0, Float32)
        if const_expr(use_async_copy):
            dma_a_to_lds(fx.Int32(0), 0)
            fx.copy(buf_copy, pB_g[None, None, None, 0], frag_B_retile_stages[0])
            frag_C.store(acc_zero)
            rocdl.s_waitcnt(num_b_loads)
            gpu.barrier()
        else:
            fx.copy(buf_copy, pA_g[None, None, None, 0], frag_copy_A)
            fx.copy(buf_copy, pB_g[None, None, None, 0], frag_B_retile_stages[0])
            frag_C.store(acc_zero)
            fx.copy(uni_copy, frag_copy_A, pA_s_stages[0][None, None, None])
            gpu.barrier()
        rocdl.sched_barrier(0)

        # ── Main tile loop ────────────────────────────────────────────
        if const_expr(lds_stage == 1 and num_tiles > 1):
            frag_Bc = frag_B_stages[0]
            frag_Bc_retile = frag_B_retile_stages[0]
            for iv, state in range(0, num_tiles - 1, 1, init=[frag_C.load()]):
                frag_C.store(state[0])
                k_next = fx.Int32(iv + 1)
                mma_kloop(0, frag_Bc)
                if const_expr(not use_async_copy):
                    fx.copy(buf_copy, pA_g[None, None, None, k_next], frag_copy_A)
                fx.copy(buf_copy, pB_g[None, None, None, k_next], frag_Bc_retile)
                gpu.barrier()  # single buffer: all reads done before overwrite
                if const_expr(use_async_copy):
                    dma_a_to_lds(k_next, 0)
                else:
                    fx.copy(uni_copy, frag_copy_A, pA_s_stages[0][None, None, None])
                if const_expr(enable_scheduler):
                    hot_loop_scheduler()
                if const_expr(use_async_copy):
                    rocdl.s_waitcnt(num_b_loads)
                gpu.barrier()
                results = yield [frag_C.load()]
            frag_C.store(results)
        elif const_expr(lds_stage == 2):
            # 2-tile/iter ping-pong: middle loop runs 2 tiles/iter
            is_odd_tiles = (num_tiles % 2) == 1
            tail = 1 if is_odd_tiles else 2
            loop_end = (num_tiles - tail) // 2

            def two_tiles(k_base):
                pipeline_2stage(read_stage=0, next_k_val=k_base + fx.Int32(1))
                pipeline_2stage(read_stage=1, next_k_val=k_base + fx.Int32(2))

            if const_expr(loop_end > 0 and use_region):
                for iv in range_constexpr(loop_end):
                    region_stage(0, iv * 2 + 1)
                    region_stage(1, iv * 2 + 2)
            elif const_expr(loop_end > 0 and use_async_copy):
                for iv in range_constexpr(loop_end):
                    two_tiles(fx.Int32(iv * 2))
            elif const_expr(loop_end > 0):
                for iv, state in range(0, loop_end, 1, init=[frag_C.load()]):
                    frag_C.store(state[0])
                    two_tiles(fx.Int32(iv * 2))
                    results = yield [frag_C.load()]
                frag_C.store(results)
            k_tail0 = num_tiles - tail  # first tile handled by the peeled tail
            for j in range_constexpr(tail - 1):
                if const_expr(use_region):
                    region_stage((k_tail0 + j) % 2, k_tail0 + j + 1)
                else:
                    pipeline_2stage(read_stage=(k_tail0 + j) % 2, next_k_val=fx.Int32(k_tail0 + j + 1))

        # ── Epilogue-operand preloads (scale_a / scale_b / bias) ─────────
        bx_m = bid_x * tile_m
        by_n = bid_y * tile_n
        wave_id = gpu.thread_id("x") // 64
        lane_id = gpu.thread_id("x") % 64
        lane_div_16 = lane_id // 16
        lane_mod_16 = lane_id % 16

        # Epilogue scalar/vec4 gathers via buffer_copy atoms over a make_buffer_tensor
        # (element-index addressing; same OOB-checked descriptor as the legacy buffer_load).
        epi_copy_32b = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Float32)
        epi_copy_128b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), Float32)
        epi_copy_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), out_elem_cls)

        def load_epi_operands():
            s_a = s_b = bias = None
            if const_expr(is_8bit):
                # Per-row(scale_a) × per-col(scale_b) scaling, applied in the epilogue.
                sb_buf = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(arg_scale_b, max_size=True), fx.make_layout(1, 1)
                )
                s_b = []
                for ni in range_constexpr(num_acc_n):
                    f = fx.make_rmem_tensor(1, Float32)
                    fx.copy(
                        epi_copy_32b,
                        sb_buf[None, fx.Int32(by_n + (ni * num_waves + wave_id) * 16 + lane_mod_16)],
                        f,
                    )
                    s_b.append(fx.Float32(f.load()[0]))
                # scale_a: vec4 f32 per m-block (BufferCopy128b).
                sa_buf = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(arg_scale_a, max_size=True), fx.make_layout(4, 1)
                )
                s_a = []
                for mi in range_constexpr(m_repeat):
                    f = fx.make_rmem_tensor(4, Float32)
                    grp = (bx_m + mi * 16 + lane_div_16 * 4) // 4
                    fx.copy(epi_copy_128b, sa_buf[None, fx.Int32(grp)], f)
                    s_a.append(Vec(f.load()))
            if const_expr(_has_bias):
                # Per-column bias (out_dtype), one scalar per N-block, shared across rows.
                bias_buf = fx.logical_divide(fx.rocdl.make_buffer_tensor(arg_bias, max_size=True), fx.make_layout(1, 1))
                bias = []
                for ni in range_constexpr(num_acc_n):
                    f = fx.make_rmem_tensor(1, out_elem_cls)
                    fx.copy(
                        epi_copy_16b,
                        bias_buf[None, fx.Int32(by_n + (ni * num_waves + wave_id) * 16 + lane_mod_16)],
                        f,
                    )
                    bias.append(fx.Float32(f.load()[0]))
            return s_a, s_b, bias

        overlap_epi_load = acc_size <= 64  # small enough accumulator to keep operands live over the MMA
        s_a_vals = s_b_vals = bias_vals = None
        if const_expr(overlap_epi_load):
            s_a_vals, s_b_vals, bias_vals = load_epi_operands()

        # Final MMA stage — overlaps the epilogue-operand loads when issued above.
        if const_expr(lds_stage == 1):
            mma_kloop(0, frag_B_stages[0])
        elif const_expr(use_region):
            region_stage((num_tiles - 1) % 2, None)
        else:
            pipeline_2stage(read_stage=(num_tiles - 1) % 2, read_next=False)

        # ── Epilogue ─────────────────────────────────────────────
        if const_expr(not is_8bit and not _has_epilogue):
            frag_C_out.store(Vec(frag_C.load()).to(out_elem_cls))
            fx.copy(buf_copy_out, frag_C_retile, pC_g)
        else:
            if const_expr(not overlap_epi_load):
                s_a_vals, s_b_vals, bias_vals = load_epi_operands()

            def apply_activation(val_s):
                # ReLU/SiLU/GeLU : maximumf for relu; exp+rcp for silu;
                # tanh-approx gelu expanded through a non-positive exponent (no overflow).
                if const_expr(_has_relu):
                    return fx.Float32(val_s).maximumf(fx.Float32(0.0))
                if const_expr(_has_silu):
                    exp_neg = math.exp(val_s * fx.Float32(-1.0))
                    return val_s * (fx.Float32(1.0) / (fx.Float32(1.0) + exp_neg))
                if const_expr(_has_gelu):
                    half_f32 = fx.Float32(0.5)
                    one_f32 = fx.Float32(1.0)
                    zero_f32 = fx.Float32(0.0)
                    two_f32 = fx.Float32(2.0)
                    x3 = val_s * val_s * val_s
                    y = fx.Float32(0.7978845608) * (val_s + fx.Float32(0.044715) * x3)
                    abs_y = fx.Float32(y).maximumf(zero_f32 - y)
                    e_neg2abs = math.exp(fx.Float32(-2.0) * abs_y)
                    denom = one_f32 + e_neg2abs
                    numerator = (y > zero_f32).select(two_f32, two_f32 * e_neg2abs)
                    return half_f32 * val_s * (numerator * (one_f32 / denom))
                return val_s

            acc_vec = Vec(frag_C.load())
            out_elems = []
            for p in range_constexpr(acc_size):
                ni = p // (m_repeat * 4)
                mi = (p // 4) % m_repeat
                ii = p % 4
                val = acc_vec[p]
                if const_expr(is_int8):
                    val = val.to(Float32)
                if const_expr(is_8bit):
                    val_s = (val * s_a_vals[mi][ii]) * s_b_vals[ni]
                else:
                    val_s = val
                if const_expr(_has_bias):
                    val_s = val_s + bias_vals[ni]
                val_s = apply_activation(val_s)
                out_elems.append(val_s.to(out_elem_cls))

            out_vec = fx.Vector.from_elements(out_elems, out_elem_cls)
            frag_C_out.store(out_vec)
            fx.copy(buf_copy_out, frag_C_retile, pC_g)

    # ── Host launcher ─────────────────────────────────────────────
    @flyc.jit
    def launch_gemm(
        arg_c: fx.Tensor,
        arg_a: fx.Tensor,
        arg_b: fx.Tensor,
        arg_scale_a: fx.Tensor,
        arg_scale_b: fx.Tensor,
        arg_bias: fx.Tensor,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        stream: fx.Stream,
    ):
        CompilationContext.get_current()

        # MMA atom — layout_elem carries the dtype (Float16/BFloat16/Float8E4M3FN/etc)
        if const_expr(use_mfma_k32):
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, layout_elem))
            k_perm = fx.make_layout((8, 4), (1, 8))
        elif const_expr(is_f16_or_bf16):
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, layout_elem))
            k_perm = fx.make_layout((4, 4, 2), (1, 8, 4))
        elif const_expr(is_int8):
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, layout_elem, Int32))
            k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))
        else:
            # fp8: narrow atom here; the scale (16x16x128) tiled_mma is rebuilt in-kernel
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, layout_elem))
            k_perm = fx.make_layout((8, 4, 2), (1, 16, 8))

        if const_expr(is_two_wave):
            wave_layout = fx.make_layout((1, 2, 1), (0, 1, 0))
        else:
            wave_layout = fx.make_layout((1, 4, 1), (0, 1, 0))
        tiled_mma = fx.make_tiled_mma(mma_atom, wave_layout, fx.make_tile(None, None, k_perm))

        # G2S tiled copy
        tiled_copy_g2s = fx.make_tiled_copy(
            fx.make_copy_atom(fx.UniversalCopy128b(), layout_elem),
            fx.make_layout(
                ((thrs_k, thrs_m), (1, val_per_thr)),
                ((thrs_m * val_per_thr, 1), (1, thrs_m)),
            ),
            fx.make_tile(thrs_m, tile_k),
        )

        # Preshuffle B layout (2D hierarchical)
        kp_bytes = 16
        kp_elems = kp_bytes if elem_bytes == 1 else kp_bytes // elem_bytes
        k_bytes_b = K * elem_bytes
        n0 = N // 16
        k0 = k_bytes_b // 64
        s_nlane = kp_elems
        s_klane = 16 * s_nlane
        s_k0 = 4 * s_klane
        s_n0 = k0 * s_k0
        preshuffle_B = fx.Tensor(
            fx.make_view(
                fx.get_iter(arg_b),
                fx.make_layout(((16, n0), (kp_elems, 4, k0)), ((s_nlane, s_n0), (1, s_klane, s_k0))),
            )
        )

        # Reshape A and C to 2D
        M_max = 65536
        arg_a_2d = fx.Tensor(fx.make_view(fx.get_iter(arg_a), fx.make_layout((M_max, K), (K, 1))))
        arg_c_2d = fx.Tensor(fx.make_view(fx.get_iter(arg_c), fx.make_layout((M_max, N), (N, 1))))

        gx = (i32_m + (tile_m - 1)) // tile_m
        gy = i32_n // tile_n

        kernel_gemm(
            arg_c_2d,
            arg_a_2d,
            preshuffle_B,
            arg_scale_a,
            arg_scale_b,
            arg_bias,
            i32_m,
            i32_n,
            tiled_mma,
            tiled_copy_g2s,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu},
        ).launch(
            grid=(gx, gy, 1),
            block=(total_threads, 1, 1),
            stream=stream,
        )

    if const_expr(is_f16_or_bf16 and num_acc_n <= 2):
        launch_gemm.compile_hints["llvm_options"] = {"enable-post-misched": False}

    return launch_gemm
