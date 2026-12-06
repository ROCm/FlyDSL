# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The configurations the reference kernels are compiled for, and their arguments for a compile without a device.

The arguments are host tensors: they only stand for the kernel's arguments (dtype, shape, the static scales of
the weights), nothing is allocated on a device and nothing is launched.
"""

import os

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

# name -> (M, N, K, tile_m, tile_n, b_preshuffled), the shapes of tests/kernels/test_fp8_gemm_rowscale.py
# (8-wave cases) and of scripts/run_benchmark.sh (FP8_GEMM_8WAVE_ROWSCALE_SHAPES and its default shape).
FP8_GEMM_8WAVE = {
    "small512": (512, 2112, 7168, 128, 256, True),
    "bench5120": (5120, 5120, 8320, 256, 256, False),
    "bench8192": (8192, 8192, 8192, 256, 256, False),
    "t8192p": (8192, 8192, 8192, 256, 256, True),
    "t16384p": (16384, 16384, 16384, 256, 256, True),
}
# name -> (M, N, K, tile_m, tile_n, tile_k, waves_per_eu), fp8 with use_async_copy=True: the benchmark shape of
# scripts/run_benchmark.sh (GEMM_SHAPES_ASYNC, first row) and the M=33 shape of tests/kernels/test_preshuffle_gemm.py.
PRESHUFFLE_GEMM = {
    "bench256": (256, 2112, 7168, 64, 64, 256, 2),
    "fp8_m33": (33, 1024, 2048, 32, 64, 512, None),
}
# name -> (n, c, d, h, w, k, stride, padding) of a 3x3x3 filter: the first row of
# tests/kernels/test_conv3d_implicit_fp8.py and the row with partial tiles.
CONV3D_FP8 = {
    "c128": (1, 128, 3, 18, 18, 128, 1, 0),
    "c96": (1, 96, 4, 8, 9, 96, 1, 1),
}
# name -> (num_seqs, context, block_size, query heads, kv heads, head_dim, v_head_dim, num_partitions, query_length):
# the BF16 row of tests/kernels/test_pa.py (test_tile_pa_vectorized_5d_matches_torch, head size 192, v_head_dim 128).
PA_DECODE_BF16 = {
    "bf16_v128": (2, 1027, 64, 16, 1, 192, 128, 4, 1),
}
# name -> (tokens, model_dim, inter_dim, experts, topk, tile_m, tile_n, tile_k), fp8 input, bf16 output accumulated
# with atomics, routed weight applied: the shape of test_moe_gemm2_numeric of tests/kernels/test_moe_gemm_2stage.py.
MOE_GEMM2_LIFT = {
    "t8": (8, 256, 128, 4, 2, 16, 64, 128),
}
# name -> (batch, seq_len, heads, kv_heads, head_dim, block_m, flat_work_group_size): bf16, causal, with LSE, the
# N32 tile; the shape of tests/kernels/test_flash_attn_fwd.py::test_lse_dense[2-256-8-8-128-dtype0-True].
FLASH_ATTN_GENERIC = {
    "s256": (2, 256, 8, 8, 128, 64, 128),
}
# The lock keeps one configuration per kernel as text, to read in a review; the others as one digest line per part.
FULL_LOCK = ("small512", "fp8_m33", "c128", "bf16_v128", "t8", "s256")


def _i8(t):
    return t.view(torch.int8)


def fp8_gemm_8wave(name):
    """(launcher, arguments) of one configuration of ``fp8_gemm_8wave_region.py``, as the test passes them with
    ``static_weight_scale=True``."""
    from fp8_gemm_8wave_region import compile_fp8_gemm_8w

    M, N, K, tile_m, tile_n, b_preshuffled = FP8_GEMM_8WAVE[name]
    lock = True if name in FULL_LOCK else "digest"
    launch = compile_fp8_gemm_8w(K=K, BLOCK_M=tile_m, BLOCK_N=tile_n, b_preshuffled=b_preshuffled, lock=lock)
    a = torch.zeros(M, K, dtype=torch.float8_e4m3fn)
    b = torch.zeros(N, K, dtype=torch.float8_e4m3fn)  # the preshuffle permutes values, not the shape
    c = torch.zeros((M, N), dtype=torch.bfloat16)
    args = (
        _i8(a).contiguous().view(-1),
        flyc.from_torch_tensor(_i8(b).contiguous().view(-1)),
        c.view(-1),
        flyc.from_torch_tensor(torch.ones(M)),
        flyc.from_torch_tensor(torch.ones(N)),
        M,
        N,
        fx.Stream(None),
    )
    return launch, args


def preshuffle_gemm(name):
    """(launcher, arguments) of one configuration of ``preshuffle_gemm_region.py``, as the test passes them."""
    from preshuffle_gemm_region import compile_preshuffle_gemm

    M, N, K, tile_m, tile_n, tile_k, waves_per_eu = PRESHUFFLE_GEMM[name]
    lock = True if name in FULL_LOCK else "digest"
    launch = compile_preshuffle_gemm(
        N=N,
        K=K,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        in_dtype="fp8",
        out_dtype="bf16",
        waves_per_eu=waves_per_eu,
        use_async_copy=True,
        xcd_swizzle=0,
        lock=lock,
    )
    rows = (M + tile_m - 1) // tile_m * tile_m  # the output is allocated for whole tiles of M
    c = torch.zeros((rows, N), dtype=torch.bfloat16)[:M]
    a = torch.zeros(M * K, dtype=torch.int8)
    b = torch.zeros(N * K, dtype=torch.int8)
    bias = torch.empty(0, dtype=torch.bfloat16)  # no epilogue
    args = (c.contiguous().view(-1), a, b, torch.ones(M), torch.ones(N), bias, M, N, fx.Stream(None))
    return launch, args


def conv3d_implicit_fp8(name):
    """(launcher, arguments) of one configuration of ``conv3d_implicit_fp8_region.py``, as the host wrapper of
    ``kernels/conv/conv3d_implicit_fp8.py`` passes them: default WGM 8, no bias, the activation transposed to
    NDHWC and the weight padded to whole K tiles."""
    from conv3d_implicit_fp8_region import compile_conv3d_implicit_fp8

    from kernels.conv.conv3d_implicit_fp8 import _pad_channels

    n, c, d, h, w, k, stride, pad = CONV3D_FP8[name]
    c = _pad_channels(c)
    do, ho, wo = ((x + 2 * pad - 3) // stride + 1 for x in (d, h, w))
    crs_pad = max(256, (c * 27 + 127) // 128 * 128)
    lock = True if name in FULL_LOCK else "digest"
    launch = compile_conv3d_implicit_fp8(n, c, d, h, w, k, 3, 3, 3, *(stride,) * 3, *(pad,) * 3, False, 8, lock=lock)
    y = torch.zeros(n * k * do * ho * wo, dtype=torch.bfloat16)
    x = torch.zeros(n * d * h * w * c, dtype=torch.int8)
    weight = torch.zeros(k * crs_pad, dtype=torch.int8)
    bias = torch.zeros(1, dtype=torch.float32)  # unread without a bias
    args = tuple(flyc.from_torch_tensor(t) for t in (y, x, weight, bias)) + (fx.Stream(None),)
    return launch, args


def pa_decode_tile_qk(name):
    """(launcher, arguments) of one configuration of ``pa_decode_tile_qk_region.py``, as ``pa_decode_tile`` of
    ``kernels/attention/pa_decode_tile.py`` passes them for BF16 KV: the vectorized 5D K and V caches, the query
    in place of the K and V scales, the partial results flattened."""
    from pa_decode_tile_qk_region import compile_pa_decode_tile

    nseq, ctx, bs, hq, hkv, d, dv, nparts, ql = PA_DECODE_BF16[name]
    lock = True if name in FULL_LOCK else "digest"
    launch = compile_pa_decode_tile(
        head_dim=d,
        v_head_dim=dv,
        query_group_size=hq // hkv,
        block_size=bs,
        num_partitions=nparts,
        softmax_scale=d**-0.5,
        query_dtype="bf16",
        query_length=ql,
        kv_dtype="bf16",
        lock=lock,
    )["launch"]
    blocks = nseq * ((ctx + bs - 1) // bs)
    rows = ql * (hq // hkv)
    q = torch.zeros((nseq * ql, hq, d), dtype=torch.bfloat16)
    k_cache = torch.zeros((blocks, hkv, d // 8, bs, 8), dtype=torch.bfloat16)
    v_cache = torch.zeros((blocks, hkv, bs // 8, dv, 8), dtype=torch.bfloat16)
    out = torch.zeros((nseq * ql, hq, dv), dtype=torch.bfloat16)
    pmax = torch.zeros(nseq * hkv * nparts * rows)
    psum = torch.zeros(nseq * hkv * nparts * rows)
    pout = torch.zeros(nseq * hkv * nparts * rows * dv, dtype=torch.bfloat16)
    tables = torch.arange(blocks, dtype=torch.int32).reshape(nseq, -1)
    ctx_lens = torch.full((nseq,), ctx, dtype=torch.int32)
    args = (out, pmax, psum, pout, q, k_cache, v_cache, tables, ctx_lens, q, q)
    args += (tables.shape[1], nseq, hkv, 0, 0, int(q.stride(0)), int(q.stride(1)), fx.Stream(None))
    return launch, args


def moe_gemm2_lift(name):
    """(launcher, arguments) of one configuration of ``moe_gemm2_lift_region.py``, as the test passes them: the
    routing buffers at the sizes of its sorting (all zero), the fp8 type of the architecture."""
    from moe_gemm2_lift_region import compile_moe_gemm2

    tokens, model_dim, inter_dim, experts, topk, tile_m, tile_n, tile_k = MOE_GEMM2_LIFT[name]
    launch = compile_moe_gemm2(
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        doweight_stage2=True,
        out_dtype="bf16",
        accumulate=True,
        in_dtype="fp8",
        lock=name in FULL_LOCK,
    )
    fp8 = torch.float8_e4m3fn if "gfx95" in os.environ.get("FLYDSL_GPU_ARCH", "") else torch.float8_e4m3fnuz
    padded = tokens * topk + experts * tile_m - topk
    blocks = (padded + tile_m - 1) // tile_m
    out = torch.zeros((tokens, model_dim), dtype=torch.bfloat16)
    x = torch.zeros(tokens * topk * inter_dim, dtype=fp8)
    w = torch.zeros(experts * model_dim * inter_dim, dtype=fp8)
    args = (
        out,
        x,
        w,
        torch.zeros(tokens * topk, dtype=torch.float32),
        torch.zeros(experts * model_dim, dtype=torch.float32),
        torch.zeros(padded, dtype=torch.int32),
        torch.zeros(blocks, dtype=torch.int32),
        torch.zeros(padded, dtype=torch.float32),
        torch.zeros(1, dtype=torch.int32),
        tokens,
        model_dim,
        inter_dim,
        blocks,
        fx.Stream(None),
    )
    return launch, args


def flash_attn_generic(name):
    """(launcher, arguments) of one configuration of ``flash_attn_generic_region.py``: the kernel's jit with the
    compile hints its launcher sets, and the arguments of the dense launch (the unused slots take the output)."""
    from flash_attn_generic_region import build_flash_attn_func_module

    b, s, h, hkv, d, block_m, fwg = FLASH_ATTN_GENERIC[name]
    lock = True if name in FULL_LOCK else "digest"
    launch = build_flash_attn_func_module(
        num_heads=h,
        head_dim=d,
        causal=True,
        dtype_str="bf16",
        num_kv_heads=hkv,
        block_m=block_m,
        flat_work_group_size=fwg,
        path_tag="N32",
        return_lse=True,
        lock=lock,
    )
    cells = dict(zip(launch.__code__.co_freevars, (c.cell_contents for c in launch.__closure__)))
    jit = flyc.compile[cells["_fmha_compile_hints"]](cells["launch_flash_attn_generic"])
    q = torch.zeros(b, s, h, d, dtype=torch.bfloat16)
    k = torch.zeros(b, s, hkv, d, dtype=torch.bfloat16)
    v = torch.zeros(b, s, hkv, d, dtype=torch.bfloat16)
    o = torch.zeros(b, s, h, d, dtype=torch.bfloat16)
    lse = torch.zeros(b, h, s, dtype=torch.float32)
    return jit, (q, k, v, o, lse, o, o, o, 0, b, s, s, fx.Stream(None))


# case name -> (architectures, builder, configuration); the case name is the configuration prefixed by the kernel.
# The GEMM and conv kernels load 16 bytes per lane into LDS, which only gfx950 has; the preshuffle regions also need
# its 16x16x128 scaled MFMA. The paged-attention, MoE stage-2 and flash-attention files compile for gfx942 too.
CASES = {f"fp8_gemm_8wave/{name}": (("gfx950",), fp8_gemm_8wave, name) for name in FP8_GEMM_8WAVE}
CASES.update({f"preshuffle_gemm/{name}": (("gfx950",), preshuffle_gemm, name) for name in PRESHUFFLE_GEMM})
CASES.update({f"conv3d_implicit_fp8/{name}": (("gfx950",), conv3d_implicit_fp8, name) for name in CONV3D_FP8})
CASES.update({f"pa_decode_tile_qk/{name}": (("gfx942", "gfx950"), pa_decode_tile_qk, name) for name in PA_DECODE_BF16})
CASES.update({f"moe_gemm2_lift/{name}": (("gfx942", "gfx950"), moe_gemm2_lift, name) for name in MOE_GEMM2_LIFT})
CASES.update(
    {f"flash_attn_generic/{name}": (("gfx942", "gfx950"), flash_attn_generic, name) for name in FLASH_ATTN_GENERIC}
)
