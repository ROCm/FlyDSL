# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The configurations the region forms are compiled for, with host arguments for a compile without a device.

The arguments are host tensors: they stand for the kernel's arguments (dtype, shape, the static scales of the
weights); nothing is allocated on a device and nothing is launched.
"""

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

# name -> (M, N, K, tile_m, tile_n, b_preshuffled): the 8-wave shape of tests/kernels/test_fp8_gemm_rowscale.py
# and the first row of FP8_GEMM_8WAVE_ROWSCALE_SHAPES of scripts/run_benchmark.sh.
FP8_GEMM_8WAVE = {
    "small512": (512, 2112, 7168, 128, 256, True),
    "bench5120": (5120, 5120, 8320, 256, 256, False),
}
# name -> (M, N, K, tile_m, tile_n, tile_k, waves_per_eu), fp8 with use_async_copy=True: the M=33 shape of
# tests/kernels/test_preshuffle_gemm.py and the first row of GEMM_SHAPES_ASYNC of scripts/run_benchmark.sh.
PRESHUFFLE_GEMM = {
    "fp8_m33": (33, 1024, 2048, 32, 64, 512, None),
    "bench256": (256, 2112, 7168, 64, 64, 256, 2),
}
# name -> (batch, seq_len, heads, kv_heads, head_dim, block_m, flat_work_group_size): bf16, causal, with LSE, the
# N32 tile; the shape of test_lse_dense of tests/kernels/test_flash_attn_fwd.py. One case only: the region form
# has the N32 tile without DMA alone, which no benchmark row takes, and batch and length are launch arguments.
FLASH_ATTN_GENERIC = {
    "s256": (2, 256, 8, 8, 128, 64, 128),
}


def _i8(t):
    return t.view(torch.int8)


def fp8_gemm_8wave(name):
    """(launcher, arguments) of one configuration of ``fp8_gemm_8wave_region.py``, as the test passes them with
    ``static_weight_scale=True``."""
    from fp8_gemm_8wave_region import compile_fp8_gemm_8w

    M, N, K, tile_m, tile_n, b_preshuffled = FP8_GEMM_8WAVE[name]
    launch = compile_fp8_gemm_8w(K=K, BLOCK_M=tile_m, BLOCK_N=tile_n, b_preshuffled=b_preshuffled)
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
    )
    rows = (M + tile_m - 1) // tile_m * tile_m  # the output is allocated for whole tiles of M
    c = torch.zeros((rows, N), dtype=torch.bfloat16)[:M]
    a = torch.zeros(M * K, dtype=torch.int8)
    b = torch.zeros(N * K, dtype=torch.int8)
    bias = torch.empty(0, dtype=torch.bfloat16)  # no epilogue
    args = (c.contiguous().view(-1), a, b, torch.ones(M), torch.ones(N), bias, M, N, fx.Stream(None))
    return launch, args


def flash_attn_generic(name):
    """(launcher, arguments) of one configuration of ``flash_attn_generic_region.py``: the kernel's jit with the
    compile hints its launcher sets, and the arguments of the dense launch (the unused slots take the output)."""
    from flash_attn_generic_region import build_flash_attn_func_module

    b, s, h, hkv, d, block_m, fwg = FLASH_ATTN_GENERIC[name]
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
    )
    cells = dict(zip(launch.__code__.co_freevars, (c.cell_contents for c in launch.__closure__)))
    jit = flyc.compile[cells["_fmha_compile_hints"]](cells["launch_flash_attn_generic"])
    q = torch.zeros(b, s, h, d, dtype=torch.bfloat16)
    k = torch.zeros(b, s, hkv, d, dtype=torch.bfloat16)
    v = torch.zeros(b, s, hkv, d, dtype=torch.bfloat16)
    o = torch.zeros(b, s, h, d, dtype=torch.bfloat16)
    lse = torch.zeros(b, h, s, dtype=torch.float32)
    return jit, (q, k, v, o, lse, o, o, o, 0, b, s, s, fx.Stream(None))


# case name -> (architectures, builder, configuration). The GEMM forms load 16 bytes per lane into LDS, which
# only gfx950 has; the preshuffle form also needs its 16x16x128 scaled MFMA. Flash attention compiles for both.
CASES = {f"fp8_gemm_8wave/{name}": (("gfx950",), fp8_gemm_8wave, name) for name in FP8_GEMM_8WAVE}
CASES.update({f"preshuffle_gemm/{name}": (("gfx950",), preshuffle_gemm, name) for name in PRESHUFFLE_GEMM})
CASES.update(
    {f"flash_attn_generic/{name}": (("gfx942", "gfx950"), flash_attn_generic, name) for name in FLASH_ATTN_GENERIC}
)
