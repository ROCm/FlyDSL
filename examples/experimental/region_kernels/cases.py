# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The configurations the reference kernels are compiled for, and their arguments for a compile without a device.

The arguments are host tensors: they only stand for the kernel's arguments (dtype, shape, the static scales of
the weights), nothing is allocated on a device and nothing is launched.
"""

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
# The lock keeps one configuration per kernel as text, to read in a review; the others as one digest line per part.
FULL_LOCK = ("small512", "fp8_m33", "c128")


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


# case name -> (architectures, builder, configuration); the case name is the configuration prefixed by the kernel.
# Every kernel loads 16 bytes per lane into LDS, which only gfx950 has; the preshuffle regions also need its
# 16x16x128 scaled MFMA.
CASES = {f"fp8_gemm_8wave/{name}": (("gfx950",), fp8_gemm_8wave, name) for name in FP8_GEMM_8WAVE}
CASES.update({f"preshuffle_gemm/{name}": (("gfx950",), preshuffle_gemm, name) for name in PRESHUFFLE_GEMM})
CASES.update({f"conv3d_implicit_fp8/{name}": (("gfx950",), conv3d_implicit_fp8, name) for name in CONV3D_FP8})
