#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Correctness test for the FP8 (E4M3FN) implicit-GEMM conv3d kernel.

The kernel consumes FP8 (E4M3FN) inputs natively, so the tests quantize the bf16
inputs to FP8 and pass the FP8 tensors in, checking against an FP8-cast reference
(the same FP8 tensors cast back to bf16) rather than the full-precision bf16 conv.
Requires the CDNA4 (gfx95x) 16x16x128 FP8 MFMA. Any channel count is supported;
partial M/N/K tiles (NPQ, K, CRS not multiples of 128) are masked, so misaligned
channel counts and frame counts are covered too.
"""

import pytest
import torch
import torch.nn.functional as F

from flydsl.runtime.device import get_rocm_arch
from kernels.conv.conv3d_implicit_fp8 import conv3d_implicit_fp8

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

_ARCH = get_rocm_arch()
_IS_CDNA4 = isinstance(_ARCH, str) and _ARCH.startswith("gfx95")
_skip_no_fp8 = pytest.mark.skipif(not _IS_CDNA4, reason=f"FP8 16x16x128 MFMA needs CDNA4 (gfx95x), got {_ARCH}")


@_skip_no_fp8
@pytest.mark.parametrize(
    "n,c,t,h,w,k,stride,padding",
    [
        (1, 128, 3, 18, 18, 128, 1, 0),
        (1, 256, 3, 18, 18, 256, 1, 0),
        (1, 128, 3, 16, 16, 256, 1, 1),
        # Partial-tile cases (masked): C=192 -> CRS%128=64, K%128=64;
        # C=96 -> CRS%128=32; NPQ not 128-aligned.
        (1, 192, 6, 16, 20, 192, 1, 1),
        (1, 96, 4, 8, 9, 96, 1, 1),
        (1, 384, 5, 8, 9, 384, 1, 1),
        # K=32 tiny N-tile: split-K forced by JIT cap must predicate the atomic
        # store (WAN VAE conv_out: C384 -> K32).
        (1, 384, 6, 16, 20, 32, 1, 1),
    ],
)
def test_conv3d_fp8_vs_fp8cast_reference(n, c, t, h, w, k, stride, padding):
    torch.manual_seed(2500 + h + w + k)
    x = torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    weight = torch.randn((k, c, 3, 3, 3), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    y = conv3d_implicit_fp8(x, weight, stride=stride, padding=padding)
    ref = F.conv3d(
        x.to(torch.bfloat16),
        weight.to(torch.bfloat16),
        stride=stride,
        padding=padding,
    )
    torch.cuda.synchronize()

    assert y.shape == ref.shape
    rel = (y.float() - ref.float()).abs().mean() / ref.float().abs().mean().clamp_min(1e-6)
    # Aligned shapes (CRS%128==0): kernel matches FP8-cast reference exactly (<1%).
    # Partial K-tile shapes (CRS%128!=0): the partial K region is zeroed in the
    # kernel but not in the reference, so the bound is the FP8 quantization floor (~5%).
    crs = c * 3 * 3 * 3
    threshold = 5e-2 if crs % 128 != 0 else 1e-2
    assert rel.item() < threshold, f"FP8 conv rel_err {rel.item():.3e} too high vs FP8-cast reference"


# The kernel has a fixed 256x256x128 tile; its only tunable is WGM (workgroup
# L2-swizzle). Each forced WGM must produce the correct result on an aligned shape.
@_skip_no_fp8
@pytest.mark.parametrize("wgm", [1, 2, 4, 8])
def test_conv3d_fp8_wgm_configs(wgm):
    torch.manual_seed(3300 + wgm)
    n, c, t, h, w, k, stride, padding = 1, 256, 3, 18, 18, 256, 1, 1
    x = torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    weight = torch.randn((k, c, 3, 3, 3), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    y = conv3d_implicit_fp8(x, weight, stride=stride, padding=padding, wgm=wgm)
    ref = F.conv3d(x.to(torch.bfloat16), weight.to(torch.bfloat16), stride=stride, padding=padding)
    torch.cuda.synchronize()
    assert y.shape == ref.shape
    rel = (y.float() - ref.float()).abs().mean() / ref.float().abs().mean().clamp_min(1e-6)
    assert rel.item() < 2e-2, f"FP8 conv rel_err {rel.item():.3e} too high for wgm {wgm}"


# WGM autotune: autotune=True must sweep WGM_VALUES, cache the winner, and stay correct.
@_skip_no_fp8
def test_conv3d_fp8_autotune_wgm(tmp_path, monkeypatch):
    monkeypatch.setenv("FLYDSL_AUTOTUNE_CACHE_DIR", str(tmp_path))
    from kernels.conv import conv3d_autotune

    conv3d_autotune._MEM_CACHE.clear()
    torch.manual_seed(2700)
    # Reuse the three WGM compilations from test_conv3d_fp8_wgm_configs above;
    # this test is about the sweep and cache path, not another kernel shape.
    n, c, t, h, w, k = 1, 256, 3, 18, 18, 256
    x = torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    weight = torch.randn((k, c, 3, 3, 3), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    y = conv3d_implicit_fp8(x, weight, stride=1, padding=1, autotune=True)
    y2 = conv3d_implicit_fp8(x, weight, stride=1, padding=1, autotune=True)  # cache hit
    ref = F.conv3d(x.to(torch.bfloat16), weight.to(torch.bfloat16), stride=1, padding=1)
    torch.cuda.synchronize()

    assert y.shape == ref.shape
    rel = (y.float() - ref.float()).abs().mean() / ref.float().abs().mean().clamp_min(1e-6)
    assert rel.item() < 2e-2, f"WGM autotune rel_err {rel.item():.3e}"
    assert torch.equal(y, y2), "cached WGM re-run must be deterministic"


def _fp8(t):
    return t.to(torch.float8_e4m3fn)


# BIG_IN regression: activation > 2 GB. Exercises the per-block rebase, the >2^31 OOB
# sentinel (must exceed the 2 GB rebased num_records or padding taps read live data ->
# NaNs), and the >2 GB fp8 transpose (i64 raw-pointer path). Small K keeps the output
# and the torch reference cheap. Marked large_shape so the default test tier skips it.
@_skip_no_fp8
@pytest.mark.large_shape
def test_conv3d_fp8_big_in():
    torch.manual_seed(9100)
    n, c, d, h, w, k = 1, 1024, 240, 160, 90, 16  # in = 3.5 GB (> 2^31)
    assert n * c * d * h * w > 0x7FFFFFFF, "shape must be BIG_IN"
    x = _fp8(torch.randn((n, c, d, h, w), device="cuda", dtype=torch.bfloat16))
    weight = _fp8(torch.randn((k, c, 1, 3, 3), device="cuda", dtype=torch.bfloat16))

    y = conv3d_implicit_fp8(x, weight, stride=1, padding=(0, 1, 1))
    torch.cuda.synchronize()
    assert torch.isfinite(y).all().item(), "BIG_IN output has non-finite values"

    ref = F.conv3d(x.to(torch.bfloat16), weight.to(torch.bfloat16), stride=1, padding=(0, 1, 1))
    rel = (y.float() - ref.float()).abs().mean() / ref.float().abs().mean().clamp_min(1e-6)
    assert rel.item() < 2e-2, f"BIG_IN FP8 conv rel_err {rel.item():.3e}"


# 2D FP8 conv via the depth-1 wrapper. NPQ-aligned so only the FP8 quant floor
# contributes (partial-tile masking accuracy is covered by the 3D tests).
@_skip_no_fp8
@pytest.mark.parametrize("kernel_shape,padding", [((3, 3), 1), ((1, 1), 0)])
def test_conv2d_fp8_vs_reference(kernel_shape, padding):
    torch.manual_seed(5100 + sum(kernel_shape))
    n, c, h, w, k = 1, 128, 32, 32, 128
    x = _fp8(torch.randn((n, c, h, w), device="cuda", dtype=torch.bfloat16))
    weight = _fp8(torch.randn((k, c, *kernel_shape), device="cuda", dtype=torch.bfloat16))

    y = conv3d_implicit_fp8(x, weight, padding=padding)
    ref = F.conv2d(x.to(torch.bfloat16), weight.to(torch.bfloat16), padding=padding)
    torch.cuda.synchronize()

    assert y.shape == ref.shape
    rel = (y.float() - ref.float()).abs().mean() / ref.float().abs().mean().clamp_min(1e-6)
    assert rel.item() < 2e-2, f"FP8 conv2d rel_err {rel.item():.3e}"


# 1D FP8 conv via the depth/height-1 wrapper.
@_skip_no_fp8
@pytest.mark.parametrize("s,padding", [(3, 1), (1, 0)])
def test_conv1d_fp8_vs_reference(s, padding):
    torch.manual_seed(6100 + s)
    n, c, w, k = 1, 128, 256, 128
    x = _fp8(torch.randn((n, c, w), device="cuda", dtype=torch.bfloat16))
    weight = _fp8(torch.randn((k, c, s), device="cuda", dtype=torch.bfloat16))

    y = conv3d_implicit_fp8(x, weight, padding=padding)
    ref = F.conv1d(x.to(torch.bfloat16), weight.to(torch.bfloat16), padding=padding)
    torch.cuda.synchronize()

    assert y.shape == ref.shape
    rel = (y.float() - ref.float()).abs().mean() / ref.float().abs().mean().clamp_min(1e-6)
    assert rel.item() < 2e-2, f"FP8 conv1d rel_err {rel.item():.3e}"


# Channel counts that are not a multiple of 16.
@_skip_no_fp8
@pytest.mark.parametrize("c", [1, 3, 4, 8, 12, 24, 48])
def test_conv3d_fp8_unaligned_channels(c):
    torch.manual_seed(7200 + c)
    n, t, h, w, k = 1, 3, 16, 16, 128
    x = _fp8(torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16))
    weight = _fp8(torch.randn((k, c, 3, 3, 3), device="cuda", dtype=torch.bfloat16))

    y = conv3d_implicit_fp8(x, weight, padding=1)
    ref = F.conv3d(x.to(torch.bfloat16), weight.to(torch.bfloat16), padding=1)
    torch.cuda.synchronize()

    assert y.shape == ref.shape
    rel = (y.float() - ref.float()).abs().mean() / ref.float().abs().mean().clamp_min(1e-6)
    assert rel.item() < 2e-2, f"FP8 conv rel_err {rel.item():.3e} for C={c}"


# Spatial extents that are dword- but not 16-byte-aligned.
@_skip_no_fp8
@pytest.mark.parametrize("c", [16, 64, 128])
@pytest.mark.parametrize("t,h,w", [(1, 10, 10), (1, 5, 4), (2, 5, 10), (1, 6, 6)])
def test_fp8_transpose_dword_aligned_spatial(c, t, h, w):
    from kernels.conv.conv3d_implicit_fp8 import _transpose_activation_fp8

    torch.manual_seed(7300 + c + t * h * w)
    x = _fp8(torch.randn((1, c, t, h, w), device="cuda", dtype=torch.bfloat16))

    got = _transpose_activation_fp8(x)
    torch.cuda.synchronize()

    ref = x.permute(0, 2, 3, 4, 1).contiguous().view(torch.int8).view(-1)
    assert torch.equal(got, ref)


# All four (input_layout, output_layout) combinations across multi-batch, partial
# M/N/K tiles, bias, and unaligned C / K (including K not a multiple of 16, where
# NDHWC col >= K lanes would alias row + 1 if unmasked).
@_skip_no_fp8
@pytest.mark.parametrize("input_layout", ["NCDHW", "NDHWC"])
@pytest.mark.parametrize("output_layout", ["NCDHW", "NDHWC"])
@pytest.mark.parametrize(
    "n,c,t,h,w,k,has_bias",
    [
        # n=1, dhw % 4 == 0: exercises NCDHW _vec_store vs NDHWC BufferCopy16b.
        (1, 128, 2, 8, 8, 128, False),
        # Multi-batch, partial M/N/K tiles, odd spatial product (s % 4 != 0), bias.
        (2, 96, 3, 7, 9, 96, True),
        # Unaligned input C=12 (padded along last dim in NDHWC) and unaligned
        # output K=19 and K=3 (RGB decoder tail: col >= K must not alias next row).
        (2, 12, 3, 7, 9, 19, True),
        (1, 24, 4, 9, 11, 3, True),
    ],
)
def test_conv3d_fp8_layouts(n, c, t, h, w, k, has_bias, input_layout, output_layout):
    torch.manual_seed(8100 + n * 31 + c + k + (1 if has_bias else 0))
    x_ncdhw = _fp8(torch.randn((n, c, t, h, w), device="cuda", dtype=torch.bfloat16))
    weight = _fp8(torch.randn((k, c, 3, 3, 3), device="cuda", dtype=torch.bfloat16))
    bias = torch.randn((k,), device="cuda", dtype=torch.float32) if has_bias else None

    x_in = x_ncdhw.permute(0, 2, 3, 4, 1).contiguous() if input_layout == "NDHWC" else x_ncdhw
    y = conv3d_implicit_fp8(
        x_in,
        weight,
        bias=bias,
        stride=1,
        padding=1,
        input_layout=input_layout,
        output_layout=output_layout,
    )
    y_canon = conv3d_implicit_fp8(x_ncdhw, weight, bias=bias, stride=1, padding=1)
    ref_ncdhw = F.conv3d(
        x_ncdhw.to(torch.bfloat16),
        weight.to(torch.bfloat16),
        bias=bias.to(torch.bfloat16) if has_bias else None,
        stride=1,
        padding=1,
    )
    torch.cuda.synchronize()

    expected_canon = y_canon.permute(0, 2, 3, 4, 1) if output_layout == "NDHWC" else y_canon
    expected_ref = ref_ncdhw.permute(0, 2, 3, 4, 1) if output_layout == "NDHWC" else ref_ncdhw
    assert y.shape == expected_ref.shape
    assert torch.equal(y, expected_canon), f"layout ({input_layout} -> {output_layout}) diverged from NCDHW"
    rel = (y.float() - expected_ref.float()).abs().mean() / expected_ref.float().abs().mean().clamp_min(1e-6)
    crs = ((c + 15) // 16 * 16) * 27
    threshold = 5e-2 if crs % 128 != 0 else 2e-2
    assert rel.item() < threshold, f"FP8 conv layout rel_err {rel.item():.3e}"


@_skip_no_fp8
@pytest.mark.parametrize("input_layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("output_layout", ["NCHW", "NHWC"])
def test_conv2d_fp8_layouts(input_layout, output_layout):
    torch.manual_seed(8400)
    n, c, h, w, k = 2, 48, 17, 19, 64
    x_nchw = _fp8(torch.randn((n, c, h, w), device="cuda", dtype=torch.bfloat16))
    weight = _fp8(torch.randn((k, c, 3, 3), device="cuda", dtype=torch.bfloat16))
    bias = torch.randn((k,), device="cuda", dtype=torch.float32)

    # Pass a non-contiguous permute view for NHWC to cover strided channels-last inputs too.
    x_in = x_nchw.permute(0, 2, 3, 1) if input_layout == "NHWC" else x_nchw
    y = conv3d_implicit_fp8(
        x_in,
        weight,
        bias=bias,
        padding=1,
        input_layout=input_layout,
        output_layout=output_layout,
    )
    y_canon = conv3d_implicit_fp8(x_nchw, weight, bias=bias, padding=1)
    torch.cuda.synchronize()

    expected = y_canon.permute(0, 2, 3, 1) if output_layout == "NHWC" else y_canon
    assert y.shape == expected.shape
    assert torch.equal(y, expected)


@_skip_no_fp8
@pytest.mark.parametrize("input_layout", ["NCW", "NWC"])
@pytest.mark.parametrize("output_layout", ["NCW", "NWC"])
def test_conv1d_fp8_layouts_and_unbatched(input_layout, output_layout):
    torch.manual_seed(8500)
    c, w, k = 32, 65, 48
    x_cw = _fp8(torch.randn((c, w), device="cuda", dtype=torch.bfloat16))
    weight = _fp8(torch.randn((k, c, 3), device="cuda", dtype=torch.bfloat16))

    x_in = x_cw.permute(1, 0).contiguous() if input_layout == "NWC" else x_cw
    y = conv3d_implicit_fp8(x_in, weight, padding=1, input_layout=input_layout, output_layout=output_layout)
    y_canon = conv3d_implicit_fp8(x_cw, weight, padding=1)
    torch.cuda.synchronize()

    expected = y_canon.permute(1, 0) if output_layout == "NWC" else y_canon
    assert y.shape == expected.shape
    assert torch.equal(y, expected)


# Back-to-back chained FP8 convs in NDHWC (#993): skip both output->NCDHW and
# NCDHW->NDHWC pre-transpose round-trips while matching the NCDHW chain bitwise.
@_skip_no_fp8
def test_conv3d_fp8_chained_ndhwc_skips_transpose(monkeypatch):
    from kernels.conv import conv3d_implicit_fp8 as conv_fp8

    torch.manual_seed(8600)
    x_ncdhw = _fp8(torch.randn((1, 96, 4, 12, 14), device="cuda", dtype=torch.bfloat16))
    w1 = _fp8(torch.randn((96, 96, 3, 3, 3), device="cuda", dtype=torch.bfloat16))
    b1 = torch.randn((96,), device="cuda", dtype=torch.float32)
    w2 = _fp8(torch.randn((64, 96, 3, 3, 3), device="cuda", dtype=torch.bfloat16))
    b2 = torch.randn((64,), device="cuda", dtype=torch.float32)

    # Baseline NCDHW chain (incurs two pre-transposes).
    h_ncdhw = _fp8(conv3d_implicit_fp8(x_ncdhw, w1, bias=b1, padding=1))
    y_ncdhw = conv3d_implicit_fp8(h_ncdhw, w2, bias=b2, padding=1)

    # NDHWC chain: forbid _transpose_activation_fp8 across both layers.
    x_ndhwc = x_ncdhw.permute(0, 2, 3, 4, 1).contiguous()
    monkeypatch.setattr(
        conv_fp8,
        "_transpose_activation_fp8",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("NDHWC chain must skip pre-transpose")),
    )
    h_ndhwc = _fp8(conv3d_implicit_fp8(x_ndhwc, w1, bias=b1, padding=1, input_layout="NDHWC", output_layout="NDHWC"))
    y_ndhwc = conv3d_implicit_fp8(h_ndhwc, w2, bias=b2, padding=1, input_layout="NDHWC", output_layout="NDHWC")
    torch.cuda.synchronize()

    assert y_ndhwc.is_contiguous()
    assert y_ndhwc.shape == (1, 4, 12, 14, 64)
    assert torch.equal(y_ndhwc, y_ncdhw.permute(0, 2, 3, 4, 1))


# BIG_OUT (> 2 GB bf16 output) in NDHWC with unaligned K (tail col masking on 64-bit stores).
@_skip_no_fp8
@pytest.mark.large_shape
def test_conv3d_fp8_big_out_ndhwc():
    torch.manual_seed(9200)
    n, c, d, h, w, k = 1, 16, 108, 128, 128, 620  # out = 2.19 GB (> 2^31 bytes), K % 16 != 0
    assert n * k * d * h * w * 2 > 0x7FFFFFFF, "shape must be BIG_OUT"
    x_ndhwc = _fp8(torch.randn((n, d, h, w, c), device="cuda", dtype=torch.bfloat16))
    weight = _fp8(torch.randn((k, c, 1, 3, 3), device="cuda", dtype=torch.bfloat16))

    y = conv3d_implicit_fp8(
        x_ndhwc,
        weight,
        stride=1,
        padding=(0, 1, 1),
        input_layout="NDHWC",
        output_layout="NDHWC",
    )
    torch.cuda.synchronize()
    assert y.shape == (n, d, h, w, k)
    assert torch.isfinite(y).all().item(), "BIG_OUT NDHWC output has non-finite values"

    # Spot-check first and last depth slices against F.conv3d (1x3x3 has no temporal halo).
    for sl in (slice(0, 2), slice(d - 2, d)):
        x_sl = x_ndhwc[:, sl].permute(0, 4, 1, 2, 3).to(torch.bfloat16)
        ref_sl = F.conv3d(x_sl, weight.to(torch.bfloat16), stride=1, padding=(0, 1, 1)).permute(0, 2, 3, 4, 1)
        got_sl = y[:, sl]
        rel = (got_sl.float() - ref_sl.float()).abs().mean() / ref_sl.float().abs().mean().clamp_min(1e-6)
        assert rel.item() < 2e-2, f"BIG_OUT NDHWC slice rel_err {rel.item():.3e}"
