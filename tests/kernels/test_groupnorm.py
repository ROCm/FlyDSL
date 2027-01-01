#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""GPU device correctness tests for GroupNorm (+ optional fused SiLU)."""

import pytest
import torch
import torch.nn.functional as F

from kernels.norm.groupnorm_kernel import groupnorm, groupnorm_fwd

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]


def _tolerances(dt: torch.dtype):
    if dt == torch.float32:
        return 1e-4, 1e-4
    if dt == torch.float16:
        return 5e-3, 5e-3
    return 2e-2, 2e-2


def _ref_groupnorm(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    *,
    channels_last: bool,
    act: str,
):
    out_dtype = x.dtype
    if channels_last:
        perm_to_cf = (0, x.ndim - 1, *range(1, x.ndim - 1))
        perm_to_cl = (0, *range(2, x.ndim), 1)
        x_cf = x.permute(perm_to_cf).contiguous().to(torch.float32)
    else:
        x_cf = x.to(torch.float32)

    N = x_cf.shape[0]
    xg = x_cf.reshape(N, num_groups, -1)
    mean = xg.mean(dim=-1)
    var = xg.var(dim=-1, correction=0)
    rstd = torch.rsqrt(var + eps)

    w_f32 = None if weight is None else weight.to(torch.float32)
    b_f32 = None if bias is None else bias.to(torch.float32)
    y_cf = F.group_norm(x_cf, num_groups, w_f32, b_f32, eps)
    if act == "silu":
        y_cf = F.silu(y_cf)
    y = y_cf.permute(perm_to_cl).contiguous() if channels_last else y_cf
    return y.to(out_dtype), mean, rstd


@pytest.mark.parametrize(
    "cf_shape,num_groups,layout_pair",
    [
        # Wan 2.1 3D & 2D group ratios (D = 3, 6, 12) + odd spatial sizes
        ((1, 96, 3, 35, 63), 32, ("NCDHW", "NDHWC")),
        ((2, 192, 2, 24, 40), 32, ("NCDHW", "NDHWC")),
        ((1, 384, 3, 17, 29), 32, ("NCDHW", "NDHWC")),
        ((4, 96, 53, 71), 32, ("NCHW", "NHWC")),
        # MiniMax-H3 channel widths (C = 128, 256, 512, 1024; D = 4, 8, 16, 32)
        ((1, 128, 5, 64, 64), 32, ("NCDHW", "NDHWC")),
        ((3, 256, 32, 32), 32, ("NCHW", "NHWC")),
        ((1, 512, 4, 16, 16), 32, ("NCDHW", "NDHWC")),
        ((2, 1024, 8, 8), 32, ("NCHW", "NHWC")),  # small working set -> s_splits == 1
        # 1D (NCW / NWC) and 2D trivial spatial (channels_first / channels_last)
        ((5, 64, 257), 16, ("NCW", "NWC")),
        ((8, 128), 32, ("channels_first", "channels_last")),
        # Boundary group counts: G=1 (LayerNorm) and G=C (InstanceNorm)
        ((2, 64, 19, 23), 1, ("NCHW", "NHWC")),
        ((2, 64, 19, 23), 64, ("NCHW", "NHWC")),
        # Non-multiple-of-8 generic channels-last fallback (C=30, G=6 and C=72, G=9)
        ((2, 30, 15, 17), 6, ("NCHW", "NHWC")),
        ((2, 72, 16, 20), 9, ("NCHW", "NHWC")),
    ],
)
@pytest.mark.parametrize("act", ["none", "silu"])
def test_groupnorm_layouts_and_shapes_bf16(cf_shape, num_groups, layout_pair, act):
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    device = torch.device("cuda")
    cf_layout, cl_layout = layout_pair
    C = cf_shape[1]

    torch.manual_seed(42 + C + num_groups)
    x_cf = (torch.randn(cf_shape, device=device, dtype=torch.float32) * 1.2 + 0.3).to(torch.bfloat16)
    w = (torch.randn((C,), device=device, dtype=torch.float32) * 0.4 + 1.0).to(torch.bfloat16)
    b = (torch.randn((C,), device=device, dtype=torch.float32) * 0.3).to(torch.bfloat16)

    y_cf, mean_cf, rstd_cf = groupnorm_fwd(
        x_cf, num_groups, w, b, eps=1e-5, layout=cf_layout, act=act, store_stats=True
    )
    ref_cf, ref_mean, ref_rstd = _ref_groupnorm(x_cf, num_groups, w, b, 1e-5, channels_last=False, act=act)
    rtol, atol = _tolerances(torch.bfloat16)
    torch.testing.assert_close(y_cf, ref_cf, rtol=rtol, atol=atol)
    torch.testing.assert_close(mean_cf, ref_mean, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(rstd_cf, ref_rstd, rtol=5e-3, atol=5e-3)

    if x_cf.ndim == 2:
        x_cl = x_cf.clone()
    else:
        perm_to_cl = (0, *range(2, x_cf.ndim), 1)
        x_cl = x_cf.permute(perm_to_cl).contiguous()

    y_cl, mean_cl, rstd_cl = groupnorm_fwd(
        x_cl, num_groups, w, b, eps=1e-5, layout=cl_layout, act=act, store_stats=True
    )
    ref_cl, _, _ = _ref_groupnorm(x_cl, num_groups, w, b, 1e-5, channels_last=True, act=act)
    torch.testing.assert_close(y_cl, ref_cl, rtol=rtol, atol=atol)
    torch.testing.assert_close(mean_cl, ref_mean, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(rstd_cl, ref_rstd, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize(
    "act_dtype,affine_dtype",
    [
        (torch.float16, torch.float16),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    ],
)
@pytest.mark.parametrize("has_w,has_b", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("layout", ["NDHWC", "NCDHW"])
def test_groupnorm_dtypes_and_optional_affine(act_dtype, affine_dtype, has_w, has_b, layout):
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    device = torch.device("cuda")
    C, G = 128, 32
    channels_last = layout == "NDHWC"
    shape = (2, 4, 24, 32, C) if channels_last else (2, C, 4, 24, 32)

    torch.manual_seed(101)
    x = (torch.randn(shape, device=device, dtype=torch.float32) * 0.8 - 0.2).to(act_dtype)
    w = (torch.randn((C,), device=device, dtype=torch.float32) * 0.5 + 0.9).to(affine_dtype) if has_w else None
    b = (torch.randn((C,), device=device, dtype=torch.float32) * 0.2).to(affine_dtype) if has_b else None

    got = groupnorm(x, G, weight=w, bias=b, eps=1e-6, layout=layout, act="silu")
    ref, _, _ = _ref_groupnorm(x, G, w, b, 1e-6, channels_last=channels_last, act="silu")
    rtol, atol = _tolerances(act_dtype)
    torch.testing.assert_close(got, ref, rtol=rtol, atol=atol)


def test_welford_large_dc_offset_and_extreme_silu():
    """Verify Chan/Welford avoids E[X^2]-E[X]^2 cancellation and SiLU avoids exp(-y) NaN."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    device = torch.device("cuda")
    N, H, W, C, G = 1, 256, 512, 64, 16

    # 1. Mean = 1,000.0, std = 0.05 (var = 2.5e-3, while 1 ULP of mean^2 = 1e6 in fp32 is 0.0625 >> var):
    #    naive fp32 sumsq/K - mean^2 collapses completely, while Chan/Welford stays accurate to < 2e-3.
    torch.manual_seed(777)
    noise = torch.randn((N, H, W, C), device=device, dtype=torch.float32) * 0.05
    x_cl = noise + 1000.0
    w = torch.ones((C,), device=device, dtype=torch.float32)
    b = torch.zeros((C,), device=device, dtype=torch.float32)

    got_cl = groupnorm(x_cl, G, w, b, eps=1e-8, layout="NHWC", act="none")
    x_cf = x_cl.permute(0, 3, 1, 2).contiguous()
    got_cf = groupnorm(x_cf, G, w, b, eps=1e-8, layout="NCHW", act="none")

    ref_f64 = F.group_norm(x_cf.to(torch.float64), G, w.to(torch.float64), b.to(torch.float64), 1e-8).to(torch.float32)
    torch.testing.assert_close(got_cf, ref_f64, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(got_cl, ref_f64.permute(0, 2, 3, 1).contiguous(), rtol=2e-3, atol=2e-3)

    # 2. Even more extreme Mean = 10,000.0, std = 0.01 (var = 1e-4 vs 1 ULP at 1e8 = 8.0):
    #    verify rstd (~100.0) matches fp64 within 1% and output stays within fp32 mean-ULP bound (0.05).
    x_cl_10k = (noise * 0.2) + 10000.0
    x_cf_10k = x_cl_10k.permute(0, 3, 1, 2).contiguous()
    got_10k_cl, _, rstd_10k_cl = groupnorm_fwd(x_cl_10k, G, w, b, eps=1e-8, layout="NHWC", store_stats=True)
    got_10k_cf, _, rstd_10k_cf = groupnorm_fwd(x_cf_10k, G, w, b, eps=1e-8, layout="NCHW", store_stats=True)
    ref_10k_f64 = F.group_norm(x_cf_10k.to(torch.float64), G, w.to(torch.float64), b.to(torch.float64), 1e-8)
    ref_rstd_10k = torch.rsqrt(x_cf_10k.to(torch.float64).reshape(N, G, -1).var(dim=-1, correction=0) + 1e-8).float()
    torch.testing.assert_close(rstd_10k_cl, ref_rstd_10k, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(rstd_10k_cf, ref_rstd_10k, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got_10k_cf, ref_10k_f64.float(), rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(got_10k_cl, ref_10k_f64.float().permute(0, 2, 3, 1).contiguous(), rtol=5e-2, atol=5e-2)

    # Extreme post-norm affine values [-120, +120] through SiLU must produce 0.0 / y with zero NaNs.
    w_big = torch.full((C,), 120.0, device=device, dtype=torch.float32)
    y_extreme = groupnorm(noise, G, w_big, b, eps=1e-5, layout="NHWC", act="silu")
    assert torch.isfinite(y_extreme).all()
    ref_ext, _, _ = _ref_groupnorm(noise, G, w_big, b, 1e-5, channels_last=True, act="silu")
    torch.testing.assert_close(y_extreme, ref_ext, rtol=1e-4, atol=1e-4)


def test_pytorch_channels_last_memory_format_inplace_and_side_stream():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    device = torch.device("cuda")
    C, G = 128, 32

    # 1. 4D torch.channels_last and 5D torch.channels_last_3d zero-copy dispatch + format preservation.
    for shape, mem_fmt in [((2, C, 48, 64), torch.channels_last), ((1, C, 4, 32, 32), torch.channels_last_3d)]:
        x_fmt = (
            (torch.randn(shape, device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16).to(memory_format=mem_fmt)
        )
        w = torch.ones((C,), device=device, dtype=torch.bfloat16)
        b = torch.full((C,), 0.1, device=device, dtype=torch.bfloat16)
        y_fmt = groupnorm(x_fmt, G, w, b, eps=1e-5, layout="channels_first", act="silu")
        assert y_fmt.is_contiguous(memory_format=mem_fmt)
        ref_fmt, _, _ = _ref_groupnorm(x_fmt.contiguous(), G, w, b, 1e-5, channels_last=False, act="silu")
        torch.testing.assert_close(y_fmt.contiguous(), ref_fmt, rtol=2e-2, atol=2e-2)

    # 2. Non-contiguous strided slice launched on an explicit side CUDA stream + in-place out=x + determinism.
    side_stream = torch.cuda.Stream(device=device)
    big = torch.randn((2, 34, 66, C * 2), device=device, dtype=torch.bfloat16)
    x_strided = big[:, 1:33, 1:65, ::2]
    assert not x_strided.is_contiguous()
    w = (torch.randn((C,), device=device, dtype=torch.float32) * 0.3 + 1.0).to(torch.bfloat16)
    b = (torch.randn((C,), device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)

    side_stream.wait_stream(torch.cuda.current_stream(device))
    y_s1 = groupnorm(x_strided, G, w, b, eps=1e-5, layout="NHWC", act="silu", stream=side_stream)
    y_s2 = groupnorm(x_strided, G, w, b, eps=1e-5, layout="NHWC", act="silu", stream=side_stream)
    torch.cuda.current_stream(device).wait_stream(side_stream)
    assert torch.equal(y_s1, y_s2)

    ref_s, _, _ = _ref_groupnorm(x_strided.contiguous(), G, w, b, 1e-5, channels_last=True, act="silu")
    torch.testing.assert_close(y_s1, ref_s, rtol=2e-2, atol=2e-2)

    # In-place out=x on both single-launch (small) and split-launch (large) shapes.
    for ip_shape in [(1, 4, 4, C), (2, 128, 128, C)]:
        x_ip = (torch.randn(ip_shape, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        ref_ip, _, _ = _ref_groupnorm(x_ip, G, w, b, 1e-5, channels_last=True, act="silu")
        ret_ip = groupnorm(x_ip, G, w, b, eps=1e-5, layout="NHWC", act="silu", out=x_ip)
        assert ret_ip.data_ptr() == x_ip.data_ptr()
        torch.testing.assert_close(x_ip, ref_ip, rtol=2e-2, atol=2e-2)

    # Empty batch N == 0 returns empty output and (0, G) stats without launching.
    x_empty = torch.empty((0, 8, 8, C), device=device, dtype=torch.bfloat16)
    y_empty, m_empty, r_empty = groupnorm_fwd(x_empty, G, w, b, layout="NHWC", act="silu", store_stats=True)
    assert y_empty.shape == (0, 8, 8, C)
    assert m_empty.shape == (0, G) and r_empty.shape == (0, G)


def test_large_over_2gib_ndhwc_tensor():
    """Verify 64-bit tile base pointer arithmetic on >2 GiB tensors (> 32-bit signed int32 bytes)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 16 * (1024**3):
        pytest.skip("Requires >= 16 GiB free GPU memory")

    device = torch.device("cuda")
    # 1 * 18 * 256 * 256 * 1024 * 2 bytes = 2.416 GiB (> 2^31 bytes)
    N, D, H, W, C, G = 1, 18, 256, 256, 1024, 32
    x = torch.empty((N, D, H, W, C), device=device, dtype=torch.bfloat16).uniform_(-1.0, 1.0)
    w = torch.linspace(0.5, 1.5, C, device=device, dtype=torch.bfloat16)
    b = torch.linspace(-0.2, 0.2, C, device=device, dtype=torch.bfloat16)

    y, mean, rstd = groupnorm_fwd(x, G, w, b, eps=1e-5, layout="NDHWC", act="silu", store_stats=True)
    # Spot-check last depth frame (past the 2 GiB byte boundary!) against exact fp32 group formula.
    last_frame = x[0, -1].to(torch.float32)  # (H, W, C), located at byte offset ~2.28 GiB
    g_id = G - 1
    d_per_g = C // G
    c_slice = slice(g_id * d_per_g, (g_id + 1) * d_per_g)
    full_group_mean = x[0, :, :, :, c_slice].to(torch.float32).mean()
    full_group_var = x[0, :, :, :, c_slice].to(torch.float32).var(correction=0)
    full_group_rstd = torch.rsqrt(full_group_var + 1e-5)

    torch.testing.assert_close(mean[0, g_id], full_group_mean, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(rstd[0, g_id], full_group_rstd, rtol=5e-3, atol=5e-3)

    expected_tail = F.silu(
        (last_frame[:, :, c_slice] - full_group_mean) * full_group_rstd * w[c_slice].float() + b[c_slice].float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(y[0, -1, :, :, c_slice], expected_tail, rtol=2e-2, atol=2e-2)
