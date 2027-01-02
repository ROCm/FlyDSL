#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Unit, multi-arch ISA-lowering, and GPU device correctness tests for GroupNorm (+ fused SiLU)."""

import pytest
import torch
import torch.nn.functional as F

import flydsl.compiler as flyc
import flydsl.expr as fx
import kernels.norm.groupnorm_kernel as gn_mod
from flydsl.runtime.device import SMEM_CAPACITY_MAP
from kernels.common.kernels_common import dtype_to_elem_type
from kernels.norm.groupnorm_kernel import (
    _MAX_SPLIT_BYTES,
    _nhwc_shared_storage_bytes,
    build_groupnorm_module,
    choose_nhwc_block_threads,
    groupnorm,
    groupnorm_fwd,
    normalize_groupnorm_act,
    parse_groupnorm_layout,
    select_groupnorm_splits,
)

pytestmark = [pytest.mark.rocm_lower]


# ---------------------------------------------------------------------------
# 1. CPU-only validation, LDS capacity bounds, cache-key, and multi-arch ISA
# ---------------------------------------------------------------------------


@pytest.mark.l1b_target_dialect
def test_layout_and_activation_parsing():
    assert parse_groupnorm_layout("NDHWC", ndim=5) is True
    assert parse_groupnorm_layout("nhwc", ndim=4) is True
    assert parse_groupnorm_layout("NWC", ndim=3) is True
    assert parse_groupnorm_layout("channels_last", ndim=2) is True
    assert parse_groupnorm_layout("NCDHW", ndim=5) is False
    assert parse_groupnorm_layout("NCHW", ndim=4) is False
    assert parse_groupnorm_layout("NCW", ndim=3) is False
    assert parse_groupnorm_layout("channels_first", ndim=2) is False

    assert normalize_groupnorm_act(None) == "none"
    assert normalize_groupnorm_act("none") == "none"
    assert normalize_groupnorm_act("SiLU") == "silu"
    assert normalize_groupnorm_act("swish") == "silu"


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize(
    "fn,args,kwargs,match",
    [
        (parse_groupnorm_layout, ("NCHW",), {"ndim": 5}, "requires a 4D tensor"),
        (parse_groupnorm_layout, ("NDHWC",), {"ndim": 4}, "requires a 5D tensor"),
        (parse_groupnorm_layout, ("channels_first",), {"ndim": 1}, "at least 2 dimensions"),
        (parse_groupnorm_layout, ("HWCN",), {}, "unsupported layout"),
        (normalize_groupnorm_act, ("gelu",), {}, "unsupported GroupNorm activation"),
        (build_groupnorm_module, (0, 1, "bf16"), {"arch": "gfx950"}, "C must be > 0"),
        (build_groupnorm_module, (96, 0, "bf16"), {"arch": "gfx950"}, "divisible by positive num_groups"),
        (build_groupnorm_module, (100, 32, "bf16"), {"arch": "gfx950"}, "divisible by positive num_groups"),
        (build_groupnorm_module, (96, 32, "fp8"), {"arch": "gfx950"}, "unsupported dtype_str"),
        (build_groupnorm_module, (96, 32, "f32"), {"weight_dtype_str": "bf16", "arch": "gfx950"}, "GroupNorm supports"),
    ],
)
def test_validation_errors(fn, args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        fn(*args, **kwargs)


@pytest.mark.l1b_target_dialect
def test_host_entry_rejects_non_cuda_tensors():
    x_cpu = torch.zeros((1, 32, 8, 8), dtype=torch.bfloat16)
    w_cpu = torch.ones((32,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA tensor"):
        groupnorm(x_cpu, 8, w_cpu)

    x_meta = torch.empty((1, 8, 8, 32), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="CUDA tensor"):
        groupnorm_fwd(x_meta, 8, w_cpu, layout="NHWC")


@pytest.mark.l1b_target_dialect
def test_nhwc_lds_bounds_and_split_invariants():
    # Vectorized aligned C stays on Path A when LDS fits target architecture capacity,
    # and unaligned C falls back cleanly to Path B.
    for c in (96, 128, 256, 512, 1024):
        use_vec, bt = choose_nhwc_block_threads(c, "bf16", warp_size=64, num_groups=32, smem_capacity=65536)
        assert use_vec is True and bt % 64 == 0
        assert _nhwc_shared_storage_bytes(bt, 8, c // 8, 32) <= 65536
    assert choose_nhwc_block_threads(30, "bf16", warp_size=64, num_groups=6, smem_capacity=65536)[0] is False

    # Boundary C = G = 4096 InstanceNorm: NHWCSharedStorage needs 65,552 B (> 64 KiB).
    # Must fall back to Path B on 64 KiB targets (gfx942, gfx1100) while staying vectorized on gfx950 (160 KiB).
    assert choose_nhwc_block_threads(
        4096, "bf16", warp_size=64, num_groups=4096, smem_capacity=SMEM_CAPACITY_MAP["gfx942"]
    ) == (False, 256)
    assert choose_nhwc_block_threads(
        4096, "bf16", warp_size=32, num_groups=4096, smem_capacity=SMEM_CAPACITY_MAP["gfx1100"]
    ) == (False, 256)
    assert choose_nhwc_block_threads(
        4096, "bf16", warp_size=64, num_groups=4096, smem_capacity=SMEM_CAPACITY_MAP["gfx950"]
    ) == (True, 512)

    # Split selection structural invariants: small working set uses 1 launch; >2 GiB enforces <= 256 MiB/split.
    assert (
        select_groupnorm_splits(
            1, 64, 128, 32, "bf16", channels_last=True, num_cus=256, warp_size=64, smem_capacity=163840
        )
        == 1
    )
    s_3d = select_groupnorm_splits(
        1, 6 * 354 * 642, 96, 32, "bf16", channels_last=True, num_cus=256, warp_size=64, smem_capacity=163840
    )
    assert s_3d > 1
    big_hw = 16 * 512 * 512  # 4 GiB item
    s_big = select_groupnorm_splits(
        1, big_hw, 512, 32, "bf16", channels_last=True, num_cus=16, warp_size=64, smem_capacity=65536
    )
    assert (big_hw * 512 * 2 + s_big - 1) // s_big <= _MAX_SPLIT_BYTES


@pytest.mark.l1b_target_dialect
def test_module_cache_keys_on_arch_and_reuses_across_eps():
    m1 = build_groupnorm_module(96, 32, "bf16", layout="NDHWC", act="none", arch="gfx950")
    m2 = build_groupnorm_module(96, 32, "bf16", layout="NDHWC", act="silu", arch="gfx950")
    m3 = build_groupnorm_module(96, 32, "bf16", layout="NCDHW", act="silu", arch="gfx950")
    m4 = build_groupnorm_module(
        96, 32, "bf16", layout="NDHWC", act="silu", weight_dtype_str="f32", store_stats=True, arch="gfx950"
    )
    m5 = build_groupnorm_module(
        96, 32, "bf16", layout="NDHWC", act="silu", has_weight=False, has_bias=False, arch="gfx950"
    )
    m6 = build_groupnorm_module(96, 32, "bf16", layout="NDHWC", act="silu", arch="gfx942")
    names = {m["launch_single"].func.__name__ for m in (m1, m2, m3, m4, m5, m6)}
    assert len(names) == 6

    # _get_groupnorm_module shares one cached builder across all devices of the same arch and across runtime eps values.
    cached_a = gn_mod._get_groupnorm_module(96, 32, "bf16", "bf16", True, "silu", True, True, False, "gfx950")
    cached_b = gn_mod._get_groupnorm_module(96, 32, "bf16", "bf16", True, "silu", True, True, False, "gfx950")
    assert cached_a is cached_b


def _compile_isa(
    monkeypatch,
    tmp_path,
    *,
    arch: str,
    which: str,
    C: int,
    num_groups: int,
    dtype_str: str = "bf16",
    layout: str = "NDHWC",
    act: str = "silu",
    weight_dtype_str: str | None = None,
    has_weight: bool = True,
    has_bias: bool = True,
    store_stats: bool = False,
):
    tag = f"{arch}_{which}_{C}_{num_groups}_{dtype_str}_{weight_dtype_str}_{layout}_{act}_{int(has_weight)}{int(has_bias)}{int(store_stats)}"
    sub = tmp_path / tag
    sub.mkdir()
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(sub))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    mod = build_groupnorm_module(
        C,
        num_groups,
        dtype_str,
        layout=layout,
        act=act,
        weight_dtype_str=weight_dtype_str,
        has_weight=has_weight,
        has_bias=has_bias,
        store_stats=store_stats,
        arch=arch,
    )
    elem_dtype = dtype_to_elem_type(dtype_str)
    w_dtype = dtype_to_elem_type(weight_dtype_str or dtype_str)

    p_elem = flyc.from_c_void_p(elem_dtype, 0)
    p_w = flyc.from_c_void_p(w_dtype, 0)
    p_f32 = flyc.from_c_void_p(fx.Float32, 0)

    if which == "launch_single":
        flyc.compile(
            mod["launch_single"],
            p_elem,
            p_w,
            p_w,
            p_elem,
            p_f32,
            p_f32,
            2,
            1024,
            1e-5,
            fx.Stream(None),
            compile_only=True,
        )
    elif which == "launch_stats":
        flyc.compile(mod["launch_stats"], p_elem, p_f32, 2, 4096, 8, fx.Stream(None), compile_only=True)
    elif which == "launch_apply":
        flyc.compile(
            mod["launch_apply"],
            p_elem,
            p_f32,
            p_w,
            p_w,
            p_elem,
            p_f32,
            p_f32,
            2,
            4096,
            8,
            1e-5,
            fx.Stream(None),
            compile_only=True,
        )
    else:
        raise AssertionError(f"unknown launcher {which}")

    (isa_path,) = sub.rglob("*_final_isa.s")
    return isa_path.read_text()


def _extract_group_segment_fixed_size(isa_text: str) -> int:
    for line in isa_text.splitlines():
        s = line.strip()
        if s.startswith(".amdhsa_group_segment_fixed_size"):
            return int(s.split()[1])
    raise AssertionError("missing .amdhsa_group_segment_fixed_size in ISA")


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("which", ["launch_single", "launch_stats", "launch_apply"])
@pytest.mark.parametrize("layout", ["NDHWC", "NCDHW"])
def test_gfx950_isa_lowering_and_zero_spill(monkeypatch, tmp_path, which, layout):
    isa_text = _compile_isa(
        monkeypatch,
        tmp_path,
        arch="gfx950",
        which=which,
        C=96,
        num_groups=32,
        dtype_str="bf16",
        layout=layout,
        act="silu",
        store_stats=True,
    )
    lines = [line.split(";")[0].split("//")[0].strip() for line in isa_text.splitlines()]
    assert any(line.startswith("buffer_load_dwordx4") for line in lines)
    if which in ("launch_single", "launch_apply"):
        assert any(line.startswith("v_cvt_pk_bf16_f32") for line in lines)
        assert any(line.startswith("v_rsq_f32") for line in lines)
        assert any(line.startswith("v_exp_f32") for line in lines)
        assert any(line.startswith("buffer_store_dwordx4") for line in lines)
    assert "amdhsa_private_segment_fixed_size 0" in isa_text


@pytest.mark.l1b_target_dialect
def test_multi_arch_lds_fit_and_zero_spill(monkeypatch, tmp_path):
    # 1. gfx950 with fp32 affine weights on bf16 activations (MiniMax-H3 C=128, G=32).
    isa_f32w = _compile_isa(
        monkeypatch,
        tmp_path,
        arch="gfx950",
        which="launch_single",
        C=128,
        num_groups=32,
        dtype_str="bf16",
        weight_dtype_str="f32",
        layout="NDHWC",
        act="none",
    )
    assert "amdhsa_private_segment_fixed_size 0" in isa_f32w

    # 2. gfx950 generic non-vec8 channels-last fallback (C=30, G=6, no affine).
    isa_gen = _compile_isa(
        monkeypatch,
        tmp_path,
        arch="gfx950",
        which="launch_single",
        C=30,
        num_groups=6,
        dtype_str="f16",
        layout="NHWC",
        act="silu",
        has_weight=False,
        has_bias=False,
    )
    assert "amdhsa_private_segment_fixed_size 0" in isa_gen

    # 3. gfx942 (CDNA3) software RNE bf16 pack + C=G=4096 64 KiB LDS bound check.
    isa_942 = _compile_isa(
        monkeypatch,
        tmp_path,
        arch="gfx942",
        which="launch_apply",
        C=128,
        num_groups=32,
        dtype_str="bf16",
        layout="NDHWC",
        act="silu",
    )
    lines_942 = [line.split(";")[0].split("//")[0].strip() for line in isa_942.splitlines()]
    assert not any(line.startswith("v_cvt_pk_bf16_f32") for line in lines_942)
    assert "amdhsa_private_segment_fixed_size 0" in isa_942

    isa_942_4k = _compile_isa(
        monkeypatch,
        tmp_path,
        arch="gfx942",
        which="launch_single",
        C=4096,
        num_groups=4096,
        dtype_str="bf16",
        layout="NHWC",
        act="silu",
    )
    assert _extract_group_segment_fixed_size(isa_942_4k) <= SMEM_CAPACITY_MAP["gfx942"]
    assert "amdhsa_private_segment_fixed_size 0" in isa_942_4k

    # 4. gfx1100 (RDNA3 wave32) compilation for NDHWC (C=96, G=32), NCDHW (C=64, G=8), and NHWC C=G=4096 (<= 64 KiB LDS).
    for rdna_layout, rdna_c, rdna_g in [("NDHWC", 96, 32), ("NCDHW", 64, 8), ("NHWC", 4096, 4096)]:
        isa_rdna = _compile_isa(
            monkeypatch,
            tmp_path,
            arch="gfx1100",
            which="launch_single",
            C=rdna_c,
            num_groups=rdna_g,
            dtype_str="f16",
            layout=rdna_layout,
            act="silu",
        )
        assert _extract_group_segment_fixed_size(isa_rdna) <= SMEM_CAPACITY_MAP["gfx1100"]
        assert "amdhsa_private_segment_fixed_size 0" in isa_rdna


# ---------------------------------------------------------------------------
# 2. GPU device correctness tests
# ---------------------------------------------------------------------------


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


@pytest.mark.l2_device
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


@pytest.mark.l2_device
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


@pytest.mark.l2_device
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


@pytest.mark.l2_device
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

    # Runtime eps changes without recompilation (`_MODULE_CACHE` size invariant).
    x_zero = torch.zeros((1, 8, 8, C), device=device, dtype=torch.float32)
    w_one = torch.ones((C,), device=device, dtype=torch.float32)
    b_zero = torch.zeros((C,), device=device, dtype=torch.float32)
    _, _, r1 = groupnorm_fwd(x_zero, G, w_one, b_zero, eps=1e-2, layout="NHWC", store_stats=True)
    cache_size_before = len(gn_mod._MODULE_CACHE)
    _, _, r2 = groupnorm_fwd(x_zero, G, w_one, b_zero, eps=1e-6, layout="NHWC", store_stats=True)
    assert len(gn_mod._MODULE_CACHE) == cache_size_before
    torch.testing.assert_close(r1, torch.full_like(r1, 10.0), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(r2, torch.full_like(r2, 1000.0), rtol=1e-3, atol=1e-3)

    # Empty batch N == 0 returns empty output and (0, G) stats without launching.
    x_empty = torch.empty((0, 8, 8, C), device=device, dtype=torch.bfloat16)
    y_empty, m_empty, r_empty = groupnorm_fwd(x_empty, G, w, b, layout="NHWC", act="silu", store_stats=True)
    assert y_empty.shape == (0, 8, 8, C)
    assert m_empty.shape == (0, G) and r_empty.shape == (0, G)


@pytest.mark.l2_device
@pytest.mark.large_shape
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
