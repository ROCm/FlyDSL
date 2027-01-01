#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""CPU-only unit and multi-arch ISA-lowering tests for GroupNorm (+ optional SiLU)."""

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from kernels.common.kernels_common import dtype_to_elem_type
from kernels.norm.groupnorm_kernel import (
    build_groupnorm_module,
    choose_nhwc_block_threads,
    groupnorm,
    groupnorm_fwd,
    normalize_groupnorm_act,
    parse_groupnorm_layout,
    select_groupnorm_splits,
)

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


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


@pytest.mark.parametrize(
    "fn,args,kwargs,match",
    [
        (parse_groupnorm_layout, ("NCHW",), {"ndim": 5}, "requires a 4D tensor"),
        (parse_groupnorm_layout, ("NDHWC",), {"ndim": 4}, "requires a 5D tensor"),
        (parse_groupnorm_layout, ("channels_first",), {"ndim": 1}, "at least 2 dimensions"),
        (parse_groupnorm_layout, ("HWCN",), {}, "unsupported layout"),
        (normalize_groupnorm_act, ("gelu",), {}, "unsupported GroupNorm activation"),
        (build_groupnorm_module, (0, 1, "bf16"), {}, "C must be > 0"),
        (build_groupnorm_module, (96, 0, "bf16"), {}, "divisible by positive num_groups"),
        (build_groupnorm_module, (100, 32, "bf16"), {}, "divisible by positive num_groups"),
        (build_groupnorm_module, (96, 32, "bf16"), {"eps": -1e-5}, "eps must be >= 0"),
        (build_groupnorm_module, (96, 32, "fp8"), {}, "unsupported dtype_str"),
        (build_groupnorm_module, (96, 32, "f32"), {"weight_dtype_str": "bf16"}, "RMSNorm supports"),
    ],
)
def test_validation_errors(fn, args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        fn(*args, **kwargs)


def test_host_entry_rejects_non_cuda_tensors():
    x_cpu = torch.zeros((1, 32, 8, 8), dtype=torch.bfloat16)
    w_cpu = torch.ones((32,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA tensor"):
        groupnorm(x_cpu, 8, w_cpu)

    x_meta = torch.empty((1, 8, 8, 32), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="CUDA tensor"):
        groupnorm_fwd(x_meta, 8, w_cpu, layout="NHWC")


def test_block_threads_and_split_selection():
    # Wan 2.1 C=96 (12 vec8 packs): lcm(12, 64) = 192 on CDNA wave64, lcm(12, 32) = 96 -> 192 on wave32.
    assert choose_nhwc_block_threads(96, "bf16", warp_size=64) == (True, 192)
    assert choose_nhwc_block_threads(96, "bf16", warp_size=32) == (True, 192)
    # MiniMax-H3 C=128, 256, 512, 1024 -> 256 threads.
    for c in (128, 256, 512, 1024):
        assert choose_nhwc_block_threads(c, "bf16", warp_size=64) == (True, 256)
    # Unaligned or huge C falls back cleanly to generic 256-thread path.
    assert choose_nhwc_block_threads(30, "bf16", warp_size=64) == (False, 256)
    assert choose_nhwc_block_threads(72, "bf16", warp_size=64) == (False, 256)

    # Small working set (<= 64 KiB) stays on single-launch kernel (s_splits == 1).
    assert select_groupnorm_splits(1, 64, 128, 32, "bf16", channels_last=True, num_cus=256, warp_size=64) == 1
    # High-res N=1 Wan 2.1 3D [1, 6, 354, 642, 96] splits to 2 blocks/CU (512 blocks) across 256 CUs.
    assert (
        select_groupnorm_splits(1, 6 * 354 * 642, 96, 32, "bf16", channels_last=True, num_cus=256, warp_size=64) == 512
    )
    # >2 GiB single-sample tensor enforces MUBUF-safe split factor even on small-CU devices.
    big_hw = 16 * 512 * 512  # 4,194,304 pixels * 512 * 2B = 4 GiB
    s_big = select_groupnorm_splits(1, big_hw, 512, 32, "bf16", channels_last=True, num_cus=16, warp_size=64)
    assert s_big >= 16


def test_specialization_launcher_names_are_distinct(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    m1 = build_groupnorm_module(96, 32, "bf16", layout="NDHWC", act="none")
    m2 = build_groupnorm_module(96, 32, "bf16", layout="NDHWC", act="silu")
    m3 = build_groupnorm_module(96, 32, "bf16", layout="NCDHW", act="silu")
    m4 = build_groupnorm_module(96, 32, "bf16", layout="NDHWC", act="silu", weight_dtype_str="f32", store_stats=True)
    m5 = build_groupnorm_module(96, 32, "bf16", layout="NDHWC", act="silu", has_weight=False, has_bias=False)

    names = {m["launch_single"].func.__name__ for m in (m1, m2, m3, m4, m5)}
    assert len(names) == 5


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
    )
    elem_dtype = dtype_to_elem_type(dtype_str)
    w_dtype = dtype_to_elem_type(weight_dtype_str or dtype_str)

    p_elem = flyc.from_c_void_p(elem_dtype, 0)
    p_w = flyc.from_c_void_p(w_dtype, 0)
    p_f32 = flyc.from_c_void_p(fx.Float32, 0)

    if which == "launch_single":
        flyc.compile(
            mod["launch_single"], p_elem, p_w, p_w, p_elem, p_f32, p_f32, 2, 1024, fx.Stream(None), compile_only=True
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
            fx.Stream(None),
            compile_only=True,
        )
    else:
        raise AssertionError(f"unknown launcher {which}")

    (isa_path,) = sub.rglob("*_final_isa.s")
    return isa_path.read_text()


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


def test_multi_arch_and_fallback_isa_zero_spill(monkeypatch, tmp_path):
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

    # 3. gfx942 (CDNA3) software RNE bf16 pack (must not emit gfx950-only v_cvt_pk_bf16_f32).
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

    # 4. gfx1100 (RDNA3 wave32) compilation for both NDHWC (C=96, G=32) and NCDHW (C=64, G=8).
    for rdna_layout, rdna_c, rdna_g in [("NDHWC", 96, 32), ("NCDHW", 64, 8)]:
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
        assert "amdhsa_private_segment_fixed_size 0" in isa_rdna
