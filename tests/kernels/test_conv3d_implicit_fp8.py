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

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import get_rocm_arch
from kernels.conv import conv3d_implicit_fp8 as conv_fp8
from kernels.conv.conv3d_implicit_fp8 import (
    clear_weight_cache,
    compile_conv3d_implicit_fp8,
    conv3d_implicit_fp8,
)

pytestmark = [pytest.mark.rocm_lower]

try:
    _ARCH = get_rocm_arch()
except RuntimeError:
    _ARCH = ""
_IS_CDNA4 = torch.cuda.is_available() and isinstance(_ARCH, str) and _ARCH.startswith("gfx95")
_skip_no_fp8 = pytest.mark.skipif(not _IS_CDNA4, reason=f"FP8 16x16x128 MFMA needs CDNA4 (gfx95x), got {_ARCH}")


def _fp8_cpu(*shape):
    return torch.zeros(shape, dtype=torch.float8_e4m3fn)


# ---------------------------------------------------------------------------
# 1. CPU-only validation, cache-key, weight-cache, and gfx950 ISA lowering tests
# ---------------------------------------------------------------------------


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize(
    "x_shape,w_shape,bad_in,bad_out",
    [
        ((1, 16, 4, 4, 4), (16, 16, 3, 3, 3), "NHWC", "NCDHW"),
        ((1, 16, 4, 4, 4), (16, 16, 3, 3, 3), "NCDHW", "NHWC"),
        ((1, 16, 4, 4), (16, 16, 3, 3), "NDHWC", "NCHW"),
        ((1, 16, 4, 4), (16, 16, 3, 3), "NCHW", "NWC"),
        ((1, 16, 8), (16, 16, 3), "NCHW", "NCW"),
        ((1, 16, 8), (16, 16, 3), "NCW", "INVALID"),
    ],
)
def test_invalid_layouts_raise_value_error(x_shape, w_shape, bad_in, bad_out):
    x = _fp8_cpu(*x_shape)
    w = _fp8_cpu(*w_shape)
    with pytest.raises(ValueError, match="layout must be one of"):
        conv3d_implicit_fp8(x, w, input_layout=bad_in, output_layout=bad_out)


@pytest.mark.l1b_target_dialect
def test_validation_errors_raise_value_error():
    w = _fp8_cpu(16, 16, 3, 3, 3)
    with pytest.raises(ValueError, match="in-channel mismatch"):
        conv3d_implicit_fp8(_fp8_cpu(1, 4, 4, 4, 8), w, input_layout="NDHWC")
    with pytest.raises(ValueError, match="expected FP8 E4M3FN"):
        conv3d_implicit_fp8(torch.zeros((1, 4, 4, 4, 16), dtype=torch.bfloat16), w, input_layout="NDHWC")
    with pytest.raises(ValueError, match="filter is larger than the padded input"):
        conv3d_implicit_fp8(_fp8_cpu(1, 2, 2, 2, 16), w, input_layout="NDHWC")
    with pytest.raises(ValueError, match="bias must be a 1-D tensor"):
        conv3d_implicit_fp8(
            _fp8_cpu(1, 4, 4, 4, 16),
            w,
            bias=torch.zeros((8,), dtype=torch.float32),
            input_layout="NDHWC",
        )


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("in_layout", ["NCDHW", "NDHWC"])
@pytest.mark.parametrize("out_layout", ["NCDHW", "NDHWC"])
def test_empty_batch_3d_shapes(in_layout, out_layout):
    x_shape = (0, 5, 6, 7, 12) if in_layout == "NDHWC" else (0, 12, 5, 6, 7)
    x = _fp8_cpu(*x_shape)
    w = _fp8_cpu(24, 12, 3, 3, 3)
    y = conv3d_implicit_fp8(x, w, padding=1, input_layout=in_layout, output_layout=out_layout)
    expected = (0, 5, 6, 7, 24) if out_layout == "NDHWC" else (0, 24, 5, 6, 7)
    assert y.dtype == torch.bfloat16
    assert tuple(y.shape) == expected


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("in_layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("out_layout", ["NCHW", "NHWC"])
def test_empty_batch_2d_shapes(in_layout, out_layout):
    x_shape = (0, 6, 7, 12) if in_layout == "NHWC" else (0, 12, 6, 7)
    x = _fp8_cpu(*x_shape)
    w = _fp8_cpu(24, 12, 3, 3)
    y = conv3d_implicit_fp8(x, w, padding=1, input_layout=in_layout, output_layout=out_layout)
    expected = (0, 6, 7, 24) if out_layout == "NHWC" else (0, 24, 6, 7)
    assert y.dtype == torch.bfloat16
    assert tuple(y.shape) == expected


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("in_layout", ["NCW", "NWC"])
@pytest.mark.parametrize("out_layout", ["NCW", "NWC"])
def test_empty_batch_1d_shapes(in_layout, out_layout):
    x_shape = (0, 9, 12) if in_layout == "NWC" else (0, 12, 9)
    x = _fp8_cpu(*x_shape)
    w = _fp8_cpu(24, 12, 3)
    y = conv3d_implicit_fp8(x, w, padding=1, input_layout=in_layout, output_layout=out_layout)
    expected = (0, 9, 24) if out_layout == "NWC" else (0, 24, 9)
    assert y.dtype == torch.bfloat16
    assert tuple(y.shape) == expected


@pytest.mark.l1b_target_dialect
def test_ndhwc_skips_transpose_pads_last_dim_and_caches_crs_pad_weight(monkeypatch):
    def _forbid_transpose(*_a, **_kw):
        raise AssertionError("NDHWC input must not invoke _transpose_activation_fp8")

    captured = {}

    def _fake_compile(n, c, d, h, width, k, kt, kh, kw, st, sh, sw, pt, ph, pw, has_bias=False, wgm=1, out_ndhwc=False):
        captured["compile_args"] = (n, c, d, h, width, k, has_bias, wgm, out_ndhwc)

        def _fake_exe(y_t, x_t, w_t, bias_t, stream):
            captured["stream"] = stream

        return _fake_exe

    monkeypatch.setattr(conv_fp8, "_transpose_activation_fp8", _forbid_transpose)
    monkeypatch.setattr(conv_fp8, "compile_conv3d_implicit_fp8", _fake_compile)

    orig_from_torch = flyc.from_torch_tensor
    seen_tensors = []

    def _spy_from_torch(t):
        seen_tensors.append(t)
        return orig_from_torch(t)

    monkeypatch.setattr(flyc, "from_torch_tensor", _spy_from_torch)

    # Unbatched 4-D NDHWC (D=2, H=3, W=4, C=3) -> C pads to 16 and crs=16 < 256 pads to crs_pad=256 once.
    clear_weight_cache()
    x_bf16 = torch.arange(2 * 3 * 4 * 3, dtype=torch.bfloat16).reshape(2, 3, 4, 3) + 1
    x = x_bf16.to(torch.float8_e4m3fn)
    w = torch.ones((5, 3, 1, 1, 1), dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    y = conv3d_implicit_fp8(x, w, input_layout="NDHWC", output_layout="NDHWC", wgm=4)
    assert tuple(y.shape) == (2, 3, 4, 5)
    assert captured["compile_args"] == (1, 16, 2, 3, 4, 5, False, 4, True)

    x_arg = seen_tensors[0].view(2, 3, 4, 16)
    w_arg1 = seen_tensors[1]
    assert torch.equal(x_arg[..., :3], x.view(torch.int8))
    assert (x_arg[..., 3:] == 0).all()
    assert w_arg1.numel() == 5 * 256

    # Second call reuses the exact cached crs_pad buffer; in-place weight mutation invalidates it via _version.
    seen_tensors.clear()
    conv3d_implicit_fp8(x, w, input_layout="NDHWC", output_layout="NDHWC", wgm=4)
    assert seen_tensors[1].data_ptr() == w_arg1.data_ptr()

    w.copy_(torch.zeros_like(w))
    seen_tensors.clear()
    conv3d_implicit_fp8(x, w, input_layout="NDHWC", output_layout="NDHWC", wgm=4)
    assert (seen_tensors[1] == 0).all()


@pytest.mark.l1b_target_dialect
def test_cache_and_autotune_key_distinguish_out_ndhwc(monkeypatch):
    compile_conv3d_implicit_fp8.cache_clear()
    args = (1, 16, 4, 8, 8, 32, 3, 3, 3, 1, 1, 1, 1, 1, 1, False, 8)
    fn_ncdhw = compile_conv3d_implicit_fp8(*args, False)
    fn_ndhwc = compile_conv3d_implicit_fp8(*args, True)
    assert fn_ncdhw is not fn_ndhwc
    assert compile_conv3d_implicit_fp8(*args, False) is fn_ncdhw
    assert compile_conv3d_implicit_fp8(*args, True) is fn_ndhwc

    from kernels.conv import conv3d_autotune

    shapes_seen = []

    def _fake_autotune(kernel, shape, dtype_tag, candidates, device, run_one):
        shapes_seen.append(shape)
        return candidates[0]

    monkeypatch.setattr(conv3d_autotune, "autotune_conv3d", _fake_autotune)
    monkeypatch.setattr(
        conv_fp8,
        "compile_conv3d_implicit_fp8",
        lambda *_a, **_kw: (lambda *_x: None),
    )

    x_ncdhw = _fp8_cpu(1, 16, 4, 4, 4)
    x_ndhwc = _fp8_cpu(1, 4, 4, 4, 16)
    w = _fp8_cpu(32, 16, 3, 3, 3)
    conv3d_implicit_fp8(x_ncdhw, w, padding=1, autotune=True, output_layout="NCDHW")
    conv3d_implicit_fp8(x_ndhwc, w, padding=1, autotune=True, input_layout="NDHWC", output_layout="NDHWC")
    assert len(shapes_seen) == 2
    assert shapes_seen[0] != shapes_seen[1]
    assert shapes_seen[0][-1] is False
    assert shapes_seen[1][-1] is True


def _compile_isa(monkeypatch, tmp_path, *, n=1, c=16, d=1, h=8, w=8, k=32, out_ndhwc=False):
    compile_conv3d_implicit_fp8.cache_clear()
    sub = tmp_path / f"isa_{out_ndhwc}_{d}_{h}_{w}_{k}"
    sub.mkdir()
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(sub))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    exe = compile_conv3d_implicit_fp8(
        n, c, d, h, w, k, 1, 3, 3, 1, 1, 1, 0, 1, 1, has_bias=True, wgm=1, out_ndhwc=out_ndhwc
    )
    y_stub = torch.empty((16,), dtype=torch.bfloat16)
    x_stub = torch.empty((16,), dtype=torch.int8)
    w_stub = torch.empty((256,), dtype=torch.int8)
    b_stub = torch.empty((16,), dtype=torch.float32)
    flyc.compile(
        exe,
        flyc.from_torch_tensor(y_stub),
        flyc.from_torch_tensor(x_stub),
        flyc.from_torch_tensor(w_stub),
        flyc.from_torch_tensor(b_stub),
        fx.Stream(None),
        compile_only=True,
    )
    (isa_path,) = sub.rglob("*_final_isa.s")
    return [line.split(";")[0].split("//")[0].strip() for line in isa_path.read_text().splitlines()]


@pytest.mark.l1b_target_dialect
def test_gfx950_isa_lowering_ncdhw_vs_ndhwc_and_big_out(monkeypatch, tmp_path):
    isa_ncdhw = _compile_isa(monkeypatch, tmp_path, out_ndhwc=False)
    isa_ndhwc = _compile_isa(monkeypatch, tmp_path, out_ndhwc=True)

    assert any(line.startswith("buffer_store_dwordx2") for line in isa_ncdhw)
    assert not any(line.startswith("buffer_store_dwordx2") for line in isa_ndhwc)
    assert any(line.startswith("buffer_store_short") for line in isa_ndhwc)

    isa_big_out = _compile_isa(monkeypatch, tmp_path, d=256, h=256, w=256, k=128, out_ndhwc=True)
    assert any(line.startswith("global_store_short") for line in isa_big_out)
    assert not any(line.startswith("buffer_store_short") for line in isa_big_out)


# ---------------------------------------------------------------------------
# 2. GPU device correctness tests (CDNA4 gfx95x)
# ---------------------------------------------------------------------------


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
        stride=1,
        padding=1,
    )
    if has_bias:
        ref_ncdhw = (ref_ncdhw.float() + bias.view(1, k, 1, 1, 1)).to(torch.bfloat16)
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


@_skip_no_fp8
@pytest.mark.l2_device
def test_conv3d_fp8_side_stream_and_arch_guard(monkeypatch):
    device = torch.device("cuda")
    torch.manual_seed(8700)
    # C=96, 3x3x3 -> crs=2592 != crs_pad=2688, exercising cached crs_pad weight prep across streams.
    x = _fp8(torch.randn((1, 4, 10, 12, 96), device=device, dtype=torch.bfloat16))
    w = _fp8(torch.randn((64, 96, 3, 3, 3), device=device, dtype=torch.bfloat16))
    b = torch.randn((64,), device=device, dtype=torch.float32)

    clear_weight_cache()
    s1 = torch.cuda.Stream(device=device)
    s2 = torch.cuda.Stream(device=device)
    s1.wait_stream(torch.cuda.current_stream(device))
    s2.wait_stream(torch.cuda.current_stream(device))

    y1 = conv3d_implicit_fp8(x, w, bias=b, padding=1, input_layout="NDHWC", output_layout="NDHWC", stream=s1)
    y2 = conv3d_implicit_fp8(x, w, bias=b, padding=1, input_layout="NDHWC", output_layout="NDHWC", stream=s2)
    torch.cuda.current_stream(device).wait_stream(s1)
    torch.cuda.current_stream(device).wait_stream(s2)
    y_default = conv3d_implicit_fp8(x, w, bias=b, padding=1, input_layout="NDHWC", output_layout="NDHWC")
    torch.cuda.synchronize(device)

    assert torch.equal(y1, y_default)
    assert torch.equal(y2, y_default)

    # Non-CDNA4 arch override must fail closed at entry with RuntimeError.
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    with pytest.raises(RuntimeError, match="requires CDNA4"):
        conv3d_implicit_fp8(x, w, padding=1, input_layout="NDHWC", output_layout="NDHWC")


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
