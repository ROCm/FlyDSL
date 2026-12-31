#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""CPU-only unit and ISA-lowering tests for FP8 Conv3D layout support (#993)."""

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from kernels.conv import conv3d_implicit_fp8 as conv_fp8
from kernels.conv.conv3d_implicit_fp8 import (
    compile_conv3d_implicit_fp8,
    conv3d_implicit_fp8,
)

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


def _fp8_cpu(*shape):
    return torch.zeros(shape, dtype=torch.float8_e4m3fn)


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


def test_ndhwc_skips_transpose_pads_last_dim_and_handles_unbatched(monkeypatch):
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

    # Capture the flattened activation tensor passed to flyc.from_torch_tensor.
    orig_from_torch = flyc.from_torch_tensor
    seen_tensors = []

    def _spy_from_torch(t):
        seen_tensors.append(t)
        return orig_from_torch(t)

    monkeypatch.setattr(flyc, "from_torch_tensor", _spy_from_torch)

    # Unbatched 4-D NDHWC (D=2, H=3, W=4, C=3) -> C must pad along last axis to 16.
    x_bf16 = torch.arange(2 * 3 * 4 * 3, dtype=torch.bfloat16).reshape(2, 3, 4, 3) + 1
    x = x_bf16.to(torch.float8_e4m3fn)
    w = torch.ones((5, 3, 1, 1, 1), dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    y = conv3d_implicit_fp8(x, w, input_layout="NDHWC", output_layout="NDHWC", wgm=4)
    assert tuple(y.shape) == (2, 3, 4, 5)
    assert captured["compile_args"] == (1, 16, 2, 3, 4, 5, False, 4, True)

    x_arg = seen_tensors[0].view(2, 3, 4, 16)
    assert torch.equal(x_arg[..., :3], x.view(torch.int8))
    assert (x_arg[..., 3:] == 0).all()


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
    # Symbolic 1-D memref descriptors matching y (bf16->i8 bytes or bf16), x (i8), weight (i8), bias (f32).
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


def test_gfx950_isa_lowering_ncdhw_vs_ndhwc_and_big_out(monkeypatch, tmp_path):
    # n=1, dhw=64 (% 4 == 0): NCDHW uses vectorized 64-bit buffer stores;
    # NDHWC uses coalesced 16-bit buffer stores along K.
    isa_ncdhw = _compile_isa(monkeypatch, tmp_path, out_ndhwc=False)
    isa_ndhwc = _compile_isa(monkeypatch, tmp_path, out_ndhwc=True)

    assert any(line.startswith("buffer_store_dwordx2") for line in isa_ncdhw)
    assert not any(line.startswith("buffer_store_dwordx2") for line in isa_ndhwc)
    assert any(line.startswith("buffer_store_short") for line in isa_ndhwc)

    # BIG_OUT (> 4 GB: npq * k * 2 = 256*256*256 * 128 * 2 = 4 GiB > 0x7FFFFFFF)
    # must bypass 32-bit buffer descriptors and lower to 64-bit global_store_short.
    isa_big_out = _compile_isa(monkeypatch, tmp_path, d=256, h=256, w=256, k=128, out_ndhwc=True)
    assert any(line.startswith("global_store_short") for line in isa_big_out)
    assert not any(line.startswith("buffer_store_short") for line in isa_big_out)
