#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Tests for the narrow-M decode path of the gfx950 A16W16 GEMM."""

import os
import sys

import pytest

try:
    import torch
except ImportError:
    torch = None

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available. Skipping GPU tests.", allow_module_level=True)

from flydsl.runtime.device import get_rocm_arch  # noqa: E402

_ARCH = str(get_rocm_arch() or "")
if _ARCH != "gfx950":
    pytest.skip(f"GFX950 A16W16 GEMM tests require gfx950, got {_ARCH}", allow_module_level=True)

import kernels.gemm.gemm_a16w16_gfx950 as kernel_mod  # noqa: E402

_GFX950_CUS = 256
#: The launch FlyDSL's small-M test policy names; the decode path replaces it.
_SMALL_M_LAUNCH = {
    "block_m": 64,
    "block_n": 64,
    "block_k": 64,
    "stages": 5,
    "m_waves": 2,
    "n_waves": 2,
    "group_m": 0,
    "use_half_tile_interleaved": False,
}
_RIGHT_SIZED_LAUNCH = {
    "block_m": 16,
    "block_n": 16,
    "block_k": 256,
    "stages": 4,
    "m_waves": 1,
    "n_waves": 1,
    "group_m": 0,
    "use_half_tile_interleaved": False,
}


def _launch(m, n, k):
    return kernel_mod.pick_decode_launch(m, n, k, num_cus=_GFX950_CUS)


def _bound(a, b, out, ref):
    """One ulp of C plus the task's stock-calibrated fraction of the RMS scale."""
    finfo = torch.finfo(out.dtype)
    scale = ((a.to(torch.float64) * a.to(torch.float64)) @ (b.to(torch.float64) * b.to(torch.float64)).t()).sqrt()
    return finfo.eps * ref.abs() + 7.8e-6 * scale + finfo.tiny * finfo.eps


def _make_inputs(m, n, k, dtype):
    torch.manual_seed(0)
    a = (torch.rand((m, k), device="cuda", dtype=torch.float32) * 2 - 1).to(dtype)
    b = (torch.rand((n, k), device="cuda", dtype=torch.float32) * 2 - 1).to(dtype)
    return a, b


def _check_accuracy(m, n, k, out_dtype, launch=None, stream=None):
    a, b = _make_inputs(m, n, k, torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=out_dtype)
    kernel_mod.gemm_a16w16(
        a,
        b.t(),
        out,
        user_kwargs=dict(_SMALL_M_LAUNCH if launch is None else launch),
        stream=stream or torch.cuda.current_stream(),
        layout="nt",
    )
    (stream or torch.cuda.current_stream()).synchronize()
    ref = a.to(torch.float64) @ b.to(torch.float64).t()
    diff = (out.to(torch.float64) - ref).abs()
    assert bool((diff <= _bound(a, b, out, ref)).all()), f"max |diff| {diff.max().item():.6g}"
    return out


def test_decode_launch_rule_is_geometric():
    # A narrow N needs split-K to fill the machine.
    thin = _launch(1, 64, 7168)
    assert thin is not None
    assert thin.block_n == 16 and thin.split_k > 1
    # A wide N already fills it: no split, a 32-column slab.
    wide = _launch(16, 6016, 7168)
    assert wide is not None
    assert wide.block_n == 32 and wide.split_k == 1
    # The same geometry is independent of M below the 16-row tile.
    assert _launch(1, 2304, 1536) == _launch(16, 2304, 1536)
    # The record's exact 6288-column shape leaves a 16-wide tail in the last
    # 32-wide block; the cshuffle guard writes whole 8-element vectors only.
    tail = _launch(16, 6288, 7168)
    assert tail is not None and tail.block_n == 32 and tail.split_k == 1
    # The gate: no decode launch for an M above the row tile or a shape the
    # DMA/tile layout cannot express.
    assert kernel_mod.DECODE_MAX_M == 16
    assert _launch(0, 2304, 1536) is None
    assert _launch(17, 2304, 1536) is None
    assert _launch(16, 2303, 1536) is None
    assert _launch(16, 2304, 1537) is None


@pytest.mark.parametrize(
    "m, n, k, out_dtype",
    [
        (1, 64, 7168, torch.bfloat16),
        (6, 256, 7168, torch.bfloat16),
        (12, 1536, 7168, torch.bfloat16),
        (16, 6016, 7168, torch.float32),
        (16, 6288, 7168, torch.bfloat16),
        (6, 256, 7168, torch.float32),
    ],
)
def test_decode_path_accuracy(m, n, k, out_dtype):
    _check_accuracy(m, n, k, out_dtype)


def test_named_small_m_launch_takes_the_decode_path(monkeypatch):
    calls = []
    real = kernel_mod.run_decode_gemm

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append((args[8], result))
        return result

    monkeypatch.setattr(kernel_mod, "run_decode_gemm", spy)
    _check_accuracy(6, 256, 7168, torch.bfloat16)
    assert len(calls) == 1
    launch, result = calls[0]
    assert result is True, "the gate must take the decode path, not fall back to stock"
    assert launch.split_k == 4


@pytest.mark.parametrize("case", ["right_sized", "no_launch", "fp16", "bias", "m_above_max"])
def test_stock_paths_are_kept(monkeypatch, case):
    def _boom(*args, **kwargs):
        raise AssertionError("the decode path must not run")

    monkeypatch.setattr(kernel_mod, "run_decode_gemm", _boom)
    if case == "right_sized":
        for m in (1, 4):
            _check_accuracy(m, 256, 7168, torch.bfloat16, launch=_RIGHT_SIZED_LAUNCH)
    elif case == "no_launch":
        _check_accuracy(6, 128, 1536, torch.bfloat16, launch={})
    elif case == "fp16":
        a, b = _make_inputs(6, 128, 1536, torch.float16)
        out = torch.empty((6, 128), device="cuda", dtype=torch.float16)
        kernel_mod.gemm_a16w16(
            a,
            b.t(),
            out,
            user_kwargs=dict(_SMALL_M_LAUNCH),
            stream=torch.cuda.current_stream(),
            layout="nt",
        )
        torch.cuda.synchronize()
    elif case == "bias":
        a, b = _make_inputs(6, 128, 1536, torch.bfloat16)
        bias = torch.zeros((128,), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((6, 128), device="cuda", dtype=torch.bfloat16)
        kernel_mod.gemm_a16w16(
            a,
            b.t(),
            out,
            bias=bias,
            user_kwargs=dict(_SMALL_M_LAUNCH),
            stream=torch.cuda.current_stream(),
            layout="nt",
        )
        torch.cuda.synchronize()
    else:
        _check_accuracy(17, 128, 1536, torch.bfloat16)


def test_decode_split_k_scratch_runs_on_a_non_current_stream(monkeypatch):
    stream = torch.cuda.Stream()
    recorded = []
    real_record_stream = torch.Tensor.record_stream

    def record_stream(tensor, target):
        recorded.append((tensor.data_ptr(), tuple(tensor.shape), tensor.dtype))
        return real_record_stream(tensor, target)

    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    a, b = _make_inputs(6, 256, 7168, torch.bfloat16)
    out = torch.empty((6, 256), device="cuda", dtype=torch.bfloat16)
    kernel_mod.gemm_a16w16(
        a,
        b.t(),
        out,
        user_kwargs=dict(_SMALL_M_LAUNCH),
        stream=stream,
        layout="nt",
    )
    scratch = [entry for entry in recorded if entry[1] == (4 * 6, 256) and entry[2] == torch.float32]
    assert scratch, "the split-K scratch must be recorded on the caller's stream"
    _, scratch_shape, _ = scratch[0]
    # Reuse the caching allocator without synchronizing the caller's stream.
    # The record_stream call above is what keeps the scratch block alive until
    # that stream's kernels finish; the mutation that removes it must fail the
    # recorded-call assertion above.
    junk = torch.empty(scratch_shape, dtype=torch.float32, device="cuda")
    junk.zero_()
    stream.synchronize()
    ref = a.to(torch.float64) @ b.to(torch.float64).t()
    diff = (out.to(torch.float64) - ref).abs()
    assert bool((diff <= _bound(a, b, out, ref)).all()), f"max |diff| {diff.max().item():.6g}"
