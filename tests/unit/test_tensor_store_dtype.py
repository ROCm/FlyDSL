#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``tensor[i] = value`` converts Python numbers and DSL scalars to the tensor element type."""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available.", allow_module_level=True)

N = 1024


def _launch(kern, x, out):
    @flyc.jit
    def run(X: fx.Tensor, Out: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        kern(X, Out).launch(grid=(N // 256, 1, 1), block=(256, 1, 1), stream=stream)

    run(x, out, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()


FILL = -3  # negative, so the high bytes of an int64 element are not 0


def _guarded(dtype, fill=FILL):
    # The output is the first N elements; the elements after it must not change.
    base = torch.full((N + 16,), fill, device="cuda", dtype=dtype)
    return base, base[:N]


@flyc.kernel
def _scale_to(X: fx.Tensor, Out: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    Out[i] = (X[i] * 0.5).to(Out.dtype)


@flyc.kernel
def _scale_no_cast(X: fx.Tensor, Out: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    Out[i] = X[i] * 0.5


@flyc.kernel
def _scale_no_cast_buffer(X: fx.Tensor, Out: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    xb = fx.rocdl.make_buffer_tensor(X)
    ob = fx.rocdl.make_buffer_tensor(Out)
    ob[i] = xb[i] * 0.5


@flyc.kernel
def _store_float_literal(X: fx.Tensor, Out: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    Out[i] = 0.5


@flyc.kernel
def _store_int_literal(X: fx.Tensor, Out: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    Out[i] = 7


@flyc.kernel
def _store_mask(X: fx.Tensor, Out: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    Out[i] = X[i] > 0.0


@flyc.kernel
def _store_mask_buffer(X: fx.Tensor, Out: fx.Tensor):
    i = fx.block_idx.x * 256 + fx.thread_idx.x
    ob = fx.rocdl.make_buffer_tensor(Out)
    ob[i] = X[i] > 0.0


@pytest.mark.parametrize(
    "kern, dtype, fill",
    [
        (_store_mask, torch.uint8, 3),
        (_store_mask, torch.int32, FILL),
        (_store_mask_buffer, torch.uint8, 3),
    ],
)
def test_store_mask(kern, dtype, fill):
    x = torch.randn(N, device="cuda")
    base, out = _guarded(dtype, fill=fill)
    _launch(kern, x, out)
    assert bool((out == (x > 0).to(dtype)).all())
    assert bool((base[N:] == fill).all())


@pytest.mark.parametrize(
    "kern, dtype",
    [
        (_scale_to, torch.bfloat16),
        (_scale_to, torch.float16),
        (_scale_no_cast, torch.bfloat16),
        (_scale_no_cast_buffer, torch.bfloat16),
    ],
)
def test_store_scaled_value_matches_torch(kern, dtype):
    x = torch.randn(N, device="cuda").to(dtype)
    base, out = _guarded(dtype)
    _launch(kern, x, out)
    torch.testing.assert_close(out, x * 0.5, rtol=0, atol=0)
    assert bool((base[N:] == FILL).all())


@pytest.mark.parametrize(
    "kern, dtype, expected",
    [
        (_store_float_literal, torch.bfloat16, 0.5),
        (_store_float_literal, torch.float16, 0.5),
        (_store_int_literal, torch.float32, 7.0),
        (_store_int_literal, torch.int64, 7),
    ],
)
def test_python_number_is_converted(kern, dtype, expected):
    x = torch.zeros(N, device="cuda")
    base, out = _guarded(dtype)
    _launch(kern, x, out)
    assert bool((out == expected).all())
    assert bool((base[N:] == FILL).all())
