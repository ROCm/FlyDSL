#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""tensor[i] = value: a Python number is converted to the element type; another DSL type raises."""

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


def test_mask_into_uint8_still_allowed():
    x = torch.randn(N, device="cuda")
    base, out = _guarded(torch.uint8, fill=3)
    _launch(_store_mask, x, out)
    assert bool((out == (x > 0).to(torch.uint8)).all())
    assert bool((base[N:] == 3).all())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_store_after_to_matches_torch(dtype):
    x = torch.randn(N, device="cuda").to(dtype)
    base, out = _guarded(dtype)
    _launch(_scale_to, x, out)
    torch.testing.assert_close(out, x * 0.5, rtol=0, atol=0)
    assert bool((base[N:] == FILL).all())


@pytest.mark.parametrize("kern", [_scale_no_cast, _scale_no_cast_buffer])
def test_store_of_other_dtype_raises(kern):
    x = torch.randn(N, device="cuda").to(torch.bfloat16)
    base, out = _guarded(torch.bfloat16)
    with pytest.raises(TypeError, match="must match tensor element type"):
        _launch(kern, x, out)
    assert bool((base == FILL).all())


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
