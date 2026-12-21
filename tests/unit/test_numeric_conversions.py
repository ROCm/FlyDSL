#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Device tests for explicit vector conversions and scalar conversions on tensor stores.

The vector rounding tests cover the per-chip instructions selected by convert-rocdl-math-ops
(tests/mlir/Conversion/float_conversions.mlir).
"""

import math
from fractions import Fraction

import pytest

try:
    import torch
except ImportError:
    torch = None

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available", allow_module_level=True)

import flydsl.compiler as flyc
import flydsl.expr as fx

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

N = 8
MODES = {
    "to_nearest_even": None,
    "toward_zero": fx.RoundingMode.toward_zero,
    "to_nearest_away": fx.RoundingMode.to_nearest_away,
    "upward": fx.RoundingMode.upward,
    "downward": fx.RoundingMode.downward,
}
# (significand bits, minimum normal exponent, largest finite value)
FORMATS = {torch.bfloat16: (8, -126, float.fromhex("0x1.FEp127")), torch.float16: (11, -14, 65504.0)}


def exact_round(x, dtype, mode):
    """`x` rounded to `dtype` under `mode`, computed exactly."""
    sig, emin, largest = FORMATS[dtype]
    if math.isnan(x) or math.isinf(x) or x == 0:
        return x
    a = abs(Fraction(x))
    e = math.floor(math.log2(a))
    e -= Fraction(2) ** e > a
    e += Fraction(2) ** (e + 1) <= a
    ulp = Fraction(2) ** (max(e, emin) - sig + 1)
    lo = a // ulp * ulp
    hi = lo + ulp
    grow = (mode == "upward" and x > 0) or (mode == "downward" and x < 0)
    if lo == a:
        r = lo
    elif mode in ("to_nearest_even", "to_nearest_away"):
        tie_up = mode == "to_nearest_away" or (lo / ulp) % 2 == 1
        r = lo if a - lo < hi - a else hi if hi - a < a - lo else (hi if tie_up else lo)
    else:
        r = hi if grow else lo
    r = float(r)
    if r > largest:
        r = math.inf if mode in ("to_nearest_even", "to_nearest_away") or grow else largest
    return math.copysign(r, x)


def ties(base, sig):
    """The midpoint past `base` (with `sig` significand bits) in magnitude, and f32 values next to it."""
    half = math.copysign(2.0 ** (math.floor(math.log2(abs(base))) - sig), base)
    mid = base + half
    return [mid, mid + half / 4096, mid - half / 4096]


VALUES = [
    *ties(1.0, 8),
    *ties(1.0 + 2.0**-7, 8),
    *ties(-1.0, 8),
    *ties(1.0, 11),
    *ties(1.0 + 2.0**-10, 11),
    *ties(-3.0, 11),
    65519.0,
    65520.0,
    -65520.0,
    1.0e6,
    3.4e38,
    -3.4e38,
    2.0**-25,
    -(2.0**-25),
    2.0**-134,
    2.0**-140,
    0.1,
    -0.1,
    0.0,
    -0.0,
    math.inf,
    -math.inf,
    math.nan,
]
VALUES += [0.5] * (-len(VALUES) % N)


def convert(x, dst, out_dtype, mode=None):
    @flyc.kernel
    def kernel(A: fx.Tensor, C: fx.Tensor):
        offset = fx.thread_idx.x * N
        v = fx.generic_load(A.iter + offset, dtype=fx.Float32, count=N)
        fx.generic_store(C.iter + offset, v.to(dst, rounding_mode=mode))

    @flyc.jit
    def launch(A: fx.Tensor, C: fx.Tensor):
        kernel(A, C).launch(grid=(1, 1, 1), block=(x.numel() // N, 1, 1))

    c = torch.empty(x.numel(), dtype=out_dtype, device="cuda")
    launch(x.cuda(), c)
    torch.cuda.synchronize()
    return c.cpu()


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("dst,out_dtype", [(fx.BFloat16, torch.bfloat16), (fx.Float16, torch.float16)])
def test_f32_narrowing_rounds_exactly(dst, out_dtype, mode):
    x = torch.tensor(VALUES, dtype=torch.float32, device="cpu")
    got = convert(x, dst, out_dtype, MODES[mode]).double().tolist()
    want = [exact_round(v, out_dtype, mode) for v in x.double().tolist()]
    bad = [(v, g, w) for v, g, w in zip(x.tolist(), got, want) if not (g == w or (math.isnan(g) and math.isnan(w)))]
    assert not bad, f"{len(bad)} wrong (x, got, want): {bad[:4]}"
    signs = [math.copysign(1, g) == math.copysign(1, w) for g, w in zip(got, want) if g == w == 0]
    assert all(signs), "signed zero lost"


def _native_fp8():
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch.startswith("gfx94"):
        return fx.Float8E4M3FNUZ, torch.float8_e4m3fnuz
    if arch.startswith("gfx95") or arch.startswith("gfx12"):
        return fx.Float8E4M3FN, torch.float8_e4m3fn
    pytest.skip(f"no native fp8 conversion on {arch}")


def test_fp8_round_trip():
    fx_fp8, torch_fp8 = _native_fp8()
    x = torch.linspace(-240.0, 240.0, 64 * N, dtype=torch.float32, device="cpu")

    @flyc.kernel
    def kernel(A: fx.Tensor, Q: fx.Tensor, D: fx.Tensor):
        offset = fx.thread_idx.x * N
        q = fx.generic_load(A.iter + offset, dtype=fx.Float32, count=N).to(fx_fp8)
        fx.generic_store(fx.recast_iter(fx.Uint8, Q.iter) + offset, q.bitcast(fx.Uint8))
        fx.generic_store(D.iter + offset, q.to(fx.Float32))

    @flyc.jit
    def launch(A: fx.Tensor, Q: fx.Tensor, D: fx.Tensor):
        kernel(A, Q, D).launch(grid=(1, 1, 1), block=(64, 1, 1))

    q = torch.empty(x.numel(), dtype=torch.uint8, device="cuda")
    d = torch.empty(x.numel(), dtype=torch.float32, device="cuda")
    launch(x.cuda(), q, d)
    torch.cuda.synchronize()
    want = x.to(torch_fp8)
    assert torch.equal(q.cpu(), want.view(torch.uint8))
    assert torch.equal(d.cpu(), want.float())


def _check_tensor_store(kernel, x, expected, threads=None):
    n = expected.numel()
    threads = threads or n

    @flyc.jit
    def launch(X: fx.Tensor, Out: fx.Tensor, stream: fx.Stream):
        kernel(X, Out).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    # Nonzero high bytes expose partial stores. The second half catches writes past the output.
    fill = {torch.uint8: 3, torch.bool: False}.get(expected.dtype, -3)
    base = torch.full((2 * n,), fill, dtype=expected.dtype, device="cuda")
    launch(x, base[:n], torch.cuda.current_stream())
    torch.testing.assert_close(base[:n], expected, rtol=0, atol=0)
    assert bool((base[n:] == fill).all())


@pytest.mark.parametrize("dtype, buffered", [(torch.uint8, False), (torch.int32, False), (torch.uint8, True)])
def test_tensor_store_mask(dtype, buffered):
    @flyc.kernel
    def kernel(X: fx.Tensor, Out: fx.Tensor):
        if fx.const_expr(buffered):
            Out = fx.rocdl.make_buffer_tensor(Out)
        i = fx.thread_idx.x
        Out[i] = X[i] > 0.0

    x = torch.tensor([-1.0, 0.0, 1.0, 2.0], device="cuda")
    _check_tensor_store(kernel, x, (x > 0).to(dtype))


@pytest.mark.parametrize(
    "dtype, mode",
    [
        (torch.bfloat16, "explicit"),
        (torch.float16, "explicit"),
        (torch.bfloat16, "implicit"),
        (torch.bfloat16, "buffer"),
    ],
)
def test_tensor_store_scaled_value(dtype, mode):
    @flyc.kernel
    def kernel(X: fx.Tensor, Out: fx.Tensor):
        if fx.const_expr(mode == "buffer"):
            X = fx.rocdl.make_buffer_tensor(X)
            Out = fx.rocdl.make_buffer_tensor(Out)
        i = fx.thread_idx.x
        value = X[i] * 0.5
        if fx.const_expr(mode == "explicit"):
            value = value.to(Out.dtype)
        Out[i] = value

    x = torch.tensor([-1.5, 0.0, 1.0, 2.5], dtype=dtype, device="cuda")
    _check_tensor_store(kernel, x, x * 0.5)


@pytest.mark.parametrize(
    "literal, dtype",
    [(0.5, torch.bfloat16), (0.5, torch.float16), (7, torch.float32), (7, torch.int64)],
)
def test_tensor_store_python_number(literal, dtype):
    @flyc.kernel
    def kernel(X: fx.Tensor, Out: fx.Tensor):
        Out[fx.thread_idx.x] = literal

    x = torch.zeros(4, device="cuda")
    _check_tensor_store(kernel, x, torch.full_like(x, literal, dtype=dtype))


@pytest.mark.parametrize(
    "src_dtype, dtype, mode",
    [
        (torch.bfloat16, torch.bfloat16, "scale"),
        (torch.float16, torch.float16, "scale"),
        (torch.bfloat16, torch.bfloat16, "fragment"),
        (torch.bfloat16, torch.bfloat16, "buffer"),
        (torch.float32, torch.bfloat16, "copy"),
        (torch.bfloat16, torch.float32, "copy"),
        (torch.int32, torch.float32, "copy"),
        (torch.float32, torch.int32, "mask"),
        (torch.int8, torch.bool, "copy"),
    ],
)
def test_tensor_store_vector(src_dtype, dtype, mode):
    @flyc.kernel
    def kernel(X: fx.Tensor, Out: fx.Tensor):
        if fx.const_expr(mode == "buffer"):
            Out = fx.rocdl.make_buffer_tensor(Out)
        i = fx.thread_idx.x
        src = fx.slice(fx.logical_divide(X, fx.make_layout(4, 1)), (None, i))
        dst = fx.slice(fx.logical_divide(Out, fx.make_layout(4, 1)), (None, i))
        value = src.load()
        if fx.const_expr(mode == "fragment"):
            frag = fx.make_fragment_like(src)
            frag.store(value * 0.5)
            value = frag.load()
        if fx.const_expr(mode in ("scale", "buffer")):
            value = value * 0.5
        if fx.const_expr(mode == "mask"):
            value = value > 0.0
        dst.store(value)

    x = torch.tensor([-1.5, 0.0, 1.0, 2.5, -3.0, 0.25, 7.0, 100.0], device="cuda").to(src_dtype)
    if dtype == torch.bool:
        x = (x > 0).to(src_dtype)
    if mode == "mask":
        expected = (x > 0).to(dtype)
    elif mode == "copy":
        expected = x.to(dtype)
    else:
        expected = x * 0.5
    _check_tensor_store(kernel, x, expected, threads=x.numel() // 4)
