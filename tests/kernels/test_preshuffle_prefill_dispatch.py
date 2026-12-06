#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""The fp8 prefill launch rule of `compile_preshuffle_gemm`."""

import inspect
import os
import sys

import pytest
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import flydsl.compiler as flyc  # noqa: E402
from flydsl.compiler.jit_function import CompiledFunction, JitFunction  # noqa: E402
from flydsl.runtime.device import get_rocm_arch  # noqa: E402
from kernels.gemm import preshuffle_gemm as pg  # noqa: E402
from kernels.gemm.preshuffle_gemm import compile_preshuffle_gemm  # noqa: E402
from tests.utils import pertoken_quant, shuffle_weight  # noqa: E402

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

ARCH = str(get_rocm_arch())
FP8 = torch.float8_e4m3fn if "gfx95" in ARCH else torch.float8_e4m3fnuz
RTOL = 2.0**-7
ATOL = 1.8e-4

STOCK_TILES = dict(tile_m=64, tile_n=256, tile_k=128)


def test_prefill_fit_guard_rejects_32_bit_buffer_sizes():
    assert pg._prefill_fits(16384, 16384, 2560)
    assert pg._prefill_fits(2048, 4096, 2048)
    # A bytes, B bytes and C bytes each cross the signed 32-bit bound in turn.
    assert not pg._prefill_fits(1 << 20, 16384, 2560)
    assert not pg._prefill_fits(4096, 1 << 17, 16384)
    assert not pg._prefill_fits(16384, 65536, 2048)
    assert not pg._prefill_fits(0, 16384, 2560)


def _dispatch(n_extent=16384, k_extent=2560, cus=512):
    launcher = pg._TileCountLauncher.__new__(pg._TileCountLauncher)
    launcher._stock = object()
    launcher._eight_wave = object()
    launcher._n_extent = int(n_extent)
    launcher._k_extent = int(k_extent)
    launcher.compile_hints = {}
    launcher._min_tiles = cus

    def launch(arg_c, arg_a, arg_b, arg_scale_a, arg_scale_b, arg_bias, i32_m, i32_n, stream):
        pass

    launcher._sig = inspect.signature(launch)
    return launcher


def _args_for_m(m, n=16384):
    return (None, None, None, None, None, None, m, n, None)


@pytest.mark.parametrize(
    "m,n,expected",
    [
        (256, 16384, "stock"),  # 1 x 64 tiles < 512
        (768, 16384, "stock"),  # 3 x 64 = 192 tiles
        (16384, 4096, "8wave"),  # 64 x 16 = 1024 tiles (>= 512: two 256x256 waves over 256 CUs)
        (16896, 4096, "8wave"),  # 66 x 16 = 1056 tiles
        (8192, 1024, "stock"),  # 32 x 4 = 128 tiles
        (43776, 768, "stock"),  # N < 4096: 171 x 3 = 513 tiles
        (65536, 768, "stock"),  # N < 4096 even at an exact 768 tiles
        (51200, 768, "stock"),  # N < 4096: 200 x 3 = 600 tiles
        (16640, 2048, "stock"),  # N < 4096: 65 x 8 = 520 tiles
        (2048, 16384, "8wave"),  # 8 x 64 = 512 tiles, 64 N-tiles
        (2304, 16384, "8wave"),  # 9 x 64 = 576 tiles, 64 N-tiles
    ],
)
def test_dispatch_uses_two_256x256_waves_per_device(m, n, expected):
    launcher = _dispatch(n_extent=n)
    got = launcher._pick(_args_for_m(m, n), {})
    assert got is (launcher._stock if expected == "stock" else launcher._eight_wave)


def test_dispatch_falls_back_to_stock_for_symbolic_m_and_oversized_buffers():
    launcher = _dispatch(n_extent=16384)

    class _Sym:
        def __int__(self):
            raise TypeError("symbolic")

    assert launcher._pick(_args_for_m(_Sym(), 16384), {}) is launcher._stock
    # 16384 x 65536 bf16 output is exactly 2^31 bytes.
    oversized = _dispatch(n_extent=65536)
    assert oversized._pick(_args_for_m(16384, 65536), {}) is oversized._stock


COMMON = dict(N=8192, K=2560, in_dtype="fp8", out_dtype="bf16", **STOCK_TILES)


GFX950_ONLY = pytest.mark.skipif(not ARCH.startswith("gfx950"), reason="the prefill dispatch is gfx950-only")


@pytest.mark.skipif(ARCH.startswith("gfx950"), reason="checks the non-gfx950 path")
def test_compile_keeps_the_stock_launcher_off_gfx950():
    launcher = compile_preshuffle_gemm(**COMMON)
    assert isinstance(launcher, JitFunction) and not isinstance(launcher, pg._TileCountLauncher)


@GFX950_ONLY
def test_compile_returns_the_dispatcher_only_for_the_stock_fp8_bucket():
    # 32 x 32 tiles at 256x256 is four waves, so this shape is dispatched ...
    assert isinstance(compile_preshuffle_gemm(**COMMON), pg._TileCountLauncher)
    # ... while every other dtype, layout or explicit knob keeps the stock launcher object.
    for other in (
        {"in_dtype": "int8"},
        {"out_dtype": "fp16"},
        {"epilogue": "bias"},
        {"K": 1536},
        {"tile_m": 128},
        {"tile_n": 64},
        {"tile_n": 128},
        {"tile_k": 256},
        {"waves_per_eu": 2},
        {"enable_scheduler": False},
        {"use_async_copy": True},
        {"xcd_swizzle": 4},
        {"lds_stage": 1},
        {"preload": (2, 2)},
    ):
        launcher = compile_preshuffle_gemm(**{**COMMON, **other})
        assert isinstance(launcher, JitFunction) and not isinstance(launcher, pg._TileCountLauncher)


@GFX950_ONLY
def test_min_tile_boundary_comes_from_the_two_wave_constant(monkeypatch):
    monkeypatch.setattr(pg, "_prefill_cu_count", lambda: 256)
    launcher = compile_preshuffle_gemm(N=4096, K=2560, **STOCK_TILES)
    assert launcher._min_tiles == 512
    assert launcher._pick(_args_for_m(16384, 4096), {}) is launcher._eight_wave
    assert launcher._pick(_args_for_m(7936, 4096), {}) is launcher._stock  # 496 tiles


def _unshuffle(b, n, k):
    pack = 16 // b.element_size()
    return b.view(n // 16, k // 32, 32 // pack, 16, pack).permute(0, 3, 1, 2, 4).contiguous().view(n, k)


def _operands(a_q, sa, b_q, sb, n, k):
    a = a_q.to(torch.float32).double() * sa.to(torch.float64).view(-1)[:, None]
    b = _unshuffle(b_q, n, k).to(torch.float32).double() * sb.to(torch.float64).view(-1)[:, None]
    return a, b


def _reference(a_q, sa, b_q, sb, n, k):
    a, b = _operands(a_q, sa, b_q, sb, n, k)
    ref = a @ b.transpose(0, 1)
    scale = ((a * a) @ (b * b).transpose(0, 1)).sqrt()
    return ref, scale


def _make_case(m, n, k):
    g = torch.Generator(device="cuda").manual_seed(0)
    a, b = (torch.randn(rows, k, generator=g, device="cuda") for rows in (m, n))
    (a_q, sa), (b_q, sb) = (pertoken_quant(x, quant_dtype=FP8) for x in (a, b))
    b_shuffled = shuffle_weight(b_q, layout=(16, 16))
    c = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    bias = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    args = (
        c.view(-1),
        a_q.view(torch.int8).view(-1),
        b_shuffled.view(torch.int8).view(-1),
        sa.view(-1),
        sb.view(-1),
        bias,
        m,
        n,
        torch.cuda.current_stream(),
    )
    return args, c, _reference(a_q, sa, b_shuffled, sb, n, k)


def _check(c, ref, scale):
    bad = ~((c.double() - ref).abs() <= (RTOL * ref.abs() + ATOL * scale + torch.finfo(c.dtype).tiny))
    assert not bad.any(), f"{int(bad.sum())} of {bad.numel()} outputs outside the bound"


@pytest.mark.skipif("gfx95" not in ARCH, reason="fp8 preshuffle GEMM requires CDNA4 (gfx95*)")
@pytest.mark.parametrize(
    "m,n,k,branch",
    [
        (8192, 4096, 2048, "8wave"),  # 512 tiles, K at the guard
        (8192, 4096, 2560, "8wave"),
        (32768, 4096, 2048, "8wave"),  # large repeated-call 8-wave case
        (512, 16384, 2560, "stock"),  # 2 x 64 = 128 tiles
    ],
)
def test_compiled_launcher_matches_fp64_on_every_call(m, n, k, branch, tmp_path):
    launcher = compile_preshuffle_gemm(N=n, K=k, **STOCK_TILES)
    # Before a call the dispatcher has no selection and delegates to the stock
    # launcher, so the public JitFunction surface is still complete.
    assert isinstance(launcher, JitFunction)
    assert launcher.func is launcher._stock.func
    assert launcher.cache_manager is launcher._stock.cache_manager
    assert launcher.cache_info() == launcher._stock.cache_info()
    assert launcher._backend_target is launcher._stock._backend_target
    assert launcher._mem_cache is launcher._stock._mem_cache
    assert launcher._last_compiled is launcher._stock._last_compiled
    assert launcher._has_self_param is launcher._stock._has_self_param

    args, c, (ref, scale) = _make_case(m, n, k)
    selected = launcher._eight_wave if branch == "8wave" else launcher._stock
    assert launcher._pick(args, {}) is selected

    compiled = flyc.compile(launcher, *args, compile_only=True)
    assert isinstance(compiled, CompiledFunction)
    assert hasattr(compiled, "export_to_c") and hasattr(compiled, "binaries")
    assert compiled.binaries()

    if branch == "8wave" and (m, n, k) == (8192, 4096, 2048):
        name = f"prefill_{m}x{n}x{k}"
        meta = compiled.export_to_c(tmp_path, name)
        assert (tmp_path / f"{name}.o").is_file()
        assert (tmp_path / f"{name}.h").is_file()
        assert [p["name"] for p in meta["params"]] == (
            "arg_c arg_a arg_b arg_scale_a arg_scale_b arg_bias i32_m i32_n stream".split()
        )

    def _no_trace(*_args, **_kwargs):
        raise AssertionError("a compiled launcher retraced")

    launcher._stock._trace = _no_trace
    launcher._eight_wave._trace = _no_trace
    for _ in range(5):
        c.fill_(float("nan"))
        compiled(*args)
        torch.cuda.synchronize()
        assert not torch.isnan(c).any()
        _check(c, ref, scale)


@pytest.mark.skipif("gfx95" not in ARCH, reason="fp8 preshuffle GEMM requires CDNA4 (gfx95*)")
def test_keyword_invocation_on_the_eight_wave_branch():
    m, n, k = 8192, 4096, 2048
    launcher = compile_preshuffle_gemm(N=n, K=k, **STOCK_TILES)
    args, c, (ref, scale) = _make_case(m, n, k)
    kwargs = dict(
        zip(("arg_c", "arg_a", "arg_b", "arg_scale_a", "arg_scale_b", "arg_bias", "i32_m", "i32_n", "stream"), args)
    )
    launcher(**kwargs)
    torch.cuda.synchronize()
    assert not torch.isnan(c).any()
    _check(c, ref, scale)
    compiled = flyc.compile(launcher, **kwargs, compile_only=True)
    c.fill_(float("nan"))
    compiled(*args)
    torch.cuda.synchronize()
    _check(c, ref, scale)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
