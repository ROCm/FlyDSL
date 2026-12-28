# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""GPU contracts for the direct RMSNorm autotune adopter."""

import json
import os
import re
from pathlib import Path

import pytest


def _extract_max_flat_workgroup_size(ir_text: str):
    """Extract max_flat_workgroup_size from compiled IR (plain-text or msgpack)."""
    m = re.search(r"max_flat_workgroup_size\s*=\s*(\d+)", ir_text)
    if m:
        return int(m.group(1))
    key = ".max_flat_workgroup_size"
    idx = ir_text.find(key)
    if idx < 0:
        return None
    after = ir_text[idx + len(key) :]
    m = re.match("\\\\CD\\\\([0-9A-Fa-f]{2})\\\\([0-9A-Fa-f]{2})", after)
    if m:
        return (int(m.group(1), 16) << 8) | int(m.group(2), 16)
    m = re.match("\\\\CC\\\\([0-9A-Fa-f]{2})", after)
    if m:
        return int(m.group(1), 16)
    return None


pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

try:
    import torch
except ImportError:
    torch = None
if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available. Skipping GPU tests.", allow_module_level=True)

import flydsl.compiler as flyc  # noqa: E402
from kernels.norm.rmsnorm_autotune import _SEARCH_CONFIGS, _rmsnorm_tuner, rmsnorm_autotuned  # noqa: E402
from kernels.norm.rmsnorm_kernel import rmsnorm_direct  # noqa: E402

EPS = 1e-5


@pytest.fixture(autouse=True)
def _isolated_tuner(tmp_path, monkeypatch):
    _rmsnorm_tuner.cache.clear()
    _rmsnorm_tuner._artifact_cache.clear()
    monkeypatch.setattr(_rmsnorm_tuner, "_cache_file", tmp_path / "rmsnorm.json")
    monkeypatch.setenv("FLYDSL_AUTOTUNE_CONFIG_DIR", str(tmp_path / "artifacts"))
    monkeypatch.delenv("FLYDSL_AUTOTUNE", raising=False)
    yield
    _rmsnorm_tuner.cache.clear()
    _rmsnorm_tuner._artifact_cache.clear()


def _reference(x, g):
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + EPS) * g.float()


def _inputs(M=32, N=8192, weight_dtype=torch.bfloat16):
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16, generator=generator)
    g = torch.rand(N, device="cuda", dtype=weight_dtype, generator=generator)
    return x, g, _reference(x, g)


def _assert_close(out, ref):
    torch.testing.assert_close(out.float(), ref, rtol=0, atol=2e-2)


@pytest.mark.parametrize(
    "weight_dtype,weight_dtype_str",
    ((torch.bfloat16, "bf16"), (torch.float32, "f32")),
)
def test_rmsnorm_direct_specializes_known_block_size(weight_dtype, weight_dtype_str):
    x, g, ref = _inputs(M=1, weight_dtype=weight_dtype)
    out = torch.empty_like(x)
    stream = torch.cuda.current_stream()

    compile_args = (x, g, out, x.shape[0], x.shape[1], "bf16", 512, stream)
    if weight_dtype == torch.float32:
        compile_args += (weight_dtype_str,)
    compiled = flyc.compile(rmsnorm_direct, *compile_args)
    stream.synchronize()
    artifact = compiled._keepalive
    # Pre-lowering IR is process-local, so a cache-loaded artifact carries none.
    source_ir = artifact.source_ir

    if source_ir is not None:
        assert "known_block_size = array<i32: 512, 1, 1>" in source_ir
    max_wg = _extract_max_flat_workgroup_size(artifact.ir)
    assert max_wg is not None and max_wg == 512, f"expected max_flat_workgroup_size=512, got {max_wg}"
    if weight_dtype == torch.float32 and source_ir is not None:
        weight_copy_type = "!fly.copy_atom<!fly_rocdl.cdna3.buffer_copy<128>, 32>"
        assert source_ir.count(weight_copy_type) >= 3
    _assert_close(out, ref)


def test_rmsnorm_autotuned_default_uses_current_stream_and_skips_search(monkeypatch):
    monkeypatch.setattr(_rmsnorm_tuner, "_bench_one", lambda *args, **kwargs: pytest.fail("unexpected search"))
    x, g, ref = _inputs()
    out = torch.empty_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    observed_streams = []
    original_resolve_config = _rmsnorm_tuner.resolve_config

    def checked_resolve_config(*args, **kwargs):
        observed_streams.append(kwargs["stream"].cuda_stream)
        return original_resolve_config(*args, **kwargs)

    monkeypatch.setattr(_rmsnorm_tuner, "resolve_config", checked_resolve_config)

    with torch.cuda.stream(stream):
        rmsnorm_autotuned(x, g, out, x.shape[0])
    stream.synchronize()

    assert observed_streams == [stream.cuda_stream]
    _assert_close(out, ref)


def test_rmsnorm_autotuned_search_then_cache_hit(monkeypatch):
    completed = 0
    target = next(
        index
        for index, config in enumerate(_SEARCH_CONFIGS, start=1)
        if config.kwargs["BLOCK_THREADS"] == 128 and config.waves_per_eu == 2
    )
    x, g, ref = _inputs(M=8)
    out = torch.empty_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    raw_stream = stream.cuda_stream

    def bench_once(call, warmup, rep):
        nonlocal completed
        assert torch.cuda.current_stream().cuda_stream == stream.cuda_stream
        call()
        stream.synchronize()
        completed += 1
        return 0.0 if completed == target else float(completed)

    monkeypatch.setattr(_rmsnorm_tuner, "_do_bench", bench_once)
    monkeypatch.setenv("FLYDSL_AUTOTUNE", "1")
    rmsnorm_autotuned(x, g, out, x.shape[0], stream=raw_stream)
    stream.synchronize()

    assert completed == len(_SEARCH_CONFIGS)
    _assert_close(out, ref)

    artifacts = list(Path(os.environ["FLYDSL_AUTOTUNE_CONFIG_DIR"]).glob("*.json"))
    assert len(artifacts) == 1
    payload = json.loads(artifacts[0].read_text())
    assert payload["identity"]["key"] == {
        "m_in": x.shape[0],
        "N": x.shape[1],
        "dtype_str": "bf16",
        "weight_dtype_str": "bf16",
    }
    assert payload["identity"]["device"]["name"] == torch.cuda.get_device_name(x.device)
    assert payload["config"]["BLOCK_THREADS"] == 128
    assert payload["config"]["waves_per_eu"] == 2

    call_kwargs = {
        "N": x.shape[1],
        "dtype_str": "bf16",
        "weight_dtype_str": "bf16",
        "stream": raw_stream,
    }
    winner_key = _rmsnorm_tuner._make_key((x, g, out, x.shape[0]), call_kwargs)
    assert winner_key in _rmsnorm_tuner.cache
    other_m_key = _rmsnorm_tuner._make_key((x, g, out, x.shape[0] + 1), call_kwargs)
    assert other_m_key != winner_key

    monkeypatch.delenv("FLYDSL_AUTOTUNE")
    monkeypatch.setattr(
        _rmsnorm_tuner,
        "default",
        lambda *args, **kwargs: pytest.fail("cached winner should take precedence over default"),
    )
    cached = torch.empty_like(x)
    rmsnorm_autotuned(x, g, cached, x.shape[0], stream=raw_stream)
    stream.synchronize()

    assert completed == len(_SEARCH_CONFIGS)
    _assert_close(cached, ref)

    # A fresh serving decision with no winner cache must load the emitted
    # artifact without evaluating the default or search space.
    _rmsnorm_tuner.cache.clear()
    _rmsnorm_tuner._artifact_cache.clear()
    monkeypatch.setattr(
        _rmsnorm_tuner,
        "default",
        lambda *args, **kwargs: pytest.fail("offline artifact should take precedence over default"),
    )
    monkeypatch.setattr(
        _rmsnorm_tuner,
        "configs",
        lambda *args, **kwargs: pytest.fail("offline hit should not construct search configs"),
    )
    offline = torch.empty_like(x)
    rmsnorm_autotuned(x, g, offline, x.shape[0], stream=raw_stream)
    stream.synchronize()

    assert completed == len(_SEARCH_CONFIGS)
    _assert_close(offline, ref)


def test_rmsnorm_autotuned_reuses_compiled_launcher(monkeypatch):
    x, g, ref = _inputs(M=8)
    out = torch.empty_like(x)
    rmsnorm_autotuned(x, g, out, x.shape[0])
    torch.cuda.synchronize()
    _assert_close(out, ref)

    monkeypatch.setattr(
        rmsnorm_direct,
        "_trace",
        lambda *args, **kwargs: pytest.fail("a warm call should not trace again"),
    )
    for M in (8, 1, 37):
        x, g, ref = _inputs(M=M)
        out = torch.empty_like(x)
        rmsnorm_autotuned(x, g, out, x.shape[0])
        torch.cuda.synchronize()
        _assert_close(out, ref)


@pytest.mark.parametrize("change", ("env", "hints"))
def test_rmsnorm_autotuned_compiles_again_when_jit_inputs_change(monkeypatch, change):
    from flydsl.compiler.kernel_function import CompilationContext

    x, g, ref = _inputs(M=8)
    out = torch.empty_like(x)
    rmsnorm_autotuned(x, g, out, x.shape[0])
    torch.cuda.synchronize()

    traces = []
    original_trace = rmsnorm_direct._trace

    def counted_trace(*args, **kwargs):
        traces.append(1)
        return original_trace(*args, **kwargs)

    monkeypatch.setattr(rmsnorm_direct, "_trace", counted_trace)
    out = torch.empty_like(x)
    if change == "env":
        monkeypatch.setenv("FLYDSL_COMPILE_OPT_LEVEL", "1")
        rmsnorm_autotuned(x, g, out, x.shape[0])
    else:
        with CompilationContext.compile_hints({"waves_per_eu": 1}):
            rmsnorm_autotuned(x, g, out, x.shape[0])
    torch.cuda.synchronize()

    assert traces == [1]
    _assert_close(out, ref)


def test_rmsnorm_autotuned_compile_only_does_not_launch_after_warm_call(monkeypatch):
    x, g, ref = _inputs(M=8)
    out = torch.empty_like(x)
    rmsnorm_autotuned(x, g, out, x.shape[0])
    torch.cuda.synchronize()

    untouched = torch.full_like(x, float("nan"))
    monkeypatch.setenv("COMPILE_ONLY", "1")
    rmsnorm_autotuned(x, g, untouched, x.shape[0])
    torch.cuda.synchronize()
    assert bool(torch.isnan(untouched).all())

    monkeypatch.delenv("COMPILE_ONLY")
    rmsnorm_autotuned(x, g, untouched, x.shape[0])
    torch.cuda.synchronize()
    _assert_close(untouched, ref)


@pytest.mark.parametrize(
    "bad_env, error",
    (
        ({"FLYDSL_DUMP_IR": "1"}, ValueError),
        ({"FLYDSL_DEBUG_DUMP_ASM": "1"}, ValueError),
        ({"FLYDSL_RUNTIME_CACHE_DIR": ""}, RuntimeError),
    ),
)
def test_rmsnorm_autotuned_keeps_run_only_checks_after_warm_call(monkeypatch, bad_env, error):
    x, g, ref = _inputs(M=8)
    out = torch.empty_like(x)
    rmsnorm_autotuned(x, g, out, x.shape[0])
    torch.cuda.synchronize()

    untouched = torch.full_like(x, float("nan"))
    with monkeypatch.context() as m:
        m.setenv("FLYDSL_RUNTIME_RUN_ONLY", "1")
        for name, value in bad_env.items():
            m.setenv(name, value)
        with pytest.raises(error, match="FLYDSL_RUNTIME_RUN_ONLY=1"):
            rmsnorm_autotuned(x, g, untouched, x.shape[0])
    torch.cuda.synchronize()
    assert bool(torch.isnan(untouched).all())

    # The rejected call does not remove the warm launcher.
    monkeypatch.setattr(
        rmsnorm_direct,
        "_trace",
        lambda *args, **kwargs: pytest.fail("a warm call should not trace again"),
    )
    rmsnorm_autotuned(x, g, untouched, x.shape[0])
    torch.cuda.synchronize()
    _assert_close(untouched, ref)


def test_rmsnorm_autotuned_run_only_goes_through_jit_after_warm_call(monkeypatch):
    x, g, _ = _inputs(M=8)
    out = torch.empty_like(x)
    rmsnorm_autotuned(x, g, out, x.shape[0])
    torch.cuda.synchronize()

    traces = []
    original_trace = rmsnorm_direct._trace

    def counted_trace(*args, **kwargs):
        traces.append(1)
        return original_trace(*args, **kwargs)

    monkeypatch.setattr(rmsnorm_direct, "_trace", counted_trace)
    monkeypatch.setenv("FLYDSL_RUNTIME_RUN_ONLY", "1")
    for M in (8, 37):
        x, g, ref = _inputs(M=M)
        out = torch.full_like(x, float("nan"))
        rmsnorm_autotuned(x, g, out, x.shape[0])
        torch.cuda.synchronize()
        _assert_close(out, ref)
    assert traces == [1, 1]


def test_rmsnorm_weight_dtype_has_distinct_tuning_identity():
    x, g, _ = _inputs(M=1)
    _, g_fp32, mixed_ref = _inputs(M=1, weight_dtype=torch.float32)
    out = torch.empty_like(x)
    common = {"N": x.shape[1], "dtype_str": "bf16", "stream": torch.cuda.current_stream().cuda_stream}

    same_dtype_key = _rmsnorm_tuner._make_key(
        (x, g, out, x.shape[0]),
        {**common, "weight_dtype_str": "bf16"},
    )
    mixed_dtype_key = _rmsnorm_tuner._make_key(
        (x, g_fp32, out, x.shape[0]),
        {**common, "weight_dtype_str": "f32"},
    )

    assert "weight_dtype_str" in _rmsnorm_tuner.key
    assert mixed_dtype_key != same_dtype_key

    rmsnorm_autotuned(x, g_fp32, out, x.shape[0])
    torch.cuda.synchronize()
    _assert_close(out, mixed_ref)
