# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Two-track RMSNorm autotuning through the normal direct JIT path."""

import os

import flydsl.compiler as flyc
from flydsl.autotune import Config, _env_fingerprint, autotune
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.utils import env
from kernels.norm.rmsnorm_common import resolve_rmsnorm_weight_dtype
from kernels.norm.rmsnorm_kernel import SMALL_N_THRESHOLD, default_block_threads, rmsnorm_direct

_SEARCH_CONFIGS = (
    Config(BLOCK_THREADS=128),
    Config(BLOCK_THREADS=128, waves_per_eu=1),
    Config(BLOCK_THREADS=128, waves_per_eu=2),
    Config(BLOCK_THREADS=256),
    Config(BLOCK_THREADS=256, waves_per_eu=1),
    Config(BLOCK_THREADS=512),
    Config(BLOCK_THREADS=512, waves_per_eu=2),
)


def _default_config(*_args, **kwargs):
    # Mirror the untuned launcher so opting into autotuning without a search
    # does not fall back to a narrower block than the plain path would pick.
    return Config(BLOCK_THREADS=default_block_threads(kwargs.get("N", 0)))


def _search_configs(
    input_t,
    gamma,
    output,
    m_in,
    N,
    dtype_str="bf16",
    weight_dtype_str="bf16",
    stream=None,
):
    if N <= SMALL_N_THRESHOLD:
        return [_default_config()]
    return list(_SEARCH_CONFIGS)


_rmsnorm_tuner = autotune(
    configs=_search_configs,
    key=["m_in", "N", "dtype_str", "weight_dtype_str"],
    default=_default_config,
    artifact_name="rmsnorm",
)(rmsnorm_direct)

# Compiled launchers keyed by everything that the compiled code fixes. A plain
# call of rmsnorm_direct traces it again on each launch.
_rmsnorm_compiled = {}
# A plain JIT call reads these on each call: they select the target or stop the
# launch (COMPILE_ONLY), so a cached launcher must not ignore a change.
_LAUNCH_ENV_VARS = ("COMPILE_ONLY", "FLYDSL_GPU_ARCH", "HSA_OVERRIDE_GFX_VERSION", "FLYDSL_RUNTIME_KIND")


def _tensor_key(t):
    # A torch tensor goes in with a dynamic layout: the compiled code fixes only
    # the type, the dtype, the rank and the first axis with unit stride.
    return (type(t), t.dtype, t.dim(), next((i for i, s in enumerate(t.stride()) if s == 1), -1))


def rmsnorm_autotuned(
    input_t,
    gamma,
    output,
    m_in,
    dtype_str=None,
    stream=None,
    weight_dtype_str=None,
):
    import torch

    from kernels.norm.rmsnorm_common import torch_dtype_to_str

    input_dtype_str = torch_dtype_to_str(input_t.dtype)
    if dtype_str is not None and dtype_str != input_dtype_str:
        raise ValueError(f"dtype_str={dtype_str!r} does not match input dtype {input_dtype_str!r}")
    dtype_str = input_dtype_str

    gamma_dtype_str = torch_dtype_to_str(gamma.dtype)
    if weight_dtype_str is not None and weight_dtype_str != gamma_dtype_str:
        raise ValueError(f"weight_dtype_str={weight_dtype_str!r} does not match gamma dtype {gamma_dtype_str!r}")
    weight_dtype_str = resolve_rmsnorm_weight_dtype(dtype_str, gamma_dtype_str)

    N = int(input_t.shape[-1])
    with torch.cuda.device(input_t.device):
        launch_stream = torch.cuda.current_stream() if stream is None else stream
        config = _rmsnorm_tuner.resolve_config(
            input_t,
            gamma,
            output,
            m_in,
            N=N,
            dtype_str=dtype_str,
            weight_dtype_str=weight_dtype_str,
            stream=launch_stream,
        )
        args = (
            input_t,
            gamma,
            output,
            m_in,
            N,
            dtype_str,
            config.kwargs["BLOCK_THREADS"],
            launch_stream,
            weight_dtype_str,
        )
        if env.runtime.run_only:
            # Let the JIT check the run-only settings and find the run-only artifact.
            # A cached launcher would skip both.
            with CompilationContext.compile_hints(config.compiler_opts()):
                return rmsnorm_direct(*args)
        key = (
            input_t.device,
            type(launch_stream),
            _tensor_key(input_t),
            _tensor_key(gamma),
            _tensor_key(output),
            N,
            dtype_str,
            weight_dtype_str,
            tuple(sorted(config.to_dict().items())),
            # The JIT compiles again when these change, so the cached handle must too.
            _env_fingerprint(),
            tuple(os.environ.get(name, "") for name in _LAUNCH_ENV_VARS),
            repr(sorted(rmsnorm_direct._effective_compile_hints().items())),
        )
        compiled = _rmsnorm_compiled.get(key)
        if compiled is not None:
            return compiled(*args)
        # flyc.compile also launches the kernel.
        with CompilationContext.compile_hints(config.compiler_opts()):
            _rmsnorm_compiled[key] = flyc.compile(rmsnorm_direct, *args)
        return None
