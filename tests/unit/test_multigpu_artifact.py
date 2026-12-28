# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Tests for per-device GPU module loading in CompiledArtifact (#1536)."""

import ctypes
import threading

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler import jit_executor
from flydsl.compiler.jit_executor import CompiledArtifact


def test_compiled_artifact_loads_engine_per_device_without_recompiling(monkeypatch):
    """One CompiledArtifact shares its compiled IR across devices and loads one
    ExecutionEngine (plus post-load processors) per device lazily."""
    active_device = [0]
    created_on_devices = []
    called_on_devices = []
    post_loaded = []

    class _FakeRuntime:
        def current_device_id(self) -> int:
            return active_device[0]

    callbacks = []

    class _FakeEngine:
        def __init__(self, module, opt_level=3, shared_libs=()):
            self.dev = active_device[0]
            created_on_devices.append(self.dev)
            dev = self.dev

            @ctypes.CFUNCTYPE(None, ctypes.c_void_p)
            def _entry(_packed):
                called_on_devices.append(dev)

            callbacks.append(_entry)
            self._entry = _entry

        def initialize(self):
            pass

        def raw_lookup(self, name):
            return ctypes.cast(self._entry, ctypes.c_void_p).value

    class _FakeJitModule:
        def __init__(self, engine, modules):
            self.engine = engine
            self.modules = modules

    monkeypatch.setattr(jit_executor, "_current_device_id", lambda: _FakeRuntime().current_device_id())
    monkeypatch.setattr(jit_executor, "ExecutionEngine", _FakeEngine)
    monkeypatch.setattr(jit_executor, "_resolve_runtime_libs", lambda backend=None: [])
    monkeypatch.setattr(jit_executor, "_load_gpu_modules", lambda eng: [100 + eng.dev])
    monkeypatch.setattr(jit_executor, "GpuJitModule", _FakeJitModule)

    def _post_load(mod_handle):
        post_loaded.append((active_device[0], mod_handle))

    with ir.Context():
        mod = ir.Module.parse("module {}")
        artifact = CompiledArtifact(
            mod,
            "entry_fn",
            post_load_processors=[_post_load],
            uses_explicit_module=True,
        )

    dispatch = artifact._get_func_exe()
    assert created_on_devices == [0]
    assert post_loaded == [(0, 100)]

    dispatch(None)
    assert called_on_devices == [0]

    active_device[0] = 1
    dispatch(None)
    dispatch(None)
    assert created_on_devices == [0, 1]
    assert post_loaded == [(0, 100), (1, 101)]
    assert called_on_devices == [0, 1, 1]

    active_device[0] = 0
    dispatch(None)
    assert created_on_devices == [0, 1]
    assert called_on_devices == [0, 1, 1, 0]


@pytest.mark.l2_device
@pytest.mark.rocm_lower
def test_same_kernel_runs_on_two_gpus_in_one_process():
    """Regression for #1536: launching the same kernel on cuda:0 then cuda:1 in one
    process must succeed without hipErrorInvalidDevice and without recompiling."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 GPUs")

    @flyc.kernel(known_block_size=[64, 1, 1])
    def add_val_k(src: fx.Tensor, dst: fx.Tensor, val: fx.Float32):
        tid = fx.thread_idx.x
        dst[tid] = src[tid] + val

    @flyc.jit
    def add_val(src: fx.Tensor, dst: fx.Tensor, val: fx.Float32):
        add_val_k(src, dst, val).launch(grid=(1, 1, 1), block=(64, 1, 1))

    prev_device = torch.cuda.current_device()
    try:
        # 1. Direct @flyc.jit calls across cuda:0 -> cuda:1 -> cuda:0 share one artifact.
        for dev in (0, 1, 0):
            torch.cuda.set_device(dev)
            x = torch.arange(64, dtype=torch.float32, device=f"cuda:{dev}")
            y = torch.empty_like(x)
            add_val(x, y, fx.Float32(float(dev + 1)))
            torch.cuda.synchronize()
            assert torch.equal(y, x + float(dev + 1))
        assert len(add_val._mem_cache) == 1

        # 2. A single CompiledFunction dispatches across devices and threads.
        torch.cuda.set_device(0)
        x0 = torch.arange(64, dtype=torch.float32, device="cuda:0")
        y0 = torch.empty_like(x0)
        compiled = flyc.compile(add_val, x0, y0, fx.Float32(10.0))
        torch.cuda.synchronize()
        assert torch.equal(y0, x0 + 10.0)

        torch.cuda.set_device(1)
        x1 = torch.arange(64, dtype=torch.float32, device="cuda:1")
        y1 = torch.empty_like(x1)
        compiled(x1, y1, fx.Float32(20.0))
        torch.cuda.synchronize()
        assert torch.equal(y1, x1 + 20.0)

        errors = []

        def _worker(dev):
            try:
                torch.cuda.set_device(dev)
                tx = torch.arange(64, dtype=torch.float32, device=f"cuda:{dev}")
                ty = torch.empty_like(tx)
                compiled(tx, ty, fx.Float32(float(dev + 5)))
                torch.cuda.synchronize()
                assert torch.equal(ty, tx + float(dev + 5))
            except Exception as exc:  # noqa: BLE001
                errors.append((dev, exc))

        threads = [threading.Thread(target=_worker, args=(d,)) for d in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"concurrent multi-GPU launches failed: {errors}"
    finally:
        torch.cuda.set_device(prev_device)
