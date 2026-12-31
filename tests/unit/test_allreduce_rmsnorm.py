#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""CPU-only unit and gfx950 ISA-lowering tests for fused AllReduce + RMSNorm."""

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from kernels.comm.allreduce_rmsnorm_kernel import make_allreduce_rmsnorm_kernels
from kernels.comm.custom_all_reduce import FlyDSLAllreduce

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(M=1, H=128, dtype_str="bf16", world_size=3), "world_size must be one of"),
        (dict(M=1, H=128, dtype_str="bf16", world_size=8, threads=256), "multiple of 64"),
        (dict(M=1, H=128, dtype_str="bf16", world_size=4, threads=768), "power-of-two"),
        (dict(M=0, H=128, dtype_str="bf16", world_size=8), "M must be > 0"),
        (dict(M=1, H=12, dtype_str="bf16", world_size=8), "multiple of pack_elems=8"),
        (dict(M=1, H=6, dtype_str="f32", world_size=8), "multiple of pack_elems=4"),
        (dict(M=1, H=128, dtype_str="int8", world_size=8), "unsupported dtype_str"),
        (dict(M=1, H=128, dtype_str="f32", weight_dtype_str="bf16", world_size=8), "RMSNorm supports"),
    ],
)
def test_builder_validation_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_allreduce_rmsnorm_kernels(**kwargs)


def test_host_validation_errors_without_gpu():
    fa = object.__new__(FlyDSLAllreduce)
    fa.world_size = 8
    fa.rank = 0
    fa.max_size = 16 * 1024 * 1024
    fa.full_nvlink = True

    x_cpu = torch.zeros((2, 128), dtype=torch.bfloat16)
    w_cpu = torch.ones((128,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA tensor"):
        fa.fused_all_reduce_rmsnorm(x_cpu, w_cpu)

    x_meta = torch.empty((2, 128), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="CUDA tensor"):
        fa.fused_all_reduce_rmsnorm(x_meta, w_cpu)


def test_launcher_names_distinguish_specialization_axes():
    k_res = make_allreduce_rmsnorm_kernels(
        M=4, H=128, dtype_str="bf16", world_size=8, has_residual=True, store_reduced=True
    )
    k_no_res = make_allreduce_rmsnorm_kernels(
        M=4, H=128, dtype_str="bf16", world_size=8, has_residual=False, store_reduced=False
    )
    k_f32w = make_allreduce_rmsnorm_kernels(
        M=4,
        H=128,
        dtype_str="bf16",
        weight_dtype_str="f32",
        world_size=8,
        has_residual=True,
        store_reduced=True,
    )
    names = {
        k_res["run_1stage"].func.__name__,
        k_no_res["run_1stage"].func.__name__,
        k_f32w["run_1stage"].func.__name__,
        k_res["run_2stage"].func.__name__,
    }
    assert len(names) == 4
    assert k_res["needs_res_scratch_1stage"] is False

    # Very wide row (H=65536 bf16 -> 8192 packs -> 64 chunks > _MAX_REG_CHUNKS=8)
    # requests scratch when caller passes neither residual nor residual_out.
    k_wide = make_allreduce_rmsnorm_kernels(
        M=1, H=65536, dtype_str="bf16", world_size=8, has_residual=False, store_reduced=False
    )
    assert k_wide["needs_res_scratch_1stage"] is True


def _compile_stage_isa(
    monkeypatch,
    tmp_path,
    *,
    stage: str,
    M: int = 4,
    H: int = 4096,
    dtype_str: str = "bf16",
    weight_dtype_str: str | None = None,
    world_size: int = 8,
    has_residual: bool = True,
    threads: int = 512,
):
    sub = tmp_path / f"isa_{stage}_{M}_{H}_{dtype_str}_{weight_dtype_str}_{world_size}_{int(has_residual)}_{threads}"
    sub.mkdir()
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(sub))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    fns = make_allreduce_rmsnorm_kernels(
        M=M,
        H=H,
        dtype_str=dtype_str,
        weight_dtype_str=weight_dtype_str,
        world_size=world_size,
        has_residual=has_residual,
        store_reduced=has_residual,
        threads=threads,
    )
    torch_dt = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[dtype_str]
    w_dt = torch.float32 if weight_dtype_str == "f32" else torch_dt

    ptrs_stub = torch.empty((8,), dtype=torch.int64)
    mat_stub = torch.empty((M, H), dtype=torch_dt)
    w_stub = torch.empty((H,), dtype=w_dt)

    if stage == "1stage":
        flyc.compile(
            fns["run_1stage"],
            0,
            0,
            ptrs_stub,
            ptrs_stub,
            mat_stub,
            w_stub,
            mat_stub,
            mat_stub,
            1e-6,
            fx.Stream(None),
            compile_only=True,
        )
    else:
        flyc.compile(
            fns["run_2stage"],
            0,
            0,
            ptrs_stub,
            ptrs_stub,
            ptrs_stub,
            mat_stub,
            w_stub,
            mat_stub,
            mat_stub,
            1e-6,
            fx.Stream(None),
            compile_only=True,
        )

    (isa_path,) = sub.rglob("*_final_isa.s")
    return isa_path.read_text()


@pytest.mark.parametrize("stage", ["1stage", "2stage"])
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_gfx950_isa_lowering_and_zero_spill(monkeypatch, tmp_path, stage, world_size):
    isa_text = _compile_stage_isa(
        monkeypatch,
        tmp_path,
        stage=stage,
        M=16,
        H=8192,
        dtype_str="bf16",
        world_size=world_size,
        has_residual=True,
    )
    lines = [line.split(";")[0].split("//")[0].strip() for line in isa_text.splitlines()]
    assert any(line.startswith("v_cvt_pk_bf16_f32") for line in lines)
    assert any(line.startswith("v_rsq_f32") for line in lines)
    assert any(line.startswith("buffer_load_dwordx4") for line in lines)
    assert any(line.startswith("buffer_store_dwordx4") for line in lines)
    assert "amdhsa_private_segment_fixed_size 0" in isa_text


@pytest.mark.parametrize("dtype_str,weight_dtype_str", [("f16", "f16"), ("bf16", "f32"), ("f32", "f32")])
def test_gfx950_isa_other_dtypes_and_wide_row_fallback(monkeypatch, tmp_path, dtype_str, weight_dtype_str):
    isa_text = _compile_stage_isa(
        monkeypatch,
        tmp_path,
        stage="1stage",
        M=2,
        H=1024,
        dtype_str=dtype_str,
        weight_dtype_str=weight_dtype_str,
        world_size=8,
        has_residual=False,
    )
    assert "amdhsa_private_segment_fixed_size 0" in isa_text

    # H=65536 bf16 exercises the > _MAX_REG_CHUNKS L2 reload fallback without spilling VGPRs.
    if dtype_str == "f16":
        wide_isa = _compile_stage_isa(
            monkeypatch,
            tmp_path,
            stage="1stage",
            M=1,
            H=65536,
            dtype_str="bf16",
            world_size=8,
            has_residual=True,
        )
        assert "amdhsa_private_segment_fixed_size 0" in wide_isa

        t1024_isa = _compile_stage_isa(
            monkeypatch,
            tmp_path,
            stage="2stage",
            M=4,
            H=8192,
            dtype_str="bf16",
            world_size=8,
            has_residual=True,
            threads=1024,
        )
        assert "amdhsa_private_segment_fixed_size 0" in t1024_isa
