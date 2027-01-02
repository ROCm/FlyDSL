#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Unit, multi-arch ISA/LDS, and multi-GPU correctness/CUDAGraph tests for fused AllReduce + RMSNorm."""

import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import SMEM_CAPACITY_MAP
from kernels.comm.allreduce_rmsnorm_kernel import make_allreduce_rmsnorm_kernels
from kernels.comm.custom_all_reduce import FlyDSLAllreduce, init_custom_ar, meta_size

pytestmark = [pytest.mark.rocm_lower]


# ---------------------------------------------------------------------------
# 1. Single-process validation and multi-arch (gfx950 / gfx942) ISA & LDS tests
# ---------------------------------------------------------------------------


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(M=1, H=128, dtype_str="bf16", world_size=3, arch="gfx950"), "world_size must be one of"),
        (dict(M=1, H=128, dtype_str="bf16", world_size=8, threads=256, arch="gfx950"), "multiple of 64"),
        (dict(M=1, H=128, dtype_str="bf16", world_size=4, threads=768, arch="gfx950"), "power-of-two"),
        (dict(M=0, H=128, dtype_str="bf16", world_size=8, arch="gfx950"), "M must be > 0"),
        (dict(M=1, H=12, dtype_str="bf16", world_size=8, arch="gfx950"), "multiple of pack_elems=8"),
        (dict(M=1, H=6, dtype_str="f32", world_size=8, arch="gfx950"), "multiple of pack_elems=4"),
        (dict(M=1, H=128, dtype_str="int8", world_size=8, arch="gfx950"), "unsupported dtype_str"),
        (dict(M=1, H=128, dtype_str="f32", weight_dtype_str="bf16", world_size=8, arch="gfx950"), "RMSNorm supports"),
    ],
)
def test_builder_validation_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        make_allreduce_rmsnorm_kernels(**kwargs)


@pytest.mark.l1b_target_dialect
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


@pytest.mark.l1b_target_dialect
def test_launcher_names_distinguish_specialization_axes():
    k_res = make_allreduce_rmsnorm_kernels(
        M=4, H=128, dtype_str="bf16", world_size=8, has_residual=True, store_reduced=True, arch="gfx950"
    )
    k_no_res = make_allreduce_rmsnorm_kernels(
        M=4, H=128, dtype_str="bf16", world_size=8, has_residual=False, store_reduced=False, arch="gfx950"
    )
    k_f32w = make_allreduce_rmsnorm_kernels(
        M=4,
        H=128,
        dtype_str="bf16",
        weight_dtype_str="f32",
        world_size=8,
        has_residual=True,
        store_reduced=True,
        arch="gfx950",
    )
    names = {
        k_res["run_1stage"].func.__name__,
        k_no_res["run_1stage"].func.__name__,
        k_f32w["run_1stage"].func.__name__,
        k_res["run_2stage"].func.__name__,
    }
    assert len(names) == 4
    assert k_res["needs_res_scratch_1stage"] is False

    k_wide = make_allreduce_rmsnorm_kernels(
        M=1, H=65536, dtype_str="bf16", world_size=8, has_residual=False, store_reduced=False, arch="gfx950"
    )
    assert k_wide["needs_res_scratch_1stage"] is True


def _compile_stage_isa(
    monkeypatch,
    tmp_path,
    *,
    arch: str = "gfx950",
    stage: str,
    M: int = 4,
    H: int = 4096,
    dtype_str: str = "bf16",
    weight_dtype_str: str | None = None,
    world_size: int = 8,
    has_residual: bool = True,
    threads: int = 512,
):
    sub = (
        tmp_path
        / f"isa_{arch}_{stage}_{M}_{H}_{dtype_str}_{weight_dtype_str}_{world_size}_{int(has_residual)}_{threads}"
    )
    sub.mkdir()
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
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
        arch=arch,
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


def _extract_group_segment_fixed_size(isa_text: str) -> int:
    for line in isa_text.splitlines():
        s = line.strip()
        if s.startswith(".amdhsa_group_segment_fixed_size"):
            return int(s.split()[1])
    raise AssertionError("missing .amdhsa_group_segment_fixed_size in ISA")


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("stage", ["1stage", "2stage"])
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_gfx950_isa_lowering_and_zero_spill(monkeypatch, tmp_path, stage, world_size):
    isa_text = _compile_stage_isa(
        monkeypatch,
        tmp_path,
        arch="gfx950",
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


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("dtype_str,weight_dtype_str", [("f16", "f16"), ("bf16", "f32"), ("f32", "f32")])
def test_multi_arch_lds_fit_and_wide_row_fallback(monkeypatch, tmp_path, dtype_str, weight_dtype_str):
    isa_text = _compile_stage_isa(
        monkeypatch,
        tmp_path,
        arch="gfx950",
        stage="1stage",
        M=2,
        H=1024,
        dtype_str=dtype_str,
        weight_dtype_str=weight_dtype_str,
        world_size=8,
        has_residual=False,
    )
    assert "amdhsa_private_segment_fixed_size 0" in isa_text

    if dtype_str == "f16":
        # H=65536 bf16 exercises > _MAX_REG_CHUNKS reload fallback without spilling VGPRs.
        wide_isa = _compile_stage_isa(
            monkeypatch,
            tmp_path,
            arch="gfx950",
            stage="1stage",
            M=1,
            H=65536,
            dtype_str="bf16",
            world_size=8,
            has_residual=True,
        )
        assert "amdhsa_private_segment_fixed_size 0" in wide_isa

        # Verify threads=1024, world_size=8, H=65536 fits gfx942's 64 KiB LDS limit in both 1-stage and 2-stage.
        for stg in ("1stage", "2stage"):
            isa_942_1024 = _compile_stage_isa(
                monkeypatch,
                tmp_path,
                arch="gfx942",
                stage=stg,
                M=1,
                H=65536,
                dtype_str="bf16",
                world_size=8,
                has_residual=True,
                threads=1024,
            )
            lines_942 = [line.split(";")[0].split("//")[0].strip() for line in isa_942_1024.splitlines()]
            assert not any(line.startswith("v_cvt_pk_bf16_f32") for line in lines_942)
            assert _extract_group_segment_fixed_size(isa_942_1024) <= SMEM_CAPACITY_MAP["gfx942"]
            assert "amdhsa_private_segment_fixed_size 0" in isa_942_1024


# ---------------------------------------------------------------------------
# 2. Multi-GPU (ws=2, 4, 8) eager + CUDAGraph correctness tests
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ref_allreduce_rmsnorm(all_inps, residual, weight, eps: float, out_dtype: torch.dtype):
    acc = torch.zeros_like(all_inps[0], dtype=torch.float32)
    for t in all_inps:
        acc = acc + t.to(torch.float32)
    if residual is not None:
        acc = acc + residual.to(torch.float32)
    res_out = acc.to(out_dtype)
    x_f32 = res_out.to(torch.float32)
    rrms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    norm_out = (x_f32 * rrms * weight.to(torch.float32)).to(out_dtype)
    return norm_out, res_out


def _worker_run_suite(rank: int, world_size: int, port: int, err_queue):
    try:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=world_size,
        )
        group = dist.group.WORLD

        handles = [torch.empty((1,), device="cpu", dtype=torch.uint8) for _ in range(world_size)]
        offsets = [0 for _ in range(world_size)]
        meta = torch.empty((meta_size(),), device=device, dtype=torch.int8)
        dummy = torch.empty((1024,), device=device, dtype=torch.bfloat16)
        fa = init_custom_ar(meta, dummy, handles, offsets, rank=rank, full_nvlink=True)

        dist.barrier(device_ids=[rank])

        # 1. Sweep stages ("1stage", "2stage", "auto"), dtypes, shapes (incl. M > 80,
        #    stride_row_p < 64, unaligned row_packs % ws != 0, and H=40960 > _MAX_REG_CHUNKS),
        #    with and without residual, 3-D shapes, and f32 weights.
        cases = [
            ((1, 1024), torch.bfloat16, torch.bfloat16, True, "1stage"),
            ((1, 1024), torch.bfloat16, torch.bfloat16, True, "2stage"),
            ((7, 72), torch.bfloat16, torch.bfloat16, True, "1stage"),
            ((7, 72), torch.bfloat16, torch.bfloat16, True, "2stage"),
            ((16, 4096), torch.bfloat16, torch.float32, True, "1stage"),
            ((16, 4096), torch.bfloat16, torch.float32, True, "2stage"),
            ((4, 33, 512), torch.float16, torch.float16, True, "2stage"),  # 3-D, M=132 > _MAX_BLOCKS=80
            ((131, 256), torch.bfloat16, torch.bfloat16, False, "1stage"),  # M=131 > 80, no residual
            ((131, 256), torch.bfloat16, torch.bfloat16, False, "2stage"),
            ((8, 1024), torch.float32, torch.float32, True, "1stage"),
            ((8, 1024), torch.float32, torch.float32, True, "2stage"),
            ((32, 7168), torch.bfloat16, torch.bfloat16, True, "auto"),
            ((1, 40960), torch.bfloat16, torch.bfloat16, False, "1stage"),  # > _MAX_REG_CHUNKS out_2d staging path
        ]

        for idx, (shape, act_dt, w_dt, has_res, stage) in enumerate(cases):
            H = shape[-1]
            torch.manual_seed(1000 + idx * 17 + rank)
            inp = (torch.randn(shape, device=device, dtype=torch.float32) * 0.5).to(act_dt).contiguous()
            torch.manual_seed(2000 + idx)
            weight = (torch.randn((H,), device=device, dtype=torch.float32) * 0.5 + 1.0).to(w_dt).contiguous()
            res = (
                (torch.randn(shape, device=device, dtype=torch.float32) * 0.5).to(act_dt).contiguous()
                if has_res
                else None
            )

            gathered = [torch.empty_like(inp) for _ in range(world_size)]
            dist.all_gather(gathered, inp, group=group)
            ref_norm, ref_res = _ref_allreduce_rmsnorm(gathered, res, weight, 1e-6, act_dt)

            if has_res:
                got_norm, got_res = fa.fused_all_reduce_rmsnorm(inp, weight, residual=res, eps=1e-6, stage=stage)
            else:
                got_norm = fa.fused_all_reduce_rmsnorm(inp, weight, eps=1e-6, stage=stage)
                got_res = None
            torch.cuda.synchronize(device)

            atol = 1e-4 if act_dt == torch.float32 else (2e-2 if act_dt == torch.bfloat16 else 5e-3)
            rtol = 1e-4 if act_dt == torch.float32 else (2e-2 if act_dt == torch.bfloat16 else 5e-3)
            assert got_norm.shape == shape
            torch.testing.assert_close(got_norm, ref_norm, rtol=rtol, atol=atol)
            if has_res:
                assert got_res.shape == shape
                torch.testing.assert_close(got_res, ref_res, rtol=rtol, atol=atol)

            rank0_norm = got_norm.clone()
            dist.broadcast(rank0_norm, src=0, group=group)
            assert torch.equal(got_norm, rank0_norm), f"Non-deterministic output across ranks on case {idx}"

        # 2. In-place residual update (residual_out=residual), custom CUDA stream,
        #    and interleaving with standalone custom_all_reduce on the same communicator.
        side_stream = torch.cuda.Stream(device=device)
        torch.manual_seed(3100 + rank)
        inp_ip = torch.randn((8, 2048), device=device, dtype=torch.bfloat16)
        torch.manual_seed(3200)
        res_ip = torch.randn((8, 2048), device=device, dtype=torch.bfloat16)
        res_orig = res_ip.clone()
        w_ip = torch.ones((2048,), device=device, dtype=torch.bfloat16)

        gathered_ip = [torch.empty_like(inp_ip) for _ in range(world_size)]
        dist.all_gather(gathered_ip, inp_ip, group=group)
        ref_norm_ip, ref_res_ip = _ref_allreduce_rmsnorm(gathered_ip, res_orig, w_ip, 1e-5, torch.bfloat16)

        side_stream.wait_stream(torch.cuda.current_stream(device))
        norm_ip, res_ret = fa.fused_all_reduce_rmsnorm(
            inp_ip,
            w_ip,
            residual=res_ip,
            residual_out=res_ip,
            eps=1e-5,
            stream_ptr=side_stream.cuda_stream,
        )
        torch.cuda.current_stream(device).wait_stream(side_stream)
        ar_plain = fa.custom_all_reduce(inp_ip.view(-1)).view_as(inp_ip)
        torch.cuda.synchronize(device)

        assert res_ret.data_ptr() == res_ip.data_ptr()
        torch.testing.assert_close(res_ip, ref_res_ip, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(norm_ip, ref_norm_ip, rtol=2e-2, atol=2e-2)
        ar_ref = sum(t.float() for t in gathered_ip).to(torch.bfloat16)
        torch.testing.assert_close(ar_plain, ar_ref, rtol=2e-2, atol=2e-2)

        with pytest.raises(ValueError, match="out must not alias inp"):
            fa.fused_all_reduce_rmsnorm(inp_ip, w_ip, out=inp_ip)
        with pytest.raises(ValueError, match="residual_out must not alias inp"):
            fa.fused_all_reduce_rmsnorm(inp_ip, w_ip, residual=res_ip, residual_out=inp_ip)
        with pytest.raises(ValueError, match="out must not alias residual"):
            fa.fused_all_reduce_rmsnorm(inp_ip, w_ip, residual=res_ip, out=res_ip)

        for mix_shape in [(1, 7168), (2, 4096), (4, 8192), (1, 7168), (4, 8192)]:
            torch.manual_seed(4100 + mix_shape[0] * 13 + mix_shape[1] + rank)
            x_m = (torch.randn(mix_shape, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            torch.manual_seed(4200 + mix_shape[1])
            r_m = (torch.randn(mix_shape, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            w_m = torch.ones((mix_shape[1],), device=device, dtype=torch.bfloat16)
            g_m = [torch.empty_like(x_m) for _ in range(world_size)]
            dist.all_gather(g_m, x_m, group=group)
            ref_nm, ref_rm = _ref_allreduce_rmsnorm(g_m, r_m, w_m, 1e-6, torch.bfloat16)
            got_nm, got_rm = fa.fused_all_reduce_rmsnorm(x_m, w_m, residual=r_m, eps=1e-6, stage="2stage")
            _ = fa.custom_all_reduce(x_m.view(-1))
            torch.cuda.synchronize(device)
            torch.testing.assert_close(got_rm, ref_rm, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(got_nm, ref_nm, rtol=2e-2, atol=2e-2)

        # 3. CUDAGraph capture + multiple replays with in-place input/residual updates.
        for cg_stage, cg_shape in [("1stage", (2, 4096)), ("2stage", (32, 4096))]:
            cg_inp = torch.zeros(cg_shape, device=device, dtype=torch.bfloat16)
            cg_res = torch.zeros(cg_shape, device=device, dtype=torch.bfloat16)
            cg_w = (torch.arange(cg_shape[-1], device=device, dtype=torch.float32) % 7 * 0.1 + 0.7).to(torch.bfloat16)
            cg_out = torch.empty_like(cg_inp)
            cg_res_out = torch.empty_like(cg_res)

            fa.fused_all_reduce_rmsnorm(
                cg_inp, cg_w, residual=cg_res, out=cg_out, residual_out=cg_res_out, eps=1e-6, stage=cg_stage
            )
            torch.cuda.synchronize(device)
            dist.barrier(device_ids=[rank])

            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            graph = torch.cuda.CUDAGraph()
            with fa.capture():
                with torch.cuda.stream(cap_stream):
                    with torch.cuda.graph(graph, stream=cap_stream):
                        fa.fused_all_reduce_rmsnorm(
                            cg_inp,
                            cg_w,
                            residual=cg_res,
                            out=cg_out,
                            residual_out=cg_res_out,
                            eps=1e-6,
                            stage=cg_stage,
                        )
            torch.cuda.synchronize(device)
            dist.barrier(device_ids=[rank])

            for step in range(4):
                torch.manual_seed(5000 + step * 37 + rank)
                cg_inp.copy_((torch.randn(cg_shape, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16))
                torch.manual_seed(6000 + step)
                cg_res.copy_((torch.randn(cg_shape, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16))
                torch.cuda.synchronize(device)
                dist.barrier(device_ids=[rank])

                graph.replay()
                torch.cuda.synchronize(device)
                dist.barrier(device_ids=[rank])

                g_cg = [torch.empty_like(cg_inp) for _ in range(world_size)]
                dist.all_gather(g_cg, cg_inp, group=group)
                ref_n, ref_r = _ref_allreduce_rmsnorm(g_cg, cg_res, cg_w, 1e-6, torch.bfloat16)
                torch.testing.assert_close(cg_res_out, ref_r, rtol=2e-2, atol=2e-2)
                torch.testing.assert_close(cg_out, ref_n, rtol=2e-2, atol=2e-2)

        fa.close()
        dist.barrier(device_ids=[rank])
    except BaseException as exc:  # noqa: BLE001
        import traceback

        err_queue.put((rank, f"{exc}\n{traceback.format_exc()}"))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.l2_device
@pytest.mark.multi_gpu
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_fused_allreduce_rmsnorm_multigpu(world_size):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires >= {world_size} GPUs, found {torch.cuda.device_count()}")

    ctx = mp.get_context("spawn")
    err_queue = ctx.SimpleQueue()
    port = _free_port()
    mp.spawn(
        _worker_run_suite,
        args=(world_size, port, err_queue),
        nprocs=world_size,
        join=True,
    )
    errors = []
    while not err_queue.empty():
        errors.append(err_queue.get())
    assert not errors, "Multi-GPU worker failure(s):\n" + "\n".join(f"[rank {r}] {msg}" for r, msg in errors)
