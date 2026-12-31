#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Multi-GPU correctness and CUDAGraph tests for fused AllReduce + Residual + RMSNorm."""

import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kernels.comm.custom_all_reduce import init_custom_ar, meta_size

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]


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
            # (shape, act_dtype, weight_dtype, has_residual, stage)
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
            ((1, 40960), torch.bfloat16, torch.bfloat16, False, "1stage"),  # > _MAX_REG_CHUNKS scratch path
        ]

        for idx, (shape, act_dt, w_dt, has_res, stage) in enumerate(cases):
            H = shape[-1]
            torch.manual_seed(1000 + idx * 17 + rank)
            inp = (torch.randn(shape, device=device, dtype=torch.float32) * 0.5).to(act_dt).contiguous()
            # Residual and gamma are identical across TP ranks in real Transformer layers,
            # though the kernel supports arbitrary rank-local residual too.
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

            # Verify cross-rank bitwise determinism when residual & weight match across ranks.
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

        # Reject unsafe output aliasing (inp is read directly by peer GPUs in CUDAGraph mode).
        with pytest.raises(ValueError, match="out must not alias inp"):
            fa.fused_all_reduce_rmsnorm(inp_ip, w_ip, out=inp_ip)
        with pytest.raises(ValueError, match="residual_out must not alias inp"):
            fa.fused_all_reduce_rmsnorm(inp_ip, w_ip, residual=res_ip, residual_out=inp_ip)
        with pytest.raises(ValueError, match="out must not alias residual"):
            fa.fused_all_reduce_rmsnorm(inp_ip, w_ip, residual=res_ip, out=res_ip)

        # Interleave shapes of varying M / grid_x ((1, 7168), (2, 4096), (4, 8192))
        # with standalone custom_all_reduce to verify per-block barrier epoch
        # invariants across mixed grid widths.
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

        # 3. CUDAGraph capture + multiple replays with in-place input/residual updates
        #    for both 1-stage (decode M=2, H=4096) and 2-stage (batch M=32, H=4096).
        for cg_stage, cg_shape in [("1stage", (2, 4096)), ("2stage", (32, 4096))]:
            cg_inp = torch.zeros(cg_shape, device=device, dtype=torch.bfloat16)
            cg_res = torch.zeros(cg_shape, device=device, dtype=torch.bfloat16)
            cg_w = (torch.arange(cg_shape[-1], device=device, dtype=torch.float32) % 7 * 0.1 + 0.7).to(torch.bfloat16)
            cg_out = torch.empty_like(cg_inp)
            cg_res_out = torch.empty_like(cg_res)

            # Warmup compile before stream capture.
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
