#!/usr/bin/env python3
"""FlyDSL all-reduce kernel tests with accuracy and performance profiling (multi-GPU only).

This test file provides:
- **Accuracy tests** for FlyDSL allreduce operator (multi-GPU)
- **Performance tests** using torch.profiler (multi-GPU)
- **CSV export** of performance data
"""

import os
import socket
import sys
import time
from pathlib import Path

# Use the installed FlyDSL wheel. The repository root is only needed to import
# the in-tree kernels package and does not shadow the installed flydsl package.
_repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_repo))

import pytest  # noqa: E402

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
except ImportError:
    torch = None
if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available. Skipping GPU tests.", allow_module_level=True)

from multiprocessing import freeze_support, set_start_method  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch.profiler as tpf  # noqa: E402

DTYPE_FP32 = torch.float32
DTYPE_FP16 = torch.float16
DTYPE_BF16 = torch.bfloat16

from kernels.comm.custom_all_reduce import FlyDSLAllreduce, init_custom_ar, meta_size  # noqa: E402

# ============================================================================
# Performance profiling utilities (copied from aiter/aiter/test_common.py)
# ============================================================================


def post_process_data(df, num_iters, warm_iter=1):
    """Remove abnormal data from profiling results."""
    device_df = df[df["device_type"].astype(str).str.contains("DeviceType.CUDA")]
    if device_df.empty:
        return [], 0
    kernels_num = int(len(device_df) / num_iters)

    act_iters = num_iters
    valid_n = len(device_df)
    dropped_indexs = []
    if len(device_df) % num_iters == 0:
        kernels_num = int(len(device_df) / num_iters)
    else:
        # Get correct kernel num
        name_list = device_df["name"].tolist()
        max_kernel_num = 20
        n = len(name_list)
        for step in range(1, min(max_kernel_num, n // 2 + 1)):
            sub_list = [name_list[i] for i in range(step)]
            m = len(sub_list)

            valid_n = int(n / m) * m
            pattern_match = all(name_list[i] == sub_list[i % m] for i in range(int(n / m) * m))
            if pattern_match:
                kernels_num = m
                act_iters = valid_n / m
                break
        dropped_indexs = device_df.iloc[valid_n:].index.tolist()
        if kernels_num == 0:
            print("data missed, the time may be inaccurate!")

    test_df = device_df.iloc[:valid_n].reset_index()
    grouped_kernel_df = test_df.groupby(test_df.index // kernels_num, sort=False).agg(
        {"self_device_time_total": "sum", "index": list}
    )

    # Remove warm iters
    sum_df = grouped_kernel_df.iloc[warm_iter:].reset_index(drop=True)
    out_range_idx = []
    if num_iters > 30:
        # IQR to remove abnormal data
        k = 1.5
        Q1 = sum_df["self_device_time_total"].quantile(0.25)
        Q3 = sum_df["self_device_time_total"].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - k * IQR
        upper = Q3 + k * IQR
        out_range_idx = sum_df.index[
            (sum_df["self_device_time_total"] < lower) | (sum_df["self_device_time_total"] > upper)
        ].tolist()
    out_range_num = len(out_range_idx)

    indices = {idx for i in out_range_idx for idx in sum_df.iloc[i]["index"]}

    index_sublists = grouped_kernel_df["index"].head(warm_iter).tolist()
    indices_to_add = [idx for sublist in index_sublists for idx in sublist]
    indices.update(indices_to_add)
    indices.update(dropped_indexs)
    if int(os.environ.get("AITER_LOG_MORE", 0)):
        print(f"abnormal data indices: {indices}")
        for i in indices:
            print(f"abnormal data: {df.iloc[i]['self_device_time_total']}")
    return list(indices), out_range_num + warm_iter + num_iters - act_iters


def get_trace_perf(prof, num_iters):
    """Extract performance data from torch.profiler results."""
    assert num_iters > 1
    warm_iter = 1
    num_iters -= warm_iter
    df = []
    cols = [
        "name",
        "self_cpu_time_total",
        "self_device_time_total",
        "device_type",
        "device_index",
    ]
    for el in prof.events():
        df.append([getattr(el, x, None) for x in cols])
    df = pd.DataFrame(df, columns=cols)
    # Remove abnormal data
    dropped_num = warm_iter
    dropped_indexs, dropped_num = post_process_data(df, num_iters + warm_iter, warm_iter)
    df = df.drop(dropped_indexs)
    iter_init = 0  # warm_iter dropped
    df["cnt"] = 1
    rets = []

    for name, d in df.groupby("name", sort=False):
        kernel_num_per_iter = iter_init
        if str(d["device_type"].iat[0]).split(".")[-1] != "CUDA":
            kernel_num_per_iter = 1
        r = d.iloc[kernel_num_per_iter:][["cnt", "self_cpu_time_total", "self_device_time_total"]].sum()
        if not r.empty:
            device_type = str(d["device_type"].iat[0]).split(".")[-1]
            r["name"] = name
            r["device_type"] = device_type
            r["device_index"] = str(d["device_index"].iat[0])
            if device_type == "CUDA":
                r["device_time_sum"] = r["self_device_time_total"]
                r["host_time_sum"] = 0
            else:
                r["host_time_sum"] = r["self_device_time_total"]
                r["device_time_sum"] = 0
            r["device_time_avg"] = r["device_time_sum"] / r["cnt"] if r["cnt"] > 0 else 0
        rets.append(r)
    df = pd.DataFrame(rets)
    cols = [
        "name",
        "cnt",
        "host_time_sum",
        "device_time_sum",
        "device_time_avg",
        "device_type",
        "device_index",
    ]
    cols = [el for el in cols if el in df.columns]
    df = df[(df.host_time_sum > 0) | (df.device_time_sum > 0)]

    timerList = [
        "host_time_sum",
        "device_time_sum",
    ]
    df = df[cols].sort_values(timerList, ignore_index=True)
    actual_iters = num_iters + warm_iter - dropped_num
    if df.empty:
        print("no valid data after post process!")

    avg_name = "[avg us/iter]"
    for el in timerList:
        if el == "host_time_sum":
            df.at[avg_name, el] = df[el].sum() / num_iters
        else:
            df.at[avg_name, el] = df[el].sum() / actual_iters
    if int(os.environ.get("AITER_LOG_MORE", 0)):
        pd.set_option("display.expand_frame_repr", False)
        pd.set_option("display.max_colwidth", 90)
        pd.set_option("display.float_format", "{:,.1f}".format)
        print(f"{df}")
    return df


def _free_port() -> int:
    """Get a free port for distributed communication."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = int(s.getsockname()[1])
    s.close()
    return port


def _normalize_dtype_arg(dtype_arg: str) -> str:
    """Accept both AIter-style names (fp16/bf16/fp32) and internal (f16/bf16/f32)."""
    d = (dtype_arg or "").strip().lower()
    if d in {"fp16", "f16"}:
        return "f16"
    if d in {"bf16"}:
        return "bf16"
    if d in {"fp32", "f32"}:
        return "f32"
    raise ValueError(f"unsupported dtype: {dtype_arg}")


# ============================================================================
# Distributed worker function for multi-GPU testing
# ============================================================================


def _dist_worker(
    rank: int,
    world_size: int,
    shape,
    dtype_str: str,
    port: int,
    num_iters: int,
    num_warmup: int,
    skip_check: bool,
    allreduce_impl: str,
    mode: str,
    save_trace: bool,
    result_dict: dict,
):
    """Worker function for distributed allreduce testing.

    Args:
        rank: Process rank
        world_size: Number of processes/GPUs
        shape: Shape of input tensor (tuple)
        dtype_str: Data type string ("f16", "bf16", "f32")
        port: Port for distributed communication
        num_iters: Number of profiling iterations
        num_warmup: Number of warmup iterations
        skip_check: Whether to skip accuracy check
        allreduce_impl: Allreduce implementation ("flydsl" or "aiter")
        mode: "eager" or "cudagraph" - which path to run (separate flows)
        result_dict: Shared dictionary to collect results from all ranks
    """
    import warnings

    warnings.filterwarnings("ignore")
    _devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(_devnull_fd, 1)
    os.dup2(_devnull_fd, 2)
    os.close(_devnull_fd)

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)

    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    group = dist.group.WORLD

    # Normalize dtype string (accept fp16/fp32 as well as f16/f32)
    dtype_str = _normalize_dtype_arg(dtype_str)

    # Set dtype and tolerance
    if dtype_str == "f32":
        dtype = DTYPE_FP32
        atol = 1e-4
    elif dtype_str == "f16":
        dtype = DTYPE_FP16
        # NOTE: reference is fp32 sum; output is fp16, so error is dominated by fp16 quantization.
        # Scale by sqrt(world_size) since sum magnitude grows ~sqrt(ws) for random inputs.
        atol = 2e-3 * (float(world_size) ** 0.5) + 2e-3
    elif dtype_str == "bf16":
        dtype = DTYPE_BF16
        # bf16 has lower mantissa; scale tolerance similarly.
        # NOTE: bf16 + cudagraph has a known precision issue in the aiter kernel
        # (max abs delta ~0.125 even in aiter's own test). Use relaxed tolerance
        # for cudagraph mode to match aiter's behavior.
        if mode == "cudagraph":
            atol = 0.15
        else:
            atol = 2e-3 * float(world_size) + 2e-3
    else:
        raise ValueError(f"unsupported dtype_str: {dtype_str}")

    os.environ["FLYDSL_AITER_IMPL"] = allreduce_impl

    torch.manual_seed(0)  # Same seed for all ranks
    x = torch.randn(shape, device=device, dtype=dtype).contiguous()
    x_flat = x.reshape(-1).contiguous()

    # Initialize allreduce
    handles = [torch.empty((1,), device="cpu", dtype=torch.uint8) for _ in range(world_size)]
    offsets = [0 for _ in range(world_size)]
    meta = torch.empty((meta_size(),), device=device, dtype=torch.int8)
    rank_data = x_flat
    out = torch.empty_like(x_flat)
    fa = init_custom_ar(meta, rank_data, handles, offsets, rank=rank, full_nvlink=True, out=out)

    # Warmup: align all ranks
    dist.all_reduce(torch.zeros(1, device=device), group=group)
    torch.cuda.synchronize()

    def _run_eager():
        nonlocal out
        if allreduce_impl == "aiter":
            # AIter: custom_all_reduce returns result, no out param
            result = fa.custom_all_reduce(x_flat, open_fp8_quant=False)
            if result is not None:
                out.copy_(result)
        else:
            # FlyDSL: uses out parameter
            fa.custom_all_reduce(x_flat, out=out, open_fp8_quant=False)

    try:
        if mode == "eager":
            for _ in range(num_warmup):
                _run_eager()
            torch.cuda.synchronize()
            dist.barrier(device_ids=[rank])
            if not skip_check:
                out.fill_(0)
                torch.cuda.synchronize()
                dist.barrier(device_ids=[rank])
                _run_eager()
                torch.cuda.synchronize()
                dist.barrier(device_ids=[rank])
                gathered = [torch.empty_like(x_flat) for _ in range(world_size)]
                dist.all_gather(gathered, x_flat, group=group)
                ref_f32 = torch.zeros_like(x_flat, dtype=torch.float32)
                for t in gathered:
                    ref_f32 += t.to(torch.float32)
                max_err = (out.to(torch.float32) - ref_f32).abs().max().item()
                if max_err >= atol:
                    print(out[:10])
                    print(ref_f32[:10])
                assert max_err < atol, f"[rank={rank}] max_err={max_err:.3e} >= atol={atol}"
            else:
                max_err = 0.0

            if num_iters <= 1:
                raise ValueError("num_iters must be > 1 when dropping first measured iteration")

            torch.cuda.synchronize()
            dist.barrier(device_ids=[rank])
            start_evt = torch.cuda.Event(enable_timing=True)
            first_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            with tpf.profile(
                activities=[tpf.ProfilerActivity.CPU, tpf.ProfilerActivity.CUDA],
                profile_memory=False,
                with_stack=True,
                with_modules=True,
            ) as prof:
                start_evt.record()
                _run_eager()
                first_evt.record()
                for _ in range(num_iters - 1):
                    _run_eager()
                end_evt.record()
                torch.cuda.synchronize()
            if save_trace:
                prof.export_chrome_trace(f"profiler_trace_{rank}_{allreduce_impl}_eager.json")
            perf_df = get_trace_perf(prof, num_iters)
            total_ms_wo_first = first_evt.elapsed_time(end_evt)
            avg_time_us = (total_ms_wo_first * 1000.0) / (num_iters - 1)
            device_time_sum = total_ms_wo_first * 1000.0
            kernel_name = "unknown"
            if not perf_df.empty and "name" in perf_df.columns and "device_time_sum" in perf_df.columns:
                top_kernel = perf_df.nlargest(1, "device_time_sum")
                if not top_kernel.empty:
                    kernel_name = top_kernel.iloc[0]["name"]
            result = {
                "rank": rank,
                "shape": shape,
                "dtype": dtype_str,
                "world_size": world_size,
                "mode": "eager",
                "max_error": max_err,
                "avg_time_us": avg_time_us,
                "device_time_sum_us": device_time_sum,
                "kernel_name": kernel_name,
                "num_iters": num_iters,
                "num_warmup": num_warmup,
            }
            result_dict[rank] = result

        elif mode == "cudagraph":
            if not hasattr(fa, "capture"):
                if rank == 0:
                    print("[test_allreduce] WARN: fa has no capture(); skipping cudagraph.", flush=True)
                result_dict[rank] = {
                    "rank": rank,
                    "shape": shape,
                    "dtype": dtype_str,
                    "world_size": world_size,
                    "mode": "cudagraph",
                    "max_error": float("nan"),
                    "avg_time_us": 0.0,
                    "device_time_sum_us": 0.0,
                    "kernel_name": "skip",
                    "num_iters": num_iters,
                    "num_warmup": num_warmup,
                    "error": "no capture()",
                }
            else:
                # Use a separate stream for graph capture (matches aiter's graph_capture pattern)
                capture_stream = torch.cuda.Stream()
                graph = torch.cuda.CUDAGraph()
                try:
                    curr_stream = torch.cuda.current_stream()
                    capture_stream.wait_stream(curr_stream)
                    with fa.capture():
                        with torch.cuda.stream(capture_stream):
                            with torch.cuda.graph(graph, stream=capture_stream):
                                if allreduce_impl == "aiter":
                                    result = fa.custom_all_reduce(x_flat, open_fp8_quant=False)
                                    if result is not None:
                                        out.copy_(result)
                                else:
                                    fa.custom_all_reduce(x_flat, out=out, open_fp8_quant=False)
                    # IPC handles exchanged at capture exit
                except Exception as cap_e:
                    if rank == 0:
                        print(f"[rank={rank}] WARN: cudagraph capture failed: {cap_e}", flush=True)
                    result_dict[rank] = {
                        "rank": rank,
                        "shape": shape,
                        "dtype": dtype_str,
                        "world_size": world_size,
                        "mode": "cudagraph",
                        "max_error": float("nan"),
                        "avg_time_us": 0.0,
                        "device_time_sum_us": 0.0,
                        "kernel_name": "skip",
                        "num_iters": num_iters,
                        "num_warmup": num_warmup,
                        "error": str(cap_e),
                    }
                else:
                    torch.manual_seed(42 + rank)
                    x_flat.copy_(torch.randn_like(x_flat, device=device, dtype=dtype))
                    out.fill_(0)
                    torch.cuda.synchronize()

                    if not skip_check:
                        dist.barrier(device_ids=[rank])
                        graph.replay()
                        torch.cuda.synchronize()
                        dist.barrier(device_ids=[rank])
                        gathered = [torch.empty_like(x_flat) for _ in range(world_size)]
                        dist.all_gather(gathered, x_flat, group=group)
                        ref_f32 = torch.zeros_like(x_flat, dtype=torch.float32)
                        for t in gathered:
                            ref_f32 += t.to(torch.float32)
                        max_err = (out.to(torch.float32) - ref_f32).abs().max().item()
                        assert max_err < atol, f"[rank={rank}] cudagraph max_err={max_err:.3e} >= atol={atol}"
                    else:
                        max_err = 0.0

                    # Graph mode warmup should run in graph mode (replay).
                    dist.barrier(device_ids=[rank])
                    for _ in range(num_warmup):
                        graph.replay()
                    torch.cuda.synchronize()
                    dist.barrier(device_ids=[rank])

                    if num_iters <= 1:
                        raise ValueError("num_iters must be > 1 when dropping first measured replay")

                    start_evt = torch.cuda.Event(enable_timing=True)
                    first_evt = torch.cuda.Event(enable_timing=True)
                    end_evt = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()

                    with tpf.profile(
                        activities=[tpf.ProfilerActivity.CPU, tpf.ProfilerActivity.CUDA],
                        profile_memory=False,
                        with_stack=True,
                        with_modules=True,
                    ) as prof:
                        # Align all ranks at profiling boundary.
                        dist.barrier(device_ids=[rank])
                        start_evt.record()
                        graph.replay()
                        first_evt.record()
                        for _ in range(num_iters - 1):
                            graph.replay()
                        end_evt.record()
                        torch.cuda.synchronize()
                    if save_trace:
                        prof.export_chrome_trace(f"profiler_trace_{rank}_{allreduce_impl}_cudagraph.json")

                    # Drop the first measured replay from performance statistics.
                    total_ms_wo_first = first_evt.elapsed_time(end_evt)
                    avg_time_us = (total_ms_wo_first * 1000.0) / (num_iters - 1)
                    device_time_sum = total_ms_wo_first * 1000.0
                    result_dict[rank] = {
                        "rank": rank,
                        "shape": shape,
                        "dtype": dtype_str,
                        "world_size": world_size,
                        "mode": "cudagraph",
                        "max_error": max_err,
                        "avg_time_us": avg_time_us,
                        "device_time_sum_us": device_time_sum,
                        "kernel_name": "cudagraph_replay",
                        "num_iters": num_iters,
                        "num_warmup": num_warmup,
                    }
        else:
            raise ValueError(f"unsupported mode={mode!r}")

    except Exception as e:
        print(f"[rank={rank}] Error: {e}", flush=True)
        import traceback

        traceback.print_exc()
        result = {
            "rank": rank,
            "shape": shape,
            "dtype": dtype_str,
            "world_size": world_size,
            "mode": mode,
            "max_error": float("inf"),
            "avg_time_us": 0.0,
            "device_time_sum_us": 0.0,
            "kernel_name": "error",
            "num_iters": num_iters,
            "num_warmup": num_warmup,
            "error": str(e),
        }
        result_dict[rank] = result
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ============================================================================
# Main test function
# ============================================================================


def run_all_tests(
    world_size: int = 8,
    num_iters: int = 101,
    num_warmup: int = 5,
    skip_check: bool = False,
    allreduce_impl: str = "flydsl",
    mode: str = "eager",
    save_trace: bool = False,
    configs: list = None,
    output_csv: str = None,
):
    """Run all accuracy and performance tests, collect results and save to CSV.

    Args:
        world_size: Number of GPUs/processes
        num_iters: Number of profiling iterations
        num_warmup: Number of warmup iterations
        skip_check: Whether to skip accuracy check
        allreduce_impl: Allreduce implementation ("flydsl" or "aiter")
        mode: "eager" or "cudagraph" - which path to run (default: eager)
        configs: List of (shape, dtype_str) tuples. If None, uses default configs.
    """
    ng = torch.cuda.device_count()
    if ng < world_size:
        raise RuntimeError(f"need >= {world_size} GPUs, got {ng}")

    # Test configurations
    # Format: (shape_tuple, dtype_str)
    # Shape numel must be multiple of pack size: f16/bf16 -> 8 elems, f32 -> 4 elems
    if configs is None:
        default_configs = [
            ((128, 8192), "fp16"),  # 1048576 elements, bf16
        ]
    else:
        default_configs = configs

    all_results = []

    print("=" * 80)
    print("Starting FlyDSL AllReduce Multi-GPU Tests")
    print("=" * 80)
    print(f"World size: {world_size}")
    print("Backend: aiter")
    print(f"Allreduce impl: {allreduce_impl}")
    print(f"Mode: {mode}")
    print(f"Profile iterations: {num_iters}, Warmup: {num_warmup}")
    print(f"Skip check: {skip_check}")
    print("=" * 80)

    for shape, dtype_str in default_configs:
        # Normalize dtype string
        dtype_str = _normalize_dtype_arg(dtype_str)
        print(f"\nTesting: shape={shape}, dtype={dtype_str}")

        # Verify pack alignment
        numel = 1
        for d in shape:
            numel *= d
        if dtype_str in {"f16", "bf16"}:
            pack = 8
        else:
            pack = 4

        if numel % pack != 0:
            print(f"  WARNING: shape numel={numel} is not multiple of {pack} for dtype {dtype_str}, skipping")
            continue

        try:
            # Create shared dictionary for results
            manager = mp.Manager()
            result_dict = manager.dict()

            # Get free port
            port = _free_port()

            # Spawn processes
            mp.spawn(
                _dist_worker,
                args=(
                    world_size,
                    shape,
                    dtype_str,
                    port,
                    num_iters,
                    num_warmup,
                    skip_check,
                    allreduce_impl,
                    mode,
                    save_trace,
                    result_dict,
                ),
                nprocs=world_size,
                join=True,
            )

            # Collect results from all ranks
            rank_results = [result_dict[i] for i in range(world_size) if i in result_dict]

            # Sort by rank
            rank_results.sort(key=lambda x: x["rank"])

            if rank_results:
                print(f"  ✓ Test completed for all {len(rank_results)} ranks")

                # Calculate aggregate statistics
                max_errors = [r["max_error"] for r in rank_results]
                avg_times = [r["avg_time_us"] for r in rank_results]

                max_error = max(max_errors)
                mean_avg_time = np.mean(avg_times)
                max_avg_time = max(avg_times)
                min_avg_time = min(avg_times)

                print(f"    Max error: {max_error:.3e}")
                print(f"    Avg time: mean={mean_avg_time:.3f} us/iter, min={min_avg_time:.3f}, max={max_avg_time:.3f}")

                # Add aggregate row
                rank0 = rank_results[0] if rank_results else {}
                has_failure = any(r.get("error") or r.get("kernel_name") in ("skip", "error") for r in rank_results)
                aggregate_result = {
                    "rank": "aggregate",
                    "shape": str(shape),
                    "dtype": dtype_str,
                    "world_size": world_size,
                    "mode": mode,
                    "max_error": max_error,
                    "avg_time_us": mean_avg_time,
                    "min_avg_time_us": min_avg_time,
                    "max_avg_time_us": max_avg_time,
                    "device_time_sum_us": sum(r["device_time_sum_us"] for r in rank_results),
                    "kernel_name": rank0.get("kernel_name", "unknown"),
                    "num_iters": num_iters,
                    "num_warmup": num_warmup,
                    "acc_res": "failed" if has_failure else "pass",
                }
                all_results.append(aggregate_result)

                # Add individual rank results
                for r in rank_results:
                    r["shape"] = str(r["shape"])  # Convert tuple to string for CSV
                    all_results.append(r)

        except Exception as e:
            print(f"    ✗ Test failed: {e}")
            import traceback

            traceback.print_exc()

    # Convert to DataFrame and save to CSV
    if all_results:
        df = pd.DataFrame(all_results)
        csv_filename = output_csv if output_csv else "flydsl_allreduce_perf.csv"
        df.to_csv(csv_filename, index=False)
        print("\n" + "=" * 80)
        print(f"Results saved to: {csv_filename}")
        print("=" * 80)
        print("\nSummary (aggregate rows only):")
        aggregate_df = df[df["rank"] == "aggregate"]
        if not aggregate_df.empty:
            print(aggregate_df.to_string(index=False))
        print("=" * 80)

        failed = [r for r in all_results if r.get("rank") == "aggregate" and r.get("acc_res") == "failed"]
        if failed:
            print("\n✗ FAILED cases:")
            for r in failed:
                print(f"  {r['shape']}  {r['dtype']}  {r['mode']}  → {r.get('kernel_name', 'unknown')}")
            sys.exit(1)

        return df
    else:
        print("\nNo results to save.")
        return pd.DataFrame()


# ============================================================================
# Pytest test functions for 8-GPU allreduce CI testing
# ============================================================================


def _count_physical_gpus() -> int:
    """Return number of physically available GPUs via a fresh subprocess.

    Using a subprocess bypasses both HIP_VISIBLE_DEVICES restrictions and
    PyTorch's internal device-count cache in the parent pytest process.
    """
    import subprocess as _sp

    env = {k: v for k, v in os.environ.items() if k != "HIP_VISIBLE_DEVICES"}
    try:
        r = _sp.run(
            [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        return int(r.stdout.strip()) if r.returncode == 0 else 0
    except Exception:
        return 0


# All 8-GPU test configurations (always run, no large_shape distinction).
_8GPU_PARAMS = [
    # (shape,          dtype_str,  mode)
    # --- small shapes (edge-case coverage, aligned with aiter) ---
    ((2, 7168), "bf16", "cudagraph"),  # 14 K elements · BF16 · cudagraph (aiter shape)
    ((16, 4096), "fp16", "eager"),  # 64 K elements · FP16 · eager
    # --- medium shapes ---
    ((128, 8192), "bf16", "cudagraph"),  # 1 M elements  · BF16 · cudagraph
    ((96, 4096), "fp16", "eager"),  # 384 K elements · FP16 · eager
    # --- eager + cudagraph cross-dtype ---
    ((512, 8192), "bf16", "eager"),  # 4 M elements  · BF16 · eager
    ((1024, 8192), "fp16", "cudagraph"),  # 8 M elements  · FP16 · cudagraph
    # --- fp32 coverage ---
    ((64, 4096), "fp32", "eager"),  # 256 K elements · FP32 · eager
]

# 4-GPU test configurations (fp32 + smaller world_size coverage).
_4GPU_PARAMS = [
    # (shape,          dtype_str,  mode)
    ((64, 4096), "fp32", "eager"),  # 256 K elements · FP32 · eager
    ((128, 8192), "fp16", "eager"),  # 1 M elements   · FP16 · eager
    ((64, 8192), "bf16", "cudagraph"),  # 512 K elements · BF16 · cudagraph
]


# 8-GPU benchmark configurations: cover all 3 kernel paths × 3 dtypes, cudagraph mode.
#   small  (2×7168)    → 1-stage kernel
#   medium (128×8192)  → 2-stage kernel
#   large  (1024×8192) → write-mode kernel
_BENCHMARK_PARAMS = [
    # (shape,           dtype_str, mode)
    ((2, 7168), "fp16", "cudagraph"),
    ((32, 8192), "fp32", "cudagraph"),
    ((128, 8192), "fp16", "cudagraph"),
    ((1024, 7168), "bf16", "cudagraph"),
    ((4096, 8192), "bf16", "cudagraph"),
]


def _run_subprocess(*, world_size, shape, dtype_str, mode, iters=10, warmup=2, output_csv=None, timeout=600):
    """Launch the allreduce harness in a subprocess and assert success."""
    import subprocess as _sp

    env = {k: v for k, v in os.environ.items() if k != "HIP_VISIBLE_DEVICES"}
    shape_str = ",".join(str(d) for d in shape) + f",{dtype_str}"

    cmd = [
        sys.executable,
        __file__,
        "--world_size",
        str(world_size),
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
        "--shapes",
        shape_str,
        "--mode",
        mode,
        "--allreduce_impl",
        "flydsl",
    ]
    if output_csv:
        cmd += ["--output_csv", output_csv]
    result = _sp.run(cmd, env=env, timeout=timeout, capture_output=True, text=True)
    assert result.returncode == 0, (
        f"{world_size}-GPU allreduce FAILED: shape={shape}, dtype={dtype_str}, "
        f"mode={mode} (exit code {result.returncode})\n"
        f"stdout (last 2000 chars):\n{result.stdout[-2000:]}\n"
        f"stderr (last 2000 chars):\n{result.stderr[-2000:]}"
    )
    return result


def _run_subprocess_test(*, world_size, shape, dtype_str, mode):
    """Launch the allreduce accuracy test in a subprocess."""
    _run_subprocess(world_size=world_size, shape=shape, dtype_str=dtype_str, mode=mode)


def _run_subprocess_benchmark(*, world_size, shape, dtype_str, mode):
    """Launch the allreduce benchmark in a subprocess with more iterations.

    Returns the CSV output path for downstream baseline comparison.
    """
    shape_tag = "x".join(str(d) for d in shape)
    csv_path = f"/tmp/allreduce_bench_{shape_tag}_{dtype_str}_{mode}.csv"
    result = _run_subprocess(
        world_size=world_size,
        shape=shape,
        dtype_str=dtype_str,
        mode=mode,
        iters=51,
        warmup=5,
        output_csv=csv_path,
        timeout=900,
    )
    if result.stdout:
        for line in result.stdout.splitlines():
            if "avg_time" in line.lower() or "max_error" in line.lower() or "aggregate" in line.lower():
                print(line)
    return csv_path


def _param_id(shape, dtype_str, mode):
    s = "x".join(str(d) for d in shape)
    return f"{s}-{dtype_str}-{mode}"


@pytest.mark.multi_gpu
@pytest.mark.parametrize("shape,dtype_str,mode", _8GPU_PARAMS, ids=[_param_id(*p) for p in _8GPU_PARAMS])
def test_allreduce_8gpu_accuracy(shape, dtype_str, mode):
    """8-GPU allreduce accuracy test.

    Runs the allreduce harness in a child subprocess so that
    HIP_VISIBLE_DEVICES (auto-set by run_tests.sh to one GPU index)
    does not limit device visibility inside the distributed workers.

    Skipped automatically on machines with fewer than 8 physical GPUs.
    """
    phys_ng = _count_physical_gpus()
    if phys_ng < 8:
        pytest.skip(f"Requires >= 8 physical GPUs, found {phys_ng}.")
    _run_subprocess_test(world_size=8, shape=shape, dtype_str=dtype_str, mode=mode)


@pytest.mark.multi_gpu
@pytest.mark.benchmark
@pytest.mark.parametrize("shape,dtype_str,mode", _BENCHMARK_PARAMS, ids=[_param_id(*p) for p in _BENCHMARK_PARAMS])
def test_allreduce_8gpu_benchmark(shape, dtype_str, mode):
    """8-GPU allreduce benchmark test.

    Uses 51 iters / 5 warmup to get stable timing data.
    Performance regression is checked at the CI workflow level by comparing
    this PR's results against the main branch (run separately).
    """
    phys_ng = _count_physical_gpus()
    if phys_ng < 8:
        pytest.skip(f"Requires >= 8 physical GPUs, found {phys_ng}.")
    _run_subprocess_benchmark(world_size=8, shape=shape, dtype_str=dtype_str, mode=mode)


def _small_max_size_worker(rank: int, world_size: int, port: int):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    handles = [torch.empty((1,), device="cpu", dtype=torch.uint8) for _ in range(world_size)]
    offsets = [0 for _ in range(world_size)]
    meta = torch.empty((meta_size(),), device=device, dtype=torch.int8)
    # With a 1 MiB max_size the IPC input buffer is a block inside one of the caching allocator's segments, not the
    # segment's start. The input is allocated afterwards, so the segment does not start with a copy of it.
    fa = init_custom_ar(meta, meta, handles, offsets, rank=rank, full_nvlink=True, max_size=1 << 20)
    x = torch.full((2560,), float(rank + 1), dtype=torch.bfloat16, device=device)
    out = fa.custom_all_reduce(x)
    # Peers read this rank's input buffer in their kernels; keep it until every rank is done.
    dist.barrier(device_ids=[rank])
    expected = torch.full_like(x, world_size * (world_size + 1) // 2)
    wrong = int((out != expected).sum())
    assert wrong == 0, f"[rank={rank}] {wrong} of {out.numel()} elements wrong, first {out[0].item()}"
    dist.destroy_process_group()


@pytest.mark.multi_gpu
def test_allreduce_4gpu_small_max_size(monkeypatch):
    """Eager all-reduce whose IPC input buffers do not start their allocations (max_size 1 MiB)."""
    phys_ng = _count_physical_gpus()
    if phys_ng < 4:
        pytest.skip(f"Requires >= 4 physical GPUs, found {phys_ng}.")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    mp.spawn(_small_max_size_worker, args=(4, _free_port()), nprocs=4)


@pytest.mark.multi_gpu
@pytest.mark.parametrize("shape,dtype_str,mode", _4GPU_PARAMS, ids=[_param_id(*p) for p in _4GPU_PARAMS])
def test_allreduce_4gpu_accuracy(shape, dtype_str, mode):
    """4-GPU allreduce accuracy test (covers fp32 and world_size=4)."""
    phys_ng = _count_physical_gpus()
    if phys_ng < 4:
        pytest.skip(f"Requires >= 4 physical GPUs, found {phys_ng}.")
    _run_subprocess_test(world_size=4, shape=shape, dtype_str=dtype_str, mode=mode)


# bf16 inputs of ranks 0-3 whose fp32 sum rounds to different bf16 values depending on the order the ranks are added.
_ORDER_SENSITIVE_BF16 = [1.53125, 1.796875, -1.424923539161682e-07, -1.1796875]


def _ranks_agree_worker(rank: int, world_size: int, port: int):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.manual_seed(rank)

    x = torch.full((2560,), _ORDER_SENSITIVE_BF16[rank], dtype=torch.bfloat16, device=device)
    handles = [torch.empty((1,), device="cpu", dtype=torch.uint8) for _ in range(world_size)]
    offsets = [0 for _ in range(world_size)]
    meta = torch.empty((meta_size(),), device=device, dtype=torch.int8)
    fa = init_custom_ar(meta, x, handles, offsets, rank=rank, full_nvlink=True)

    def assert_ranks_agree(out, what):
        gathered = [torch.empty_like(out) for _ in range(world_size)]
        dist.all_gather(gathered, out)
        ref = gathered[0].view(torch.int16)
        differ = [r for r, t in enumerate(gathered) if not torch.equal(t.view(torch.int16), ref)]
        assert not differ, f"[rank={rank}] {what}: ranks {differ} hold other bytes than rank 0"

    assert_ranks_agree(fa.custom_all_reduce(x), "1-stage, eager")

    # 2-stage, single- and double-buffered loop: a rank's partition of 373 x 2560 (130 x 2560) leaves 16 (32) packs for
    # a block's last pass, so that pass has work only in the first of the rank's two waves. 16 calls of each in one
    # graph, each on its own input, so a call that reads a peer's partial sums before they are written gets the
    # previous call's.
    xs = [torch.empty(m * 2560, dtype=torch.bfloat16, device=device) for m in (373, 130) for _ in range(16)]
    outs = [torch.empty_like(t) for t in xs]
    for i in (0, 16):
        fa.custom_all_reduce(xs[i], out=outs[i])
    x_graph, out_graph = x.clone(), torch.empty_like(x)
    graph = torch.cuda.CUDAGraph()
    with fa.capture():
        with torch.cuda.graph(graph):
            fa.custom_all_reduce(x_graph, out=out_graph)
            for inp, out in zip(xs, outs):
                fa.custom_all_reduce(inp, out=out)
    for replay in range(20):
        for t in xs:
            t.normal_()
        graph.replay()
        assert_ranks_agree(out_graph, f"1-stage, graph, replay {replay}")
        for i, out in enumerate(outs):
            assert_ranks_agree(out, f"2-stage, graph, replay {replay}, call {i}")
    dist.destroy_process_group()


@pytest.mark.multi_gpu
def test_allreduce_4gpu_ranks_agree(monkeypatch):
    """Every rank gets the same bytes back, from the 1-stage and the 2-stage kernel."""
    phys_ng = _count_physical_gpus()
    if phys_ng < 4:
        pytest.skip(f"Requires >= 4 physical GPUs, found {phys_ng}.")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    context = mp.spawn(_ranks_agree_worker, args=(4, _free_port()), nprocs=4, join=False)
    deadline = time.monotonic() + 600
    while not context.join(timeout=10):
        if time.monotonic() > deadline:
            for p in context.processes:
                p.kill()
            pytest.fail("4-GPU rank-agreement test timed out after 600 s")


def _cudagraph_capture_pool_worker(rank: int, world_size: int, port: int):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    handles = [torch.empty((1,), device="cpu", dtype=torch.uint8) for _ in range(world_size)]
    offsets = [0 for _ in range(world_size)]
    meta = torch.empty((meta_size(),), device=device, dtype=torch.int8)
    fa = init_custom_ar(meta, meta, handles, offsets, rank=rank, full_nvlink=True, max_size=16 << 20)

    x1 = torch.full((2560,), float(rank + 1), dtype=torch.bfloat16, device=device)
    x2 = torch.full((2560,), float(2 * (rank + 1)), dtype=torch.bfloat16, device=device)
    x3 = torch.full((2560,), float(3 * (rank + 1)), dtype=torch.bfloat16, device=device)
    # Warm up JIT compilation before CUDA-graph capture.
    fa.custom_all_reduce(x1)
    torch.cuda.synchronize()
    dist.barrier(device_ids=[rank])

    # 1. Intra-graph freed block reuse (#1493): scratch (8 x int64) is written by a kernel inside g1 and freed
    # before x2's first captured custom_all_reduce call; x2's pointer array must not land in scratch's block.
    g1 = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with fa.capture():
        with torch.cuda.graph(g1, stream=s):
            y1 = fa.custom_all_reduce(x1)
            scratch = torch.ones(8, dtype=torch.int64, device=device)
            _kept = torch.empty(4096, dtype=torch.uint8, device=device)
            freed_ptr = scratch.data_ptr()
            del scratch
            y2 = fa.custom_all_reduce(x2)
    torch.cuda.synchronize()
    assert fa._graph_ptrs_cache[x2.data_ptr()].data_ptr() != freed_ptr

    # 2. Cross-capture lifetime with a shared graph memory pool: capturing g2 on the same communicator and pool
    # must not release or overwrite g1's registered pointer arrays.
    g2 = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with fa.capture():
        with torch.cuda.graph(g2, pool=g1.pool(), stream=s):
            _clobber = [torch.ones(8, dtype=torch.int64, device=device) for _ in range(16)]
            y3 = fa.custom_all_reduce(x3)
    torch.cuda.synchronize()
    dist.barrier(device_ids=[rank])

    base_sum = float(world_size * (world_size + 1) // 2)
    for step in range(1, 5):
        x1.fill_(float(step * (rank + 1)))
        x2.fill_(float(2 * step * (rank + 1)))
        x3.fill_(float(3 * step * (rank + 1)))
        y1.zero_()
        y2.zero_()
        y3.zero_()
        torch.cuda.synchronize()
        dist.barrier(device_ids=[rank])

        g2.replay()
        torch.cuda.synchronize()
        dist.barrier(device_ids=[rank])
        exp3 = torch.full_like(y3, 3.0 * step * base_sum)
        assert torch.equal(y3, exp3), f"[rank={rank}] step={step} g2 y3={y3[0].item()} != {exp3[0].item()}"

        g1.replay()
        torch.cuda.synchronize()
        dist.barrier(device_ids=[rank])
        exp1 = torch.full_like(y1, 1.0 * step * base_sum)
        exp2 = torch.full_like(y2, 2.0 * step * base_sum)
        assert torch.equal(y1, exp1), f"[rank={rank}] step={step} g1 y1={y1[0].item()} != {exp1[0].item()}"
        assert torch.equal(y2, exp2), f"[rank={rank}] step={step} g1 y2={y2[0].item()} != {exp2[0].item()}"

    fa.close()
    dist.destroy_process_group()


@pytest.mark.multi_gpu
def test_allreduce_4gpu_cudagraph_capture_pool(monkeypatch):
    """Graph pointer arrays live outside the capture pool and survive subsequent captures (#1493)."""
    phys_ng = _count_physical_gpus()
    if phys_ng < 4:
        pytest.skip(f"Requires >= 4 physical GPUs, found {phys_ng}.")
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    context = mp.spawn(_cudagraph_capture_pool_worker, args=(4, _free_port()), nprocs=4, join=False)
    deadline = time.monotonic() + 600
    while not context.join(timeout=10):
        if time.monotonic() > deadline:
            for p in context.processes:
                p.kill()
            pytest.fail("4-GPU cudagraph capture-pool test timed out after 600 s")


def _make_stubbed_allreduce_1gpu(
    monkeypatch,
    *,
    world_size: int = 4,
    rank: int = 1,
    graph_ptrs_capacity: int | None = 16,
):
    """Construct FlyDSLAllreduce on one GPU with IPC/collectives stubbed and real CUDAGraph capture."""
    device = torch.device("cuda:0")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(FlyDSLAllreduce, "_alloc_uncached", classmethod(lambda cls, size: 0x1000_0000))
    monkeypatch.setattr(FlyDSLAllreduce, "_free_device_mem", classmethod(lambda cls, ptr: None))
    monkeypatch.setattr(FlyDSLAllreduce, "_get_alloc_base_ptr", classmethod(lambda cls, dev_ptr: int(dev_ptr) & ~0xFFF))
    monkeypatch.setattr(
        FlyDSLAllreduce,
        "_get_mem_handle_bytes",
        classmethod(lambda cls, base_ptr: int(base_ptr).to_bytes(8, "little").ljust(64, b"\x00")),
    )
    opened_handles: list[int] = []

    def _fake_open(cls, handle_bytes: bytes) -> int:
        base = int.from_bytes(handle_bytes[:8], "little") + 0x0100_0000
        opened_handles.append(base)
        return base

    closed_handles: list[int] = []
    monkeypatch.setattr(FlyDSLAllreduce, "_open_mem_handle", classmethod(_fake_open))
    monkeypatch.setattr(FlyDSLAllreduce, "_close_mem_handle", classmethod(lambda cls, ptr: closed_handles.append(ptr)))

    def _fake_gather(group, shard_data):
        if isinstance(shard_data, list):
            out = []
            for r in range(world_size):
                rank_entries = []
                for hb, off in shard_data:
                    base = int.from_bytes(hb[:8], "little") + r * 0x1_0000
                    rank_entries.append((base.to_bytes(8, "little").ljust(64, b"\x00"), off))
                out.append(rank_entries)
            return out
        hb, off = shard_data
        out = []
        for r in range(world_size):
            base = int.from_bytes(hb[:8], "little") + r * 0x1_0000
            out.append((base.to_bytes(8, "little").ljust(64, b"\x00"), off))
        return out

    monkeypatch.setattr(FlyDSLAllreduce, "_gather_object_list_via_broadcast", staticmethod(_fake_gather))

    recorded_sinks: dict[int, torch.Tensor] = {}

    def _fake_run_kernel(
        self,
        N: int,
        dtype_str: str,
        *,
        gpu_in_ptrs_array=None,
        gpu_out_ptrs_array=None,
        inp_ptr: int = 0,
        out_ptr: int = 0,
        use_write_mode: bool = False,
        stream_ptr: int | None = None,
    ):
        ptrs_tensor = gpu_out_ptrs_array if use_write_mode else gpu_in_ptrs_array
        if ptrs_tensor is None:
            raise RuntimeError("expected non-null graph ptrs tensor")
        sink = recorded_sinks.get(out_ptr)
        if sink is not None:
            sink.copy_(ptrs_tensor)

    monkeypatch.setattr(FlyDSLAllreduce, "_run_kernel", _fake_run_kernel)

    kwargs = dict(
        group=None,
        device=device,
        max_size=1 << 20,
        world_size=world_size,
        rank=rank,
        full_nvlink=True,
    )
    if graph_ptrs_capacity is not None:
        kwargs["graph_ptrs_capacity"] = graph_ptrs_capacity
    ar = FlyDSLAllreduce(**kwargs)
    return ar, device, recorded_sinks, opened_handles, closed_handles


@pytest.mark.l2_device
def test_cudagraph_ptrs_isolated_from_capture_pool_and_re_captures(monkeypatch):
    """Reproduces #1493 on 1 GPU: freed capture-pool blocks and shared-pool re-captures must not overwrite ptr arrays."""
    ar, dev, recorded_sinks, opened_handles, closed_handles = _make_stubbed_allreduce_1gpu(
        monkeypatch, world_size=4, rank=1, graph_ptrs_capacity=None
    )

    x1 = torch.full((2560,), 1.0, dtype=torch.bfloat16, device=dev)
    x2 = torch.full((2560,), 2.0, dtype=torch.bfloat16, device=dev)
    x3 = torch.full((2560,), 3.0, dtype=torch.bfloat16, device=dev)
    y1 = torch.empty_like(x1)
    y2 = torch.empty_like(x2)
    y3 = torch.empty_like(x3)

    sink1 = torch.zeros(8, dtype=torch.int64, device=dev)
    sink2 = torch.zeros(8, dtype=torch.int64, device=dev)
    sink3 = torch.zeros(8, dtype=torch.int64, device=dev)
    recorded_sinks[y1.data_ptr()] = sink1
    recorded_sinks[y2.data_ptr()] = sink2
    recorded_sinks[y3.data_ptr()] = sink3

    g1 = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with ar.capture():
        with torch.cuda.graph(g1, stream=s):
            ar.custom_all_reduce(x1, out=y1)
            ar.custom_all_reduce(x1, out=y1)
            scratch = torch.ones(8, dtype=torch.int64, device=dev)
            _kept = torch.empty(4096, dtype=torch.uint8, device=dev)
            freed_ptr = scratch.data_ptr()
            del scratch
            ar.custom_all_reduce(x2, out=y2)

    assert ar._graph_ptrs_cursor == 2
    x2_ptrs_addr = ar._graph_ptrs_cache[x2.data_ptr()].data_ptr()
    assert x2_ptrs_addr != freed_ptr, "x2 pointer array must not be allocated from the graph capture pool"
    expected_x1_ptrs = ar._graph_ptrs_cache[x1.data_ptr()].cpu().tolist()
    expected_x2_ptrs = ar._graph_ptrs_cache[x2.data_ptr()].cpu().tolist()
    assert expected_x2_ptrs[1] == int(x2.data_ptr())

    g2 = torch.cuda.CUDAGraph()
    s.wait_stream(torch.cuda.current_stream())
    with ar.capture():
        with torch.cuda.graph(g2, pool=g1.pool(), stream=s):
            _clobber = [torch.full((8,), 99, dtype=torch.int64, device=dev) for _ in range(16)]
            ar.custom_all_reduce(x3, out=y3)

    assert ar._graph_ptrs_cursor == 3
    expected_x3_ptrs = ar._graph_ptrs_cache[x3.data_ptr()].cpu().tolist()

    for _ in range(2):
        sink3.zero_()
        torch.cuda.synchronize()
        g2.replay()
        torch.cuda.synchronize()
        assert sink3.cpu().tolist() == expected_x3_ptrs

        sink1.zero_()
        sink2.zero_()
        torch.cuda.synchronize()
        g1.replay()
        torch.cuda.synchronize()
        assert sink1.cpu().tolist() == expected_x1_ptrs
        assert sink2.cpu().tolist() == expected_x2_ptrs

    ar.close()
    assert len(closed_handles) == (3 + 3) * 3
    assert set(closed_handles) == set(opened_handles)
    with pytest.raises(RuntimeError, match="closed"):
        ar._get_or_create_graph_ptrs(x1, True)


@pytest.mark.l2_device
def test_cudagraph_ptrs_capacity_exhaustion_rolls_back(monkeypatch):
    """Overflowing graph_ptrs_capacity raises a clear RuntimeError and rolls back the cursor."""
    ar, dev, recorded_sinks, _, _ = _make_stubbed_allreduce_1gpu(
        monkeypatch, world_size=4, rank=0, graph_ptrs_capacity=1
    )
    x1 = torch.ones(2560, dtype=torch.bfloat16, device=dev)
    x2 = torch.ones(2560, dtype=torch.bfloat16, device=dev)
    y1 = torch.empty_like(x1)
    sink1 = torch.zeros(8, dtype=torch.int64, device=dev)
    recorded_sinks[y1.data_ptr()] = sink1

    with pytest.raises(RuntimeError, match="graph pointer buffer exhausted"):
        with ar.capture():
            ar._get_or_create_graph_ptrs(x1, True)
            ar._get_or_create_graph_ptrs(x2, True)

    assert ar._graph_ptrs_cursor == 0
    assert ar._graph_ipc_unreg_list == []
    assert ar._graph_ptrs_cache == {}

    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with ar.capture():
        with torch.cuda.graph(g, stream=s):
            ar.custom_all_reduce(x1, out=y1)

    assert ar._graph_ptrs_cursor == 1
    g.replay()
    torch.cuda.synchronize()
    assert sink1.cpu().tolist()[0] == int(x1.data_ptr())
    ar.close()


if __name__ == "__main__":
    freeze_support()
    # Align with AIter harness: use spawn to avoid fork+CUDA issues.
    set_start_method("spawn", force=True)

    import argparse

    parser = argparse.ArgumentParser(description="FlyDSL allreduce multi-GPU test runner")
    parser.add_argument(
        "--world_size",
        type=int,
        default=8,
        help="Number of GPUs/processes (default: 8)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=101,
        help="Number of profiling iterations (default: 101)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup iterations (default: 5)",
    )
    parser.add_argument(
        "--shapes",
        type=str,
        default="",
        help="Test shapes in format 'shape1,dtype1;shape2,dtype2' (e.g., '128,8192,f16;64,16384,f32')",
    )
    parser.add_argument(
        "--skip_check",
        action="store_true",
        help="Skip accuracy check",
    )
    parser.add_argument(
        "--allreduce_impl",
        type=str,
        default="flydsl",
        choices=["flydsl", "aiter"],
        help="Allreduce implementation (default: flydsl)",
    )
    parser.add_argument(
        "--save_trace",
        action="store_true",
        help="Save profiler chrome trace JSON files (default: disabled)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="eager",
        choices=["eager", "cudagraph"],
        help="Test mode: eager or cudagraph (default: eager)",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Path to save CSV results (default: flydsl_allreduce_perf.csv)",
    )
    args = parser.parse_args()

    # Parse shapes if provided
    configs = None
    if args.shapes:
        configs = []
        for part in args.shapes.split(";"):
            p = part.strip()
            if not p:
                continue
            # Format: "128,8192,f16" or "128,8192" (defaults to f16)
            parts = [x.strip() for x in p.split(",")]
            if len(parts) >= 2:
                shape_tuple = tuple(int(x) for x in parts[:-1])
                dtype = parts[-1] if len(parts) > 2 else "f16"
                # Normalize dtype string (accept fp16/fp32 as well as f16/f32)
                dtype = _normalize_dtype_arg(dtype)
                configs.append((shape_tuple, dtype))
        if not configs:
            configs = None

    run_all_tests(
        world_size=args.world_size,
        num_iters=args.iters,
        num_warmup=args.warmup,
        skip_check=args.skip_check,
        allreduce_impl=args.allreduce_impl,
        mode=args.mode,
        save_trace=args.save_trace,
        configs=configs,
        output_csv=args.output_csv,
    )
