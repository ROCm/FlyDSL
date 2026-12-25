# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Compare three instruction schedules for one gfx950 BF16/FP8 HD128 FMHA pipeline.

01-fmha_baseline.py  Leave scheduling and register allocation to LLVM.
02-fmha_hot_loop.py  Schedule FP8 packing, PV, QK and prefetches with explicit LDS waits.
03-fmha_expert.py    Place registers and basic blocks and select the expert instructions.

Each numbered stage is a standalone example. This driver loads their exported
FlyDSL launchers to compare them on the same tensors and stream.
"""

import argparse
import math
import os
import statistics
import subprocess
import sys
from functools import partial
from pathlib import Path

import torch

import flydsl.compiler as flyc

STAGES = {1: "baseline", 2: "hot_loop", 3: "expert"}
DIM, BLOCK_M = 128, 256


def compile_stage(stage, directory):
    source = Path(__file__).with_name(f"{stage:02d}-fmha_{STAGES[stage]}.py")
    print(f"Compiling {source.name}", flush=True)
    env = {**os.environ, "FLYDSL_GPU_ARCH": "gfx950"}
    if env.get("FLYDSL_DUMP_DIR"):
        env["FLYDSL_DUMP_DIR"] = str(Path(env["FLYDSL_DUMP_DIR"]) / STAGES[stage])
    subprocess.run(
        [sys.executable, source, "--compile-only", "--dump-dir", directory],
        env=env,
        check=True,
    )


def validate(kernels, q, k, v, out, lse):
    # Bound the FP32 reference workspace while checking every query and every head.
    expected = torch.empty_like(out, dtype=torch.float32)
    expected_lse = torch.empty_like(lse)
    kt, vf = k.float().transpose(-2, -1), v.float()
    for start in range(0, q.size(2), BLOCK_M):
        rows = slice(start, start + BLOCK_M)
        scores = (q[:, :, rows].float() @ kt) / math.sqrt(DIM)
        expected[:, :, rows] = scores.softmax(-1) @ vf
        expected_lse[:, :, rows] = scores.logsumexp(-1)

    first = None
    for name, launch in kernels.items():
        for _ in range(3):
            out.fill_(math.nan)
            lse.fill_(math.nan)
            launch()
            if first is None:
                first = out.clone(), lse.clone()
                error = (out - expected).norm() / expected.norm()
                lse_error = (lse - expected_lse).abs().max()
                print(f"FP32 reference  relative L2 {error:.4%}  max LSE error {lse_error:.5f}")
                if not (error < 0.05 and lse_error < 0.1):
                    raise AssertionError(f"{name} exceeds the BF16/FP8 error tolerance")
            elif not torch.equal(out, first[0]) or not torch.equal(lse, first[1]):
                raise AssertionError(f"{name} output or LSE differs from the first launch")


def benchmark(kernels, iterations, rounds, flops):
    samples = {name: [] for name in kernels}
    names = list(kernels)
    for launch in kernels.values():
        for _ in range(10):
            launch()
    torch.cuda.synchronize()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(rounds):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            launch = kernels[name]
            start.record()
            for _ in range(iterations):
                launch()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / iterations)

    print("schedule      median us   MAD us   TFLOP/s  vs first  vs previous")
    first = previous = None
    for name, times in samples.items():
        us = statistics.median(times)
        mad = statistics.median(abs(t - us) for t in times)
        if first is None:
            first = previous = us
        print(f"{name:12} {us:10.2f} {mad:8.2f} {flops / us / 1e6:9.1f} {first / us:8.3f}x {previous / us:10.3f}x")
        previous = us


def run(args, modules, m, n):
    b, h = args.batch, args.heads
    print(f"B={b} H={h} Q={m} KV={n} D={DIM}  {args.rounds} rounds x {args.iterations} launches")
    torch.manual_seed(42)
    q = torch.randn(b, h, m, DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h, n, DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, h, n, DIM, device="cuda").to(torch.float8_e4m3fn)
    out = torch.empty_like(q)
    lse = torch.empty(b, h, m, device="cuda", dtype=torch.float32)
    scale = torch.ones(1, device="cuda", dtype=torch.float32)

    stream = torch.cuda.current_stream()
    pointers = (q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), lse.data_ptr(), scale.data_ptr())
    kernels = {name: partial(module, *pointers, b, h, m, n, stream) for name, module in modules.items()}
    validate(kernels, q, k, v, out, lse)
    benchmark(kernels, args.iterations, args.rounds, 4 * b * h * m * n * DIM)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, choices=STAGES, help="select one schedule (default: all stages)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compile-only", action="store_true")
    modes.add_argument("--run-dir", type=Path, help="benchmark previously compiled schedules")
    parser.add_argument("--dump-dir", type=Path, default=Path("build-inst-isa/progressive"))
    parser.add_argument("--length", type=int, nargs="+", default=[2048], help="query lengths, multiples of 256")
    parser.add_argument("--kv-length", type=int, help="default: same as the query length")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if min(args.batch, args.heads, args.iterations, args.rounds, *args.length) <= 0:
        parser.error("sizes and iteration counts must be positive")
    if any(m % BLOCK_M for m in args.length) or (args.kv_length is not None and args.kv_length <= 0):
        parser.error("Q length must be a multiple of 256 and KV length must be positive")
    stages = [args.stage] if args.stage else list(STAGES)
    if args.run_dir is None:
        for stage in stages:
            compile_stage(stage, args.dump_dir / STAGES[stage])
    if args.compile_only:
        return
    if (
        not torch.version.hip
        or not torch.cuda.is_available()
        or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ):
        parser.error("device execution requires gfx950. Use --compile-only for cross-compilation.")
    print(torch.cuda.get_device_properties(0).name, torch.__version__)
    directory = args.run_dir or args.dump_dir
    modules = {STAGES[i]: flyc.load_module(directory / STAGES[i] / "fmha.o") for i in stages}
    for length in args.length:
        run(args, modules, length, args.kv_length or length)


if __name__ == "__main__":
    main()
