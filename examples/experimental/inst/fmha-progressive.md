<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Optimizing FMHA on gfx950 in three stages

All three kernels compute `S = Q @ K.T / sqrt(128)` and `P = softmax(S)`.
They write `P @ V` and the row-wise log-sum-exp (LSE) of S. Q and K use BF16.
Each kernel packs P into FP8 for the second matrix product with FP8 V.

All three stages use the same tiling and double-buffered pipeline. Each
512-thread workgroup processes 256 query rows and streams 64 rows of K and V
per iteration through 160 KiB of local data share (LDS). Waves 0–3 prefetch K
and waves 4–7 prefetch V. The source interleaves K loads after QK instructions
5, 6, 9 and 10 and V loads after 5 and 7 (zero-based). LLVM can reorder
instructions in the baseline.

## What changes at each stage

1. **[DSL baseline](01-fmha_baseline.py).** Use `fx.gemm` for both matrix products
   and `fx.copy` for data transfers. LLVM schedules instructions and allocates
   registers. Start with [`pipeline`](01-fmha_baseline.py#L188) to see how the
   two buffers alternate.
2. **[Scheduled hot loop](02-fmha_hot_loop.py).** Use `ScheduleRegion(mode=ScheduleMode.Manual)`
   to order FP8 packing, matrix instructions, prefetches and waits. Keep branches,
   loops and rescaling in FlyDSL. Compare [the baseline `step`](01-fmha_baseline.py#L237)
   with [the scheduled `step`](02-fmha_hot_loop.py#L239) to see how each pair of
   QK matrix instructions waits for its LDS inputs.
3. **[Expert kernel](03-fmha_expert.py).** Schedule the entire kernel and assign
   physical registers in [`Registers`](03-fmha_expert.py#L883).
   [`Blocks`](03-fmha_expert.py#L840) creates 39 MLIR blocks in the preferred
   assembly order. Follow [`pipeline`](03-fmha_expert.py#L482) to see how the
   two loop exits lead to the same output code.

## MI355X reference performance

Times are in **µs per launch** for non-causal attention with batch size 1,
32 heads, head dimension 128 and equal query and KV lengths. The speedup
compares the default, synchronized stage 3 with the baseline.

| Sequence length | 01 · Baseline | 02 · Hot loop | 03 · Synchronized | 03 · AITER order† | Original AITER† | 03 speedup over 01 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 22.17 | 20.99 | 20.78 | 19.79 | 19.91 | 1.067× |
| 2048 | 48.83 | 47.50 | 46.27 | 45.29 | 45.46 | 1.055× |
| 4096 | 170.72 | 165.67 | 160.81 | 157.13 | 157.28 | 1.062× |

† **Diagnostic timings only.** Both the FlyDSL `--reference-order` build of
stage 3 and the [original AITER code object](https://github.com/ROCm/aiter/blob/a29547a2f8a986c90b9173fcf13769f6b3cf0502/hsa/gfx950/fmha_v4_fwd/fwd_hd128_bf16fp8.co)
produced intermittent output differences in separate stress tests.

The FlyDSL build with AITER's instruction order came within 0.7% of AITER's
latency at all three lengths. At length 4096, synchronization added 3.68 µs
to stage 3, enough to explain the 3.53 µs gap between the default and AITER.

We launched all five binaries with `hipModuleLaunchKernel` on one AMD Instinct
MI355X using the same buffers and HIP stream. Each of two runs rotated the
launch order over 40 rounds. Each timing is the median of 80 round averages,
with 40 launches per kernel per round.

## Why stage 3 keeps synchronization by default

All three stages [wait for V reads](03-fmha_expert.py#L599) and
[synchronize the waves](03-fmha_expert.py#L542) before reusing an LDS slot.
A wait only covers the issuing wave. Without the barrier, waves 4–7 can
overwrite tile `n` with tile `n + 2` while another wave is still reading it.
The `--reference-order` build omits three `s_waitcnt` and five `s_barrier`
instructions across the unrolled kernel. It keeps the same register assignment
and prefetch order.

All five binaries matched the baseline output and LSE elementwise in 400
checks per length before timing. In separate stress tests, the output
occasionally changed while the LSE stayed identical.

- **FlyDSL in AITER order** differed from the baseline once in 200 launches
  at length 4096 with 32 heads.
- **Original AITER** returned nonzero values in 15 of 400 interleaved launches
  with 320 heads, 256 query rows and 4096 KV rows. Zero Q and K give uniform
  weights, and V alternated between +1 and −1 every 128 rows, so the expected
  output was exactly zero. All differences were in waves 4–7, columns 96–127.

These observations are consistent with early V reuse. The counts depend on
execution conditions and do not establish a general failure rate.

## How closely does stage 3 match AITER?

The [launcher](03-fmha_expert.py#L993) keeps the same pointer and integer
interface as stages 1 and 2. It supplies AITER's 656-byte device argument
layout so the kernel can use the original scalar loads.

**Instruction matching.** With `--reference-order`, FlyDSL reproduces the
encodings of all 2,644 explicit instructions, the basic block layout and
all 2,663 control-flow edges in AITER. The remaining differences in the
kernel body come from LLVM's hazard checks, which insert 96 `s_nop`
instructions (384 bytes) and shift 21 branch displacements. Matching the
kernel byte for byte would require verifying each dependency against the
gfx950 hardware rules and refining those checks.

**Why extra NOPs can have little cost.** The three lengths above skip the
80 NOPs in [tail masking](03-fmha_expert.py#L613). Four sites recur in the
loop and 12 are outside it. In a separate
MI355X test, we moved three `s_nop 1` instructions from between
[comparisons and selects](03-fmha_expert.py#L160) to immediately before the
comparisons. The main loop and code size stayed identical. At length 2048,
the median increase was 0.10 µs per launch across 120 paired rounds.
The effect depends on instruction placement. A static NOP count alone cannot
predict latency.

## Run the example

On a gfx950 system with FlyDSL and ROCm PyTorch installed, run the
[comparison script](fmha-progressive.py) from the repository root to check the
output and LSE, then benchmark the three FlyDSL stages. The script skips
both diagnostic columns.

```sh
python3 examples/experimental/inst/fmha-progressive.py --length 1024 2048 4096 --rounds 40 --iterations 40
```

To inspect the AITER schedule, run `python3 03-fmha_expert.py --reference-order`
from the example directory. This only exports `fmha.hsaco` and `requests.json`.
We used a separate HIP benchmark to load the code object directly for the
five-way comparison.
