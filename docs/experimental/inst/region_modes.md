---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Manual AMDGPU scheduling and offline checks

The [progressive FMHA driver](../../../examples/experimental/inst/fmha-progressive.py)
compares three schedules for the same gfx950 HD128 pipeline. Start with the
[baseline](../../../examples/experimental/inst/01-fmha_baseline.py) and then inspect the
[hot loop](../../../examples/experimental/inst/02-fmha_hot_loop.py). Compare `scf.while`
and `rocdl.fly.region.begin` in their initial MLIR.
The [expert kernel](../../../examples/experimental/inst/03-fmha_expert.py)
places physical registers and calls `set_block_order`. Look for `llvm.amdgcn.sched.mir`
in its IR and inspect `expert/requests.json` in the output directory.

```sh
out=$(mktemp -d)
FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$out/ir" \
    python3 examples/experimental/inst/fmha-progressive.py --compile-only --dump-dir "$out"
```

Use an ordinary kernel for compiler scheduling. To request a particular issue order for a hot loop,
wrap its body in the existing `ScheduleRegion(force=True)` context. Keep the context out of the
baseline kernel. A single call with `force=True` selects its machine form without requesting a schedule
for its neighbors. Inside a forced region even calls that forward the default `force=False` inherit
the region's machine selection.

```python
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, cdna4

with ScheduleRegion(force=True):
    a = cdna4.BUFFER_LOAD_DWORDX4(src_a, offset, dtype=fx.Vector[fx.BFloat16, 8])
    b = cdna4.BUFFER_LOAD_DWORDX4(src_b, offset, dtype=fx.Vector[fx.BFloat16, 8])
    acc = cdna4.V_MFMA_F32_16X16X32_BF16(a, b, acc)
```

Build LLVM and the FlyDSL bindings together with the extensions in
[llvm-build-info.json](../../../thirdparty/llvm-build-info.json). The region patches provide
manual scheduling and offline checks. Only explicit `inst` calls create instruction trace requests.
Ordinary arithmetic, `fx.copy`, `fx.gemm` and direct ROCDL operations keep their usual lowering.
Forced GPU regions still mark memory accesses, matrix operations and synchronization for the
offline checker, even without explicit instruction calls.
`ScheduleRegion()` requests instruction-class grouping. Neither form supports nesting.

Calling `set_block_order` selects MIR scheduling for the entire region. To inspect these
kernels, use `with ScheduleRegion(force=True, trace=True) as region` and read
`region.requests` after the block. They have no Fly region markers to replay.

## Compile and check separately

Normal JIT compilation and cache hits perform no order checks and create no region reports.
**A successful compilation provides no evidence that the requested order survived.** To check a
kernel, capture a fresh IR dump and run the tool explicitly. No GPU is required for the example below.

```sh
dump=$(mktemp -d)
FLYDSL_GPU_ARCH=gfx950 FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$dump" \
    python3 examples/experimental/inst/91-gemm_hot_loop.py
python3 tools/region_check.py "$dump/gemm_kernel_0" --output-dir "$dump/reports"
python3 tools/region_report.py "$dump/reports" --listing
```

Use the kernel subdirectory that contains `00_origin.mlir`. Each run should have its own dump
directory. A later compile with the same kernel name can overwrite files there. A cached callable
cannot reconstruct the intermediate MLIR stages. Start a fresh process with dumping enabled.

[region_check.py](../../../tools/region_check.py) needs a matching FlyDSL build. It reads the original
MLIR, the stages around ROCDL conversion and the final MLIR. Keep the full dump for replay.
It replays serialization with a private output directory and compares the resulting assembly with
the saved `*_final_isa.s`. A mismatch fails the check. The replay uses the local toolchain and
the saved module target. External LLVM codegen dumps without final assembly are unsupported.
Compiler options that are external to the saved IR may also cause a mismatch.

[region_report.py](../../../tools/region_report.py) needs only the Python standard library. It reads
a directory of `*.regions.json` files or individual JSON files, including the raw files written
by LLVM. A raw LLVM report can only describe the operations that reached LLVM. Use
`region_check.py` for the additional MLIR checks. Both commands return 0 on success, 1 on
failure or unreadable input, and 2 for command-line usage errors.

## Compare scheduling choices

The tool identifies a region by kernel symbol, numeric ID and source location. A helper called
twice in one kernel receives a different ID for each invocation. IDs follow tracing order and
may change after editing the kernel.

```sh
python3 tools/region_check.py "$dump/gemm_kernel_0" \
    --auto-isa "$dump/first-region-auto.s" --auto-region 1
```

This also emits a comparison assembly from a copy of the final MLIR with region 1's markers
removed. Repeat `--auto-region` for several IDs or omit it to remove all pairs. IDs apply to
each kernel in the dump. This comparison isolates backend scheduling and retains the original
MLIR optimizations. For an end-to-end baseline, compile the source without a scheduling context.
The [written order example](../../../examples/experimental/inst/90-written_order.py)
builds that baseline and two manual variants.

## Read the report

- Each row represents one straight-line part of a region. LLVM chooses basic block layout.
  Source locations and the part identifier distinguish branches and loop bodies.
- The checker also compares memory access counts across compilation stages. In mixed regions,
  LLVM or MLIR can merge equivalent ordinary reads. Inspect the source of each removal report.
- `waits` and `nops` show explicit and compiler-added instructions separately. With `--listing`,
  a tilde marks compiler padding. Register copies and relocated arithmetic are also listed.
- Occupancy is an estimate for the kernel. Its LDS count covers static allocations only.
  The per-part VGPR and AGPR columns measure register usage in that part.
- A load into LDS without alias scope can miss a required wait when several LDS allocations
  are present. The tool reports these cases. Derive the address from its LDS pointer.
  Kernel authors remain responsible for synchronization and numerical correctness.

## Limits

- Use explicit `inst` calls for operations whose relative order matters. In a mixed region,
  scheduling constraints can also affect ordinary DSL operations. If the checker reports
  a removed load, compare the listing with the explicit calls. LLVM can merge equivalent
  ordinary reads such as `A[tid * 4]` and `A[tid << 2]` while retaining both requested instructions.
- Use structured branches and single-exit loops. Manual loops are fenced against unrolling.
  Use `fx.range_constexpr` for trace-time repetition. Keep scheduler hints outside the region.
- The CDNA examples target gfx942 and gfx950. On gfx1250 the tests cover WMMA, explicit waits
  and lane-dependent branches. Transposing reads, asynchronous LDS transfers and cluster loads
  have incomplete removal and movement diagnostics on that target.
- The offline checker compares selected machine instructions. It cannot detect every change to
  explicit bindings before selection. Use `trace=True` to compare requests against the final ISA.
- A matching listing does not establish data correctness or performance. Validate results on
  the device and measure runtime independently.
