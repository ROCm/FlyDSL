---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# AMDGPU scheduling and offline checks

Choose a mode for each block of a kernel. Regions cannot nest.

| Mode | Scheduling |
| --- | --- |
| `auto` (default) | Leave the block to the compiler without markers or scheduling barriers. |
| `group` | Use group barriers for instruction wrappers. Other operations of the same class can take a group's slot. |
| `manual` | Request written order within each basic block using the LLVM region extension. |

To migrate existing code, use `mode="group"` for the former default and `mode="manual"` for
`force=True` in GPU kernels. The `force` argument and statement barrier fallback have been removed.
Manual mode requires matching LLVM and FlyDSL bindings built with the
[region extensions](../../../thirdparty/llvm-build-info.json). Explicit wave priority settings
still apply in all modes.
`priority` and `max_priority` are keyword-only arguments.

```python
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, cdna4

with ScheduleRegion(name="hot", mode="manual"):
    a = cdna4.BUFFER_LOAD_DWORDX4(src_a, offset, dtype=fx.Vector[fx.BFloat16, 8])
    b = cdna4.BUFFER_LOAD_DWORDX4(src_b, offset, dtype=fx.Vector[fx.BFloat16, 8])
    acc = cdna4.V_MFMA_F32_16X16X32_BF16(a, b, acc)
```

## Group mode

- Register spills can introduce scratch memory instructions that occupy scheduling group slots.
- Explicit VALU instructions are constrained only in straight-line segments that also contain
  an ordered instruction. Their order relative to each other is unspecified.
- Buffer resources and `soffset` must be wave-uniform.

## Compare modes without editing a kernel

Set `FLYDSL_REGION_MODE` before compiling. Each trace reads it once at the start.
A matching name wins over `*`, which wins over the source mode. Only explicit regions
are affected. Compiled callables keep their original code.

```sh
FLYDSL_REGION_MODE='*=auto' python3 examples/experimental/inst/02-gemm_hot_loop.py
FLYDSL_REGION_MODE='*=auto,hot=manual' python3 examples/experimental/inst/02-gemm_hot_loop.py
```

Names start with a letter or underscore and may also contain digits and hyphens.
Names are case-sensitive. Unmatched names in `FLYDSL_REGION_MODE` are ignored.
A name selects every occurrence. The offline report labels repeated manual regions
`hot`, `hot.2`, etc. Unnamed regions still have numeric IDs. Use `group` only with
compatible instruction wrappers, including when selecting it through an override.

## Compile and check separately

Normal JIT compilation and cache hits perform no order checks and create no region reports.
**A successful compilation provides no evidence that the requested order survived.** To check a
kernel, capture a fresh IR dump and run the tool explicitly. No GPU is required for the example below.

```sh
dump=$(mktemp -d)
FLYDSL_GPU_ARCH=gfx950 FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$dump" \
    python3 examples/experimental/inst/02-gemm_hot_loop.py
python3 tools/region_check.py "$dump/gemm_kernel_0" --output-dir "$dump/reports"
python3 tools/region_report.py "$dump/reports" --listing
```

Use the kernel subdirectory that contains `00_origin.mlir`. Each run should have its own dump
directory. A later compile with the same kernel name can overwrite files there. A cached callable
cannot reconstruct the intermediate MLIR stages. Start a fresh process with dumping enabled.

[region_check.py](../../../tools/region_check.py) needs a matching FlyDSL build. It reads the original
MLIR, the stages on either side of the conversion to ROCDL and the module handed to LLVM.
It counts pointer accesses and buffer reads that could otherwise disappear before LLVM sees them.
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

The report shows the numeric ID alongside the optional name, e.g. `region #1 "hot"`.
Use the ID from the current dump with `--auto-region`. IDs follow the order of manual regions
in each kernel. A helper called twice receives a different ID for each invocation. Changing
the mode of an earlier region can also change later IDs.

```sh
python3 tools/region_check.py "$dump/gemm_kernel_0" \
    --auto-isa "$dump/first-region-auto.s" --auto-region 1
```

This also emits a comparison assembly from a copy of the final MLIR with region 1's markers
removed. Repeat `--auto-region` for several IDs or omit it to remove all pairs. IDs apply to
each kernel in the dump. This comparison isolates backend scheduling and retains the original
MLIR optimizations. For an end-to-end baseline, recompile with `FLYDSL_REGION_MODE='*=auto'`.
The [written order example](../../../examples/experimental/inst/01-written_order.py)
compares auto, group and two manual variants.

## Read the report

- Each row represents one straight-line part of a region. LLVM chooses basic block layout.
  Source locations and the part identifier distinguish branches and loop bodies.
- The tool reports missing regions, merged accesses, instruction moves, duplicates and reordering.
  The `order` column covers instruction-level operations. Check the overall status as well.
  The MLIR access count can fail even when LLVM reports a valid order.
- `waits` and `nops` show explicit and compiler-added instructions separately. With `--listing`,
  a tilde marks compiler padding. Register copies and relocated arithmetic are also listed.
- Occupancy is an estimate for the kernel. Its LDS count covers static allocations only.
  The per-part VGPR and AGPR columns measure register usage in that part.
- A load into LDS without alias scope can miss a required wait when several LDS allocations
  are present. The tool reports these cases. Derive the address from its LDS pointer.
  Kernel authors remain responsible for synchronization and numerical correctness.

## Limits

- The backend requests order for memory operations, MMA, waits, nops and barriers. Arithmetic
  can be rewritten, folded or combined before scheduling. One `fx.copy` or `fx.gemm` spanning
  several atoms expands to several operations. Slice to a single atom to control its placement.
- Use structured branches and single-exit loops. Manual loops are fenced against unrolling.
  Use `fx.range_constexpr` for trace-time repetition. Keep scheduler hints outside the region.
- The CDNA examples target gfx942 and gfx950. On gfx1250 the tests cover WMMA, explicit waits
  and lane-dependent branches. Transposing reads, asynchronous LDS transfers and cluster loads
  have incomplete removal and movement diagnostics on that target.
- A matching listing does not establish data correctness or performance. Validate results on
  the device and measure runtime independently.
