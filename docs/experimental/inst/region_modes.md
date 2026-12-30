---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Manual AMDGPU scheduling and offline checks

The [FMHA optimization guide](https://github.com/ROCm/FlyDSL/blob/main/examples/experimental/inst/fmha-progressive.md)
compares three schedules for the same gfx950 HD128 pipeline and reports MI355X timings.
Use the [comparison script](../../../examples/experimental/inst/fmha-progressive.py)
to run the kernels on the same inputs.

The [baseline](../../../examples/experimental/inst/01-fmha_baseline.py) and the
[hot loop](../../../examples/experimental/inst/02-fmha_hot_loop.py) share the same FlyDSL
control flow. In the hot loop, start with [PV preparation](../../../examples/experimental/inst/02-fmha_hot_loop.py#L144),
then follow [the matrix products and prefetches](../../../examples/experimental/inst/02-fmha_hot_loop.py#L239).
Compare `scf.while` and `rocdl.fly.region.begin` in the initial MLIR of these two kernels.
The [expert kernel](../../../examples/experimental/inst/03-fmha_expert.py)
places physical registers and builds its control flow in a single `scf.execute_region`.
The order of its MLIR blocks gives the preferred assembly layout. Inspect
`expert/requests.json` in the output directory to follow the explicit instructions.

```sh
out=$(mktemp -d)
FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$out/ir" \
    python3 examples/experimental/inst/fmha-progressive.py --compile-only --dump-dir "$out"
```

All supported architectures share `ScheduleMode` and `ScheduleRegion` from the top-level
`inst` package. Pass the scheduling policy with the required `mode` keyword.
`Auto` leaves scheduling to LLVM. `Group` orders instruction classes. `Manual`
selects machine implementations for explicit calls and requests source order within each
straight-line segment. The same keyword accepts `"auto"`, `"group"` and `"manual"`.

For example, keep the baseline kernel outside a region and use `Manual` for the hot loop.

```python
from flydsl.expr.rocdl.experimental.inst import ScheduleMode, ScheduleRegion, cdna4

with ScheduleRegion(mode=ScheduleMode.Manual) as region:
    a = cdna4.BUFFER_LOAD_DWORDX4(src_a, offset, dtype=fx.Vector[fx.BFloat16, 8])
    b = cdna4.BUFFER_LOAD_DWORDX4(src_b, offset, dtype=fx.Vector[fx.BFloat16, 8])
    acc = cdna4.V_MFMA_F32_16X16X32_BF16(a, b, acc)
```

Build LLVM and the FlyDSL bindings together with the extensions in
[llvm-build-info.json](../../../thirdparty/llvm-build-info.json). The region patches provide
manual scheduling and offline checks. Only explicit `inst` calls create instruction trace requests.
Ordinary arithmetic, `fx.copy`, `fx.gemm` and direct ROCDL operations keep their usual lowering.
A region with only these operations produces no manual region report.
Regions cannot nest. Passing `force=True` to an individual instruction selects its machine
implementation under the current schedule. In `Manual`, even calls that pass `force=False`
inherit the region's machine selection.

Supplying a keyword supported only by the machine form also selects that form for the
current call, even with `force=False`. For example, `cdna3.V_FMA_F32(a, b, c, clamp=1)`
selects the machine FMA. Passing `clamp=0` also requests machine selection. Omitting
`clamp` leaves selection to the call and region settings. On `cdna3.V_DOT4_I32_I8`,
both implementations support `clamp`, so passing it leaves selection unchanged.

Legacy operand names are resolved first. In `BUFFER_LOAD_DWORD(rsrc=buf, offset=i)`,
`offset` supplies the per-lane byte address. In `BUFFER_LOAD_DWORD(buf, i, offset=4)`,
the second positional argument supplies that address and `offset=4` selects the
machine form with an encoded byte offset.

Use `op.signature()` for the shared arguments and `op.signature(force=True)` for
the full signature. Inspect `op.forms` for the available machine instructions and
their register constraints. In MLIR, the `opcode` attribute of `rocdl.fly.mir.se`
identifies the selected form. The binding identifiers in `op.mir_intrinsic` and
`region.requests` remain stable across the change to generic LLVM intrinsics.

`Manual` records requests automatically. Read `region.requests` after the block. `Auto` and
`Group` leave the list empty. When a `Manual` region consists of one multi-block
`scf.execute_region`, the scheduler requests the MLIR block order and keeps the MIR
scheduling markers. Use the instruction trace and final assembly to check this layout.
There are no Fly region markers to replay in this case. Ordinary DSL branches and
loops leave block placement to LLVM.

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
MLIR, the output of ROCDL conversion and the final MLIR. Keep the full dump for replay.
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
- A `removed` report identifies a missing instruction tracked by LLVM. Ordinary reads may
  already have merged before LLVM sees them.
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
  explicit bindings before selection. Compare `region.requests` with the final ISA.
- A matching listing does not establish data correctness or performance. Validate results on
  the device and measure runtime independently.
