---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Manual AMDGPU scheduling and offline checks

Use an ordinary kernel for compiler scheduling. To request a particular issue order for a hot loop,
wrap its body in the existing `ScheduleRegion(force=True)` context. Keep the context out of the
baseline kernel.

```python
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion, cdna4

with ScheduleRegion(force=True):
    a = cdna4.BUFFER_LOAD_DWORDX4(src_a, offset, dtype=fx.Vector[fx.BFloat16, 8])
    b = cdna4.BUFFER_LOAD_DWORDX4(src_b, offset, dtype=fx.Vector[fx.BFloat16, 8])
    acc = cdna4.V_MFMA_F32_16X16X32_BF16(a, b, acc)
```

The two LLVM extensions in [llvm-build-info.json](../../../thirdparty/llvm-build-info.json) enable this
path. Build LLVM and the FlyDSL bindings together. On builds without the extensions the existing
statement-barrier implementation of `force=True` remains available. It cannot produce region reports.
`ScheduleRegion()` still requests instruction-class grouping. Neither form supports nesting.

## Control automatic waits and padding

Use `force=True` in a GPU kernel with the LLVM region extension to restrict
compiler-inserted instructions. The default
(`disable_insert=None`) leaves automatic insertion enabled.

```python
with ScheduleRegion(force=True, disable_insert="s_nop"):
    ...

# gfx1250
with ScheduleRegion(force=True, disable_insert=("s_wait_alu", "s_nop")):
    ...

with ScheduleRegion(force=True, disable_insert="all"):
    ...
```

Use a mnemonic, a tuple or list of mnemonics, or `"all"` alone. The supported
instructions are `s_nop`, `v_nop`, `s_delay_alu`, `s_wait_alu` (also spelled
`s_waitcnt_depctr`), `s_waitcnt` and its counter variants, and the target's
`s_wait_*` counter waits. Selecting a load, store or DS wait also covers any
combined wait containing it. For example, `s_wait_dscnt` also matches
`s_wait_loadcnt_dscnt` and `s_wait_storecnt_dscnt`.

LLVM rejects a selector unavailable on the target and lists valid names.
On gfx942 and gfx950, use `s_waitcnt` for VM and LGKM fields. On gfx1250,
select individual waits such as `s_wait_loadcnt` and `s_wait_dscnt`.
`"all"` selects the supported waits and padding on each target.

On gfx1250, if you disable `s_wait_kmcnt` or use `"all"`, wait for scalar
loads before using kernel arguments, including pointers used only in a branch.
For example, this copy also waits for its vector load.

```python
with ScheduleRegion(force=True, disable_insert="all"):
    fx.rocdl.s_wait_kmcnt(0)
    x = A[tid]
    fx.rocdl.s_wait_loadcnt(0)
    C[tid] = x
```

**An omitted data wait can silently corrupt results.** A missing wait on
an address can also cause an invalid memory access. Check the final ISA
and verify dependencies on every path before launching.

- Selected optional padding is skipped silently. Written instructions stay.
- For ordinary register dependencies handled by LLVM's wait-counter pass,
  selected automatic waits are suppressed with a compile-time warning.
  Eligible waits include VM and LGKM fields on CDNA, load, DS, combined
  load/DS and KM waits on gfx1250, and some `s_wait_alu` fields in expert
  scheduling mode. Both in-process and external LLVM builds report these
  warnings. A cache hit skips code generation and does not repeat the
  warning.
- Other restricted insertions still fail compilation. These include hardware
  workarounds, ordered memory operations, synchronization (including waits
  lowered from `wait_asyncmark`) and unclassified insertions. Store, combined
  store/DS, async and tensor counter waits stay on this strict path. The
  compiler attributes pending waits to the region that requested them.
  A use of an atomic result stays strict even when an unrelated ordinary
  load sharing the same counter can be suppressed. An atomic without a
  result can keep the entire counter strict until it drains, including
  unrelated loads. Waits needed by register spills and reloads also stay
  strict, including moves to a VGPR lane. If a spill requires a disabled
  wait, reduce register pressure or allow that wait.

Disabling `s_waitcnt` on CDNA, `s_wait_kmcnt` on gfx1250, or `"all"` also
restricts sinking and rematerialization of scalar loads across the kernel.
This keeps argument loads ahead of the written wait and can increase SGPR
pressure.

Only insertions inside the selected region are checked. An outstanding operation
can still require a wait after the region.
Rebuild LLVM and the FlyDSL bindings with the updated `fly-region-check.patch`
before using this option. Older backends can silently ignore the flags.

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
The [written order example](../../../examples/experimental/inst/01-written_order.py)
builds that baseline and two manual variants.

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
