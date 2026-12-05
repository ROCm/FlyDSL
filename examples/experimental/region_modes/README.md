<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: examples

A region is a `with fx.region(name, ...)` block in a kernel that says how much of the emitted code the author
decides: nothing (`mode="auto"`: the stretch is only named in the report), the order of the instructions
(`mode="manual"`), also their registers and encodings (`compiler="check"`), or every instruction on registers
(`compiler="none"`). After code generation the compiler checks that it kept what each region declares and lists
it in the region report; a compile that did not keep it is a `flydsl.RegionError` that names the instruction.

Region modes are experimental: they need a FlyDSL build with the LLVM extensions that
[`docs/experimental/region_modes.md`](../../../docs/experimental/region_modes.md) lists, they run on gfx942
and compile for gfx950, and that document is the reference for everything below.

| File | Shows | What you see when you run it |
| --- | --- | --- |
| `00-starter.py` | start here: the smallest whole kernel, loads, MFMAs and stores, with the MFMA written as `fx.gemm` and as `fx.rocdl.mir`; a `fx.range_constexpr` loop and a `fx.const_expr` flag in it; the region report printed | the row of the region says `manual`, order `ok`, and the waits are the compiler's; the listing is the written order, two loads and an MFMA per K step, and it is the same for `fx.gemm` and for `fx.rocdl.mir` |
| `01-written_order.py` | `mode="manual"` against `mode="auto"`, with and without scheduler hints; the row and the listing of the report | the listing of the region is the schedule table, row by row; two rows swapped in the table are swapped in the listing; in `"auto"` code a line says whether the compiler's order happens to be the table's |
| `02-check_and_hazards.py` | `compiler="check"`, `fx.rocdl.mir` with `out=` and `type=`, `hazards="warn"`, `"error"`, `"fix"` | one missing wait as a `flydsl.RegionWarning`, as a `flydsl.RegionError` with the call to write, and added by the compiler; the report says who wrote each wait and nop, the author or the compiler |
| `03-register_plan.py` | values pinned to registers and a cap in a manual region; the register plan of the report | every pin `honoured`, and the pinned registers are the destinations in the listing; a pin at or above the cap is a `flydsl.RegionError` that names the register |
| `04-lock.py` and its `.regions.lock` | `lock=True`, `lock="literal"`, the lock file, `FLYDSL_REGION_LOCK=update` | two rows of the table swapped: a `flydsl.RegionError` that names the two instructions; buffers moved to other scalar registers: the `lock=True` region still matches, the `lock="literal"` one is refused; a nop written between the two regions: what the compiler adds in region "store" changes (its `~ s_nop` line), the instructions are the locked ones, so a `flydsl.RegionWarning` names the change and the kernel is compiled |
| `05-none_inside_code.py` | a `compiler="none"` region inside compiled code: `r.bind`, `r.read`, `preserves=`; `raw_regions` of the report | the two written instructions between the compiler's load and store, and what the compiler put at the edge of the region; the save and restore of EXEC that `preserves=("exec",)` leaves out; a value per lane bound to an `s` register refused |
| `06-none_kernel.py` | a whole kernel as one `compiler="none"` region: `r.label`, branches, a loop, the compile hint `launch_ids`; `raw` of the report | every instruction of the kernel is a line of the source; without its wait the code is one word shorter and the report has one finding; without the work-group id in `launch_ids` the kernel is refused at the instruction that reads it |
| `07-lift_and_edit.py` | `tools/asm2raw.py`, `tools/asm2region.py` | a compiled kernel lifted back into source, `instruction identity: same`; one edited line changes that instruction alone; a stretch lifted into a `compiler="check"` region compiles with `manual check ok` |
| `08-gemm_hot_loop.py` and its `.regions.lock` | the hot loop of `examples/04-preshuffle_gemm.py` as a schedule table: manual regions, placed fragments, `lock=True`, the report | the instructions of the loop body are the steps of the table on their placed registers, every wait is the compiler's, and the region is compared with its lock; the last two stages, behind the loop, are a second manual region, `tail`, checked against the same table |
| `09-hints_to_manual.py` | a loop with scheduler hints migrated to a manual region, then `hoist=True` and `reg.anchor`; the forms compared at compile level | one line per form: the manual loop body is longer than the hinted one: the loop-invariant arithmetic stays in the loop, and the compiler adds two copies; with `hoist=True` it leaves again and the report lists it under `hoisted`; an anchor written in the loop costs instructions in every iteration, written in front of the loop it costs none |
| `10-lds_dma_m0.py` | four loads per wave from global memory into LDS (`fx.rocdl.BufferCopyLDS32b()`, which takes its LDS address from M0) in a manual region, in two forms: `fx.copy` writes M0 itself, or `fx.rocdl.write_m0(dst)` writes it right after the load before and `fx.copy(..., m0=)` reads it | for each load: the instruction that writes M0, what stands between it and the load, and the load; for the whole kernel 4 `s_nop` in 59 instructions when the copy writes M0, 0 in 55 when the kernel writes it (gfx942 and gfx950); on a device the output of both forms equals the input |

## Running them

From the repository root, with FlyDSL importable as for the other examples:

```bash
python3 examples/experimental/region_modes/00-starter.py
python3 -m pytest tests/unit/test_region_examples.py -k gfx950
```

Each script first compiles its kernels without launching them, prints the lines to look at and asserts what it
shows: a claim that does not hold ends the script with an `AssertionError`. The target is the one FlyDSL
resolves, `FLYDSL_GPU_ARCH` when it is set, else the device. Where no device is visible the script ends after
that part with `No device: compiled only.`: everything it shows was checked, and no kernel ran. With a device
it then runs the kernels, compares their output with a reference computed in torch, and ends with
`Result correct: True`. `tests/unit/test_region_examples.py` runs the compile part for gfx942 and gfx950
(`-k gfx950` above selects the second), and `scripts/run_tests.sh` runs the scripts on a gfx942 device. Set
`FLYDSL_GPU_ARCH` to a target other than the visible device's only on a machine with no visible device: with a
device the script launches what it compiled.

- Example 07 needs `llvm-mc`, `llc` and `llvm-objdump` of the LLVM install built with the extensions (found
  through `MLIR_PATH`, else `REF_LLVM`); without them it prints one line that says so and lifts nothing.
- Examples 05 and 06 print instructions from the compiler's assembly dump (`FLYDSL_DEBUG_DUMP_ASM`), which is
  not available when `FLYDSL_COMPILE_LLVM_DIR` is set.
- Example 08 runs within 0.3 % of the time of example 04 (median of the round ratios over 5 rounds on gfx942,
  `.claude/skills/region-modes/scripts/ab.py`), with its order locked.

## What each part of the API is shown in

| Part | Example |
| --- | --- |
| `mode="auto"` | 01 |
| `mode="manual"`, `compiler="assist"` (the level when none is written) | 00, 01, 03, 04, 08, 09 |
| `compiler="check"` | 02; 07 (the region `asm2region.py` writes) |
| `compiler="none"` | 05 (inside compiled code), 06 (the whole kernel), 07 (the kernel `asm2raw.py` writes) |
| `hazards=` | 02 (`"warn"`, `"error"`, `"fix"`) |
| `lock=` | 04 (`True`, `"literal"`), 08 (`True`) |
| `hoist=` | 09 |
| the register plan | 03 (pins, `reg.cap`); 01, 04, 08 (`reg.register_place`); 02 (`out=`) |
| `reg.anchor` (not a placement) | 09 |
| `fx.rocdl.mir` | 00 (an MFMA in an assist region), 02, 05, 06 |
| the region report | 00 (the whole text report), 01 (row, listing), 02 (findings, who added a wait), 03 (plan), 05 (`raw_regions`), 06 (`raw`), 08, 09 (`hoisted`, copies) |
| `fx.range_constexpr`, `fx.const_expr` (Python that runs while the kernel is traced) | 00 |
| `r.bind`, `r.read`, `preserves=` | 05; `r.label` in 06 |
| `tools/asm2raw.py`, `tools/asm2region.py` | 07 |

`tools/asm2kernel.py` has no example. It lifts a whole kernel from its code object into a FlyDSL kernel of
`compiler="check"` regions written on values, and the document calls it experimental: a whole kernel comes
back one to one at the level of registers with `tools/asm2raw.py`, and a hot loop as a `compiler="check"` region
with `tools/asm2region.py`, the supported tool; both are in example 07.
