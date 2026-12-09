<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: examples

A region is a `with fx.region(name, mode=...)` block in a kernel that says whether the author decides the order
of the emitted instructions. In a `mode="auto"` region the compiler orders, and the stretch is only named in the
region report. In a `mode="manual"` region the written order is the emitted order; the compiler still allocates
registers and adds the waits and nops. After code generation the compiler checks that it kept the order of each
manual region and lists the region in the region report; a compile that did not keep it is a
`flydsl.RegionError` that names the instruction.

Region modes are experimental: they need a FlyDSL build with the LLVM extensions that
[`docs/experimental/region_modes.md`](../../../docs/experimental/region_modes.md) lists, they run on gfx942
and compile for gfx950; `01-written_order.py` also has a WMMA, wave32 form that runs on gfx1250 (the other
three are written for MFMA and wave64). That document is the reference for everything below.

| File | Shows | What you see when you run it |
| --- | --- | --- |
| `00-starter.py` | start here: the smallest whole kernel, loads, MFMAs and stores, the MFMA written as `fx.gemm` in a manual region; a `fx.range_constexpr` loop; the region report printed | the row of the region says `manual`, order `ok`, and the waits are the compiler's; the listing is the written order, two loads and an MFMA per K step |
| `01-written_order.py` | direct `fx.copy` and `fx.gemm` calls in a manual region, plus an `"auto"` build | moving an independent load across an MFMA changes the manual listing; both written schedules compute the same tile |
| `02-gemm_hot_loop.py` | the hot loop of `examples/04-preshuffle_gemm.py` as a schedule table: manual regions, placed fragments, the report | the instructions of the loop body are the steps of the table, the memory accesses and the A and B operands of the MFMAs on their placed registers, and every wait is the compiler's; the last two stages, behind the loop, are a second manual region, `tail`, checked against the same table |
| `03-hints_to_manual.py` | a loop with scheduler hints (`fx.rocdl.sched_*`) migrated to a manual region; the two forms compared at compile level | one line per form: both have the same loads and MFMAs, the manual loop body is in the order of the table, and it is longer than the hinted one: the loop-invariant arithmetic stays in the loop, and the compiler adds two copies |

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
(`-k gfx950` above selects the second) and, for the example that has a form for it, gfx1250.
`scripts/run_tests.sh` runs the scripts on a gfx942 device, and `01-written_order.py` also on gfx1250. Set
`FLYDSL_GPU_ARCH` to a target other than the visible device's only on a machine with no visible device: with a
device the script launches what it compiled.

## What each part of the API is shown in

| Part | Example |
| --- | --- |
| `mode="auto"` | 01 (compile hint), 03 |
| `mode="manual"` | 00, 01, 02, 03 |
| `reg.register_place` | 02 |
| scheduler hints migrated to a manual region | 03 |
| the region report | 00 (the whole text report), 01 (order and listing), 02 (rows and listing), 03 (counts and copies) |
| `fx.range_constexpr`, `fx.const_expr` (Python that runs while the kernel is traced) | 00 (`fx.range_constexpr`), 01 (`fx.const_expr`), 02 |
