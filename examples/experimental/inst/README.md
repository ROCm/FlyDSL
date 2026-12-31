<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Manual scheduling examples

Build FlyDSL with the region extensions and put the matching Python package on the import path.

| Example | Target | What to inspect |
| --- | --- | --- |
| [Written order](01-written_order.py) | gfx950 | An ordinary baseline and two manual schedules with two or three loads before the first MFMA |
| [GEMM hot loop](02-gemm_hot_loop.py) | gfx942 or gfx950 | Two regions with 128 MFMAs each. The last pair of stages skips eight prefetches. |
| [Disable insertion](03-disable_insert.py) | gfx942 or gfx950 | Place `s_nop` or `s_waitcnt` explicitly before MFMA. Compile only. |

Examples 01 and 02 compile with CPU tensors and check numerical results when a compatible GPU is visible.
The [offline checker](../../../docs/experimental/inst/region_modes.md) reads one kernel dump at a time.

```sh
dump=$(mktemp -d)
FLYDSL_GPU_ARCH=gfx950 FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$dump" \
    python3 examples/experimental/inst/01-written_order.py
python3 tools/region_check.py "$dump/manual_a1_late" --listing
python3 tools/region_check.py "$dump/manual_a1_early" --listing
```

The `auto_baseline` directory has no manual markers. Inspect its final assembly directly.

## Disable automatic padding or waits

Example 03 compiles two CDNA kernels with LLVM debug padding enabled.

- `manual_nop` disables automatic `s_nop` padding. The explicit `fx.rocdl.s_nop(1)`
  stays between the two loads. LLVM still inserts `s_waitcnt vmcnt(0)` before MFMA.
- `manual_wait` disables automatic `s_waitcnt`. The explicit
  `fx.rocdl.s_waitcnt(vmcnt=0)` waits for both buffer loads before MFMA uses their results.

Both stores stay outside the regions so LLVM can insert the required MFMA delay.

```sh
dump=$(mktemp -d)
FLYDSL_GPU_ARCH=gfx950 FLYDSL_RUNTIME_ENABLE_CACHE=0 FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$dump" \
    python3 examples/experimental/inst/03-disable_insert.py
sed -nE '/^(manual_nop|manual_wait).*:$/p; /buffer_load_dwordx2/,/v_mfma_/p' "$dump/launch"/*_final_isa.s
```
