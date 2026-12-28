<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Manual scheduling examples

Build FlyDSL with the region extensions and put the matching Python package on the import path.

| Example | Target | What to inspect |
| --- | --- | --- |
| [Written order](01-written_order.py) | gfx950 | The same instructions in auto, group and manual modes, then an earlier A1 load in manual mode |
| [GEMM hot loop](02-gemm_hot_loop.py) | gfx942 or gfx950 | Two regions with 128 MFMAs each. The last pair of stages skips eight prefetches. |

The examples compile with CPU tensors and check numerical results when a compatible GPU is visible.
The [offline checker](../../../docs/experimental/inst/region_modes.md) reads one kernel dump at a time.

```sh
dump=$(mktemp -d)
FLYDSL_GPU_ARCH=gfx950 FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR="$dump" \
    python3 examples/experimental/inst/01-written_order.py
python3 tools/region_check.py "$dump/manual_a1_late" --listing
python3 tools/region_check.py "$dump/manual_a1_early" --listing
```

Inspect the final assembly of `auto_baseline` and `group_a1_late` directly. Only manual kernels emit region markers.
