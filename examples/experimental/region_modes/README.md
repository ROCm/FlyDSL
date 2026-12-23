<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes

Start with [01](01-written_order.py) to see how a manual region controls instruction order.
See the [region modes guide](../../../docs/experimental/region_modes.md) for build instructions and limitations.

| Example | What to compare |
| --- | --- |
| [01. Written order](01-written_order.py) | Move the A1 load across the first MFMA. Compare the two manual orders (2 or 3 loads before the first MFMA) with one auto baseline. |
| [02. GEMM hot loop](02-gemm_hot_loop.py) | Compare `hot` and `tail`. Both issue 128 MFMAs. The last stage skips prefetching, so the global load count drops from 16 to 8. |

## Run

From the repository root with FlyDSL on the Python path, choose the example for your GPU.

```bash
# gfx950 (CDNA4 BF16 MFMA)
python3 examples/experimental/region_modes/01-written_order.py

# gfx942 or gfx950 (MFMA)
python3 examples/experimental/region_modes/02-gemm_hot_loop.py
```

Each example checks the compiled instructions. With a GPU it also checks the result against PyTorch.
With no GPU visible, set `FLYDSL_GPU_ARCH` to compile for a specific target.

To check instruction order and register placement in 02 for gfx950 without launching a kernel, run

```bash
python3 -m pytest tests/unit/test_region.py -k gfx950_gemm_hot_loop
```
