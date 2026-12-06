Reference only: compile-level parity with the hinted kernels on gfx950, no gfx950 device run yet, not production kernels.

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region form of kernels under `kernels/`

Each file is a copy of a kernel under `kernels/` with its main loop written as a `mode="manual"` region
instead of with scheduler hints. The origin lines of the original are kept. The helpers are imported from
`kernels/` unchanged; `loaders.py` holds the few that differ. Each helper of `loaders.py` asks the mode of the code
it is called in: with `FLYDSL_REGION_MODE=auto` it is the helper under `kernels/`, and the code object is the one
those helpers give.

| File | What it is |
| --- | --- |
| `fp8_gemm_8wave_region.py` | `kernels/gemm/fp8_gemm_8wave.py`, the K pipeline as one manual region |
| `fp8_gemm_8wave_region.py.regions.lock` | the region lock of the K pipeline, checked on every compile: the lines of `small512`, one digest line per part for the other cases; `FLYDSL_REGION_LOCK=update` rewrites it |
| `preshuffle_gemm_region.py` | `kernels/gemm/preshuffle_gemm.py`; on gfx950 with fp8 input and `use_async_copy=True` each stage of the K loop is a manual region in the order of a schedule table, the other paths keep the hints |
| `preshuffle_gemm_region.py.regions.lock` | its region lock, one section per stage: the lines of `fp8_m33`, one digest line per part for `bench256` |
| `conv3d_implicit_fp8_region.py` | `kernels/conv/conv3d_implicit_fp8.py`, the K pipeline as one manual region; the A loader writes M0 before its im2col address, a B load computes the next B load's offset between its two steps |
| `conv3d_implicit_fp8_region.py.regions.lock` | its region lock: the lines of `c128`, one digest line per part for `c96` |
| `loaders.py` | loaders that differ from the helpers under `kernels/` |
| `cases.py` | the configurations compiled, with host arguments for a compile without a device |
| `compile_all.py` | compiles every case and counts its code object; `--check` compares with `numbers.json` |
| `numbers.json` | per architecture and case: the upper bounds of instructions, waits and `s_nop` lines, and the exact number of other instructions and of VGPRs |

The counts are those of the whole code object; the `s_nop` lines include the alignment padding after `s_endpgm`.

These files are not run by `scripts/run_tests.sh`. From the repository root:

```bash
python3 examples/experimental/region_kernels/compile_all.py --arch gfx950 --check
```
