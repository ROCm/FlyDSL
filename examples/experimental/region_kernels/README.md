Reference only, not production kernels: compile-level checks on gfx950 (and gfx942 where a file compiles for it), no gfx950 device run yet.

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region form of kernels under `kernels/`

Each file is a copy of a kernel under `kernels/` with part of it written as a region. In the GEMM, conv3d and
flash-attention files the main loop is a `mode="manual"` region instead of scheduler hints;
`pa_decode_tile_qk_region.py` and `moe_gemm2_lift_region.py` keep a stretch of the kernel's own listing, one call
per instruction, as a `compiler="check"` region. The origin lines of the original are kept. The helpers are
imported from `kernels/` unchanged; `loaders.py` holds the few that differ. Each helper of `loaders.py` asks the mode of the code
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
| `pa_decode_tile_qk_region.py` | `kernels/attention/pa_decode_tile.py`; for BF16 KV with head_dim 192, v_head_dim 128 and block size 64 the Q·Kᵀ chain of the KV loop (47 MFMA) is one `compiler="check"` region in the compiler's order and registers, on gfx942 and gfx950; other configurations keep the loop |
| `pa_decode_tile_qk_region.py.regions.lock` | its region lock: the lines of `bf16_v128`, one section per architecture |
| `moe_gemm2_lift_region.py` | `kernels/moe/moe_gemm_2stage/gemm2.py` (MoE stage 2) with the epilogue math of one fragment kept as a `compiler="check"` region, one call per instruction of the original's listing in its registers, two pairs of independent instructions in another order; fp8 in, bf16 out with `accumulate=True`; gfx942 and gfx950 |
| `moe_gemm2_lift_region.py.regions.lock` | its region lock: the lines of `t8`, on gfx942 and gfx950 |
| `flash_attn_generic_region.py` | `kernels/attention/flash_attn_generic.py`, the body of the KV loop as one manual region (the N32 tile without DMA; gfx942 and gfx950); on gfx942 K packs 0 and 1 are read with one written `ds_read2_b64`, the softmax issues every exp before its sum, the K loads come before the K stores |
| `flash_attn_generic_region.py.regions.lock` | its region lock: the lines of `s256`, one section per architecture |
| `loaders.py` | loaders that differ from the helpers under `kernels/` |
| `cases.py` | the configurations compiled, with host arguments for a compile without a device |
| `compile_all.py` | compiles every case and counts its code object; `--check` compares with `numbers.json` |
| `numbers.json` | per architecture and case: the upper bounds of instructions, waits and `s_nop` lines, and the exact number of other instructions and of VGPRs |

The counts are those of the whole code object; the `s_nop` lines include the alignment padding after `s_endpgm`.

These files are not run by `scripts/run_tests.sh`. From the repository root:

```bash
python3 examples/experimental/region_kernels/compile_all.py --arch gfx950 --check
python3 examples/experimental/region_kernels/compile_all.py --arch gfx942 --check
```
