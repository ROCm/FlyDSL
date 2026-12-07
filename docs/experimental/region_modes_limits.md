---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: known limits (experimental)

What a user of region modes can meet and has no cure for, by what you are doing. The scenarios are:
**T** tune a hot loop in a manual region; **M** migrate a kernel off scheduler hints
([`region_modes.md`](region_modes.md#migrating-a-kernel-off-scheduler-hints)). The reference is
[`region_modes.md`](region_modes.md); its own list is [Limits](region_modes.md#limits). Which FlyDSL feature works,
warns or is refused in manual-mode code: [`region_modes_features.md`](region_modes_features.md).

## Targets and evidence

| Limit | Scenarios |
| --- | --- |
| Device-verified on gfx942 only. gfx950 is compile only: the code is checked, no output was. gfx1250 is partial (below) | T M |
| On gfx1250 a manual region with a branch on a per-lane value is refused (`order: moved out of the region`, for an `s_wait_xcnt`); a wave-uniform branch works | T M |
| On gfx1250 the written order costs registers: the VGPR count rises against a build with scheduler hints | T M |

## The code around a region

| Limit | Scenarios |
| --- | --- |
| A region fixes only its own instructions. The auto code around it can come out differently (two stores that are merged without the region stay two, an address computed behind the region instead of in front): compare the build with and without the region and read each moved line | T M |
| A loop with a second exit cannot be inside a region | T M |
| A kernel written entirely in manual mode (the kernel's mode, not a region) is refused on kernels with fused loads or a divergent branch: use regions | M |
| The content and place of arithmetic stay the compiler's in manual code: the vectorizer can merge two steps and emit both at the later one, and the order column of the report does not see it | T M |
| In manual code the compiler does not hoist invariants, keep constants across the loop, merge arithmetic shared by arms, fuse LDS accesses or reorder for waits | T M |
| A runtime loop inside an auto or manual region is not unrolled, and `fx.range(..., unroll=4)` is accepted and changes nothing there. Without a region LLVM unrolls it (19 loads for a `for` in the kernel measured, 1 in the region). An auto region prints LLVM's remark that the loop was not unrolled; manual code gives a `RegionWarning` that `unroll=4` has no effect there. To unroll, write `range_constexpr` | T M |
| Two LDS reads that auto code gets as one `ds_read2_b64` (LLVM's load and store optimizer merges them) stay two in manual code | M |
| Not detected: a target intrinsic that a pass moves to another block and loses track of | T M |

## Registers and placement

| Limit | Scenarios |
| --- | --- |
| A compiler-added wait for one given load cannot be switched off | T |
| The addresses `fx.copy` computes inside itself cannot be placed | T |

## Manual code

| Limit | Scenarios |
| --- | --- |
| Library code inside a region (`fx.coop.BlockReduce`) fails with `removed:`: write the wide access yourself, or end the region | M |
| No scheduling hint in manual code (`sched_barrier(0)` is accepted and has no effect); a shared helper that has hints needs `drop_hints_in_manual` | M |
| `fx.rocdl.s_barrier()` is deleted for a one-wave work-group, except in manual code | M |

## Loads into LDS

| Limit | Scenarios |
| --- | --- |
| The load into LDS that has no scope is an `fx.copy` or rocdl load whose LDS address is made from an integer: a later read that has a scope of its own, as LLVM gives each LDS variable of a kernel that has two or more, is not waited for. In a manual region of such a kernel it is a `RegionWarning` (`a load into LDS written in a manual region has no alias scope`); its fix: `give the load a scope: make its LDS address an offset of its variable (fx.add_offset on the variable's pointer, not inttoptr)` | T M |
| A copy atom state carried through a runtime loop (`a = a.set_value(...)` in `for k in range(n)`) does not compile: it is a `DSLCompileError` | T |

## Messages that name LLVM

The text of a refusal that LLVM itself writes is relayed as it is, with the cure appended where the report knows
one.

## Not covered here

The limits of register placement itself are in
[`register_allocation.md`](register_allocation.md#limitations).
