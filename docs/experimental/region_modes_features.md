---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: FlyDSL features in manual-mode code (experimental)

You have a kernel that uses a FlyDSL feature, and you want to know what happens when that code sits in a region.
The table has one row per feature and one column per kind of code. Every cell was compiled; none ran on a device.
The cells were compiled for gfx942, and seven groups (LDS, loads into LDS, copy atoms, MFMA, scheduling hints,
waits written by the author, the one-wave barrier) were compiled again for gfx950 with the same result.

Columns, left to right: no region at all; a `mode="auto"` region; a `mode="manual"` region. What each mode
promises: [`region_modes.md`](region_modes.md#modes). The other limits:
[Limits](region_modes.md#limits).

The words in a cell:

| Word | Meaning |
| --- | --- |
| works | It compiles and the code is what it is outside a region. Instructions may differ in order, and a few `s_nop`, `s_mov` or `s_waitcnt` may appear or go at the edges of a region. A written order is not a difference. |
| differs | It compiles, and the code has one difference an author needs to know; see the note. |
| no effect | It is accepted and does nothing: the code is the same with and without it. |
| warns | It compiles with a `RegionWarning`. |
| RegionError | The compile reaches machine code and the region check fails. |
| error | A trace-time error (`ValueError`, `TypeError`, `DSLCompileError` or `NotImplementedError`). |

## The table

| Group | Feature | No region | auto | manual |
| --- | --- | --- | --- | --- |
| memory | pointer load and store `A[i]`, integer address arithmetic | works | works | works |
| memory | `fx.copy`, one atom (`BufferCopy32b`) | works | works | works |
| memory | `fx.copy`, several atoms | works | works | differs [1] |
| memory | tiled copy from `make_tiled_copy_tv`, no `pred=` | works | works | works |
| memory | tiled copy with `pred=` | works | differs [2] | differs [2] |
| memory | `make_layout`, `make_view`, slice made inside the region (no load) | works | works | works |
| memory | `atomic_add` | works | works | works |
| memory | LDS reads and writes through `SharedAllocator` | works | works | differs [3] |
| memory | load into LDS (`fx.copy` with `BufferCopyLDS32b`), LDS address from `fx.add_offset` | works | works | works |
| memory | load into LDS, LDS address an integer | works | works | warns [4] |
| memory | load into LDS with its M0 written by `fx.rocdl.write_m0` (`fx.copy(..., m0=)`) | error | error | works [16] |
| machine instructions | `fx.rocdl.mir` | error | error | works |
| arithmetic | `maxnumf`, `exp2` with fast math, `select`, `.to()`, `shuffle_xor` | works | works | works |
| arithmetic | lane ops: `readfirstlane`, `ballot`, `ds_bpermute` | works | works | works |
| arithmetic | `fx.gemm`, one MFMA (16x16x4 f32) | works | works | works |
| arithmetic | `fx.gemm`, several atoms | works | works | differs [1] |
| control flow | `range_constexpr`, `const_expr` (unrolled while tracing) | works | works | works |
| control flow | runtime `for` inside the region | works | differs [5] | differs [5] |
| control flow | region written inside the body of a runtime `for` | works | differs [5] | differs [5] |
| control flow | runtime `while` | works | differs [5] | differs [5] |
| control flow | `fx.range(..., unroll=4)` | works | no effect [6] | warns [6] |
| control flow | runtime `if` on a lane value | works | works | works |
| control flow | `return` inside a runtime `if` | error [7] | error [7] | error [7] |
| control flow | `return` that is decided while tracing | works | works | works |
| control flow | plain Python helper function | works | works | works |
| control flow | calling another `@flyc.kernel` from a kernel | no effect [8] | no effect [8] | no effect [8] |
| synchronization | `fx.barrier` | works | works | works |
| synchronization | `memory_fence` | works | works | works |
| synchronization | `s_waitcnt`, `s_nop`, `s_barrier` written by the author (128 threads) | works | works | works |
| synchronization | `s_barrier` in a work-group of one wave | works | works | differs [9] |
| synchronization | `s_setprio` | works | works | works |
| scheduling | `sched_group_barrier`, `sched_barrier` with a mask, `sched_mfma` | works | works | error [10] |
| scheduling | `sched_barrier(0)` | works | works | no effect [11] |
| scheduling | a hint inside a helper, the call wrapped in `fx.region.drop_hints_in_manual()` | works | works | works |
| scheduling | inline asm (`v_cvt_off_f32_i4`) | works | works | works |
| registers | `reg.register_value(..., start_idx=)` | works | works | works |
| compile hints | `waves_per_eu` | works | works [12] | works [12] |
| compile hints | `llvm_options` | works | works [13] | works [13] |
| debugging | `fx.printf` | works | works | RegionError [14] |
| nesting | a region written inside a manual region (the column is the inner mode) | works | error [15] | works |
| nesting | a region written inside an auto region (the column is the inner mode) | works | works | works |

## Notes

1. A `fx.copy` or `fx.gemm` that expands into several atom calls is emitted in a manual region in the order the
   expansion takes, which the region does not place; the code is the code of auto. Write one `fx.copy` per atom
   on `src[None, i]` and `dst[None, i]`, and one `fx.gemm` on a rank-1 slice such as `d[None, m, n]`.
2. With `pred=` the address arithmetic moves from the VALU (`v_mad_u64_u32`, `v_lshl_add_u64`) to the SALU
   (`s_mul_i32`, `s_add_u32`). The result is the same.
3. In a manual region two LDS writes and two LDS reads stay four instructions (`ds_write_b32`, `ds_read_b32`); without
   a region and in auto code the compiler fuses them (`ds_write2st64_b32`, `ds_read2st64_b32`). To have the wide
   access in manual code, write it with `fx.rocdl.mir` ([`region_modes.md`](region_modes.md#limits)).
4. RegionWarning: a load into LDS written in a manual region has no alias scope. Take the LDS address as an offset
   of the variable's pointer (`fx.add_offset`), not through `inttoptr`; the compiler then adds the wait a later read
   needs.
5. Without a region LLVM unrolls a runtime loop (in the kernel measured: 19 loads for a `for`, 18 for a `while`).
   In an auto or manual region the loop stays as written (1 load).
6. `unroll=4` and `unroll=1` give the same code in auto, manual, a kernel that is manual as a whole, and under the
   override `FLYDSL_REGION_MODE=*=auto` (2 loads each; without a region 9 and 3). Auto prints LLVM's remark that the
   loop was not unrolled. Manual code gives a `RegionWarning` that `unroll=4` has no effect there (`unroll=1` asks
   for no unrolling and is not warned about). To unroll, use `range_constexpr`.
7. NotImplementedError: `return` inside an `if` whose condition is a runtime value is not supported. It is the same
   outside a region.
8. The kernel that is called compiles to an empty kernel (`s_endpgm` only), its stores are gone, and nothing is
   printed. It is the same outside a region. To reuse code, write a plain Python function.
9. In a work-group of one wave (block 64) the `s_barrier` is deleted without a region and in auto code; a manual
   region and a kernel that is manual as a whole keep it as written.
10. ValueError: a scheduling hint is written in manual code, where the written order is final. Drop it and write the
    instructions in the order you want; for a helper shared with auto code, wrap its call in
    `fx.region.drop_hints_in_manual()`.
11. `sched_barrier(0)` is accepted in manual code and does nothing there: with and without it the final code is the
    same, although the LLVM IR holds the call (measured on a kernel with one manual region, both
    builds compiled). In no-region and auto code it is a scheduling boundary.
12. Accepted. In the kernel measured the code was the same with and without it, so its effect on generated code is
    not shown here.
13. Accepted. Whether the option (`enable-post-misched=false` in the kernel measured) changes the code is not shown
    here.
14. RegionError: the code that `fx.printf` calls was written in the region and a pass moved it out. Move the
    `fx.printf` outside the manual region.
15. ValueError: an auto region inside a manual region is not supported. Write the outer region auto, and the part
    that is ordered by hand as a manual region.
16. The load reads M0 as `write_m0` wrote it, and the warning of note 4 does not appear: the report says in one
    line that the wait for a later LDS read of the load is the kernel's to write.

**A kernel that is manual as a whole** (`region_mode="manual"` and no region) behaves as the manual column, except:
the kernel arguments are read with two `s_load_dwordx2` where the other code uses one `s_load_dwordx4`; a runtime
`if` is a RegionError (`order: moved out of the region`; write the operations that use a value inside the `if`);
`fx.printf` is a RegionError (`order: duplicated`); an auto region inside it is a ValueError; and the
warning of note 4 does not appear.

**The override `FLYDSL_REGION_MODE=*=auto`** compiles every manual region as auto, and every cell that compiles in
the auto column gives code identical to it. The cells that are errors in the manual column (hints [10], an auto
region inside a manual one [15]) compile under the override, and the differences of notes 3 and 9 do not appear.
Under the override `fx.rocdl.mir` still emits its instruction, and `fx.rocdl.write_m0` writes nothing: the
load writes M0 itself.

## Not shown here

- Whether `llvm_options` changes code in any column, and the effect of `waves_per_eu` on code: the kernel measured
  is too small.
- `unroll_full`, and a copy atom state carried through a runtime loop.
- Whether arithmetic inside a region is merged into vector instructions as it is outside one.
- The rows of the table not listed in the gfx950 groups above were compiled for gfx942 only.
