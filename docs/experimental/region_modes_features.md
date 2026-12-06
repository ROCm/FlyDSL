---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: which FlyDSL feature works at which level (experimental)

You have a kernel that uses a FlyDSL feature, and you want to know what happens when that code sits in a region of
each level. The table has one row per feature and one column per level. Every cell was compiled; none ran on a
device. The cells were compiled for gfx942, and seven groups (LDS, loads into LDS, copy atoms, MFMA, scheduling
hints, waits written by the author, the one-wave barrier) were compiled again for gfx950 with the same result.

Levels, left to right: no region at all; `mode="auto"`; `mode="manual"` (the level `compiler="assist"`);
`mode="manual", compiler="check"`; `mode="manual", compiler="none"`. What each level promises:
[`region_modes.md`](region_modes.md). The other limits: [`region_modes_limits.md`](region_modes_limits.md).

The words in a cell:

| Word | Meaning |
| --- | --- |
| works | It compiles and the code is what it is outside a region. Instructions may differ in order, and a few `s_nop`, `s_mov` or `s_waitcnt` may appear or go at the edges of a region. A written order is not a difference. |
| differs | It compiles, and the code has one difference an author needs to know; see the note. |
| no effect | It is accepted and does nothing: the code is the same with and without it. |
| warns | It compiles with a `RegionWarning`. |
| RegionError | The compile reaches machine code and the region check fails. |
| error | A trace-time error (`ValueError`, `TypeError`, `DSLCompileError` or `NotImplementedError`). |
| n/a | The feature has no meaning without a region. |

## The table

| Group | Feature | No region | auto | manual | check | none |
| --- | --- | --- | --- | --- | --- | --- |
| memory | pointer load and store `A[i]`, integer address arithmetic | works | works | works | RegionError [1] | error [2] |
| memory | `fx.copy`, one atom (`BufferCopy32b`) | works | works | works | RegionError [1] | error [2] |
| memory | `fx.copy`, several atoms | works | works | warns [3] | RegionError [1][3] | error [2] |
| memory | tiled copy from `make_tiled_copy_tv`, no `pred=` | works | works | works | RegionError [1] | error [2] |
| memory | tiled copy with `pred=` | works | differs [4] | differs [4] | RegionError [5] | error [2] |
| memory | `make_layout`, `make_view`, slice made inside the region (no load) | works | works | works | works | error [2] |
| memory | `atomic_add` | works | works | works | RegionError [1] | error [2] |
| memory | LDS reads and writes through `SharedAllocator` | works | works | differs [6] | RegionError [1] | error [2] |
| memory | load into LDS (`fx.copy` with `BufferCopyLDS32b`), LDS address from `fx.add_offset` | works | works | works | works | error [2] |
| memory | load into LDS, LDS address an integer | works | works | warns [7] | warns [7] | error [2] |
| memory | `fx.rocdl.write_m0` with `fx.copy(..., m0=)` | error [8] | error [8] | works | warns [9] | error [2] |
| memory | `mir` reading a buffer resource made without `num_records_bytes` | works | works | warns [10] | warns [10] | error [11][33] |
| arithmetic | `maxnumf`, `exp2` with fast math, `select`, `.to()`, `shuffle_xor` | works | works | works | RegionError [1] | error [2] |
| arithmetic | lane ops: `readfirstlane`, `ballot`, `ds_bpermute` | works | works | works | RegionError [1] | error [2] |
| arithmetic | `fx.gemm`, one MFMA (16x16x4 f32) | works | works | works | RegionError [1] | error [2] |
| arithmetic | `fx.gemm`, several atoms | works | works | warns [3] | RegionError [1] | error [2] |
| control flow | `range_constexpr`, `const_expr` (unrolled while tracing) | works | works | works | works | works |
| control flow | runtime `for` inside the region | works | differs [12] | differs [12] | error [13] | error [2] |
| control flow | region written inside the body of a runtime `for` | works | differs [12] | differs [12] | works | works |
| control flow | runtime `while` | works | differs [12] | differs [12] | error [13] | error [2] |
| control flow | `fx.range(..., unroll=4)` | works | no effect [14] | warns [14] | error [13] | error [2] |
| control flow | runtime `if` on a lane value | works | works | works | error [13] | error [2][33] |
| control flow | `return` inside a runtime `if` | error [15] | error [15] | error [15] | error [15] | error [15] |
| control flow | `return` that is decided while tracing | works | works | works | error [34] | works |
| control flow | plain Python helper function | works | works | works | works | works |
| control flow | calling another `@flyc.kernel` from a kernel | no effect [16] | no effect [16] | no effect [16] | no effect [16] | no effect [16] |
| synchronization | `fx.barrier` | works | works | works | RegionError [17] | error [2] |
| synchronization | `memory_fence` | works | works | works | RegionError [17] | error [2][33] |
| synchronization | `s_waitcnt`, `wait(load=)`, `s_nop`, `s_barrier` written by the author (128 threads) | works | works | works | works | error [2] |
| synchronization | `s_barrier` in a work-group of one wave | works | works | differs [18] | differs [18] | error [2] |
| synchronization | `s_setprio` | works | works | works | warns [9] | error [2] |
| scheduling | `sched_group_barrier`, `sched_barrier` with a mask, `sched_mfma` | works | works | error [19] | error [19] | error [19] |
| scheduling | `sched_barrier(0)` | works | works | no effect [35] | works | error [2] |
| scheduling | a hint inside a helper, the call wrapped in `fx.region.drop_hints_in_manual()` | works | works | works | works | works |
| scheduling | inline asm (`v_cvt_off_f32_i4`) | works | works | works | error [20] | error [2] |
| registers | `reg.register_value(..., start_idx=)` | works | works | works | works | error [2] |
| registers | `fx.rocdl.mir(..., out=reg.rocdl.VGPR32[n])` | works | works | works | differs [21] | error [11] |
| registers | `fx.rocdl.mir` without `out=` | works | works | works | RegionError [1] | error [11] |
| registers | `reg.cap(name, vgprs=)` | error [22] | works [23] | works [23] | works [23] | error [11][33] |
| compile hints | `waves_per_eu` | works | works [24] | works [24] | works [24] | works [24] |
| compile hints | `llvm_options` | works | works [25] | works [25] | works [25] | works [25] |
| debugging | `fx.printf` | works | works | RegionError [26] | RegionError [5] | error [2] |
| region argument | `lock=True` | n/a | error [27] | works [28] | works [28] | error [27] |
| region argument | `hoist=True` | n/a | error [29] | works | error [29] | error [29] |
| region argument | `hazards="error"` | n/a | error [30] | error [30] | works | error [30] |
| nesting | a region written inside a manual region (the column is the inner level) | works | error [31] | works | works | error [32] |
| nesting | a region written inside an auto region (the column is the inner level) | works | works | works | works | error [32] |

## Notes

1. RegionError `unassigned`: a `compiler="check"` region wants a register for every instruction that defines one.
   Compute the value in front of the region, give the instruction `out=reg.rocdl.VGPR32[n]`, or use the manual
   level.
2. DSLCompileError: a `compiler="none"` region holds machine instructions (`fx.rocdl.mir`), labels, `r.bind` and
   `r.read` only, and the message lists the statement it refuses; a wait written with `fx.rocdl.s_waitcnt` is one.
   Write the statement as `fx.rocdl.mir`, or move it in front of or behind the region.
3. A `fx.copy` or `fx.gemm` that expands into several atom calls warns in a manual region; the code is the code of
   auto. Write one `fx.copy` per atom on `src[None, i]` and `dst[None, i]`, and one `fx.gemm` on a rank-1 slice such
   as `d[None, m, n]`. In a check region the same text is a line of the RegionError.
4. With `pred=` the address arithmetic moves from the VALU (`v_mad_u64_u32`, `v_lshl_add_u64`) to the SALU
   (`s_mul_i32`, `s_add_u32`). The result is the same.
5. RegionError: a check region is straight-line code in one block. `pred=` and `fx.printf` expand into branches (the
   `printf` into many parts). End the region in front of them, or use the manual level.
6. In a manual region two LDS writes and two LDS reads stay four instructions (`ds_write_b32`, `ds_read_b32`); without
   a region and in auto code the compiler fuses them (`ds_write2st64_b32`, `ds_read2st64_b32`). To get the wide
   instruction, write it with `fx.rocdl.mir`.
7. RegionWarning: a load into LDS written in a manual region has no alias scope. Take the LDS address as an offset
   of the variable's pointer (`fx.add_offset`), not through `inttoptr`; the compiler then adds the wait a later read
   needs.
8. ValueError: `fx.rocdl.write_m0` is accepted only in manual code: in a region whose mode is `"manual"` (a check
   region too), and in a kernel with the compile hint `region_mode="manual"` outside its regions. An auto region,
   and a kernel without that hint outside its regions, refuse it. Move the call into manual code, or call `fx.copy`
   without `m0=`.
9. RegionWarning: a check region needs a wait or nop that is not written. Write the wait or nop the report names, or
   write `hazards="fix"`.
10. RegionWarning: a buffer resource that a machine instruction of a manual region reads has no bound. Make the
    resource with `num_records_bytes=<bytes>`.
11. TypeError: in a `compiler="none"` region an instruction is its name and its operands, with no `type=`; the
    written registers are operands too. Drop `type=`.
12. Without a region LLVM unrolls a runtime loop (in the kernel measured: 19 loads for a `for`, 18 for a `while`).
    In an auto or manual region the loop stays as written (1 load).
13. ValueError: a `compiler="check"` region is straight-line code without a dynamic loop or branch. End the region
    in front of the loop or the branch, or use the manual level.
14. `unroll=4` and `unroll=1` give the same code in auto, manual, a kernel that is manual as a whole, and under the
    override `FLYDSL_REGION_MODE=*=auto` (2 loads each; without a region 9 and 3). Auto prints LLVM's remark that the
    loop was not unrolled. Manual code gives a `RegionWarning` that `unroll=4` has no effect there (`unroll=1` asks
    for no unrolling and is not warned about). To unroll, use `range_constexpr`.
15. NotImplementedError: `return` inside an `if` whose condition is a runtime value is not supported. It is the same
    outside a region.
16. The kernel that is called compiles to an empty kernel (`s_endpgm` only), its stores are gone, and nothing is
    printed. It is the same outside a region. To reuse code, write a plain Python function.
17. RegionError `added`: the check region does not accept a wait that the compiler added. Write the `s_waitcnt`
    yourself, or put the barrier or fence outside the region.
18. In a work-group of one wave (block 64) the `s_barrier` is deleted without a region and in auto code; manual, check
    and a kernel that is manual as a whole keep it as written.
19. ValueError: a scheduling hint is written in manual code, where the written order is final. Drop it and write the
    instructions in the order you want; for a helper shared with auto code, wrap its call in
    `fx.region.drop_hints_in_manual()`.
20. ValueError: a check region holds no inline asm, because the compiler does not read its text. Write each
    instruction as `fx.rocdl.mir(...)`.
21. A check region emits `v_add_u32_e64` as written; the other levels select `v_add_u32_e32`.
22. ValueError: the kernel has no region of that name. `reg.cap` is for a named region, so it also fails in a kernel
    that is manual as a whole.
23. The cap is checked: a cap below a placed register is a RegionError `plan`; a cap that fits compiles and the code
    does not change.
24. Accepted; the register budget in the region report changes with it. In the kernel measured the code was the same
    with and without it, so its effect on generated code is not shown here.
25. Accepted. Whether the option (`enable-post-misched=false` in the kernel measured) changes the code is not shown
    here.
26. RegionError `moved`: the code that `fx.printf` calls was written in the region and a pass moved it out. Move the
    `fx.printf` outside the manual region.
27. ValueError. On an auto region: lock a `mode="manual"` region. On a `compiler="none"` region: its code is
    emitted as written, so there is nothing a lock could keep.
28. Without a lock file the build writes `<source>.regions.lock` and prints that it wrote it; with a file that lacks
    the region it adds a section.
29. ValueError: `hoist=True` goes only with `mode="manual"` at the level `compiler="assist"`. Drop it. In a manual
    region it changes the code.
30. ValueError: `hazards=` goes only with `mode="manual", compiler="check"`. Drop it.
31. ValueError: an auto region inside a manual region is not supported. Write the outer region auto, and the part
    that is ordered by hand as a manual region.
32. ValueError: a `compiler="none"` region inside a manual or an auto region is not supported. End the outer region,
    then open the none region behind it.
33. The error comes from other statements of the test kernel (loads, stores or `type=`), not from the feature. Whether
    the feature alone is accepted in a none region was not tried.
34. In a check region a `mir` whose result nothing uses fails with a DSLCompileError, and here nothing after a
    `return` decided while tracing is traced, so nothing uses it. The `return` is not what is refused. A none region
    compiles the same code.

35. `sched_barrier(0)` is accepted in manual code and does nothing there: with and without it the final code is the
    same, although the LLVM IR holds the call (the starter example of `examples/experimental/region_modes/`, both
    builds compiled). In no-region and auto code it is a scheduling boundary.

**K, a kernel that is manual as a whole** (`region_mode="manual"` and no region) behaves as the manual column, except:
the kernel arguments are read with two `s_load_dwordx2` where the other levels use one `s_load_dwordx4`; a runtime
`if` is a RegionError (`order: moved out of the region`; write the operations that use a value inside the `if`);
`fx.printf` is a RegionError (`order: duplicated`); `reg.cap` is error [22]; an auto region inside it is a
ValueError; and none of the warnings of notes 3, 7 and 10 appears.

**E, the override `FLYDSL_REGION_MODE=*=auto`** compiles every manual region as auto, and every cell that compiles in
the auto column gives code identical to it. The cells that are errors in the manual column (hints [19], an auto region
inside a manual one [31]) compile under the override; `fx.rocdl.write_m0` in manual code writes nothing there, and
each load writes M0 itself; and the warnings and differences of notes 6 and 18 do not appear.

## Not shown here

- Whether `llvm_options` changes code at any level, and the effect of `waves_per_eu` and `reg.cap` on code: the
  kernel measured is too small.
- `unroll_full`, `keep=True` and the other region keywords, and a copy atom state carried through a runtime loop.
- Whether arithmetic inside a region is merged into vector instructions as it is outside one.
- A check region under the override `FLYDSL_REGION_MODE=*=auto`.
- The rows of the table not listed in the gfx950 groups above were compiled for gfx942 only.
- In the none column most cells show that the statement is refused. They do not show how to write the feature with
  `fx.rocdl.mir`.
