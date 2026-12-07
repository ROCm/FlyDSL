---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: known limits (experimental)

What a user of region modes can meet and has no cure for yet, by what you are doing. The scenarios are:
**T** tune a hot loop in a manual region; **M** migrate a kernel off scheduler hints, fences or inline asm;
**K** lift assembly into a `compiler="check"` region with `tools/asm2region.py`
([`region_modes_one_to_one.md`](region_modes_one_to_one.md)); **L** lift a stretch of a kernel's own listing in
place and edit it ([`region_modes_lift_in_place.md`](region_modes_lift_in_place.md)). The reference is
[`region_modes.md`](region_modes.md); a limit that holds only for a piece marked experimental there is marked
here as well.

Words used here: a *check region* is `fx.region(..., mode="manual", compiler="check")`, a *none region* is one
with `compiler="none"`, an *assist region* is a manual region with `compiler="assist"` (the default level of a
manual region); a *listing* is the text of compiled instructions; a *fragment* is the part of it that
`asm2region.py` lifts; a *live-in* is a register a fragment reads before it writes it.

## Targets and evidence

| Limit | Scenarios |
| --- | --- |
| Device-verified on gfx942 only. gfx950 is compile only: the code is checked, no output was. gfx1250 is partial (below) | T M K L |
| On gfx1250 a manual region with a branch on a per-lane value is refused (`order: moved out ... s_wait_xcnt`); a wave-uniform branch works | T M |
| On gfx1250 every padding instruction the compiler adds (`s_delay_alu`, `s_clause`, `s_set_vgpr_msb`, `v_nop`) is a line of the `hazards=` finding of a check region, and no call writes it | K L |
| On gfx1250 the waits an author can write are incomplete: `s_waitcnt` raises, and there is no call for `s_wait_alu` or `s_delay_alu` | T K |
| On gfx1250 the written order costs registers: the VGPR count rises against a build with scheduler hints | T M |
| The guarantee of a one to one lift covers a branch-free stretch of a hot loop; a whole loop with inner branches is not covered | K |
| A listing is for one target: a gfx942 loop does not compile unchanged for gfx950, where it may need more waits or nops | K L |
| `compiler="none"` works on gfx942 and gfx950 only; on any other target the kernel is refused when it is compiled. On gfx950 no output was checked | L |

## The code around a region

| Limit | Scenarios |
| --- | --- |
| A region fixes only its own instructions. The auto code around it, and behind a lifted region, can come out differently (two stores no longer merged, an address computed behind the region instead of in front): compare the build with and without the region and read each moved line | T M K L |
| A loop with a second exit cannot be inside a region | T M |
| A kernel written entirely in manual mode (the kernel level, not a region) is refused on kernels with fused loads or a divergent branch: use regions | M |
| The content and place of arithmetic stay the compiler's in manual code: the vectorizer can merge two steps and emit both at the later one, and the order column of the report does not see it | T M |
| In manual code the compiler does not hoist invariants, keep constants across the loop, merge arithmetic shared by arms, fuse LDS accesses or reorder for waits | T M |
| A runtime loop inside an auto or manual region is not unrolled, and `fx.range(..., unroll=4)` is accepted and changes nothing there. Without a region LLVM unrolls it (19 loads for a `for` in the kernel measured, 1 in the region). An auto region prints LLVM's remark that the loop was not unrolled; manual code gives a `RegionWarning` that `unroll=4` has no effect there. To unroll, write `range_constexpr` | T M |
| Two LDS reads that auto code gets as one `ds_read2_b64` (LLVM's load and store optimizer merges them) stay two in manual code: write `fx.rocdl.mir("DS_READ2_B64_gfx9", addr, 0, 2, False, type=fx.Vector[fx.Int32, 4], side_effects=True)`. `flash_attn_generic` on gfx942 (B 2, S 256, 8 heads, D 128, bf16, causal: `test_lse_dense[2-256-8-8-128-dtype0-True]`), migrated to a manual region: 64 LDS reads, 62 with the form, as the hinted build | M |
| Not detected: a target intrinsic that a pass moves to another block and loses track of | T M |
| `hoist=True` is experimental and the repository's tests do not run it on a device. The producer of an anchored value with a second reader is not held; a manual kernel cannot ask for it; a nested region does not inherit it; not every instruction that left the loop is listed | T |
| The check that a placed value lives exactly as long as planned is not implemented | T |

## Registers and placement

| Limit | Scenarios |
| --- | --- |
| A compiler-added wait for one given load cannot be switched off | T K |
| Placing one word of an already placed wide value again is refused (`two-places`); write a named move | T K L |
| A placed value used again where it was made costs a copy; in a check region that copy is an error | K L |
| An MFMA accumulator placed as one whole value in front of a check region (`reg.rocdl.VGPR32[10:14](c_frag[None, 0, 0].load().bitcast(fx.Int32))`, the form the skill gives for a wide live-in) is refused: `plan: pin of %N wants vK-vL: unchecked: nothing verified the placement, and the kernel has a compiler="check" region`. Leave the accumulator unplaced: the same kernel compiles (a MoE GEMM on gfx942, compile only) | L |
| The addresses `fx.copy` computes inside itself cannot be placed | T |
| VCC cannot be connected on a wave32 target | T K |
| The occupancy limit that LDS sets is not in the lock; what the compiler adds can change with code in front of the region (a warning) | T |

## Manual code and inline asm

| Limit | Scenarios |
| --- | --- |
| Library code inside a region (`fx.coop.BlockReduce`) fails with `removed:`: write the wide access yourself, or end the region | M |
| No scheduling hint in manual code (`sched_barrier(0)` is accepted and has no effect); a shared helper that has hints needs `drop_hints_in_manual` | M |
| A check region holds no inline asm, including what `fx.rocdl.cvt_off_f32_i4` and `fx.rocdl.cvt_pk_bf16_f32` emit | M K L |
| `keep=True` outside a region keeps the encoding, not the order | M |
| `fx.rocdl.s_barrier()` is deleted for a one-wave work-group, except in manual code | M |
| An inline-asm site whose point is to avoid a wait cannot be expressed | M |

## Waits, hazards and loads into LDS

| Limit | Scenarios |
| --- | --- |
| A check region under the default `hazards="warn"` can build a binary that lacks a needed wait, with only a warning. The guarantee of a one to one lift is shown with `hazards="error"` | K L |
| The load into LDS that has no scope is an `fx.copy` or rocdl load whose LDS address is made from an integer or written by `write_m0`: a later read that has a scope of its own, as LLVM gives each LDS variable of a kernel that has two or more, is not waited for. In a manual region of such a kernel the first kind is a `RegionWarning` (`a load into LDS written in a manual region has no alias scope`); its fix: `give the load a scope: make its LDS address an offset of its variable (fx.add_offset on the variable's pointer, not inttoptr)` | T M K L |
| With `fx.copy(m0=)` the address of the load into LDS comes from M0, so no alias scope reaches the load: the compiler adds no wait for a later LDS read of it, and the author writes that wait (`s_waitcnt vmcnt`, and the barrier) in front of the first read | T M |
| Alias scopes (`--lds-alias`, `alias=`) are a promise that nothing checks | K L |
| The write of M0 and the load into LDS that reads it need one wait state; a listing taken from inline asm can lack the nop. Whether the hardware needs it is not established | M K |
| Under `hazards="fix"` the compiler may merge or tighten waits the author wrote, and a lock written under one `hazards=` value does not match the other | K L |
| The region form of `conv3d_implicit_fp8` (`examples/experimental/region_kernels/conv3d_implicit_fp8_region.py`) has more `s_waitcnt vmcnt(0)` than the hinted build: for the `c128` configuration 6 against 18, for `c96` 34 against 90. The cause is that spilled addresses are reloaded in front of the loads. The effect on run time is not measured on a device. Every conv3d kernel is gfx950 only | T M |
| The warning on a buffer resource without a bound sees a resource made in the traced kernel by make_buffer_ptr, make_buffer_tensor or cdna3.make_buffer_rsrc and read by fx.rocdl.mir in a manual region; a resource built outside the traced kernel (a kernel argument, words loaded from memory, bound into a compiler="none" region or written by machine instructions) is not seen, nor one that only fx.copy reads. Its fix: `make the resource with the size of its buffer: num_records_bytes=<bytes> on fx.rocdl.make_buffer_ptr, fx.rocdl.make_buffer_tensor or fx.rocdl.cdna3.make_buffer_rsrc (cdna4 the same); a bound covers the resource, not the address arithmetic` | T M |
| A `fx.rocdl.write_m0` set before a runtime loop whose `fx.copy(m0=)` stands inside it is right code and saves nothing: the compiler writes M0 again in the loop (`recopied 1`). Write it inside the loop body | T M |
| `fx.rocdl.write_m0(dst)` writes one M0 value, so a `fx.copy(..., m0=)` that is several atom calls over `dst` is refused at the copy's line (`... atom calls over dst, each a load into LDS at an address of its own, and M0 holds one`). Write one `fx.copy` per atom, each with `fx.rocdl.write_m0()` of its own slice of one atom (`dst[None, i]`) | T M |
| A copy atom state carried through a runtime loop (`a = a.set_value(...)` in `for k in range(n)`) does not compile: `DSLCompileError: Failed creating the llvm::Module.` A placement that sets M0 one step ahead works only in unrolled code | T |
| `lock="digest"` keeps only the counts of the `~` lines (waits, nops, copies the compiler added): a changed count is a `RegionWarning`, a `~` line that moved or changed with the counts unchanged is not seen. `lock=True` shows the lines | T K L |
| A written `fx.rocdl.mir` whose result nothing kept reads is deleted as dead code, with what only it read, or merged with an identical one. In a manual region the report has a `removed:` line for it, with a `RegionWarning` in an assist region and a `RegionError` in a check region; an auto region gets no line | M K L |

## `asm2region.py`

| Limit | Scenarios |
| --- | --- |
| A line that cannot be written (control flow, register carry of SCC, VCC or M0, a flag only a branch reads, EXEC as an operand, `s_and_saveexec`, VCC as an operand of a long compare) cuts the fragment into several regions; you write the line between them | K L |
| Some lines have no mapping: `ds_swizzle_b32`, `v_permlane32_swap`, `s_buffer_load_*` with a register offset, an `op_sel` entry on the result. Others are reported as gaps (`s_set_gpr_idx`, `s_setvskip`, SDWA `UNUSED_PRESERVE` and conditional moves, `exec_lo` / `vcc_hi` halves, a lane mask read as a scalar): the tool cuts the fragment there and, for most, writes a FlyDSL rewrite for the code between the regions; a native form needs an LLVM change | K L |
| Mapped but never compiled: buffer and global stores, the `_SADDR` forms, source modifiers, other DPP controls, SDWA compares, the `_mac_` MFMA forms | K L |
| You write the live-in bindings, the loop control around the body, and the meaning of the registers | K L |
| A live-out marked `NOT read inside` must be used behind the region, or the compile fails | K L |
| A lifted loop can be slower beyond noise with identical hot-loop instructions: time it | K L |
| The gfx950 lift was checked in a generated test kernel with made-up live-ins, not in a real kernel | K |
| `--test-kernel` (experimental) stores at most 64 words per lane and has no made-up value for a lane mask live-in | K |
| `--stages` must divide the MMA count | K |
| A check region is straight-line code: no dynamic loop or branch and no nested region. A runtime loop, or a branch on a lane value, in it is a `ValueError` at trace time; `pred=` and `fx.printf` expand into branches and are a `RegionError`. Write the region in the body of the loop, or end it in front of the branch. It may sit inside an assist manual region; an auto region inside it is refused | K L |
| A switch (`FLYDSL_REGION_MODE`, the `region_mode` hint) that makes a check region auto turns its checks off for that compile | T K L |
| `tools/asm2kernel.py` is experimental; its `lift` part is offered as `region_tool.py lift-structured`, and the compiler regenerates the control flow and the identity of the instructions is not guaranteed. Four points stay open: listing merges, `--meta`, `lift -`, `static_lds_size`. Lift a hot loop with `lift-region` (`asm2region.py`) | K L |

## Lifting in place and none regions

| Limit | Scenarios |
| --- | --- |
| Lifted in place, a stretch leaves the rest of the kernel unchanged only if it holds nothing the code around it also makes or reads (no kernel-argument load, no address or index the code behind uses, no exec mask or loop counter) and the compiler had not scheduled code from the other side into it. A region lets no instruction cross it, so code the original schedule hoisted over the stretch stays behind it, and the code around it is scheduled and allocated anew | L |
| Keeping a lifted stretch costs code around it. Measured on gfx942 on the two reference kernels of `examples/experimental/region_kernels/`. `pa_decode_tile_qk_region.py` (the QK chain, 47 MFMA, kept one to one): 724 -> 778 instructions without waits and nops; outside the region 63 added and 9 removed, the copies into the registers the region pins (43 `v_mov_b64`), 12 `v_accvgpr_read_b32` that bring the accumulators back, and address arithmetic; VGPRs 200 -> 268 (12 of them AGPRs), so 1 wave per SIMD in place of 2. `moe_gemm2_lift_region.py` (12 epilogue instructions lifted in place, two moves): 0 added and 0 removed outside, 11 instructions cross the region, and the region starts with an `s_nop 3` that the original did not need. In both, the output on the device is bitwise equal to the original's | K L |
| A stretch that starts at a loop head (it writes exec), holds the loop's exit test, or carries the loop's counters does not lift as one region in place: `asm2region.py` cuts it, and a region in place cannot feed a value back across the loop | L |
| `--lift` of `tools/asm2raw.py` lifts only counted loops: not one tested at its top, not one on a per-lane mask. A body result nothing uses shows only at `--check` (`kept as written ... would be removed`) | L |
| A lifted region beside none regions needs an LLVM that accepts a check region with `hazards="warn"` beside them | L |
| `compiler="none"` inside a manual region is not supported; nor is a none region in a kernel that a switch makes manual | L |
| A none region holds `fx.rocdl.mir`, labels, `r.bind` and `r.read` only. Any other statement (a pointer load, `fx.copy`, `fx.gemm`, `fx.barrier`, `fx.rocdl.s_waitcnt`, `reg.register_value`, a runtime loop or branch) is a `DSLCompileError` that names it; `range_constexpr`, `const_expr` and a plain Python helper work. An instruction there is its name and operands, so `type=` is a `TypeError` | L |
| Regions with exits (experimental): no loop of regions with two entries or two exit blocks, no check region with exits, no `--lift` beside exits, no save of EXEC or the mode register, not under a branch taken per lane. The written block order is kept and nothing checks the emitted order | L |
| M0 passes from region to region only in a kernel whose compiled code writes no M0 anywhere: the check is per kernel, not per path | L |
| None code is not checked against the hazards and waits the hardware needs, nor against the launch (work-group size, the arguments it loads); the report lists what the compiler would have added | L |
| A none region inside other code: no `s_endpgm` or branch through a register, no flag passed in, no indexed-register mode, no write of or bind to the stack or frame pointer, no SCC of kept code across it, no mode write that cannot be saved | L |
| `tools/asm2raw.py` does not lift a relocatable object, an instruction it cannot reassemble, a branch through a register or an argument preload; it lifts with `launch state: DIFFERENT` a kernel that uses the work-group-info SGPR, a private segment or a round mode | L |
| A register written on one path only and read by a later region is refused by LLVM at compile | L |

## Messages that name LLVM

The text of a refusal that LLVM itself writes is relayed as it is, with the cure appended where the report knows
one; a text from LLVM that says "raw region" means a none region.

## Not covered here

This list was read from `region_modes.md`, the skill and the code. It does not cover the measuring-method limits of
`references/tuning.md`, nor `docs/experimental/register_allocation.md` or `machine_instructions.md`.
