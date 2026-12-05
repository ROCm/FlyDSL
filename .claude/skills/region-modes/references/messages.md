# Messages: what each means and what to change

Load this when a compile stops, or when a report line is unclear. Texts are as the build prints them; `...`
stands for what varies. Every `RegionError` is raised by the compile, carries all findings of the kernel, and
leaves no binary (returned or cached). `FLYDSL_REGION_REPORT=<dir>` (set by `run_arm.py`) keeps the report of a
failing compile too, and `FLYDSL_DUMP_IR=1` writes `17_final_isa.s` even when the region check fails: the
fastest way to see what the allocator did.

The texts are from compiles on gfx942 at the LLVM pin of this feature, or from the user documents
(`docs/experimental/region_modes.md`, `register_allocation.md`, `machine_instructions.md`); message texts are
provisional like the rest of the API. `EXAMPLE_BREAK=1 python3 $TOOLS/example_min.py` reproduces several.

## 1. While tracing (nothing is compiled)

The type follows Python's rule: an unknown or removed keyword, or an argument of the wrong type, is a `TypeError`;
a wrong value is a `ValueError`. A finding of the compile check is a `flydsl.RegionError` (sections 3 to 6), or a
`flydsl.RegionWarning` where the compile passes (section 5, and the notes of a lock update in section 6). A
spelling of earlier builds is an error whose text
says it is gone and gives the line to write on a line of its own (`... is gone. Write:` then the line).

| Text | Meaning | Change |
|---|---|---|
| `GEMM requires rank-1 fragments or rank-2/3 A/B with rank-3 C/D` | an operand of a one-atom `fx.gemm` is not rank 1. The message does not say which; usually the C slice, whose first mode is nested (`(4, 1)`) | index the nested mode with a tuple: `mma_frag_C[(None, 0), m, n]`; print `.shape` of one slice of each kind |
| `region "inner" is "auto" inside the "manual" region "body", which is not supported: make the outer code "auto" and its hand-ordered parts "manual" regions` | an `auto` region inside manual-mode code (a region or a `manual` kernel) | as it says |
| `region "body" is compiler="check" and must be straight-line code without a dynamic loop or branch: scf.if is inside it` | a branch or loop inside a `compiler="check"` region | end the `compiler="check"` region before the control flow; put it in a `manual` region around both |
| `region "inner" is inside the compiler="check" region "body": such a region is straight-line code and holds no other region` | a region inside a `compiler="check"` region | the same |
| `region "body" is compiler="check" and holds no inline asm: the compiler does not look into its text, so its instructions, registers and waits would not be checked ("s_nop 0"). Write each instruction as fx.rocdl.mir(..., out=...), or write the inline asm in front of or behind the region` | inline asm inside a `compiler="check"` region, under every `hazards=`: `llvm.inline_asm` (a value anchor too), also from `fx.rocdl.cvt_off_f32_i4` / `cvt_pk_bf16_f32`. Raised at the end of the `with`; the text names the inline asm by its text (cut at 60 characters with `...`). Under a switch that makes the region `auto` for one compile it compiles, with the warning of section 5 | as it says |
| `fx.region(mode="exact") is gone. Write:` / `mode="manual", compiler="check"` | the spelling of earlier builds | as it says |
| `region "body": compiler= goes with a written mode="manual", got mode=None, compiler='check'` | `compiler=` without `mode="manual"` (a `mode` left out is printed `mode=None`; `mode=None` written is a `TypeError`, below); a value other than `"assist"`, `"check"`, `"none"` is `region compiler must be one of assist, check, none, got ...` | write `mode="manual"` with it |
| `region "body": hazards= goes with a written mode="manual", compiler="check", got mode='manual', compiler=not written: compiler="assist" always adds what it needs, and in "auto" code the compiler decides everything` | `hazards=` on a region that is not `compiler="check"`; a value other than `"warn"`, `"error"`, `"fix"` is `region hazards must be one of warn, error, fix, got ...` | drop it, or make the region `compiler="check"` |
| `region "body": mode=None is not a mode: leave it out for the kernel's mode` (a `TypeError`); the same `TypeError` for `compiler=None` or `hazards=None` | `None` is not a value of these three | leave the argument out |
| `TypeError: fx.region(padding=...) is gone. Write:` / `hazards="error"` / `(on a mode="manual", compiler="check" region: padding="report" is hazards="fix", padding="error" is hazards="error")` | `padding=` of earlier builds; the line names `hazards="fix"` for `padding="report"` | write that line on the `compiler="check"` region |
| the errors of a `compiler="none"` region (`hazards=`, `lock=`, a switch that names it, ...) | a kernel written on registers; a region on registers inside other code (`r.bind`, `r.read`) | sections 10 and 10a |
| `FLYDSL_REGION_MODE: the switch value "exact" is gone. Write:` / `mode="manual", compiler="check"` / `(in the source; a switch sets only "auto" / "manual")`; `... 'check' is a compiler level, which is written in the source (compiler=); a switch sets only "auto" / "manual"` (also `the region_mode hint: ...`) | a switch set a level; it sets only the mode | write the level in the source |
| `TypeError: the compile hint region_modes is gone. Write:` / `region_mode="mma=manual"` / `(the grammar of FLYDSL_REGION_MODE)`; when the dict held `"exact"`, the last line is `(the grammar of FLYDSL_REGION_MODE; a switch sets only "auto" / "manual": the level of "exact", compiler="check", is written in the source)` | the second hint of earlier builds; there is one, `region_mode` | as it says |
| the error for a `region_mode` hint that names no region (in `FLYDSL_REGION_MODE` it is a `flydsl.RegionWarning`) | a misspelled region name in a switch | the region's name as written in `fx.region` |
| the error for `lock=` on a region written `mode="auto"` | a lock holds a written order, and an auto region has none | `mode="manual"`, or no lock |
| `TypeError: mir: operand 1 of V_ADD_U32_e64 is the string 'v0': an operand is a value or a Python constant. A register name is an operand only in a region written on registers: fx.region(name, mode="manual", compiler="none")` | a register name as an operand of `fx.rocdl.mir` outside a `compiler="none"` region | pass the value; place it with `out=` where it is made, or with `reg.*` |
| the error for `fx.rocdl.mir(..., keep=False)` in a `compiler="check"` region | what a check region holds is kept as written | drop `keep=False` |
| `AttributeError: fx.rocdl.mi is gone. Write:` / `fx.rocdl.mir`; the same text as an `ImportError` for `from flydsl.expr.rocdl import mi`, `import flydsl.expr.rocdl.mi` and `from flydsl.expr.rocdl.mi import kept_as_written` <!-- api-check: ignore --> | the old name of `fx.rocdl.mir` | `fx.rocdl.mir` |
| `... is a scheduling hint, and it is written in "manual" code (the kernel's region_mode, or the enclosing fx.region), where the written instruction order is final. Write the instructions in the order you want, or drop the hint.` | `sched_mfma`, `sched_dsrd`, `sched_group_barrier`, `sched_barrier` with a mask, ... in manual-mode code. `sched_barrier(0)` is accepted | delete the hint |
| also `ValueError`: a region name that is not an identifier; a `mode` other than `"auto"` or `"manual"`; a `lock` that is not `False`, `True` or `"literal"`. `TypeError`: a name, `mode`, `compiler`, `hazards` or `lock` of the wrong type (a name or a value of `mode`, `compiler`, `hazards` that is not a string, Python `None` for `mode=`, `compiler=` or `hazards=`, `lock=1`, which is not a `bool`); an `fx.rocdl.mir` opcode that is not a string; `mode`, `compiler`, `hazards` or `lock` given by position | | |
| `AttributeError: module 'flydsl.expr.rocdl' has no attribute 'fly_region_begin'` | the build's LLVM has no region extensions | SKILL.md §1 |
| `NameError: name 'x' is not defined` behind a Python `if` / `else` in a kernel | not region modes: a name first assigned inside a branch of a traced function is undefined behind it | assign before the branch, or choose by a module-level constant |

More trace-time errors met while writing regions; none is a region check:

| Text | Meaning | Change |
|---|---|---|
| `UnboundLocalError: local variable 'view' referenced before assignment` | a plain-Python helper with an `if`, nested inside a kernel helper that goes through the AST rewriter, turned its captured dict into an unbound local | put such helpers (a view cache, the table walker) at module level |
| `TypeError: Variable(s) ['lds'] initialized as None before a dynamic if/else (scf.if). Branches assign to these variables, but None cannot be yielded as an scf.if result. ...` | an item assignment inside a dynamic `if` in a nested helper (`if tid % 64 == 0: lds.slots[i] = x`) | do the store in a plain module-level function |
| `TypeError: while-body: carried variable 'level' does not match the region entry: expected list of length 8, got list of length 4` | a Python `while` inside traced code becomes a device loop | the loop in a plain module-level function |

## 2. `fx.rocdl.mir` (`DSLCompileError`, "fly.mir: ...")

Identical errors of one call site are reported once, with their number.

| Text | Meaning | Change |
|---|---|---|
| `fly.mir: operand 2 of 'BUFFER_LOAD_DWORDX4_OFFEN' is a 128-bit register of class SReg_128_XNULL, got ...` | an operand of the wrong kind; the message names the operand and the class the instruction takes | for a buffer resource pass the pointer from `fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(...))`; to *place* the resource, place the buffer tensor |
| `'S_ADDC_U32' takes 2 operand(s), got 3; ...; it reads SCC implicitly: pass the value as scc=` | the value of SCC, VCC or M0 was passed as one more operand | pass it by keyword: `scc=`, `vcc=`, `m0=` |
| `'S_ADD_U32' does not read SCC implicitly, but scc= passes a value for it` | a keyword for a register the instruction does not read | drop it; column five of the instruction list (`operands+=`) says what an instruction reads |
| a wrong name, operand count or operand class | checked against the instruction of the kernel's target | look the name up in the list `write_oplist.py` writes |

## 3. The register plan (`region check failed: kernel ...` / `kernel:` / `plan: pin of %N wants X, got Y: <kind>: ...`)

The line ends with the machine instruction of the placement (`V_SCHEDULE_VGPR_B32 ..., <register>, ...`); it
names no source line. The kind decides the cure. A request refused before allocation (the first five) is
allocated like an unplaced value, which is why `got` is some other register.

| Kind, with a text as printed | Meaning | Change |
|---|---|---|
| `past-budget: v130 is past the VGPR budget of 128 of this function` | above what the work-group size allows (here `block=(1024,1,1)`) | a lower register, or a smaller work-group. gfx942: 256 for `block` 64, 256 and 512; 128 for 1024 |
| `past-file: v300 runs past the VGPR file of 256 registers (VGPR budget 256)` | past the end of the register file | a lower register |
| `reserved: s32 is reserved in this function (the stack pointer); reserved below the SGPR budget: s32, s100-s101 (request s32, SGPR budget 102)` | a register the function keeps | start SGPR ranges at s36 or above |
| `bad-start: v33-v34 is not a place for a 64-bit value: a 64-bit VGPR register starts at a multiple of 2, the nearest places are v32-v33 and v34-v35 (VGPR budget ...)` | a 64-bit or wider vector value at an odd register; a buffer resource not at a multiple of 4 | an even start; `SGPR32[36:40]`, not `[37:41]` |
| `bad-start: v75 was asked for a 32-bit value, which the compiler holds as word 0 of the 64-bit register %15 (the value is a part of a wider one: an element of a vector, the low half of a zero-extended index, a constant shared with a wider one, or a slot of register memory carried around a loop), so the whole register is asked to be at v75-v76: ... the nearest places are v74-v75 and v76-v77 ...; place the wider value instead, or leave this one unplaced` | the scalar you placed lives inside a wider register, so the request is read as one for the whole register (here: a placed value used as a pointer index; for SGPRs `wants s45-s48 ... bad-start`) | place the wider value (the vector, the resource); do not place a scalar that only feeds a placed vector, nor a constant, nor an index that is extended; for a loop-carried SGPR scalar see `api.md` |
| `two-places` | one register asked to be in two places, for example one word of a placed four-word value placed again | place the wide value once; move a single word with a named instruction |
| `overlap: v30-v31 and v30-v31 share a register and both values are live at once` | two placements that are live together at one register (also: the old and the new value of a slot of SGPR register memory advanced in a loop) | other numbers; carry the scalar as a loop value |
| report line `pin of %2747  v0-v3  v0-v3  honoured  copied from s4-s7 where it is placed: the value it was made from is there`; summary `350 items (350 honoured; 16 placed by a copy)` | not an error: the placement is met by a copy because the original is still used. One move where the placement is made, in the loop if the call is | to avoid the move, use only the returned value and place a value where it is computed last. Outside the loop a few copies are harmless |
| `plan: pin acc1 wants v44-v47: unchecked: nothing verified the placement, and the kernel has a compiler="check" region` (for a group `plan: separate group 2 [acc0, acc1], got v40-v43; -: unchecked: ...`) | nothing verified the placement after allocation (LLVM writes it for a pin whose value has no register after allocation, and for a group nobody checked). Not passed: in a kernel with at least one `compiler="check"` region it is a finding of the `RegionError` that ends `unchecked: nothing verified the placement, and the kernel has a compiler="check" region`; otherwise the printed report always shows these rows and counts them apart: `register plan of the kernel: 3 items (1 honoured, 2 unchecked)` | drop the request, or place a value that is held in a register |
| `pin-not-met: s36-s39 was asked for, s12-s15 was given` | a request that passed the checks above and still does not hold; the text names what holds the register (a kernel input, a value the compiler keeps there) | move the holder: place it elsewhere and use only the placed value; or another register |
| `check: 'v_mov_b32_e32 v21, v1' at pos 0 is a copy the register plan added to put a value in its place (from v1)` | the copy of the row above, inside a `compiler="check"` region | place the value where it is made (`out=`), or before the region |

Met on production kernels:

| Case | Meaning | Change |
|---|---|---|
| `plan: pin of ... wants s83, got s14: bad-start: ... held as word 0 of the 64-bit register` | a placed scalar constant that feeds a packed instruction (`v_pk_mul_f32`): the compiler holds it as the low word of a 64-bit register | give it an even register and leave the next one free |
| plan all `honoured`, yet a `ds_read_b128` lands inside a placed fragment's range | a placed fragment holds its registers only while it is live: between its last reader and its next load the allocator gives them to other, unplaced values, and loads again land in registers MFMAs have just read | place every fragment the hot part loads into, or none |
| a hoisted address is only half hoisted: its last add is sunk back to the memory access | not a message: read the listing | place the value; but a placed address carries no alignment (4 `ds_read_b128` became 4 `ds_read2_b64` with 4 adds): place the complete address, the region's base included, and measure (placed LDS offsets gained nothing) |

Outside a kernel with a region, manual-mode code, a group or a cap nothing of this is checked: a request that
cannot be met is dropped silently, and a reserved register can end the process
(`Assertion 'errors.empty() && "unhandled captured errors"' failed`; seen for `reg.rocdl.SGPR32[32](...)` in a
kernel without a region; the same kernel with an `auto` region gives the `reserved` record).

## 4. Region checks (`region check failed` / `region "<name>" (<mode>, bb.N):`)

In these headings a `compiler="check"` region is `check` (`region "sum" (check, bb.0):`). LLVM's findings
inside them keep their names: a line starting `exact:` or `unassigned:` is about a `compiler="check"` region.
The finding named `exact` is the check of a `compiler="check"` region, and "an exact region" in the body of its
text means a `compiler="check"` region: the text is LLVM's and is not changed in this build.

| Text | Meaning | Change |
|---|---|---|
| `unassigned: '%8:vgpr_32 = V_ADD_U32_e64 ...' (...) defines %8 (32 bits), which has no placement` | `compiler="check"`: an instruction's result has no register; also an atomic written in the region (`fx.atomic_add`; the text names its instruction, `DS_ADD_RTN_U32` for one on LDS) | `out=reg.rocdl.VGPR32[n]` on it. For a long compare whose reader names `vcc` as an operand this cannot be done: use the short select with `vcc=`, or place the mask in an SGPR pair. An atomic: write it outside the `compiler="check"` region; in a `manual` or `auto` region it is one instruction, as written |
| `exact: 'v_add_u32_e32 v0, v2, v0' (add) is not an instruction-level op: an exact region holds only ops that are one instruction` | arithmetic in a `compiler="check"` region (it comes with an `unassigned` line for the same instruction) | compute it before the region, or write it as `fx.rocdl.mir` with `out=` |
| `removed: 'llvm.amdgcn.raw.ptr.buffer.load.i128' was written in region 3 and is in no emitted instruction`; `removed: 'load.as1' (kernel.py:41) was written in part 0.then.0 of region 5 and is in no emitted instruction: a pass merged it with an identical one, removed it, or moved it out of sight` | a written memory access, wait, nop, barrier, MMA or `mir` op that LLVM merged with an identical one, deleted because its value is unused, or fused with a neighbour into a wider access | use the value; do not write the same access twice; if two neighbouring loads became one wide load, write the wide load |
| `moved: 'v_rsq_f32_e32 v1, v1' in bb.1, the block of part 0.then.0 of region 6 (...) was written in part 0 of region 6 and is outside it: a pass moved it before selection` | an op is in another block than it was written in | write it in the block where it is to run |
| `moved: 'load.as3' was written in front of 'llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8' and is selected behind it (DS_READ_B128_gfx9 behind V_MFMA_F32_16X16X32_FP8_FP8_vgprcd_e64): the access was built again at the instruction that uses its value. In manual-mode code an access is emitted where it is written` | instruction selection built the load again at the instruction that uses its value and emitted it there, behind an op written after it. Seen on the first LDS read of a loop body whose register fragment is carried around the loop as one wide value: the read came out two MFMAs later than written. It is reported, not prevented | the written place cannot be had for that read: write it directly in front of its first use, where it is selected, or choose a table that does not put that read ahead of the op. No way round was verified. Limit of the check: it pairs by kind, part and written order, so two rebuilt accesses of one kind in one part could be paired crosswise, and one rebuilt in another part is `removed` |
| `moved: 'load.as3' was written behind 'load.as3' and is selected in front of it (DS_READ_B32_gfx9 in front of DS_READ_B32_gfx9): instruction selection put loads on one base together. In manual-mode code an access is emitted where it is written`; the op named first has its line when it has one (`'<op>' (<file>:<line>) was written behind ...`); for a pair that is not two loads the text ends `. In manual-mode code what is written is emitted in the written order` | instruction selection put an op of manual-mode code in front of one written before it; for two loads: loads on one base whose offsets are close, put beside each other. Selection does not do that to a load written in manual-mode code, so the text is a defect of the compiler | report it with the listing |
| `removed: 'load.as1': 2 written in region "body", 1 reached code generation: the front end merged two into one (two stores in the arms of an if / else become one behind the branch, at a selected address and with a selected value; two identical accesses become one), or deleted one whose value nothing reads. Write a merged access once (behind the branch for the arms of an if / else); use the value of a deleted one, or leave that access out`; for a `manual` kernel `... 2 written in manual-mode code outside regions, 1 reached code generation` | a pointer load or store that the front end dropped before code generation: two identical accesses merged (`x = A[tid]; y = A[tid]`), two stores in the arms of an `if` / `else` made one behind the branch (the same value in both arms, or constants at different addresses; arms that store differently computed values stay two stores), or one deleted because nothing reads it. Counted per region and kind (written against reached), so it names the region and the kind, **not the line** | write a merged access once and use its value in both places, for the arms of an `if` / `else` once behind the branch; do not write a load whose value nothing reads. To find it, compare the accesses you wrote in that region with the listing |
| `order: reordered` / `duplicated` / `moved out of the region` | the emitted order of a part is not the written one. Not seen on gfx942 or gfx950 in a `manual` region; on gfx1250 see section 7 | report it with the listing: it is a defect of the fences, not of the kernel |
| `shape: the code of region 4 in bb.5 has no place in the control structure of the region: a region may hold if / else and loops with one exit, nothing else` | a loop with a second exit, a `switch` | FlyDSL's own loops have one exit; end the region before the foreign control flow |
| `one-block: region 5 begins in bb.0 and does not end there` | the LLVM in use lacks `fly-region-spans.patch`, or its switch is off | SKILL.md §1 |
| `loop-fence` | a loop that holds manual-mode code lost the metadata that keeps code motion off it | report it |

Met on production kernels. First the refusals, then what is **not** reported:

| Text | Cause | Cure |
|---|---|---|
| `removed: 'load.as3' ...`, several times per reduction | library code inside the region: `fx.coop.BlockReduce` writes one scalar LDS read per warp and the compiler merges them into wide reads | one wide read written by you (`slots.ptr.load(fx.Vector[T, n])`; it can change the bits of a fast-math sum), or end the region in front of the library call and begin another behind it |
| `removed: 'store.as1' was written in part 0.then.0 of region 1 ...` | two neighbouring `global_store_dword` of one arm fused into `global_store_dwordx2`. The message names neither the line nor the partner | write the wide store, or stores that are not neighbours |
| `removed: 'load.as1' was written in manual-mode code ...`, several times, every block `ok` (`FLYDSL_REGION_MODE=manual` on a whole kernel) | consecutive 32-bit global loads (`fx.copy` of `UniversalCopy32b` over four floats) fused into a wider load | a region around the hot part instead of a `manual` kernel |
| `removed: 'llvm.amdgcn.s.buffer.load.i32' ...` | two helpers each write the same `s_buffer_load`; identical ones are merged | load once, pass the value to both |
| `moved: 'v_exp_f32_e32 ...' ... (llvm.amdgcn.exp2.f32) was written in part N ... and is outside it` | a target intrinsic written in front of an `if` and read only behind it: a pass sinks it into the block of its reader | write it behind the `if`, where it is read |
| `kernel: moved: 's_and_b32 s5, s5, 0xffff' in bb.4 ... (llvm.amdgcn.make.buffer.rsrc.p8.p1.i64) was written in part 0 of region 1 and is outside it` | `fx.rocdl.make_buffer_tensor(C)` written at the top of the region and used only behind a branch | create buffer tensors before the region |

**Not reported, status `ok`** (check the listing against your table by data flow, not only the report):

- **Identical tails of the two arms of a branch are merged before the check** (an MLIR pass at the conversion
  to a control-flow graph). Ops written once in each arm are emitted once, in a block that is neither arm; the
  report shows parts with no counterpart in the source, some empty, and the lock locks the merged structure.
  Write a shared tail once, behind the branch.
- **Neighbouring LDS reads and writes are not fused in a region**: four `ds_read_b64` where `auto` code made two
  `ds_read2_b64`. No error: name the wide instruction (`fx.rocdl.mir("DS_READ2_B64_gfx9", ...)`) if the
  reference had it.

A load of a one-element vector that is indexed at once (`fx.ptr_load(ptr, result_type=<1 x T>)[0]`) is no
violation: the compiler turns it into a scalar load, and the checker takes that load for the written one.

## 5. Waits and nops of a check region (`a compiler="check" region needs a wait or nop that is not written`)

What it is depends on `hazards=` of the region: a `flydsl.RegionWarning` and the compile passes (`"warn"`, the
default; on gfx942 and gfx950 the compiler does not add the wait, elsewhere it does), a `flydsl.RegionError` (`"error"`), nothing but the
report (`"fix"`). The lines are the same. A compile that fails with a `RegionError` gives no such warning, also
across the kernels of one launch (the errors of all its kernels come before any warning): it comes only when the
compile passes, so making the wait or nop warning an error cannot hide a `RegionError`. A
`RegionWarning` given while the kernel is traced (the two switch warnings below) comes before any check: made an
error, it stops the compile there.

| Text | Meaning | Change |
|---|---|---|
| `region "sum" (check, bb.0):` then `the compiler needs 's_waitcnt lgkmcnt(0)' for pos 1 (k 3): v_add_u32_e64 v21, v20, v0, not added; write fx.rocdl.s_waitcnt(lgkmcnt=0) to own it` (gfx942 / gfx950; a need of two instructions is two lines; a need behind the last one reads `behind the last instruction of the region`; the warning ends with `The code was built without them: on the device it can read a value before it has arrived.`). On any other target: `the compiler added 's_waitcnt vmcnt(0)' for pos 1 (k 3): v_add_u32_e64 v21, v2, v20; write fx.rocdl.s_waitcnt(vmcnt=0) to own it` then `Write the wait or nop in the region, or change the order or the registers so that it is not needed.` | in a `compiler="check"` region the compiler needed a wait or nop that the author did not write. The call to write (`; write ... to own it`) is given for an `s_waitcnt` or `s_nop` on a gfx9 target; for any other the line ends at the instruction | write that call where the message says (with `fx.rocdl.s_waitcnt` / `fx.rocdl.s_nop`: `fx.rocdl.mir("S_WAITCNT", ...)` counts as the author's too, but under `hazards="fix"` two such waits next to each other are a compile error); a written wait is listed with origin `author` |
| `the compiler needs 's_waitcnt vmcnt(62)' for pos 4 (k 4): v_add_u32_e32 v20, s4, v12 where 's_waitcnt vmcnt(63) expcnt(7) lgkmcnt(15)' is written, not changed; write fx.rocdl.s_waitcnt(vmcnt=62) in its place to own it`; with two written next to each other `... where 's_waitcnt vmcnt(11)' and 's_waitcnt lgkmcnt(0)' are written, not changed; write fx.rocdl.s_waitcnt(vmcnt=10, lgkmcnt=0) in their place to own it` | gfx942 / gfx950, `"warn"` / `"error"`: the waits written directly in front of the instruction are too weak for it, and they are emitted as written. One line per finding; the wait it names is `merged` of the finding in the report, the written ones are `written`. A count at the maximum of its field (`vmcnt(63)`, `lgkmcnt(15)`, `expcnt(7)`) waits for nothing | replace the written line or lines by that call, do not add it beside them: the code is then that of `hazards="fix"` at that place. Where `"fix"` merges two waits written as two lines that are strong enough there is no finding and the code keeps one instruction more; `rewritten` of the `"fix"` report (`pos`, `written`, `emitted`; a line `waits you wrote, changed by the compiler: ... -> ...` in the text report) lists those places |
| `the compiler added 's_waitcnt vmcnt(0)' in front of the region, for the code before the region` | gfx942 / gfx950 (the line of `"warn"` / `"error"`; `"fix"` prints none): what the first instruction needs because of the code in front of the region, which the region's author did not order: added in front of the region (outside it) under every value of `hazards=`; a warning, also under `"error"`; the report has it as `entry_padding` and `entry_added` | nothing, or write the wait as the first instruction of the region (then it is the author's and nothing is added) |
| `... (pending from the end of the same block, on every iteration)` | gfx942 / gfx950, `"warn"` / `"error"`: the region begins a block that branches back to itself: nothing is added, and what its first instruction needs is a need like any other (above) | write the wait at the start of the region |
| `the compiler added '...' in front of the region (in a block that branches back to itself: paid on every iteration)` | gfx942 / gfx950, `"warn"` / `"error"`: other code of the one-block loop stands in front of the region: the wait is added in front of it, paid every iteration, and it follows `hazards=` (an error under `"error"`). Not recognised for a loop of several blocks (a `for` loop with its test at the top, a body with a branch): there it is a warning | write the wait at the start of the region |
| `the compiler added '...' for pos 0 (k ...): ... (in front of the first instruction of the region, for the code before the region)`; in a block that branches back to itself the line ends `(in front of the first instruction of the region, in a block that branches back to itself: paid on every iteration)` | the three rows above on any other target: the compiler added what the first instruction needs; the first form is a warning, also under `"error"`, the second follows `hazards=` | as in the three rows above |
| `added between the parts of the region` | a region that spans several blocks: what the first instruction of a later part needs is added between the parts (a warning); its emitted code is not only what is written | |
| `added:` / `written-wait:` among the violations of a check region | a pass added a wait or nop in a region it should have left alone / a wait the author wrote was changed or is gone (the message gives the written and the emitted text). Both mean a compiler defect, not an author's mistake; they fail the compile. One case comes from the source: on gfx942 and gfx950 a 64-bit shift by a register (`V_LSHLREV_B64_e64`, `V_LSHRREV_B64_e64`, `V_ASHRREV_I64_e64`) whose amount is in the last register of a block of eight (`v7`, `v15`, ...) with the next register unused gets a fix-up from the compiler (a wait and two `v_swap_b32`), and under `"warn"` / `"error"` that wait is this violation: put the amount in another register. A second: the wait of an `fx.memory_fence` in the region is the compiler's, and under `"warn"` / `"error"` on gfx942 and gfx950 it is this violation (`added: 's_waitcnt lgkmcnt(0)' was added by the compiler in a region that is emitted as written` for an acquire fence of the work-group; a `Release`, `AcqRel` or `SeqCst` fence of the work-group has a second violation behind it, `added: 's_waitcnt_lds_direct' was added by the compiler in a region that is emitted as written`: `s_waitcnt_lds_direct` is a wait inside the compiler without an encoding (the point where the wave waits for the loads into LDS; the compiler turns it into a `s_waitcnt vmcnt` or drops it), not an instruction that can be written) | report it; for the shift, move the amount; for the fence, `hazards="fix"` or `compiler="assist"`: the region compiles and the report lists that wait as the compiler's |
| `FLYDSL_REGION_MODE: region "body" is compiled as "auto" for this compile: the checks of its level are off and its instructions are not kept as written (order and encodings are the compiler's); placements, the register plan and a lock still apply` (also `the region_mode hint: ...`), a `flydsl.RegionWarning` | a switch (`FLYDSL_REGION_MODE`, the hint `region_mode`) set the region to `auto`: for this compile the checks of its level are off and its instructions are not kept as written (order and encodings are the compiler's); placements, the register plan and a lock still apply | intended for an A/B run; otherwise check the switch |

## 6. The lock (`region lock check failed`)

Every failure ends with a unified diff (`--- locked` / `+++ compiled`) and `If the change is intended, rewrite the
lock with FLYDSL_REGION_LOCK=update.`

| Text | Meaning | Change |
|---|---|---|
| `[locked_kernel_0/pair@gfx942#1f4172c4] has no entry in <file>.regions.lock; write it with FLYDSL_REGION_LOCK=update (6 lines to lock)` | no section for this kernel, region, arch and argument types (a new region, another shape, another arch, a copied kernel without its lock) | `FLYDSL_REGION_LOCK=update` |
| `<file> is a region lock of format 2; rewrite it with FLYDSL_REGION_LOCK=update (format 3 compares the registers nobody planned as values, not by number, and marks the section of a compiler="check" region "= check")` | a lock in an older format (1 or 2): a `RegionError` that says to rewrite the lock with `FLYDSL_REGION_LOCK=update` | `FLYDSL_REGION_LOCK=update`; it says which sections it could not carry over |
| `<file> is a region lock of format 4: it was written by a newer build of FlyDSL than this one, which reads and writes format 3. Compile with the build that wrote it; FLYDSL_REGION_LOCK=update with this one would rewrite the file in format 3` | a lock in a newer format than this build reads, written by a newer build | compile with the build that wrote it |
| `the lock was written for a compiler="check" region, the region is now an "auto" region` (in general `the lock was written for <was>, the region is now <now>`, each one of `a compiler="check" region`, `a lock="literal" region`, `an "auto" region`, `a "manual" region with compiler="assist"`, `a lock=True region that is not compiler="check"`) | the region is compared in another way than when it was locked | as for a switch (next row); otherwise update, if the change of the region is intended |
| `FLYDSL_REGION_MODE switches the region to "auto" for this compile, and a lock is compared with the region as it is compiled` (also `the region_mode hint switches ...`), first in the list of differences | a switch set the locked region to `"auto"` | compile without the switch; do not run `FLYDSL_REGION_LOCK=update` under it |
| `swapped: positions 17 and 18: 'v_mfma_f32_16x16x16_f16 v[16:19], v[82:83], v[130:131], v[16:19]' and 'v_mfma_f32_16x16x16_f16 v[20:23], ...'`; `swapped: positions 0 and 1: 's_waitcnt vmcnt(28)' and 's_barrier'` | two neighbouring lines changed places, written waits included | intended: update; not intended: undo |
| `moved: 'ds_read_b128 v[96:99], v192 offset:49152' from position 414 to position 406`; hundreds of such lines under `FLYDSL_REGION_MODE=<region>=auto` | an instruction is at another position. Hundreds of them: the region is no longer `manual` (a mode override does not switch a lock off) | check `FLYDSL_REGION_MODE` and the region's `mode=` |
| `position 1: operands changed: locked 'global_load_dword v%2, v%1, s%[0:1]', now 'global_load_dword v%2, v%1, s%[0:1] offset:256' (emitted as 'global_load_dword v1, v0, s[0:1] offset:256')` | same instruction, another immediate, another value feeding it, or a planned register that moved. A mere renumbering of unplanned registers does not fire under the default lock (it does under `lock="literal"`) | as above |
| `removed: position 404 's_waitcnt vmcnt(0)' is locked but was not emitted` | a locked line is gone; a wait you wrote is a locked line. Where `hazards="fix"` merges or tightens waits you wrote, the lock holds the rewritten line, and the same source under `"warn"` / `"error"` (which emit them as written) does not match it, and the other way round | restore it, or update; write the lock under the `hazards=` value the region is compiled with |
| `[gemm_kernel_0/mma@gfx942] what the compiler added changed (2 locked, 3 now):`, then one `-` / `+` line per change: `+ s_nop 0 after position 3 ('ds_read_b128 v%[7:10], v%0 offset:2048')` | what the compiler added (waits, nops, copies between unplanned registers) differs from the `~` lines of the lock (a copy is compared without its register numbers): a finding of the lock check, whatever `hazards=` of the region says, since the lock means "no change". In a part whose instructions are not the locked ones the lines are compared and shown without `after position`. The waits cell of the report shows the count against the lock (`4+58 (lock 23)`) | **read it.** More added waits is how a compile gets slower; if intended, update |
| `[gemm_kernel_0/mma@gfx942] the registers of the kernel now allow 7 waves per SIMD, the lock was written at 8 (locked: vgprs=60 agprs=0 sgprs=30 lds=0 waves=8; now: vgprs=68 agprs=0 sgprs=30 lds=0 waves=7)` | the kernel's register count crossed a threshold since the lock was written. Of the section's comment `# occupancy: vgprs=.. agprs=.. sgprs=.. lds=.. waves=..` only the waves are compared, and they are the waves the registers allow: the limit the LDS of a launch sets is not in the lock. A lock whose `waves=` is a number the LDS limited fails here once; a lock without that line is not checked for it until it is updated | get the registers back under the threshold, or accept it and update the lock |
| `FLYDSL_REGION_LOCK=update is set: the region locks of this compile were recorded in <kernel file>.regions.lock, not checked` on stderr (several lock files joined with `, `) | the locks of that compile were recorded, not checked (also what the compiler added and the waves per SIMD). Printed once per compile request (a compile, a disk-cache hit, a second call in the same process) that has at least one locked region, before the `rewritten` warnings of that compile | compile without `update` to check them |

Met on production kernels:

- **A swap without planned registers is not reported as `swapped`.** Unplanned registers are numbered by first
  appearance, so the swapped pair itself looks unchanged and the lock prints `operands changed` at the positions
  that later use their results (`part 0.then.2: position 3: operands changed: locked 'v_mfma... v%[18:21],
  v%[14:15], v%[16:17], v%[4:7]', now '... v%[10:13]'`), or `removed: position 12 'ds_read_b64 ...' is locked but
  was not emitted` plus `added: position 12 'v_mfma...' ... was emitted but is not locked`. The unified diff at
  the end is the readable part. `swapped: positions` holds for planned registers.
- **The lock is keyed by every closure constant of the kernel factory.** A schedule table the kernel captures is
  one: an edit of the table gives `has no entry in ...lock`, never a diff (and the section's comment line holds
  the whole table). An unrelated new parameter of the factory orphans every section although the code object is
  byte for byte the same. Another problem shape is another section: a kernel needs one section per shape it is
  compiled for, and a new shape fails to compile until someone runs `FLYDSL_REGION_LOCK=update`.
- The section digest was the same for a device run and a compile-only run on small host tensors: a lock written
  on the device can be checked compile only. The *code object* of a host-tensor compile can still differ in
  kernel-argument offsets: compare listings, not sha256.
- An edit outside the region that the optimiser deletes (a second, identical final store) changes nothing: check
  that the code object's sha256 changed before reading "the lock still passes".
- The lock of a region that is mostly arithmetic compares every arithmetic instruction the compiler chose (about
  440 lines for 22 memory instructions); an unrolled pipeline locks thousands.

`tools/region_report.py <report.json> --lock <file>` prints `[...] matches the lock` or the differences, and
`[...] not locked` for a region without `lock=`.

## 7. gfx1250

| Text | Meaning | Change |
|---|---|---|
| `order: moved out of the region: pos -1 (k 3): s_wait_xcnt 0x0 [by now in bb.0]` and `... (k 3): v_cmpx_gt_i32_e32 s2, v0 [by now in bb.0]` | a `manual` region with a branch on a per-lane value (`if tid < n:`). The emitted code is in the written order; the checker does not know the compare fused with the lane-mask write | none on this build: branch on a wave-uniform value, or keep the branch outside the region. Whether a per-lane select is a way round was not tried |
| `the compiler added 's_delay_alu instid0(VALU_DEP_1)' for pos 5 (k 12): v_add_nc_u32_e64 v25, v24, v23` (also for `s_set_vgpr_msb`, `s_clause`, `s_wait_alu`, `v_nop`) in the warning or error of a `compiler="check"` region | compiler insertions the checker classifies as padding on this target: a `hazards=` line of a check region, with no call to write, and `~` lines of a lock | `hazards="fix"` accepts them; nothing in `manual` |

## 8. Report lines that are not errors

| Line | Meaning |
|---|---|
| `removed  pos -1 (k N)` under a part's `order` findings, status `ok` (`format_report`); `region "hot": 494 instructions folded or merged away (allowed): llvm.amdgcn.sched.vgpr.v4i32 312, bitcast 96, ...` (`tools/region_report.py`) | things that emit nothing: placement markers, casts, shuffles. Hundreds per region are normal |
| `region "hot": arithmetic written here and emitted outside it (allowed): 'v_xor_b32_e32 v64, v7, v4' in bb.0 (xor) was written in region 1 and is outside it` and the `moved` column | arithmetic the compiler computed elsewhere (here: LDS addresses hoisted in front of the loop). Allowed; if you want the region's content not to depend on that heuristic, compute it before the loop yourself |
| `region "hot": registers nobody planned: s4-s6 s8-s15 v178-v189` | what the allocator chose; compared as values by the default lock |
| waits `0+44`, nops `0+1` | `written+added`: none written, 44 added by the compiler |
| `created  pos 16 (k 0): s_mov_b32 s8, 0x3fb8aa3b [by compiler]` in the `order` table of a part with status `ok` | a constant materialised inside the loop, every iteration: this is where per-iteration constants show (cure: SKILL.md §5) |
| `fenced loops %172 ...` in the report head | every loop that holds manual-mode code is fenced, the outer ones too: no hoisting out of any of them |
| Second line of the report: `registers 150 VGPRs, 0 AGPRs, 20 SGPRs, LDS 16384 bytes: 3 waves per SIMD (registers allow 3, LDS allows 4)`; `occupancy` in the JSON (`vgprs`, `agprs`, `sgprs`, `lds_bytes`, `waves_per_simd`, `waves_by_registers`, `waves_by_lds`) | the registers and LDS of the whole kernel and the waves of it a SIMD holds. Read it for every variant: one register past a threshold costs a whole wave on every SIMD, and no line of a region shows it |
## 9. The tools of this skill

| Text | Meaning | Change |
|---|---|---|
| `[run] GPU <n> is busy (or not there): nothing was run` (exit 3) | the selected GPU was not at 0 % use and 0 % VRAM after 8 tries | wait, or another GPU |
| `run_arm: <dir> exists; every arm gets a new directory (fresh JIT cache)` | `--out` must be new | another directory name |
| `run_arm: expected exactly one compile in this process, saw N` | a cache hit (0) or a case that compiles several kernels | one kernel per case; never a used cache directory |
| `RuntimeError: No HIP GPUs are available` | `REGION_GPU=none` with a case whose `make_inputs` puts tensors on the device | select a GPU and use `--compile-only` |
| `PROBLEM: outputs are not bit-identical across arms and rounds` (`ab.py`, exit 1) | an arm computes something else: usually a reorder broke the data flow | fix the variant; the dependency model should have refused it |
| `hotloop: no llvm-objdump: ...` | the listing tools need `llvm-objdump` and `llvm-readelf` | call them through `run.sh` (it finds the build's LLVM), or set `REF_LLVM` |
| `TypeError: Got unsupported ScalarType BFloat16` (or `Float8_e4m3fnuz`) in `tensor_sha256` | `run_arm.py` hashes every top-level tensor of the inputs dict (except the key `C`) and the result of `output()` through numpy | integer views (`t.view(torch.int16)`) from `output()` and at the top level of `make_inputs()`; fp8 and very large inputs only inside `args` or a tuple (`tools.md`) |
| `NOT COMPARABLE` (exit 2) where two outputs differ | the output tensor sits in the inputs dict under another key than `C` and is hashed as an input after the first launch | name the output `C`, or keep it out of the dict |
| `KeyError: 1` behind a `DIFFERENT` verdict | `bitident.py` explains differences element by element only for element sizes 2, 4, 8; the exit status is still 1 | a wider integer view |
| a listing of the whole function, `whole_function=True` | a kernel without a loop (an unrolled pipeline, a kernel of straight-line code) | expected: `tools.md`, "Kernels without a loop" |

## 10. A kernel written on registers (`compiler="none"`)

The texts are from a kernel `shift_kernel` with one region `"shift"` (the example of
`docs/experimental/region_modes.md`), changed one way per row. A refusal of LLVM begins with the kernel and
its IR signature, `in function shift_kernel_0 void (ptr addrspace(1), <{ <{ i32 }> }>, i32): `, left out
below; it numbers the region's body in two ways, both from 0: `item K` counts every entry, labels included
(a refusal while reading the body), `pos P` counts instructions only (every later refusal and the report).
Each refusal of LLVM has the note `raw region 1 is the region "shift"` (in front of a note that names a
compile hint), and each refusal of the compile is followed by the Python line of the instruction it names (of the `with`
statement when it names none), in process and with `FLYDSL_COMPILE_LLVM_DIR` alike.

| Text | Meaning | Change |
|---|---|---|
| `ValueError: region "shift": hazards='error' on a compiler="none" region: hazards= says what a compiler="check" region does with a wait or nop the compiler needs. In such a region nothing is added, and what the compiler would have added is listed in the region report. Leave hazards= out` | `hazards=` on such a region | as it says |
| `ValueError: region "shift": lock=True on a compiler="none" region: its code is emitted as written, so there is nothing a lock could keep. Leave lock= out` | `lock=` on such a region | as it says |
| `ValueError: the region_mode hint: region "shift" is compiler="none", and no switch sets the mode of such a region: it is machine instructions, emitted as written. Take "shift=" out of the switch` | a switch names the region (a switch for the whole kernel is accepted and changes nothing) | as it says |
| `ValueError: region "inner" is inside the compiler="none" region "shift": such a region holds machine instructions (fx.rocdl.mir), labels, r.bind and r.read, and no other region` | a region inside it | write the instructions in the one region |
| `TypeError: mir: type= is written for V_MOV_B32_e32 in the compiler="none" region "shift", where an instruction is its name and its operands and takes no keyword: a register it writes is an operand, and it is emitted as written. Leave type= out` | a keyword of `fx.rocdl.mir` | give the register as an operand |
| `TypeError: mir: operand 2 of V_MOV_B32_e32 is a Int32: in the compiler="none" region "shift" an operand is a register or a label (str) or an immediate (int), not a value`; `ValueError: mir: operand 2 of V_MOV_B32_e32 does not fit 64 bits: 18446744073709551616` | a value, or an `int` outside 64 bits | a register name, a label or an `int` |
| `ValueError: label: 'store' is defined twice in region "shift"` | one label twice | another name |
| `DSLCompileError`: `mir: operand 1 of S_CBRANCH_SCC1 is 'stor', which is neither a register nor a label of region "shift" (its labels: again, store). Define the label in the region: r.label("stor")` | a string that is no register spelling and no label of the region | the label's name, or define it |
| `DSLCompileError`: `region "shift" is compiler="none" and holds machine instructions (fx.rocdl.mir), labels, r.bind and r.read only: this statement is none of them (rocdl.s.waitcnt). Write it as machine instructions, or in front of or behind the region` | any other statement in the region, here `fx.rocdl.s_waitcnt` | `fx.rocdl.mir("S_WAITCNT", <field>)` |
| `DSLCompileError`: `region "shift" is compiler="none" and holds machine instructions (fx.rocdl.mir), labels, r.bind and r.read only: the statement in front of this line is none of them (rocdl.s.nop). Write it as machine instructions, or in front of or behind the region` | a statement whose op has no line of its own, here `fx.rocdl.s_nop` (also `fx.rocdl.s_barrier`, `fx.rocdl.s_setprio`, `llvm.inline_asm`): it is refused at the instruction, label, `r.bind` or `r.read` written behind it, with that line (written in a helper function: the helper's line, then the line of the call in the region's body). Several in front of one line are one message, `... the statements in front of this line are none of them (rocdl.s.nop, rocdl.s.barrier). Write them as machine instructions, ...`, and of statements in front of different lines the first one written is refused first. As the last statement of the region it is `this statement is none of them`, with the line of `@flyc.kernel` | `fx.rocdl.mir("S_NOP", <n>)` |
| `RegionError`: `fly.mir.raw: raw region 1: pos 13 ('S_ENDPGM'): a raw region inside other code cannot end the program or branch through a register` | a statement in front of or behind the region (here `fx.rocdl.s_waitcnt(vmcnt=0)` in front), a use of an argument, another region or a name in `preserves=`: the region is then one inside other code (§10a), which cannot end the program, and where nothing is loaded at launch for it. With `preserves=` on the kernel's only region and no bind or read, a note says so (§10a, the `S_ENDPGM` row) | keep the kernel one region and load the argument from the segment in the region, or write the region form without `S_ENDPGM` and bind what it reads; leave `preserves=` out of a region that is the whole kernel |
| `RegionError`: `fly.mir.raw: raw region 1: item 3: unknown machine instruction 'V_MOVE_B32_e32'` | no such name in the list of `-amdgpu-fly-machine-op-list` | the name as the list has it, form included |
| `RegionError`: `fly.mir.raw: raw region 1: item 3: operand 1 of 'V_MOV_B32_e32' takes a register of VGPR_32, got s2`; `... operand 2 of 'V_MOV_B32_e32': there is no register 'v300' on gfx942`; `... operand 1 of 'S_WAITCNT' is the 16-bit field simm16, got 65536` | an operand the instruction or the target does not take | as it says |
| `RegionError`: `fly.mir.raw: raw region 1: item 3: 'S_MOVRELS_B32' names a register by the index in M0, which the compiler would not see` | an instruction whose meaning depends on state the raw level does not model (also the fork and join branches, a launch-register read through an indexed operand) | write the registers it would reach |
| `RegionError`: `fly.mir.raw: raw region 1: pos 2 ('V_LSHL_OR_B32_e64'): reads s3 at launch: the hardware loads the kernel argument pointer in s[0:1], the work-group id x in s2, and a register behind them only with another input enabled; off: ...` then `note: compile hint launch_ids: ...` | a read at launch of a register the hardware loads only with an input that is off | turn the input on with `launch_ids` |
| `RegionError`: `fly.mir.raw: raw region 1: pos 0 ('V_ADD_U32_e32'): reads v1 at launch: this target packs the work-item ids into v0 and loads no id into v1` (also `v2`; for a register that an indexed operand may name the text has `, which an operand that the indexed-register mode (S_SET_GPR_IDX_ON) indexes may name` behind `at launch`) | gfx942 and gfx950 pack the work-item ids into `v0` and load no id into `v1` or `v2`: a read of either at launch is refused under every value of `"workitem"` | take the ids from `v0`: x in bits 0 to 9, y in bits 10 to 19, z in bits 20 to 29 |
| `RegionError`: `fly.mir.raw: raw region 1: pos 1 ('S_LOAD_DWORD_IMM'): uses s6: "amdgpu-fly-mir-raw-sgprs"="4" declares s0 to s3` then `note: compile hint descriptor_sgprs: the registers the kernel descriptor declares. Raise the count to hold the register, or leave the hint out and it is derived from the code`; `"amdgpu-fly-mir-raw-vgprs"="0": expected the number of vector registers that the kernel descriptor declares, 1 to 256 on gfx942` | a register beyond a declared count, or a count the target cannot have | as the note says |
| `ValueError: kernel shift_kernel_0: region "shift" is compiler="none", and the none level is on gfx942 and gfx950 in this version; the target is gfx1250` | another target | gfx942 or gfx950 |
| `ValueError: kernel shift_kernel_0: keep_hidden_args adds code in front of the kernel's own, and region "shift" is compiler="none": the region is the whole kernel. Drop the hint` | `keep_hidden_args` | drop it |
| `ValueError: launch_ids: for a kernel that is one region written on registers (fx.region(name, mode="manual", compiler="none")), and no kernel of this compile is one. Drop the hint`; `launch_ids has the keys workgroup, workitem, dispatch_ptr, queue_ptr, dispatch_id, got 'workgroups'`; `launch_ids["workitem"] is one of '', 'x', 'xy', 'xyz', got 'y'` | a hint of the level without such a kernel, or a wrong key or value | as it says |

Report lines (not errors): `findings, what the compiler would have added and did not: 1 (wait 1)` and, with
`--listing`, `pos 4: s_cmp_eq_u32 s6, 0 (<file>:15): would add 's_waitcnt lgkmcnt(0)' [wait, si-insert-waitcnts]`:
a wait the code needs and does not have. Never a warning: read the count of every kernel written by hand,
and add the wait (`S_WAITCNT`) or the nop where the code needs it. A `tail` finding: the region does not end
the program, and the compiler's end was emitted behind it.

## 10a. A region on registers inside other code (`r.bind`, `r.read`)

The texts are from a kernel `k_kernel` with a region `"k"`, or `scale_kernel` with a region `"scale"` (the
example of the section "A region inside other code" of `docs/experimental/region_modes.md`), changed one way
per row. Python refuses at the call (no compile); LLVM's refusals are `RegionError`s with the line of the
bind, the instruction or the read they are about and a note `raw region 1 is the region "scale"`. A text about
a bound value names it by its position among the binds, counted from 0 as in the report.

| Text | Meaning | Change |
|---|---|---|
| `ValueError: bind: 'm0' is not a register a value passes through, in region "k": r.bind and r.read take a vector, scalar or accumulation register or range ("v100", "s[80:81]", "a60"). Bind the value to one and copy it in the region: r.bind("s80", value), then fx.rocdl.mir("S_MOV_B32", "m0", "s80")` (for a read: `Copy it into one in the region and read that: fx.rocdl.mir("S_MOV_B64", "s[80:81]", "vcc"), then r.read("s[80:81]", fx.Int64)`; for a bind of `scc`: `No instruction copies a value into it: compute it in the region, with an instruction that sets it`) | a named register | as it says |
| `ValueError: r.bind("s80", ...) stands behind an instruction or a label of region "scale": the values are bound first. Write it in front of the first instruction and label` | a bind behind an instruction or label | move it up |
| `ValueError: mir: S_NOP stands behind r.read("s80", ...) of region "k": the reads are the last thing in such a region. Write it in front of the first r.read` | an instruction, label or bind behind a read | move it in front of the reads |
| `ValueError: r.bind("s80", ...): s80 is bound twice in region "k": a register is bound once`; `ValueError: r.read("s80", ...): s80 is read twice in region "k": a register is read once: use the value of the first r.read` | one register twice | as it says |
| `TypeError: r.bind("s80", ...) of region "k": the value is 1.5, a float: a value is a FlyDSL value or a Python int. Write fx.Float32(1.0) for a float and 1 or 0 for a bool` | a Python value that is no `int` | as it says |
| `TypeError: r.bind("s80", ...) of region "k": the value is an index, which has no size of its own: bind it as the 32 or 64 bits it is to be, fx.Int32(value) or fx.Int64(value), computed in front of the region` | an index (a loop variable) | `j32 = fx.Int32(j)` in front of the `with`, then bind `j32` |
| `ValueError: r.bind("s80", ...) of region "k": 4294967296 does not fit the 32 bits of s80`; `TypeError: r.bind("v[100:103]", ...) of region "k": the value is the Python int 5, and a Python int is the constant of one register (32 bits) or of a pair (64). Bind a value of the size of v[100:103]` | an `int` too large, or for a range wider than a pair | a value of the size of the range |
| `TypeError: r.read("s80", ...) of region "k": the second argument is the type of the value, a DSL type such as fx.Int32 or an ir.Type, as type= of fx.rocdl.mir takes it, got 'i32'` | the type of a read | `fx.Int32`, `fx.Int64`, ... |
| `ValueError: bind is for a region written on registers: fx.region("body", mode="manual", compiler="none"). Region "body" is compiler="assist"` | `r.bind` / `r.read` on a region of another level | as it says |
| `DSLCompileError: region "scale" is compiler="none" and holds machine instructions (fx.rocdl.mir), labels, r.bind and r.read only: this statement is none of them (arith.constant, arith.addi). Write it as machine instructions, or in front of or behind the region`, with the line of `r.bind("s80", k + 1)`; `... the statement in front of this line is none of them (rocdl.s.nop) ...`, with the line of a bind or read | a computation in the region, also inside a bind; a statement whose op has no line of its own (`fx.rocdl.s_nop`) in front of a bind or read (section 10) | compute it in front of the `with`; write the instruction as `fx.rocdl.mir` |
| `ValueError: region "scale": compiler="none" inside the "manual" region "hot" is not supported yet: end "hot" in front of it and begin a new region behind it` | the region inside another region | as it says |
| `RegionError: region "scale" is compiler="none" in a kernel with other code, and the region_mode hint sets the mode of the kernel to "manual": that is not supported yet: such a region stands in "auto" code. Leave the kernel "auto" and write mode="manual" on the regions that keep their order` (also `FLYDSL_REGION_MODE`) | a kernel-wide `manual` switch | as it says |
| `ValueError: kernel scale_kernel_0: launch_ids: for a kernel that is one region written on registers (fx.region(name, mode="manual", compiler="none")), and region "scale" of this kernel stands inside other code: what the hardware loads and what the descriptor declares come from the compiled code. Drop the hint` | a hint of the whole-kernel form | drop it |
| `RegionError: fly.mir.raw: raw region 1: value 0 is a value per lane and cannot be passed in the scalar register s80` (the value is named by its position, from 0) | a value that differs between lanes bound to an `s` register | bind it to a `v` register |
| `RegionError` that names a bound value by its position and gives the bits of its type and of its register; for a read: `fly.mir.raw: raw region 1: the read of s[82:83]: the type i32 has 32 bits and the register s[82:83] has 64` | a value or a read type of another size than its register | a range of that size, or a value of the register's size |
| `RegionError: fly.mir.raw: raw region 1: the value read from v103 is neither written by the raw region on every path nor bound` | a read of a register the region does not write on every path | read the register the result is in, or write it on every path |
| `RegionError: fly.mir.raw: raw region 1: reads s80 before the raw region writes it (first at pos 0 ('V_MUL_LO_U32_e64')), and no value is bound to it` | an instruction reads a register nothing bound | bind a value to it |
| `RegionError: fly.mir.raw: raw region 1: reads scc before the raw region writes it (first at pos 0 ('S_CSELECT_B32')): a flag cannot be passed into a raw region` (also `vcc`, `m0`) | the region reads a flag it has not written | compute the flag in the region, or pass the value through a bound `s` register |
| `RegionError: fly.mir.raw: raw region 1: pos 1 ('S_ENDPGM'): a raw region inside other code cannot end the program or branch through a register` (also `S_SETPC_B64`); for the kernel's only region, with no bind and no read, written with `preserves=`, the `S_ENDPGM` text has the note `note: region "k" is a region inside other code because it is written with preserves=("exec",). If the region is meant to be the whole kernel, leave preserves= out and write nothing outside it; otherwise end the region in front of S_ENDPGM` | the region ends the program or jumps through a register; with the note, a name in `preserves=` is what makes the region one inside other code (the note does not say whether the kernel has other statements) | let the region end at its last instruction; the kernel ends after the code behind it. With the note, for a region meant to be the whole kernel: leave `preserves=` out and write nothing outside it |
| `RegionError: fly.mir.raw: raw region 1: pos 0 ('S_SET_GPR_IDX_ON'): the indexed-register mode is not supported in a raw region inside other code yet`; a text about a write of a field of the mode register in which LLVM places the bit that enables the indexed-register mode | the indexed-register mode, or an `S_SETREG` that writes such a field | not in this version: write the registers it would reach |
| a text about a write of the mode register that the compiler cannot save | an instruction that writes the mode register without naming the field by an immediate | not in this version: keep it out of the region |
| `RegionError: fly.mir.raw: raw region N: pos P ('NAME') writes <reg>, which this function reserves as its stack pointer: a raw region inside other code cannot write it` (also `as its frame pointer`); `N`, `P`, `NAME` and `<reg>` stand for the region, the position, the instruction and the register | the region writes the stack pointer (`s32`, in a kernel with a call) or the frame pointer (`s33`, in a kernel that has one). In a kernel without a call `s32` may be written; `m0`, the trap registers and `sgpr_null` stay writable | use another `s` register |
| `RegionError: fly.mir.raw: raw region N: value K is bound to s32, which this function reserves as its stack pointer: no value can be bound to it in a raw region inside other code` (also `s33`, `as its frame pointer`); `N` and `K` stand for the region and the position of the value, from 0; a range is named by its part (`s[32:33]`: `s32`); when the region also writes the register, the text is that of the row above | a value bound to the stack pointer (`s32`, in a kernel with a call) or the frame pointer (`s33`, in a kernel that has one) | bind to another `s` register |
| `RegionError: fly.mir.raw: raw region 1: item 0: 'S_ROUND_MODE' is not available on gfx942` (also `S_DENORM_MODE`, also gfx950) | an instruction LLVM does not define for the target, in either form | not on these targets |
| `TypeError: region "half": preserves='exec' is not a tuple of names: write preserves=("exec", "mode") with the names the region leaves as it found them, or leave it out to promise nothing` | a bare string (or `None`) | a tuple |
| `ValueError: region "half": preserves= takes the names "exec", "mode", got 'scc'` | another name | `"exec"`, `"mode"` |
| `ValueError: region "half": preserves= goes with compiler="none", got mode='manual', compiler=not written: it names what a region written on registers leaves as it found it. Leave preserves= out` | `preserves=` on a region of another level | as it says |
| `DSLCompileError: fly.mir: 'S_ADDC_U32' is kept as written, but the value of SCC needs an instruction in front of it that is not written: raw region 2 writes SCC between the instruction that computes the value and the one that reads it (region 3, op k=4 of the region report)`, with the notes `raw region 2 is the region "count"` and `region 3 is the region "high"` | a carry computed in a `compiler="check"` region in front of the none region and read in one behind it, and the none region writes SCC | compute the carry behind the none region, or keep SCC unwritten in it |
| `RegionError: region check failed: ...` whose `plan: pin of ...` line ends `; raw region 1 writes s85, where a placed value is live across it`, with the line `raw region 1 is the region "step"` under it | a value the register plan placed in a register is live across a none region that writes that register | place the value in a register the region does not write, or write another register in the region |

Not errors: what the compiler adds at the edge of the region, listed in the report, one line each:
`added by the compiler in front of the region: s_waitcnt vmcnt(0) [wait, si-insert-waitcnts]` (the wait for
the load of a bound value), `... in front of the region: v_mov_b32_e32 v102, v101 [copy, amdgpu-fly-mir-raw]`
(a value read from an earlier region, copied into the register it is bound to). A region that writes EXEC or
an `S_SETREG` field of the mode register gets the compiler's save in front and restore behind:
`saved in front of the region and restored behind it: exec`, `added by the compiler in front of the region:
s_mov_b64 s[0:1], exec [save, amdgpu-fly-mir-raw]`, `added by the compiler behind the region: s_mov_b64 exec,
s[0:1] [restore, amdgpu-fly-mir-raw]`; for the mode register a nop can stand in front of the restore (`s_nop 0
[nop, gcn-hazard-recognizer]`). With the name in `preserves=` nothing is saved and nothing checks that the
region restores it.

## 10b. A region with exits (`fx.place`, `place.read`, `r.exit`; experimental)

The texts are from the kernel `sum_kernel` of "A region with exits: places" of
`docs/experimental/region_modes.md` (regions "front", "test", "body"; places `head`, `body`, `done`), changed
one way per row. Python refuses at the call; the texts of a complete kernel and LLVM's carry the line of the
statement. LLVM's refusals are `RegionError`s with a note `raw region 2 is the region "test"`; a FlyDSL compile names a block by its number (`%9`), written `%<block>` below.

| Text | Meaning | Change |
|---|---|---|
| `ValueError: fx.place("head") is a statement at the top level of the kernel: it stands under an if or in a loop` (also inside a region; a name used twice) | a place is a top-level statement with a name of its own | write it at the top level, between regions |
| `ValueError: read("s61", ...) of place "done" stands behind another statement: the reads are the first statements at the place. Write it directly behind fx.place("done")` (also a register read twice at a place) | the reads stand directly behind their place, a register once | as it says |
| `ValueError: r.read("s61", ...): region "test" has an exit, and the values of such a region leave it at its places: read the register at the place: p.read("s61", ...)` | an `r.read` in a region with an exit | as it says |
| `region "test" branches to the place "over", and the kernel has no such place (its places: body, done, head). Write fx.place("over") where the branch goes` (a `DSLCompileError`) | an exit that names no place | as it says |
| `this statement is never reached: region "body" ends in S_BRANCH and never reaches its end, and no place begins behind it. Write the statement at a place (fx.place), or in front of the region` (a `DSLCompileError`) | a statement behind a region that ends in `S_BRANCH` | as it says |
| `read("s61", ...) of place "done": no region reaches the place: the code that arrives at a place with reads is the end or an exit of a compiler="none" region. Branch to it: r.exit("done")` (a `RegionError`); for a read at a place that compiled code falls into: `... compiled code falls into the place, and it leaves no value in a register: the code that arrives at a place with reads is the end or an exit of a compiler="none" region. End the code in front of the place with such a region` | only none regions arrive at a place with reads | branch to the place from a region, or end a region in it |
| `RegionError: ... fly.mir.raw: raw region 2: the raw region reaches the read of s63 in the block %9 over its exit 0 and does not leave s63 there: it neither writes it on every path nor has a value bound to it`, with the line of the read. Where the text fits the reads of two places, the line is the `with` of the region and a note says `the text does not say which read of s61 it is about: the one at place "body" (<file>:<line>) or the one at place "done" (<file>:<line>)` | a region arrives at a place and does not leave a register that is read there | write the register on every path to that exit or end, or bind a value to it |
| `... the read of s60 stands in the block %<block> that is also reached from code that is no raw region, the block %loop.exit.guard`, with the note `two exit blocks: a loop of regions leaves for two places; the compiler leaves such a loop through a block of its own (%loop.exit.guard), and a read cannot stand behind it` | a loop of regions leaves for two places (the block named is the one LLVM's text ends in; a second such block has a number behind its name) | let the loop leave for one place, or keep it in one region |
| the same text ending in `the block %irr.guard`, with the note `two entries: a loop of regions is entered at two of them; the compiler enters such a loop through a block of its own (%irr.guard), and a read cannot stand behind it` | a loop of regions is entered at two of its regions | enter the loop at one region, or keep it in one region |
| `a raw region with exits that writes EXEC or the mode register preserves them ("exec", "mode"): the compiler does not save them around a raw region with exits yet` | no save around a region with exits | restore them in the region and name them in `preserves=` |
| `the raw region with exits is not in the code that is selected: it stands where the compiler builds the branches of the function anew (under a branch that is taken per lane), or where no path leads` | a region with exits under a per-lane branch, or unreachable | move it out of the branch |
| `a pin of the register plan on s61 stands between the start of the block %<block> and the read of s61` (the same for a call, inline assembly and another region in front of a read) | something stands between a place and its read | write the reads first at the place |

Not errors: `added by the compiler behind the region: s_branch [branch, amdgpu-fly-mir-raw]` (a region
that only an exit reaches, moved by the compiler behind the code both ways reach); a wait for a bound
compiled value in front of the first region that reads the register, which can be a region inside the loop.
The texts of `tools/asm2raw.py --split` for a cut with exits: `references/lifting.md`.
